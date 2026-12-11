"""Fetch a balanced, multi-category, multi-format Vietnamese OCR slice from GreenNode/VieDocOCR-Benchmark."""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

import pymupdf
from huggingface_hub import hf_hub_download
from PIL import Image

REPO_ID = "GreenNode/VieDocOCR-Benchmark"
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _html_to_plain(raw_html: str) -> str:
    text = _TAG_RE.sub(" ", raw_html or "")
    text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def _extract_mdpvi_text(entry: dict) -> str:
    dets = entry.get("layout_dets") or []
    ordered = sorted(
        dets,
        key=lambda d: (d.get("order") is None, d.get("order") if d.get("order") is not None else 10**9),
    )
    parts: list[str] = []
    for d in ordered:
        txt = d.get("text") or d.get("html") or ""
        if txt:
            cleaned = _html_to_plain(txt) if "<" in txt else txt.strip()
            if cleaned:
                parts.append(cleaned)
    return "\n".join(parts).strip()


def _save_in_format(src_img_path: Path, out_stem: Path, fmt: str) -> Path:
    """Save a page image as .pdf, .png, or .jpg for file-format WER attribution."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_img_path) as im:
        rgb = im.convert("RGB")
        if fmt == ".png":
            dst = out_stem.with_suffix(".png")
            rgb.save(dst, format="PNG")
            return dst
        if fmt == ".jpg":
            dst = out_stem.with_suffix(".jpg")
            rgb.save(dst, format="JPEG", quality=90)
            return dst
        # .pdf
        dst = out_stem.with_suffix(".pdf")
        w, h = rgb.size
        doc = pymupdf.open()
        page = doc.new_page(width=w, height=h)
        page.insert_image(pymupdf.Rect(0, 0, w, h), filename=str(src_img_path))
        doc.save(dst)
        doc.close()
        return dst


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is required (source .env first).")

    out_root = Path(__file__).resolve().parent.parent / "datasets" / "viedococr_stratified"
    out_root.mkdir(parents=True, exist_ok=True)

    # 1) Load metadata files
    meddies_path = hf_hub_download(REPO_ID, "meddies/data.jsonl", repo_type="dataset", token=token)
    hw_path = hf_hub_download(REPO_ID, "handwriting/data.jsonl", repo_type="dataset", token=token)
    mdpvi_path = hf_hub_download(REPO_ID, "mdpvi/gt.json", repo_type="dataset", token=token)

    meddies_rows = [json.loads(line) for line in Path(meddies_path).read_text().splitlines() if line.strip()]
    hw_rows = [json.loads(line) for line in Path(hw_path).read_text().splitlines() if line.strip()]
    mdpvi_rows = json.loads(Path(mdpvi_path).read_text())

    # Select 5 samples per category (25 total)
    meddies_text = [r for r in meddies_rows if r.get("stratum") == "text-only" and r.get("gt_html")][:5]
    meddies_table = [
        r for r in meddies_rows if r.get("stratum") != "text-only" and "<table" in (r.get("gt_html") or "")
    ][:5]
    hw_sel = [r for r in hw_rows if r.get("text")][:5]

    mdpvi_digital: list[tuple[str, str]] = []
    mdpvi_photo: list[tuple[str, str]] = []
    for entry in mdpvi_rows:
        img_name = (entry.get("page_info") or {}).get("image_path", "")
        txt = _extract_mdpvi_text(entry)
        if not img_name or len(txt) < 40:
            continue
        is_photo = any(k in img_name.lower() for k in ("photo", "cam", "mobile", "scan"))
        if is_photo and len(mdpvi_photo) < 5:
            mdpvi_photo.append((f"mdpvi/images/{img_name}", txt))
        elif not is_photo and len(mdpvi_digital) < 5:
            mdpvi_digital.append((f"mdpvi/images/{img_name}", txt))

    # Fallback if mdpvi filenames don't use photo/cam keywords: split by second half
    if len(mdpvi_photo) < 5:
        seen = {p for p, _ in mdpvi_digital} | {p for p, _ in mdpvi_photo}
        for entry in reversed(mdpvi_rows):
            img_name = (entry.get("page_info") or {}).get("image_path", "")
            rel = f"mdpvi/images/{img_name}"
            txt = _extract_mdpvi_text(entry)
            if rel not in seen and len(txt) >= 40:
                mdpvi_photo.append((rel, txt))
                seen.add(rel)
            if len(mdpvi_photo) >= 5:
                break

    categories: dict[str, list[tuple[str, str]]] = {
        "meddies_text": [(f"meddies/{r['image']}", _html_to_plain(r["gt_html"])) for r in meddies_text],
        "meddies_table": [(f"meddies/{r['image']}", _html_to_plain(r["gt_html"])) for r in meddies_table],
        "handwriting": [(f"handwriting/{r['image']}", r["text"].strip()) for r in hw_sel],
        "mdpvi_digital": mdpvi_digital[:5],
        "mdpvi_mixed": mdpvi_photo[:5],
    }

    # Rotate formats per category: 2 .pdf, 2 .png, 1 .jpg -> tests both category & format attribution
    format_cycle = [".pdf", ".pdf", ".png", ".png", ".jpg"]

    total = 0
    for cat, items in categories.items():
        cat_dir = out_root / cat
        for idx, (hf_rel_path, gt_text) in enumerate(items):
            local_img = Path(hf_hub_download(REPO_ID, hf_rel_path, repo_type="dataset", token=token))
            fmt = format_cycle[idx % len(format_cycle)]
            stem = cat_dir / f"{cat}_{idx:02d}"
            saved = _save_in_format(local_img, stem, fmt)
            saved.with_suffix(".txt").write_text(gt_text + "\n", encoding="utf-8")
            total += 1
        print(f"Prepared {cat:16s}: {len(items)} files")

    print(f"\nTotal stratified files prepared in {out_root}: {total}")


if __name__ == "__main__":
    main()
