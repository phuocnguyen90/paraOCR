"""Minimal Gradio 5+ Web UI for paraOCR v3 with Markdown + LightOnOCR-3 grounding overlay preview."""

from __future__ import annotations

import io
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image

from .config import DEFAULT_MODEL, MODEL_PRESETS, InferenceConfig, OCRConfig, RenderConfig
from .grounding import draw_grounding_overlay
from .models import OCRResult
from .pipeline import OCRPipeline
from .renderer import render_page_to_bytes
from .utils import SUPPORTED_EXTENSIONS, safe_filename
from .vlm_client import AsyncVLMClient

_PIPE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_SEP_ROW_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")


def _normalize_markdown_for_preview(md: str) -> str:
    """
    Make VLM-emitted Markdown render cleanly in Gradio without altering Raw Markdown:
      1) Unwrap bare <table>...</table> wrappers when they enclose GFM pipe tables (not <tr>/<td>).
      2) Pad GFM table header & separator rows to the max column count across body rows so
         trailing numeric columns are never silently truncated by GFM renderers.
    """
    if not md:
        return ""
    text = md
    if "<table>" in text.lower() and "<tr" not in text.lower():
        text = re.sub(r"</?table\s*>", "", text, flags=re.IGNORECASE)

    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and _PIPE_ROW_RE.match(lines[i]) and _SEP_ROW_RE.match(lines[i + 1]):
            block: list[str] = [lines[i], lines[i + 1]]
            i += 2
            while i < len(lines) and _PIPE_ROW_RE.match(lines[i]):
                block.append(lines[i])
                i += 1

            split_rows = [[c.strip() for c in row.strip().strip("|").split("|")] for row in block]
            max_cols = max(len(r) for r in split_rows)

            header = split_rows[0] + [""] * (max_cols - len(split_rows[0]))
            sep = ["---"] * max_cols
            out.append("| " + " | ".join(header) + " |")
            out.append("| " + " | ".join(sep) + " |")
            for row in split_rows[2:]:
                padded = row + [""] * (max_cols - len(row))
                out.append("| " + " | ".join(padded) + " |")
        else:
            out.append(lines[i])
            i += 1

    return "\n".join(out)


def _extract_uploads(uploaded_files: Any, dest_dir: Path) -> list[Path]:
    """Safely copy uploaded files and extract supported documents from ZIPs (zip-slip safe)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if not uploaded_files:
        return []
    if not isinstance(uploaded_files, (list, tuple)):
        uploaded_files = [uploaded_files]

    collected: list[Path] = []
    for item in uploaded_files:
        src = Path(item if isinstance(item, (str, Path)) else getattr(item, "name", str(item)))
        if not src.exists():
            continue

        if src.suffix.lower() == ".zip" and zipfile.is_zipfile(src):
            with zipfile.ZipFile(src, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    member_name = Path(info.filename).name
                    if not member_name or Path(member_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                        continue
                    target = (dest_dir / safe_filename(member_name)).resolve()
                    if dest_dir.resolve() not in target.parents:
                        continue
                    with zf.open(info) as zsrc, open(target, "wb") as dst:
                        shutil.copyfileobj(zsrc, dst)
                    collected.append(target)
        elif src.suffix.lower() in SUPPORTED_EXTENSIONS:
            target = dest_dir / safe_filename(src.name)
            shutil.copy2(src, target)
            collected.append(target)

    return collected


def build_webui(
    *,
    default_base_url: str = "http://127.0.0.1:8000/v1",
    default_model: str = DEFAULT_MODEL,
) -> gr.Blocks:
    """Create the minimal paraOCR v3 Gradio Blocks application."""
    model_choices = list(MODEL_PRESETS.values())
    if default_model not in model_choices:
        model_choices.insert(0, default_model)

    with gr.Blocks(title="paraOCR v3 — LightOnOCR-3") as demo:
        gr.Markdown(
            "## paraOCR v3 — LightOnOCR-3 Batch OCR\n"
            "Upload PDFs, images, or a ZIP archive. Point at a local `vllm serve` or `llama-server` endpoint."
        )

        results_state = gr.State({})  # filename -> OCRResult

        with gr.Row():
            with gr.Column(scale=1):
                files_in = gr.File(
                    label="Upload PDFs, Images, or ZIP",
                    file_count="multiple",
                )
                base_url = gr.Textbox(label="OpenAI-Compatible Base URL", value=default_base_url)
                api_key = gr.Textbox(label="API Key", value="EMPTY", type="password")
                model_dd = gr.Dropdown(
                    label="Model",
                    choices=model_choices,
                    value=default_model,
                    allow_custom_value=True,
                )
                custom_prompt = gr.Textbox(
                    label="Custom Prompt (optional — auto-filled for PaddleOCR-VL / Nemotron)",
                    value="OCR:" if "paddleocr-vl" in default_model.lower() else "",
                    placeholder="Leave empty for LightOnOCR-3 plain/grounding mode",
                )
                with gr.Row():
                    mode_radio = gr.Radio(
                        label="LightOnOCR-3 Mode",
                        choices=["plain", "grounding"],
                        value="plain",
                    )
                    concurrency = gr.Slider(label="Concurrency", minimum=1, maximum=64, value=8, step=1)
                    dpi = gr.Slider(label="Render DPI", minimum=100, maximum=300, value=200, step=25)
                with gr.Row():
                    max_tokens = gr.Slider(
                        label="Max Tokens / Page", minimum=256, maximum=4096, value=2048, step=256
                    )
                    rep_penalty = gr.Slider(
                        label="Repetition Penalty", minimum=1.0, maximum=1.3, value=1.1, step=0.05
                    )
                run_btn = gr.Button("Run OCR", variant="primary")
                status_md = gr.Markdown("")
                jsonl_out = gr.File(label="Download Results (.jsonl)")

            with gr.Column(scale=2):
                with gr.Row():
                    doc_select = gr.Dropdown(label="Document", choices=[], interactive=True)
                    page_select = gr.Number(label="Page (0-indexed)", value=0, precision=0, minimum=0)
                with gr.Row():
                    page_img = gr.Image(label="Page Preview (with Grounding Overlay)", type="pil")
                    with gr.Tabs():
                        with gr.Tab("Markdown Preview"):
                            md_preview = gr.Markdown()
                        with gr.Tab("Raw Markdown"):
                            raw_md = gr.Code(language="markdown")
                        with gr.Tab("Grounding JSON"):
                            grounding_json = gr.Code(language="json")

        def _render_page_view(
            results_map: dict[str, OCRResult],
            doc_name: str | None,
            page_idx: int,
            render_dpi: int,
        ):
            if not doc_name or doc_name not in results_map:
                return None, "", "", "[]"
            res = results_map[doc_name]
            idx = max(0, min(int(page_idx or 0), max(0, len(res.pages) - 1)))
            page = res.pages[idx] if res.pages else None
            if page is None:
                return None, "", "", "[]"

            try:
                rendered = render_page_to_bytes(
                    res.source_path, page.page_num, res.total_pages, dpi=int(render_dpi)
                )
                img = Image.open(io.BytesIO(rendered.image_bytes)).convert("RGB")
                if page.grounding:
                    img = draw_grounding_overlay(img, page.grounding)
            except Exception:
                img = None

            g_json = json.dumps([b.to_dict() for b in page.grounding], indent=2, ensure_ascii=False)
            return img, _normalize_markdown_for_preview(page.text), page.text, g_json

        async def _run_batch(files, url, key, model, prompt_txt, mode, conc, render_dpi, max_tok, rep_pen):
            if not files:
                yield (
                    {},
                    gr.update(choices=[], value=None),
                    0,
                    None,
                    "",
                    "",
                    "[]",
                    "Upload at least one file.",
                    None,
                )
                return

            session_dir = Path(tempfile.mkdtemp(prefix="paraocr_v3_"))
            input_dir = session_dir / "inputs"
            extracted = _extract_uploads(files, input_dir)
            if not extracted:
                yield (
                    {},
                    gr.update(choices=[], value=None),
                    0,
                    None,
                    "",
                    "",
                    "[]",
                    "No supported files found.",
                    None,
                )
                return

            yield (
                {},
                gr.update(choices=[], value=None),
                0,
                None,
                "",
                "",
                "[]",
                f"Checking VLM server at `{url.strip()}` for {len(extracted)} file(s)...",
                None,
            )

            out_jsonl = session_dir / "results.jsonl"
            collected: dict[str, OCRResult] = {}

            prompt_clean = (prompt_txt or "").strip()
            inf_cfg = InferenceConfig(
                base_url=url.strip(),
                api_key=key.strip() or "EMPTY",
                model=model.strip(),
                mode=mode,
                custom_prompt=prompt_clean if prompt_clean else None,
                concurrency=int(conc),
                max_tokens=int(max_tok),
                repetition_penalty=float(rep_pen),
            )
            async with AsyncVLMClient(inf_cfg) as check_client:
                if not await check_client.health_check():
                    yield (
                        {},
                        gr.update(choices=[], value=None),
                        0,
                        None,
                        "",
                        "",
                        "[]",
                        f"**Cannot reach VLM server at `{inf_cfg.base_url}`.** "
                        "Make sure `paraocr serve` or `llama-server` is running.",
                        None,
                    )
                    return

            yield (
                {},
                gr.update(choices=[], value=None),
                0,
                None,
                "",
                "",
                "[]",
                f"Server healthy — running `{inf_cfg.model}` (`mode={mode}`, `max_tokens={int(max_tok)}`, "
                f"`rep_penalty={float(rep_pen):.2f}`) on {len(extracted)} file(s)...",
                None,
            )

            cfg = OCRConfig(
                input_dir=input_dir,
                output_path=out_jsonl,
                export_markdown=True,
                markdown_output_dir=session_dir / "markdown",
                render=RenderConfig(dpi=int(render_dpi)),
                inference=inf_cfg,
            )

            pipeline = OCRPipeline(
                cfg,
                show_progress=False,
                on_file_complete=lambda r: collected.__setitem__(Path(r.source_path).name, r),
            )
            stats = await pipeline.run_async()

            doc_names = sorted(collected.keys())
            first_doc = doc_names[0] if doc_names else None
            img, md, raw, g_json = _render_page_view(collected, first_doc, 0, render_dpi)
            errors = [f"- `{name}`: {res.error}" for name, res in collected.items() if res.error]
            summary = (
                f"**Done in {stats.wall_seconds:.2f}s** ({stats.pages_per_second:.2f} pages/s) — "
                f"OCR: {stats.files_ocr}, Native: {stats.files_native_text}, Failed: {stats.files_failed}"
            )
            if errors:
                summary += "\n\n**Errors:**\n" + "\n".join(errors[:5])
            yield (
                collected,
                gr.update(choices=doc_names, value=first_doc),
                0,
                img,
                md,
                raw,
                g_json,
                summary,
                str(out_jsonl) if out_jsonl.exists() else None,
            )

        def _auto_prompt_for_model(m: str) -> str:
            low = (m or "").lower()
            if "paddleocr-vl" in low:
                return "OCR:"
            if "nemotron-3.5-parse" in low:
                return "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
            return ""

        model_dd.change(fn=_auto_prompt_for_model, inputs=[model_dd], outputs=[custom_prompt])

        run_btn.click(
            fn=_run_batch,
            inputs=[
                files_in,
                base_url,
                api_key,
                model_dd,
                custom_prompt,
                mode_radio,
                concurrency,
                dpi,
                max_tokens,
                rep_penalty,
            ],
            outputs=[
                results_state,
                doc_select,
                page_select,
                page_img,
                md_preview,
                raw_md,
                grounding_json,
                status_md,
                jsonl_out,
            ],
        )
        doc_select.change(
            fn=_render_page_view,
            inputs=[results_state, doc_select, page_select, dpi],
            outputs=[page_img, md_preview, raw_md, grounding_json],
        )
        page_select.change(
            fn=_render_page_view,
            inputs=[results_state, doc_select, page_select, dpi],
            outputs=[page_img, md_preview, raw_md, grounding_json],
        )

    return demo


def launch_webui(
    *,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
    default_base_url: str = "http://127.0.0.1:8000/v1",
    default_model: str = DEFAULT_MODEL,
) -> None:
    demo = build_webui(default_base_url=default_base_url, default_model=default_model)
    demo.launch(server_name=server_name, server_port=server_port, share=share)
