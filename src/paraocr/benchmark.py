"""Benchmark harness for paraOCR v3 matching ProtonX Vietnamese OCR metrics (CER, WER, bagF1)."""

from __future__ import annotations

import json
import re
import statistics
import tempfile
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import InferenceConfig, OCRConfig, RenderConfig, VLLMServerConfig, resolve_model_name
from .pipeline import OCRPipeline
from .utils import SUPPORTED_EXTENSIONS

# Published Aug 2026 ProtonX Vietnamese OCR baseline (https://protonx.co/benchmark-thanhxuan.html)
PROTONX_2026_BASELINES: list[dict[str, Any]] = [
    {
        "model": "ThanhXuan (ProtonX, 0.6B) [baseline]",
        "mean_cer": 0.090,
        "median_cer": 0.087,
        "mean_wer": 0.112,
        "median_wer": 0.104,
        "mean_bag_f1": 0.924,
        "pages_per_second": None,
    },
    {
        "model": "LightOnOCR-2 (1.0B) [baseline]",
        "mean_cer": 0.102,
        "median_cer": 0.053,
        "mean_wer": 0.169,
        "median_wer": 0.176,
        "mean_bag_f1": 0.879,
        "pages_per_second": None,
    },
    {
        "model": "PaddleOCR-VL (0.96B) [baseline]",
        "mean_cer": 0.510,
        "median_cer": 0.163,
        "mean_wer": 0.579,
        "median_wer": 0.218,
        "mean_bag_f1": 0.813,
        "pages_per_second": None,
    },
    {
        "model": "Nemotron-Parse 2.0 (0.90B) [baseline]",
        "mean_cer": 0.240,
        "median_cer": 0.195,
        "mean_wer": 0.505,
        "median_wer": 0.513,
        "mean_bag_f1": 0.585,
        "pages_per_second": None,
    },
]

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:\-|]+\|?\s*$", re.MULTILINE)
_MD_DECOR_RE = re.compile(r"[#*_`~|]+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class FileScore:
    """Per-file OCR evaluation metrics with category and file-format attribution."""

    file_name: str
    category: str
    file_format: str
    cer: float
    wer: float
    bag_f1: float
    ref_chars: int
    pred_chars: int
    failed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GroupScore:
    """Aggregated metrics for one category or file format."""

    group: str
    files: int
    failed: int
    mean_cer: float
    median_cer: float
    mean_wer: float
    median_wer: float
    mean_bag_f1: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BenchmarkSummary:
    """Aggregate benchmark results for one model run."""

    model: str
    mode: str
    files_evaluated: int
    files_failed: int
    mean_cer: float
    median_cer: float
    mean_wer: float
    median_wer: float
    mean_bag_f1: float
    cer_stability_ratio: float
    wall_seconds: float | None = None
    pages_per_second: float | None = None
    by_category: list[GroupScore] = field(default_factory=list)
    by_format: list[GroupScore] = field(default_factory=list)
    per_file: list[FileScore] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["by_category"] = [g.to_dict() for g in self.by_category]
        d["by_format"] = [g.to_dict() for g in self.by_format]
        d["per_file"] = [f.to_dict() for f in self.per_file]
        return d


def normalize_for_eval(text: str, *, strip_markdown: bool = True) -> str:
    """Normalize text with Unicode NFC (crucial for Vietnamese diacritics) and whitespace folding."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    if strip_markdown:
        out = _HTML_TAG_RE.sub(" ", out)
        out = _MD_TABLE_SEP_RE.sub(" ", out)
        out = _MD_DECOR_RE.sub(" ", out)
    return _WHITESPACE_RE.sub(" ", out).strip()


def levenshtein_distance(seq_a: str | list[str], seq_b: str | list[str]) -> int:
    """Memory-efficient O(min(len(a), len(b))) Levenshtein edit distance."""
    if seq_a == seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len(seq_b)
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr[j] = min(
                prev[j] + 1,  # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1]


def compute_file_score(
    file_name: str,
    prediction: str,
    reference: str,
    *,
    category: str = "default",
    file_format: str = "",
    strip_markdown: bool = True,
    failed: bool = False,
) -> FileScore:
    """Compute CER, WER, and bagF1 for a single document."""
    ref = normalize_for_eval(reference, strip_markdown=strip_markdown)
    pred = "" if failed else normalize_for_eval(prediction, strip_markdown=strip_markdown)

    ref_chars = len(ref)
    pred_chars = len(pred)

    if ref_chars == 0:
        cer = 0.0 if pred_chars == 0 else 1.0
    else:
        cer = levenshtein_distance(pred, ref) / ref_chars

    ref_words = ref.split()
    pred_words = pred.split()
    if not ref_words:
        wer = 0.0 if not pred_words else 1.0
        bag_f1 = 1.0 if not pred_words else 0.0
    else:
        wer = levenshtein_distance(pred_words, ref_words) / len(ref_words)
        if not pred_words:
            bag_f1 = 0.0
        else:
            overlap = sum((Counter(pred_words) & Counter(ref_words)).values())
            bag_f1 = (2.0 * overlap) / (len(pred_words) + len(ref_words))

    fmt = file_format or (Path(file_name).suffix.lower() or "unknown")
    return FileScore(
        file_name=file_name,
        category=category,
        file_format=fmt,
        cer=round(cer, 4),
        wer=round(wer, 4),
        bag_f1=round(bag_f1, 4),
        ref_chars=ref_chars,
        pred_chars=pred_chars,
        failed=failed,
    )


def _aggregate_groups(scores: list[FileScore], key_fn) -> list[GroupScore]:
    buckets: dict[str, list[FileScore]] = {}
    for s in scores:
        buckets.setdefault(key_fn(s), []).append(s)
    groups: list[GroupScore] = []
    for name in sorted(buckets):
        items = buckets[name]
        cers = [x.cer for x in items]
        wers = [x.wer for x in items]
        f1s = [x.bag_f1 for x in items]
        groups.append(
            GroupScore(
                group=name,
                files=len(items),
                failed=sum(1 for x in items if x.failed),
                mean_cer=round(statistics.fmean(cers), 4),
                median_cer=round(statistics.median(cers), 4),
                mean_wer=round(statistics.fmean(wers), 4),
                median_wer=round(statistics.median(wers), 4),
                mean_bag_f1=round(statistics.fmean(f1s), 4),
            )
        )
    return groups


def discover_benchmark_pairs(dataset_dir: Path, gt_dir: Path | None = None) -> list[tuple[Path, Path]]:
    """
    Match each supported document in `dataset_dir` with its ground-truth `.txt` or `.md` file
    (either alongside the document or inside `gt_dir` with the same stem).
    """
    gt_root = gt_dir if gt_dir is not None else dataset_dir
    pairs: list[tuple[Path, Path]] = []

    for doc in sorted(dataset_dir.rglob("*")):
        if not doc.is_file() or doc.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        rel_stem = doc.relative_to(dataset_dir).with_suffix("")
        candidates = [
            gt_root / f"{rel_stem}.txt",
            gt_root / f"{rel_stem}.md",
            gt_root / f"{doc.stem}.txt",
            gt_root / f"{doc.stem}.md",
        ]
        gt_match = next((c for c in candidates if c.exists() and c.is_file()), None)
        if gt_match is not None:
            pairs.append((doc, gt_match))

    return pairs


def evaluate_predictions(
    pairs: list[tuple[Path, Path]],
    predictions: dict[str, tuple[str, bool]],
    *,
    model: str,
    mode: str = "plain",
    dataset_root: Path | None = None,
    strip_markdown: bool = True,
    wall_seconds: float | None = None,
    pages_per_second: float | None = None,
) -> BenchmarkSummary:
    """
    Score predictions against ground truth with per-category and per-file-format attribution.
    Missing or failed predictions are never dropped—they are penalized as empty strings
    (matching ProtonX's evaluation protocol).
    """
    scores: list[FileScore] = []
    failed_count = 0

    for doc_path, gt_path in pairs:
        ref_text = gt_path.read_text(encoding="utf-8", errors="replace")
        key_candidates = [str(doc_path), str(doc_path.resolve()), doc_path.name]
        pred_text, is_failed = "", True
        for key in key_candidates:
            if key in predictions:
                pred_text, is_failed = predictions[key]
                break
        if is_failed:
            failed_count += 1

        category = "default"
        if dataset_root is not None:
            try:
                rel_parts = doc_path.resolve().relative_to(dataset_root.resolve()).parts
                if len(rel_parts) >= 2:
                    category = rel_parts[0]
            except ValueError:
                category = doc_path.parent.name or "default"
        elif doc_path.parent.name:
            category = doc_path.parent.name

        scores.append(
            compute_file_score(
                doc_path.name,
                pred_text,
                ref_text,
                category=category,
                file_format=doc_path.suffix.lower() or "unknown",
                strip_markdown=strip_markdown,
                failed=is_failed,
            )
        )

    cers = [s.cer for s in scores] or [0.0]
    wers = [s.wer for s in scores] or [0.0]
    f1s = [s.bag_f1 for s in scores] or [0.0]

    mean_cer = statistics.fmean(cers)
    median_cer = statistics.median(cers)
    stability = (mean_cer / median_cer) if median_cer > 0 else 1.0

    return BenchmarkSummary(
        model=model,
        mode=mode,
        files_evaluated=len(scores),
        files_failed=failed_count,
        mean_cer=round(mean_cer, 4),
        median_cer=round(median_cer, 4),
        mean_wer=round(statistics.fmean(wers), 4),
        median_wer=round(statistics.median(wers), 4),
        mean_bag_f1=round(statistics.fmean(f1s), 4),
        cer_stability_ratio=round(stability, 2),
        wall_seconds=round(wall_seconds, 3) if wall_seconds is not None else None,
        pages_per_second=round(pages_per_second, 3) if pages_per_second is not None else None,
        by_category=_aggregate_groups(scores, lambda x: x.category),
        by_format=_aggregate_groups(scores, lambda x: x.file_format),
        per_file=scores,
    )


def load_predictions_jsonl(jsonl_path: Path) -> dict[str, tuple[str, bool]]:
    """Load `paraocr run` JSONL output into {source_path_or_name: (markdown, failed)}."""
    preds: dict[str, tuple[str, bool]] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        sp = rec.get("source_path", "")
        md = rec.get("markdown", "")
        failed = bool(rec.get("error")) and not md.strip()
        if sp:
            preds[sp] = (md, failed)
            preds[Path(sp).name] = (md, failed)
    return preds


def format_leaderboard_markdown(
    summaries: list[BenchmarkSummary],
    *,
    include_protonx_baseline: bool = True,
) -> str:
    """Format one or more benchmark runs as a GitHub-Flavored Markdown comparison table."""
    lines = [
        "| Model | CER ↓ | Median CER ↓ | WER ↓ | Median WER ↓ "
        "| bagF1 ↑ | Stability (Mean/Med) | Throughput |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        tput = f"{s.pages_per_second:.2f} p/s" if s.pages_per_second is not None else "—"
        lines.append(
            f"| **{s.model}** (`{s.mode}`) | {s.mean_cer:.3f} | {s.median_cer:.3f} | "
            f"{s.mean_wer:.3f} | {s.median_wer:.3f} | {s.mean_bag_f1:.3f} | "
            f"{s.cer_stability_ratio:.2f}× | {tput} |"
        )
    if include_protonx_baseline:
        for b in PROTONX_2026_BASELINES:
            stab = b["mean_cer"] / b["median_cer"]
            lines.append(
                f"| {b['model']} | {b['mean_cer']:.3f} | {b['median_cer']:.3f} | "
                f"{b['mean_wer']:.3f} | {b['median_wer']:.3f} | {b['mean_bag_f1']:.3f} | "
                f"{stab:.2f}× | — |"
            )
    return "\n".join(lines)


def format_group_breakdown_markdown(groups: list[GroupScore], heading: str) -> str:
    """Format per-category or per-file-format WER/CER/bagF1 attribution table."""
    if not groups:
        return ""
    lines = [
        f"### {heading}",
        "| Group | Files | Failed | CER ↓ | Median CER ↓ | WER ↓ | Median WER ↓ | bagF1 ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for g in groups:
        lines.append(
            f"| `{g.group}` | {g.files} | {g.failed} | {g.mean_cer:.3f} | "
            f"{g.median_cer:.3f} | {g.mean_wer:.3f} | {g.median_wer:.3f} | {g.mean_bag_f1:.3f} |"
        )
    return "\n".join(lines)


def run_benchmark(
    dataset_dir: Path,
    *,
    gt_dir: Path | None = None,
    model: str = "lighton-0.8b",
    mode: str = "plain",
    custom_prompt: str | None = None,
    temperature: float = 0.2,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    concurrency: int = 16,
    dpi: int = 200,
    max_image_dim: int = 1540,
    strip_markdown: bool = True,
    predictions_jsonl: Path | None = None,
    vllm: VLLMServerConfig | None = None,
    show_progress: bool = True,
) -> BenchmarkSummary:
    """Run OCR (or load existing predictions JSONL) and score against ground-truth files."""
    resolved_model = resolve_model_name(model)
    pairs = discover_benchmark_pairs(dataset_dir, gt_dir=gt_dir)
    if not pairs:
        raise ValueError(
            f"No (document, ground_truth.txt/.md) pairs found in {dataset_dir}"
            + (f" (gt_dir={gt_dir})" if gt_dir else "")
        )

    if predictions_jsonl is not None:
        preds = load_predictions_jsonl(predictions_jsonl)
        return evaluate_predictions(
            pairs,
            preds,
            model=resolved_model,
            mode=mode,
            dataset_root=dataset_dir,
            strip_markdown=strip_markdown,
        )

    with tempfile.TemporaryDirectory(prefix="paraocr_bench_") as tmp:
        out_jsonl = Path(tmp) / "bench_results.jsonl"
        cfg = OCRConfig(
            input_dir=dataset_dir,
            output_path=out_jsonl,
            force_rerun=True,
            export_markdown=False,
            render=RenderConfig(
                dpi=dpi,
                max_image_dim=max_image_dim,
                enable_native_text_fastpath=False,  # Always evaluate VLM OCR in benchmarks
            ),
            inference=InferenceConfig(
                base_url=base_url,
                api_key=api_key,
                model=resolved_model,
                mode=mode,  # type: ignore[arg-type]
                custom_prompt=custom_prompt,
                temperature=temperature,
                concurrency=concurrency,
            ),
            vllm=vllm or VLLMServerConfig(),
        )
        stats = OCRPipeline(cfg, show_progress=show_progress).run()
        preds = load_predictions_jsonl(out_jsonl) if out_jsonl.exists() else {}

    return evaluate_predictions(
        pairs,
        preds,
        model=resolved_model,
        mode=mode,
        dataset_root=dataset_dir,
        strip_markdown=strip_markdown,
        wall_seconds=stats.wall_seconds,
        pages_per_second=stats.pages_per_second,
    )
