"""Command-line interface for paraOCR v3 (LightOnOCR-3 + vLLM / OpenAI-compatible)."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .benchmark import (
    format_group_breakdown_markdown,
    format_leaderboard_markdown,
    run_benchmark,
)
from .config import (
    DEFAULT_MODEL,
    InferenceConfig,
    OCRConfig,
    RenderConfig,
    VLLMServerConfig,
    resolve_model_name,
)
from .pipeline import OCRPipeline
from .vllm_launcher import build_vllm_command

logger = logging.getLogger("paraocr")


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _normalize_output_path(arg: Path) -> Path:
    out = Path(arg)
    if out.exists() and out.is_dir():
        out = out / f"paraocr_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    elif out.suffix == "":
        out = out.with_suffix(".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _add_vllm_args(p: argparse.ArgumentParser) -> None:
    vg = p.add_argument_group("vLLM server options (consumer-GPU tuned)")
    vg.add_argument("--vllm-host", default="127.0.0.1", help="Host for vLLM server (default: 127.0.0.1)")
    vg.add_argument("--vllm-port", type=int, default=8000, help="Port for vLLM server (default: 8000)")
    vg.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.88,
        help="vLLM GPU VRAM fraction (default: 0.88 for 12-24 GB cards)",
    )
    vg.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
        help="vLLM max sequence length (default: 4096)",
    )
    vg.add_argument(
        "--max-num-seqs",
        type=int,
        default=32,
        help="vLLM max concurrent sequences in continuous batch (default: 32)",
    )
    vg.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs for tensor parallelism (default: 1)",
    )
    vg.add_argument(
        "--quantization",
        default=None,
        help="Optional vLLM quantization method (e.g. fp8, awq, bitsandbytes)",
    )
    vg.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass --trust-remote-code to vLLM (required for models like Nemotron-3.5-Parse)",
    )
    vg.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graph capture for faster startup / lower VRAM overhead",
    )
    vg.add_argument(
        "--enable-prefix-caching",
        action="store_true",
        help="Enable vLLM automatic prefix caching (useful when using a shared --prompt)",
    )
    vg.add_argument(
        "--vllm-extra-arg",
        action="append",
        dest="vllm_extra_args",
        default=[],
        help="Extra raw argument passed to `vllm serve` (repeatable)",
    )


def _build_run_parser(
    parent: argparse._SubParsersAction | argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    p = (
        parent
        if isinstance(parent, argparse.ArgumentParser)
        else parent.add_parser("run", help="Run batch OCR on a directory or file")
    )

    p.add_argument("-i", "--input-dir", type=Path, required=True, help="Input file or directory")
    p.add_argument(
        "-o",
        "--output-path",
        type=Path,
        required=True,
        help="Output .jsonl path (or directory for timestamped .jsonl)",
    )
    p.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help="Model ID or alias: lighton-0.8b, lighton-1b, lighton-4b, or any HF/OpenAI model ID",
    )
    p.add_argument(
        "--mode",
        choices=["plain", "grounding"],
        default="plain",
        help="LightOnOCR-3 mode: 'plain' (clean Markdown) or 'grounding' (Markdown + 0..1000 bboxes)",
    )
    p.add_argument("--prompt", default=None, help="Custom user prompt (overrides --mode prompt)")

    # Endpoint & engine
    p.add_argument(
        "--base-url",
        default=os.environ.get("PARAOCR_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI-compatible base URL (vLLM, llama-server, Ollama, Runpod)",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("PARAOCR_API_KEY", os.environ.get("OPENAI_API_KEY", "EMPTY")),
        help="Bearer API key (default: EMPTY)",
    )
    p.add_argument(
        "--managed-vllm",
        action="store_true",
        help="Automatically spawn and shut down a local `vllm serve` process for this run",
    )

    # Concurrency & rendering
    p.add_argument(
        "-c", "--concurrency", type=int, default=16, help="Max concurrent VLM requests (default: 16)"
    )
    p.add_argument("-w", "--workers", type=int, default=None, help="CPU worker processes for PDF rendering")
    p.add_argument("-d", "--dpi", type=int, default=200, help="PDF render DPI (default: 200)")
    p.add_argument(
        "--max-image-dim",
        type=int,
        default=1540,
        help="Cap rendered image longest edge in pixels (default: 1540 for LightOnOCR-3)",
    )
    p.add_argument("--image-format", choices=["jpeg", "png"], default="jpeg", help="In-memory image encoding")
    p.add_argument("--max-tokens", type=int, default=4096, help="Max output tokens per page")
    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (default: 0.2)")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-page HTTP timeout in seconds")

    # Fast-path & filtering
    p.add_argument(
        "--no-native-text", action="store_true", help="Always OCR PDFs even if embedded text exists"
    )
    p.add_argument(
        "--vi-dict", action="store_true", help="Enable Vietnamese dictionary check on native PDF text"
    )
    p.add_argument(
        "--ignore-keyword",
        action="append",
        dest="ignore_keywords",
        default=[],
        help="Skip filenames matching keyword",
    )

    # Resume & outputs
    p.add_argument("--force-rerun", action="store_true", help="Ignore SQLite checkpoint state and reprocess")
    p.add_argument("--state-db", type=Path, default=None, help="Path to SQLite WAL checkpoint DB")
    p.add_argument("--error-log-path", type=Path, default=None, help="Path to error log JSONL")
    p.add_argument("--no-markdown", action="store_true", help="Do not export per-document .md files")
    p.add_argument("--markdown-dir", type=Path, default=None, help="Directory for exported .md files")
    p.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    _add_vllm_args(p)
    return p


def _build_serve_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    p = subparsers.add_parser("serve", help="Start `vllm serve` with LightOnOCR-3 consumer-GPU defaults")
    p.add_argument(
        "model",
        nargs="?",
        default=DEFAULT_MODEL,
        help="Model ID or alias (default: lightonai/LightOnOCR-3-0.8B)",
    )
    p.add_argument("--dry-run", action="store_true", help="Print the `vllm serve` command without running it")
    _add_vllm_args(p)
    return p


def _build_bench_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    p = subparsers.add_parser(
        "bench",
        help="Benchmark OCR accuracy (CER, median CER, WER, median WER, bagF1) and throughput",
    )
    p.add_argument(
        "-d",
        "--dataset-dir",
        type=Path,
        required=True,
        help="Directory of test PDFs/images (with sibling .txt/.md ground truth or --gt-dir)",
    )
    p.add_argument("--gt-dir", type=Path, default=None, help="Optional separate ground-truth directory")
    p.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help="Model ID or alias (lighton-0.8b, lighton-1b, lighton-4b, or any model ID)",
    )
    p.add_argument("--mode", choices=["plain", "grounding"], default="plain", help="LightOnOCR-3 mode")
    p.add_argument("--prompt", default=None, help="Optional custom prompt (e.g. for Nemotron-3.5-Parse)")
    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (default: 0.2)")
    p.add_argument(
        "--base-url",
        default=os.environ.get("PARAOCR_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI-compatible base URL",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("PARAOCR_API_KEY", os.environ.get("OPENAI_API_KEY", "EMPTY")),
        help="Bearer API key",
    )
    p.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Score an existing `paraocr run` JSONL file offline without calling the VLM server",
    )
    p.add_argument("--managed-vllm", action="store_true", help="Auto-spawn & stop local `vllm serve`")
    p.add_argument("-c", "--concurrency", type=int, default=16, help="Max concurrent VLM requests")
    p.add_argument("--dpi", type=int, default=200, help="PDF render DPI (default: 200)")
    p.add_argument("--max-image-dim", type=int, default=1540, help="Cap longest image edge (default: 1540)")
    p.add_argument(
        "--raw-text",
        action="store_true",
        help="Compare raw strings without stripping Markdown formatting",
    )
    p.add_argument(
        "--no-baseline",
        action="store_true",
        help="Omit published ProtonX Aug 2026 Vietnamese OCR baseline rows from the table",
    )
    p.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to save full per-file & aggregate benchmark JSON",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    _add_vllm_args(p)
    return p


def _build_webui_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    p = subparsers.add_parser("webui", help="Launch the minimal paraOCR v3 Web UI (Gradio)")
    p.add_argument("--server-name", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    p.add_argument("--server-port", type=int, default=7860, help="Port to bind (default: 7860)")
    p.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    p.add_argument(
        "--base-url",
        default=os.environ.get("PARAOCR_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="Default OpenAI-compatible VLM endpoint shown in the UI",
    )
    p.add_argument("--model", default=DEFAULT_MODEL, help="Default model shown in the UI")
    p.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging, Gradio debug traces, and Web UI telemetry tab",
    )
    return p


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="paraocr",
        description="paraOCR v3 — High-throughput async batch OCR with LightOnOCR-3 & vLLM",
    )
    subparsers = parser.add_subparsers(dest="command")
    _build_run_parser(subparsers)
    _build_serve_parser(subparsers)
    _build_bench_parser(subparsers)
    _build_webui_parser(subparsers)

    if argv is None:
        argv = sys.argv[1:]

    # Backward-compatible shortcut: `paraocr -i ./docs -o ./out.jsonl`
    if argv and argv[0] not in {"run", "serve", "bench", "webui", "-h", "--help"}:
        legacy = argparse.ArgumentParser(add_help=False)
        _build_run_parser(legacy)
        try:
            ns = legacy.parse_args(argv)
            ns.command = "run"
            return ns
        except SystemExit:
            pass

    return parser.parse_args(argv)


def _vllm_cfg_from_args(args: argparse.Namespace, managed: bool = False) -> VLLMServerConfig:
    return VLLMServerConfig(
        managed=managed,
        host=args.vllm_host,
        port=args.vllm_port,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        tensor_parallel_size=args.tensor_parallel_size,
        quantization=args.quantization,
        trust_remote_code=args.trust_remote_code,
        enforce_eager=args.enforce_eager,
        enable_prefix_caching=args.enable_prefix_caching,
        extra_args=list(args.vllm_extra_args or []),
    )


def _cmd_run(args: argparse.Namespace) -> int:
    _configure_logging(args.verbose)
    output_path = _normalize_output_path(args.output_path)

    render_cfg = RenderConfig(
        dpi=args.dpi,
        max_image_dim=args.max_image_dim,
        image_format=args.image_format,
        enable_native_text_fastpath=not args.no_native_text,
        use_vi_dictionary=args.vi_dict,
    )
    if args.workers is not None:
        render_cfg.cpu_workers = max(1, args.workers)

    inf_cfg = InferenceConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        model=resolve_model_name(args.model),
        mode=args.mode,
        custom_prompt=args.prompt,
        concurrency=max(1, args.concurrency),
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout_seconds=args.timeout,
    )
    vllm_cfg = _vllm_cfg_from_args(args, managed=args.managed_vllm)

    cfg = OCRConfig(
        input_dir=args.input_dir,
        output_path=output_path,
        state_db_path=args.state_db,
        error_log_path=args.error_log_path,
        ignore_keywords=args.ignore_keywords or [],
        force_rerun=args.force_rerun,
        export_markdown=not args.no_markdown,
        markdown_output_dir=args.markdown_dir,
        render=render_cfg,
        inference=inf_cfg,
        vllm=vllm_cfg,
    )

    pipeline = OCRPipeline(cfg)
    stats = pipeline.run()
    print(
        f"\nDone in {stats.wall_seconds:.2f}s | {stats.pages_per_second:.2f} pages/s | "
        f"OCR files: {stats.files_ocr}, Native: {stats.files_native_text}, "
        f"Skipped: {stats.files_skipped_completed}, Failed: {stats.files_failed}\n"
        f"Output: {cfg.output_path}"
    )
    return 1 if stats.files_failed > 0 and stats.files_ocr == 0 and stats.files_native_text == 0 else 0


def _cmd_serve(args: argparse.Namespace) -> int:
    model = resolve_model_name(args.model)
    vllm_cfg = _vllm_cfg_from_args(args, managed=True)
    cmd = build_vllm_command(model, vllm_cfg)
    print(" ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.call(cmd)


def _cmd_bench(args: argparse.Namespace) -> int:
    import json

    _configure_logging(args.verbose)
    vllm_cfg = _vllm_cfg_from_args(args, managed=args.managed_vllm)
    summary = run_benchmark(
        args.dataset_dir,
        gt_dir=args.gt_dir,
        model=args.model,
        mode=args.mode,
        custom_prompt=args.prompt,
        temperature=args.temperature,
        base_url=args.base_url,
        api_key=args.api_key,
        concurrency=max(1, args.concurrency),
        dpi=args.dpi,
        max_image_dim=args.max_image_dim,
        strip_markdown=not args.raw_text,
        predictions_jsonl=args.predictions,
        vllm=vllm_cfg,
    )
    print("\n" + format_leaderboard_markdown([summary], include_protonx_baseline=not args.no_baseline))
    if len(summary.by_category) > 1 or (
        len(summary.by_category) == 1 and summary.by_category[0].group != "default"
    ):
        print("\n" + format_group_breakdown_markdown(summary.by_category, "Breakdown by Document Category"))
    if len(summary.by_format) > 1:
        print("\n" + format_group_breakdown_markdown(summary.by_format, "Breakdown by File Format"))
    print(
        f"\nEvaluated {summary.files_evaluated} files "
        f"(failed={summary.files_failed}, stability={summary.cer_stability_ratio:.2f}x)."
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(summary.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved detailed report to {args.report_json}")
    return 0


def _cmd_webui(args: argparse.Namespace) -> int:
    try:
        from .webui import launch_webui
    except ImportError as exc:
        raise SystemExit(
            f"Web UI requires Gradio. Install with: uv pip install 'paraOCR[webui]' ({exc})"
        ) from exc

    _configure_logging(args.debug)
    launch_webui(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        default_base_url=args.base_url,
        default_model=resolve_model_name(args.model),
        debug=args.debug,
    )
    return 0


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.command == "run":
        sys.exit(_cmd_run(args))
    if args.command == "serve":
        sys.exit(_cmd_serve(args))
    if args.command == "bench":
        sys.exit(_cmd_bench(args))
    if args.command == "webui":
        sys.exit(_cmd_webui(args))

    print(
        "Usage:\n"
        "  paraocr run   -i <input_dir> -o <output.jsonl> [--managed-vllm | --base-url URL]\n"
        "  paraocr serve [lighton-0.8b | lighton-4b | model_id]\n"
        "  paraocr bench -d <dataset_dir> [--gt-dir DIR | --predictions results.jsonl]\n"
        "  paraocr webui [--server-port 7860]"
    )
    sys.exit(2)


def webui_entry() -> None:
    main(["webui"])


if __name__ == "__main__":
    main()
