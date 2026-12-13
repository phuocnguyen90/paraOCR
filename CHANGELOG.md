# Changelog

All notable changes to `paraOCR` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.1.0] - 2026-12-13

### Added
- **2026 Document Workbench Web UI (`paraocr.webui`)**:
  - Redesigned Gradio 5+/6+ interface with restrained slate/cobalt palette (`Inter` + `JetBrains Mono`, tabular numerals for financial columns, light/dark OS support, zero legacy orange defaults).
  - Compact top application bar with live `/v1/models` engine health indicator and automatic model discovery on page load.
  - Collapsible **Engine & Advanced Settings** accordion keeping the primary workflow (`Upload → Run OCR → Export`) clean and uncluttered.
  - **`Prev` / `Page N / M` / `Next`** toolbar with 50/50 side-by-side Source Page + tabbed Inspector (`Preview`, `Raw`, `Tables (CSV)`, `Grounding`, `Telemetry`).
- **Smart MD/HTML Renderer & XSS Sanitizer**:
  - Auto-detects `html`, `markdown`, and `mixed` OCR output; renders HTML `<table>` (including truncated/unclosed tables and inline Markdown inside `<td>`), ragged GFM pipe tables, and `![image](...)` placeholders cleanly.
- **User-Facing Exports (`paraocr.exports`)**:
  - One-click **Microsoft Word (`.docx` / `.zip`)** (zero-dependency OOXML generator with headings, bold/italic, bordered Word tables, and page breaks), **Microsoft Excel (`.xlsx`)** (zero-dependency multi-sheet OOXML workbook with frozen headers and auto-sized columns), **Markdown (`.md` / `.zip`)**, and **Excel-ready UTF-8-BOM CSV Tables** alongside structured `.jsonl`.
- **Stability-First Docker Compose & Hardware Auto-Detect Launchers**:
  - Added `Dockerfile`, 3-profile `docker-compose.yml` (`gpu-vllm`, `gpu-llama`, `cpu`), and 1-command auto-detect scripts (`scripts/start.sh` for Linux/macOS/WSL2, `scripts/start.ps1` for Windows PowerShell).
  - Added `--debug` flag to `paraocr webui` + `Telemetry` tab, and automatic 1-token CUDA JIT warmup + pinned `llama.cpp` `b13171` in `paraOCR_WebUI.ipynb`.

---

## [3.0.1] - 2026-12-12

### Added
- **Hardware-aware GPU auto-tuning (`paraocr.vllm_launcher`)**: Detects CUDA compute capability via `nvidia-smi`; on Turing GPUs (e.g. Google Colab Free T4 `sm_75`, RTX 20xx), automatically sets `--dtype half` (FP16) and selects `LightOnOCR-3-1B` (standard Transformer, avoiding Qwen3.5 `GDN_ATTN` Triton `ptxas` stalls on `sm_75`).
- **Modernized Colab Notebook (`paraOCR_WebUI.ipynb`)**: Replaced the legacy v2.2 EasyOCR notebook with a 3-cell v3 quickstart supporting Colab T4 / L4 / A100 and Gradio Web UI `--share`.
- **`llama-server` Qwen3.5 fallback**: Automatically falls back from `message.content` to `message.reasoning_content` in `AsyncVLMClient`, plus added `llama.cpp` GGUF CPU continuous-batching (`-np 4`) benchmarks to `tests/benchmark.md`.

---

## [3.0.0] - 2026-12-11

### Overview
Complete architectural modernization of `paraOCR` for the late-2026 Vision-Language Model (VLM) OCR landscape (**LightOnOCR-3**, **PaddleOCR-VL-1.6**, **Nemotron-3.5-Parse**) and continuous-batching inference engines (**vLLM 0.35+** and **`llama.cpp` `llama-server`**).

### Added
- **Unified Async VLM Client (`paraocr.vlm_client.AsyncVLMClient`)**: High-throughput `httpx.AsyncClient` targeting any OpenAI-compatible `/v1/chat/completions` server (`vllm serve`, `llama-server`, Ollama, Runpod, Modal) with connection pooling and exponential-backoff retries.
- **LightOnOCR-3 First-Class Support**:
  - Model presets: `lighton-0.8b` (`lightonai/LightOnOCR-3-0.8B`), `lighton-1b`, `lighton-4b`, plus `paddleocr-vl-1.6`, `nemotron-3.5-parse`, and `mineru2.5`.
  - Dual operational modes: `--mode plain` (clean Markdown, tables, LaTeX) and `--mode grounding` (structured `[0..1000]` bounding boxes via `![label](x1,y1,x2,y2)`).
  - Grounding parser and PIL bounding-box overlay renderer (`paraocr.grounding`).
- **Managed vLLM Launcher (`paraocr.vllm_launcher.ManagedVLLMServer` & `paraocr serve`)**:
  - Automatically configures consumer-GPU flags (`--limit-mm-per-prompt`, `--mm-processor-cache-gb 0`, `--no-enable-prefix-caching`, `--max-model-len`, `--max-num-seqs`, and `--mm-encoder-tp-mode data` for multi-GPU rigs).
  - Caps Qwen3.5-VL / LightOnOCR-3 vision encoder cache to `1540×1540` (`max_pixels=2371600`, `video=0`) to avoid 16k-token warmup overhead on 12 GB GPUs.
  - Auto-sets `VLLM_USE_FLASHINFER_SAMPLER=0` when `nvcc` is not present on `PATH`.
- **Bounded Async Streaming Pipeline (`paraocr.pipeline.OCRPipeline`)**:
  - Overlaps CPU PDF rendering (`ProcessPoolExecutor` + modern `pymupdf` → in-memory JPEG/PNG bytes capped to `1540px` longest edge) with concurrent VLM inference via a bounded `asyncio.Queue` for flat RAM usage.
  - Preserves born-digital PDF native-text fast-path with optional Vietnamese dictionary quality check.
- **SQLite WAL Checkpoint Store (`paraocr.state.StateStore`)**: Atomic page-level and file-level resume replacing disk PNG/JSON manifest caches.
- **Stratified OCR Benchmark Harness (`paraocr bench` & `paraocr.benchmark`)**:
  - Computes **CER**, **Median CER**, **WER**, **Median WER**, **bagF1**, **Mean/Median stability ratio**, and **throughput (`pages/s`)** with Unicode NFC normalization for Vietnamese diacritics.
  - Automatic per-category (subfolder) and per-file-format (`.pdf`/`.png`/`.jpg`) WER attribution tables, built-in ProtonX Aug 2026 baselines, and offline JSONL scoring (`--predictions`).
  - Added `scripts/fetch_viedococr_slice.py` and 4-model RTX 3060 benchmark report in `tests/benchmark.md`.
- **Minimal Gradio 5+ Web UI (`paraocr webui`)**: Side-by-side page preview with LightOnOCR-3 grounding bounding-box overlays, rendered Markdown/LaTeX, raw Markdown, and grounding JSON tabs (with zip-slip-safe ZIP extraction).

### Changed
- **Packaging & Dependencies**: Migrated from `setup.py` + `requirements.txt` to Hatchling `pyproject.toml` (Python `>=3.11`). Core install now requires only `httpx`, `pymupdf`, `pillow`, and `tqdm`; heavy stacks moved to optional extras (`[vllm]`, `[webui]`, `[bench]`, `[all]`, `[dev]`).
- **Output Format**: Upgraded default per-document export from `.txt` to Markdown (`.md`) alongside enriched `.jsonl` records (including per-page token usage, timings, and grounding boxes).

### Removed (Breaking Changes from v2.2)
- Removed legacy multi-process in-process GPU workers (`gpu_worker.py`, `parallel.py`, `processors.py`, `pdf_processor.py`) and legacy OCR backends (`easyocr`, `paddleocr`, `tesseract`, `vietocr`).
- Removed obsolete `setup.py`, `MANIFEST.in`, `requirements.txt`, `src/Dockerfile.gpu`, and `src/docker-compose.yml`.

---

## [2.2.0] - 2025-09-19

### Summary
Final stable release of the classical multi-process CPU/GPU OCR architecture (`EasyOCR`, `PaddleOCR`, `Tesseract`, `VietOCR`).

### Highlights (v2.0 – v2.2)
- **Parallel CPU/GPU Architecture**: Separate `spawn` pools for PyMuPDF page rendering (`--workers`) and concurrent GPU OCR workers (`--gpu-workers`, `--gpu-batch-size`).
- **Pluggable Classical Backends**: Added EasyOCR, PaddleOCR, Tesseract, and VietOCR adapters with flexible JSON / `key=value` `--ocr-backend-kwargs` parsing and GPU initialization fixes.
- **Gradio 4 Web UI & Colab Support**: Launched `paraocr webui` with live log streaming, progress bar, ZIP auto-expansion, and Google Colab notebook (`paraOCR_WebUI.ipynb`).
- **Disk Render & Page Caching**: Added manifest + PNG/TXT caching, native PDF text quality checks (`vi_full.txt`), and performance/error JSONL logging.
- **Classical OCR Benchmarks**: Achieved **~2.61×** speedup over vanilla Tesseract, **~1.56×** over vanilla EasyOCR, and **~1.05×** over vanilla PaddleOCR on a 10-file (~60-page) Vietnamese/English dataset (preserved in `tests/benchmark.md`).
- **v2.2.0 Fix**: Resolved GPU batching and draining race conditions in `parallel.py` and `processors.py`.
