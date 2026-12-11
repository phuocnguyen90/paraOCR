# paraOCR v3

**High-throughput async batch OCR for local consumer GPUs, powered by LightOnOCR-3 and vLLM / OpenAI-compatible VLM servers.**

`paraOCR` v3 modernizes batch document OCR for the late-2026 VLM landscape:
- **End-to-end VLM OCR with LightOnOCR-3** (`0.8B` / `1B` / `4B`): clean Markdown, tables, LaTeX math, reading order—plus **`grounding` mode** with normalized `[0..1000]` bounding boxes, image descriptions, and chart-to-table extraction.
- **Continuous-batching architecture**: instead of spawning N heavyweight GPU worker processes with static batches, a single `vllm serve` (or `llama-server`) instance owns the GPU via PagedAttention / slot-based batching, fed by a bounded `asyncio` streaming client.
- **Flat-RAM streaming**: `ProcessPoolExecutor` renders PDF pages via PyMuPDF directly to in-memory JPEG/PNG bytes (capped to LightOnOCR-3's optimal `1540px` longest edge) into a bounded `asyncio.Queue`.
- **Crash-safe SQLite WAL resume**: atomic page-level checkpointing lets you `Ctrl+C` and resume massive corpora without re-running finished pages or corrupting JSONL outputs.
- **Born-digital PDF fast-path**: automatically detects clean embedded PDF text and skips VLM inference.
- **Zero-bloat install**: core client only needs `httpx`, `pymupdf`, `pillow`, and `tqdm` (no forced PyTorch/EasyOCR/OpenCV install).

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Installation

Using [`uv`](https://docs.astral.sh/uv/) (recommended, Python 3.11+):

```bash
# Core CLI + async OpenAI-compatible client (connects to vLLM, llama-server, Ollama, Runpod)
uv pip install -e .

# With local vLLM serving support
uv pip install -e ".[vllm]"

# With minimal Gradio 5+ Web UI (Markdown + grounding bounding-box overlay preview)
uv pip install -e ".[webui]"
```

---

## Quickstart

### 1. Serve LightOnOCR-3 with vLLM (Consumer GPU)

Start a local `vllm serve` instance tuned for 12–24 GB consumer GPUs (e.g., RTX 3060 / 4090 / 5090):

```bash
# Prints & launches `vllm serve` with --limit-mm-per-prompt, --mm-processor-cache-gb 0,
# --no-enable-prefix-caching, and consumer-GPU memory limits
paraocr serve lighton-0.8b

# Or for higher table/layout fidelity on 16-24 GB GPUs:
paraocr serve lighton-4b --max-num-seqs 16
```

Then run batch OCR against it:

```bash
# Plain mode (clean Markdown + tables + LaTeX)
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b --concurrency 16

# Grounding mode (Markdown + [0..1000] layout bounding boxes)
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b --mode grounding --concurrency 16
```

### 2. One-Command Managed vLLM Mode

Let `paraocr` automatically spawn `vllm serve`, wait for `/health`, stream all documents, and shut the server down cleanly when finished:

```bash
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b --managed-vllm --concurrency 16
```

### 3. Using `llama.cpp` (`llama-server`) or Any External Endpoint

Because `paraOCR` v3 uses a standard OpenAI-compatible `/v1/chat/completions` client, it works out of the box with **`llama.cpp` `llama-server`** (GGUF + `mmproj` with slot-based continuous batching `-np` and Flash Attention `-fa on`), Ollama, or remote Runpod/Modal endpoints:

```bash
# Start llama-server (example with LightOnOCR-3 GGUF + mmproj)
llama-server \
  -m ./LightOnOCR-3-0.8B-Q8_0.gguf \
  --mmproj ./mmproj-LightOnOCR-3-0.8B-F16.gguf \
  --port 8000 -np 8 -fa on

# Point paraOCR at it
paraocr run -i ./my_docs -o ./results.jsonl \
  --base-url http://127.0.0.1:8000/v1 \
  --model LightOnOCR-3-0.8B \
  --concurrency 8
```

You can also point `--model` + `--prompt` at any other multimodal VLM (e.g., `Qwen3.5-VL` for heavy Vietnamese or multilingual corpora).

---

## Python API

```python
from pathlib import Path
from paraocr import InferenceConfig, OCRConfig, RenderConfig, run_pipeline

cfg = OCRConfig(
    input_dir=Path("./my_docs"),
    output_path=Path("./results.jsonl"),
    render=RenderConfig(dpi=200, max_image_dim=1540),
    inference=InferenceConfig(
        base_url="http://127.0.0.1:8000/v1",
        model="lighton-0.8b",
        mode="grounding",
        concurrency=16,
    ),
)

stats = run_pipeline(cfg)
print(f"Processed {stats.pages_processed} pages at {stats.pages_per_second:.2f} pages/s")
```

---

## Web UI

Launch the minimal Gradio Web UI with side-by-side page preview, **LightOnOCR-3 grounding bounding-box overlays**, and rendered Markdown/LaTeX:

```bash
paraocr webui --base-url http://127.0.0.1:8000/v1 --model lighton-0.8b
```

---

## Benchmarking (ProtonX Vietnamese OCR Metrics)

See [tests/benchmark.md](tests/benchmark.md) for our late-2026 RTX 3060 (12 GB) benchmark comparing `LightOnOCR-3-0.8B` vs `nvidia/Nemotron-3.5-Parse` on the 12-file ProtonX Vietnamese PDF test set.

`paraOCR` includes a built-in `paraocr bench` harness matching the [ProtonX Vietnamese OCR benchmark](https://protonx.co/benchmark-thanhxuan.html) methodology (**CER**, **Median CER**, **WER**, **Median WER**, **bagF1**, **Mean/Median stability ratio**, and **throughput**), with Unicode NFC normalization for Vietnamese diacritics and automatic inclusion of the published Aug 2026 baselines (`ThanhXuan 0.6B`, `LightOnOCR-2`, `PaddleOCR-VL`, `Nemotron-Parse 2.0`):

```bash
# Run live benchmark against a directory of (doc.pdf/.png, doc.txt/.md) pairs
paraocr bench -d ./protonx_12files --model lighton-0.8b --base-url http://127.0.0.1:8000/v1

# Or score an existing `paraocr run` JSONL output offline + save per-file JSON report
paraocr bench -d ./protonx_12files --predictions ./results.jsonl --report-json ./bench_report.json
```

---

## Consumer-GPU Tuning Cheatsheet

| Hardware | Recommended Model | vLLM Flags | `--concurrency` |
| :--- | :--- | :--- | :--- |
| **12 GB VRAM** (RTX 3060 / 4070) | `lighton-0.8b` (BF16) or `lighton-4b` (GGUF via `llama-server`) | `--gpu-memory-utilization 0.88 --max-model-len 4096 --max-num-seqs 24` | `12–24` |
| **24 GB VRAM** (RTX 3090 / 4090) | `lighton-0.8b` or `lighton-4b` | `--gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 32` | `16–32` |
| **Dual Consumer GPUs** | `lighton-4b` | `--tensor-parallel-size 2` *(auto-enables `--mm-encoder-tp-mode data`)* | `32–64` |

---

## Output Format

Each line in `results.jsonl` is a document-level JSON object (and a `.md` file is exported alongside each document unless `--no-markdown` is set):

```json
{
  "source_path": "my_docs/contract.pdf",
  "total_pages": 2,
  "model": "lightonai/LightOnOCR-3-0.8B",
  "mode": "grounding",
  "method": "vlm_ocr",
  "wall_seconds": 0.84,
  "error": null,
  "markdown": "3.2 Model Variations\n\nIn Table 3 rows (A)...",
  "pages": [
    {
      "page_num": 0,
      "text": "3.2 Model Variations\n\nIn Table 3 rows (A)...",
      "method": "vlm_ocr",
      "grounding": [
        {"label": "title", "x1": 172, "y1": 703, "x2": 420, "y2": 720, "text": "3.2 Model Variations"}
      ]
    }
  ]
}
```

---

## License

MIT License.
