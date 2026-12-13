# paraOCR v3

**High-throughput async batch OCR for consumer GPUs, powered by LightOnOCR-3 and vLLM / OpenAI-compatible VLM servers.**

`paraOCR` v3 modernizes batch document OCR for the late-2026 VLM landscape:
- **End-to-end VLM OCR with LightOnOCR-3** (`0.8B` / `1B` / `4B`) — plus presets for **PaddleOCR-VL-1.6**, **Nemotron-3.5-Parse**, and any OpenAI-compatible VLM.
- **Continuous-batching architecture**: a single `vllm serve` (or `llama-server`) instance owns the GPU via PagedAttention / slot-based batching, fed by a bounded `asyncio` streaming client (`--concurrency 16..64`).
- **Flat-RAM streaming**: `ProcessPoolExecutor` renders PDF pages via PyMuPDF directly to in-memory JPEG/PNG bytes (capped to LightOnOCR-3's `1540px` longest edge) into a bounded `asyncio.Queue`.
- **Crash-safe SQLite WAL resume**: atomic page-level checkpointing lets you `Ctrl+C` and resume massive corpora without re-running finished pages.
- **Built-in stratified benchmark (`paraocr bench`)**: measures CER, Median CER, WER, Median WER, bagF1, and throughput with per-category and per-file-format attribution.
- **Zero-bloat install**: core client only requires `httpx`, `pymupdf`, `pillow`, and `tqdm` (no forced PyTorch/OpenCV install).

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phuocnguyen90/paraOCR/blob/main/paraOCR_WebUI.ipynb)

| Rendered Financial Statement (`Preview`) | Complex Regulatory Table (`Raw HTML`) |
| :---: | :---: |
| ![paraOCR v3.1 Web UI — Financial Statement Preview](assets/demo_webui_v3.jpg) | ![paraOCR v3.1 Web UI — Customs HS-Code Table HTML](assets/demo_webui_raw_html.jpg) |

<p align="center">
  <em>paraOCR v3.1 Document Workbench (<code>EN / VI</code>): side-by-side verification of stamped Vietnamese financial &amp; regulatory documents (<code>LightOnOCR-3-0.8B</code>) with smart MD/HTML preview and one-click Word (<code>.docx</code>), Excel (<code>.xlsx</code>), Markdown, and <code>.jsonl</code> exports.</em>
</p>

---

## Late-2026 Consumer GPU Benchmark (RTX 3060 12 GB)

Evaluated on a **25-page stratified Vietnamese slice** of [`GreenNode/VieDocOCR-Benchmark`](https://huggingface.co/datasets/GreenNode/VieDocOCR-Benchmark) (**5 categories × 5 pages**, across **10 `.pdf`**, **10 `.png`**, and **5 `.jpg`**; `vllm 0.35.0`, `--enforce-eager`, 0 failures). Full report and per-category/per-format breakdowns in [tests/benchmark.md](tests/benchmark.md).

| Model | Params | Inference Time (25p) | CER ↓ | Median CER ↓ | WER ↓ | Median WER ↓ | bagF1 ↑ | Stability |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lightonai/LightOnOCR-3-0.8B`** | 0.8B | 49 s (`0.51 p/s`) | **0.161** | **0.092** | **0.205** | **0.109** | **0.856** | 1.74× |
| **`PaddlePaddle/PaddleOCR-VL-1.6`** | 0.9B | **41 s** (`0.61 p/s`) | 0.180 | 0.155 | 0.309 | 0.227 | 0.785 | 1.16× |
| **`nvidia/Nemotron-3.5-Parse`** | ~0.9B | 45 s (`0.56 p/s`) | 0.223 | 0.228 | 0.359 | 0.366 | 0.761 | **0.98×** |
| **`opendatalab/MinerU2.5-2509-1.2B`** *(1-pass)* | 1.2B | 126 s (`0.20 p/s`) | 2.918 | 0.368 | 3.642 | 0.883 | 0.175 | 7.92× |

- **Warm CUDA-graph peak (RTX 3060 12 GB):** With a warm `paraocr serve lighton-0.8b --max-num-seqs 24` server (no `--enforce-eager`), `LightOnOCR-3-0.8B` runs the 25-page batch in **17.90 s (`1.40 pages/s`, `930 tok/s` decode)** — **2.7× faster than v2.2 EasyOCR** (`0.52 p/s`) and **1.65× faster than v2.2 Tesseract** (`0.85 p/s`).
- **Best all-rounder for Vietnamese:** `lighton-0.8b` wins 4 of 5 categories (`meddies_table` 0.052 WER, `mdpvi_digital` 0.162 WER, `mdpvi_mixed` 0.235 WER, `handwriting` 0.515 WER) in just 1.63 GiB VRAM.
- **Fastest / best clean prose:** `paddleocr-vl-1.6` is fastest overall (0.61 p/s); `nemotron-3.5-parse` leads clean printed prose (`0.028` WER / `0.006` CER) and is ideal for English/European pipelines.

---

## Zero-Setup Launch (Recommended for Stability)

### Option A: Docker Compose (Windows & Linux — Pinned Dependencies)
Avoid CUDA toolkit, Python, and PyTorch version conflicts entirely. Run the hardware auto-detector (picks `gpu-vllm`, `gpu-llama`, or `cpu` automatically):

```bash
git clone https://github.com/phuocnguyen90/paraOCR.git
cd paraOCR

# Linux / macOS / WSL2
./scripts/start.sh

# Windows (PowerShell + Docker Desktop)
.\scripts\start.ps1
```

Or pick a profile explicitly:
```bash
docker compose --profile gpu-vllm up --build   # NVIDIA Ampere+ (RTX 30xx/40xx/50xx, L4, A100; >=8 GB VRAM)
docker compose --profile gpu-llama up --build  # Any NVIDIA GPU (incl. Turing T4 / RTX 20xx / GTX 16xx; >=4 GB VRAM)
docker compose --profile cpu up --build        # CPU-only laptop (Q4_K_M, ~1.3 GiB RAM)
```
Then open **http://localhost:7860** (Gradio Web UI with smart MD/HTML preview, grounding overlays, and Debug telemetry).

### Option B: Google Colab (Free Tier T4 / L4 / A100)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phuocnguyen90/paraOCR/blob/main/paraOCR_WebUI.ipynb)

Select **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. The notebook automatically uses pinned CUDA `llama-server` (`b13171`, `Q4_K_M` or `Q8_0`, `-np 8`) on T4 and `vLLM` on L4/A100.

---

## Native Installation (Clone & Replicate)

Requires **Python 3.11+**. Recommended with [`uv`](https://docs.astral.sh/uv/) (standard `pip` also works):

```bash
git clone https://github.com/phuocnguyen90/paraOCR.git
cd paraOCR

# Create virtual environment
uv venv --python 3.12
source .venv/bin/activate

# Option 1: Lean client only (connects to an external vLLM, llama-server, Ollama, or Runpod endpoint)
uv pip install -e .

# Option 2: Client + local vLLM serving (Linux/WSL2 with NVIDIA GPU)
uv pip install -e ".[vllm]"

# Option 3: Everything (vLLM + Gradio Web UI + HF benchmark loader)
uv pip install -e ".[all]"
```

With standard `pip`:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[vllm]"
```

### Environment Variables (Optional)
Copy `.env.example` to `.env` if you want faster HuggingFace weight downloads or gated benchmark access:
```bash
cp .env.example .env
# Edit .env and set HF_TOKEN=...
```

> **Consumer GPU note (no CUDA dev toolkit / `nvcc`):** `paraocr`'s managed vLLM launcher automatically sets `VLLM_USE_FLASHINFER_SAMPLER=0` when `nvcc` is not on `PATH` and caps LightOnOCR-3/Qwen vision encoder cache to `1540×1540` (`max_pixels=2371600`, `video=0`).

---

## Quickstart

### 1. One-Command Managed vLLM Run
Let `paraocr` spawn `vllm serve`, wait for `/health`, stream all documents, and shut down cleanly:

```bash
# Plain mode (clean Markdown + tables + LaTeX)
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b --managed-vllm -c 16

# Grounding mode (Markdown + [0..1000] layout bounding boxes)
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b --mode grounding --managed-vllm -c 16
```

### 2. Dedicated Server + Client (Best for Repeated Runs)
```bash
# Terminal 1: start vLLM tuned for consumer GPUs
paraocr serve lighton-0.8b --gpu-memory-utilization 0.85 --max-num-seqs 24

# Terminal 2: stream documents against it
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b -c 16
```

### 3. Using `llama.cpp` (`llama-server`) or Any External Endpoint
```bash
# Start llama-server with LightOnOCR-3 GGUF + mmproj (CPU or GPU)
llama-server \
  -m ./LightOnOCR-3-0.8B.Q4_K_M.gguf \
  --mmproj ./LightOnOCR-3-0.8B.mmproj-q8_0.gguf \
  --reasoning-format none \
  --port 8000 -np 4 -fa on

# Point paraOCR at it
paraocr run -i ./my_docs -o ./results.jsonl \
  --base-url http://127.0.0.1:8000/v1 \
  --model LightOnOCR-3-0.8B \
  -c 8
```

### 4. Model Presets
| Alias (`--model`) | HuggingFace Repo | Notes |
| :--- | :--- | :--- |
| `lighton-0.8b` *(default)* | `lightonai/LightOnOCR-3-0.8B` | Best Vietnamese/multilingual balance on 12 GB GPUs |
| `lighton-1b` | `lightonai/LightOnOCR-3-1B` | Legacy LightOnOCR-2 architecture compatibility |
| `lighton-4b` | `lightonai/LightOnOCR-3-4B` | Highest fidelity on 16–24 GB GPUs |
| `paddleocr-vl-1.6` | `PaddlePaddle/PaddleOCR-VL-1.6` | Fastest 0.9B VLM; pass `--prompt "OCR:" --temperature 0` |
| `nemotron-3.5-parse` | `nvidia/Nemotron-3.5-Parse` | Pass `--trust-remote-code --temperature 0 --prompt '</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>'` |
| `mineru2.5` | `opendatalab/MinerU2.5-2509-1.2B` | Pass `--prompt $'\nText Recognition:' --temperature 0` |

---

## Benchmarking (`paraocr bench`)

Measure **CER**, **Median CER**, **WER**, **Median WER**, **bagF1**, **stability**, and **throughput** with automatic **per-category** (subfolder) and **per-file-format** (`.pdf`/`.png`/`.jpg`) attribution:

```bash
# Optional: pull a 25-page stratified slice from GreenNode/VieDocOCR-Benchmark (requires HF_TOKEN in .env)
set -a && source .env && set +a
python scripts/fetch_viedococr_slice.py

# Run benchmark with managed vLLM
paraocr bench -d ./datasets/viedococr_stratified --model lighton-0.8b --managed-vllm --report-json ./bench.json

# Or score an existing `paraocr run` JSONL file offline
paraocr bench -d ./datasets/viedococr_stratified --predictions ./results.jsonl
```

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

```bash
paraocr webui --base-url http://127.0.0.1:8000/v1 --model lighton-0.8b
```

---

## Development & Tests

```bash
uv pip install -e ".[dev]"
pytest -v
ruff check src scripts tests/test_paraocr_v3.py
```

See [CHANGELOG.md](CHANGELOG.md) for the full v3.0.0 migration summary.

## License

MIT License.
