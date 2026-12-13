# paraOCR v3.1 — Quickstart & Operations Guide

**English** · [Tiếng Việt](QUICKSTART.vi.md) · [Back to README](../README.md)

---

## 1. Docker Compose (Recommended for Fresh Windows & Linux)

Docker isolates `vLLM`, `llama.cpp`, CUDA runtimes, and Python dependencies so you never hit driver/toolkit/wheel conflicts.

### One-Command Hardware Auto-Detect
```bash
git clone https://github.com/phuocnguyen90/paraOCR.git
cd paraOCR

# Linux / macOS / WSL2
./scripts/start.sh

# Windows (PowerShell + Docker Desktop)
.\scripts\start.ps1
```
The launcher checks `nvidia-smi` and picks the right profile automatically:
- **Ampere+ GPU (`sm_80+`, ≥ 7.5 GB VRAM)** → `gpu-vllm` (`vllm/vllm-openai:v0.35.0`)
- **Any other NVIDIA GPU (`sm_75+`, e.g. T4 / RTX 20xx / GTX 16xx)** → `gpu-llama` (`llama.cpp:server-cuda`)
- **No NVIDIA GPU** → `cpu` (`llama.cpp:server`, ~1.3 GiB RAM)

### Explicit Profiles
```bash
docker compose --profile gpu-vllm up --build   # RTX 30xx/40xx/50xx, L4, A100
docker compose --profile gpu-llama up --build  # Any NVIDIA GPU (sm_75+, >=4 GB VRAM)
docker compose --profile cpu up --build        # CPU-only laptop (Q4_K_M)
```
Open **http://localhost:7860** to launch the `EN / VI` Document Workbench with one-click **Word (`.docx`)**, **Excel (`.xlsx`)**, **Markdown (`.md`)**, and **`.jsonl`** exports.

---

## 2. Google Colab (Free Tier T4 / L4 / A100)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phuocnguyen90/paraOCR/blob/main/paraOCR_WebUI.ipynb)

1. Click **Runtime → Change runtime type → T4 GPU**.
2. Click **Runtime → Run all**.
   - **Cell 1** detects your GPU (`sm_75` T4 → installs lean `paraOCR` + pinned CUDA `llama-server` `b13171` + `LightOnOCR-3-0.8B` `Q8_0`; L4/A100 → installs `vLLM`).
   - **Cell 2** starts the local inference server (`8,192` ctx/slot) and runs a 1-token CUDA JIT warmup so your first upload is instant.
   - **Cell 3** launches the public Gradio Workbench link (`--debug` enabled).

---

## 3. Native Installation (`uv` / `pip`)

Requires **Python 3.11+**.

```bash
git clone https://github.com/phuocnguyen90/paraOCR.git
cd paraOCR

uv venv --python 3.12
source .venv/bin/activate

# Option A: Lean client only (external vLLM / llama-server / Ollama / Runpod)
uv pip install -e .

# Option B: Client + Web UI (Windows / Linux / macOS)
uv pip install -e ".[webui]"

# Option C: Client + local vLLM serving (Linux / WSL2 with NVIDIA GPU)
uv pip install -e ".[vllm]"

# Option D: Everything (vLLM + Web UI + Benchmark tools)
uv pip install -e ".[all]"
```

Optional `.env` for faster Hugging Face downloads or gated benchmark datasets:
```bash
cp .env.example .env
# Set HF_TOKEN=... inside .env
```

> **No CUDA dev toolkit (`nvcc`)?** `paraocr`'s managed vLLM launcher automatically sets `VLLM_USE_FLASHINFER_SAMPLER=0` and caps LightOnOCR-3/Qwen vision cache to `1540×1540` (`max_pixels=2371600`, `video=0`).

---

## 4. CLI Usage

### Managed vLLM (Single Command)
```bash
# Plain mode (fast Markdown, HTML tables & LaTeX)
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b --managed-vllm -c 16

# Grounding mode (Markdown + [0..1000] layout bounding boxes)
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b --mode grounding --managed-vllm -c 16
```

### Dedicated Server + Client (Best for Repeated Batches)
```bash
# Terminal 1: start warm vLLM server
paraocr serve lighton-0.8b --gpu-memory-utilization 0.85 --max-num-seqs 24

# Terminal 2: stream documents against it
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b -c 16
```

### Using `llama-server` (CPU or Any GPU)
```bash
llama-server \
  -m ./LightOnOCR-3-0.8B.Q4_K_M.gguf \
  --mmproj ./LightOnOCR-3-0.8B.mmproj-q8_0.gguf \
  --reasoning-format none \
  --port 8000 -c 32768 -np 4 -fa on

paraocr run -i ./my_docs -o ./results.jsonl \
  --base-url http://127.0.0.1:8000/v1 \
  --model LightOnOCR-3-0.8B -c 8
```

### Launch Web UI
```bash
paraocr webui --base-url http://127.0.0.1:8000/v1 --model lighton-0.8b --debug
```

---

## 5. Model Presets

| Alias (`--model`) | Hugging Face Repo | Notes |
| :--- | :--- | :--- |
| `lighton-0.8b` *(default)* | `lightonai/LightOnOCR-3-0.8B` | Best Vietnamese/multilingual accuracy on 12 GB GPUs |
| `lighton-1b` | `lightonai/LightOnOCR-3-1B` | Standard Transformer (LightOnOCR-2 compatible) |
| `lighton-4b` | `lightonai/LightOnOCR-3-4B` | Highest fidelity on 16–24 GB GPUs |
| `paddleocr-vl-1.6` | `PaddlePaddle/PaddleOCR-VL-1.6` | Fast 0.9B VLM; pass `--prompt "OCR:" --temperature 0` |
| `nemotron-3.5-parse` | `nvidia/Nemotron-3.5-Parse` | Pass `--trust-remote-code --temperature 0 --prompt '</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>'` |
| `mineru2.5` | `opendatalab/MinerU2.5-2509-1.2B` | Pass `--prompt $'\nText Recognition:' --temperature 0` |

---

## 6. Benchmarking (`paraocr bench`) & Python API

```bash
# Run stratified benchmark with CER, WER, bagF1, per-category & per-format attribution
paraocr bench -d ./datasets/viedococr_stratified --model lighton-0.8b --managed-vllm --report-json ./bench.json

# Or score an existing results.jsonl offline
paraocr bench -d ./datasets/viedococr_stratified --predictions ./results.jsonl
```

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
        mode="plain",
        concurrency=16,
    ),
)
stats = run_pipeline(cfg)
print(f"Processed {stats.pages_processed} pages at {stats.pages_per_second:.2f} pages/s")
```

---

## 7. Development & Tests

```bash
uv pip install -e ".[dev]"
pytest -v
ruff check src tests/test_paraocr_v3.py tests/test_exports_xlsx_docx.py
```
