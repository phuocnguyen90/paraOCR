# paraOCR v3.1

**Private, high-throughput batch OCR for consumer hardware and cloud GPUs — powered by LightOnOCR-3, vLLM, and `llama.cpp`.**

**English** · [Tiếng Việt](README.vi.md) · [Quickstart Guide](docs/QUICKSTART.md) · [Benchmarks](tests/benchmark.md) · [Changelog](CHANGELOG.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phuocnguyen90/paraOCR/blob/main/paraOCR_WebUI.ipynb)

| Rendered Financial Statement (`Preview`) | Complex Regulatory Table (`Raw HTML`) |
| :---: | :---: |
| ![paraOCR v3.1 Web UI — Financial Statement Preview](assets/demo_webui_v3.jpg) | ![paraOCR v3.1 Web UI — Customs HS-Code Table HTML](assets/demo_webui_raw_html.jpg) |

<p align="center">
  <em>paraOCR v3.1 Document Workbench (<code>EN / VI</code>): side-by-side verification of stamped Vietnamese financial &amp; regulatory documents (<code>LightOnOCR-3-0.8B</code>) with smart MD/HTML preview and one-click Word (<code>.docx</code>), Excel (<code>.xlsx</code>), Markdown, and <code>.jsonl</code> exports.</em>
</p>

---

## Why paraOCR When ChatGPT & Gemini Already Exist?

As of late 2026, frontier chat apps like **ChatGPT** and **Google Gemini** are already excellent at reading a handful of PDFs or screenshots ad hoc. So why bother running `paraOCR`?

1. **Built for Large-Scale Batch Operations:**
   - Process hundreds or thousands of PDFs and scans unattended with continuous batching (**`1.40 pages/s` / `930 tok/s`** on a single RTX 3060 12 GB), flat RAM usage, and **crash-safe SQLite WAL resume** — no copy-pasting from chat windows, no rate limits, and no per-page API bills.
   - **Even on a free Google Colab T4 session** (typically 2–3 hours depending on availability), batched inference processes **~1,000+ pages in a single free session** — a volume that is simply not feasible to upload and manage manually through a consumer chatbot.
   - Deterministic, repeatable exports straight to **Microsoft Word (`.docx`)**, **multi-sheet Excel (`.xlsx`)**, **Markdown (`.md`)**, and **structured `.jsonl`** with optional `[0..1000]` layout grounding boxes.
2. **Data Privacy, Zero Training & Compliance:**
   - **Run 100% locally** (air-gapped on your own Windows/Linux machine — GPU or CPU-only) or in an **isolated self-hosted / Google Colab / cloud GPU runtime** where you control the container and open weights.
   - Even when run on cloud compute (such as Google Colab or your own GCP/AWS instance), your financial statements, contracts, tax filings, and IDs stay inside your ephemeral runtime and are **not used for model training** — fundamentally different from consumer chat apps like ChatGPT or Gemini, especially on **free plans** where uploaded files and conversations are commonly used to train future models.
   - > **Compliance Disclaimer:** Depending on your jurisdiction's regulations and internal company security policies, uploading sensitive documents to Google Colab or third-party cloud infrastructure may or may not satisfy strict privacy/data-residency compliance requirements. Use cloud runtimes at your own discretion, and prefer the **100% local Docker / native installation** whenever strict compliance is required.

---

## Key Capabilities

- **End-to-End VLM OCR (`LightOnOCR-3` 0.8B / 1B / 4B):** Plus presets for **PaddleOCR-VL-1.6**, **Nemotron-3.5-Parse**, and any OpenAI-compatible VLM server (`vllm serve`, `llama-server`, Ollama, Runpod).
- **Modern Document Workbench (`EN / VI`):** Side-by-side original scan + smart MD/HTML table preview, `plain` vs `grounding` layout overlay modes, live `/v1/models` engine health indicator, and telemetry tab.
- **Zero-Dependency Office Exports:** One-click **Word (`.docx` / `.zip`)**, **multi-sheet Excel (`.xlsx`)** with frozen headers and full Vietnamese UTF-8 support, **Markdown (`.md` / `.zip`)**, and **`.jsonl`**.
- **Stability-First Packaging:** 1-command hardware auto-detect Docker launchers (`scripts/start.sh` & `scripts/start.ps1` across `gpu-vllm`, `gpu-llama`, and `cpu` profiles), lean native `uv` install, and a pinned 1-click Google Colab notebook.

---

## Late-2026 Consumer Hardware Benchmarks

Evaluated on a **25-page stratified Vietnamese slice** of [`GreenNode/VieDocOCR-Benchmark`](https://huggingface.co/datasets/GreenNode/VieDocOCR-Benchmark) (**5 categories × 5 pages**, across `.pdf`, `.png`, `.jpg`; full report in [tests/benchmark.md](tests/benchmark.md)):

| Model | Params | CER ↓ | Median CER ↓ | WER ↓ | Median WER ↓ | bagF1 ↑ | Stability |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lightonai/LightOnOCR-3-0.8B`** | 0.8B | **0.161** | **0.092** | **0.205** | **0.109** | **0.856** | 1.74× |
| **`PaddlePaddle/PaddleOCR-VL-1.6`** | 0.9B | 0.180 | 0.155 | 0.309 | 0.227 | 0.785 | 1.16× |
| **`nvidia/Nemotron-3.5-Parse`** | ~0.9B | 0.223 | 0.228 | 0.359 | 0.366 | 0.761 | **0.98×** |

| Hardware / Runtime | Engine & Model | Throughput / Speed | Notes |
| :--- | :--- | :---: | :--- |
| **RTX 3060 12 GB (Warm + CUDA Graphs)** | `vLLM 0.35.0` · `LightOnOCR-3-0.8B` | **1.40 pages/s** (`930 tok/s`) | **2.7× faster** than v2.2 EasyOCR (`0.52 p/s`) |
| **Google Colab Free T4 (`sm_75`)** | `llama-server` CUDA · `Q8_0` | **~103 tok/s** (`4.6s` prose / `9.7s` dense table) | 5× faster than FP32 vLLM on T4; 1-click notebook |
| **CPU-Only (i5-12400F, 6C AVX2)** | `llama-server` · `Q4_K_M` (`-np 4`) | **0.044 pages/s** (`22.6s/p`, `1.33 GiB` RAM) | **6.0× faster** than `vllm-cpu` BF16 |

---

## Get Started in 60 Seconds

- **Google Colab (Free T4 GPU — Easiest for Most Users):** Click **[Open in Colab](https://colab.research.google.com/github/phuocnguyen90/paraOCR/blob/main/paraOCR_WebUI.ipynb)** → select **T4 GPU** → **Runtime → Run all** *(code hidden by default, ~1,000+ pages/session)*.
- **Docker (Windows & Linux — Best for Local/Offline & Bulk Batches):** Clone and run `./scripts/start.sh` (Linux/macOS/WSL2) or `.\scripts\start.ps1` (Windows PowerShell) → open `http://localhost:7860`.
- **Full Installation, CLI, `llama-server`, Benchmarking & Python API:** See **[docs/QUICKSTART.md](docs/QUICKSTART.md)**.

## License

MIT License — see [CHANGELOG.md](CHANGELOG.md) for release history.
