# paraOCR v3 Benchmark Report (Late 2026 — Consumer GPU)

**Date:** 2026-12-11
**Hardware:** NVIDIA GeForce RTX 3060 (12 GB VRAM, ~9.5–10 GiB free during runs), Linux, Python 3.12
**Engine:** `vllm 0.35.0` (`torch 2.14.0`, `transformers 5.25.1`), continuous batching, `--enforce-eager`, `--no-enable-prefix-caching`, `--mm-processor-cache-gb 0`, `--concurrency 16`, `--dpi 200`, `--max-image-dim 1540`, `--no-native-text`
**Dataset:** [ProtonX ThanhXuan Public Vietnamese OCR Test Set](https://protonx.co/benchmark-thanhxuan.html) (`pdf/` — 12 real-world Vietnamese PDFs covering dense audited financial tables, watermarks, red stamps, land certificates, insurance forms, and HS-code circulars).

---

## 1. Summary Comparison (`LightOnOCR-3-0.8B` vs `Nemotron-3.5-Parse`)

| Metric | `lightonai/LightOnOCR-3-0.8B` | `nvidia/Nemotron-3.5-Parse` |
| :--- | :---: | :---: |
| **Architecture** | `Qwen3_5ForConditionalGeneration` (0.8B, BF16) | `RadioMBartPrefixForCausalLM` (~0.9B, BF16) |
| **Model Weights VRAM** | 1.63 GiB | ~1.8 GiB |
| **Inference Wall Time (12 PDFs)** | 67.0 s (`11/12` in 39 s) | **28.0 s** (`11/12` in 21 s) — **2.4× faster** |
| **Aggregate Decode Throughput** | 159.4 tok/s | **396.1 tok/s** *(eager mode; no DFlash2)* |
| **Total Tokens (In → Out)** | 20,904 → 10,682 | 21,723 → 11,092 *(incl. `<x><y><class>` tags)* |
| **Failures / OOM** | 0 / 12 | 0 / 12 |
| **Table Output Format** | Markdown / HTML `<table>` | LaTeX `\begin{tabular}` + bbox/class tags |
| **Vietnamese Diacritic Quality** | **High** (clean on financial, legal, and land docs) | **Weak** (widespread dropped/swapped diacritics) |

---

## 2. Per-File Latency & Token Breakdown

| File | `LightOnOCR-3-0.8B` Latency | `LightOnOCR-3-0.8B` Tokens (In/Out) | `Nemotron-3.5-Parse` Latency | `Nemotron-3.5-Parse` Tokens (In/Out) |
| :--- | :---: | :---: | :---: | :---: |
| `bao-hiem-mb.pdf` | 10.0 s | 1790 / 161 | 12.5 s | 1851 / 528 |
| `chung-nhan-bao-hiem.pdf` | 11.5 s | 1790 / 220 | 10.4 s | 1851 / 274 |
| `demo.pdf` | 16.2 s | 1454 / 408 | 15.7 s | 1463 / 905 |
| `giay-to-dat.pdf` | 19.8 s | 1790 / 546 | 9.4 s | 1883 / 169 *(truncated)* |
| `page14-VCB-sample-watermark.pdf` | 36.6 s | 1790 / 1187 | 18.4 s | 1851 / 1203 |
| `page14-VCB-watermark.pdf` | 36.4 s | 1790 / 1175 | 18.1 s | 1851 / 1172 |
| `page14-VCB_Baocaotaichinh_2025_Kiemtoan_Hopnhat.pdf` | 37.5 s | 1790 / 1227 | 19.0 s | 1851 / 1276 |
| `page8-VCB_Baocaotaichinh_2025_Kiemtoan_Hopnhat.pdf` | 64.9 s | 1790 / 2306 | 26.3 s | 1851 / 2021 |
| `table-4.pdf` | 27.4 s | 1742 / 844 | 14.8 s | 1833 / 806 |
| `table-test-1.pdf` | 24.5 s | 1790 / 735 | 15.2 s | 1851 / 842 |
| `table-test-2.pdf` | 34.2 s | 1646 / 1091 | 17.7 s | 1754 / 1124 |
| `table-test-3.pdf` | 25.9 s | 1742 / 782 | 14.5 s | 1833 / 772 |

---

## 3. Qualitative Vietnamese OCR Findings

### `page14-VCB-watermark.pdf` (Watermarked Financial Table)
- **LightOnOCR-3-0.8B:**
  > `Ngân hàng Thương mại Cổ phần Ngoại thương Việt Nam — 198 Trần Quang Khải, Hoàn Kiếm, Hà Nội, Việt Nam — Bảo cáo lưu chuyển tiền tệ hợp nhất cho năm kết thúc ngày 31 tháng 12 năm 2025` *(1 minor diacritic slip: `Bảo cáo` vs `Báo cáo`)*
- **Nemotron-3.5-Parse:**
  > `Ngân hàng Thương mại Cổ phần Ngoại thương Việt Nam — 198 Trần Quang Khai, Hoàn Kiểm, Ha Noi, Việt Nam — Báo cáo lưu chuyến tiền tẹ hop nhất cho năm kết thúc ngay 31 tháng 12 năm 2025` *(multiple dropped/corrupted diacritics: `Khai`, `Hoàn Kiểm`, `Ha Noi`, `lưu chuyến`, `tiền tẹ`, `hop`, `ngay`)*

### `giay-to-dat.pdf` (Land Use Certificate)
- **LightOnOCR-3-0.8B:**
  > `**CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM** / Độc lập - Tự do - Hạnh phúc / **ỦY BAN NHÂN DÂN** / **HUYỆN NHÀ BÈ – THÀNH PHỐ HỒ CHÍ MINH**` *(complete 546-token transcription)*
- **Nemotron-3.5-Parse:**
  > `CÔNG HỎA XĂ HỘI CHỦ NGHIA VIẾT NAM. Độc lắp - Tự do - Hạnh phúc` *(stopped early at 169 tokens)*

### `table-test-3.pdf` (All-Caps Vietnamese Circular + HS-Code Table)
- **LightOnOCR-3-0.8B:**
  > `BẢNG MÃ SỐ HS ĐỐI VỚI DANH MỤC HÀNG HÓA NHẬP KHẨU PHẢI KIỂM TRA CHUYÊN NGÀNH TRƯỚC THỐNG QUAN THUỘC THÁM EUYEN QUẢN LÝ CỦA BỘ NÔNG NGHIỆP VÀ PHÁT TRIỂN NÔNG THÔN` *(2 uppercase slips)*
- **Nemotron-3.5-Parse:**
  > `BẢNG MÃ SỐ HS ĐỔI VỚI DANHMỤC THANG HỎA NHAP KHAU PHÁI KIEM TRA CHUYEN NGÀNH TRƯỚC THONG QUAN THUỘC THAMQUYEN QUAN LY CỦA BỘ NỒNG NGHIỆP VA PHÁT TRIỂN NÔNG THÒN` *(widespread diacritic & spacing degradation)*

---

## 4. Reference Context: ProtonX Aug 2026 Vietnamese OCR Baselines

From [protonx.co/benchmark-thanhxuan.html](https://protonx.co/benchmark-thanhxuan.html) (published Aug 2026, ~1B open-source class):

| Model | Params | CER ↓ | Median CER ↓ | WER ↓ | Median WER ↓ | bagF1 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ThanhXuan (ProtonX) | 0.6B | **0.090** | 0.087 | **0.112** | **0.104** | **0.924** |
| LightOnOCR-2 | 1.0B | 0.102 | **0.053** | 0.169 | 0.176 | 0.879 |
| PaddleOCR-VL | 0.96B | 0.510 | 0.163 | 0.579 | 0.218 | 0.813 |
| Nemotron-Parse 2.0 | 0.90B | 0.240 | 0.195 | 0.505 | 0.513 | 0.585 |

**Recommendation for `paraOCR` v3 users:**
- **Vietnamese / multilingual documents:** Use **`lighton-0.8b`** (or **`lighton-4b`** on 16–24 GB VRAM) — dramatically cleaner diacritics and completeness.
- **English / European high-throughput pipelines:** **`nemotron-3.5-parse`** is **2.4× faster** out of the box (and even faster with its DFlash2 speculative drafter + CUDA graphs) with native `<x><y><class>` layout grounding and LaTeX tables.

---

## 6. Stratified Ground-Truth WER / CER / bagF1 (`GreenNode/VieDocOCR-Benchmark`, 25 Pages)

To attribute WER accurately across document types and file formats, we evaluated both models on a 25-page stratified slice of [`GreenNode/VieDocOCR-Benchmark`](https://huggingface.co/datasets/GreenNode/VieDocOCR-Benchmark) (**5 categories × 5 pages**, rotated across **10 `.pdf`**, **10 `.png`**, and **5 `.jpg`** files; generated via `scripts/fetch_viedococr_slice.py`).

### Overall Stratified Scores (25 Pages, 0 Failures)

| Model | Params | Inference Wall Time | CER ↓ | Median CER ↓ | WER ↓ | Median WER ↓ | bagF1 ↑ | Stability (Mean/Med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lightonai/LightOnOCR-3-0.8B`** | 0.8B | 49 s (`0.51 p/s`) | **0.161** | **0.092** | **0.205** | **0.109** | **0.856** | 1.74× |
| **`PaddlePaddle/PaddleOCR-VL-1.6`** | 0.9B | **41 s** (`0.61 p/s`) | 0.180 | 0.155 | 0.309 | 0.227 | 0.785 | 1.16× |
| **`nvidia/Nemotron-3.5-Parse`** | ~0.9B | 45 s (`0.56 p/s`) | 0.223 | 0.228 | 0.359 | 0.366 | 0.761 | **0.98×** |
| **`opendatalab/MinerU2.5-2509-1.2B`** *(1-pass)* | 1.2B | 126 s (`0.20 p/s`) | 2.918 | 0.368 | 3.642 | 0.883 | 0.175 | 7.92× |

### Attribution by Document Category (WER ↓ / bagF1 ↑)

| Category | Files | `LightOnOCR-3-0.8B` | `PaddleOCR-VL-1.6` | `Nemotron-3.5-Parse` | `MinerU2.5-1.2B` *(1-pass)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `meddies_text` *(clean VN admin/fin prose)* | 5 | 0.063 / 0.956 | 0.055 / 0.949 | **0.028 / 0.977** | 0.857 / 0.180 |
| `meddies_table` *(VN `rowspan`/`colspan` tables)* | 5 | **0.052 / 0.962** | 0.127 / 0.924 | 0.285 / 0.842 | 0.625 / 0.391 |
| `mdpvi_digital` *(academic papers)* | 5 | **0.162 / 0.930** | 0.387 / 0.903 | 0.418 / 0.856 | 1.586 / 0.174 |
| `mdpvi_mixed` *(bent/blurred camera photos)* | 5 | **0.235 / 0.894** | 0.314 / 0.776 | 0.485 / 0.682 | 3.122 / 0.102 |
| `handwriting` *(HANDS-VNOnDB)* | 5 | **0.515 / 0.538** | 0.663 / 0.376 | 0.580 / 0.449 | 12.018 / 0.026 |

### Attribution by File Format (WER ↓ / bagF1 ↑)

| File Format | Files | `LightOnOCR-3-0.8B` | `PaddleOCR-VL-1.6` | `Nemotron-3.5-Parse` | `MinerU2.5-1.2B` *(1-pass)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `.pdf` | 10 | **0.152 / 0.906** | 0.303 / 0.820 | 0.386 / 0.765 | 4.119 / 0.100 |
| `.jpg` | 5 | 0.224 / 0.843 | **0.206 / 0.861** | 0.331 / 0.783 | 1.156 / 0.161 |
| `.png` | 10 | **0.249 / 0.813** | 0.366 / 0.713 | 0.346 / 0.746 | 4.407 / 0.256 |

> **Key takeaways:**
> - **`LightOnOCR-3-0.8B`** wins **4 of 5 Vietnamese categories** (`meddies_table`, `mdpvi_digital`, `mdpvi_mixed`, `handwriting`) and leads overall WER (`0.205`), CER (`0.161`), and bagF1 (`0.856`).
> - **`PaddleOCR-VL-1.6`** is the fastest on the 25-page slice (**41 s / 0.61 p/s**) with dramatically better stability (`1.16×` vs `3.13×` on legacy PaddleOCR-VL) and strong printed/table scores (`0.055` / `0.127` WER) even in single-pass mode.
> - **`Nemotron-3.5-Parse`** is #1 on clean printed Vietnamese prose (`0.028` WER / `0.006` CER / `0.977` bagF1) but degrades on complex Vietnamese tables and distorted camera scans.
> - **`MinerU2.5-2509-1.2B`** requires its two-stage `mineru-vl-utils` crop pipeline + `MinerULogitsProcessor` — in single-pass full-page mode it suffers repetition loops (especially on handwriting) and poor Vietnamese diacritic accuracy.
> - **Pipeline note:** Wrapping pages as `.pdf` and streaming through PyMuPDF → in-memory JPEG (`1540px` cap) caused **zero accuracy loss** relative to lossless `.png` inputs.

### Warm Engine Throughput vs. paraOCR v2.2 (RTX 3060 12 GB, CUDA Graphs Enabled)

To compare fairly against v2.2's pre-warmed benchmarks, we ran `LightOnOCR-3-0.8B` against an already-warm `paraocr serve lighton-0.8b --gpu-memory-utilization 0.72 --max-model-len 4096 --max-num-seqs 24` instance (**CUDA graphs enabled**, no `--enforce-eager`, `-c 24`) on the 25-page stratified `VieDocOCR-Benchmark` slice:

| Engine / Generation | Backend / Model | Mode | Throughput (pages/s) | Decode Tok/s | Output Capability |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **paraOCR v3 (2026)** | **`LightOnOCR-3-0.8B` (vLLM, warm + CUDA graphs)** | Continuous batch (`-c 24`) | **1.40 p/s** *(17.90 s / 25p)* | **930 tok/s** *(16,647 out tok)* | Full Markdown, HTML/LaTeX tables, VN diacritics (`0.052` table WER) |
| paraOCR v3 (2026) | `LightOnOCR-3-0.8B` (vLLM, `--enforce-eager`) | Continuous batch (`-c 16`) | 0.51 p/s *(49 s / 25p)* | ~340 tok/s | Same as above (eager mode, no CUDA graphs) |
| paraOCR v2.2 (2025) | `PaddleOCR` (`lang=latin`) | 3× GPU workers (`b=16`) | 2.14 p/s *(28.07 s / 60p)* | — | Plain text only (lower VN accuracy) |
| paraOCR v2.2 (2025) | `Tesseract` (`vi+en`) | 10× CPU workers | 0.85 p/s *(71.02 s / 60p)* | — | Plain text only |
| paraOCR v2.2 (2025) | `EasyOCR` (`vi+en`, greedy) | 3× GPU workers (`b=16`) | 0.52 p/s *(116.0 s / 60p)* | — | Plain text only |

> **Warm v3 takeaway:** Enabling CUDA graphs (omitting `--enforce-eager`) gives a **2.7× speedup** over eager mode (`0.51` → **`1.40 p/s`**, **`930 tok/s`** decode on an RTX 3060 12 GB), making `LightOnOCR-3-0.8B` **2.7× faster than v2.2 EasyOCR** and **1.65× faster than v2.2 Tesseract** while delivering structured Markdown/tables instead of raw text.

---

## 7. CPU Serving Feasibility: `llama.cpp` (GGUF Q4_K_M) vs. `vllm-cpu` (BF16)

Evaluated on an **Intel Core i5-12400F (6 cores / 12 threads, AVX2, 22 GiB RAM)** against `meddies_text_00.pdf` (1 dense Vietnamese page), comparing `llama.cpp` (`ghcr.io/ggml-org/llama.cpp:server` `v1.1.1-dev`, `-t 6 -fa on`, `Q4_K_M` + `Q8_0` mmproj) against `vllm/vllm-openai-cpu:latest-x86_64` (`--dtype bfloat16`, `--shm-size=2g`):

| Engine | Model | Quant / Batch | Startup | Effective Latency / Page | Throughput | End-to-End Tok/s | RAM | vs. Warm RTX 3060 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llama.cpp`** | **`LightOnOCR-3-0.8B`** | `Q4_K_M` (`-np 4`, 5p) | **3 s** | **22.6 s** *(113.1 s / 5p)* | **0.044 p/s** | **29.0 tok/s** *(3,284 out)* | **1.33 GiB** | **~32× slower** *(**6.0× faster** than vLLM CPU)* |
| **`llama.cpp`** | **`LightOnOCR-3-0.8B`** | `Q4_K_M` (`-np 1`, 1p) | **3 s** | 35.4 s | 0.028 p/s | 23.0 tok/s *(815 out)* | **0.78 GiB** | ~50× slower *(3.8× faster than vLLM CPU)* |
| **`llama.cpp`** | **`PaddleOCR-VL-1.6`** | `Q4_K_M` (`-np 1`, 1p) | **2 s** | 42.9 s | 0.023 p/s | 25.4 tok/s *(1,092 out)* | **1.03 GiB** | ~60× slower *(3.6× faster than vLLM CPU; `0.008` CER / `0.026` WER)* |
| `vllm-cpu` | `LightOnOCR-3-0.8B` | `BF16` (`c=1`, 1p) | 42 s | 135.3 s | 0.0074 p/s | 6.01 tok/s *(813 out)* | ~8.0 GiB | ~190× slower |
| `vllm-cpu` | `PaddleOCR-VL-1.6` | `BF16` (`c=1`, 1p) | 35 s | 154.9 s | 0.0065 p/s | 7.06 tok/s *(1,093 out)* | 8.46 GiB | ~100–150× slower |
| `vllm-cpu` | `Nemotron-3.5-Parse` | `BF16` (`c=1`, 1p) | 33 s | 200.7 s | 0.0050 p/s | 8.83 tok/s *(1,772 out)* | 7.84 GiB | ~110–150× slower |

**Verdict:**
- **`llama.cpp` (`Q4_K_M` + `-np 4` continuous batching) is the clear CPU champion:** **6.0× faster** than BF16 `vllm-cpu` (`0.044` vs `0.0074 p/s`), **1.57× faster** than `-np 1` (`22.6 s` vs `35.4 s/page`), **~6× lower RAM** (`1.33 GiB` vs `8.0 GiB`), and **3 s startup**.
- **4-bit `Q4_K_M` Vietnamese accuracy:** Near-lossless on clean prose (`0.004` CER / `0.018` WER / `0.982` bagF1) and complex tables (`0.021` CER / `0.026` WER / `0.978` bagF1), making `paraOCR` + `llama-server -np 4` genuinely practical for CPU-only / laptop / edge OCR (~2.6 pages/min in 1.3 GiB RAM).
- **Bulk batches still belong on GPU:** A warm RTX 3060 (`1.40 p/s`, `930 tok/s`) is **~32× faster** than batched 6-core AVX2 CPU.
- **Integration note:** For Qwen3.5-based `LightOnOCR-3` GGUFs in `llama-server`, pass `--reasoning-format none` (and `paraOCR` v3 also falls back to `reasoning_content` and strips stray `<think>` wrappers automatically).

---

## 8. Google Colab Free Tier (Tesla T4, `sm_75`): `llama-server` CUDA vs. `vLLM`

Evaluated on a **Google Colab Free Tier Tesla T4 (15 GiB VRAM, Turing `sm_75`, CUDA 13.0, Python 3.13)** on a dense 10-row Vietnamese financial table screenshot (~1,036 output HTML tokens):

| Engine | Model & Precision | Server Boot | Vision Prefill | Single-Page Decode | Single-Page Wall Time | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`llama-server` CUDA (`b13171`)** | **`LightOnOCR-3-0.8B` (`Q8_0` + `mmproj-q8_0`)** | **~4 s** | **0.42 s** *(2,292 tok/s)* | **106.3 tok/s** *(9.4 ms/tok)* | **10.32 s** *(1,036 HTML tok)* | **Recommended for T4** *(switch to `Q4_K_M` + `-np 8` for faster single-page & multi-page batching)* |
| `vLLM 0.35.0` (`--dtype float32`) | `LightOnOCR-3-1B` (`FP32` fallback) | ~145 s | — | ~21.5 tok/s | 22.61 s | Slow (FP32 bypasses T4 FP16 Tensor Cores) |
| `vLLM 0.35.0` (`--dtype half`) | `LightOnOCR-3-1B` (`FP16`) | ~145 s | — | — | Loop (`klocklock...`) | Unusable (FP16 activation overflow on `sm_75`) |
| `vLLM 0.35.0` (`--dtype half`) | `LightOnOCR-3-0.8B` (Qwen3.5 GDN) | Hangs | — | — | Hangs in `ptxas` | Unusable (Turing `sm_75` Triton GDN compile stall) |

> **Colab T4 takeaway:** `paraOCR_WebUI.ipynb` automatically detects `sm_75` and deploys prebuilt CUDA `llama-server` (`-ngl 99 -c 32768 -np 8 -fa on`, `Q4_K_M` default or `Q8_0`), cutting install/boot time from **~3 min → ~30 s** and delivering **5× higher decode speed** (`106.3` vs `21.5 tok/s`) with full `LightOnOCR-3-0.8B` Vietnamese HTML-table fidelity.

---

## 5. Reproduction Commands

```bash
# 1) Download the ProtonX 12-file test set
uvx gdown --folder "https://drive.google.com/drive/folders/1zMC3NqlWoqbaqoPdgztNz8auLZlMfirx" -O ./datasets/protonx_12files

# 2) Run LightOnOCR-3-0.8B (managed vLLM)
paraocr run \
  -i "./datasets/protonx_12files/[PUBLIC] [NO FILES HERE] table-test/pdf" \
  -o ./datasets/protonx_lighton3_0.8b.jsonl \
  --markdown-dir ./datasets/protonx_lighton3_0.8b_md \
  --model lighton-0.8b --managed-vllm --gpu-memory-utilization 0.72 \
  --max-model-len 4096 --max-num-seqs 16 --enforce-eager --no-native-text -c 16

# 3) Run Nemotron-3.5-Parse (managed vLLM)
paraocr run \
  -i "./datasets/protonx_12files/[PUBLIC] [NO FILES HERE] table-test/pdf" \
  -o ./datasets/protonx_nemotron35_parse.jsonl \
  --markdown-dir ./datasets/protonx_nemotron35_parse_md \
  --model nemotron-3.5-parse --trust-remote-code \
  --prompt '</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>' \
  --temperature 0 --managed-vllm --gpu-memory-utilization 0.72 \
  --max-model-len 8744 --max-num-seqs 16 --enforce-eager --no-native-text -c 16
```

---

## Historical Archive: paraOCR v2.2 Benchmarks (2025 — Classical OCR)

Preserved from `v2.2.0` (`b1172b0`) for historical reference comparing the legacy multi-process classical OCR pipeline against vanilla single-threaded runs.

**Dataset:** `tests/data` (10 files ≈ 60 pages)  
**Settings:** CPU workers = 10, GPU workers = 3, GPU batch size = 16, DPI = 200, languages = `vi en` *(model download time excluded)*

| Backend | Mode | Wall time (s) | Pages | Throughput (pages/s) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **PaddleOCR** | **paraOCR** | **28.07** | 60 | **2.14** | `lang=latin` |
| PaddleOCR | vanilla | 29.33 | 60 | 2.05 | |
| **Tesseract** | **paraOCR** | **71.02** | 60 | **0.85** | |
| Tesseract | vanilla | 185.31 | 60 | 0.32 | |
| **EasyOCR** | **paraOCR** | **116.00** | 60 | **0.52** | decoder=`greedy` |
| EasyOCR | vanilla | 181.12 | 60 | 0.33 | |

**Speedups (paraOCR v2.2 vs vanilla):**
- Tesseract: **~2.61×** (`185.31 s` → `71.02 s`)
- EasyOCR (greedy): **~1.56×** (`181.12 s` → `116.00 s`)
- PaddleOCR: **~1.05×** (`29.33 s` → `28.07 s`)

> Note: PaddleOCR's fastest v2.2 setting used `lang=la` (fast, but lower Vietnamese diacritic accuracy than Vietnamese-capable VLM models in v3).

