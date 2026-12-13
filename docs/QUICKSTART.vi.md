# paraOCR v3.1 — Hướng dẫn Cài đặt & Vận hành

[English](QUICKSTART.md) · **Tiếng Việt** · [Quay lại README](../README.vi.md)

---

## 1. Docker Compose (Khuyên dùng cho máy Windows & Linux mới)

Docker đóng gói sẵn phiên bản cố định của `vLLM`, `llama.cpp`, CUDA và Python — giúp bạn tránh hoàn toàn lỗi xung đột driver/CUDA/PyTorch.

### Khởi chạy 1 lệnh (Tự nhận diện phần cứng)
```bash
git clone https://github.com/phuocnguyen90/paraOCR.git
cd paraOCR

# Linux / macOS / WSL2
./scripts/start.sh

# Windows (PowerShell + Docker Desktop)
.\scripts\start.ps1
```
Script sẽ tự kiểm tra `nvidia-smi` và chọn cấu hình tối ưu:
- **GPU Ampere+ (`sm_80+`, ≥ 7.5 GB VRAM)** → `gpu-vllm` (`vllm/vllm-openai:v0.35.0`)
- **Mọi GPU NVIDIA khác (`sm_75+`, vd: T4 / RTX 20xx / GTX 16xx)** → `gpu-llama` (`llama.cpp:server-cuda`)
- **Không có GPU NVIDIA** → `cpu` (`llama.cpp:server`, tốn ~1.3 GiB RAM)

### Chọn thủ công từng Profile
```bash
docker compose --profile gpu-vllm up --build   # RTX 30xx/40xx/50xx, L4, A100
docker compose --profile gpu-llama up --build  # Mọi GPU NVIDIA (sm_75+, >=4 GB VRAM)
docker compose --profile cpu up --build        # Laptop chỉ có CPU (Q4_K_M)
```
Mở **http://localhost:7860** để sử dụng giao diện Web UI song ngữ `EN / VI` kèm xuất 1 chạm ra **Word (`.docx`)**, **Excel (`.xlsx`)**, **Markdown (`.md`)** và **`.jsonl`**.

---

## 2. Google Colab (GPU T4 / L4 / A100 miễn phí)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phuocnguyen90/paraOCR/blob/main/paraOCR_WebUI.ipynb)

1. Chọn **Runtime → Change runtime type → T4 GPU**.
2. Nhấn **Runtime → Run all**.
   - **Cell 1** tự nhận diện GPU (T4 `sm_75` → cài `paraOCR` bản gọn + `llama-server` CUDA bản cố định `b13171` + `LightOnOCR-3-0.8B` `Q8_0`; L4/A100 → cài `vLLM`).
   - **Cell 2** khởi động máy chủ suy luận (`8,192` token/slot) và chạy làm nóng CUDA JIT 1 token để lần tải ảnh đầu tiên chạy tức thì.
   - **Cell 3** mở đường link Gradio Web UI công khai (bật sẵn `--debug`).

---

## 3. Cài đặt trực tiếp (`uv` / `pip`)

Yêu cầu **Python 3.11+**.

```bash
git clone https://github.com/phuocnguyen90/paraOCR.git
cd paraOCR

uv venv --python 3.12
source .venv/bin/activate

# Lựa chọn A: Chỉ client gọn nhẹ (kết nối vLLM / llama-server / Ollama / Runpod)
uv pip install -e .

# Lựa chọn B: Client + Web UI (Windows / Linux / macOS)
uv pip install -e ".[webui]"

# Lựa chọn C: Client + vLLM chạy cục bộ (Linux / WSL2 có GPU NVIDIA)
uv pip install -e ".[vllm]"

# Lựa chọn D: Đầy đủ (vLLM + Web UI + Công cụ Benchmark)
uv pip install -e ".[all]"
```

Tạo tệp `.env` (tùy chọn) để tải trọng số Hugging Face nhanh hơn hoặc chạy bộ benchmark có yêu cầu token:
```bash
cp .env.example .env
# Điền HF_TOKEN=... vào tệp .env
```

> **Không có CUDA toolkit (`nvcc`)?** Bộ khởi chạy `vLLM` của `paraocr` tự động đặt `VLLM_USE_FLASHINFER_SAMPLER=0` và giới hạn bộ đệm ảnh LightOnOCR-3/Qwen ở `1540×1540` (`max_pixels=2371600`, `video=0`).

---

## 4. Sử dụng dòng lệnh (CLI)

### Chạy vLLM tự động trong 1 lệnh
```bash
# Chế độ Plain (Markdown, bảng HTML & LaTeX sạch — nhanh nhất)
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b --managed-vllm -c 16

# Chế độ Grounding (Markdown + khung tọa độ bố cục [0..1000])
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b --mode grounding --managed-vllm -c 16
```

### Tách máy chủ & Client (Tối ưu khi chạy nhiều lô)
```bash
# Terminal 1: khởi chạy vLLM giữ nóng trên GPU
paraocr serve lighton-0.8b --gpu-memory-utilization 0.85 --max-num-seqs 24

# Terminal 2: đẩy tài liệu vào xử lý song song
paraocr run -i ./my_docs -o ./results.jsonl --model lighton-0.8b -c 16
```

### Kết hợp với `llama-server` (CPU hoặc mọi GPU)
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

### Mở giao diện Web UI
```bash
paraocr webui --base-url http://127.0.0.1:8000/v1 --model lighton-0.8b --debug
```

---

## 5. Danh sách Model Preset

| Tên viết tắt (`--model`) | Kho Hugging Face | Ghi chú |
| :--- | :--- | :--- |
| `lighton-0.8b` *(mặc định)* | `lightonai/LightOnOCR-3-0.8B` | Cân bằng tốt nhất cho tiếng Việt & bảng biểu trên GPU 12 GB |
| `lighton-1b` | `lightonai/LightOnOCR-3-1B` | Kiến trúc Transformer tiêu chuẩn (tương thích LightOnOCR-2) |
| `lighton-4b` | `lightonai/LightOnOCR-3-4B` | Độ chính xác cao nhất trên GPU 16–24 GB |
| `paddleocr-vl-1.6` | `PaddlePaddle/PaddleOCR-VL-1.6` | VLM 0.9B nhanh; thêm `--prompt "OCR:" --temperature 0` |
| `nemotron-3.5-parse` | `nvidia/Nemotron-3.5-Parse` | Thêm `--trust-remote-code --temperature 0 --prompt '</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>'` |
| `mineru2.5` | `opendatalab/MinerU2.5-2509-1.2B` | Thêm `--prompt $'\nText Recognition:' --temperature 0` |

---

## 6. Benchmark (`paraocr bench`) & Python API

```bash
# Chạy benchmark đo CER, WER, bagF1 phân rã theo loại tài liệu & định dạng tệp
paraocr bench -d ./datasets/viedococr_stratified --model lighton-0.8b --managed-vllm --report-json ./bench.json

# Hoặc chấm điểm ngoại tuyến từ tệp results.jsonl có sẵn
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
print(f"Đã xử lý {stats.pages_processed} trang với tốc độ {stats.pages_per_second:.2f} trang/s")
```

---

## 7. Phát triển & Kiểm thử

```bash
uv pip install -e ".[dev]"
pytest -v
ruff check src tests/test_paraocr_v3.py tests/test_exports_xlsx_docx.py
```
