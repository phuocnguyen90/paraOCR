# paraOCR v3.1

**Giải pháp OCR hàng loạt tốc độ cao, bảo mật dữ liệu cho máy tính cá nhân và GPU đám mây — sử dụng LightOnOCR-3, vLLM và `llama.cpp`.**

[English](README.md) · **Tiếng Việt** · [Hướng dẫn cài đặt & sử dụng](docs/QUICKSTART.vi.md) · [Báo cáo Benchmark](tests/benchmark.md) · [Lịch sử phiên bản](CHANGELOG.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phuocnguyen90/paraOCR/blob/main/paraOCR_WebUI.ipynb)

| Báo cáo tài chính (`Preview`) | Bảng quy định Hải quan / Mã HS (`Raw HTML`) |
| :---: | :---: |
| ![paraOCR v3.1 Web UI — Báo cáo tài chính](assets/demo_webui_v3.jpg) | ![paraOCR v3.1 Web UI — Bảng Mã HS HTML](assets/demo_webui_raw_html.jpg) |

<p align="center">
  <em>Giao diện paraOCR v3.1 (<code>EN / VI</code>): đối chiếu song song bản scan báo cáo tài chính / văn bản pháp quy tiếng Việt có dấu mộc (<code>LightOnOCR-3-0.8B</code>) cùng xem trước bảng HTML/Markdown thông minh và xuất 1 chạm ra Word (<code>.docx</code>), Excel (<code>.xlsx</code>), Markdown và <code>.jsonl</code>.</em>
</p>

---

## Tại sao dùng paraOCR khi ChatGPT và Gemini đã làm OCR rất tốt?

Tính đến cuối năm 2026, các ứng dụng chat AI hàng đầu như **ChatGPT** hay **Google Gemini** đã xử lý rất tốt các tệp PDF nhỏ lẻ (1–5 trang). Vậy vì sao vẫn cần `paraOCR`?

1. **Vận hành quy mô lớn (Large-Scale Batch Operations):**
   - Xử lý tự động hàng trăm đến hàng nghìn trang PDF/ảnh bằng cơ chế continuous batching (**`1.40 trang/giây` / `930 tok/s`** trên RTX 3060 12 GB), RAM ổn định, **tự động lưu trạng thái bằng SQLite WAL** (tắt giữa chừng chạy lại không mất công) — không phải copy-paste thủ công, không giới hạn lượt gửi, không tốn phí API theo từng trang.
   - **Ngay cả với tài khoản Google Colab T4 miễn phí** (thường cho phép 2–3 giờ/phiên tùy thời điểm), xử lý theo lô đạt khoảng **~1.000+ trang trong một phiên miễn phí** — khối lượng gần như bất khả thi nếu phải tải từng tệp lên chatbot để xử lý thủ công.
   - Xuất trực tiếp thành định dạng làm việc thực tế: **Microsoft Word (`.docx`)**, **Excel nhiều sheet (`.xlsx`)**, **Markdown (`.md`)** và **`.jsonl`** kèm tọa độ bố cục `[0..1000]`.
2. **Bảo mật dữ liệu, Không dùng để huấn luyện & Tuân thủ (Privacy & Compliance):**
   - **Chạy 100% cục bộ (offline/local)** trên máy Windows/Linux cá nhân (có GPU hoặc chỉ dùng CPU) hoặc chạy trên **môi trường đám mây tách biệt (Google Colab / máy chủ cloud riêng)** nơi bạn tự kiểm soát container và trọng số mô hình mã nguồn mở.
   - Ngay cả khi chạy trên cloud (như Google Colab hay máy chủ GCP/AWS riêng), báo cáo tài chính, hợp đồng, hồ sơ thuế hay giấy tờ tùy thân của bạn nằm trong runtime tạm thời và **không bị thu thập để huấn luyện mô hình** — khác biệt căn bản về bản chất so với việc tải tài liệu lên ứng dụng chat như ChatGPT hay Gemini, đặc biệt ở **gói miễn phí** (nơi hội thoại và tệp tải lên thường được sử dụng để huấn luyện AI).
   - > **Lưu ý miễn trừ trách nhiệm về tuân thủ:** Tùy thuộc vào quy định pháp luật hiện hành và chính sách bảo mật nội bộ của từng doanh nghiệp, việc tải tài liệu nhạy cảm lên Google Colab hoặc hạ tầng đám mây bên thứ ba có thể đáp ứng hoặc **không** đáp ứng các tiêu chuẩn bảo mật/lưu trữ dữ liệu nghiêm ngặt. Hãy cân nhắc trước khi sử dụng môi trường đám mây và ưu tiên **cài đặt chạy 100% cục bộ (Docker / máy cá nhân)** khi có yêu cầu tuân thủ khắt khe.

---

## Tính năng nổi bật

- **OCR bằng VLM đầu-cuối (`LightOnOCR-3` 0.8B / 1B / 4B):** Hỗ trợ sẵn preset cho **PaddleOCR-VL-1.6**, **Nemotron-3.5-Parse**, và mọi máy chủ tương thích OpenAI (`vllm serve`, `llama-server`, Ollama, Runpod).
- **Giao diện đối chiếu hiện đại (`EN / VI`):** Xem song song trang gốc + kết quả trích xuất bảng HTML/Markdown, hai chế độ `plain` và `grounding` kèm chú thích trực quan, tự động kiểm tra trạng thái máy chủ `/v1/models` và tab Telemetry.
- **Xuất tài liệu Office không cần thư viện nặng:** Xuất 1 chạm ra **Word (`.docx` / `.zip`)**, **Excel nhiều sheet (`.xlsx`)** (đóng băng dòng tiêu đề, chuẩn UTF-8 tiếng Việt không lỗi font), **Markdown (`.md` / `.zip`)** và **`.jsonl`**.
- **Đóng gói tối ưu độ ổn định:** Script tự nhận diện phần cứng (`scripts/start.sh` & `scripts/start.ps1`) tự chọn cấu hình Docker phù hợp (`gpu-vllm`, `gpu-llama`, `cpu`), cài đặt native gọn nhẹ qua `uv`, và notebook Google Colab 1 chạm.

---

## Kết quả Benchmark tiếng Việt (Cuối 2026)

Đánh giá trên **25 trang phân tầng tiếng Việt** từ [`GreenNode/VieDocOCR-Benchmark`](https://huggingface.co/datasets/GreenNode/VieDocOCR-Benchmark) (5 nhóm tài liệu × 5 trang, đa định dạng `.pdf`/`.png`/`.jpg`; báo cáo chi tiết tại [tests/benchmark.md](tests/benchmark.md)):

| Mô hình | Tham số | CER ↓ | Median CER ↓ | WER ↓ | Median WER ↓ | bagF1 ↑ | Độ ổn định |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lightonai/LightOnOCR-3-0.8B`** | 0.8B | **0.161** | **0.092** | **0.205** | **0.109** | **0.856** | 1.74× |
| **`PaddlePaddle/PaddleOCR-VL-1.6`** | 0.9B | 0.180 | 0.155 | 0.309 | 0.227 | 0.785 | 1.16× |
| **`nvidia/Nemotron-3.5-Parse`** | ~0.9B | 0.223 | 0.228 | 0.359 | 0.366 | 0.761 | **0.98×** |

| Phần cứng / Môi trường | Engine & Model | Tốc độ | Ghi chú |
| :--- | :--- | :---: | :--- |
| **RTX 3060 12 GB (Warm + CUDA Graphs)** | `vLLM 0.35.0` · `LightOnOCR-3-0.8B` | **1.40 trang/s** (`930 tok/s`) | **Nhanh hơn 2.7×** so với v2.2 EasyOCR (`0.52 p/s`) |
| **Google Colab Free T4 (`sm_75`)** | `llama-server` CUDA · `Q8_0` | **~103 tok/s** (`4.6s` văn bản / `9.7s` bảng dày) | Nhanh hơn 5× so với vLLM FP32 trên T4; chạy 1 chạm |
| **Chỉ dùng CPU (i5-12400F, 6 nhân AVX2)** | `llama-server` · `Q4_K_M` (`-np 4`) | **0.044 trang/s** (`22.6s/trang`, `1.33 GiB` RAM) | **Nhanh hơn 6.0×** so với `vllm-cpu` BF16 |

---

## Bắt đầu trong 60 giây

- **Google Colab (GPU T4 miễn phí — Dễ nhất cho đa số người dùng):** Mở **[Open in Colab](https://colab.research.google.com/github/phuocnguyen90/paraOCR/blob/main/paraOCR_WebUI.ipynb)** → chọn **T4 GPU** → **Thời gian chạy → Chạy tất cả (`Ctrl + F9`)** *(ẩn sẵn code, xử lý ~1.000+ trang/phiên)*.
- **Docker (Windows & Linux — Tối ưu khi chạy offline / xử lý số lượng rất lớn):** Clone repo rồi chạy `./scripts/start.sh` (Linux/macOS/WSL2) hoặc `.\scripts\start.ps1` (Windows PowerShell) → mở `http://localhost:7860`.
- **Hướng dẫn chi tiết cài đặt, CLI, `llama-server`, Benchmark & Python API:** Xem **[docs/QUICKSTART.vi.md](docs/QUICKSTART.vi.md)**.

## Giấy phép

MIT License — xem chi tiết thay đổi tại [CHANGELOG.md](CHANGELOG.md).
