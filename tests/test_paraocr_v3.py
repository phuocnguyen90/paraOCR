"""Unit and async integration tests for paraOCR v3."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pymupdf
import pytest
import respx
from PIL import Image

from paraocr import (
    InferenceConfig,
    OCRConfig,
    OCRPipeline,
    PageResult,
    RenderConfig,
    VLLMServerConfig,
    build_vllm_command,
    draw_grounding_overlay,
    parse_grounding_markdown,
    resolve_model_name,
)
from paraocr.renderer import inspect_document, render_page_to_bytes
from paraocr.state import StateStore
from paraocr.vlm_client import AsyncVLMClient, build_chat_payload


def _make_sample_pdf(path: Path, pages: int = 2, text: str | None = None) -> Path:
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page(width=1200, height=1600)
        if text:
            page.insert_text((72, 72), f"{text} — page {i + 1}", fontsize=14)
        else:
            # Draw a simple rectangle so it behaves like a scanned/image-only PDF
            page.draw_rect(pymupdf.Rect(100, 100, 500, 300), color=(0, 0, 0), fill=(0.9, 0.9, 0.9))
    doc.save(path)
    doc.close()
    return path


def test_model_alias_resolution():
    assert resolve_model_name("lighton-0.8b") == "lightonai/LightOnOCR-3-0.8B"
    assert resolve_model_name("lighton-1b") == "lightonai/LightOnOCR-3-1B"
    assert resolve_model_name("lighton-4b") == "lightonai/LightOnOCR-3-4B"
    assert resolve_model_name("Qwen/Qwen3.5-VL-7B") == "Qwen/Qwen3.5-VL-7B"


def test_parse_grounding_and_overlay():
    raw = (
        "![title](100,50,800,120) 3.2 Model Variations\n"
        "![text](100,150,900,400) In Table 3 rows (A), we vary attention heads.\n"
        "![table](100,450,900,850) | Col A | Col B |\n|---|---|\n| 1 | 2 |"
    )
    clean_md, boxes = parse_grounding_markdown(raw)
    assert len(boxes) == 3
    assert boxes[0].label == "title"
    assert boxes[0].to_pixel_box(1000, 2000) == (100, 100, 800, 240)
    assert boxes[2].label == "table"
    assert "3.2 Model Variations" in clean_md
    assert "![title]" not in clean_md

    img = Image.new("RGB", (600, 800), color=(255, 255, 255))
    annotated = draw_grounding_overlay(img, boxes)
    assert annotated.size == (600, 800)


def test_vllm_command_consumer_gpu_and_multi_gpu():
    single = VLLMServerConfig(gpu_memory_utilization=0.88, max_model_len=4096, max_num_seqs=24)
    cmd = build_vllm_command("lightonai/LightOnOCR-3-0.8B", single, compute_cap=(8, 6))
    assert cmd[:3] == ["vllm", "serve", "lightonai/LightOnOCR-3-0.8B"]
    assert "--no-enable-prefix-caching" in cmd
    assert "--mm-processor-cache-gb" in cmd
    assert "--limit-mm-per-prompt" in cmd
    assert "--mm-encoder-tp-mode" not in cmd

    # Pre-Ampere Turing GPU (e.g., Colab T4 sm_75) auto-selects float32 + LightOnOCR-3-1B
    cmd_t4 = build_vllm_command("lightonai/LightOnOCR-3-0.8B", single, compute_cap=(7, 5))
    assert cmd_t4[:3] == ["vllm", "serve", "lightonai/LightOnOCR-3-1B"]
    assert cmd_t4[cmd_t4.index("--dtype") + 1] == "float32"
    assert "--served-model-name" in cmd_t4
    assert "--mm-processor-kwargs" not in cmd_t4

    multi = VLLMServerConfig(
        tensor_parallel_size=2,
        enable_prefix_caching=True,
        quantization="fp8",
        enforce_eager=True,
    )
    cmd_multi = build_vllm_command("lightonai/LightOnOCR-3-4B", multi, compute_cap=(8, 9))
    assert "--no-enable-prefix-caching" not in cmd_multi
    assert "--tensor-parallel-size" in cmd_multi
    assert "--mm-encoder-tp-mode" in cmd_multi
    assert "data" in cmd_multi
    assert "--quantization" in cmd_multi
    assert "--enforce-eager" in cmd_multi


def test_renderer_caps_longest_edge(tmp_path: Path):
    pdf_path = _make_sample_pdf(tmp_path / "scan.pdf", pages=2, text=None)
    count, native = inspect_document(pdf_path, extract_native_text=True)
    assert count == 2
    assert native is None

    rendered = render_page_to_bytes(str(pdf_path), page_num=0, total_pages=2, dpi=200, max_image_dim=1540)
    assert rendered.mime_type == "image/jpeg"
    assert max(rendered.width, rendered.height) <= 1540
    assert len(rendered.image_bytes) > 500


def test_chat_payload_modes():
    plain_cfg = InferenceConfig(mode="plain")
    plain_payload = build_chat_payload(b"fakeimg", "image/jpeg", plain_cfg)
    assert len(plain_payload["messages"][0]["content"]) == 1

    ground_cfg = InferenceConfig(mode="grounding")
    ground_payload = build_chat_payload(b"fakeimg", "image/jpeg", ground_cfg)
    assert ground_payload["messages"][0]["content"][1] == {"type": "text", "text": "grounding"}


@pytest.mark.asyncio
async def test_pipeline_streaming_grounding_native_and_resume(tmp_path: Path):
    input_dir = tmp_path / "docs"
    input_dir.mkdir()

    # 1) Born-digital PDF (should take native-text fast-path)
    long_text = " ".join(["This is clean embedded text from a digital PDF document."] * 10)
    _make_sample_pdf(input_dir / "digital.pdf", pages=1, text=long_text)

    # 2) Scanned 2-page PDF (should go through VLM)
    scan_pdf = _make_sample_pdf(input_dir / "scan.pdf", pages=2, text=None)

    output_jsonl = tmp_path / "out.jsonl"
    state_db = tmp_path / "state.db"

    # Pre-seed page 0 of scan.pdf in SQLite to verify page-level resume
    with StateStore(state_db) as store:
        store.save_page(
            str(scan_pdf),
            "lightonai/LightOnOCR-3-0.8B",
            "grounding",
            PageResult(page_num=0, text="Cached page 0 text", method="vlm_ocr"),
        )

    cfg = OCRConfig(
        input_dir=input_dir,
        output_path=output_jsonl,
        state_db_path=state_db,
        export_markdown=True,
        render=RenderConfig(dpi=150, cpu_workers=1),
        inference=InferenceConfig(
            base_url="http://mock-vllm.local/v1",
            model="lighton-0.8b",
            mode="grounding",
            concurrency=2,
        ),
    )

    call_count = 0

    def _mock_completion(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "![title](50,50,600,120) Page Two Heading\n"
                                "![text](50,150,900,300) Extracted body."
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 256, "completion_tokens": 32},
            },
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("http://mock-vllm.local/v1/chat/completions").mock(side_effect=_mock_completion)

        async with AsyncVLMClient(cfg.inference) as client:
            stats = await OCRPipeline(cfg, show_progress=False).run_async(client=client)

    # Only page 1 of scan.pdf should have hit the VLM server
    assert call_count == 1
    assert stats.files_native_text == 1
    assert stats.files_ocr == 1
    assert stats.pages_cached == 1
    assert stats.pages_processed == 1
    assert stats.files_failed == 0

    lines = [
        json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(lines) == 2

    by_name = {Path(rec["source_path"]).name: rec for rec in lines}
    assert by_name["digital.pdf"]["method"] == "native_text"
    assert by_name["scan.pdf"]["method"] == "vlm_ocr"
    assert len(by_name["scan.pdf"]["pages"]) == 2
    assert by_name["scan.pdf"]["pages"][0]["text"] == "Cached page 0 text"
    assert by_name["scan.pdf"]["pages"][1]["grounding"][0]["label"] == "title"
    assert (input_dir / "scan.md").exists()

    # Second run should skip both completed files without hitting VLM at all
    stats_rerun = await OCRPipeline(cfg, show_progress=False).run_async()
    assert stats_rerun.files_skipped_completed == 2
    assert stats_rerun.pages_processed == 0


def test_vietnamese_benchmark_metrics_and_leaderboard(tmp_path: Path):
    import unicodedata

    from paraocr.benchmark import (
        compute_file_score,
        discover_benchmark_pairs,
        evaluate_predictions,
        format_leaderboard_markdown,
    )

    # Unicode NFD vs NFC Vietnamese diacritics should score 0.0 error after normalization
    ref = "Cộng hòa Xã hội Chủ nghĩa Việt Nam"
    pred_nfd = "## " + unicodedata.normalize("NFD", ref)
    perfect = compute_file_score("doc1.pdf", pred_nfd, ref)
    assert perfect.cer == 0.0
    assert perfect.wer == 0.0
    assert perfect.bag_f1 == 1.0

    # Missing/failed prediction is penalized as empty string (never dropped)
    doc1 = _make_sample_pdf(tmp_path / "doc1.pdf", pages=1)
    doc2 = _make_sample_pdf(tmp_path / "doc2.pdf", pages=1)
    (tmp_path / "doc1.txt").write_text(ref, encoding="utf-8")
    (tmp_path / "doc2.txt").write_text("Điều khoản thanh toán hợp đồng", encoding="utf-8")

    pairs = discover_benchmark_pairs(tmp_path)
    assert len(pairs) == 2

    summary = evaluate_predictions(
        pairs,
        predictions={
            str(doc1): (ref, False),
            str(doc2): ("", True),
        },
        model="lightonai/LightOnOCR-3-0.8B",
        mode="plain",
        pages_per_second=5.5,
    )
    assert summary.files_evaluated == 2
    assert summary.files_failed == 1
    assert summary.mean_cer == 0.5
    assert summary.mean_bag_f1 == 0.5

    md = format_leaderboard_markdown([summary], include_protonx_baseline=True)
    assert "ThanhXuan (ProtonX, 0.6B)" in md
    assert "LightOnOCR-2 (1.0B)" in md
    assert "5.50 p/s" in md


def test_strip_think_tags():
    from paraocr.vlm_client import _strip_think_tags

    assert (
        _strip_think_tags("<think>\n<table><tr><td>OK</td></tr></table>")
        == "<table><tr><td>OK</td></tr></table>"
    )
    assert _strip_think_tags("<think>reasoning</think>\n# Title") == "# Title"
    assert _strip_think_tags("<think>\nOnly body\n</think>") == "Only body"


def test_smart_md_html_renderer_and_sanitization():
    from paraocr.webui import detect_output_format, render_smart_preview

    # 1) HTML table with inline Markdown + XSS payload
    raw_html = (
        '<table><tr><td colspan="2" onclick="alert(1)">*Cam kết mua ngoại tệ*</td>'
        "<td><script>alert(2)</script>5.273.045</td></tr></table>"
    )
    assert detect_output_format(raw_html) == "html"
    out = render_smart_preview(raw_html)
    assert "Rendered: html" in out
    assert '<td colspan="2"><em>Cam kết mua ngoại tệ</em></td>' in out
    assert "5.273.045" in out
    assert "onclick" not in out
    assert "<script>" not in out
    assert "alert(2)" not in out

    # 2) Ragged Markdown pipe table wrapped in bare <table>
    raw_md = "<table>\n| A | B |\n|---|---|\n| 1 | 2 | 3 |\n</table>"
    assert detect_output_format(raw_md) == "markdown"
    out_md = render_smart_preview(raw_md)
    assert "Rendered: markdown" in out_md
    assert "<td>3</td>" in out_md

    # 3) Mixed Markdown + HTML
    mixed = "## Heading\n\n<table><tr><td>Cell</td></tr></table>"
    assert detect_output_format(mixed) == "mixed"
    out_mixed = render_smart_preview(mixed)
    assert "Rendered: mixed" in out_mixed
    assert "<h2>Heading</h2>" in out_mixed
    assert "<td>Cell</td>" in out_mixed

    # 4) Truncated/unclosed HTML table (e.g. hit max_tokens mid-row) + image placeholder
    trunc = "![image](image_1.png)\n\n<table><thead><tr><th>A</th></tr></thead><tbody><tr><td>1"
    assert detect_output_format(trunc) == "mixed"
    out_trunc = render_smart_preview(trunc)
    assert "&lt;table" not in out_trunc
    assert "<table><thead><tr><th>A</th></tr></thead><tbody><tr><td>1</td></tr></tbody></table>" in out_trunc
    assert "[image: image_1.png]" in out_trunc


def test_exports_tables_csv_and_markdown_bundle(tmp_path: Path):
    import zipfile

    from paraocr.exports import (
        export_markdown_bundle,
        export_tables_csv,
        extract_tables_from_text,
    )
    from paraocr.models import OCRResult

    # HTML table (with colspan & inline Markdown) + Markdown pipe table
    sample_text = (
        "## VCB Report\n\n"
        "<table><thead><tr><th>STT</th><th>Chi tiêu</th><th>Số tiền</th></tr></thead>"
        "<tbody><tr><td>1</td><td>*Tiền mặt*</td><td>15.542.769</td></tr></tbody></table>\n\n"
        "| ColA | ColB |\n|---|---|\n| X | Y |"
    )
    tables = extract_tables_from_text(sample_text)
    assert len(tables) == 2
    assert tables[0][0] == ["STT", "Chi tiêu", "Số tiền"]
    assert tables[0][1] == ["1", "Tiền mặt", "15.542.769"]
    assert tables[1] == [["ColA", "ColB"], ["X", "Y"]]

    res1 = OCRResult(
        source_path=str(tmp_path / "report.pdf"),
        total_pages=1,
        model="lightonai/LightOnOCR-3-0.8B",
        pages=[PageResult(page_num=0, text=sample_text, method="vlm_ocr")],
    )
    res2 = OCRResult(
        source_path=str(tmp_path / "notes.pdf"),
        total_pages=1,
        model="lightonai/LightOnOCR-3-0.8B",
        pages=[PageResult(page_num=0, text="# Summary\n\nPlain text only.", method="vlm_ocr")],
    )

    # Single-doc Markdown export -> .md
    md_single = export_markdown_bundle({"report.pdf": res1}, tmp_path / "exp1")
    assert md_single is not None and md_single.suffix == ".md"

    # Multi-doc Markdown export -> .zip
    md_zip = export_markdown_bundle({"report.pdf": res1, "notes.pdf": res2}, tmp_path / "exp2")
    assert md_zip is not None and md_zip.suffix == ".zip"
    with zipfile.ZipFile(md_zip) as zf:
        assert sorted(zf.namelist()) == ["notes.md", "report.md"]

    # Tables CSV export (2 tables -> zip of UTF-8-BOM CSVs)
    csv_zip, count = export_tables_csv({"report.pdf": res1}, tmp_path / "exp3")
    assert count == 2
    assert csv_zip is not None and csv_zip.suffix == ".zip"
    with zipfile.ZipFile(csv_zip) as zf:
        names = sorted(zf.namelist())
        assert len(names) == 2
        raw_bytes = zf.read(names[0])
        assert raw_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel Vietnamese support
        assert "Tiền mặt" in raw_bytes.decode("utf-8-sig")

    # Word .docx export (single + batch ZIP) with valid OOXML XML
    import xml.etree.ElementTree as ET

    from paraocr.exports import export_docx_bundle

    docx_single = export_docx_bundle({"report.pdf": res1}, tmp_path / "exp4")
    assert docx_single is not None and docx_single.suffix == ".docx"
    with zipfile.ZipFile(docx_single) as zf:
        assert "word/document.xml" in zf.namelist()
        assert "word/styles.xml" in zf.namelist()
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        ET.fromstring(doc_xml)  # must be well-formed XML
        assert "Tiền mặt" in doc_xml
        assert "<w:tbl>" in doc_xml

    docx_zip = export_docx_bundle({"report.pdf": res1, "notes.pdf": res2}, tmp_path / "exp5")
    assert docx_zip is not None and docx_zip.suffix == ".zip"
    with zipfile.ZipFile(docx_zip) as zf:
        assert sorted(zf.namelist()) == ["notes.docx", "report.docx"]
