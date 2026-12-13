"""End-to-end crash-and-resume validation for SQLite WAL checkpointing under concurrent workers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import httpx
import pymupdf
import pytest
import respx

from paraocr.config import InferenceConfig, OCRConfig, RenderConfig
from paraocr.pipeline import OCRPipeline

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PROTONX_PDF_DIR = (
    _REPO_ROOT / "datasets" / "protonx_12files" / "[PUBLIC] [NO FILES HERE] table-test" / "pdf"
)


def _make_multipage_scanned_pdf(path: Path, pages: int) -> Path:
    """Create a multi-page image-only PDF (no embedded text so every page goes through VLM)."""
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page(width=595, height=842)
        # Draw a distinct vector box per page without embedded text
        rect = pymupdf.Rect(50, 50 + i * 20, 300, 120 + i * 20)
        page.draw_rect(rect, color=(0, 0, 0), width=1.5)
    doc.save(str(path))
    doc.close()
    return path


@pytest.mark.asyncio
async def test_sqlite_wal_mid_file_crash_and_cold_resume(tmp_path: Path):
    """
    Simulate a mid-document crash halfway through a 6-page PDF under concurrency=4,
    verify SQLite WAL journal mode and partial page checkpoints on disk, then cold-resume
    and verify only the remaining 3 pages hit the VLM server.
    """
    input_dir = tmp_path / "docs"
    input_dir.mkdir()
    _make_multipage_scanned_pdf(input_dir / "big_contract.pdf", pages=6)

    out_jsonl = tmp_path / "results.jsonl"
    state_db = tmp_path / "state.db"

    cfg = OCRConfig(
        input_dir=input_dir,
        output_path=out_jsonl,
        state_db_path=state_db,
        export_markdown=True,
        render=RenderConfig(dpi=150, cpu_workers=2, enable_native_text_fastpath=False),
        inference=InferenceConfig(
            base_url="http://mock-wal.local/v1",
            model="lighton-0.8b",
            mode="plain",
            concurrency=4,
            max_retries=1,
        ),
    )

    # --- RUN 1: Succeed for 3 pages, then simulate hard server crash ---
    run1_calls = 0

    def _crash_after_3(request: httpx.Request) -> httpx.Response:
        nonlocal run1_calls
        run1_calls += 1
        if run1_calls <= 3:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": f"Run1 extracted text #{run1_calls}"}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 20},
                },
            )
        raise httpx.ConnectError("Simulated server crash mid-batch", request=request)

    with respx.mock() as router:
        router.post("http://mock-wal.local/v1/chat/completions").mock(side_effect=_crash_after_3)
        stats1 = await OCRPipeline(cfg, show_progress=False).run_async()

    assert stats1.files_failed == 1
    assert stats1.files_ocr == 0

    # Verify SQLite is genuinely in WAL mode and persisted the 3 completed pages
    conn = sqlite3.connect(str(state_db))
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert journal_mode.lower() == "wal"
        cached_pages = conn.execute(
            "SELECT COUNT(*) FROM pages WHERE status = 'completed';"
        ).fetchone()[0]
        assert cached_pages == 3
        completed_files = conn.execute(
            "SELECT COUNT(*) FROM files WHERE status = 'completed';"
        ).fetchone()[0]
        assert completed_files == 0
    finally:
        conn.close()

    # --- RUN 2: Cold resume against the same state_db & output_jsonl ---
    run2_calls = 0

    def _succeed_all(request: httpx.Request) -> httpx.Response:
        nonlocal run2_calls
        run2_calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": f"Run2 resumed text #{run2_calls}"}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 20},
            },
        )

    with respx.mock(assert_all_called=True) as router:
        router.post("http://mock-wal.local/v1/chat/completions").mock(side_effect=_succeed_all)
        stats2 = await OCRPipeline(cfg, show_progress=False).run_async()

    assert run2_calls == 3, f"Expected exactly 3 remaining pages to hit VLM, got {run2_calls}"
    assert stats2.pages_cached == 3
    assert stats2.pages_processed == 3
    assert stats2.files_ocr == 1
    assert stats2.files_failed == 0

    # Verify final JSONL has the complete 6-page document in order (0..5)
    records = [
        json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    ok_records = [r for r in records if not r.get("error")]
    assert len(ok_records) == 1
    pages = ok_records[0]["pages"]
    assert [p["page_num"] for p in pages] == [0, 1, 2, 3, 4, 5]
    assert all(p["text"] for p in pages)


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _PROTONX_PDF_DIR.exists() or not any(_PROTONX_PDF_DIR.glob("*.pdf")),
    reason="Real ProtonX PDFs not present in datasets/protonx_12files",
)
async def test_sqlite_wal_mid_batch_crash_on_12_real_protonx_pdfs(tmp_path: Path):
    """
    Simulate a mid-batch crash after 5 of the 12 real ProtonX PDFs under concurrency=6,
    then cold-resume and verify the 5 completed PDFs are skipped with zero duplicate VLM calls.
    """
    out_jsonl = tmp_path / "protonx_resume.jsonl"
    state_db = tmp_path / "protonx_state.db"

    cfg = OCRConfig(
        input_dir=_PROTONX_PDF_DIR,
        output_path=out_jsonl,
        state_db_path=state_db,
        export_markdown=False,
        render=RenderConfig(dpi=150, cpu_workers=2, enable_native_text_fastpath=False),
        inference=InferenceConfig(
            base_url="http://mock-protonx-wal.local/v1",
            model="lighton-0.8b",
            mode="plain",
            concurrency=6,
            max_retries=1,
        ),
    )

    # --- RUN 1: Succeed for 5 real PDFs, crash the remaining 7 ---
    run1_calls = 0

    def _crash_after_5(request: httpx.Request) -> httpx.Response:
        nonlocal run1_calls
        run1_calls += 1
        if run1_calls <= 5:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": f"OK doc #{run1_calls}"}}],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 15},
                },
            )
        raise httpx.ConnectError("Simulated GPU OOM / network drop", request=request)

    with respx.mock() as router:
        router.post("http://mock-protonx-wal.local/v1/chat/completions").mock(
            side_effect=_crash_after_5
        )
        stats1 = await OCRPipeline(cfg, show_progress=False).run_async()

    assert stats1.files_discovered == 12
    assert stats1.files_ocr == 5
    assert stats1.files_failed == 7

    # --- RUN 2: Cold resume -> must skip 5 completed files and only hit VLM 7 times ---
    run2_calls = 0

    def _succeed_remaining(request: httpx.Request) -> httpx.Response:
        nonlocal run2_calls
        run2_calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": f"Resumed doc #{run2_calls}"}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 15},
            },
        )

    with respx.mock(assert_all_called=True) as router:
        router.post("http://mock-protonx-wal.local/v1/chat/completions").mock(
            side_effect=_succeed_remaining
        )
        stats2 = await OCRPipeline(cfg, show_progress=False).run_async()

    assert stats2.files_skipped_completed == 5
    assert stats2.files_ocr == 7
    assert stats2.files_failed == 0
    assert run2_calls == 7

    # Verify all 12 unique PDFs are present and succeeded in results.jsonl
    records = [
        json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    ok_names = {Path(r["source_path"]).name for r in records if not r.get("error")}
    assert len(ok_names) == 12

    # --- RUN 3: Re-run again -> 12/12 skipped, 0 HTTP calls ---
    stats3 = await OCRPipeline(cfg, show_progress=False).run_async()
    assert stats3.files_skipped_completed == 12
    assert stats3.pages_processed == 0
