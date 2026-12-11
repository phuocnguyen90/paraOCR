"""SQLite WAL checkpoint store for atomic page-level resume and progress tracking."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from .models import GroundingBox, OCRMode, OCRResult, PageResult, ProcessingMethod

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS files (
    source_path   TEXT PRIMARY KEY,
    file_size     INTEGER NOT NULL,
    mtime_ns      INTEGER NOT NULL,
    model         TEXT NOT NULL,
    mode          TEXT NOT NULL,
    total_pages   INTEGER NOT NULL,
    status        TEXT NOT NULL,  -- 'pending' | 'completed' | 'failed'
    method        TEXT NOT NULL,  -- 'vlm_ocr' | 'native_text' | 'error'
    error         TEXT,
    updated_at    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS pages (
    source_path       TEXT NOT NULL,
    page_num          INTEGER NOT NULL,
    model             TEXT NOT NULL,
    mode              TEXT NOT NULL,
    status            TEXT NOT NULL,  -- 'completed' | 'failed'
    method            TEXT NOT NULL,
    text              TEXT NOT NULL,
    grounding_json    TEXT,
    render_seconds    REAL NOT NULL DEFAULT 0.0,
    inference_seconds REAL NOT NULL DEFAULT 0.0,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    error             TEXT,
    updated_at        REAL NOT NULL,
    PRIMARY KEY (source_path, page_num, model, mode)
);

CREATE INDEX IF NOT EXISTS idx_pages_lookup
    ON pages (source_path, model, mode);
"""


class StateStore:
    """Thread-safe, crash-resilient SQLite WAL store for paraOCR runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def is_file_completed(
        self,
        source_path: str,
        file_size: int,
        mtime_ns: int,
        model: str,
        mode: str,
    ) -> bool:
        row = self._conn.execute(
            """
            SELECT status, file_size, mtime_ns, model, mode
            FROM files
            WHERE source_path = ?
            """,
            (source_path,),
        ).fetchone()
        if not row:
            return False
        return (
            row["status"] == "completed"
            and row["file_size"] == file_size
            and row["mtime_ns"] == mtime_ns
            and row["model"] == model
            and row["mode"] == mode
        )

    def upsert_file(
        self,
        source_path: str,
        file_size: int,
        mtime_ns: int,
        model: str,
        mode: str,
        total_pages: int,
        status: str,
        method: ProcessingMethod = "vlm_ocr",
        error: str | None = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO files (
                source_path, file_size, mtime_ns, model, mode,
                total_pages, status, method, error, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_path) DO UPDATE SET
                file_size=excluded.file_size,
                mtime_ns=excluded.mtime_ns,
                model=excluded.model,
                mode=excluded.mode,
                total_pages=excluded.total_pages,
                status=excluded.status,
                method=excluded.method,
                error=excluded.error,
                updated_at=excluded.updated_at
            """,
            (
                source_path,
                file_size,
                mtime_ns,
                model,
                mode,
                total_pages,
                status,
                method,
                error,
                time.time(),
            ),
        )
        self._conn.commit()

    def get_completed_pages(self, source_path: str, model: str, mode: str) -> dict[int, PageResult]:
        rows = self._conn.execute(
            """
            SELECT * FROM pages
            WHERE source_path = ? AND model = ? AND mode = ? AND status = 'completed'
            ORDER BY page_num ASC
            """,
            (source_path, model, mode),
        ).fetchall()
        out: dict[int, PageResult] = {}
        for row in rows:
            grounding: list[GroundingBox] = []
            if row["grounding_json"]:
                try:
                    raw = json.loads(row["grounding_json"])
                    grounding = [GroundingBox(**item) for item in raw]
                except Exception:
                    grounding = []
            out[int(row["page_num"])] = PageResult(
                page_num=int(row["page_num"]),
                text=row["text"],
                method=row["method"],
                grounding=grounding,
                render_seconds=float(row["render_seconds"]),
                inference_seconds=float(row["inference_seconds"]),
                prompt_tokens=int(row["prompt_tokens"]),
                completion_tokens=int(row["completion_tokens"]),
                error=row["error"],
            )
        return out

    def save_page(
        self,
        source_path: str,
        model: str,
        mode: str,
        page: PageResult,
    ) -> None:
        status = "failed" if page.error else "completed"
        grounding_json = (
            json.dumps([b.to_dict() for b in page.grounding], ensure_ascii=False) if page.grounding else None
        )
        self._conn.execute(
            """
            INSERT INTO pages (
                source_path, page_num, model, mode, status, method, text,
                grounding_json, render_seconds, inference_seconds,
                prompt_tokens, completion_tokens, error, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_path, page_num, model, mode) DO UPDATE SET
                status=excluded.status,
                method=excluded.method,
                text=excluded.text,
                grounding_json=excluded.grounding_json,
                render_seconds=excluded.render_seconds,
                inference_seconds=excluded.inference_seconds,
                prompt_tokens=excluded.prompt_tokens,
                completion_tokens=excluded.completion_tokens,
                error=excluded.error,
                updated_at=excluded.updated_at
            """,
            (
                source_path,
                page.page_num,
                model,
                mode,
                status,
                page.method,
                page.text,
                grounding_json,
                page.render_seconds,
                page.inference_seconds,
                page.prompt_tokens,
                page.completion_tokens,
                page.error,
                time.time(),
            ),
        )
        self._conn.commit()

    def build_result(
        self,
        source_path: str,
        total_pages: int,
        model: str,
        mode: OCRMode,
        method: ProcessingMethod = "vlm_ocr",
        wall_seconds: float = 0.0,
    ) -> OCRResult:
        rows = self._conn.execute(
            """
            SELECT * FROM pages
            WHERE source_path = ? AND model = ? AND mode = ?
            ORDER BY page_num ASC
            """,
            (source_path, model, mode),
        ).fetchall()
        pages: list[PageResult] = []
        for row in rows:
            grounding: list[GroundingBox] = []
            if row["grounding_json"]:
                try:
                    grounding = [GroundingBox(**b) for b in json.loads(row["grounding_json"])]
                except Exception:
                    grounding = []
            pages.append(
                PageResult(
                    page_num=int(row["page_num"]),
                    text=row["text"],
                    method=row["method"],
                    grounding=grounding,
                    render_seconds=float(row["render_seconds"]),
                    inference_seconds=float(row["inference_seconds"]),
                    prompt_tokens=int(row["prompt_tokens"]),
                    completion_tokens=int(row["completion_tokens"]),
                    error=row["error"],
                )
            )
        errors = [p.error for p in pages if p.error]
        return OCRResult(
            source_path=source_path,
            total_pages=total_pages,
            model=model,
            mode=mode,
            method=method,
            pages=pages,
            wall_seconds=wall_seconds,
            error="; ".join(errors) if errors else None,
        )
