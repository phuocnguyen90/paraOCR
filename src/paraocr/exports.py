"""User-facing export helpers for paraOCR v3: Markdown bundles and Excel-ready CSV table extraction."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path

from .models import OCRResult
from .utils import safe_filename

_HTML_TABLE_RE = re.compile(r"(<table\b[^>]*>.*?(?:</table>|$))", re.IGNORECASE | re.DOTALL)
_PIPE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_SEP_ROW_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
_MD_EMPHASIS_RE = re.compile(r"(?:\*\*|\*)([^*]+)(?:\*\*|\*)")


class _HTMLTableExtractor(HTMLParser):
    """Parse an HTML <table> fragment (even if truncated) into a 2D list of cell strings."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._cur_cell: list[str] | None = None
        self._cur_colspan: int = 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low == "tr":
            if self._cur_row is not None:
                self._flush_cell()
                if self._cur_row:
                    self.rows.append(self._cur_row)
            self._cur_row = []
        elif low in {"td", "th"}:
            if self._cur_row is None:
                self._cur_row = []
            self._flush_cell()
            self._cur_cell = []
            self._cur_colspan = 1
            for k, v in attrs:
                if k.lower() == "colspan" and v and v.strip().isdigit():
                    self._cur_colspan = max(1, min(int(v.strip()), 20))
        elif low == "br" and self._cur_cell is not None:
            self._cur_cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in {"td", "th"}:
            self._flush_cell()
        elif low == "tr":
            self._flush_cell()
            if self._cur_row:
                self.rows.append(self._cur_row)
            self._cur_row = None

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None:
            self._cur_cell.append(data)

    def _flush_cell(self) -> None:
        if self._cur_cell is not None and self._cur_row is not None:
            raw = " ".join("".join(self._cur_cell).split())
            clean = _MD_EMPHASIS_RE.sub(r"\1", raw)
            self._cur_row.append(clean)
            for _ in range(self._cur_colspan - 1):
                self._cur_row.append("")
        self._cur_cell = None
        self._cur_colspan = 1

    def finish(self) -> list[list[str]]:
        self._flush_cell()
        if self._cur_row:
            self.rows.append(self._cur_row)
            self._cur_row = None
        if not self.rows:
            return []
        max_cols = max(len(r) for r in self.rows)
        return [r + [""] * (max_cols - len(r)) for r in self.rows]


def extract_tables_from_text(text: str) -> list[list[list[str]]]:
    """
    Extract all HTML <table> blocks and GFM Markdown pipe tables from OCR output.

    Returns a list of tables, where each table is a 2D list of rows -> cells (strings).
    """
    if not text or not text.strip():
        return []

    working = text
    if "<table>" in working.lower() and "<tr" not in working.lower():
        working = re.sub(r"</?table\s*>", "", working, flags=re.IGNORECASE)

    tables: list[list[list[str]]] = []
    parts = _HTML_TABLE_RE.split(working)

    for part in parts:
        if not part.strip():
            continue
        if _HTML_TABLE_RE.fullmatch(part.strip()):
            cleaned = re.sub(r"<[^>]*$", "", part)
            parser = _HTMLTableExtractor()
            parser.feed(cleaned)
            parser.close()
            rows = parser.finish()
            if rows:
                tables.append(rows)
        else:
            lines = part.splitlines()
            i = 0
            n = len(lines)
            while i < n:
                if i + 1 < n and _PIPE_ROW_RE.match(lines[i]) and _SEP_ROW_RE.match(lines[i + 1]):
                    header = [
                        _MD_EMPHASIS_RE.sub(r"\1", c.strip())
                        for c in lines[i].strip().strip("|").split("|")
                    ]
                    i += 2
                    body: list[list[str]] = []
                    while i < n and _PIPE_ROW_RE.match(lines[i]):
                        body.append(
                            [
                                _MD_EMPHASIS_RE.sub(r"\1", c.strip())
                                for c in lines[i].strip().strip("|").split("|")
                            ]
                        )
                        i += 1
                    all_rows = [header, *body]
                    max_cols = max(len(r) for r in all_rows)
                    tables.append([r + [""] * (max_cols - len(r)) for r in all_rows])
                else:
                    i += 1

    return tables


def table_to_csv_string(rows: list[list[str]]) -> str:
    """Serialize a 2D table matrix to UTF-8 CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def export_markdown_bundle(results: dict[str, OCRResult], out_dir: Path) -> Path | None:
    """
    Export OCR results as a single `.md` file (1 document) or `.zip` archive (multiple documents).
    """
    valid = [(name, res) for name, res in sorted(results.items()) if res.markdown.strip()]
    if not valid:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(valid) == 1:
        name, res = valid[0]
        stem = safe_filename(Path(name).stem) or "document"
        md_path = out_dir / f"{stem}.md"
        md_path.write_text(res.markdown, encoding="utf-8")
        return md_path

    zip_path = out_dir / "paraocr_markdown.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, res in valid:
            stem = safe_filename(Path(name).stem) or "document"
            zf.writestr(f"{stem}.md", res.markdown.encode("utf-8"))
    return zip_path


def export_tables_csv(results: dict[str, OCRResult], out_dir: Path) -> tuple[Path | None, int]:
    """
    Extract all HTML/Markdown tables across processed documents into Excel-compatible UTF-8-BOM CSV(s).

    Returns `(export_path, total_table_count)`.
    """
    extracted: list[tuple[str, list[list[str]]]] = []
    for name, res in sorted(results.items()):
        stem = safe_filename(Path(name).stem) or "document"
        for page in sorted(res.pages, key=lambda p: p.page_num):
            page_tables = extract_tables_from_text(page.text)
            for t_idx, rows in enumerate(page_tables, start=1):
                multi = res.total_pages > 1 or len(page_tables) > 1
                suffix = f"_p{page.page_num + 1}_t{t_idx}" if multi else ""
                extracted.append((f"{stem}{suffix}.csv", rows))

    if not extracted:
        return None, 0

    out_dir.mkdir(parents=True, exist_ok=True)
    if len(extracted) == 1:
        fname, rows = extracted[0]
        csv_path = out_dir / fname
        # UTF-8 with BOM ensures Microsoft Excel renders Vietnamese diacritics cleanly on double-click
        csv_path.write_text(table_to_csv_string(rows), encoding="utf-8-sig")
        return csv_path, 1

    zip_path = out_dir / "paraocr_tables_csv.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, rows in extracted:
            zf.writestr(fname, table_to_csv_string(rows).encode("utf-8-sig"))
    return zip_path, len(extracted)
