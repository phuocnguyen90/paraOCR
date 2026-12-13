"""User-facing export helpers for paraOCR v3: Markdown bundles and Excel-ready CSV table extraction."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

from .models import OCRResult
from .utils import safe_filename

_HTML_TABLE_RE = re.compile(r"(<table\b[^>]*>.*?(?:</table>|$))", re.IGNORECASE | re.DOTALL)
_PIPE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_SEP_ROW_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_UL_RE = re.compile(r"^\s*[-*+]\s+(.*)$")
_OL_RE = re.compile(r"^\s*(\d+\.)\s+(.*)$")
_INLINE_TOKEN_RE = re.compile(r"(\*\*[^*\n]+\*\*|\*[^*\n]+\*|`[^`\n]+`)")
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


# ---------------------------------------------------------------------------
# Zero-dependency OOXML (.docx) exporter (Word / LibreOffice / Google Docs)
# ---------------------------------------------------------------------------

_DOCX_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml"
            ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml"
            ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"""

_DOCX_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
                Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
                Target="word/document.xml"/>
</Relationships>"""

_DOCX_DOCUMENT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
                Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles"
                Target="styles.xml"/>
</Relationships>"""

_DOCX_STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>
        <w:sz w:val="22"/>
        <w:szCs w:val="22"/>
      </w:rPr>
    </w:rPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:pPr><w:spacing w:after="100" w:line="276" w:lineRule="auto"/></w:pPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="240" w:after="100"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="32"/><w:szCs w:val="32"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="200" w:after="80"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading3">
    <w:name w:val="heading 3"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="160" w:after="60"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>
  </w:style>
</w:styles>"""


def _xml_runs_from_inline(text: str) -> str:
    """Convert inline Markdown (**bold**, *italic*, `code`) into OOXML <w:r> runs."""
    out: list[str] = []
    pos = 0
    for m in _INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            plain = _xml_escape(text[pos : m.start()])
            out.append(f'<w:r><w:t xml:space="preserve">{plain}</w:t></w:r>')
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = _xml_escape(tok[2:-2])
            out.append(f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">{inner}</w:t></w:r>')
        elif tok.startswith("*") and tok.endswith("*"):
            inner = _xml_escape(tok[1:-1])
            out.append(f'<w:r><w:rPr><w:i/></w:rPr><w:t xml:space="preserve">{inner}</w:t></w:r>')
        elif tok.startswith("`") and tok.endswith("`"):
            inner = _xml_escape(tok[1:-1])
            out.append(
                '<w:r><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/></w:rPr>'
                f'<w:t xml:space="preserve">{inner}</w:t></w:r>'
            )
        pos = m.end()
    if pos < len(text):
        plain = _xml_escape(text[pos:])
        out.append(f'<w:r><w:t xml:space="preserve">{plain}</w:t></w:r>')
    return "".join(out) or "<w:r><w:t></w:t></w:r>"


def _xml_paragraph(text: str, *, style: str | None = None, indent_left: int = 0) -> str:
    ppr_parts: list[str] = []
    if style:
        ppr_parts.append(f'<w:pStyle w:val="{style}"/>')
    if indent_left > 0:
        ppr_parts.append(f'<w:ind w:left="{indent_left}"/>')
    ppr = f"<w:pPr>{''.join(ppr_parts)}</w:pPr>" if ppr_parts else ""
    return f"<w:p>{ppr}{_xml_runs_from_inline(text)}</w:p>"


def _xml_table(rows: list[list[str]]) -> str:
    """Serialize a 2D table matrix into a bordered OOXML <w:tbl> with a shaded header row."""
    if not rows:
        return ""
    tbl_pr = (
        "<w:tblPr>"
        '<w:tblW w:w="0" w:type="auto"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        "</w:tblBorders>"
        "<w:tblCellMar>"
        '<w:top w:w="60" w:type="dxa"/><w:left w:w="100" w:type="dxa"/>'
        '<w:bottom w:w="60" w:type="dxa"/><w:right w:w="100" w:type="dxa"/>'
        "</w:tblCellMar>"
        "</w:tblPr>"
    )
    tr_xml: list[str] = []
    for r_idx, row in enumerate(rows):
        tcs: list[str] = []
        is_header = r_idx == 0
        for cell in row:
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="F1F5F9"/>' if is_header else ""
            txt = f"**{cell}**" if (is_header and cell and not cell.startswith("**")) else cell
            tcs.append(f"<w:tc><w:tcPr>{shd}</w:tcPr>{_xml_paragraph(txt)}</w:tc>")
        tr_pr = "<w:trPr><w:tblHeader/></w:trPr>" if is_header else ""
        tr_xml.append(f"<w:tr>{tr_pr}{''.join(tcs)}</w:tr>")
    return f"<w:tbl>{tbl_pr}{''.join(tr_xml)}</w:tbl>"


def _page_text_to_ooxml_blocks(text: str) -> list[str]:
    """Convert a single page of Markdown/HTML OCR text into OOXML body elements."""
    if not text or not text.strip():
        return []
    working = text
    if "<table>" in working.lower() and "<tr" not in working.lower():
        working = re.sub(r"</?table\s*>", "", working, flags=re.IGNORECASE)

    blocks: list[str] = []
    for part in _HTML_TABLE_RE.split(working):
        if not part.strip():
            continue
        if _HTML_TABLE_RE.fullmatch(part.strip()):
            cleaned = re.sub(r"<[^>]*$", "", part)
            parser = _HTMLTableExtractor()
            parser.feed(cleaned)
            parser.close()
            rows = parser.finish()
            if rows:
                blocks.append(_xml_table(rows))
        else:
            lines = part.splitlines()
            i = 0
            n = len(lines)
            while i < n:
                line = lines[i]
                stripped = line.strip()
                if not stripped:
                    i += 1
                    continue
                if i + 1 < n and _PIPE_ROW_RE.match(line) and _SEP_ROW_RE.match(lines[i + 1]):
                    header = [c.strip() for c in line.strip().strip("|").split("|")]
                    i += 2
                    body: list[list[str]] = []
                    while i < n and _PIPE_ROW_RE.match(lines[i]):
                        body.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                        i += 1
                    all_rows = [header, *body]
                    max_cols = max(len(r) for r in all_rows)
                    blocks.append(_xml_table([r + [""] * (max_cols - len(r)) for r in all_rows]))
                    continue
                hm = _HEADING_RE.match(stripped)
                if hm:
                    lvl = min(len(hm.group(1)), 3)
                    blocks.append(_xml_paragraph(hm.group(2).strip(), style=f"Heading{lvl}"))
                    i += 1
                    continue
                um = _UL_RE.match(line)
                if um:
                    blocks.append(_xml_paragraph(f"• {um.group(1).strip()}", indent_left=360))
                    i += 1
                    continue
                om = _OL_RE.match(line)
                if om:
                    blocks.append(
                        _xml_paragraph(f"{om.group(1)} {om.group(2).strip()}", indent_left=360)
                    )
                    i += 1
                    continue
                blocks.append(_xml_paragraph(stripped))
                i += 1
    return blocks


def build_docx_bytes(result: OCRResult) -> bytes:
    """Build a valid OOXML `.docx` document in memory from an OCRResult."""
    body_elems: list[str] = []
    pages = [p for p in sorted(result.pages, key=lambda x: x.page_num) if p.text and not p.error]
    for idx, page in enumerate(pages):
        if idx > 0:
            body_elems.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
        body_elems.extend(_page_text_to_ooxml_blocks(page.text))

    if not body_elems:
        body_elems.append(_xml_paragraph(""))

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_elems)}"
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080"/></w:sectPr>'
        "</w:body></w:document>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _DOCX_CONTENT_TYPES.encode("utf-8"))
        zf.writestr("_rels/.rels", _DOCX_RELS.encode("utf-8"))
        zf.writestr("word/_rels/document.xml.rels", _DOCX_DOCUMENT_RELS.encode("utf-8"))
        zf.writestr("word/styles.xml", _DOCX_STYLES.encode("utf-8"))
        zf.writestr("word/document.xml", doc_xml.encode("utf-8"))
    return buf.getvalue()


def export_docx_bundle(results: dict[str, OCRResult], out_dir: Path) -> Path | None:
    """
    Export OCR results as a single `.docx` (1 document) or `.zip` of `.docx` files (batch).
    """
    valid = [(name, res) for name, res in sorted(results.items()) if res.markdown.strip()]
    if not valid:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(valid) == 1:
        name, res = valid[0]
        stem = safe_filename(Path(name).stem) or "document"
        docx_path = out_dir / f"{stem}.docx"
        docx_path.write_bytes(build_docx_bytes(res))
        return docx_path

    zip_path = out_dir / "paraocr_word_docx.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, res in valid:
            stem = safe_filename(Path(name).stem) or "document"
            zf.writestr(f"{stem}.docx", build_docx_bytes(res))
    return zip_path


# ---------------------------------------------------------------------------
# Zero-dependency OOXML (.xlsx) workbook exporter (Excel / LibreOffice / Sheets)
# ---------------------------------------------------------------------------

_XLSX_SHEET_FORBIDDEN_RE = re.compile(r"[:\\/?*\[\]]")

_XLSX_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
                Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
                Target="xl/workbook.xml"/>
</Relationships>"""

_XLSX_STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="2">
    <font><sz val="11"/><name val="Calibri"/></font>
    <font><b/><sz val="11"/><name val="Calibri"/></font>
  </fonts>
  <fills count="3">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill>
      <patternFill patternType="solid">
        <fgColor rgb="FFF1F5F9"/><bgColor indexed="64"/>
      </patternFill>
    </fill>
  </fills>
  <borders count="2">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border>
      <left style="thin"><color rgb="FFCBD5E1"/></left>
      <right style="thin"><color rgb="FFCBD5E1"/></right>
      <top style="thin"><color rgb="FFCBD5E1"/></top>
      <bottom style="thin"><color rgb="FFCBD5E1"/></bottom>
      <diagonal/>
    </border>
  </borders>
  <cellStyleXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
  </cellStyleXfs>
  <cellXfs count="2">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1">
      <alignment vertical="top" wrapText="1"/>
    </xf>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0"
        applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">
      <alignment vertical="center" wrapText="1"/>
    </xf>
  </cellXfs>
</styleSheet>"""


def _excel_col_letter(idx_zero_based: int) -> str:
    """Convert 0-based column index to Excel column letters (0->A, 25->Z, 26->AA)."""
    n = idx_zero_based + 1
    letters: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(65 + rem))
    return "".join(reversed(letters))


def _sanitize_sheet_name(raw: str, used: set[str]) -> str:
    """Produce a valid, unique <=31-char Excel worksheet name."""
    base = _XLSX_SHEET_FORBIDDEN_RE.sub("_", (raw or "Table").strip()).strip("'")
    if not base:
        base = "Table"
    candidate = base[:31]
    if candidate.lower() not in used:
        used.add(candidate.lower())
        return candidate
    for idx in range(2, 1000):
        suffix = f"_{idx}"
        cand = f"{base[: 31 - len(suffix)]}{suffix}"
        if cand.lower() not in used:
            used.add(cand.lower())
            return cand
    return f"Sheet_{len(used) + 1}"


def _build_worksheet_xml(rows: list[list[str]]) -> str:
    """Build a single OOXML worksheet XML with frozen header row and auto-sized columns."""
    max_cols = max((len(r) for r in rows), default=1)
    col_widths = [10] * max_cols
    for row in rows:
        for c_idx, cell in enumerate(row):
            col_widths[c_idx] = max(col_widths[c_idx], min(len(cell) + 3, 55))

    cols_xml = "".join(
        f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>'
        for i, w in enumerate(col_widths)
    )

    row_xml_parts: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        style_id = 1 if r_idx == 1 else 0
        cells_xml: list[str] = []
        for c_idx, val in enumerate(row):
            ref = f"{_excel_col_letter(c_idx)}{r_idx}"
            # Strip illegal XML 1.0 control chars
            clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", val)
            escaped = _xml_escape(clean)
            cells_xml.append(
                f'<c r="{ref}" t="inlineStr" s="{style_id}">'
                f'<is><t xml:space="preserve">{escaped}</t></is></c>'
            )
        row_xml_parts.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        "</sheetView></sheetViews>"
        f"<cols>{cols_xml}</cols>"
        f"<sheetData>{''.join(row_xml_parts)}</sheetData>"
        "</worksheet>"
    )


def build_xlsx_bytes(named_tables: list[tuple[str, list[list[str]]]]) -> bytes:
    """Build a valid multi-sheet OOXML `.xlsx` workbook from `(sheet_name, rows)` pairs."""
    if not named_tables:
        named_tables = [("Empty", [[""]])]

    used_names: set[str] = set()
    sheets: list[tuple[str, list[list[str]]]] = [
        (_sanitize_sheet_name(name, used_names), rows) for name, rows in named_tables
    ]

    ct_overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        f"{ct_overrides}</Types>"
    )

    wb_sheets = "".join(
        f'<sheet name="{_xml_escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
        for i, (name, _) in enumerate(sheets, start=1)
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{wb_sheets}</sheets></workbook>"
    )

    wb_rels_items = "".join(
        f'<Relationship Id="rId{i}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    styles_rid = f"rId{len(sheets) + 1}"
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{wb_rels_items}"
        f'<Relationship Id="{styles_rid}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        "</Relationships>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types.encode("utf-8"))
        zf.writestr("_rels/.rels", _XLSX_RELS.encode("utf-8"))
        zf.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels.encode("utf-8"))
        zf.writestr("xl/styles.xml", _XLSX_STYLES.encode("utf-8"))
        for i, (_, rows) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", _build_worksheet_xml(rows).encode("utf-8"))
    return buf.getvalue()


def export_tables_xlsx(results: dict[str, OCRResult], out_dir: Path) -> tuple[Path | None, int]:
    """
    Extract all HTML/Markdown tables across processed documents into a single multi-sheet `.xlsx` workbook.

    Returns `(xlsx_path, total_table_count)`.
    """
    named_tables: list[tuple[str, list[list[str]]]] = []
    for name, res in sorted(results.items()):
        stem = safe_filename(Path(name).stem) or "Table"
        for page in sorted(res.pages, key=lambda p: p.page_num):
            page_tables = extract_tables_from_text(page.text)
            for t_idx, rows in enumerate(page_tables, start=1):
                multi = res.total_pages > 1 or len(page_tables) > 1
                sheet_name = f"{stem}_p{page.page_num + 1}_t{t_idx}" if multi else stem
                named_tables.append((sheet_name, rows))

    if not named_tables:
        return None, 0

    out_dir.mkdir(parents=True, exist_ok=True)
    if len(results) == 1:
        only_name = next(iter(results.keys()))
        fname = f"{safe_filename(Path(only_name).stem) or 'tables'}.xlsx"
    else:
        fname = "paraocr_tables.xlsx"

    xlsx_path = out_dir / fname
    xlsx_path.write_bytes(build_xlsx_bytes(named_tables))
    return xlsx_path, len(named_tables)
