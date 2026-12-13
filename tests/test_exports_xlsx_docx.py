"""Validation tests for zero-dependency .xlsx and .docx exports against local ProtonX test data."""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from paraocr.exports import (
    build_docx_bytes,
    build_xlsx_bytes,
    export_docx_bundle,
    export_tables_xlsx,
    extract_tables_from_text,
)
from paraocr.models import OCRResult, PageResult

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PROTONX_MD_DIR = _REPO_ROOT / "datasets" / "protonx_lighton3_0.8b_md"

_W_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
_S_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_FORBIDDEN_SHEET_CHARS = re.compile(r"[:\\/?*\[\]]")


def _assert_valid_docx(docx_bytes: bytes) -> ET.Element:
    """Verify OOXML .docx archive structure and well-formed XML; return parsed word/document.xml root."""
    import io

    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
        names = set(zf.namelist())
        required = {
            "[Content_Types].xml",
            "_rels/.rels",
            "word/_rels/document.xml.rels",
            "word/styles.xml",
            "word/document.xml",
        }
        assert required.issubset(names), f"Missing required DOCX parts: {required - names}"
        for part in names:
            ET.fromstring(zf.read(part))
        return ET.fromstring(zf.read("word/document.xml"))


def _assert_valid_xlsx(xlsx_bytes: bytes) -> tuple[list[str], list[list[list[str]]]]:
    """
    Verify OOXML .xlsx archive structure, Excel sheet-name constraints, and well-formed XML.

    Returns `(sheet_names, parsed_sheet_rows)`.
    """
    import io

    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        names = set(zf.namelist())
        required = {
            "[Content_Types].xml",
            "_rels/.rels",
            "xl/workbook.xml",
            "xl/_rels/workbook.xml.rels",
            "xl/styles.xml",
        }
        assert required.issubset(names), f"Missing required XLSX parts: {required - names}"
        for part in names:
            ET.fromstring(zf.read(part))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        sheet_elems = wb_root.findall(".//s:sheets/s:sheet", _S_NS)
        assert len(sheet_elems) >= 1

        sheet_names: list[str] = []
        seen_lower: set[str] = set()
        parsed_sheets: list[list[list[str]]] = []

        for idx, sh in enumerate(sheet_elems, start=1):
            sname = sh.attrib["name"]
            assert 1 <= len(sname) <= 31, f"Excel sheet name exceeds 31 chars: {sname!r}"
            assert not _FORBIDDEN_SHEET_CHARS.search(sname), f"Illegal sheet name chars: {sname!r}"
            assert sname.lower() not in seen_lower, f"Duplicate sheet name: {sname!r}"
            seen_lower.add(sname.lower())
            sheet_names.append(sname)

            ws_path = f"xl/worksheets/sheet{idx}.xml"
            assert ws_path in names
            ws_root = ET.fromstring(zf.read(ws_path))

            # Verify frozen header pane exists
            pane = ws_root.find(".//s:sheetViews/s:sheetView/s:pane", _S_NS)
            assert pane is not None and pane.attrib.get("state") == "frozen"

            rows: list[list[str]] = []
            for row_el in ws_root.findall(".//s:sheetData/s:row", _S_NS):
                vals: list[str] = []
                for cell_el in row_el.findall("s:c", _S_NS):
                    t_el = cell_el.find("s:is/s:t", _S_NS)
                    vals.append(t_el.text if (t_el is not None and t_el.text is not None) else "")
                rows.append(vals)
            parsed_sheets.append(rows)

        return sheet_names, parsed_sheets


def test_xlsx_and_docx_edge_cases(tmp_path: Path):
    """Validate XML escaping, long/duplicate sheet names, multi-page breaks, and truncated tables."""
    page0_text = (
        "# Báo cáo & Thuyết minh <2025>\n\n"
        "- Mục **quan trọng** với *chú thích* & `mã`\n\n"
        '<table><thead><tr><th>STT</th><th colspan="2">Khoản mục</th></tr></thead>'
        "<tbody><tr><td>1</td><td>*Tiền mặt* & Vàng</td><td>15.542.769"
    )
    page1_text = "## Trang 2\n\n| A | B |\n|---|---|\n| 100 | 200 |"

    res = OCRResult(
        source_path=str(tmp_path / "very_long_financial_report_2025_[draft]:final?.pdf"),
        total_pages=2,
        model="lightonai/LightOnOCR-3-0.8B",
        pages=[
            PageResult(page_num=0, text=page0_text, method="vlm_ocr"),
            PageResult(page_num=1, text=page1_text, method="vlm_ocr"),
        ],
    )

    # 1) DOCX validation (including page break & 2 tables)
    docx_bytes = build_docx_bytes(res)
    doc_root = _assert_valid_docx(docx_bytes)
    tables = doc_root.findall(".//w:tbl", _W_NS)
    assert len(tables) == 2
    page_breaks = doc_root.findall(".//w:br[@w:type='page']", _W_NS)
    assert len(page_breaks) == 1
    all_text = "".join(t.text or "" for t in doc_root.findall(".//w:t", _W_NS))
    assert "Báo cáo & Thuyết minh <2025>" in all_text
    assert "15.542.769" in all_text

    # 2) XLSX validation (duplicate/long/forbidden sheet names)
    xlsx_bytes = build_xlsx_bytes(
        [
            ("report:2025/[draft]*very_long_sheet_name_1", [["STT", "Giá trị"], ["1", "15.542.769"]]),
            ("report:2025/[draft]*very_long_sheet_name_1", [["A", "B"], ["x & y", "<ok>"]]),
        ]
    )
    sheet_names, parsed = _assert_valid_xlsx(xlsx_bytes)
    assert len(sheet_names) == 2
    assert parsed[0] == [["STT", "Giá trị"], ["1", "15.542.769"]]
    assert parsed[1] == [["A", "B"], ["x & y", "<ok>"]]


@pytest.mark.skipif(
    not _PROTONX_MD_DIR.exists() or not any(_PROTONX_MD_DIR.glob("*.md")),
    reason="Local ProtonX LightOnOCR-3 dataset not present in datasets/protonx_lighton3_0.8b_md",
)
def test_local_protonx_dataset_docx_and_xlsx_exports(tmp_path: Path):
    """
    End-to-end validation of .docx and .xlsx exports on all 12 real local ProtonX OCR outputs.

    Set PARAOCR_DUMP_EXPORTS_DIR=/path/to/dir to persist generated files for manual inspection.
    """
    dump_dir_env = os.environ.get("PARAOCR_DUMP_EXPORTS_DIR")
    out_dir = Path(dump_dir_env) if dump_dir_env else tmp_path / "protonx_exports"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, OCRResult] = {}
    expected_table_files: list[str] = []

    for md_path in sorted(_PROTONX_MD_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        pdf_name = f"{md_path.stem}.pdf"
        res = OCRResult(
            source_path=str(md_path),
            total_pages=1,
            model="lightonai/LightOnOCR-3-0.8B",
            pages=[PageResult(page_num=0, text=text, method="vlm_ocr")],
        )
        results[pdf_name] = res
        if extract_tables_from_text(text):
            expected_table_files.append(pdf_name)

        # Validate each individual .docx
        docx_path = export_docx_bundle({pdf_name: res}, out_dir / "individual_docx")
        assert docx_path is not None and docx_path.suffix == ".docx"
        doc_root = _assert_valid_docx(docx_path.read_bytes())
        if pdf_name in expected_table_files:
            assert len(doc_root.findall(".//w:tbl", _W_NS)) >= 1, f"Expected table in {pdf_name}"

    assert len(results) == 12
    assert len(expected_table_files) == 8

    # Validate batch DOCX ZIP archive
    docx_zip = export_docx_bundle(results, out_dir)
    assert docx_zip is not None and docx_zip.suffix == ".zip"
    with zipfile.ZipFile(docx_zip, "r") as zf:
        assert len(zf.namelist()) == 12
        for member in zf.namelist():
            assert member.endswith(".docx")
            _assert_valid_docx(zf.read(member))

    # Validate multi-sheet Excel XLSX workbook across all 12 files
    xlsx_path, table_count = export_tables_xlsx(results, out_dir)
    assert table_count == 8
    assert xlsx_path is not None and xlsx_path.suffix == ".xlsx"
    sheet_names, parsed_sheets = _assert_valid_xlsx(xlsx_path.read_bytes())
    assert len(sheet_names) == 8
    assert len(parsed_sheets) == 8

    # Spot-check real VCB balance-sheet Vietnamese content & figures inside the XLSX workbook
    vcb_sheets = [
        rows
        for name, rows in zip(sheet_names, parsed_sheets, strict=True)
        if "page8-VCB" in name
    ]
    assert len(vcb_sheets) == 1
    flat_vcb = " ".join(cell for row in vcb_sheets[0] for cell in row)
    assert "Tiền mặt, vàng bạc, đá quý" in flat_vcb
    assert "15.542.769" in flat_vcb
    assert "1.648.549.996" in flat_vcb
