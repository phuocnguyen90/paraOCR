"""Modern 2026 Gradio 5+/6+ Document Workbench for paraOCR v3.1 (smart preview, CSV/MD exports, telemetry)."""

from __future__ import annotations

import html
import inspect
import io
import json
import logging
import re
import shutil
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from .config import DEFAULT_MODEL, MODEL_PRESETS, InferenceConfig, OCRConfig, RenderConfig
from .exports import (
    export_docx_bundle,
    export_markdown_bundle,
    export_tables_xlsx,
    extract_tables_from_text,
    table_to_csv_string,
)
from .grounding import draw_grounding_overlay
from .models import OCRResult
from .pipeline import OCRPipeline
from .renderer import render_page_to_bytes
from .utils import SUPPORTED_EXTENSIONS, safe_filename
from .vlm_client import AsyncVLMClient

if TYPE_CHECKING:
    import gradio as gr

_PIPE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_SEP_ROW_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
_HTML_BLOCK_RE = re.compile(r"(<table\b[^>]*>.*?(?:</table>|$))", re.IGNORECASE | re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_UL_RE = re.compile(r"^\s*[-*+]\s+(.*)$")
_OL_RE = re.compile(r"^\s*\d+\.\s+(.*)$")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_INLINE_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")

_SAFE_HTML_TAGS = frozenset(
    {
        "table",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "th",
        "td",
        "caption",
        "colgroup",
        "col",
        "p",
        "br",
        "hr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "ul",
        "ol",
        "li",
        "strong",
        "b",
        "em",
        "i",
        "u",
        "s",
        "del",
        "code",
        "pre",
        "blockquote",
        "sup",
        "sub",
        "span",
        "div",
    }
)
_VOID_TAGS = frozenset({"br", "hr", "col"})
_DROP_CONTENT_TAGS = frozenset({"script", "style", "iframe", "object", "embed"})
_SAFE_ALIGN = frozenset({"left", "center", "right"})

_I18N: dict[str, dict[str, str]] = {
    "EN": {
        "subtitle": "Local VLM Document Workbench",
        "docs_label": "Documents (PDF, PNG, JPG, TIFF, or ZIP)",
        "mode_label": "Extraction Mode",
        "mode_info": (
            "plain: fast Markdown/HTML/tables for Word & Excel · "
            "grounding: adds [0..1000] layout boxes overlaid on the scan"
        ),
        "mode_hint_plain": (
            "<strong>Plain mode:</strong> Extracts clean Markdown, HTML tables &amp; LaTeX — "
            "fastest and recommended for Word (.docx) and Excel (.xlsx) exports."
        ),
        "mode_hint_grounding": (
            "<strong>Grounding mode:</strong> Adds <code>[0..1000]</code> layout bounding boxes "
            "(title, table, text, figure) overlaid on the source image and exported to JSON."
        ),
        "run_btn": "Run OCR",
        "idle_banner": "Idle — upload files and click Run OCR.",
        "exports_acc": "Exports",
        "docx_label": "Word Document (.docx / .zip)",
        "xlsx_label": "Excel Tables (.xlsx)",
        "md_label": "Markdown (.md / .zip)",
        "jsonl_label": "Structured Archive (.jsonl)",
        "advanced_acc": "Engine & Advanced Settings",
        "refresh_btn": "Check Engine & Refresh Models",
        "prev_btn": "Prev",
        "next_btn": "Next",
        "source_img": "Source Page (with Grounding Overlay)",
        "empty_title": "Ready to extract",
        "empty_body": (
            "Upload one or more PDFs, images, or a ZIP archive on the left and click "
            "<strong>Run OCR</strong>. Extracted Markdown, financial tables, and layout overlays "
            "will appear here side by side with Word (.docx), Excel (.xlsx), and Markdown exports."
        ),
    },
    "VI": {
        "subtitle": "Trạm xử lý tài liệu VLM cục bộ",
        "docs_label": "Tài liệu (PDF, PNG, JPG, TIFF hoặc ZIP)",
        "mode_label": "Chế độ trích xuất OCR",
        "mode_info": (
            "plain: xuất Markdown/bảng HTML nhanh cho Word & Excel · "
            "grounding: kèm khung tọa độ bố cục [0..1000] phủ lên trang gốc"
        ),
        "mode_hint_plain": (
            "<strong>Chế độ Plain:</strong> Trích xuất Markdown, bảng HTML &amp; công thức LaTeX sạch — "
            "nhanh nhất và tối ưu cho xuất Word (.docx) &amp; Excel (.xlsx)."
        ),
        "mode_hint_grounding": (
            "<strong>Chế độ Grounding:</strong> Bổ sung khung tọa độ bố cục <code>[0..1000]</code> "
            "(tiêu đề, bảng, văn bản, hình ảnh) vẽ đè lên ảnh gốc và xuất JSON."
        ),
        "run_btn": "Chạy OCR",
        "idle_banner": "Sẵn sàng — tải tài liệu lên và nhấn Chạy OCR.",
        "exports_acc": "Xuất tệp",
        "docx_label": "Tài liệu Word (.docx / .zip)",
        "xlsx_label": "Bảng Excel (.xlsx)",
        "md_label": "Markdown (.md / .zip)",
        "jsonl_label": "Dữ liệu có cấu trúc (.jsonl)",
        "advanced_acc": "Cài đặt nâng cao & Máy chủ",
        "refresh_btn": "Kiểm tra máy chủ & Tải lại model",
        "prev_btn": "Trước",
        "next_btn": "Sau",
        "source_img": "Trang gốc (kèm khung tọa độ)",
        "empty_title": "Sẵn sàng trích xuất",
        "empty_body": (
            "Tải lên một hoặc nhiều tệp PDF, hình ảnh hoặc ZIP ở cột trái rồi nhấn "
            "<strong>Chạy OCR</strong>. Văn bản Markdown, bảng số liệu và khung bố cục "
            "sẽ hiển thị song song cùng tệp xuất Word (.docx), Excel (.xlsx) và Markdown."
        ),
    },
}


def _tr(lang: str, key: str) -> str:
    table = _I18N.get(lang, _I18N["EN"])
    return table.get(key, _I18N["EN"][key])


def _render_mode_hint_html(mode: str, lang: str = "EN") -> str:
    key = "mode_hint_grounding" if mode == "grounding" else "mode_hint_plain"
    return f"<div class='pocr-mode-hint'>{_tr(lang, key)}</div>"

_APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --pocr-accent: #2563eb;
  --pocr-accent-hover: #1d4ed8;
  --pocr-border: rgba(100, 116, 139, 0.22);
  --pocr-surface-subtle: rgba(100, 116, 139, 0.06);
  --pocr-radius: 8px;
}

.gradio-container {
  max-width: 1680px !important;
  margin: 0 auto !important;
  padding: 14px 20px 24px !important;
  font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

::selection {
  background: rgba(37, 99, 235, 0.2);
}

footer, .built-with {
  display: none !important;
}

/* Top Workbench Header */
.pocr-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 10px 14px;
  margin-bottom: 12px;
  border: 1px solid var(--pocr-border);
  border-radius: var(--pocr-radius);
  background: var(--pocr-surface-subtle);
}
.pocr-brand {
  display: flex;
  align-items: baseline;
  gap: 10px;
}
.pocr-wordmark {
  font-size: 17px;
  font-weight: 700;
  letter-spacing: -0.025em;
}
.pocr-ver {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 11px;
  font-weight: 500;
  padding: 2px 6px;
  border-radius: 999px;
  border: 1px solid var(--pocr-border);
  opacity: 0.85;
}
.pocr-subtitle {
  font-size: 13px;
  opacity: 0.7;
}

/* Engine Health Pill */
.pocr-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 12.5px;
  font-weight: 500;
  padding: 5px 11px;
  border-radius: 999px;
  border: 1px solid var(--pocr-border);
  white-space: nowrap;
}
.pocr-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}
.pocr-dot-ok { background: #16a34a; box-shadow: 0 0 0 3px rgba(22, 163, 74, 0.18); }
.pocr-dot-warn { background: #d97706; box-shadow: 0 0 0 3px rgba(217, 119, 6, 0.18); }
.pocr-dot-idle { background: #64748b; }

/* Primary Action & Controls */
button.primary {
  background: var(--pocr-accent) !important;
  border-color: var(--pocr-accent) !important;
  color: #ffffff !important;
  font-weight: 600 !important;
  border-radius: var(--pocr-radius) !important;
  transition: background-color 150ms ease, transform 120ms ease !important;
}
button.primary:hover {
  background: var(--pocr-accent-hover) !important;
  border-color: var(--pocr-accent-hover) !important;
}

.pocr-page-counter {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 38px;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 12.5px;
  font-variant-numeric: tabular-nums;
  border: 1px solid var(--pocr-border);
  border-radius: var(--pocr-radius);
  background: var(--pocr-surface-subtle);
  padding: 0 10px;
}

.pocr-run-banner {
  font-size: 13px;
  line-height: 1.45;
  padding: 8px 12px;
  border-radius: var(--pocr-radius);
  border: 1px solid var(--pocr-border);
  background: var(--pocr-surface-subtle);
  font-variant-numeric: tabular-nums;
}
.pocr-mode-hint {
  font-size: 12px;
  line-height: 1.45;
  padding: 7px 10px;
  border-radius: var(--pocr-radius);
  border: 1px solid var(--pocr-border);
  background: var(--pocr-surface-subtle);
  opacity: 0.88;
}

/* Rendered Preview Surface */
.paraocr-preview {
  font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  line-height: 1.58;
  font-size: 14px;
  padding: 16px 18px;
  min-height: 580px;
  max-height: 680px;
  overflow: auto;
  border: 1px solid var(--pocr-border);
  border-radius: var(--pocr-radius);
}
.paraocr-empty {
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: flex-start;
  min-height: 520px;
  padding: 24px;
  max-width: 52ch;
  opacity: 0.78;
}
.paraocr-empty-title {
  font-size: 15px;
  font-weight: 600;
  margin-bottom: 6px;
}
.paraocr-empty-body {
  font-size: 13.5px;
  line-height: 1.55;
}
.paraocr-preview h1, .paraocr-preview h2, .paraocr-preview h3,
.paraocr-preview h4, .paraocr-preview h5, .paraocr-preview h6 {
  margin: 0.85em 0 0.35em;
  line-height: 1.25;
  font-weight: 600;
  letter-spacing: -0.015em;
}
.paraocr-preview p { margin: 0.45em 0; max-width: 72ch; }
.paraocr-preview ul, .paraocr-preview ol { margin: 0.45em 0; padding-left: 1.5em; }
.paraocr-preview pre {
  padding: 10px 12px;
  border-radius: 6px;
  background: rgba(100, 116, 139, 0.12);
  overflow-x: auto;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
}
.paraocr-preview code {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.88em;
  padding: 1px 5px;
  border-radius: 4px;
  background: rgba(100, 116, 139, 0.14);
}
.paraocr-preview pre code { padding: 0; background: transparent; }
.paraocr-preview blockquote {
  margin: 0.55em 0;
  padding: 4px 12px;
  border-left: 1px solid rgba(100, 116, 139, 0.45);
  opacity: 0.9;
}
.paraocr-preview table {
  border-collapse: collapse;
  width: 100%;
  margin: 0.7em 0;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
.paraocr-preview th, .paraocr-preview td {
  border: 1px solid rgba(100, 116, 139, 0.28);
  padding: 6px 10px;
  vertical-align: top;
  text-align: left;
}
.paraocr-preview thead th {
  background: rgba(100, 116, 139, 0.12);
  font-weight: 600;
}
.paraocr-preview tbody tr:nth-child(even) {
  background: rgba(100, 116, 139, 0.045);
}
.paraocr-format-badge {
  display: inline-block;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 11px;
  font-weight: 500;
  letter-spacing: 0.02em;
  text-transform: uppercase;
  padding: 2px 7px;
  border-radius: 999px;
  border: 1px solid var(--pocr-border);
  background: var(--pocr-surface-subtle);
  margin-bottom: 10px;
  opacity: 0.85;
}
.paraocr-img-placeholder {
  display: inline-block;
  font-size: 12px;
  font-style: italic;
  padding: 2px 8px;
  border-radius: 4px;
  border: 1px dashed rgba(100, 116, 139, 0.45);
  opacity: 0.78;
}
"""


def _render_inline_md(text: str) -> str:
    """Escape raw text and convert safe inline Markdown (**bold**, *italic*, `code`, image placeholders)."""
    escaped = html.escape(text, quote=True)
    code_slots: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        code_slots.append(f"<code>{m.group(1)}</code>")
        return f"\x00CODE{len(code_slots) - 1}\x00"

    escaped = _INLINE_CODE_RE.sub(_stash_code, escaped)
    escaped = _INLINE_IMG_RE.sub(
        lambda m: f"<span class='paraocr-img-placeholder'>[{m.group(1) or 'image'}: {m.group(2)}]</span>",
        escaped,
    )
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = _ITALIC_RE.sub(r"<em>\1</em>", escaped)
    for idx, slot in enumerate(code_slots):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", slot)
    return escaped


class _SafeHTMLSanitizer(HTMLParser):
    """Allowlist HTML sanitizer for VLM-emitted HTML tables/blocks with auto-close on truncation."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._out: list[str] = []
        self._open_tags: list[str] = []
        self._drop_depth = 0
        self._in_pre = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in _DROP_CONTENT_TAGS:
            self._drop_depth += 1
            return
        if self._drop_depth > 0 or low not in _SAFE_HTML_TAGS:
            return
        if low == "pre":
            self._in_pre += 1

        safe_attrs: list[str] = []
        for k, v in attrs:
            kl = k.lower()
            if v is None:
                continue
            if kl in {"colspan", "rowspan"} and v.strip().isdigit():
                val = max(1, min(int(v.strip()), 50))
                safe_attrs.append(f'{kl}="{val}"')
            elif kl == "align" and v.strip().lower() in _SAFE_ALIGN:
                safe_attrs.append(f'align="{v.strip().lower()}"')

        attr_str = (" " + " ".join(safe_attrs)) if safe_attrs else ""
        self._out.append(f"<{low}{attr_str}>")
        if low not in _VOID_TAGS:
            self._open_tags.append(low)

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in _DROP_CONTENT_TAGS:
            self._drop_depth = max(0, self._drop_depth - 1)
            return
        if self._drop_depth > 0 or low not in _SAFE_HTML_TAGS or low in _VOID_TAGS:
            return
        if low == "pre":
            self._in_pre = max(0, self._in_pre - 1)
        if low in self._open_tags:
            while self._open_tags:
                top = self._open_tags.pop()
                self._out.append(f"</{top}>")
                if top == low:
                    break

    def handle_data(self, data: str) -> None:
        if self._drop_depth > 0:
            return
        if self._in_pre > 0:
            self._out.append(html.escape(data, quote=True))
        else:
            self._out.append(_render_inline_md(data))

    def get_html(self) -> str:
        while self._open_tags:
            self._out.append(f"</{self._open_tags.pop()}>")
        return "".join(self._out)


def _sanitize_html_fragment(fragment: str) -> str:
    cleaned = re.sub(r"<[^>]*$", "", fragment)
    parser = _SafeHTMLSanitizer()
    parser.feed(cleaned)
    parser.close()
    return parser.get_html()


def detect_output_format(text: str) -> str:
    """Classify OCR output as 'empty', 'html', 'markdown', or 'mixed'."""
    stripped = (text or "").strip()
    if not stripped:
        return "empty"
    has_html_table = bool(re.search(r"<table\b[^>]*>.*?<tr\b", stripped, re.IGNORECASE | re.DOTALL))
    if not has_html_table:
        return "markdown"
    outside = _HTML_BLOCK_RE.sub("", stripped).strip()
    return "mixed" if outside else "html"


def _normalize_markdown_for_preview(md: str) -> str:
    """Unwrap bare <table> around pipe tables and pad ragged GFM table rows."""
    if not md:
        return ""
    text = md
    if "<table>" in text.lower() and "<tr" not in text.lower():
        text = re.sub(r"</?table\s*>", "", text, flags=re.IGNORECASE)

    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and _PIPE_ROW_RE.match(lines[i]) and _SEP_ROW_RE.match(lines[i + 1]):
            block: list[str] = [lines[i], lines[i + 1]]
            i += 2
            while i < len(lines) and _PIPE_ROW_RE.match(lines[i]):
                block.append(lines[i])
                i += 1

            split_rows = [[c.strip() for c in row.strip().strip("|").split("|")] for row in block]
            max_cols = max(len(r) for r in split_rows)

            header = split_rows[0] + [""] * (max_cols - len(split_rows[0]))
            sep = ["---"] * max_cols
            out.append("| " + " | ".join(header) + " |")
            out.append("| " + " | ".join(sep) + " |")
            for row in split_rows[2:]:
                padded = row + [""] * (max_cols - len(row))
                out.append("| " + " | ".join(padded) + " |")
        else:
            out.append(lines[i])
            i += 1

    return "\n".join(out)


def _render_markdown_segment_to_html(md_segment: str) -> str:
    """Convert a Markdown segment (headings, pipe tables, lists, code, paragraphs) to safe HTML."""
    normalized = _normalize_markdown_for_preview(md_segment)
    lines = normalized.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            i += 1
            code_lines: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            out.append(f"<pre><code>{html.escape(chr(10).join(code_lines), quote=True)}</code></pre>")
            continue

        if i + 1 < n and _PIPE_ROW_RE.match(line) and _SEP_ROW_RE.match(lines[i + 1]):
            header_cells = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            body_rows: list[list[str]] = []
            while i < n and _PIPE_ROW_RE.match(lines[i]):
                body_rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            max_cols = max([len(header_cells)] + [len(r) for r in body_rows])
            header_cells += [""] * (max_cols - len(header_cells))
            ths = "".join(f"<th>{_render_inline_md(c)}</th>" for c in header_cells)
            trs: list[str] = []
            for row in body_rows:
                padded = row + [""] * (max_cols - len(row))
                tds = "".join(f"<td>{_render_inline_md(c)}</td>" for c in padded)
                trs.append(f"<tr>{tds}</tr>")
            out.append(
                f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"
            )
            continue

        hm = _HEADING_RE.match(stripped)
        if hm:
            lvl = len(hm.group(1))
            out.append(f"<h{lvl}>{_render_inline_md(hm.group(2).strip())}</h{lvl}>")
            i += 1
            continue

        if re.match(r"^([-*_])\1{2,}$", stripped):
            out.append("<hr>")
            i += 1
            continue

        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f"<blockquote>{_render_inline_md(' '.join(quote_lines))}</blockquote>")
            continue

        if _UL_RE.match(line):
            items: list[str] = []
            while i < n:
                um = _UL_RE.match(lines[i])
                if not um:
                    break
                items.append(f"<li>{_render_inline_md(um.group(1).strip())}</li>")
                i += 1
            out.append(f"<ul>{''.join(items)}</ul>")
            continue

        if _OL_RE.match(line):
            items = []
            while i < n:
                om = _OL_RE.match(lines[i])
                if not om:
                    break
                items.append(f"<li>{_render_inline_md(om.group(1).strip())}</li>")
                i += 1
            out.append(f"<ol>{''.join(items)}</ol>")
            continue

        para_lines: list[str] = [stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s.startswith("```")
                or nxt_s.startswith(">")
                or _HEADING_RE.match(nxt_s)
                or _UL_RE.match(nxt)
                or _OL_RE.match(nxt)
                or (i + 1 < n and _PIPE_ROW_RE.match(nxt) and _SEP_ROW_RE.match(lines[i + 1]))
            ):
                break
            para_lines.append(nxt_s)
            i += 1
        out.append(f"<p>{'<br>'.join(_render_inline_md(p) for p in para_lines)}</p>")

    return "\n".join(out)


def render_smart_preview(text: str, *, lang: str = "EN") -> str:
    """
    Smart MD/HTML renderer for Gradio `gr.HTML`:
      - Detects HTML `<table>` blocks (even if truncated), Markdown pipe tables, or mixed MD+HTML.
      - Sanitizes HTML with a strict tag/attribute allowlist (XSS-safe).
      - Renders inline Markdown (`*italic*`, `**bold**`, `` `code` ``) inside HTML `<td>` cells.
    """
    fmt = detect_output_format(text)
    if fmt == "empty":
        return (
            "<div class='paraocr-preview'>"
            "<div class='paraocr-empty'>"
            f"<div class='paraocr-empty-title'>{_tr(lang, 'empty_title')}</div>"
            f"<div class='paraocr-empty-body'>{_tr(lang, 'empty_body')}</div>"
            "</div></div>"
        )

    working = text
    if "<table>" in working.lower() and "<tr" not in working.lower():
        working = re.sub(r"</?table\s*>", "", working, flags=re.IGNORECASE)

    parts = _HTML_BLOCK_RE.split(working)
    rendered_parts: list[str] = []
    for part in parts:
        if not part.strip():
            continue
        if _HTML_BLOCK_RE.fullmatch(part.strip()):
            rendered_parts.append(_sanitize_html_fragment(part))
        else:
            rendered_parts.append(_render_markdown_segment_to_html(part))

    badge = f"<div class='paraocr-format-badge'>Rendered: {fmt}</div>"
    return f"<div class='paraocr-preview'>{badge}{''.join(rendered_parts)}</div>"


def _render_engine_status_html(
    *,
    state: str,
    label: str,
    lang: str = "EN",
) -> str:
    dot_cls = {
        "ok": "pocr-dot-ok",
        "warn": "pocr-dot-warn",
    }.get(state, "pocr-dot-idle")
    safe_label = html.escape(label, quote=True)
    subtitle = html.escape(_tr(lang, "subtitle"), quote=True)
    return (
        "<div class='pocr-topbar'>"
        "<div class='pocr-brand'>"
        "<span class='pocr-wordmark'>paraOCR</span>"
        "<span class='pocr-ver'>v3.1</span>"
        f"<span class='pocr-subtitle'>{subtitle}</span>"
        "</div>"
        f"<div class='pocr-status-pill'><span class='pocr-dot {dot_cls}'></span>{safe_label}</div>"
        "</div>"
    )


def _render_page_counter_html(page_idx: int, total_pages: int) -> str:
    if total_pages <= 0:
        return "<div class='pocr-page-counter'>Page — / —</div>"
    return f"<div class='pocr-page-counter'>Page {page_idx + 1} / {total_pages}</div>"


def _format_tables_preview(text: str) -> str:
    tables = extract_tables_from_text(text)
    if not tables:
        return "# No structured tables detected on this page."
    chunks: list[str] = []
    for idx, rows in enumerate(tables, start=1):
        chunks.append(f"# Table {idx} ({len(rows)} rows x {len(rows[0])} cols)\n{table_to_csv_string(rows)}")
    return "\n".join(chunks).strip()


class _MemoryLogHandler(logging.Handler):
    """Ring-buffer logging handler used to surface live paraOCR debug logs in the Web UI."""

    def __init__(self, max_lines: int = 200) -> None:
        super().__init__()
        self.lines: list[str] = []
        self._max_lines = max_lines

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
        except Exception:
            msg = record.getMessage()
        self.lines.append(msg)
        if len(self.lines) > self._max_lines:
            self.lines = self.lines[-self._max_lines :]


def _extract_uploads(uploaded_files: Any, dest_dir: Path) -> list[Path]:
    """Safely copy uploaded files and extract supported documents from ZIPs (zip-slip safe)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if not uploaded_files:
        return []
    if not isinstance(uploaded_files, (list, tuple)):
        uploaded_files = [uploaded_files]

    collected: list[Path] = []
    for item in uploaded_files:
        src = Path(item if isinstance(item, (str, Path)) else getattr(item, "name", str(item)))
        if not src.exists():
            continue

        if src.suffix.lower() == ".zip" and zipfile.is_zipfile(src):
            with zipfile.ZipFile(src, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    member_name = Path(info.filename).name
                    if not member_name or Path(member_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                        continue
                    target = (dest_dir / safe_filename(member_name)).resolve()
                    if dest_dir.resolve() not in target.parents:
                        continue
                    with zf.open(info) as zsrc, open(target, "wb") as dst:
                        shutil.copyfileobj(zsrc, dst)
                    collected.append(target)
        elif src.suffix.lower() in SUPPORTED_EXTENSIONS:
            target = dest_dir / safe_filename(src.name)
            shutil.copy2(src, target)
            collected.append(target)

    return collected


def _build_theme() -> Any:
    import gradio as gr

    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    ).set(
        button_primary_background_fill="#2563eb",
        button_primary_background_fill_hover="#1d4ed8",
        button_primary_text_color="#ffffff",
        block_radius="8px",
        input_radius="8px",
        button_large_radius="8px",
        button_small_radius="6px",
        block_shadow="none",
        block_border_width="1px",
    )


def build_webui(
    *,
    default_base_url: str = "http://127.0.0.1:8000/v1",
    default_model: str = DEFAULT_MODEL,
    default_debug: bool = False,
) -> gr.Blocks:
    """Create the modern 2026 paraOCR v3.1 Gradio Workbench."""
    import gradio as gr

    model_choices = list(MODEL_PRESETS.values())
    if default_model not in model_choices:
        model_choices.insert(0, default_model)

    theme = _build_theme()
    blocks_kwargs: dict[str, Any] = {"title": "paraOCR v3.1 — Local VLM Document Workbench"}
    sig_params = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" in sig_params:
        blocks_kwargs["theme"] = theme
    if "css" in sig_params:
        blocks_kwargs["css"] = _APP_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        # Top Application Bar with live Engine Status pill + EN/VI toggle
        with gr.Row(equal_height=True):
            topbar_html = gr.HTML(
                value=_render_engine_status_html(
                    state="idle",
                    label=f"Checking engine at {default_base_url}...",
                    lang="EN",
                ),
                scale=9,
            )
            lang_radio = gr.Radio(
                choices=["EN", "VI"],
                value="EN",
                show_label=False,
                container=False,
                scale=1,
                min_width=110,
            )

        results_state = gr.State({})  # filename -> OCRResult
        debug_state = gr.State({})  # batch-level telemetry
        page_idx_state = gr.State(0)  # 0-indexed active page
        engine_status_state = gr.State(("idle", f"Checking engine at {default_base_url}..."))

        with gr.Row(equal_height=False):
            # -----------------------------------------------------------------
            # Left Rail: Upload, Run, Exports, and Collapsible Advanced Settings
            # -----------------------------------------------------------------
            with gr.Column(scale=1, min_width=310):
                files_in = gr.File(
                    label=_tr("EN", "docs_label"),
                    file_count="multiple",
                )
                mode_radio = gr.Radio(
                    label=_tr("EN", "mode_label"),
                    info=_tr("EN", "mode_info"),
                    choices=["plain", "grounding"],
                    value="plain",
                )
                mode_hint_html = gr.HTML(value=_render_mode_hint_html("plain", "EN"))
                run_btn = gr.Button(_tr("EN", "run_btn"), variant="primary", size="lg")
                status_md = gr.Markdown(
                    value=f"<div class='pocr-run-banner'>{_tr('EN', 'idle_banner')}</div>"
                )

                with gr.Accordion(_tr("EN", "exports_acc"), open=True) as exports_acc:
                    docx_export = gr.File(label=_tr("EN", "docx_label"), interactive=False)
                    xlsx_export = gr.File(label=_tr("EN", "xlsx_label"), interactive=False)
                    md_export = gr.File(label=_tr("EN", "md_label"), interactive=False)
                    jsonl_export = gr.File(label=_tr("EN", "jsonl_label"), interactive=False)

                with gr.Accordion(_tr("EN", "advanced_acc"), open=False) as advanced_acc:
                    base_url = gr.Textbox(
                        label="OpenAI-Compatible Base URL",
                        value=default_base_url,
                    )
                    api_key = gr.Textbox(label="API Key", value="EMPTY", type="password")
                    model_dd = gr.Dropdown(
                        label="Model",
                        choices=model_choices,
                        value=default_model,
                        allow_custom_value=True,
                    )
                    refresh_btn = gr.Button("Check Engine & Refresh Models", size="sm")
                    custom_prompt = gr.Textbox(
                        label="Custom Prompt (auto-filled for PaddleOCR-VL / Nemotron)",
                        value="OCR:" if "paddleocr-vl" in default_model.lower() else "",
                        placeholder="Leave empty for LightOnOCR-3",
                    )
                    with gr.Row():
                        concurrency = gr.Slider(
                            label="Concurrency", minimum=1, maximum=64, value=8, step=1
                        )
                        dpi = gr.Slider(label="Render DPI", minimum=100, maximum=300, value=200, step=25)
                    with gr.Row():
                        max_tokens = gr.Slider(
                            label="Max Tokens / Page",
                            minimum=256,
                            maximum=6144,
                            value=4096,
                            step=256,
                        )
                        rep_penalty = gr.Slider(
                            label="Repetition Penalty",
                            minimum=1.0,
                            maximum=1.3,
                            value=1.1,
                            step=0.05,
                        )
                    debug_cb = gr.Checkbox(
                        label="Debug Mode (verbose logs + telemetry)",
                        value=default_debug,
                    )

            # -----------------------------------------------------------------
            # Right Workbench: Document Bar + 50/50 Verification Split Canvas
            # -----------------------------------------------------------------
            with gr.Column(scale=3, min_width=640):
                with gr.Row(equal_height=True):
                    doc_select = gr.Dropdown(
                        label="Document",
                        choices=[],
                        interactive=True,
                        scale=5,
                        show_label=False,
                        container=False,
                    )
                    prev_btn = gr.Button("Prev", size="sm", scale=1, min_width=72)
                    page_counter = gr.HTML(value=_render_page_counter_html(0, 0))
                    next_btn = gr.Button("Next", size="sm", scale=1, min_width=72)

                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        page_img = gr.Image(
                            label="Source Page (with Grounding Overlay)",
                            type="pil",
                            height=620,
                        )
                    with gr.Column(scale=1):
                        with gr.Tabs():
                            with gr.Tab("Preview"):
                                rendered_preview = gr.HTML(value=render_smart_preview(""))
                            with gr.Tab("Raw"):
                                raw_md = gr.Code(language="markdown", label="Raw Markdown / HTML")
                            with gr.Tab("Tables (CSV)"):
                                tables_csv_code = gr.Code(
                                    language="shell",
                                    label="Extracted Tables (CSV Preview)",
                                )
                            with gr.Tab("Grounding"):
                                grounding_json = gr.Code(language="json", label="Layout Boxes [0..1000]")
                            with gr.Tab("Telemetry"):
                                debug_json = gr.Code(language="json", label="Run & Page Telemetry")

        # ---------------------------------------------------------------------
        # Helpers & Event Handlers
        # ---------------------------------------------------------------------
        async def _probe_engine(url: str, key: str, current_model: str, lang: str):
            clean_url = (url or default_base_url).strip()
            inf_cfg = InferenceConfig(
                base_url=clean_url,
                api_key=(key or "EMPTY").strip() or "EMPTY",
                model=current_model or default_model,
            )
            try:
                async with AsyncVLMClient(inf_cfg) as client:
                    resp = await client.client.get("/models", timeout=5.0)
                    if resp.status_code != 200:
                        st = ("warn", f"Engine HTTP {resp.status_code} · {clean_url}")
                        return (
                            _render_engine_status_html(state=st[0], label=st[1], lang=lang),
                            st,
                            gr.update(),
                        )
                    data = resp.json()
                    live_ids = [
                        item.get("id")
                        for item in (data.get("data") or [])
                        if isinstance(item, dict) and item.get("id")
                    ]
                    merged = list(dict.fromkeys([*live_ids, *model_choices]))
                    selected = live_ids[0] if live_ids else current_model
                    detail = ""
                    if data.get("data"):
                        first = data["data"][0]
                        owned = first.get("owned_by", "")
                        ftype = (first.get("meta") or {}).get("ftype", "")
                        tags = [t for t in (owned, ftype) if t]
                        if tags:
                            detail = f" ({' · '.join(tags)})"
                    st = ("ok", f"Connected · {selected}{detail}")
                    return (
                        _render_engine_status_html(state=st[0], label=st[1], lang=lang),
                        st,
                        gr.update(choices=merged, value=selected),
                    )
            except Exception:
                st = ("warn", f"Engine Offline · {clean_url}")
                return (
                    _render_engine_status_html(state=st[0], label=st[1], lang=lang),
                    st,
                    gr.update(),
                )

        def _format_debug_payload(
            res: OCRResult | None,
            page_idx: int,
            batch_debug: dict[str, Any],
        ) -> str:
            payload: dict[str, Any] = dict(batch_debug or {})
            if res is not None and res.pages:
                idx = max(0, min(int(page_idx or 0), len(res.pages) - 1))
                p = res.pages[idx]
                tps = (
                    round(p.completion_tokens / p.inference_seconds, 2)
                    if p.inference_seconds > 0 and p.completion_tokens > 0
                    else 0.0
                )
                payload["selected_page"] = {
                    "file": Path(res.source_path).name,
                    "page_num": p.page_num,
                    "total_pages": res.total_pages,
                    "method": p.method,
                    "detected_format": detect_output_format(p.text),
                    "tables_detected": len(extract_tables_from_text(p.text)),
                    "render_seconds": round(p.render_seconds, 3),
                    "inference_seconds": round(p.inference_seconds, 3),
                    "prompt_tokens": p.prompt_tokens,
                    "completion_tokens": p.completion_tokens,
                    "decode_tok_per_sec": tps,
                    "output_chars": len(p.text),
                    "grounding_boxes": len(p.grounding),
                    "error": res.error,
                }
            return json.dumps(payload, indent=2, ensure_ascii=False)

        def _render_page_view(
            results_map: dict[str, OCRResult],
            doc_name: str | None,
            page_idx: int,
            render_dpi: int,
            batch_debug: dict[str, Any],
        ):
            if not doc_name or doc_name not in results_map:
                return (
                    0,
                    _render_page_counter_html(0, 0),
                    None,
                    render_smart_preview(""),
                    "",
                    "# No structured tables detected on this page.",
                    "[]",
                    _format_debug_payload(None, 0, batch_debug),
                )
            res = results_map[doc_name]
            total = len(res.pages)
            idx = max(0, min(int(page_idx or 0), max(0, total - 1)))
            page = res.pages[idx] if res.pages else None
            if page is None:
                return (
                    idx,
                    _render_page_counter_html(idx, total),
                    None,
                    render_smart_preview(""),
                    "",
                    "# No structured tables detected on this page.",
                    "[]",
                    _format_debug_payload(res, idx, batch_debug),
                )

            try:
                rendered = render_page_to_bytes(
                    res.source_path, page.page_num, res.total_pages, dpi=int(render_dpi)
                )
                img = Image.open(io.BytesIO(rendered.image_bytes)).convert("RGB")
                if page.grounding:
                    img = draw_grounding_overlay(img, page.grounding)
            except Exception:
                img = None

            g_json = json.dumps([b.to_dict() for b in page.grounding], indent=2, ensure_ascii=False)
            dbg_str = _format_debug_payload(res, idx, batch_debug)
            return (
                idx,
                _render_page_counter_html(idx, total),
                img,
                render_smart_preview(page.text),
                page.text,
                _format_tables_preview(page.text),
                g_json,
                dbg_str,
            )

        def _step_page(
            delta: int,
            results_map: dict[str, OCRResult],
            doc_name: str | None,
            cur_idx: int,
            render_dpi: int,
            batch_debug: dict[str, Any],
        ):
            return _render_page_view(
                results_map, doc_name, int(cur_idx or 0) + delta, render_dpi, batch_debug
            )

        def _on_doc_change(
            results_map: dict[str, OCRResult],
            doc_name: str | None,
            render_dpi: int,
            batch_debug: dict[str, Any],
        ):
            return _render_page_view(results_map, doc_name, 0, render_dpi, batch_debug)

        async def _run_batch(
            files,
            url,
            key,
            model,
            prompt_txt,
            mode,
            conc,
            render_dpi,
            max_tok,
            rep_pen,
            debug_enabled,
        ):
            empty_preview = render_smart_preview("")
            empty_csv = "# No structured tables detected on this page."

            def _banner(msg: str) -> str:
                return f"<div class='pocr-run-banner'>{msg}</div>"

            if not files:
                yield (
                    {},
                    {},
                    gr.update(choices=[], value=None),
                    0,
                    _render_page_counter_html(0, 0),
                    None,
                    empty_preview,
                    "",
                    empty_csv,
                    "[]",
                    "{}",
                    _banner("Upload at least one PDF, image, or ZIP file."),
                    None,
                    None,
                    None,
                    None,
                )
                return

            session_dir = Path(tempfile.mkdtemp(prefix="paraocr_v3_"))
            input_dir = session_dir / "inputs"
            extracted = _extract_uploads(files, input_dir)
            if not extracted:
                yield (
                    {},
                    {},
                    gr.update(choices=[], value=None),
                    0,
                    _render_page_counter_html(0, 0),
                    None,
                    empty_preview,
                    "",
                    empty_csv,
                    "[]",
                    "{}",
                    _banner("No supported files found in upload."),
                    None,
                    None,
                    None,
                    None,
                )
                return

            yield (
                {},
                {},
                gr.update(choices=[], value=None),
                0,
                _render_page_counter_html(0, 0),
                None,
                empty_preview,
                "",
                empty_csv,
                "[]",
                "{}",
                _banner(f"Checking engine at <code>{html.escape(url.strip())}</code>..."),
                None,
                None,
                None,
                None,
            )

            out_jsonl = session_dir / "results.jsonl"
            collected: dict[str, OCRResult] = {}

            prompt_clean = (prompt_txt or "").strip()
            inf_cfg = InferenceConfig(
                base_url=url.strip(),
                api_key=key.strip() or "EMPTY",
                model=model.strip(),
                mode=mode,
                custom_prompt=prompt_clean if prompt_clean else None,
                concurrency=int(conc),
                max_tokens=int(max_tok),
                repetition_penalty=float(rep_pen),
            )

            server_models: Any = None
            async with AsyncVLMClient(inf_cfg) as check_client:
                try:
                    resp = await check_client.client.get("/models", timeout=10.0)
                    healthy = resp.status_code == 200
                    if healthy:
                        server_models = resp.json()
                except Exception as exc:
                    healthy = False
                    server_models = {"error": str(exc)}

                if not healthy:
                    dbg = {"base_url": inf_cfg.base_url, "server_models": server_models}
                    yield (
                        {},
                        dbg,
                        gr.update(choices=[], value=None),
                        0,
                        _render_page_counter_html(0, 0),
                        None,
                        empty_preview,
                        "",
                        empty_csv,
                        "[]",
                        json.dumps(dbg, indent=2, ensure_ascii=False),
                        _banner(
                            f"<strong>Cannot reach VLM server</strong> at "
                            f"<code>{html.escape(inf_cfg.base_url)}</code>. "
                            "Start <code>paraocr serve</code>, <code>llama-server</code>, or Docker Compose."
                        ),
                        None,
                        None,
                        None,
                        None,
                    )
                    return

            yield (
                {},
                {"base_url": inf_cfg.base_url, "server_models": server_models},
                gr.update(choices=[], value=None),
                0,
                _render_page_counter_html(0, 0),
                None,
                empty_preview,
                "",
                empty_csv,
                "[]",
                json.dumps(
                    {"base_url": inf_cfg.base_url, "server_models": server_models},
                    indent=2,
                    ensure_ascii=False,
                ),
                _banner(
                    f"Processing <strong>{len(extracted)}</strong> file(s) with "
                    f"<code>{html.escape(inf_cfg.model)}</code> "
                    f"(<code>mode={mode}</code>, <code>max_tokens={int(max_tok)}</code>)..."
                ),
                None,
                None,
                None,
                None,
            )

            para_logger = logging.getLogger("paraocr")
            prev_level = para_logger.level
            mem_handler = _MemoryLogHandler(max_lines=200)
            mem_handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
            )
            if debug_enabled:
                para_logger.setLevel(logging.DEBUG)
                para_logger.addHandler(mem_handler)

            try:
                cfg = OCRConfig(
                    input_dir=input_dir,
                    output_path=out_jsonl,
                    export_markdown=True,
                    markdown_output_dir=session_dir / "markdown",
                    render=RenderConfig(dpi=int(render_dpi)),
                    inference=inf_cfg,
                )

                pipeline = OCRPipeline(
                    cfg,
                    show_progress=False,
                    on_file_complete=lambda r: collected.__setitem__(Path(r.source_path).name, r),
                )
                stats = await pipeline.run_async()
            finally:
                if debug_enabled:
                    para_logger.removeHandler(mem_handler)
                    para_logger.setLevel(prev_level)

            exports_dir = session_dir / "exports"
            docx_bundle_path = export_docx_bundle(collected, exports_dir)
            xlsx_bundle_path, table_count = export_tables_xlsx(collected, exports_dir)
            md_bundle_path = export_markdown_bundle(collected, exports_dir)

            batch_debug: dict[str, Any] = {
                "request_config": {
                    "base_url": inf_cfg.base_url,
                    "model": inf_cfg.model,
                    "mode": inf_cfg.mode,
                    "custom_prompt": inf_cfg.custom_prompt,
                    "concurrency": inf_cfg.concurrency,
                    "dpi": int(render_dpi),
                    "max_tokens": inf_cfg.max_tokens,
                    "repetition_penalty": inf_cfg.repetition_penalty,
                },
                "batch_stats": stats.to_dict(),
                "exports": {
                    "docx_bundle": str(docx_bundle_path.name) if docx_bundle_path else None,
                    "tables_xlsx": str(xlsx_bundle_path.name) if xlsx_bundle_path else None,
                    "markdown_bundle": str(md_bundle_path.name) if md_bundle_path else None,
                    "tables_extracted": table_count,
                },
                "server_models": server_models,
            }
            if debug_enabled:
                batch_debug["debug_logs"] = mem_handler.lines

            doc_names = sorted(collected.keys())
            first_doc = doc_names[0] if doc_names else None
            idx, counter_html, img, preview_html, raw, csv_prev, g_json, dbg_str = _render_page_view(
                collected, first_doc, 0, render_dpi, batch_debug
            )
            errors = [
                f"<li><code>{html.escape(name)}</code>: {html.escape(str(res.error))}</li>"
                for name, res in collected.items()
                if res.error
            ]
            summary = (
                f"<strong>Done in {stats.wall_seconds:.2f}s</strong> "
                f"({stats.pages_per_second:.2f} pages/s) · "
                f"OCR: {stats.files_ocr}, Native: {stats.files_native_text}, Failed: {stats.files_failed}"
            )
            if stats.total_completion_tokens > 0 and stats.wall_seconds > 0:
                agg_tps = stats.total_completion_tokens / stats.wall_seconds
                summary += f" · {stats.total_completion_tokens} tok ({agg_tps:.1f} tok/s)"
            if table_count > 0:
                summary += f" · {table_count} table(s) exported to Excel (.xlsx)"
            if errors:
                summary += f"<br><strong>Errors:</strong><ul>{''.join(errors[:5])}</ul>"

            yield (
                collected,
                batch_debug,
                gr.update(choices=doc_names, value=first_doc),
                idx,
                counter_html,
                img,
                preview_html,
                raw,
                csv_prev,
                g_json,
                dbg_str,
                _banner(summary),
                str(docx_bundle_path) if docx_bundle_path else None,
                str(xlsx_bundle_path) if xlsx_bundle_path else None,
                str(md_bundle_path) if md_bundle_path else None,
                str(out_jsonl) if out_jsonl.exists() else None,
            )

        def _auto_prompt_for_model(m: str) -> str:
            low = (m or "").lower()
            if "paddleocr-vl" in low:
                return "OCR:"
            if "nemotron-3.5-parse" in low:
                return "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
            return ""

        def _switch_language(
            lang: str,
            mode: str,
            results_map: dict[str, OCRResult],
            eng_status: tuple[str, str],
        ):
            st_kind, st_lbl = eng_status if eng_status else ("idle", default_base_url)
            preview_update = gr.update() if results_map else render_smart_preview("", lang=lang)
            banner_update = (
                gr.update()
                if results_map
                else f"<div class='pocr-run-banner'>{_tr(lang, 'idle_banner')}</div>"
            )
            return (
                _render_engine_status_html(state=st_kind, label=st_lbl, lang=lang),
                gr.update(label=_tr(lang, "docs_label")),
                gr.update(label=_tr(lang, "mode_label"), info=_tr(lang, "mode_info")),
                _render_mode_hint_html(mode, lang),
                gr.update(value=_tr(lang, "run_btn")),
                banner_update,
                gr.update(label=_tr(lang, "exports_acc")),
                gr.update(label=_tr(lang, "docx_label")),
                gr.update(label=_tr(lang, "xlsx_label")),
                gr.update(label=_tr(lang, "md_label")),
                gr.update(label=_tr(lang, "jsonl_label")),
                gr.update(label=_tr(lang, "advanced_acc")),
                gr.update(value=_tr(lang, "refresh_btn")),
                gr.update(value=_tr(lang, "prev_btn")),
                gr.update(value=_tr(lang, "next_btn")),
                gr.update(label=_tr(lang, "source_img")),
                preview_update,
            )

        demo.load(
            fn=_probe_engine,
            inputs=[base_url, api_key, model_dd, lang_radio],
            outputs=[topbar_html, engine_status_state, model_dd],
        )
        refresh_btn.click(
            fn=_probe_engine,
            inputs=[base_url, api_key, model_dd, lang_radio],
            outputs=[topbar_html, engine_status_state, model_dd],
        )
        mode_radio.change(
            fn=_render_mode_hint_html,
            inputs=[mode_radio, lang_radio],
            outputs=[mode_hint_html],
        )
        lang_radio.change(
            fn=_switch_language,
            inputs=[lang_radio, mode_radio, results_state, engine_status_state],
            outputs=[
                topbar_html,
                files_in,
                mode_radio,
                mode_hint_html,
                run_btn,
                status_md,
                exports_acc,
                docx_export,
                xlsx_export,
                md_export,
                jsonl_export,
                advanced_acc,
                refresh_btn,
                prev_btn,
                next_btn,
                page_img,
                rendered_preview,
            ],
        )
        model_dd.change(fn=_auto_prompt_for_model, inputs=[model_dd], outputs=[custom_prompt])

        run_btn.click(
            fn=_run_batch,
            inputs=[
                files_in,
                base_url,
                api_key,
                model_dd,
                custom_prompt,
                mode_radio,
                concurrency,
                dpi,
                max_tokens,
                rep_penalty,
                debug_cb,
            ],
            outputs=[
                results_state,
                debug_state,
                doc_select,
                page_idx_state,
                page_counter,
                page_img,
                rendered_preview,
                raw_md,
                tables_csv_code,
                grounding_json,
                debug_json,
                status_md,
                docx_export,
                xlsx_export,
                md_export,
                jsonl_export,
            ],
        )

        view_outputs = [
            page_idx_state,
            page_counter,
            page_img,
            rendered_preview,
            raw_md,
            tables_csv_code,
            grounding_json,
            debug_json,
        ]
        doc_select.change(
            fn=_on_doc_change,
            inputs=[results_state, doc_select, dpi, debug_state],
            outputs=view_outputs,
        )
        prev_btn.click(
            fn=lambda r, d, idx, dp, dbg: _step_page(-1, r, d, idx, dp, dbg),
            inputs=[results_state, doc_select, page_idx_state, dpi, debug_state],
            outputs=view_outputs,
        )
        next_btn.click(
            fn=lambda r, d, idx, dp, dbg: _step_page(1, r, d, idx, dp, dbg),
            inputs=[results_state, doc_select, page_idx_state, dpi, debug_state],
            outputs=view_outputs,
        )

    return demo


def launch_webui(
    *,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
    default_base_url: str = "http://127.0.0.1:8000/v1",
    default_model: str = DEFAULT_MODEL,
    debug: bool = False,
) -> None:
    import gradio as gr

    demo = build_webui(
        default_base_url=default_base_url,
        default_model=default_model,
        default_debug=debug,
    )
    launch_kwargs: dict[str, Any] = {
        "server_name": server_name,
        "server_port": server_port,
        "share": share,
        "debug": debug,
    }
    launch_params = inspect.signature(demo.launch).parameters
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    # Gradio 6 moved theme/css from Blocks() to launch()
    if "theme" not in blocks_params and "theme" in launch_params:
        launch_kwargs["theme"] = _build_theme()
    if "css" not in blocks_params and "css" in launch_params:
        launch_kwargs["css"] = _APP_CSS

    demo.launch(**launch_kwargs)
