"""Minimal Gradio 5+ Web UI for paraOCR v3 (smart MD/HTML preview, grounding overlay, debug telemetry)."""

from __future__ import annotations

import html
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

if TYPE_CHECKING:
    import gradio as gr

from .config import DEFAULT_MODEL, MODEL_PRESETS, InferenceConfig, OCRConfig, RenderConfig
from .grounding import draw_grounding_overlay
from .models import OCRResult
from .pipeline import OCRPipeline
from .renderer import render_page_to_bytes
from .utils import SUPPORTED_EXTENSIONS, safe_filename
from .vlm_client import AsyncVLMClient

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

_PREVIEW_CSS = """<style>
.paraocr-preview {
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.55;
  font-size: 14px;
  padding: 12px 14px;
  overflow-x: auto;
  border: 1px solid rgba(128, 128, 128, 0.25);
  border-radius: 8px;
}
.paraocr-preview h1, .paraocr-preview h2, .paraocr-preview h3,
.paraocr-preview h4, .paraocr-preview h5, .paraocr-preview h6 {
  margin: 0.7em 0 0.35em;
  line-height: 1.25;
}
.paraocr-preview p { margin: 0.45em 0; }
.paraocr-preview ul, .paraocr-preview ol { margin: 0.45em 0; padding-left: 1.5em; }
.paraocr-preview pre {
  padding: 10px 12px;
  border-radius: 6px;
  background: rgba(128, 128, 128, 0.12);
  overflow-x: auto;
}
.paraocr-preview code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.9em;
  padding: 1px 4px;
  border-radius: 4px;
  background: rgba(128, 128, 128, 0.14);
}
.paraocr-preview pre code { padding: 0; background: transparent; }
.paraocr-preview blockquote {
  margin: 0.5em 0;
  padding: 4px 12px;
  border-left: 3px solid rgba(128, 128, 128, 0.45);
  opacity: 0.9;
}
.paraocr-preview table {
  border-collapse: collapse;
  width: 100%;
  margin: 0.6em 0;
  font-size: 13px;
}
.paraocr-preview th, .paraocr-preview td {
  border: 1px solid rgba(128, 128, 128, 0.35);
  padding: 6px 9px;
  vertical-align: top;
  text-align: left;
}
.paraocr-preview thead th {
  background: rgba(128, 128, 128, 0.14);
  font-weight: 600;
}
.paraocr-preview tbody tr:nth-child(even) {
  background: rgba(128, 128, 128, 0.05);
}
.paraocr-format-badge {
  display: inline-block;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  padding: 2px 7px;
  border-radius: 999px;
  background: rgba(128, 128, 128, 0.16);
  margin-bottom: 8px;
}
.paraocr-img-placeholder {
  display: inline-block;
  font-size: 12px;
  font-style: italic;
  padding: 2px 8px;
  border-radius: 4px;
  border: 1px dashed rgba(128, 128, 128, 0.45);
  opacity: 0.8;
}
</style>"""


def _render_inline_md(text: str) -> str:
    """Escape raw text and convert safe inline Markdown (**bold**, *italic*, `code`, image placeholders)."""
    escaped = html.escape(text, quote=True)
    # Protect inline code spans first so asterisks inside code are untouched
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
    # Strip any half-emitted trailing tag caused by max_tokens truncation (e.g. "<td")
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
    """
    Make VLM-emitted Markdown render cleanly without altering Raw Output:
      1) Unwrap bare <table>...</table> wrappers when they enclose GFM pipe tables (not <tr>/<td>).
      2) Pad GFM table header & separator rows to the max column count across body rows so
         trailing numeric columns are never silently truncated.
    """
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

        # Fenced code block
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

        # GFM pipe table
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

        # Heading
        hm = _HEADING_RE.match(stripped)
        if hm:
            lvl = len(hm.group(1))
            out.append(f"<h{lvl}>{_render_inline_md(hm.group(2).strip())}</h{lvl}>")
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^([-*_])\1{2,}$", stripped):
            out.append("<hr>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(
                f"<blockquote>{_render_inline_md(' '.join(quote_lines))}</blockquote>"
            )
            continue

        # Unordered list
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

        # Ordered list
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

        # Paragraph (collect consecutive plain lines)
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


def render_smart_preview(text: str) -> str:
    """
    Smart MD/HTML renderer for Gradio `gr.HTML`:
      - Detects HTML `<table>` blocks, Markdown pipe tables, or mixed MD+HTML output.
      - Sanitizes HTML with a strict tag/attribute allowlist (XSS-safe).
      - Renders inline Markdown (`*italic*`, `**bold**`, `` `code` ``) even inside HTML `<td>` cells.
    """
    fmt = detect_output_format(text)
    if fmt == "empty":
        return f"{_PREVIEW_CSS}<div class='paraocr-preview'><em>No output yet.</em></div>"

    # Unwrap bare <table> wrappers around GFM pipe tables before splitting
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
    return f"{_PREVIEW_CSS}<div class='paraocr-preview'>{badge}{''.join(rendered_parts)}</div>"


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


def build_webui(
    *,
    default_base_url: str = "http://127.0.0.1:8000/v1",
    default_model: str = DEFAULT_MODEL,
    default_debug: bool = False,
) -> gr.Blocks:
    """Create the minimal paraOCR v3 Gradio Blocks application."""
    import gradio as gr

    model_choices = list(MODEL_PRESETS.values())
    if default_model not in model_choices:
        model_choices.insert(0, default_model)

    with gr.Blocks(title="paraOCR v3 — LightOnOCR-3") as demo:
        gr.Markdown(
            "## paraOCR v3 — LightOnOCR-3 Batch OCR\n"
            "Upload PDFs, images, or a ZIP archive. Point at a local `vllm serve` or `llama-server` endpoint."
        )

        results_state = gr.State({})  # filename -> OCRResult
        debug_state = gr.State({})  # batch-level server/log telemetry

        with gr.Row():
            with gr.Column(scale=1):
                files_in = gr.File(
                    label="Upload PDFs, Images, or ZIP",
                    file_count="multiple",
                )
                base_url = gr.Textbox(label="OpenAI-Compatible Base URL", value=default_base_url)
                api_key = gr.Textbox(label="API Key", value="EMPTY", type="password")
                model_dd = gr.Dropdown(
                    label="Model",
                    choices=model_choices,
                    value=default_model,
                    allow_custom_value=True,
                )
                custom_prompt = gr.Textbox(
                    label="Custom Prompt (optional — auto-filled for PaddleOCR-VL / Nemotron)",
                    value="OCR:" if "paddleocr-vl" in default_model.lower() else "",
                    placeholder="Leave empty for LightOnOCR-3 plain/grounding mode",
                )
                with gr.Row():
                    mode_radio = gr.Radio(
                        label="LightOnOCR-3 Mode",
                        choices=["plain", "grounding"],
                        value="plain",
                    )
                    concurrency = gr.Slider(label="Concurrency", minimum=1, maximum=64, value=8, step=1)
                    dpi = gr.Slider(label="Render DPI", minimum=100, maximum=300, value=200, step=25)
                with gr.Row():
                    max_tokens = gr.Slider(
                        label="Max Tokens / Page", minimum=256, maximum=6144, value=4096, step=256
                    )
                    rep_penalty = gr.Slider(
                        label="Repetition Penalty", minimum=1.0, maximum=1.3, value=1.1, step=0.05
                    )
                debug_cb = gr.Checkbox(
                    label="Debug Mode (verbose logs + per-page token/latency telemetry)",
                    value=default_debug,
                )
                run_btn = gr.Button("Run OCR", variant="primary")
                status_md = gr.Markdown("")
                jsonl_out = gr.File(label="Download Results (.jsonl)")

            with gr.Column(scale=2):
                with gr.Row():
                    doc_select = gr.Dropdown(label="Document", choices=[], interactive=True)
                    page_select = gr.Number(label="Page (0-indexed)", value=0, precision=0, minimum=0)
                with gr.Row():
                    page_img = gr.Image(label="Page Preview (with Grounding Overlay)", type="pil")
                    with gr.Tabs():
                        with gr.Tab("Rendered Preview"):
                            rendered_preview = gr.HTML(value=render_smart_preview(""))
                        with gr.Tab("Raw Output"):
                            raw_md = gr.Code(language="markdown")
                        with gr.Tab("Grounding JSON"):
                            grounding_json = gr.Code(language="json")
                        with gr.Tab("Debug / Telemetry"):
                            debug_json = gr.Code(language="json")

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
                    None,
                    render_smart_preview(""),
                    "",
                    "[]",
                    _format_debug_payload(None, 0, batch_debug),
                )
            res = results_map[doc_name]
            idx = max(0, min(int(page_idx or 0), max(0, len(res.pages) - 1)))
            page = res.pages[idx] if res.pages else None
            if page is None:
                return (
                    None,
                    render_smart_preview(""),
                    "",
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
            return img, render_smart_preview(page.text), page.text, g_json, dbg_str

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
            if not files:
                yield (
                    {},
                    {},
                    gr.update(choices=[], value=None),
                    0,
                    None,
                    empty_preview,
                    "",
                    "[]",
                    "{}",
                    "Upload at least one file.",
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
                    None,
                    empty_preview,
                    "",
                    "[]",
                    "{}",
                    "No supported files found.",
                    None,
                )
                return

            yield (
                {},
                {},
                gr.update(choices=[], value=None),
                0,
                None,
                empty_preview,
                "",
                "[]",
                "{}",
                f"Checking VLM server at `{url.strip()}` for {len(extracted)} file(s)...",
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
                        None,
                        empty_preview,
                        "",
                        "[]",
                        json.dumps(dbg, indent=2, ensure_ascii=False),
                        f"**Cannot reach VLM server at `{inf_cfg.base_url}`.** "
                        "Make sure `paraocr serve` or `llama-server` is running.",
                        None,
                    )
                    return

            yield (
                {},
                {"base_url": inf_cfg.base_url, "server_models": server_models},
                gr.update(choices=[], value=None),
                0,
                None,
                empty_preview,
                "",
                "[]",
                json.dumps(
                    {"base_url": inf_cfg.base_url, "server_models": server_models},
                    indent=2,
                    ensure_ascii=False,
                ),
                f"Server healthy — running `{inf_cfg.model}` (`mode={mode}`, `max_tokens={int(max_tok)}`, "
                f"`rep_penalty={float(rep_pen):.2f}`, `debug={bool(debug_enabled)}`) "
                f"on {len(extracted)} file(s)...",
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
                "server_models": server_models,
            }
            if debug_enabled:
                batch_debug["debug_logs"] = mem_handler.lines

            doc_names = sorted(collected.keys())
            first_doc = doc_names[0] if doc_names else None
            img, preview_html, raw, g_json, dbg_str = _render_page_view(
                collected, first_doc, 0, render_dpi, batch_debug
            )
            errors = [f"- `{name}`: {res.error}" for name, res in collected.items() if res.error]
            summary = (
                f"**Done in {stats.wall_seconds:.2f}s** ({stats.pages_per_second:.2f} pages/s) — "
                f"OCR: {stats.files_ocr}, Native: {stats.files_native_text}, Failed: {stats.files_failed}"
            )
            if stats.total_completion_tokens > 0 and stats.wall_seconds > 0:
                agg_tps = stats.total_completion_tokens / stats.wall_seconds
                summary += f" · {stats.total_completion_tokens} tok ({agg_tps:.1f} tok/s)"
            if errors:
                summary += "\n\n**Errors:**\n" + "\n".join(errors[:5])
            yield (
                collected,
                batch_debug,
                gr.update(choices=doc_names, value=first_doc),
                0,
                img,
                preview_html,
                raw,
                g_json,
                dbg_str,
                summary,
                str(out_jsonl) if out_jsonl.exists() else None,
            )

        def _auto_prompt_for_model(m: str) -> str:
            low = (m or "").lower()
            if "paddleocr-vl" in low:
                return "OCR:"
            if "nemotron-3.5-parse" in low:
                return "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
            return ""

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
                page_select,
                page_img,
                rendered_preview,
                raw_md,
                grounding_json,
                debug_json,
                status_md,
                jsonl_out,
            ],
        )
        doc_select.change(
            fn=_render_page_view,
            inputs=[results_state, doc_select, page_select, dpi, debug_state],
            outputs=[page_img, rendered_preview, raw_md, grounding_json, debug_json],
        )
        page_select.change(
            fn=_render_page_view,
            inputs=[results_state, doc_select, page_select, dpi, debug_state],
            outputs=[page_img, rendered_preview, raw_md, grounding_json, debug_json],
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
    demo = build_webui(
        default_base_url=default_base_url,
        default_model=default_model,
        default_debug=debug,
    )
    demo.launch(server_name=server_name, server_port=server_port, share=share, debug=debug)
