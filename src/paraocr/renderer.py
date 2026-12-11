"""In-memory PDF and image rendering tuned for LightOnOCR-3 (PyMuPDF + Pillow)."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf
from PIL import Image

from .exceptions import FileProcessingError


@dataclass(slots=True)
class RenderedPage:
    """An encoded page image held in memory, ready to send to the VLM server."""

    source_path: str
    page_num: int
    total_pages: int
    image_bytes: bytes
    mime_type: str
    width: int
    height: int
    render_seconds: float


def inspect_document(file_path: Path, extract_native_text: bool = True) -> tuple[int, str | None]:
    """
    Open a PDF or image and return (page_count, native_text_or_None).
    Runs cheaply on CPU before scheduling page rendering.
    """
    suffix = file_path.suffix.lower()
    if suffix != ".pdf":
        return 1, None

    try:
        with pymupdf.open(file_path) as doc:
            page_count = len(doc)
            if not extract_native_text or page_count == 0:
                return page_count, None

            parts: list[str] = []
            for page in doc:
                blocks = page.get_text("blocks", sort=True)
                page_lines = [b[4].strip() for b in blocks if len(b) > 6 and b[6] == 0 and b[4].strip()]
                if page_lines:
                    parts.append("\n".join(page_lines))
            native_text = "\n\n---\n\n".join(parts).strip()
            return page_count, native_text or None
    except Exception as exc:
        raise FileProcessingError(f"Failed to open PDF {file_path}: {exc}") from exc


def _encode_pil_image(
    im: Image.Image,
    max_image_dim: int,
    image_format: Literal["jpeg", "png"],
    jpeg_quality: int,
) -> tuple[bytes, str, int, int]:
    rgb = im.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if max_image_dim > 0 and longest > max_image_dim:
        scale = max_image_dim / float(longest)
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        w, h = rgb.size

    buf = io.BytesIO()
    if image_format == "png":
        rgb.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "image/png", w, h

    rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return buf.getvalue(), "image/jpeg", w, h


def render_page_to_bytes(
    source_path: str,
    page_num: int,
    total_pages: int,
    dpi: int = 200,
    max_image_dim: int = 1540,
    image_format: Literal["jpeg", "png"] = "jpeg",
    jpeg_quality: int = 92,
) -> RenderedPage:
    """
    Top-level picklable worker function for ProcessPoolExecutor.
    Renders a single PDF page (or image file) directly to compressed in-memory bytes,
    capping the longest edge to `max_image_dim` (default 1540px for LightOnOCR-3).
    """
    start = time.perf_counter()
    path = Path(source_path)

    try:
        if path.suffix.lower() == ".pdf":
            with pymupdf.open(path) as doc:
                page = doc.load_page(page_num)
                rect = page.rect
                zoom = dpi / 72.0
                if max_image_dim > 0:
                    longest_at_dpi = max(rect.width, rect.height) * zoom
                    if longest_at_dpi > max_image_dim:
                        zoom = max_image_dim / max(rect.width, rect.height)
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
                if image_format == "png":
                    img_bytes = pix.tobytes("png")
                    mime = "image/png"
                else:
                    img_bytes = pix.tobytes("jpeg", jpg_quality=jpeg_quality)
                    mime = "image/jpeg"
                w, h = pix.width, pix.height
        else:
            with Image.open(path) as im:
                img_bytes, mime, w, h = _encode_pil_image(
                    im, max_image_dim=max_image_dim, image_format=image_format, jpeg_quality=jpeg_quality
                )

        return RenderedPage(
            source_path=source_path,
            page_num=page_num,
            total_pages=total_pages,
            image_bytes=img_bytes,
            mime_type=mime,
            width=w,
            height=h,
            render_seconds=time.perf_counter() - start,
        )
    except Exception as exc:
        raise FileProcessingError(f"Failed rendering {source_path} page {page_num}: {exc}") from exc
