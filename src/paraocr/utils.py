"""Shared helpers for paraOCR v3."""

from __future__ import annotations

import logging
import re
from importlib.resources import files as ir_files

logger = logging.getLogger("paraocr")

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)

_VIETNAMESE_CHARS = (
    "aáàảãạăắằẳẵặâấầẩẫậbcdđeéèẻẽẹêếềểễệfghiíìỉĩịjklmnoóòỏõọôốồổỗộơớờởỡợpqrstuúùủũụưứừửữựvwxyýỳỷỹỵz"
)
_VALID_TEXT_CHARS = frozenset(
    _VIETNAMESE_CHARS + _VIETNAMESE_CHARS.upper() + "0123456789 .,;:!?-–—()[]{}'\"/\\@#$%&*+=<>|~`^_\n\r\t"
)


def load_vi_dictionary() -> set[str]:
    """Load the packaged Vietnamese dictionary if present."""
    try:
        res = ir_files("paraocr").joinpath("vi_full.txt")
        text = res.read_text(encoding="utf-8")
        return {line.strip().lower() for line in text.splitlines() if line.strip()}
    except Exception:
        return set()


def is_native_text_good_quality(
    text: str,
    dictionary: set[str] | None = None,
    threshold: float = 0.3,
) -> bool:
    """
    Two-stage heuristic to verify embedded PDF text is clean (not garbled CID/mojibake):
      1) Printable/valid character ratio >= 0.85
      2) Optional dictionary hit ratio >= threshold when a dictionary is supplied
    """
    if not text:
        return False

    total = len(text)
    if total == 0:
        return False

    valid = sum(1 for ch in text if ch in _VALID_TEXT_CHARS or ch.isspace() or ch.isalnum())
    if (valid / total) < 0.85:
        return False

    if not dictionary:
        return True

    words = re.findall(r"[A-Za-zÀ-ỹ]+", text.lower())
    if len(words) < 5:
        return True

    hits = sum(1 for w in words if w in dictionary)
    return (hits / len(words)) >= float(threshold)


def safe_filename(name: str, fallback: str = "document") -> str:
    """Sanitize a filename without external dependencies."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("._-")
    return cleaned[:120] or fallback
