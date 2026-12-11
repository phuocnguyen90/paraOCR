"""LightOnOCR-3 grounding output parser and bounding-box overlay renderer."""

from __future__ import annotations

import io
import re
from collections.abc import Iterable

from PIL import Image, ImageDraw

from .models import GroundingBox

# LightOnOCR-3 grounding syntax: ![label](x1,y1,x2,y2) followed by block text
_GROUNDING_TAG_RE = re.compile(
    r"!\[(?P<label>[^\]]+)\]\(\s*(?P<x1>\d+)\s*,\s*(?P<y1>\d+)\s*,\s*(?P<x2>\d+)\s*,\s*(?P<y2>\d+)\s*\)"
)

_LABEL_COLORS: dict[str, tuple[int, int, int]] = {
    "title": (220, 38, 38),
    "text": (37, 99, 235),
    "table": (5, 150, 105),
    "caption": (217, 119, 6),
    "figure": (147, 51, 234),
    "image": (147, 51, 234),
    "chart": (13, 148, 136),
    "equation": (190, 24, 93),
    "formula": (190, 24, 93),
}
_DEFAULT_COLOR = (71, 85, 105)


def parse_grounding_markdown(raw_output: str) -> tuple[str, list[GroundingBox]]:
    """
    Parse LightOnOCR-3 grounding output into:
      1. Clean Markdown text (with `![label](x1,y1,x2,y2)` tags stripped)
      2. Structured list of GroundingBox objects on the 0..1000 normalized grid.
    """
    if not raw_output:
        return "", []

    matches = list(_GROUNDING_TAG_RE.finditer(raw_output))
    if not matches:
        return raw_output.strip(), []

    boxes: list[GroundingBox] = []
    clean_chunks: list[str] = []

    for idx, match in enumerate(matches):
        start_text = match.end()
        end_text = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_output)
        block_text = raw_output[start_text:end_text].strip()
        box = GroundingBox(
            label=match.group("label").strip().lower(),
            x1=int(match.group("x1")),
            y1=int(match.group("y1")),
            x2=int(match.group("x2")),
            y2=int(match.group("y2")),
            text=block_text,
        )
        boxes.append(box)
        if block_text:
            clean_chunks.append(block_text)

    return "\n\n".join(clean_chunks).strip(), boxes


def draw_grounding_overlay(
    image: Image.Image | bytes,
    boxes: Iterable[GroundingBox],
    line_width: int = 3,
) -> Image.Image:
    """Render semi-transparent colored bounding boxes with labels onto a page image."""
    if isinstance(image, bytes):
        base = Image.open(io.BytesIO(image)).convert("RGBA")
    else:
        base = image.convert("RGBA")

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size

    for box in boxes:
        px1, py1, px2, py2 = box.to_pixel_box(w, h)
        if px2 <= px1 or py2 <= py1:
            continue
        r, g, b = _LABEL_COLORS.get(box.label, _DEFAULT_COLOR)
        draw.rectangle([px1, py1, px2, py2], fill=(r, g, b, 35), outline=(r, g, b, 220), width=line_width)
        tag_h = 18
        tag_w = max(44, len(box.label) * 7 + 10)
        tag_y1 = max(0, py1 - tag_h)
        draw.rectangle([px1, tag_y1, min(w, px1 + tag_w), tag_y1 + tag_h], fill=(r, g, b, 220))
        draw.text((px1 + 5, tag_y1 + 3), box.label, fill=(255, 255, 255, 255))

    return Image.alpha_composite(base, overlay).convert("RGB")
