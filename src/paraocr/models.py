"""Core data models for paraOCR v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

OCRMode = Literal["plain", "grounding"]
ProcessingMethod = Literal["vlm_ocr", "native_text", "error"]


@dataclass(slots=True)
class GroundingBox:
    """A single LightOnOCR-3 grounded layout block on a normalized 0..1000 coordinate grid."""

    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    text: str = ""

    def to_pixel_box(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Convert normalized 0..1000 coordinates to clamped image pixel coordinates."""
        px1 = max(0, min(width, round(self.x1 * width / 1000)))
        py1 = max(0, min(height, round(self.y1 * height / 1000)))
        px2 = max(0, min(width, round(self.x2 * width / 1000)))
        py2 = max(0, min(height, round(self.y2 * height / 1000)))
        return (px1, py1, px2, py2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PageResult:
    """OCR result for a single page of a document or standalone image."""

    page_num: int
    text: str
    method: ProcessingMethod = "vlm_ocr"
    grounding: list[GroundingBox] = field(default_factory=list)
    render_seconds: float = 0.0
    inference_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {
            "page_num": self.page_num,
            "text": self.text,
            "method": self.method,
            "render_seconds": round(self.render_seconds, 4),
            "inference_seconds": round(self.inference_seconds, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "error": self.error,
        }
        if self.grounding:
            d["grounding"] = [b.to_dict() for b in self.grounding]
        return d


@dataclass(slots=True)
class OCRResult:
    """Aggregated document-level OCR output."""

    source_path: str
    total_pages: int
    model: str
    mode: OCRMode = "plain"
    method: ProcessingMethod = "vlm_ocr"
    pages: list[PageResult] = field(default_factory=list)
    wall_seconds: float = 0.0
    error: str | None = None

    @property
    def markdown(self) -> str:
        """Join non-empty page texts into a single Markdown document."""
        parts = [
            p.text.strip() for p in sorted(self.pages, key=lambda x: x.page_num) if p.text and not p.error
        ]
        return "\n\n---\n\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "total_pages": self.total_pages,
            "model": self.model,
            "mode": self.mode,
            "method": self.method,
            "wall_seconds": round(self.wall_seconds, 4),
            "error": self.error,
            "markdown": self.markdown,
            "pages": [p.to_dict() for p in sorted(self.pages, key=lambda x: x.page_num)],
        }


@dataclass(slots=True)
class OCRTask:
    """Represents a single input file discovered for processing."""

    source_path: Path
    file_size: int = 0
    mtime_ns: int = 0


@dataclass(slots=True)
class RunStats:
    """Aggregate throughput and accounting statistics for a pipeline run."""

    files_discovered: int = 0
    files_skipped_completed: int = 0
    files_native_text: int = 0
    files_ocr: int = 0
    files_failed: int = 0
    pages_cached: int = 0
    pages_processed: int = 0
    pages_failed: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    wall_seconds: float = 0.0

    @property
    def pages_per_second(self) -> float:
        if self.wall_seconds <= 0:
            return 0.0
        return self.pages_processed / self.wall_seconds

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pages_per_second"] = round(self.pages_per_second, 3)
        return d
