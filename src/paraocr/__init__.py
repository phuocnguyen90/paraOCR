"""paraOCR v3 — High-throughput async batch OCR powered by LightOnOCR-3 and vLLM."""

from .benchmark import (
    PROTONX_2026_BASELINES,
    BenchmarkSummary,
    FileScore,
    GroupScore,
    compute_file_score,
    evaluate_predictions,
    format_group_breakdown_markdown,
    format_leaderboard_markdown,
    run_benchmark,
)
from .config import (
    DEFAULT_MODEL,
    MODEL_PRESETS,
    InferenceConfig,
    OCRConfig,
    RenderConfig,
    VLLMServerConfig,
    resolve_model_name,
)
from .exceptions import EngineStartupError, FileProcessingError, InferenceError, ParaOCRError
from .grounding import draw_grounding_overlay, parse_grounding_markdown
from .models import GroundingBox, OCRResult, OCRTask, PageResult, RunStats
from .pipeline import OCRPipeline, discover_tasks, run_pipeline
from .vllm_launcher import ManagedVLLMServer, build_vllm_command
from .vlm_client import AsyncVLMClient

__version__ = "3.1.0"

__all__ = [
    "__version__",
    "DEFAULT_MODEL",
    "MODEL_PRESETS",
    "resolve_model_name",
    "RenderConfig",
    "InferenceConfig",
    "VLLMServerConfig",
    "OCRConfig",
    "GroundingBox",
    "PageResult",
    "OCRResult",
    "OCRTask",
    "RunStats",
    "ParaOCRError",
    "FileProcessingError",
    "EngineStartupError",
    "InferenceError",
    "parse_grounding_markdown",
    "draw_grounding_overlay",
    "AsyncVLMClient",
    "ManagedVLLMServer",
    "build_vllm_command",
    "OCRPipeline",
    "discover_tasks",
    "run_pipeline",
    "PROTONX_2026_BASELINES",
    "BenchmarkSummary",
    "FileScore",
    "GroupScore",
    "compute_file_score",
    "evaluate_predictions",
    "format_group_breakdown_markdown",
    "format_leaderboard_markdown",
    "run_benchmark",
]
