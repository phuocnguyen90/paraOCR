"""Configuration dataclasses for paraOCR v3 (LightOnOCR-3 + vLLM / OpenAI-compatible)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .models import OCRMode

DEFAULT_MODEL = "lightonai/LightOnOCR-3-0.8B"

# Curated LightOnOCR-3 presets for quick CLI / UI selection
MODEL_PRESETS: dict[str, str] = {
    "lighton-0.8b": "lightonai/LightOnOCR-3-0.8B",
    "lighton-1b": "lightonai/LightOnOCR-3-1B",
    "lighton-4b": "lightonai/LightOnOCR-3-4B",
    "nemotron-3.5-parse": "nvidia/Nemotron-3.5-Parse",
    "paddleocr-vl-1.6": "PaddlePaddle/PaddleOCR-VL-1.6",
    "mineru2.5": "opendatalab/MinerU2.5-2509-1.2B",
}


def resolve_model_name(model: str) -> str:
    """Resolve short aliases like 'lighton-0.8b' to full HuggingFace repo IDs."""
    return MODEL_PRESETS.get(model.strip().lower(), model.strip())


@dataclass
class RenderConfig:
    """PDF & image rendering settings tuned for LightOnOCR-3."""

    dpi: int = 200
    max_image_dim: int = 1540  # LightOnOCR-3 optimal longest-edge target
    image_format: Literal["jpeg", "png"] = "jpeg"
    jpeg_quality: int = 92
    cpu_workers: int = max(1, (os.cpu_count() or 4) - 2)

    # Native text fast-path (skip OCR when a PDF already has clean embedded text)
    enable_native_text_fastpath: bool = True
    min_native_text_chars: int = 100
    native_text_quality_threshold: float = 0.3
    use_vi_dictionary: bool = False  # Enable for strict Vietnamese native-text gating


@dataclass
class VLLMServerConfig:
    """Managed `vllm serve` configuration tuned for consumer GPUs (12-24 GB VRAM)."""

    managed: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    gpu_memory_utilization: float = 0.88
    max_model_len: int = 4096
    max_num_seqs: int = 32
    tensor_parallel_size: int = 1
    mm_encoder_tp_mode: Literal["weights", "data"] = "data"
    mm_processor_cache_gb: float = 0.0
    enable_prefix_caching: bool = False  # Disabled by default for empty-prompt OCR
    dtype: str = "auto"
    quantization: str | None = None
    trust_remote_code: bool = False
    enforce_eager: bool = False
    startup_timeout_seconds: float = 240.0
    extra_args: list[str] = field(default_factory=list)
    vllm_executable: str = "vllm"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


@dataclass
class InferenceConfig:
    """OpenAI-compatible VLM client settings (works with vLLM, llama-server, Ollama, etc.)."""

    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = "EMPTY"
    model: str = DEFAULT_MODEL
    mode: OCRMode = "plain"
    custom_prompt: str | None = None  # Overrides mode prompt when set
    concurrency: int = 16
    max_tokens: int = 4096
    temperature: float = 0.2
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    timeout_seconds: float = 120.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0


@dataclass
class OCRConfig:
    """Top-level configuration for a paraOCR v3 batch run."""

    input_dir: Path
    output_path: Path
    state_db_path: Path | None = None
    error_log_path: Path | None = None

    ignore_keywords: list[str] = field(default_factory=list)
    force_rerun: bool = False
    export_markdown: bool = True
    markdown_output_dir: Path | None = None  # Defaults to alongside each source file

    render: RenderConfig = field(default_factory=RenderConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    vllm: VLLMServerConfig = field(default_factory=VLLMServerConfig)

    def __post_init__(self) -> None:
        self.input_dir = Path(self.input_dir)
        self.output_path = Path(self.output_path)
        if self.state_db_path is None:
            self.state_db_path = self.output_path.with_suffix(".state.db")
        else:
            self.state_db_path = Path(self.state_db_path)

        if self.error_log_path is None:
            self.error_log_path = self.output_path.with_suffix(".errors.jsonl")
        else:
            self.error_log_path = Path(self.error_log_path)

        if self.markdown_output_dir is not None:
            self.markdown_output_dir = Path(self.markdown_output_dir)

        self.inference.model = resolve_model_name(self.inference.model)
        if self.vllm.managed:
            self.inference.base_url = self.vllm.base_url
