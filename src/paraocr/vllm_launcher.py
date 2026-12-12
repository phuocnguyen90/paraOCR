"""Managed `vllm serve` subprocess launcher tuned for LightOnOCR-3 on consumer GPUs."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx

from .config import VLLMServerConfig
from .exceptions import EngineStartupError

logger = logging.getLogger("paraocr")


def detect_gpu_compute_cap() -> tuple[int, int] | None:
    """Return (major, minor) CUDA compute capability of GPU 0 via nvidia-smi, or None."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        first = out.strip().splitlines()[0].strip()
        major_s, minor_s = first.split(".", 1)
        return (int(major_s), int(minor_s))
    except Exception:
        return None


def resolve_vllm_model_and_dtype(
    model: str,
    dtype: str = "auto",
    *,
    compute_cap: tuple[int, int] | None = None,
) -> tuple[str, str]:
    """
    Adapt model and dtype automatically for pre-Ampere GPUs (e.g., Colab Tesla T4 sm_75):
      - Turing (sm_75) lacks native bfloat16 -> force --dtype half when dtype == 'auto'.
      - LightOnOCR-3-0.8B uses Qwen3.5 GDN linear-attention Triton kernels that can stall
        ptxas on sm_75 under CUDA 13 -> automatically select LightOnOCR-3-1B (standard
        Transformer) unless the user chose another model.
    """
    cap = compute_cap if compute_cap is not None else detect_gpu_compute_cap()
    resolved_model = model
    resolved_dtype = dtype

    if cap is not None and cap < (8, 0):
        if resolved_dtype == "auto":
            resolved_dtype = "float32"
            logger.info(
                "Detected pre-Ampere GPU (sm_%d%d, e.g. T4): switching vLLM --dtype auto -> float32 "
                "(prevents FP16 activation overflow on BF16-trained OCR models; ~4 GiB for 1B model)",
                cap[0],
                cap[1],
            )
        if resolved_model == "lightonai/LightOnOCR-3-0.8B":
            resolved_model = "lightonai/LightOnOCR-3-1B"
            logger.info(
                "Detected pre-Ampere GPU (sm_%d%d): selecting LightOnOCR-3-1B "
                "(standard Transformer, avoids Qwen3.5 GDN kernel stalls on Turing T4)",
                cap[0],
                cap[1],
            )

    return resolved_model, resolved_dtype


def build_vllm_command(
    model: str,
    cfg: VLLMServerConfig,
    *,
    compute_cap: tuple[int, int] | None = None,
) -> list[str]:
    """
    Build the `vllm serve` argv list optimized for LightOnOCR-3 batch inference
    on consumer GPUs (T4 sm_75, RTX 3060/4090/5090 12-24 GB VRAM) and multi-GPU rigs.
    """
    effective_model, effective_dtype = resolve_vllm_model_and_dtype(model, cfg.dtype, compute_cap=compute_cap)
    model_lower = effective_model.lower()
    # Only Qwen3.5-VL LightOnOCR-3-0.8B/4B and Qwen-VL models take video=0 / max_pixels kwargs;
    # LightOnOCR-3-1B uses the legacy LightOnOCR-2 Pixtral-style processor.
    is_qwen_vl = ("qwen" in model_lower) or ("lightonocr-3" in model_lower and "-1b" not in model_lower)
    mm_limits = {"image": 1, "video": 0} if is_qwen_vl else {"image": 1}

    cmd = [
        cfg.vllm_executable,
        "serve",
        effective_model,
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "--gpu-memory-utilization",
        str(cfg.gpu_memory_utilization),
        "--max-model-len",
        str(cfg.max_model_len),
        "--max-num-seqs",
        str(cfg.max_num_seqs),
        "--limit-mm-per-prompt",
        json.dumps(mm_limits),
        "--mm-processor-cache-gb",
        str(cfg.mm_processor_cache_gb),
        "--dtype",
        effective_dtype,
    ]

    if effective_model != model:
        cmd.extend(["--served-model-name", model])

    if is_qwen_vl:
        cmd.extend(["--mm-processor-kwargs", json.dumps({"max_pixels": 1540 * 1540})])

    if cfg.trust_remote_code:
        cmd.append("--trust-remote-code")

    if not cfg.enable_prefix_caching:
        cmd.append("--no-enable-prefix-caching")

    if cfg.tensor_parallel_size > 1:
        cmd.extend(["--tensor-parallel-size", str(cfg.tensor_parallel_size)])
        cmd.extend(["--mm-encoder-tp-mode", cfg.mm_encoder_tp_mode])

    if cfg.quantization:
        cmd.extend(["--quantization", cfg.quantization])

    if cfg.enforce_eager:
        cmd.append("--enforce-eager")

    if cfg.extra_args:
        cmd.extend(cfg.extra_args)

    return cmd


class ManagedVLLMServer:
    """Async context manager that spawns `vllm serve`, waits for /health, and shuts down cleanly."""

    def __init__(self, model: str, config: VLLMServerConfig, log_path: Path | None = None) -> None:
        self.model = model
        self.config = config
        self.log_path = log_path
        self.effective_model, self.effective_dtype = resolve_vllm_model_and_dtype(model, config.dtype)
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None

    async def __aenter__(self) -> ManagedVLLMServer:
        if shutil.which(self.config.vllm_executable) is None:
            raise EngineStartupError(
                f"Executable '{self.config.vllm_executable}' not found on PATH. "
                "Install vLLM (`uv pip install 'paraOCR[vllm]'` or `uv pip install vllm`) "
                "or point --base-url at an already-running vLLM / llama-server instance."
            )

        cmd = build_vllm_command(self.model, self.config)
        logger.info("Launching managed vLLM server: %s", " ".join(cmd))

        stdout_target: Any = subprocess.PIPE
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.log_path, "wb")
            stdout_target = self._log_file

        env = os.environ.copy()
        if "VLLM_USE_FLASHINFER_SAMPLER" not in env and shutil.which("nvcc") is None:
            env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

        self._proc = subprocess.Popen(
            cmd,
            stdout=stdout_target,
            stderr=subprocess.STDOUT,
            env=env,
        )

        try:
            await self._wait_until_healthy()
        except Exception:
            self.stop()
            raise

        logger.info("Managed vLLM server is healthy at %s", self.config.base_url)
        return self

    async def __aexit__(self, *_: Any) -> None:
        self.stop()

    async def _wait_until_healthy(self) -> None:
        health_url = f"http://{self.config.host}:{self.config.port}/health"
        deadline = time.monotonic() + self.config.startup_timeout_seconds
        recent_lines: deque[str] = deque(maxlen=25)

        async with httpx.AsyncClient(timeout=5.0) as client:
            while time.monotonic() < deadline:
                if self._proc is not None and self._proc.poll() is not None:
                    tail = self._read_log_tail(recent_lines)
                    raise EngineStartupError(
                        f"vLLM exited prematurely with code {self._proc.returncode}.\n{tail}"
                    )
                try:
                    resp = await client.get(health_url)
                    if resp.status_code == 200:
                        return
                except Exception:
                    pass
                await asyncio.sleep(1.0)

        tail = self._read_log_tail(recent_lines)
        raise EngineStartupError(
            f"vLLM did not become healthy within {self.config.startup_timeout_seconds:.0f}s.\n{tail}"
        )

    def _read_log_tail(self, fallback: deque[str]) -> str:
        if self.log_path and self.log_path.exists():
            try:
                lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                return "\n".join(lines[-25:])
            except Exception:
                pass
        if self._proc and self._proc.stdout:
            try:
                raw = self._proc.stdout.read().decode("utf-8", errors="replace")
                return "\n".join(raw.splitlines()[-25:])
            except Exception:
                pass
        return "\n".join(fallback)

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                logger.info("Stopping managed vLLM server (pid=%s)", self._proc.pid)
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    logger.warning("vLLM did not exit after SIGTERM; sending SIGKILL")
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._proc = None

        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
