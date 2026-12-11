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


def build_vllm_command(model: str, cfg: VLLMServerConfig) -> list[str]:
    """
    Build the `vllm serve` argv list optimized for LightOnOCR-3 batch inference
    on consumer GPUs (12-24 GB VRAM) and multi-GPU rigs.
    """
    model_lower = model.lower()
    is_qwen_or_lighton = any(k in model_lower for k in ("lighton", "qwen"))
    mm_limits = {"image": 1, "video": 0} if is_qwen_or_lighton else {"image": 1}

    cmd = [
        cfg.vllm_executable,
        "serve",
        model,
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
        cfg.dtype,
    ]

    if is_qwen_or_lighton:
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
