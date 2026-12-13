"""Async OpenAI-compatible VLM client for LightOnOCR-3 (vLLM, llama-server, external APIs)."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
from typing import Any

import httpx

from .config import InferenceConfig
from .exceptions import InferenceError
from .grounding import parse_grounding_markdown
from .models import PageResult
from .renderer import RenderedPage

logger = logging.getLogger("paraocr")

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})
_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
_BARE_THINK_OPEN_RE = re.compile(r"^\s*</?think>\s*")
_BARE_THINK_CLOSE_RE = re.compile(r"\s*</think>\s*$")


def _strip_think_tags(text: str) -> str:
    """Remove stray Qwen3.5 <think> wrappers emitted by llama-server (--reasoning-format none)."""
    if not text:
        return ""
    stripped = _THINK_BLOCK_RE.sub("", text)
    if stripped.strip():
        text = stripped
    text = _BARE_THINK_OPEN_RE.sub("", text)
    text = _BARE_THINK_CLOSE_RE.sub("", text)
    return text.strip()


def build_chat_payload(
    image_bytes: bytes,
    mime_type: str,
    cfg: InferenceConfig,
) -> dict[str, Any]:
    """Build an OpenAI-compatible multimodal /chat/completions payload for LightOnOCR-3."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    content: list[dict[str, Any]] = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{b64}"},
        }
    ]

    if cfg.custom_prompt is not None:
        if cfg.custom_prompt:
            content.append({"type": "text", "text": cfg.custom_prompt})
    elif cfg.mode == "grounding":
        content.append({"type": "text", "text": "grounding"})
    # Plain mode intentionally omits text (or sends empty prompt) for LightOnOCR-3

    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
    }
    if cfg.repetition_penalty and cfg.repetition_penalty != 1.0:
        payload["repetition_penalty"] = cfg.repetition_penalty
    return payload


class AsyncVLMClient:
    """
    High-throughput async client targeting OpenAI-compatible VLM servers
    (vLLM, llama.cpp `llama-server`, Ollama, Runpod, etc.).
    """

    def __init__(self, config: InferenceConfig) -> None:
        self.config = config
        self._base_url = config.base_url.rstrip("/")
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> AsyncVLMClient:
        limits = httpx.Limits(
            max_connections=max(16, self.config.concurrency * 2),
            max_keepalive_connections=max(8, self.config.concurrency),
        )
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=httpx.Timeout(self.config.timeout_seconds, connect=15.0),
            limits=limits,
        )
        return self

    async def __aexit__(self, *_: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("AsyncVLMClient must be used as an async context manager")
        return self._client

    async def health_check(self) -> bool:
        """Verify the OpenAI-compatible server is reachable via /models."""
        try:
            resp = await self.client.get("/models", timeout=10.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def ocr_page(self, page: RenderedPage) -> PageResult:
        """Send a single rendered page to the VLM server with exponential backoff retries."""
        payload = build_chat_payload(page.image_bytes, page.mime_type, self.config)
        last_error: Exception | None = None
        start = time.perf_counter()

        for attempt in range(1, self.config.max_retries + 1):
            try:
                resp = await self.client.post("/chat/completions", json=payload)
                if resp.status_code in _RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}: {resp.text[:300]}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                data = resp.json()

                choices = data.get("choices") or []
                raw_text = ""
                if choices:
                    msg = choices[0].get("message") or {}
                    raw_text = _strip_think_tags(
                        msg.get("content") or msg.get("reasoning_content") or ""
                    )

                usage = data.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                elapsed = time.perf_counter() - start

                if self.config.mode == "grounding":
                    clean_md, boxes = parse_grounding_markdown(raw_text)
                    return PageResult(
                        page_num=page.page_num,
                        text=clean_md,
                        method="vlm_ocr",
                        grounding=boxes,
                        render_seconds=page.render_seconds,
                        inference_seconds=elapsed,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )

                return PageResult(
                    page_num=page.page_num,
                    text=raw_text,
                    method="vlm_ocr",
                    render_seconds=page.render_seconds,
                    inference_seconds=elapsed,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )

            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_error = exc
                # Do not retry ReadTimeout (the server is already slow/looping; retrying multiplies wait 3x)
                if isinstance(exc, httpx.ReadTimeout):
                    break
                is_retryable = not isinstance(exc, httpx.HTTPStatusError) or (
                    exc.response.status_code in _RETRYABLE_STATUS_CODES
                )
                if not is_retryable or attempt >= self.config.max_retries:
                    break
                delay = self.config.retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Transient VLM error on %s p.%d (attempt %d/%d): %s — retrying in %.1fs",
                    page.source_path,
                    page.page_num,
                    attempt,
                    self.config.max_retries,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
            except Exception as exc:
                last_error = exc
                break

        err_detail = (
            f"{type(last_error).__name__}: {last_error}"
            if last_error is not None
            else "unknown error"
        )
        raise InferenceError(
            f"VLM OCR failed on {page.source_path} page {page.page_num}: {err_detail}"
        ) from last_error
