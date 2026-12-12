"""Bounded async producer-consumer OCR pipeline for paraOCR v3."""

from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing
import time
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from .config import OCRConfig
from .models import OCRResult, OCRTask, PageResult, RunStats
from .renderer import RenderedPage, inspect_document, render_page_to_bytes
from .state import StateStore
from .utils import SUPPORTED_EXTENSIONS, is_native_text_good_quality, load_vi_dictionary
from .vllm_launcher import ManagedVLLMServer
from .vlm_client import AsyncVLMClient

logger = logging.getLogger("paraocr")

ProgressCallback = Callable[[str, int, int], None]
FileCompleteCallback = Callable[[OCRResult], None]


@dataclass(slots=True)
class _PageWorkItem:
    source_path: str
    page_num: int
    total_pages: int


@dataclass(slots=True)
class _RenderError:
    source_path: str
    page_num: int
    total_pages: int
    error: str


def discover_tasks(config: OCRConfig) -> list[OCRTask]:
    """Recursively discover supported PDF/image files in config.input_dir."""
    if not config.input_dir.exists():
        logger.error("Input directory does not exist: %s", config.input_dir)
        return []

    ignore_kw = [k.lower() for k in config.ignore_keywords]
    tasks: list[OCRTask] = []

    paths = [config.input_dir] if config.input_dir.is_file() else sorted(config.input_dir.rglob("*"))
    for p in paths:
        if not p.is_file():
            continue
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        name_lower = p.name.lower()
        if any(kw in name_lower for kw in ignore_kw):
            continue
        try:
            st = p.stat()
            tasks.append(OCRTask(source_path=p, file_size=st.st_size, mtime_ns=st.st_mtime_ns))
        except OSError as exc:
            logger.warning("Skipping unreadable file %s: %s", p, exc)

    return tasks


class OCRPipeline:
    """
    Async streaming batch OCR pipeline:
      CPU ProcessPoolExecutor (PyMuPDF -> in-memory JPEG/PNG)
        -> bounded asyncio.Queue (flat RAM usage)
        -> N async HTTP workers feeding vLLM / llama-server continuous batching
        -> SQLite WAL atomic checkpointing + incremental JSONL & Markdown output
    """

    def __init__(
        self,
        config: OCRConfig,
        *,
        show_progress: bool = True,
        on_progress: ProgressCallback | None = None,
        on_file_complete: FileCompleteCallback | None = None,
    ) -> None:
        self.config = config
        self.show_progress = show_progress
        self.on_progress = on_progress
        self.on_file_complete = on_file_complete

    def _log_error(self, source_path: str, reason: str) -> None:
        if not self.config.error_log_path:
            return
        try:
            self.config.error_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.config.error_log_path, "a", encoding="utf-8") as fh:
                entry = {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "source_path": source_path,
                    "error": reason,
                }
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            logger.exception("Failed writing error log")

    def _write_markdown(self, result: OCRResult) -> None:
        if not self.config.export_markdown or not result.markdown:
            return
        try:
            src = Path(result.source_path)
            if self.config.markdown_output_dir is not None:
                self.config.markdown_output_dir.mkdir(parents=True, exist_ok=True)
                md_path = self.config.markdown_output_dir / f"{src.stem}.md"
            else:
                md_path = src.with_suffix(".md")
            md_path.write_text(result.markdown + "\n", encoding="utf-8")
        except Exception as exc:
            self._log_error(result.source_path, f"Failed writing markdown file: {exc}")

    def _append_jsonl(self, outfile, result: OCRResult) -> None:
        outfile.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
        outfile.flush()

    async def run_async(
        self,
        tasks: list[OCRTask] | None = None,
        *,
        client: AsyncVLMClient | None = None,
    ) -> RunStats:
        """Execute the full streaming OCR pipeline asynchronously."""
        run_start = time.perf_counter()
        stats = RunStats()

        discovered = tasks if tasks is not None else discover_tasks(self.config)
        stats.files_discovered = len(discovered)
        if not discovered:
            logger.info("No matching input files found in %s", self.config.input_dir)
            stats.wall_seconds = time.perf_counter() - run_start
            return stats

        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        vi_dict = load_vi_dictionary() if self.config.render.use_vi_dictionary else None

        model = self.config.inference.model
        mode = self.config.inference.mode

        work_items: list[_PageWorkItem] = []
        file_meta: dict[str, tuple[OCRTask, int, float]] = {}  # source_path -> (task, total_pages, t0)
        remaining_pages: dict[str, int] = {}

        with (
            StateStore(self.config.state_db_path) as state,
            open(self.config.output_path, "a", encoding="utf-8") as outfile,
        ):
            # --- Stage 1: Resume check + native-text fast-path + page enumeration ---
            for task in discovered:
                sp = str(task.source_path)
                if not self.config.force_rerun and state.is_file_completed(
                    sp, task.file_size, task.mtime_ns, model, mode
                ):
                    stats.files_skipped_completed += 1
                    continue

                t0 = time.perf_counter()
                try:
                    total_pages, native_text = inspect_document(
                        task.source_path,
                        extract_native_text=self.config.render.enable_native_text_fastpath,
                    )
                except Exception as exc:
                    stats.files_failed += 1
                    self._log_error(sp, str(exc))
                    state.upsert_file(
                        sp, task.file_size, task.mtime_ns, model, mode, 0, "failed", "error", str(exc)
                    )
                    continue

                if total_pages == 0:
                    stats.files_failed += 1
                    self._log_error(sp, "Document has 0 pages")
                    continue

                # Native text fast-path for born-digital PDFs
                if (
                    native_text
                    and len(native_text) >= self.config.render.min_native_text_chars
                    and is_native_text_good_quality(
                        native_text, vi_dict, self.config.render.native_text_quality_threshold
                    )
                ):
                    page_res = PageResult(
                        page_num=0,
                        text=native_text,
                        method="native_text",
                        render_seconds=time.perf_counter() - t0,
                    )
                    state.save_page(sp, model, mode, page_res)
                    state.upsert_file(
                        sp,
                        task.file_size,
                        task.mtime_ns,
                        model,
                        mode,
                        total_pages,
                        "completed",
                        "native_text",
                    )
                    result = OCRResult(
                        source_path=sp,
                        total_pages=total_pages,
                        model=model,
                        mode=mode,
                        method="native_text",
                        pages=[page_res],
                        wall_seconds=time.perf_counter() - t0,
                    )
                    self._append_jsonl(outfile, result)
                    self._write_markdown(result)
                    stats.files_native_text += 1
                    if self.on_file_complete:
                        self.on_file_complete(result)
                    continue

                # Page-level resume lookup
                completed_pages = (
                    {} if self.config.force_rerun else state.get_completed_pages(sp, model, mode)
                )
                missing = [i for i in range(total_pages) if i not in completed_pages]
                stats.pages_cached += len(completed_pages)

                if not missing:
                    # All pages were already cached in SQLite; finalize document now
                    result = state.build_result(
                        sp, total_pages, model, mode, method="vlm_ocr", wall_seconds=time.perf_counter() - t0
                    )
                    state.upsert_file(
                        sp, task.file_size, task.mtime_ns, model, mode, total_pages, "completed", "vlm_ocr"
                    )
                    self._append_jsonl(outfile, result)
                    self._write_markdown(result)
                    stats.files_ocr += 1
                    if self.on_file_complete:
                        self.on_file_complete(result)
                    continue

                state.upsert_file(
                    sp, task.file_size, task.mtime_ns, model, mode, total_pages, "pending", "vlm_ocr"
                )
                file_meta[sp] = (task, total_pages, t0)
                remaining_pages[sp] = len(missing)
                for page_num in missing:
                    work_items.append(_PageWorkItem(sp, page_num, total_pages))

            if not work_items:
                logger.info(
                    "All %d discovered files resolved (skipped=%d, native_text=%d, cached_pages=%d).",
                    stats.files_discovered,
                    stats.files_skipped_completed,
                    stats.files_native_text,
                    stats.pages_cached,
                )
                stats.wall_seconds = time.perf_counter() - run_start
                return stats

            # --- Stage 2: Bounded async streaming (CPU render -> VLM continuous batching) ---
            total_to_ocr = len(work_items)
            concurrency = max(1, self.config.inference.concurrency)
            queue: asyncio.Queue[RenderedPage | _RenderError | None] = asyncio.Queue(
                maxsize=max(8, concurrency * 2)
            )
            done_count = 0

            async with AsyncExitStack() as stack:
                if self.config.vllm.managed and client is None:
                    vllm_log = self.config.output_path.with_suffix(".vllm.log")
                    managed_srv = await stack.enter_async_context(
                        ManagedVLLMServer(model, self.config.vllm, log_path=vllm_log)
                    )
                    if managed_srv.effective_model != self.config.inference.model:
                        self.config.inference.model = managed_srv.effective_model
                        model = managed_srv.effective_model

                active_client = client
                if active_client is None:
                    active_client = await stack.enter_async_context(AsyncVLMClient(self.config.inference))

                loop = asyncio.get_running_loop()
                pbar = (
                    tqdm(total=total_to_ocr, desc=f"OCR ({model.split('/')[-1]})", unit="page")
                    if self.show_progress
                    else None
                )

                async def _producer(executor: Executor) -> None:
                    render_cfg = self.config.render
                    render_sem = asyncio.Semaphore(max(2, render_cfg.cpu_workers * 2))

                    async def _render_one(item: _PageWorkItem) -> None:
                        try:
                            rendered = await loop.run_in_executor(
                                executor,
                                render_page_to_bytes,
                                item.source_path,
                                item.page_num,
                                item.total_pages,
                                render_cfg.dpi,
                                render_cfg.max_image_dim,
                                render_cfg.image_format,
                                render_cfg.jpeg_quality,
                            )
                            await queue.put(rendered)
                        except Exception as exc:
                            await queue.put(
                                _RenderError(item.source_path, item.page_num, item.total_pages, str(exc))
                            )
                        finally:
                            render_sem.release()

                    in_flight: list[asyncio.Task[None]] = []
                    for item in work_items:
                        await render_sem.acquire()
                        in_flight.append(asyncio.create_task(_render_one(item)))

                    if in_flight:
                        await asyncio.gather(*in_flight)

                    for _ in range(concurrency):
                        await queue.put(None)

                def _finalize_if_ready(source_path: str) -> None:
                    remaining_pages[source_path] -= 1
                    if remaining_pages[source_path] > 0:
                        return
                    task, total_pages, t0 = file_meta[source_path]
                    result = state.build_result(
                        source_path,
                        total_pages,
                        model,
                        mode,
                        method="vlm_ocr",
                        wall_seconds=time.perf_counter() - t0,
                    )
                    status = "failed" if result.error else "completed"
                    state.upsert_file(
                        source_path,
                        task.file_size,
                        task.mtime_ns,
                        model,
                        mode,
                        total_pages,
                        status,
                        "vlm_ocr",
                        result.error,
                    )
                    self._append_jsonl(outfile, result)
                    self._write_markdown(result)
                    if result.error:
                        stats.files_failed += 1
                    else:
                        stats.files_ocr += 1
                    if self.on_file_complete:
                        self.on_file_complete(result)

                async def _consumer() -> None:
                    nonlocal done_count
                    while True:
                        item = await queue.get()
                        if item is None:
                            queue.task_done()
                            return

                        if isinstance(item, _RenderError):
                            page_res = PageResult(
                                page_num=item.page_num,
                                text="",
                                method="error",
                                error=item.error,
                            )
                            state.save_page(item.source_path, model, mode, page_res)
                            self._log_error(item.source_path, f"page {item.page_num}: {item.error}")
                            stats.pages_failed += 1
                            _finalize_if_ready(item.source_path)
                        else:
                            try:
                                page_res = await active_client.ocr_page(item)
                                state.save_page(item.source_path, model, mode, page_res)
                                stats.pages_processed += 1
                                stats.total_prompt_tokens += page_res.prompt_tokens
                                stats.total_completion_tokens += page_res.completion_tokens
                            except Exception as exc:
                                err_str = str(exc)
                                page_res = PageResult(
                                    page_num=item.page_num,
                                    text="",
                                    method="error",
                                    render_seconds=item.render_seconds,
                                    error=err_str,
                                )
                                state.save_page(item.source_path, model, mode, page_res)
                                self._log_error(item.source_path, f"page {item.page_num}: {err_str}")
                                stats.pages_failed += 1
                            _finalize_if_ready(item.source_path)

                        done_count += 1
                        if pbar is not None:
                            pbar.update(1)
                        if self.on_progress:
                            self.on_progress("ocr", done_count, total_to_ocr)
                        queue.task_done()

                try:
                    use_threads = total_to_ocr <= 4 or self.config.render.cpu_workers <= 1
                    executor_cm: Executor = (
                        ThreadPoolExecutor(max_workers=min(4, max(1, total_to_ocr)))
                        if use_threads
                        else ProcessPoolExecutor(
                            max_workers=self.config.render.cpu_workers,
                            mp_context=multiprocessing.get_context("spawn"),
                        )
                    )
                    with executor_cm as executor:
                        producer_task = asyncio.create_task(_producer(executor))
                        consumer_tasks = [asyncio.create_task(_consumer()) for _ in range(concurrency)]
                        await asyncio.gather(producer_task, *consumer_tasks)
                finally:
                    if pbar is not None:
                        pbar.close()

        stats.wall_seconds = time.perf_counter() - run_start
        logger.info(
            "Run complete in %.2fs | %.2f pages/s | ocr_files=%d native=%d skipped=%d failed=%d",
            stats.wall_seconds,
            stats.pages_per_second,
            stats.files_ocr,
            stats.files_native_text,
            stats.files_skipped_completed,
            stats.files_failed,
        )
        return stats

    def run(self, tasks: list[OCRTask] | None = None) -> RunStats:
        """Synchronous convenience wrapper around run_async()."""
        return asyncio.run(self.run_async(tasks))


def run_pipeline(config: OCRConfig, *, show_progress: bool = True) -> RunStats:
    """High-level synchronous entry point for running paraOCR v3 from Python."""
    return OCRPipeline(config, show_progress=show_progress).run()
