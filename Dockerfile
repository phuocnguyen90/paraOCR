# Slim paraOCR v3 Web UI & CLI image (inference runs in a dedicated pinned vLLM or llama.cpp container)
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1 \
    PARAOCR_BASE_URL=http://ocr-engine:8000/v1

WORKDIR /app

# Install only paraOCR + WebUI/Bench deps (no PyTorch/CUDA bloat in this container)
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --system ".[webui,bench]" \
    && useradd -m -u 1000 paraocr \
    && mkdir -p /data /models \
    && chown -R paraocr:paraocr /app /data /models

USER paraocr
EXPOSE 7860

ENTRYPOINT ["paraocr"]
CMD ["webui", "--server-name", "0.0.0.0", "--server-port", "7860"]
