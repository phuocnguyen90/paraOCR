#!/usr/bin/env bash
# paraOCR v3 — Hardware Auto-Detect Launcher (Linux / macOS / WSL2)
# Usage:
#   ./scripts/start.sh              # auto-detect best profile (gpu-vllm / gpu-llama / cpu)
#   ./scripts/start.sh --gpu-llama  # force llama.cpp CUDA profile
#   ./scripts/start.sh --gpu-vllm   # force vLLM profile (Ampere+ sm_80+)
#   ./scripts/start.sh --cpu        # force CPU-only profile

set -euo pipefail

PROFILE=""
EXTRA_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --cpu) PROFILE="cpu" ;;
    --gpu-llama) PROFILE="gpu-llama" ;;
    --gpu-vllm) PROFILE="gpu-vllm" ;;
    *) EXTRA_ARGS+=("$arg") ;;
  esac
done

if ! command -v docker >/dev/null 2>&1; then
  echo "Error: Docker is not installed or not in PATH."
  echo "Install Docker Engine / Docker Desktop first: https://docs.docker.com/get-docker/"
  exit 1
fi

if [[ -z "$PROFILE" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
    if [[ -n "$GPU_LINE" ]]; then
      GPU_NAME="$(echo "$GPU_LINE" | awk -F',' '{gsub(/^ +| +$/,"",$1); print $1}')"
      GPU_MEM="$(echo "$GPU_LINE" | awk -F',' '{gsub(/^ +| +$/,"",$2); print int($2)}')"
      GPU_CAP="$(echo "$GPU_LINE" | awk -F',' '{gsub(/^ +| +$/,"",$3); print $3}')"
      CAP_MAJOR="${GPU_CAP%%.*}"
      echo "Detected GPU: ${GPU_NAME} (${GPU_MEM} MiB VRAM, compute_cap=${GPU_CAP})"
      if [[ "${CAP_MAJOR:-0}" -ge 8 && "${GPU_MEM:-0}" -ge 7500 ]]; then
        PROFILE="gpu-vllm"
      else
        PROFILE="gpu-llama"
      fi
    else
      PROFILE="cpu"
    fi
  else
    echo "No NVIDIA GPU detected -> using CPU profile (llama.cpp Q4_K_M, ~1.3 GiB RAM)."
    PROFILE="cpu"
  fi
fi

echo "Launching paraOCR v3 with Docker Compose profile: ${PROFILE}"
echo "Web UI will be available at: http://localhost:${WEBUI_PORT:-7860}"
exec docker compose --profile "$PROFILE" up --build "${EXTRA_ARGS[@]}"
