#!/usr/bin/env bash
# Vast.ai Provisioning Script for Clover HG Engine (`PROVISIONING_SCRIPT` compatible)
# Works on `vastai/base-image` or any Ubuntu + CUDA container on Vast.ai:
#   1. Compiles Clover's pure C11 SIMD + CUDA `sm_80/86/89/90` HG Engine (Zero llama.cpp / Zero vLLM / Zero PyTorch)
#   2. Starts the OpenAI `/v1` API + Built-in `:8000` HG Model Porter Web Console
#   3. Registers with Vast.ai's Instance Portal (`OPEN_BUTTON_TOKEN`) when running inside `vastai/base-image`
set -euo pipefail

WORKSPACE_DIR="${WORKSPACE:-/workspace}"
REPO_DIR="${WORKSPACE_DIR}/clover-framework"
CACHE_DIR="${CLOVER_HG_CACHE:-${WORKSPACE_DIR}/hg-cache}"
PORT="${PORT:-8000}"
TSOCK_PORT="${CLOVER_TOKEN_SOCKET_PORT:-10200}"
MODEL_SPEC="${MODEL_NAME:-${MODEL_ID:-lfm3-omni-2b}}"

mkdir -p "${WORKSPACE_DIR}" "${CACHE_DIR}"

if ! command -v gcc >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends build-essential gcc libgomp1 curl git ca-certificates
fi

PY_BIN="$(command -v python3 || true)"
if [ -x /venv/main/bin/python ]; then
  PY_BIN="/venv/main/bin/python"
fi

"${PY_BIN}" -m pip install -q --no-cache-dir numpy huggingface_hub hf_transfer tokenizers safetensors || \
  "${PY_BIN}" -m pip install --break-system-packages -q --no-cache-dir numpy huggingface_hub hf_transfer tokenizers safetensors

if [ ! -d "${REPO_DIR}/.git" ]; then
  git clone --depth 1 https://github.com/santhoshsathish94/clover-framework.git "${REPO_DIR}"
else
  git -C "${REPO_DIR}" pull --ff-only || true
fi

export CLOVER_POD_MODE=1
export CLOVER_POD_CONSOLE=1
export CLOVER_HG_CACHE="${CACHE_DIR}"
export HF_HUB_ENABLE_HF_TRANSFER=1

nohup "${PY_BIN}" "${REPO_DIR}/clover-ai-system/src/tools/clover_hg_serve.py" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --token-socket-port "${TSOCK_PORT}" \
  --cache-dir "${CACHE_DIR}" \
  --model "${MODEL_SPEC}" \
  > /var/log/clover_hg_engine.log 2>&1 < /dev/null &

echo "[clover-hg] Clover HG Engine starting on port ${PORT} (model=${MODEL_SPEC}, log=/var/log/clover_hg_engine.log)"
