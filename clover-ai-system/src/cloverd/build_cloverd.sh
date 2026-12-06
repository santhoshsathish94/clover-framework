#!/usr/bin/env bash
# build_cloverd.sh — Builds `cloverd` + optional `libcloverd_ptx.so` on Linux (Vast.ai RTX 3090 / 4090 / A100)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CC_BIN="${CC:-gcc}"
ARCH_FLAGS="${CLOVERD_MARCH:--march=native}"
CUDA_ARCH="${CUDA_ARCH:-sm_86}"

echo "[build_cloverd] Compiling cloverd with ${CC_BIN} -std=c11 -O3 ${ARCH_FLAGS} ..."
"${CC_BIN}" -std=c11 -O3 ${ARCH_FLAGS} -Wall -Wextra \
    cloverd.c -o cloverd -pthread -ldl -lm

NVCC_BIN=""
if command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
    NVCC_BIN="/usr/local/cuda/bin/nvcc"
fi

if [[ -n "${NVCC_BIN}" ]]; then
    echo "[build_cloverd] Compiling libcloverd_ptx.so with ${NVCC_BIN} -O3 -arch=${CUDA_ARCH} ..."
    "${NVCC_BIN}" -O3 -arch="${CUDA_ARCH}" --shared -Xcompiler -fPIC \
        cloverd_ptx_kernels.cu -o libcloverd_ptx.so
    ls -lh cloverd libcloverd_ptx.so
else
    echo "[build_cloverd] CUDA nvcc not detected; built CPU/dlopen cloverd binary (graceful ring fallback enabled)."
    ls -lh cloverd
fi
