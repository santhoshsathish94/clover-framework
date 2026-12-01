#!/usr/bin/env python3
"""1-Command Self-Serve Clover HG Engine + Web Console on Modal.com (`cloud/modal_serve_hg.py`).

Lets ANY user deploy or interactively try Clover's 100% Native C11 + CUDA `HG4-16R` / `HG2-16R`
Engine, `:8000` Model Porter Web Console, and OpenAI-compatible `/v1/chat/completions` API on
their own Modal account (including Modal's free `$30/month` Starter tier — `min_containers=0`
scales to `$0.00/hr` automatically whenever idle!):

  # Try interactively (temporary HTTPS URL, scales to $0 immediately on Ctrl+C):
  modal serve cloud/modal_serve_hg.py

  # Or deploy as an auto-scaling serverless HTTPS endpoint + Web Console (scales to 0 when idle):
  CLOVER_DEFAULT_MODEL=qwen3.6-35b-a3b CLOVER_MODAL_GPU=L40S modal deploy cloud/modal_serve_hg.py
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "clover-hg-engine"
VOL_NAME = "clover-hg-workspace"
DEFAULT_GPU = os.environ.get("CLOVER_MODAL_GPU", "L40S")
DEFAULT_MODEL = os.environ.get("CLOVER_DEFAULT_MODEL", "console")

REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
workspace_vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

hg_engine_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.12")
    .pip_install("numpy", "huggingface_hub", "hf_transfer", "tokenizers", "tiktoken", "safetensors")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(REPO_ROOT / "clover-ai-system" / "src"), remote_path="/app/clover-ai-system/src", copy=True)
    .add_local_file(str(REPO_ROOT / "AGENTS.md"), remote_path="/app/AGENTS.md", copy=True)
    .run_commands(
        "mkdir -p /opt/clover-prebuilt/bin",
        "python /app/clover-ai-system/src/tools/clover_hg_serve.py "
        "--model lfm3-omni-2b,qwen3.6-35b-a3b,nemotron-3.5-super-vl,kimi-k3 "
        "--cache-dir /opt/clover-prebuilt --gpus none --rebuild --build-only",
        "nvcc -O3 --use_fast_math "
        "-gencode arch=compute_80,code=sm_80 "
        "-gencode arch=compute_86,code=sm_86 "
        "-gencode arch=compute_89,code=sm_89 "
        "-gencode arch=compute_90,code=sm_90 "
        "-gencode arch=compute_100,code=sm_100 "
        "-gencode arch=compute_100,code=compute_100 "
        "-Xcompiler -fPIC -shared "
        "/app/clover-ai-system/src/tools/hg_cuda_accel.cu "
        "-o /opt/clover-prebuilt/bin/libhg_cuda_accel.so -lpthread",
    )
)


@app.function(
    image=hg_engine_image,
    gpu=DEFAULT_GPU,
    volumes={"/workspace": workspace_vol},
    cpu=8.0,
    memory=65536,
    min_containers=0,
    scaledown_window=180,
    timeout=3600,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(8000, startup_timeout=300)
def clover_hg_web_server() -> None:
    env = os.environ.copy()
    env.setdefault("MODEL_NAME", DEFAULT_MODEL)
    env.setdefault("CLOVER_POD_MODE", "1")
    env.setdefault("CLOVER_CACHE_DIR", "/workspace/hg-cache")
    env.setdefault("CLOVER_NATIVE_LIB_DIR", "/opt/clover-prebuilt/bin")
    env.setdefault("PORT", "8000")
    subprocess.Popen(
        ["python", "/app/clover-ai-system/src/tools/clover_docker_entry.py"],
        env=env,
    )
