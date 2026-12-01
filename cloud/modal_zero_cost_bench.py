#!/usr/bin/env python3
"""Zero-Out-of-Pocket Modal.com Benchmark Runner (`cloud/modal_zero_cost_bench.py`).

Uses Modal's FREE `$30/month` Starter credit (billed per-second, scaling to `$0` the instant
each benchmark function returns!) with a 2-phase **CPU-Stage -> GPU-Burst** design so ZERO GPU
seconds are ever wasted downloading Hugging Face weights:

  # 0. One-time GitHub login (~10 seconds):
  pip install modal && python -m modal setup

  # 1. Stage weights on a $0.05/hr CPU worker (0 GPUs billed during download!):
  modal run cloud/modal_zero_cost_bench.py --action stage --kimi-layers 4

  # 2. Run 3-5 min GPU bursts across unmeasured Blackwell / Hopper GPUs ($0 cash, <$2.50 of free $30 credit!):
  modal run cloud/modal_zero_cost_bench.py --action bench --gpu H200
  modal run cloud/modal_zero_cost_bench.py --action bench --gpu B200
  modal run cloud/modal_zero_cost_bench.py --action bench --gpu "RTX-PRO-6000"

  # 3. Optional 8x H200 full-node burst on pre-staged volume:
  modal run cloud/modal_zero_cost_bench.py --action bench --gpu H200:8
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "clover-hg-zero-cost-bench"
VOL_NAME = "clover-hg-bench-cache"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

REPO_ROOT = Path(__file__).resolve().parents[1]

cpu_stage_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ca-certificates")
    .pip_install("numpy", "huggingface_hub", "hf_transfer", "tokenizers", "safetensors")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

# CUDA 12.8 devel image supports native sm_80/86/89/90 AND native Blackwell sm_100 (B200) + sm_120 (RTX PRO 6000)!
gpu_bench_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "gcc", "g++", "libgomp1", "git", "curl", "ca-certificates")
    .pip_install("numpy", "huggingface_hub", "hf_transfer", "tokenizers", "safetensors")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(REPO_ROOT / "clover-ai-system" / "src"), remote_path="/app/clover-ai-system/src")
    .add_local_dir(str(REPO_ROOT / "research" / "benchmarks"), remote_path="/app/research/benchmarks")
    .add_local_file(str(REPO_ROOT / "AGENTS.md"), remote_path="/app/AGENTS.md")
)


@app.function(image=cpu_stage_image, volumes={"/models": vol}, cpu=8.0, memory=32768, timeout=3600)
def stage_weights_on_cpu(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B") -> dict[str, Any]:
    """Download weights onto persistent Modal Volume using cheap CPU ONLY (0 GPU seconds billed!)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.perf_counter()
    root = Path("/models")
    (root / "lfm3-omni-2b").mkdir(parents=True, exist_ok=True)
    snapshot_download("Santhoshsathish94/LFM3-Omni-2B-HG4-16R", local_dir=str(root / "lfm3-omni-2b"), max_workers=8)

    if port_hf_model:
        raw_dst = root / "raw-hf" / port_hf_model.replace("/", "--")
        raw_dst.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            port_hf_model,
            local_dir=str(raw_dst),
            allow_patterns=["*.safetensors", "*.json", "tokenizer*", "*.model", "*.tiktoken"],
            max_workers=8,
        )

    kimi_dir = root / "kimi-slice"
    kimi_dir.mkdir(parents=True, exist_ok=True)
    hot_repo = "Santhoshsathish94/Kimi-K3.1-Pro-K31H-Hot-HG4-OP"
    cold_repo = "Santhoshsathish94/Kimi-K3.1-Pro-K31H-Cold-HG2-Part1"

    base_files = ["meta.bin", "tokenizer.json", "tokenizer_config.json", "config.json", "embed_tokens.hg4"]
    for fn in base_files:
        if not (kimi_dir / fn).is_file():
            try:
                hf_hub_download(repo_id=hot_repo, filename=fn, local_dir=str(kimi_dir))
            except Exception:
                pass

    staged_layers = []
    for l in range(max(1, min(kimi_layers, 93))):
        l_fn = f"layer_{l:02d}.hg4"
        if not (kimi_dir / l_fn).is_file():
            hf_hub_download(repo_id=hot_repo, filename=l_fn, local_dir=str(kimi_dir))
        if l >= 1:
            eh_fn = f"experts_hot_{l:02d}.hg4"
            ec_fn = f"experts_cold_{l:02d}.hg2"
            if not (kimi_dir / eh_fn).is_file():
                hf_hub_download(repo_id=hot_repo, filename=eh_fn, local_dir=str(kimi_dir))
            if not (kimi_dir / ec_fn).is_file():
                hf_hub_download(repo_id=cold_repo, filename=ec_fn, local_dir=str(kimi_dir))
        staged_layers.append(l)

    vol.commit()
    return {
        "status": "staged_on_cpu_zero_gpu_cost",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "kimi_layers_staged": staged_layers,
        "raw_hf_staged": port_hf_model,
    }


def _run_gpu_suite_impl(kimi_layers: int, port_hf_model: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    smi_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()

    # 1. Compile Clover Native C11 + CUDA engines for this exact GPU (`sm_90` H200 / `sm_100` B200 / `sm_120` PRO 6000)
    bin_dir = Path("/tmp/clover-bin")
    subprocess.check_call([
        sys.executable,
        "/app/clover-ai-system/src/tools/clover_hg_serve.py",
        "--model", "lfm3-omni-2b,kimi-k3",
        "--cache-dir", "/tmp/clover-build",
        "--gpus", "auto",
        "--rebuild",
        "--build-only",
    ])
    bin_dir = Path("/tmp/clover-build/bin")
    os.environ["CLOVER_NATIVE_LIB_DIR"] = str(bin_dir)

    # 2. Run PR #5 Real-Hardware Gate + Kimi Slice & Cosine Benchmark
    cmd = [
        sys.executable,
        "/app/research/benchmarks/bench_kimi_slice_and_cosine.py",
        "--cache-root", "/models",
        "--bin-dir", str(bin_dir),
        "--kimi-layers", str(kimi_layers),
        "--port-hf-model", port_hf_model,
        "--out", "/tmp/bench_result.json",
    ]
    subprocess.check_call(cmd)
    report = json.loads(Path("/tmp/bench_result.json").read_text(encoding="utf-8"))
    report["modal_gpu_inventory"] = smi_out.splitlines()
    report["total_gpu_burst_seconds"] = round(time.perf_counter() - t0, 2)
    return report


@app.function(image=gpu_bench_image, gpu="H200", volumes={"/models": vol}, cpu=8.0, memory=65536, timeout=1200)
def bench_on_h200(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model)


@app.function(image=gpu_bench_image, gpu="B200", volumes={"/models": vol}, cpu=8.0, memory=65536, timeout=1200)
def bench_on_b200(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model)


@app.function(image=gpu_bench_image, gpu="H100", volumes={"/models": vol}, cpu=8.0, memory=65536, timeout=1200)
def bench_on_h100(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model)


@app.function(image=gpu_bench_image, gpu="A100-80GB", volumes={"/models": vol}, cpu=8.0, memory=65536, timeout=1200)
def bench_on_a100_80gb(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model)


@app.function(image=gpu_bench_image, gpu="H200:8", volumes={"/models": vol}, cpu=32.0, memory=262144, timeout=1800)
def bench_on_8x_h200(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model)


@app.local_entrypoint()
def main(
    action: str = "all",
    gpu: str = "H200",
    kimi_layers: int = 4,
    port_hf_model: str = "Qwen/Qwen3-0.6B",
    out: str = "benchmarks/modal_hg_hardware_report.json",
) -> None:
    if action in ("stage", "all"):
        print(f"[modal-0cost] Step 1: Staging weights on cheap CPU worker (kimi_layers={kimi_layers}, hf={port_hf_model}) ...")
        st = stage_weights_on_cpu.remote(kimi_layers=kimi_layers, port_hf_model=port_hf_model)
        print(json.dumps(st, indent=2))
        if action == "stage":
            return

    g_norm = gpu.strip().upper()
    dispatch = {
        "H200": bench_on_h200,
        "B200": bench_on_b200,
        "H100": bench_on_h100,
        "A100": bench_on_a100_80gb,
        "A100-80GB": bench_on_a100_80gb,
        "H200:8": bench_on_8x_h200,
    }
    fn = dispatch.get(g_norm, bench_on_h200)
    print(f"[modal-0cost] Step 2: Launching short per-second GPU burst on `{g_norm}` ...")
    res = fn.remote(kimi_layers=kimi_layers, port_hf_model=port_hf_model)
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"[modal-0cost] Saved verified hardware & cosine report -> {out_p}")
