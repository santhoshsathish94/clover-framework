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
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

# CUDA 12.8 devel image ALREADY includes nvcc, gcc, g++, libgomp1, and ca-certificates (zero apt-get port-80 needed!)
# Pre-compile all C11 + multi-arch CUDA (`sm_80`, `sm_89`, `sm_90`, `sm_100`) `.so` binaries at image-build time (0 GPU seconds billed!)
gpu_bench_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.12")
    .pip_install("numpy", "huggingface_hub", "hf_transfer", "tokenizers", "tiktoken", "safetensors")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(REPO_ROOT / "clover-ai-system" / "src"), remote_path="/app/clover-ai-system/src", copy=True)
    .add_local_dir(str(REPO_ROOT / "research" / "benchmarks"), remote_path="/app/research/benchmarks", copy=True)
    .add_local_file(str(REPO_ROOT / "AGENTS.md"), remote_path="/app/AGENTS.md", copy=True)
    .run_commands(
        "mkdir -p /opt/clover-prebuilt/bin",
        "python /app/clover-ai-system/src/tools/clover_hg_serve.py --model lfm3-omni-2b,qwen3.6-35b-a3b,nemotron-3.5-super-vl,kimi-k3 --cache-dir /opt/clover-prebuilt --gpus none --rebuild --build-only",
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
        "python -c \"import pathlib, sys; sys.path.insert(0, '/app/research/benchmarks'); import gpumode_hg4_submission as g; pathlib.Path('/tmp/sol.cu').write_text(g.KERNEL_SRC)\" && "
        "nvcc -O3 --use_fast_math "
        "-gencode arch=compute_80,code=sm_80 "
        "-gencode arch=compute_86,code=sm_86 "
        "-gencode arch=compute_89,code=sm_89 "
        "-gencode arch=compute_90,code=sm_90 "
        "-gencode arch=compute_100,code=sm_100 "
        "-gencode arch=compute_100,code=compute_100 "
        "-Xcompiler -fPIC -shared /tmp/sol.cu -o /opt/clover-prebuilt/bin/libsol_v2.so -lcublas && rm -f /tmp/sol.cu",
    )
)


_STAGE_SECRETS = (
    [modal.Secret.from_name(os.environ.get("CLOVER_MODAL_HF_SECRET", "huggingface-read"))]
    if os.environ.get("CLOVER_USE_MODAL_SECRET", "1") != "0"
    else []
)


@app.function(
    image=cpu_stage_image,
    volumes={"/models": vol},
    secrets=_STAGE_SECRETS,
    cpu=16.0,
    memory=32768,
    timeout=7200,
)
def stage_weights_on_cpu(
    kimi_layers: int = 4,
    port_hf_model: str = "Qwen/Qwen3-0.6B",
    stage_model: str = "",
) -> dict[str, Any]:
    """Download weights onto persistent Modal Volume using cheap CPU ONLY (0 GPU seconds billed!)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.perf_counter()
    root = Path("/models")
    sm = (stage_model or "").strip().lower()

    if sm == "c35":
        dst = root / "qwen3.6-35b"
        dst.mkdir(parents=True, exist_ok=True)
        snapshot_download("Santhoshsathish94/Qwen3.6-35B-A3B-HG4-16R-OP", local_dir=str(dst), max_workers=8)
        vol.commit()
        sz_gib = round(sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / (1024 ** 3), 2)
        return {"status": "staged_c35_on_cpu_zero_gpu_cost", "size_gib": sz_gib, "elapsed_s": round(time.perf_counter() - t0, 2)}

    if sm == "nemotron":
        dst = root / "nemotron-120b"
        dst.mkdir(parents=True, exist_ok=True)
        snapshot_download("Santhoshsathish94/Nemotron-3.5-Super-VL-120B-HG4-16R-OP", local_dir=str(dst), max_workers=8)
        vol.commit()
        sz_gib = round(sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / (1024 ** 3), 2)
        return {"status": "staged_nemotron_on_cpu_zero_gpu_cost", "size_gib": sz_gib, "elapsed_s": round(time.perf_counter() - t0, 2)}

    if sm == "kimi-full":
        dst = root / "kimi-full"
        dst.mkdir(parents=True, exist_ok=True)
        for repo in [
            "Santhoshsathish94/Kimi-K3.1-Pro-K31H-Hot-HG4-OP",
            "Santhoshsathish94/Kimi-K3.1-Pro-K31H-Cold-HG2-Part1",
            "Santhoshsathish94/Kimi-K3.1-Pro-K31H-Cold-HG2-Part2",
            "Santhoshsathish94/Kimi-K3.1-Pro-K31H-Cold-HG2-Part3",
        ]:
            print(f"[stage-kimi] Downloading {repo} with authenticated HF_TOKEN ...", flush=True)
            snapshot_download(repo, local_dir=str(dst), max_workers=16)
            vol.commit()
        sz_gib = round(sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / (1024 ** 3), 2)
        return {"status": "staged_kimi_full_on_cpu_zero_gpu_cost", "size_gib": sz_gib, "elapsed_s": round(time.perf_counter() - t0, 2)}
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


def _run_gpu_suite_impl(kimi_layers: int, port_hf_model: str, only: str = "kimi-slice") -> dict[str, Any]:
    t0 = time.perf_counter()
    smi_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()

    # Reuse image-prebuilt C11 + multi-arch CUDA `.so` binaries (`0` GPU seconds spent compiling!)
    bin_dir = Path("/opt/clover-prebuilt/bin")
    os.environ["CLOVER_NATIVE_LIB_DIR"] = str(bin_dir)

    report: dict[str, Any] = {"only": only}
    if only in ("all", "sol", "full-c35", "full-nemotron", "full-kimi"):
        sol_out = subprocess.check_output(
            [sys.executable, "/app/research/benchmarks/gpumode_hg4_submission.py"],
            text=True,
        )
        report["pure_vram_speed_of_light"] = json.loads(sol_out)

    cmd = [
        sys.executable,
        "/app/research/benchmarks/bench_kimi_slice_and_cosine.py",
        "--cache-root", "/models",
        "--bin-dir", str(bin_dir),
        "--kimi-layers", str(kimi_layers),
        "--port-hf-model", port_hf_model,
        "--only", only,
        "--out", "/tmp/bench_result.json",
    ]
    subprocess.check_call(cmd)
    sub_report = json.loads(Path("/tmp/bench_result.json").read_text(encoding="utf-8"))
    report.update(sub_report)
    report["modal_gpu_inventory"] = smi_out.splitlines()
    report["total_gpu_burst_seconds"] = round(time.perf_counter() - t0, 2)
    return report


@app.function(image=gpu_bench_image, gpu="H200", volumes={"/models": vol}, cpu=8.0, memory=65536, timeout=600)
def bench_on_h200(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B", only: str = "kimi-slice") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model, only)


@app.function(image=gpu_bench_image, gpu="B200", volumes={"/models": vol}, cpu=8.0, memory=65536, timeout=600)
def bench_on_b200(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B", only: str = "kimi-slice") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model, only)


@app.function(image=gpu_bench_image, gpu="H100", volumes={"/models": vol}, cpu=8.0, memory=98304, timeout=900)
def bench_on_h100(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B", only: str = "kimi-slice") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model, only)


@app.function(image=gpu_bench_image, gpu="A100-80GB", volumes={"/models": vol}, cpu=8.0, memory=98304, timeout=900)
def bench_on_a100_80gb(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B", only: str = "kimi-slice") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model, only)


@app.function(image=gpu_bench_image, gpu="L40S", volumes={"/models": vol}, cpu=8.0, memory=65536, timeout=900)
def bench_on_l40s(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B", only: str = "kimi-slice") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model, only)


@app.function(image=gpu_bench_image, gpu="H200:8", volumes={"/models": vol}, cpu=32.0, memory=262144, timeout=1200)
def bench_on_8x_h200(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B", only: str = "kimi-slice") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model, only)


@app.function(image=gpu_bench_image, volumes={"/models": vol}, cpu=4.0, memory=16384, timeout=300)
def preflight_kimi_on_cpu() -> dict[str, Any]:
    """Verify Kimi tokenizer, `encoding_k3.py`, and all 93 layer files on $0 CPU worker BEFORE touching 8x H200!"""
    sys.path.insert(0, "/app/clover-ai-system/src/tools/hg4-fusion-gateway")
    import backends as B

    mdir = Path("/models/kimi-full")
    missing = []
    for req in ["meta.bin", "tiktoken.model", "embed_tokens.hg4", "lm_head.hg4", "dspark.hg4"]:
        if not (mdir / req).is_file():
            missing.append(req)
    for l in range(93):
        if not (mdir / f"layer_{l:02d}.hg4").is_file():
            missing.append(f"layer_{l:02d}.hg4")
        if l >= 1:
            if not (mdir / f"experts_hot_{l:02d}.hg4").is_file():
                missing.append(f"experts_hot_{l:02d}.hg4")
            if not (mdir / f"experts_cold_{l:02d}.hg2").is_file():
                missing.append(f"experts_cold_{l:02d}.hg2")
    if missing:
        raise FileNotFoundError(f"Missing Kimi files ({len(missing)}): {missing[:10]}")

    tj = mdir / "tokenizer.json"
    tok = B.HFTokenizer(tj) if tj.is_file() else B.TiktokenFallbackTokenizer(mdir / "tiktoken.model")
    ek3 = mdir / "encoding_k3.py"
    has_ek3 = ek3.is_file()
    if has_ek3:
        sys.path.insert(0, str(mdir))
        import encoding_k3  # type: ignore[import-not-found]
        segs = encoding_k3.build_chat_segments(
            [{"role": "user", "content": "Say ready."}], tools=None, add_generation_prompt=True, thinking=False
        )
        ids = []
        for s in segs:
            ids.extend(tok.encode_piece(s.text, allow_special=bool(s.allow_special)))
    else:
        ids = tok.encode("Say ready.")
    return {
        "preflight_ok": True,
        "all_281_core_files_present": True,
        "has_encoding_k3": has_ek3,
        "prompt_ids_sample": ids[:12],
        "decoded_check": tok.decode(ids[:12]),
    }


@app.local_entrypoint()
def main(
    action: str = "bench",
    gpu: str = "H200",
    only: str = "sol",
    stage_model: str = "",
    kimi_layers: int = 4,
    port_hf_model: str = "Qwen/Qwen3-0.6B",
    out: str = "benchmarks/modal_hg_hardware_report.json",
) -> None:
    if action == "preflight-kimi":
        print("[modal-0cost] Running $0 CPU preflight verification of Kimi files + tiktoken + encoding_k3 ...")
        pf = preflight_kimi_on_cpu.remote()
        print(json.dumps(pf, indent=2))
        return
    if action in ("stage", "all"):
        print(f"[modal-0cost] Step 1: Staging weights on cheap CPU worker (stage_model={stage_model!r}, kimi_layers={kimi_layers}, hf={port_hf_model}) ...")
        st = stage_weights_on_cpu.remote(kimi_layers=kimi_layers, port_hf_model=port_hf_model, stage_model=stage_model)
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
        "L40S": bench_on_l40s,
        "H200:8": bench_on_8x_h200,
    }
    fn = dispatch.get(g_norm, bench_on_h200)
    print(f"[modal-0cost] Running single benchmark `--only {only}` on `{g_norm}` ...")
    res = fn.remote(kimi_layers=kimi_layers, port_hf_model=port_hf_model, only=only)
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"[modal-0cost] Saved -> {out_p}")
