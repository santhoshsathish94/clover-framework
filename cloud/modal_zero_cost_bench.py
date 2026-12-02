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
PURE_HG4_VOL_NAME = "clover-hg-kimi-pure-hg4"
PURE_HG4_LAYER_BYTES = 32 + 896 * 2 + 3584 * 4 + 896 * 17043464  # 15,270,959,904 B (14.222 GiB/layer)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
pure_vol = modal.Volume.from_name(PURE_HG4_VOL_NAME, create_if_missing=True, version=2)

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
        "gcc -O3 -mavx2 -mfma -fopenmp -D_FILE_OFFSET_BITS=64 -fPIC -shared /app/clover-ai-system/src/models/clover-35b-a3b/hg4_fast_packer.c -o /opt/clover-prebuilt/bin/libhg4_fast_packer.so -lm",
        "python -c \"import pathlib, sys; sys.path.insert(0, '/app/clover-ai-system/src/tools/hg4-fusion-gateway'); import hg_universal_backend as hub; hub.compile_universal_engine(pathlib.Path('/opt/clover-prebuilt/bin'), force=True)\"",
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
    if only in ("all", "sol"):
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


@app.function(
    image=gpu_bench_image,
    gpu="B200:8",
    volumes={"/models": vol, "/pure_hg4": pure_vol},
    cpu=32.0,
    memory=262144,
    timeout=1800,
)
def bench_on_8x_b200(kimi_layers: int = 4, port_hf_model: str = "Qwen/Qwen3-0.6B", only: str = "full-kimi") -> dict[str, Any]:
    return _run_gpu_suite_impl(kimi_layers, port_hf_model, only)


@app.function(
    image=gpu_bench_image,
    volumes={"/pure_hg4": pure_vol},
    secrets=_STAGE_SECRETS,
    cpu=16.0,
    memory=49152,
    max_containers=64,
    retries=2,
    timeout=3600,
)
def pack_kimi_pure_hg4_layer_on_cpu(layer_id: int) -> dict[str, Any]:
    """Convert one Kimi K3.1 MoE layer (`896/896` experts) into 100% pure 4-bit `HG4-16R` (`n_hot=896, n_cold=0`) on $0-GPU CPU!"""
    from concurrent.futures import ThreadPoolExecutor
    import ctypes
    import mmap
    import shutil
    import socket
    import struct
    import urllib.request
    import numpy as np
    from huggingface_hub import hf_hub_download, hf_hub_url

    t0 = time.perf_counter()
    out_final = Path(f"/pure_hg4/experts_hot_{layer_id:02d}.hg4")
    if out_final.is_file() and out_final.stat().st_size == PURE_HG4_LAYER_BYTES:
        return {"layer": layer_id, "status": "already_packed", "bytes": PURE_HG4_LAYER_BYTES, "elapsed_s": 0.0}

    # Force IPv4 for fast Hugging Face CDN range pulls
    orig_gai = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: orig_gai(h, p, socket.AF_INET, t, pr, fl)  # type: ignore[assignment]

    os.environ["OMP_NUM_THREADS"] = "16"
    repo_id = os.environ.get("CLOVER_KIMI_UPSTREAM_REPO", "moonshotai/Kimi-K3.1-Pro")
    tok = os.environ.get("HF_TOKEN")
    auth_hdr = {"Authorization": f"Bearer {tok}"} if tok else {}

    idx_path = hf_hub_download(repo_id, "model.safetensors.index.json", token=tok)
    weight_map: dict[str, str] = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]

    pfx = f"language_model.model.layers.{layer_id}.block_sparse_moe.experts."
    suffixes = (
        "w1.weight_packed", "w1.weight_scale",
        "w3.weight_packed", "w3.weight_scale",
        "w2.weight_packed", "w2.weight_scale",
    )
    shard_names = sorted({weight_map[f"{pfx}{e}.{sf}"] for e in range(896) for sf in suffixes})

    def _download_shard_parallel(sname: str, dst_path: Path) -> tuple[dict[str, Any], int]:
        url = hf_hub_url(repo_id, sname)
        req = urllib.request.Request(url, headers={**auth_hdr, "Range": "bytes=0-7"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cdn_url = resp.geturl()
            cr = resp.headers.get("Content-Range") or ""
            total_sz = int(cr.split("/")[-1])
            hlen = struct.unpack("<Q", resp.read(8))[0]
        req2 = urllib.request.Request(cdn_url, headers={"Range": f"bytes=8-{8 + hlen - 1}"})
        with urllib.request.urlopen(req2, timeout=45) as resp2:
            hdr = json.loads(resp2.read().decode("utf-8"))

        fd = os.open(str(dst_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        os.ftruncate(fd, total_sz)
        part = (total_sz + 15) // 16

        def _pull(i: int) -> None:
            bs = i * part
            be = min(total_sz - 1, bs + part - 1)
            if bs > be:
                return
            for att in range(6):
                try:
                    rq = urllib.request.Request(cdn_url, headers={"Range": f"bytes={bs}-{be}"})
                    with urllib.request.urlopen(rq, timeout=180) as rp:
                        pos = bs
                        while True:
                            chunk = rp.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            os.pwrite(fd, chunk, pos)
                            pos += len(chunk)
                        if pos == be + 1:
                            return
                except Exception:
                    if att == 5:
                        raise
                    time.sleep(1.5 * (att + 1))

        try:
            with ThreadPoolExecutor(max_workers=16) as pool:
                for fut in [pool.submit(_pull, i) for i in range(16)]:
                    fut.result()
        finally:
            os.close(fd)
        return hdr, 8 + hlen

    work_dir = Path(f"/tmp/k31_pure_{layer_id:02d}")
    work_dir.mkdir(parents=True, exist_ok=True)
    t_dl0 = time.perf_counter()

    offs = np.empty((896, 6), dtype=np.uint64)
    if len(shard_names) == 1:
        raw_bin = work_dir / "shard.safetensors"
        hdr, dbase = _download_shard_parallel(shard_names[0], raw_bin)
        for e in range(896):
            for si, sf in enumerate(suffixes):
                offs[e, si] = dbase + int(hdr[f"{pfx}{e}.{sf}"]["data_offsets"][0])
    else:
        # Assemble multi-shard layer tensors contiguously into one local mmap file
        raw_bin = work_dir / "merged_layer.bin"
        mfd = os.open(str(raw_bin), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        cur_off = 0
        try:
            for sname in shard_names:
                sp = work_dir / sname
                hdr, dbase = _download_shard_parallel(sname, sp)
                sfd = os.open(str(sp), os.O_RDONLY)
                try:
                    for e in range(896):
                        for si, sf in enumerate(suffixes):
                            k = f"{pfx}{e}.{sf}"
                            if k in hdr:
                                o0, o1 = int(hdr[k]["data_offsets"][0]), int(hdr[k]["data_offsets"][1])
                                ln = o1 - o0
                                data = os.pread(sfd, ln, dbase + o0)
                                os.pwrite(mfd, data, cur_off)
                                offs[e, si] = cur_off
                                cur_off += ln
                finally:
                    os.close(sfd)
                    sp.unlink(missing_ok=True)
        finally:
            os.close(mfd)
    dl_s = round(time.perf_counter() - t_dl0, 2)

    # Deterministic Rademacher +/-1 signs per layer & expert
    seed_base = 50000 + layer_id * 2000
    rng_up = np.random.default_rng(seed_base)
    signs_up = np.where(rng_up.integers(0, 2, size=3584) == 0, -1.0, 1.0).astype(np.float32)
    signs_dn = np.empty((896, 3072), dtype=np.float32)
    for e in range(896):
        re_g = np.random.default_rng(seed_base + 1 + e)
        signs_dn[e] = np.where(re_g.integers(0, 2, size=3072) == 0, -1.0, 1.0).astype(np.float32)
    slot_map = np.arange(896, dtype=np.int16)

    lib = ctypes.CDLL("/opt/clover-prebuilt/bin/libhg4_fast_packer.so")
    u8p = ctypes.POINTER(ctypes.c_uint8)
    fp = ctypes.POINTER(ctypes.c_float)
    lib.k31_pack_layer_from_safetensor_mmap.argtypes = [
        u8p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int, ctypes.c_int, fp, fp, ctypes.c_int, ctypes.c_int,
    ]
    lib.k31_pack_layer_from_safetensor_mmap.restype = ctypes.c_int

    local_hot = work_dir / f"experts_hot_{layer_id:02d}.hg4"
    local_cold = work_dir / "empty_cold.tmp"
    t_pk0 = time.perf_counter()
    sfd = os.open(str(raw_bin), os.O_RDWR)
    ssz = os.fstat(sfd).st_size
    mm = mmap.mmap(sfd, ssz, access=mmap.ACCESS_WRITE)
    hfd = os.open(str(local_hot), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    cfd = os.open(str(local_cold), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(hfd, PURE_HG4_LAYER_BYTES)
        buf_ptr = ctypes.cast(ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(mm))), u8p)
        rc = int(lib.k31_pack_layer_from_safetensor_mmap(
            buf_ptr,
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            slot_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            896, 0,
            signs_up.ctypes.data_as(fp),
            signs_dn.ctypes.data_as(fp),
            hfd, cfd,
        ))
        if rc != 0:
            raise RuntimeError(f"k31_pack_layer_from_safetensor_mmap layer={layer_id} rc={rc}")
    finally:
        os.close(hfd)
        os.close(cfd)
        mm.close()
        os.close(sfd)
        raw_bin.unlink(missing_ok=True)
        local_cold.unlink(missing_ok=True)
    pk_s = round(time.perf_counter() - t_pk0, 2)

    if local_hot.stat().st_size != PURE_HG4_LAYER_BYTES:
        raise RuntimeError(f"Unexpected packed size {local_hot.stat().st_size} != {PURE_HG4_LAYER_BYTES}")

    # Stream onto persistent Modal Volume v2 and commit
    t_cp0 = time.perf_counter()
    out_final.parent.mkdir(parents=True, exist_ok=True)
    out_tmp = Path(f"/pure_hg4/.tmp_experts_hot_{layer_id:02d}.hg4")
    with local_hot.open("rb") as rf, out_tmp.open("wb") as wf:
        shutil.copyfileobj(rf, wf, length=16 * 1024 * 1024)
    os.replace(out_tmp, out_final)
    local_hot.unlink(missing_ok=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    pure_vol.commit()
    cp_s = round(time.perf_counter() - t_cp0, 2)

    return {
        "layer": layer_id,
        "status": "packed_pure_hg4_896_experts",
        "shards": shard_names,
        "bytes": out_final.stat().st_size,
        "download_s": dl_s,
        "pack_s": pk_s,
        "commit_s": cp_s,
        "total_s": round(time.perf_counter() - t0, 2),
    }


@app.function(image=gpu_bench_image, volumes={"/models": vol, "/pure_hg4": pure_vol}, cpu=4.0, memory=16384, timeout=300)
def preflight_kimi_pure_hg4_on_cpu() -> dict[str, Any]:
    """Verify all 93 trunks + all 92 pure-4bit 896-expert HG4 files (`n_hot=896, n_cold=0`) on $0 CPU BEFORE B200:8!"""
    import struct
    mdir = Path("/models/kimi-full")
    pdir = Path("/pure_hg4")
    missing = []
    for req in ["meta.bin", "tiktoken.model", "embed_tokens.hg4", "lm_head.hg4", "dspark.hg4"]:
        if not (mdir / req).is_file():
            missing.append(req)
    for l in range(93):
        if not (mdir / f"layer_{l:02d}.hg4").is_file():
            missing.append(f"layer_{l:02d}.hg4")
    bad_pure = []
    for l in range(1, 93):
        fp = pdir / f"experts_hot_{l:02d}.hg4"
        if not fp.is_file():
            missing.append(f"pure_hg4/experts_hot_{l:02d}.hg4")
            continue
        if fp.stat().st_size != PURE_HG4_LAYER_BYTES:
            bad_pure.append((l, fp.stat().st_size))
            continue
        with fp.open("rb") as f:
            hdr = f.read(32)
        magic, n_cached, n_hot, n_cold, h_str, c_str, _, _ = struct.unpack("<4s7I", hdr)
        if magic != b"K31H" or n_cached != 896 or n_hot != 896 or n_cold != 0 or h_str != 17043464:
            bad_pure.append((l, magic, n_hot, n_cold, h_str))
    if missing or bad_pure:
        raise RuntimeError(f"Pure-HG4 preflight failed: missing={missing[:10]}, bad={bad_pure[:5]}")
    total_exp_gib = round(92 * PURE_HG4_LAYER_BYTES / (1024 ** 3), 2)
    return {
        "preflight_pure_hg4_ok": True,
        "layers_verified": 92,
        "experts_per_layer_hg4": 896,
        "cold_2bit_experts": 0,
        "pure_hg4_experts_gib": total_exp_gib,
    }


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
    if action == "stage-kimi-pure-hg4":
        # `kimi_layers == 1` tests Layer 1 alone first ($0.01 CPU sanity gate); otherwise packs all 92 layers in parallel!
        target_layers = [1] if kimi_layers == 1 else list(range(1, 93))
        print(f"[modal-0cost] Packing {len(target_layers)} Kimi K3.1 MoE layers into 100% pure 4-bit HG4 on $0-GPU CPU workers ...")
        results = list(pack_kimi_pure_hg4_layer_on_cpu.map(target_layers))
        print(json.dumps({"layers_completed": len(results), "sample": results[:3] + results[-2:]}, indent=2))
        return
    if action == "preflight-kimi-pure-hg4":
        print("[modal-0cost] Running $0 CPU preflight check on all 92 pure-4bit HG4 Kimi layers ...")
        pf = preflight_kimi_pure_hg4_on_cpu.remote()
        print(json.dumps(pf, indent=2))
        return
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
        "B200:8": bench_on_8x_b200,
    }
    fn = dispatch.get(g_norm, bench_on_h200)
    print(f"[modal-0cost] Running single benchmark `--only {only}` on `{g_norm}` ...")
    res = fn.remote(kimi_layers=kimi_layers, port_hf_model=port_hf_model, only=only)
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"[modal-0cost] Saved -> {out_p}")
