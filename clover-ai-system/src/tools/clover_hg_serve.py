#!/usr/bin/env python3
"""One-command launcher (`clover_hg_serve.py`) for Clover's Hadamard-Grouped (`HG`) models.

Automatically:
  1. Downloads the requested `HG4-16R-OP` / `K31H` checkpoint from Hugging Face (if not cached locally).
  2. Compiles the zero-dependency C11 SIMD engine (`lib*_hg4_engine.so`) and — when NVIDIA `nvcc` is
     present — compiles `libhg_cuda_accel.so` (`RTX 3090 sm_86`, `RTX 4090 sm_89`, `A100 sm_80`,
     `H100/H200 sm_90`, `Blackwell sm_100/sm_120`) for automatic single- or multi-GPU VRAM offload.
  3. Starts Clover's OpenAI-compatible `/v1/chat/completions` & `/v1/models` HTTP server.

Quickstart:
  python3 clover-ai-system/src/tools/clover_hg_serve.py --model lfm3-omni-2b --port 8000
  python3 clover-ai-system/src/tools/clover_hg_serve.py --model clover-35b-a3b --gpus auto --port 8000
  python3 clover-ai-system/src/tools/clover_hg_serve.py --model nemotron-3.5-super-vl --gpus 0,1,2,3 --port 8000
  python3 clover-ai-system/src/tools/clover_hg_serve.py --model kimi-k3 --gpus auto --port 8000
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODEL_REGISTRY: dict[str, dict[str, object]] = {
    "lfm3-omni-2b": {
        "hf_repos": ["Santhoshsathish94/LFM3-Omni-2B-HG4-16R"],
        "env_var": "CLOVER_OMNI_HG4_DIR",
        "c_rel": "models/lfm3-1.7b/lfm3_hg4_engine.c",
        "so_name": "liblfm3_hg4_engine.so",
        "size_note": "0.83 GiB HG4-16R (Phone / Laptop / 1 GB VRAM)",
    },
    "qwen4-35b-a3b": {
        "hf_repos": ["Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP"],
        "env_var": "CLOVER_QWEN4_35B_HG4_DIR",
        "c_rel": "models/qwen4-35b-a3b/qwen4_35b_hg4_engine.c",
        "so_name": "libqwen4_35b_hg4_engine.so",
        "size_note": "17.88 GiB HG4-16R-OP + 9.84 GiB 0-VRAM mmap PLE (Qwen4-35B-A3B 1M ctx QSA + 32-slot clubbing; fits 1x 24 GB RTX 3090/4090)",
    },
    "nemotron-3-ultra-550b": {
        "hf_repos": ["nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"],
        "env_var": "CLOVER_NEMO_ULTRA_HG4_DIR",
        "c_rel": "models/nemotron-3.5-super-vl/nemotron_hg4_engine.c",
        "so_name": "libnemotron_hg4_engine.so",
        "size_note": "550B-A55B Hybrid Mamba-2 + LatentMoE + MTP (94.7 RULER @ 1M; ~210 GiB K31H HG4/HG2 — highest released open-weights Nemotron)",
    },
    "nemotron-3.5-super-vl": {
        "hf_repos": ["Santhoshsathish94/Nemotron-3.5-Super-VL-120B-HG4-16R-OP"],
        "env_var": "CLOVER_NEMO_HG4_DIR",
        "c_rel": "models/nemotron-3.5-super-vl/nemotron_hg4_engine.c",
        "so_name": "libnemotron_hg4_engine.so",
        "size_note": "60.2 GiB HG4-16R-OP (120B-A12B Multimodal VL + 2L-MTP; 128 GB RAM or 4x 24 GB RTX 3090/4090)",
    },
    "clover-35b-a3b": {
        "hf_repos": ["Santhoshsathish94/Clover-35B-A3B-HG4-16R-OP"],
        "env_var": "CLOVER35B_HG4_DIR",
        "c_rel": "models/clover-35b-a3b/clover35b_hg4_engine.c",
        "so_name": "libclover35b_hg4_engine.so",
        "size_note": "17.2 GiB HG4-16R-OP (legacy Clover-35B checkpoint)",
    },
    "kimi-k3": {
        "hf_repos": [
            "Santhoshsathish94/Kimi-K3.1-Pro-K31H-Hot-HG4-OP",
            "Santhoshsathish94/Kimi-K3.1-Pro-K31H-Cold-HG2-Part1",
            "Santhoshsathish94/Kimi-K3.1-Pro-K31H-Cold-HG2-Part2",
            "Santhoshsathish94/Kimi-K3.1-Pro-K31H-Cold-HG2-Part3",
        ],
        "env_var": "CLOVER_KIMI_HG4_DIR",
        "c_rel": "models/kimi-k3/kimi_k31_hg4_engine.c",
        "so_name": "libkimi_k31_hg4_engine.so",
        "size_note": "792 GB K31H (128 GB RAM + 1 TB NVMe, or 8x H200 / MI300X)",
    },
}

ALIASES = {
    "2b": "lfm3-omni-2b",
    "lfm3": "lfm3-omni-2b",
    "santhoshsathish94/lfm3-omni-2b-hg4-16r": "lfm3-omni-2b",
    "qwen4": "qwen4-35b-a3b",
    "qwen4-35b": "qwen4-35b-a3b",
    "qwen/qwen4-35b-a3b": "qwen4-35b-a3b",
    "santhoshsathish94/qwen4-35b-a3b-hg4-16r-op": "qwen4-35b-a3b",
    "35b": "qwen4-35b-a3b",
    "qwen3.6-35b-a3b": "qwen4-35b-a3b",
    "qwen3.5-35b-a3b": "qwen4-35b-a3b",
    "clover-35b": "clover-35b-a3b",
    "santhoshsathish94/clover-35b-a3b-hg4-16r-op": "clover-35b-a3b",
    "nemotron-ultra": "nemotron-3-ultra-550b",
    "nemotron-550b": "nemotron-3-ultra-550b",
    "120b": "nemotron-3.5-super-vl",
    "nemotron": "nemotron-3.5-super-vl",
    "nemotron-120b": "nemotron-3.5-super-vl",
    "santhoshsathish94/nemotron-3.5-super-vl-120b-hg4-16r-op": "nemotron-3.5-super-vl",
    "kimi": "kimi-k3",
    "kimi-k3.1-pro": "kimi-k3",
    "santhoshsathish94/kimi-k3.1-pro-k31h-hot-hg4-op": "kimi-k3",
}


def resolve_src_root() -> Path:
    here = Path(__file__).resolve().parent
    if (here.parent / "models" / "hg_cuda_hook.h").is_file():
        return here.parent
    for cand in [Path.cwd() / "clover-ai-system" / "src", Path("/app/clover-ai-system/src")]:
        if (cand / "models" / "hg_cuda_hook.h").is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate `clover-ai-system/src`. Run inside a clone of "
        "`https://github.com/santhoshsathish94/clover-framework.git`."
    )


def _nvcc_supports_blackwell() -> bool:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return False
    try:
        v_out = subprocess.check_output([nvcc, "--version"], text=True, timeout=5)
        m = __import__("re").search(r"release\s+(\d+)\.(\d+)", v_out)
        if m:
            maj, min_v = int(m.group(1)), int(m.group(2))
            return (maj > 12) or (maj == 12 and min_v >= 8)
    except Exception:
        pass
    return False


def detect_nvcc_arch_flags() -> list[str]:
    has_bw = _nvcc_supports_blackwell()
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                text=True,
                timeout=8,
            )
            caps = sorted({ln.strip().replace(".", "") for ln in out.splitlines() if ln.strip()})
            if caps:
                flags: list[str] = []
                added_ptx90 = False
                for c in caps:
                    if int(c) >= 100 and not has_bw:
                        # CUDA < 12.8 on Blackwell (B200 sm_100 / RTX PRO 6000 sm_120): emit compute_90 PTX for driver JIT!
                        if not added_ptx90:
                            flags.extend(["-gencode", "arch=compute_90,code=compute_90"])
                            added_ptx90 = True
                    else:
                        flags.extend(["-gencode", f"arch=compute_{c},code=sm_{c}"])
                return flags
        except Exception:
            pass
    # Universal multi-arch fatbin fallback (Ampere 3090/A100 + Ada 4090 + Hopper H100/H200 + PTX forward-compat for Blackwell!)
    base_flags = [
        "-gencode", "arch=compute_80,code=sm_80",
        "-gencode", "arch=compute_86,code=sm_86",
        "-gencode", "arch=compute_89,code=sm_89",
        "-gencode", "arch=compute_90,code=sm_90",
        "-gencode", "arch=compute_90,code=compute_90",
    ]
    if has_bw:
        base_flags.extend(["-gencode", "arch=compute_100,code=sm_100", "-gencode", "arch=compute_120,code=sm_120"])
    return base_flags


def ensure_compiled(
    src_root: Path,
    lib_dir: Path,
    models: list[str],
    gpus: str,
    force_rebuild: bool = False,
    include_universal: bool = True,
) -> None:
    lib_dir.mkdir(parents=True, exist_ok=True)
    so_ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    prebuilt_dir = Path(os.environ.get("CLOVER_PREBUILT_BIN", "/app/bin"))
    if not force_rebuild and prebuilt_dir.is_dir() and prebuilt_dir.resolve() != lib_dir.resolve():
        for pb in prebuilt_dir.glob(f"*{so_ext}"):
            dst = lib_dir / pb.name
            if not dst.is_file():
                shutil.copy2(pb, dst)

    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
    if not cc and sys.platform == "win32" and Path(r"C:\msys64\mingw64\bin\gcc.exe").is_file():
        cc = r"C:\msys64\mingw64\bin\gcc.exe"
        os.environ["PATH"] = rf"C:\msys64\mingw64\bin;{os.environ.get('PATH', '')}"

    for mid in models:
        spec = MODEL_REGISTRY[mid]
        c_src = src_root / str(spec["c_rel"])
        so_out = lib_dir / str(spec["so_name"]).replace(".so", so_ext)
        if force_rebuild or not so_out.is_file():
            if not cc:
                raise RuntimeError("C compiler (`gcc` or `clang`) not found.")
            cmd = [cc, "-O3", "-fopenmp", "-ffp-contract=off", "-shared"]
            if sys.platform != "win32":
                cmd.append("-fPIC")
            cmd.extend([str(c_src), "-o", str(so_out), "-lm"])
            if sys.platform != "win32":
                cmd.append("-ldl")
            print(f"[clover-hg] Compiling CPU SIMD engine `{so_out.name}` ...", flush=True)
            subprocess.check_call(cmd)

    univ_src = src_root / "models" / "universal" / "universal_hg4_engine.c"
    univ_out = lib_dir / f"libuniversal_hg4_engine{so_ext}"
    if include_universal and univ_src.is_file():
        if force_rebuild or not univ_out.is_file():
            if not cc:
                raise RuntimeError("C compiler (`gcc` or `clang`) not found.")
            cmd = [cc, "-O3", "-fopenmp", "-ffp-contract=off", "-shared"]
            if sys.platform != "win32":
                cmd.append("-fPIC")
            cmd.extend([str(univ_src), "-o", str(univ_out), "-lm"])
            if sys.platform != "win32":
                cmd.append("-ldl")
            print(f"[clover-hg] Compiling Universal C11 HG4/HG2 engine `{univ_out.name}` ...", flush=True)
            subprocess.check_call(cmd)

    nvcc = shutil.which("nvcc")
    hipcc = shutil.which("hipcc")
    cuda_so = lib_dir / "libhg_cuda_accel.so"
    cu_src = src_root / "tools" / "hg_cuda_accel.cu"
    if gpus not in ("none", "off", "cpu") and nvcc and cu_src.is_file():
        if force_rebuild or not cuda_so.is_file():
            arch_flags = detect_nvcc_arch_flags()
            cmd = [nvcc, "-O3", "--use_fast_math", "-Xcompiler", "-fPIC", "-shared", *arch_flags, str(cu_src), "-o", str(cuda_so)]
            print(f"[clover-hg] Compiling NVIDIA CUDA VRAM accelerator `{cuda_so.name}` ({' '.join(arch_flags)}) ...", flush=True)
            subprocess.check_call(cmd)
    elif gpus not in ("none", "off", "cpu") and hipcc and cu_src.is_file():
        if force_rebuild or not cuda_so.is_file():
            cmd = [hipcc, "-O3", "-fPIC", "-shared", "-x", "hip", str(cu_src), "-o", str(cuda_so)]
            print(f"[clover-hg] Compiling AMD ROCm/HIP VRAM accelerator `{cuda_so.name}` ...", flush=True)
            subprocess.check_call(cmd)
    elif gpus not in ("none", "off", "cpu") and cuda_so.is_file():
        print(f"[clover-hg] Using prebuilt GPU accelerator `{cuda_so}`.", flush=True)
    else:
        print("[clover-hg] Running in pure C11 CPU SIMD mode (`AVX-512 / AVX2 / ARM64 NEON`).", flush=True)


def ensure_weights(mid: str, cache_dir: Path, custom_dir: Path | None = None) -> Path:
    spec = MODEL_REGISTRY[mid]
    env_key = str(spec["env_var"])
    if custom_dir and (custom_dir / "meta.bin").is_file():
        return custom_dir
    env_existing = os.environ.get(env_key, "").strip()
    if env_existing and (Path(env_existing) / "meta.bin").is_file():
        return Path(env_existing)

    # Check standard k3 / container pre-mounted paths first
    default_dirs = {
        "lfm3-omni-2b": [Path("/opt/clover-k3/lfm3-omni-hg4"), Path("/models/lfm3-omni-2b")],
        "qwen4-35b-a3b": [
            Path("/workspace/models/qwen4-35b-a3b-hg4-16r-op"),
            Path("/opt/clover-k3/qwen4-35b-a3b-hg4-16r-op"),
            Path("/models/qwen4-35b-a3b"),
        ],
        "clover-35b-a3b": [Path("/opt/clover-k3/clover35b-full-hg4"), Path("/models/clover-35b-a3b")],
        "nemotron-3.5-super-vl": [Path("/opt/clover-k3/nemotron-full-hg4"), Path("/models/nemotron-3.5-super-vl")],
        "kimi-k3": [Path("/opt/clover-k3/kimi-k31-hg4"), Path("/models/kimi-k3")],
    }
    for d in default_dirs.get(mid, []):
        if (d / "meta.bin").is_file():
            return d

    target = custom_dir if custom_dir else (cache_dir / mid)
    if (target / "meta.bin").is_file():
        return target

    target.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install `huggingface_hub` (`pip install huggingface_hub tokenizers numpy`) to auto-download HG weights.") from exc

    for repo_id in spec["hf_repos"]:  # type: ignore[union-attr]
        print(f"[clover-hg] Downloading `{repo_id}` -> `{target}` ...", flush=True)
        snapshot_download(repo_id=repo_id, local_dir=str(target), max_workers=8)
    return target


def main() -> None:
    hf_endpoint_repo = "/repository" if (Path("/repository/config.json").is_file() or Path("/repository/meta.bin").is_file()) else ""
    default_model = (
        os.environ.get("MODEL_NAME")
        or os.environ.get("MODEL_ID")
        or os.environ.get("CLOVER_MODEL")
        or hf_endpoint_repo
        or "lfm3-omni-2b"
    ).strip()
    default_cache = os.environ.get("CLOVER_HG_CACHE") or (
        "/workspace/hg-cache" if Path("/workspace").is_dir() else str(Path.home() / ".cache" / "clover-hg")
    )
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--model",
        default=default_model,
        help="Any Hugging Face repo ID (`Qwen/Qwen3-8B`, `meta-llama/...`), Clover HG model (`lfm3-omni-2b`, `qwen3.6-35b-a3b`, `nemotron-3.5-super-vl`, `kimi-k3`), comma-separated list, 'console' (UI only), or 'all'",
    )
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional local path to an already-downloaded HG or safetensors model folder")
    ap.add_argument("--cache-dir", type=Path, default=Path(default_cache))
    ap.add_argument("--gpus", default=os.environ.get("CLOVER_CUDA_GPUS", "auto"), help="'auto' (all NVIDIA GPUs), '0,1,2,3', or 'none' for pure CPU")
    ap.add_argument("--host", default=os.environ.get("CLOVER_GATEWAY_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT") or os.environ.get("CLOVER_GATEWAY_PORT") or "8000"))
    ap.add_argument("--token-socket-port", type=int, default=int(os.environ.get("CLOVER_TOKEN_SOCKET_PORT", "0")), help="Optional binary TokenSocket port (tsock://)")
    ap.add_argument("--api-key", default=os.environ.get("CLOVER_GATEWAY_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("API_KEY") or "")
    ap.add_argument("--api-key-file", default=os.environ.get("CLOVER_GATEWAY_KEY_FILE") or "", help="Read API key from a 0600 file instead of exposing --api-key in ps/cmdline")
    ap.add_argument("--hg-bits", type=int, choices=(2, 4), default=int(os.environ.get("HG_BITS", "4")), help="HG quantization bits when porting raw HF models (default: 4)")
    ap.add_argument("--moe-cold-bits", type=int, choices=(2, 4), default=int(os.environ.get("HG_MOE_COLD_BITS", "4")), help="Cold expert bits for MoE K31H mode (2 or 4)")
    ap.add_argument("--console", action="store_true", default=(os.environ.get("CLOVER_POD_CONSOLE", "1") != "0"), help="Serve built-in Clover HG Console & Model Porter UI at GET /")
    ap.add_argument("--no-console", action="store_false", dest="console", help="Disable GET / Pod Web Console")
    ap.add_argument("--rebuild", action="store_true", help="Force recompiling C11 / CUDA shared libraries")
    ap.add_argument("--build-only", action="store_true", help="Compile shared libraries without starting HTTP server")
    ap.add_argument("--download-only", action="store_true", help="Download / port HG model weights and compile shared libraries without starting HTTP server")
    args = ap.parse_args()

    src_root = resolve_src_root()
    gw_dir = src_root / "tools" / "hg4-fusion-gateway"
    sys.path.insert(0, str(gw_dir))
    lib_dir = args.cache_dir / "bin"

    raw_spec = args.model.strip()
    is_console_only = raw_spec.lower() in ("console", "ui", "none", "")
    raw_items = (
        [] if is_console_only
        else (list(MODEL_REGISTRY.keys()) if raw_spec.lower() == "all" else [m.strip() for m in raw_spec.split(",") if m.strip()])
    )

    bespoke_models: list[str] = []
    universal_specs: list[str] = []
    for rm in raw_items:
        low = rm.lower()
        mid = ALIASES.get(low, low)
        if mid in MODEL_REGISTRY:
            if mid not in bespoke_models:
                bespoke_models.append(mid)
        else:
            if rm not in universal_specs:
                universal_specs.append(rm)

    ensure_compiled(src_root, lib_dir, bespoke_models, args.gpus, force_rebuild=args.rebuild, include_universal=True)

    os.environ["CLOVER_NATIVE_LIB_DIR"] = str(lib_dir)
    os.environ["CLOVER_CUDA_GPUS"] = args.gpus
    os.environ["CLOVER_HG_CACHE"] = str(args.cache_dir)
    os.environ["CLOVER_KIMI_PREFER_NATIVE"] = "1"
    os.environ.setdefault("CLOVER_SYSTEM_PREFIX_CACHE_ONLY", "1")
    if args.console:
        os.environ["CLOVER_POD_CONSOLE"] = "1"

    if args.build_only:
        print(f"[clover-hg] Build complete in `{lib_dir}` (bespoke={bespoke_models}, universal=libuniversal_hg4_engine)", flush=True)
        return

    gw_active_bespoke: list[str] = []
    for mid in bespoke_models:
        mdir = ensure_weights(mid, args.cache_dir, args.model_dir if (len(bespoke_models) == 1 and not universal_specs) else None)
        env_key = str(MODEL_REGISTRY[mid]["env_var"])
        os.environ[env_key] = str(mdir)
        if mid == "kimi-k3":
            os.environ["CLOVER_KIMI_COLD_DIR"] = str(mdir)
        gw_id = mid
        if gw_id not in gw_active_bespoke:
            gw_active_bespoke.append(gw_id)
        print(f"[clover-hg] Ready `{mid}` -> `{mdir}` ({MODEL_REGISTRY[mid]['size_note']})", flush=True)

    univ_env_map: dict[str, str] = {}
    if universal_specs:
        import hg_universal_backend as hub

        for uspec in universal_specs:
            src_arg = str(args.model_dir) if (args.model_dir and len(universal_specs) == 1 and not bespoke_models) else uspec
            print(f"[clover-hg] Preparing universal HG model `{uspec}` (Clover Native C11 + CUDA) ...", flush=True)
            hg_dir, meta = hub.ensure_any_model_hg(
                src_arg,
                args.cache_dir,
                bits=args.hg_bits,
                moe_cold_bits=args.moe_cold_bits,
                verify=True,
                cleanup_raw_download=bool(os.environ.get("RUNPOD_POD_ID") or os.environ.get("VAST_CONTAINERLABEL")),
            )
            univ_env_map[uspec] = str(hg_dir)
            print(f"[clover-hg] Ready universal HG model `{uspec}` -> `{hg_dir}` ({meta.get('status')})", flush=True)

    os.environ["CLOVER_ACTIVE_MODELS"] = ",".join(gw_active_bespoke) if gw_active_bespoke else "none"
    if univ_env_map:
        os.environ["CLOVER_UNIVERSAL_HG_MODELS"] = json.dumps(univ_env_map)

    if args.download_only:
        print(f"[clover-hg] Download/port + build complete in `{args.cache_dir}`", flush=True)
        return

    import gateway  # type: ignore[import-not-found]

    gw_argv = ["gateway.py", "--mode", "real", "--host", args.host, "--port", str(args.port)]
    if args.token_socket_port > 0:
        gw_argv.extend(["--token-socket-port", str(args.token_socket_port)])
    effective_api_key = str(args.api_key or "").strip()
    if not effective_api_key and args.api_key_file:
        kf = Path(args.api_key_file)
        if kf.is_file():
            effective_api_key = kf.read_text(encoding="utf-8").strip()
    if effective_api_key:
        gw_argv.extend(["--api-key", effective_api_key])
    served_list = bespoke_models + list(univ_env_map.keys())
    print(
        f"[clover-hg] Serving OpenAI API at http://{args.host}:{args.port}/v1 "
        f"& Pod Console at http://{args.host}:{args.port}/ (models: {served_list or ['console-interactive']})",
        flush=True,
    )
    gateway.main(gw_argv[1:])


if __name__ == "__main__":
    main()
