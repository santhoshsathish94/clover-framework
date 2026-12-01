# Clover Runtime Context — Public HG Cloud Engine for RunPod & Vast.ai + Universal Model Porter (`2026-12-01`)

## 1. Intended Outcome (Human Direction)

Make Clover's **HG Engine** directly selectable on **RunPod** and **Vast.ai** GPUs (just like `vLLM`), with built-in support to:
1. Pick and run pre-converted Clover `HG4-16R-OP` / `K31H` models in 1 click or via `MODEL_NAME=...` env vars.
2. **Port any Hugging Face model** (`Llama`, `Qwen`, `Mistral`, `DeepSeek`, `Gemma`, fine-tunes, etc.) into `HG4-16R` (`4.125 bpw`) or `K31H` (`HG4` hot + `HG2` cold) directly on the user's rented GPU and execute it on Clover's **native Hadamard `LUT16` / `LUT4` CUDA kernel** (`libhg_cuda_accel.so`) so users experience genuine `4×` VRAM compression and memory-bandwidth speedups.
3. Follow **industry-standard Pod auth** (`RunPod` HTTPS proxy + `Vast.ai` `PORTAL_CONFIG` / `OPEN_BUTTON_TOKEN` + optional `OPENAI_API_KEY`) and **never store or push user-converted models into `Santhoshsathish94/*`** (`100%` BYO-GPU `/workspace` storage; optional export requires the user's own `HF_TOKEN` and non-`santhoshsathish94` repo).
4. Publish container workflows for **both GHCR (`ghcr.io/santhoshsathish94/clover-hg-engine`) and Docker Hub (`santhoshsathish94/clover-hg-engine`)**, plus `.runpod/hub.json` + RunPod/Vast template manifests and 1-click deploy guides on `cloverframework.com`.

---

## 2. Architecture & Key Technical Findings

- **Critical Gap Discovered Before Implementation:**
  - Previously, `clover_hg_serve.py` rejected any `--model` outside its 4 hardcoded `MODEL_REGISTRY` entries, and `specialist_hg_server.py`'s generic `load_hg4_causal_lm` either re-quantized unpacked weights into `bitsandbytes NF4` or unpacked `BF16` matrices per forward call — bypassing `libhg_cuda_accel.so`!
  - Meanwhile, `convert_to_hg.py` already emits the exact `[R/16, nb, 16]` FP16 scale + `[R/16, nb, 16, 16, 4]` lane-interleaved nibble layout consumed by `k_hg_accel_16r` in `hg_cuda_accel.cu`!
- **Solution — Zero-Copy Device-Pointer CUDA `HG4/HG2` Kernel + `UniversalHGCausalLMBackend`:**
  - Add `hg_cuda_device_linear_bf16` (and `f16`/`f32` entrypoints) to `hg_cuda_accel.cu`: accepts live PyTorch CUDA device pointers `(d_x, d_pre_diag, d_tiles, d_scales, d_bias, d_y)` on PyTorch's active `cudaStream_t`, runs shared-memory `FWHT-128(x * pre_diag)` + dynamic `int8` block quantization on GPU, and runs `k_hg_device_16r` (`__shfl_sync` `LUT16` + `__dp4a`) with **zero host-device copies and zero weight unpacking**.
  - Wrap any converted `hg_manifest.json` Hugging Face model in `hg_universal_backend.py` (`UniversalHGCausalLMBackend`), plugging directly into `gateway.py` (`FusionRouter`, `ClusterBatchQueue` `T=0` clubbing, `CloverMetricsLedger`, `tsock://`, and `/v1/chat/completions`).
  - When a user passes any Hugging Face repo ID (e.g. `MODEL_NAME=Qwen/Qwen3-8B` or via the `:8000/` Pod Web Console), `clover_hg_serve.py` auto-detects whether the repo already has `meta.bin` (bespoke C11+CUDA engine), `hg_manifest.json` (already converted `HG4-16R`), or raw `safetensors` (runs fast GPU `convert_to_hg.py` into `/workspace/hg-models/<slug>-hg4` with live SQNR/cosine verification, then serves immediately).

---

## 3. Cycle Log

- **Cycle 1 (Completed):** Created branch `feat/hg-cloud-engine-runpod-vast`, initialized Context ledger and 6-step Todo DAG.
- **Cycle 2 (Completed — 100% Clover Native Universal C11 + CUDA/ROCm Engine, Zero `llama.cpp` / Zero `vLLM` / Zero `PyTorch`):**
  - Built `clover-ai-system/src/models/universal/universal_hg4_engine.c` (`libuniversal_hg4_engine.{so,dll}`) with `x86_64 AVX2+FMA`, `ARM64 NEON` (`vqtbl1q_s8` 1-cycle register `LUT16`), and `Scalar` C11 kernels + `hg_cuda_hook.h` GPU offload (`0.99994` logit cosine parity vs exact `forward_hg_matmul` and `0.00e+00` KV-cache `truncate()` drift).
  - Extended `clover-ai-system/src/tools/hg_cuda_accel.cu` with `#ifdef __HIP_PLATFORM_AMD__` (`hipcc` AMD ROCm support alongside NVIDIA `nvcc`), `hg_cuda_device_linear`, and zero-PyTorch CUDA fast packer `hg_cuda_pack_matrix`.
  - Built `hg_universal_backend.py` + `clover_pod_console.py` (`GET /` Web Console, 1-click presets, Port Any HF Model, live `batch=1` + 4-way `T=0` clubbing benchmark, and BYO-HF export hard-blocking `Santhoshsathish94/*`).
- **Cycle 3 (Completed — Vendor-Neutral Cloud, Hugging Face & Site Verification):**
  - Added multi-stage `Dockerfile.hg-server` + `.github/workflows/publish-hg-engine.yml` (GHCR + Docker Hub), `.runpod/hub.json` + `tests.json` + `handler.py`, `cloud/runpod/`, `cloud/vastai/`, `cloud/hf-space/` (Free CPU Hugging Face Leaderboard & Playground Space), `cloud/eval_lm_harness.sh`, and vendor-neutral Universal HG Engine table on `site/hg-format/index.html` & `site/ai-system/index.html`.
  - All gates green: `44 / 44` `test_hg4_fusion_gateway.py` (`python -W error`), `convert_to_hg.py --self-test`, `29 / 29` `scripts/tests`, `0` broken links (`1,874` checked), `0` site errors (`8` pages), Playwright `overflow = 0`.

