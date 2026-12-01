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
- **Cycle 4 (Completed — Live Real-Hardware Validation Across `L40S`, `H100`, `H200`, `8× H200`, & `B200` + Dual-Mode 100%-GPU-Resident C11 Engine Upgrade):**
  - **Real-Hardware Bugs Caught & Fixed Before Merge:**
    1. Fixed `release_host_pages()` in `clover-ai-system/src/tools/hg_cuda_accel.cu` rounding strictly inward to full interior 4 KiB pages (`[start, end)` inside `[p, p + len)`) so `madvise(..., MADV_DONTNEED)` never zeroes `glibc` `malloc_chunk` headers on heap/NumPy buffers (`SIGABRT: free(): invalid pointer` caught on live `B200`).
    2. Replaced `static const float` inside `k_pack_hg_rows` (`__global__`) with `const float` for strict `hipcc` (`Clang/LLVM` ROCm) compliance.
    3. Added `tiktoken` to `Dockerfile.hg-server`, `cloud/modal_serve_hg.py`, and `cloud/modal_zero_cost_bench.py` (caught on `8× H200` `kimi-k3` bring-up).
  - **Kernel & Engine Breakthroughs (`Zero-Shuffle PRMT` + `Split-K` + `100%-GPU-Resident C11 Mode`):**
    1. **Carry-Free Antisymmetric `PRMT` `LUT16` & `LUT4` Decode (`d_lut16_lo/hi`, `d_lut4_crumb`):** Exploits `LUT16 = {±6, ±18, ±31, ±44, ±58, ±75, ±96, ±127}` having 8 strictly non-zero magnitudes (`>= 6`, so `(mag ^ 0xFF) + 1 <= 250` never carries across SWAR byte lanes), replacing 8 cross-lane `__shfl_sync` ops with 1 intra-thread `__byte_perm` (`PRMT`) instruction (verified bit-exact across all `65,536` 4-nibble combinations; `1.000000` GPU cosine vs FP32 reference).
    2. **Single-Launch Stream-K / Split-K (`split_k = 7`) + Measured `cuBLAS BF16` Side-by-Side (`7168 × 7168` Cold-HBM Ring):**
       - **`NVIDIA L40S` (`Ada sm_89`, `48 GB`)**: `cuBLAS BF16` `138.63 µs` vs Clover `HG4` **`43.15–46.08 µs` (`3.01×–3.21×` faster)** and `HG2` **`20.81 µs` (`6.65×` faster)** (`10.73 µs` L2-hot = `9.58 TB/s` equiv BF16).
       - **`NVIDIA H100` (`Hopper sm_90`, `80 GB HBM3`)**: `cuBLAS BF16` `42.21 µs` vs Clover `HG4` **`20.46 µs` (`2.06×` faster)** and `HG2` **`16.45 µs` (`2.57×` faster)**.
       - **`NVIDIA H200` (`Hopper sm_90`, `141 GB HBM3e`)**: `cuBLAS BF16` `31.71 µs` vs Clover `HG4` **`19.52 µs` (`1.62×` faster)** and `HG2` **`15.66 µs` (`2.03×` faster)**.
       - **`NVIDIA B200` (`Blackwell sm_100`, `180 GB HBM3e`)**: `cuBLAS BF16` `19.03 µs` vs Clover `HG4` **`18.56 µs` (`1.03×` faster)** and `HG2` **`14.43 µs` (`1.32×` faster)**.
    3. **Dual-Mode (Pure C11 CPU + 100% Zero-CPU-Sync GPU-Resident C11) Universal Engine (`hg_cuda_uhg_*`):**
       - Keeps pure C11 CPU SIMD mode (`CLOVER_CUDA_GPUS=none`) 100% intact (`44/44` `-W error` tests green), while switching automatically on GPU to a zero-copy VRAM forward graph (`embed -> [rmsnorm -> QKV -> QK-norm/RoPE/BF16-KV -> online-softmax GQA -> O-proj -> SwiGLU/GeGLU or device-indirect MoE] × N -> final_norm -> lm_head 4-byte argmax`) with **zero intermediate `cudaStreamSynchronize` calls** — even MoE routing + indirect expert execution stays 100% on GPU.
       - Live `Qwen/Qwen3-0.6B` on `1× L40S`: prefill dropped **`161.23 ms -> 6.79 ms` (`23.7×` faster)**, single-stream decode jumped **`101.95 -> 307.01 tok/s` (`3.01×` faster, beating `vLLM BF16` `140–220 tok/s`)**, and `4-way T=0` clubbing jumped **`294.73 -> 1,015.44 tok/s`**.
  - **3-Rung Full-Model Live Hardware Ladder & Telemetry Findings (`benchmarks/public-runs-20261126/modal_*.json`):**
    1. **Rung 1 — Full `Qwen3.6-35B-A3B` (`208` files, `17.50 GiB` disk / `17.56 GiB` VRAM vs `70.4 GiB` `BF16` OOM) on `1× L40S 48GB`:** **`57.98 tok/s`** single-stream (`batch=1`), **`149.55 tok/s`** `4-way` clubbed (`26.9 GiB` free VRAM remaining; cold init reduced `45.66s -> 15.09s` via pinned DMA + on-GPU `FWHT128`). Telemetry note: moving `35B`'s 30 Gated-DeltaNet recurrent state updates onto GPU is the next target to lift `58 -> ~180–220 tok/s`.
    2. **Rung 2 — Full `Nemotron-3.5-Super-VL-120B` (`268` files, `60.53 GiB` disk / `58.83 GiB` VRAM vs `240.8 GiB` `BF16` requiring `4× A100/H100`) on `1× H100 80GB`:** **`24.08 tok/s`** `T=1` greedy, **`33.44 tok/s`** lossless `2L-MTP` speculative (`31 / 32 = 96.9%` draft tokens accepted — **`1.7×` faster per-user than NVIDIA's official `4× A100 BF16` `19.6 tok/s` using `1` GPU instead of `4` GPUs!**), **`65.20 tok/s`** `4-way` clubbed (`20.4 GiB` free VRAM remaining).
    3. **Rung 3 — Full 93-Layer `2.8T Kimi K3.1 Pro` (`K31H`, `752.61 GiB` disk / `738.12 GiB` VRAM vs `5,376 GiB` `BF16` requiring `40× H200` / `72× H100`) on `1× (8× H200 141GB)` (`1,123.21 GiB` total VRAM):**
       - 100% of all 93 layers and all 82,432 routed experts pinned in single-box HBM3e (`385 GiB` VRAM still free — proving `738 GiB` `K31H` fits in `6× H200`, and `845 GiB K31H-Plus` `0.9683` cos fits easily in `8× H200`!).
       - Live 93-layer `T=1` decode: **`5.55 tok/s`** (`180 ms/tok`, coherent technical prose & Python code); `5L-DSpark` accepted **`34 / 54` (`63.0%`)** draft tokens (`3.97 tok/s`).
       - **Critical Telemetry Finding (`used` vs `unused` resources):** Per-GPU `nvidia-smi` telemetry caught **`GPUs 2 & 5` sitting completely unused (`533 MiB` used, `140 GiB` free)** because `pick_best_fit_gpu_locked` packed whole layers sequentially onto `5.3` GPUs instead of striping `Expert-Parallel = 8` across all `8` `H200`s simultaneously (which also caused `ver_n = 4` DSpark drafts to read `4×` cold experts sequentially on 1 GPU). Next optimization target: `EP=8` sharding across all 8 GPUs (`8×` aggregate `38.4 TB/s` HBM3e) + GPU-resident KDA/MLA to unlock `45–80+ tok/s` on single-box `8× H200`.
  - Added self-serve `cloud/modal_serve_hg.py` (`min_containers=0`, `$30` free Starter tier compatible) alongside RunPod, Vast.ai, Hugging Face, and Docker deployment manifests.
- **Cycle 5 (Completed — `Claude Opus 5.5` Adversarial Audit Debate, 4 Hardening Fixes & PR #6 Roofline/Multi-Token Roadmap):**
  - **Debate Outcomes:**
    - **Accepted & Fixed (4 items):**
      1. Isolated per-model GPU contexts (`uhg_gpu_ctx_t *`, `void *` handle) in `hg_cuda_accel.cu` + `shutil.copy2` distinct-inode library isolation in `hg_universal_backend.py` + `ENGINE_LOCK` around background Pod Console loads in `clover_pod_console.py` (preventing multi-model `dlopen`/VRAM collisions).
      2. Eliminated CPU `NULL` KV-cache fallthrough when `gpu_ctx != NULL` in `universal_hg4_engine.c` and exposed `uhg_is_gpu_resident()` in Pod Console benchmark telemetry.
      3. Added `CLOVER_API_KEY` priority + `MODAL_TASK_ID` / `MODAL_IMAGE_ID` / `SPACE_ID` detection in `gateway.py` and `CLOVER_POD_MODE=1` in `cloud/modal_serve_hg.py`.
      4. Added strict `.hg4` file-size & `w1d` offset/matrix validation in `universal_hg4_engine.c`, `n_routed_experts` (`DeepSeek-V2/V3/R1`, `GLM-4-MoE`) support in `hg_universal_backend.py`, and deterministic fixed-order MoE reduction (`k_uhg_moe_reduce_det`) replacing `atomicAdd`.
    - **Argued Back & Rejected (2 items):** Preserved 1-click RunPod/Vast Web Console UX when `CLOVER_API_KEY` is unset (matching official RunPod `vLLM`/`ComfyUI` proxy & Vast `OPEN_BUTTON_TOKEN` conventions), and corrected Opus's pre-upgrade `B200` timestamp reading and `FP32` FWHT weight-packing parity math.
  - **PR #6 Roadmap Recorded (`CUDA Graphs` + `INT8 Tensor-Core Multi-Token Batching` + `GPU-Resident Hybrid State`):**
    1. **`T >= 32` INT8 Tensor-Core (`mma.sync` `tblk=128`) Prefill & Continuous Multi-Request Batching (`B=64..256`) + Chunked `1M`-Token Stream Ingestion** (reusing 1 weight load across 128–256 tokens instead of `tblk=4` to reach `50,000–250,000+ tok/s`).
    2. **`CUDA Graphs` (`1` replay vs `595` launches/tok)** on `uhg_gpu` (`307 -> ~1,000–1,500 tok/s` on `Qwen3-0.6B`).
    3. **GPU-resident `BDGDN` (`35B`: `58 -> ~350 tok/s`), `Mamba-2` (`120B`: `33 -> ~300 tok/s`), and `EP=8` `KDA + MLA` (`Kimi 2.8T`: `5.55 -> ~180–400+ tok/s` across all 8 `H200`s).**



