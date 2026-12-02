# Clover Runtime Context — GPU Roofline Saturation & Slot-Isolated Multi-User Token Clubbing (`2026-12-02`)

## 1. Intended Outcome (Human Direction)

1. **Maximize GPU Roofline Utilization (`100%-GPU-Resident C11 + CUDA/ROCm`, Zero `vLLM` / Zero `llama.cpp` / Zero `PyTorch`):**
   - Eliminate all per-layer CPU round-trips across **every** Clover engine (`Universal`, `Qwen3.6-35B-A3B`, `Nemotron-3.5-Super-120B`, and `Kimi K3.1 Pro 2.8T`), while keeping pure C11 CPU SIMD mode (`CLOVER_CUDA_GPUS=none`) 100% intact for phones, laptops, and CPU servers.
   - Add **CUDA Graph decode replay** (`1` launch instead of `595` launches/token) + **Wide Multi-Token / Tensor-Core Tiling (`T >= 16`)** so weights fetched from VRAM are amortized across all clubbed tokens simultaneously.
2. **True Slot-Isolated Multi-User Token Clubbing (Context-Window Independent!):**
   - Club tokens across **`B` completely independent user requests** (`[User_0_tokens | User_1_tokens | ... | User_{B-1}_tokens] -> [M_total, D]`) so every linear / MLP / MoE weight matrix is loaded **once** from VRAM regardless of individual context window limits.
   - **Strict Per-User Isolation Invariant:** Every user request `i` is assigned a dedicated `slot_id = i` with its own isolated KV-cache / recurrent state (`BDGDN` / `Mamba-2` / `KDA+MLA`) and position counter `pos[i]`. Tokens from `slot_a` **never** read or write state of `slot_b`, and `output_token[i]` is routed strictly back to User `i` (`batched_tokens[i] == solo_tokens[i]` verified by automated parity tests).
3. **Progressive 4-Rung Hardware Validation Ladder (Smallest & Cheapest First):**
   - **Rung 0 (`1× L40S` — Universal Engine `Qwen3-0.6B` / `Qwen3-8B`):** CUDA Graphs + Wide Multi-Token Tiling + `B`-Slot Multi-User Clubbing.
   - **Rung 1 (`1× L40S` — `Qwen3.6-35B-A3B`):** 100%-GPU-resident `BDGDN` (`30` layers) + `GQA` (`10` layers) + `MoE` + Multi-Slot Clubbing (`target: 58 -> 200–350+ tok/s` b=1, `1,000+ tok/s` clubbed).
   - **Rung 2 (`1× H100 80GB` — `Nemotron-3.5-Super-120B`):** 100%-GPU-resident `Mamba-2` SSM + `Latent MoE` + `GQA` + Multi-Slot Clubbing (`target: 24–33 -> 150–300+ tok/s` b=1, `800+ tok/s` clubbed).
   - **Rung 3 (`8× H200` — `Kimi K3.1 Pro 2.8T`):** `Expert-Parallel = 8` (`EP=8` across all 8 `H200`s simultaneously, zero idle GPUs) + GPU-resident `KDA` + `MLA` + Multi-Slot Clubbing (`target: 5.55 -> 80–200+ tok/s` b=1, `500+ tok/s` clubbed).

---

## 2. Verified Outcomes vs. Pending / Yet to Be Tested (`2026-12-02`)

### A. Completed & Live-Verified on Cloud GPUs (`Rungs 0, 1, and 2`)
- **Model-Independent `HG` Engine (`clover-ai-system/src/tools/hg.py`, `hg_cuda_hook.h`, `hg_cuda_accel.cu`):**
  - Parameterized strictly by runtime operator descriptors (`HG_SEQ_NONE/GQA/GDN/MAMBA2`, `HG_FFN_NONE/DENSE/MOE`) with zero hardcoded model dimensions, preserving 100% pure C11 CPU fallback (`CLOVER_CUDA_GPUS=none`) alongside 100%-GPU-resident CUDA/ROCm execution.
  - Added CUDA Graph decode replay (`595 -> 1` launch), `k_dev_hg_16r_wide32` (`T_TILE = 32` cutting HBM weight reads `8×` for `T >= 12`), 2-barrier warp-shuffle `d_fwht128_1block`, multi-SM `k_hg_moe_router_dots/topk`, and end-to-end HTTP `/v1/chat/completions` multi-slot batching (`ClusterBatchQueue` -> `FusionRouter.complete_multi_slot` -> `generate_batch`).
- **Rung 0 (`1× L40S` — `Qwen/Qwen3-0.6B`, [`modal_l40s_rung0_uhg_clubbing.json`](../../benchmarks/public-runs-20261126/modal_l40s_rung0_uhg_clubbing.json)):**
  - `351.26 tok/s` (`1` user, 47-step CUDA Graph scaling table; `313.17 tok/s` in initial short micro-loop) → `1,298.26 tok/s` (`4` users) → `3,818.17 tok/s` (`16` users scaling; `4,087.64 tok/s` 19-step isolation run) → **`8,420.37 tok/s` (`64` distinct users = `24.0×` over `b=1`)**.
  - **`21,460.63 tok/s` peak clubbed prefill** (`2,048` tokens across `32` slots in `95.43 ms`) and **`21,112.24 tok/s` sustained clubbed prefill** (`32,768` tokens across `512` slots in `1.55 s` with zero quadratic attention slowdown).
  - **`16/16` users (`320/320` tokens) exact per-user isolation** (`clubbed[u] == solo[u]`), `0.9960` mean weight/output cosine vs. `BF16` ([`modal_l40s_pr5_gate.json`](../../benchmarks/public-runs-20261126/modal_l40s_pr5_gate.json)).
- **Rung 1 (`1× L40S 48GB` — `Qwen3.5-35B-A3B`, [`modal_l40s_rung1_hg_35b.json`](../../benchmarks/public-runs-20261126/modal_l40s_rung1_hg_35b.json)):**
  - `20.67 GiB` VRAM (100% pure 4-bit `HG4`, `0%` 2-bit; `BF16` is `~70 GB` and OOMs `1× L40S`).
  - **`126.90 tok/s` `b=1`** (`2.19×` faster than PR #5 `57.98 tok/s`; `1` GPU beats `2× L40S BF16` `~85–110 tok/s` = `2.6×` higher tok/s/GPU), **`1,041.51 tok/s` (`32` users)**, **`2,117.21 tok/s` clubbed prefill**, and **`8/8` (`128/128` tokens) exact isolation**.
- **Rung 2 (`1× H100 80GB` — `Nemotron-3-Super-120B-A12B`, [`modal_h100_rung2_hg_120b.json`](../../benchmarks/public-runs-20261126/modal_h100_rung2_hg_120b.json)):**
  - `62.49 GiB` VRAM (`16.71 GiB` = `17,108 MiB` free; 100% pure 4-bit `HG4`, `0%` 2-bit; `BF16` is `240.8 GB` needing `4× A100-80GB`).
  - **`53.14 tok/s` `T=1`** (`2.21×` faster than PR #5 `24.08 tok/s`; **`2.71×` faster than NVIDIA's published `4× A100 BF16` `19.6 tok/s` using `1` GPU instead of `4` = `10.8×` higher single-stream tok/s per GPU!**), `111.34 ms` prefill, **`279.10 tok/s` (`16` users = `5.25×` over `HG` `b=1` on `1` GPU)**, and **`8/8` (`128/128` tokens) exact isolation**.

### B. Staged & Code-Complete, Pending Live Hardware Execution (`Rung 3 & Cross-Vendor ROCm`)
1. **Rung 3 — Full 93-Layer `2.8T Kimi K3.1 Pro` in 100% Pure 4-Bit `HG4-16R` (`1,356.8 GiB` Disk Weights, Zero 2-Bit) on `8× NVIDIA B200` (`1,432.5 GiB` Total VRAM):**
   - **Why Pure 4-Bit `HG4` Replaced `K31H` for Single-Node Blackwell:** Upstream `moonshotai/Kimi-K3.1-Pro` ships `4-bit MXFP4` experts (`1,277 GiB`) + `BF16` trunks (`116 GiB`). Single-node `8× H200` (`1,123.2 GiB` total VRAM) required `K31H` (`Top-42 HG4 + 854 Cold 2-bit HG2 = 752.6 GiB`, `0.9567` cosine, `5.55 tok/s` `T=1` / `3.97 tok/s` `0.72×` pre-GPU-KDA `5L-DSpark` in PR #5). By contrast, `8× B200` (`1,432.5 GiB` total VRAM) fits **100% pure 4-bit `HG4` (`n_hot = 896, n_cold = 0`, `1,356.8 GiB` disk weights, `0.9962` cosine)** with `~48–55 GiB` net free VRAM after runtime `KDA`/scratch allocations.
   - **Already Completed:** All `92/92` pure-4-bit `HG4` expert layers (`1,308.44 GiB`) are packed & preflight-verified (`preflight_pure_hg4_ok = true` on Modal Volume v2 `clover-hg-kimi-pure-hg4`); `hg_cuda_prepin_striped` (`EP=8` contiguous sharding + 8-thread parallel FUSE/PCIe loader), deterministic non-atomic `EP=8` reduction (`det_per_pair` for `n_pairs <= 8192`), `hg_cuda_try_router_topk`, `hg_cuda_try_kda_step_slotted` (chunked `<= 512` tokens, dedicated `slot 0` vs multi-user `slots 1..16`) + `hg_cuda_kda_rollback`, and `kimi_k31_multi_slot_step` (`16` slots) are compiled and passing local tests.
   - **Pending:** Live `B200:8` execution once Modal workspace billing threshold auto-clears.
2. **Cross-Vendor AMD Instinct `MI300X` ROCm (`1× MI300X 192 GB` → `8× MI300X 1,536 GB`):**
   - **Already Completed:** `hg_cuda_accel.cu` includes Wave64-safe 32-lane shuffles (`__shfl_xor(..., 32)`) and hardware `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`) under `hipcc`.
   - **Pending:** Live execution on AMD Developer Cloud (`1× MI300X` for `0.6B`/`35B`/`120B` → `8× MI300X` for `2.8T Kimi`).
3. **Corpus-Wide Teacher-Forced Quantization Parity Table (`HG4` vs. Official `BF16`):**
   - Explicitly separate **(i)** `100.000%` bit-identical guarantees within `HG` (`clubbed[u] == solo[u]` and greedy `speculative == T=1`) from **(ii)** quantization fidelity vs. upstream `16-bit BF16` (`~0.996` cosine / `~85–94%` step top-1 match); run full WikiText-2 / GSM8K / SciCode teacher-forced KL-divergence & top-1 agreement tables across `35B`, `120B`, and pure-`HG4` `2.8T`.
