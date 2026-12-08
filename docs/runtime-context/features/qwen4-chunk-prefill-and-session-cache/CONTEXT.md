# Feature Context: `Qwen4-35B-A3B-HG4` Long-Context Chunk Prefill & Authenticated Session Continuation Cache

## 1. Problem Statement & Empirical Baseline (`151.237.25.16`, `4× RTX 3090`)

After shipping Clover's **Radical Simplicity 4 Primitives (`PR #66` & `PR #67`)**, raising `qwen4` tool-output budgets from `3,200` chars (`~80` lines) to `64,000` chars exposed two compounding bottlenecks on real `14,818`-token unchopped file-read agentic sessions:

1. **Cold Uncached Suffix Prefill (`Turn 1`, `14,818` tokens): `45.7 seconds` (`~324 tok/s`, quadratic scaling vs `5.26s` at `3,833` tokens):**
   - **GQA Prefill (`k_hg_gqa_attn_generic_slotted`, `hg_cuda_accel.cu:5325`):** Launches `dim3(Hq=16, T=512)` (`8,192` blocks/layer across `10` GQA layers) where every single `(h, t)` block independently streams all `seq_len` (`up to 14,818`) BF16 `K` & `V` rows via scalar `uint16_t` loads (`~18 TB` logical loads, 6 warp shuffles + 2 `expf` per `(query, pos)`), ignoring `8:1` GQA sharing (`Hq=16, Hkv=2`) and query-token tiling.
   - **MoE Pair GEMVs (`k_moe_pairs_up` & `k_moe_pairs_down_det`, `hg_cuda_accel.cu:290, 5664`):** Launches `dim3(rg, n_pairs=4096)` for `M=1` single-token pairs in arbitrary router order,thrashing L2 and hauling `1.5 MiB` `HG4` expert weights from DRAM up to `16×` per `T=512` chunk (`7.1 TB` across `14,818` tokens).
2. **Multi-Turn Continuation Re-Prefill (`Turn 2+`, `14,818`+ tokens): `48.3 seconds` (`cached_tokens = 0` beyond `sys_len`):**
   - `Qwen4Backend` sets `system_prefix_cache_only = True` to prevent cross-tenant prompt leakage on stateless HTTP requests (`test_system_prefix_snapshot_never_caches_user_prompts`).
   - Naive post-generation LCP fails on `Qwen4` because Turn 1 generates `<think>...</think>answer` (plus unsampled `<|im_end|>`, stop-string cuts, or rolled-back MTP drafts), whereas Turn 2's `Qwen4ChatEncoder.render_tokens` strips prior assistant `<think>` blocks from history.

---

## 2. 3-Role Team Architecture Decision (`Copilot Lead` × `4-GPU Qwen4 Core Engineers` × `Claude Opus 5.5 Final Reviewer`)

### Track 1 (`wt-cuda-prefill-kernels` / `feat/cuda-grouped-moe-and-tiled-gqa`)
1. **Bit-Exact `16×` KV-Reuse Grouped GQA Prefill (`k_hg_gqa_prefill_grouped_slotted`):**
   - Fixed CUDA-Graph-safe grid `dim3(Hkv, ceil(T / 2))` with `256` threads (`8` warps = `2` query tokens × `4` position partitions `pos ≡ warp_id (mod 4)`).
   - Each warp holds all `G = Hq / Hkv = 8` query heads in registers (`q[8][8]`, `o[8][8]`, `m[8]`, `l[8]`), staging `K` & `V` tiles (`16` positions × `256` BF16 = `8 KB` K + `8 KB` V = `16 KB` SMEM) via `128`-bit `uint4` loads when both tokens share the same `slot_i` (with automatic per-token fallback for mixed-slot batches).
   - Strict per-token causal skip (`pos < seq_len_t`, never `0 * stale_bf16` which could propagate `NaN` from stale KV rows!) and exact preservation of the 4-warp reduction tree, `has_gate` sigmoid, and `bf16_round` → **bit-identical output to `k_hg_gqa_attn_generic_slotted` with `16×` fewer KV loads**.
2. **Deterministic Counting-Sorted & Expert-Grouped `HG4` MoE Prefill (`k_moe_sort_pairs` + `k_moe_grouped_up` + `k_moe_grouped_down_det`):**
   - Device-side single-block stable counting sort (`256` experts) partitions active pairs (`pair_w[p] != 0`, zeroing padding pairs `k_lim < top_k` deterministically) into expert-homogeneous tiles of up to `B_E = 8` pairs.
   - Each warp loads `wb32` (`uint32_t pk`) and `ws` **once** and accumulates integer `d_dp4a` across all `1..8` staged `X_q8` rows in SMEM (`int acc[8]`), preserving exact `b = warp_id; b += 4` scale accumulation, `sm[pair][0..3]` sum order, `bf16` rounding, and writeback to original `p = sorted_idx[...]` so `k_moe_pairs_rot_quant` and `k_uhg_moe_reduce_det` remain **bit-identical**!
3. **VRAM-Safe Prompt-End Session State Snapshot (`hg_engine_gpu_save_session` / `hg_engine_gpu_restore_session`):**
   - Saves/restores the `~66.5 MiB` recurrent state (`d_rec_state`, `d_conv_hist`, `d_ple_conv_hist`, `d_qsa_tail`, `mtp`, `slot_hist`) into GPU VRAM when `free_vram >= 256 MiB` (`0.09 ms` D2D on GPUs 0, 1, 3) and transparently falls back to pinned host memory (`cudaHostAlloc`, `0 B` GPU VRAM, `~6 ms` PCIe on GPU 2 where `vision_encoder.hg8` leaves `178 MiB` free VRAM!).
   - Relies on `slot 0` KV immutability below `sess_snap_len` guarded by a strict monotonic `_slot0_mutation_epoch` (invalidated on any intervening request, multi-slot batch, `reset()`, or `mm_pack` M-RoPE turn).

### Track 2 (`wt-session-lcp-continuation` / `feat/qwen4-session-lcp-continuation`)
1. **Owner-Scoped Prompt-End Session Continuation (`backends.py`, `gateway.py`, `fusion_router.py`, `clover_lb_8790.py`, `web_studio_server.py`):**
   - Stateless callers (empty `session_scope`) NEVER save or read session snapshots — `system_prefix_cache_only` (`restore_prefix(sys_len)`) stays 100% enforced (`test_system_prefix_snapshot_never_caches_user_prompts`).
   - Authenticated callers supply `X-Clover-Session` + owner scope (`owner_id:session_id`). At the end of Turn $k$'s prompt prefill (`len(prompt_ids)`), `Qwen4Backend` snapshots recurrent state (`sess_snap_ids = tuple(ids)`, `sess_snap_scope`, `sess_snap_epoch`).
   - On Turn $k+1$ with matching `sess_snap_scope`, intact `_slot0_mutation_epoch`, non-multimodal text turn, and `ids[:len(sess_snap_ids)] == sess_snap_ids`, `Qwen4Backend` restores `sess_snap` (`<6 ms`) and feeds **only** `ids[len(sess_snap_ids):]` (the clean `<think>`-stripped Turn-$k$ assistant reply + `<|im_end|>` + Turn-$(k+1)$ user delta), then advances `sess_snap` to the end of Turn $(k+1)$'s prompt!
   - Completely immune to `<think>...</think>` stripping, unsampled `<|im_end|>`, stop-string truncation, MTP rollback, and retokenization drift.
