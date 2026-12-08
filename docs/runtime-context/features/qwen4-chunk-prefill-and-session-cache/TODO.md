# Feature `TODO.md` — `qwen4-chunk-prefill-and-session-cache`

Governed by `Context -> Direction -> Execution -> Outcome -> Growth` (`Copilot Lead` × `4-GPU Qwen4 Engineers` × `Claude Opus 5.5 Final Reviewer`).

- [x] **1. Stage 1 (`Context`) & Stage 2 (`Direction`):**
  - [x] Trace `14,818`-token `45.7s` cold prefill & `48.3s` Turn-2 re-prefill root causes in `hg_cuda_accel.cu` and `backends.py`.
  - [x] Convene 3-way Pre-Code Architecture Debate (`Claude Opus 5.5` + `4-GPU Qwen4-35B` batch) & lock bit-exact kernel + prompt-end session snapshot design.
  - [ ] Capture `nsys` empirical kernel breakdown on `RTX 3090` (`151.237.25.16` GPU 3) across `14,818` tokens.
- [ ] **2. Worktree 1 (`wt-cuda-prefill-kernels` / `feat/cuda-grouped-moe-and-tiled-gqa`):**
  - [ ] Implement `k_hg_gqa_prefill_grouped_slotted` (`16×` KV reuse, `uint4` SMEM staging, causal NaN-safe skip, mixed-slot fallback, bit-exact parity).
  - [ ] Implement deterministic `k_moe_sort_pairs` + `k_moe_grouped_up` + `k_moe_grouped_down_det` (`B_E = 8` `HG4` `dp4a` expert reuse, padding-pair zeroing, bit-exact parity).
  - [ ] Implement VRAM-aware `hg_engine_gpu_save_session` / `hg_engine_gpu_restore_session` + `qwen4_hg4_save_session` / `qwen4_hg4_restore_session` (`D2D` if `>=256 MiB` free VRAM, `cudaHostAlloc` pinned RAM `0 B` VRAM fallback for GPU 2).
- [ ] **3. Worktree 2 (`wt-session-lcp-continuation` / `feat/qwen4-session-lcp-continuation`):**
  - [ ] Propagate authenticated `session_scope = f"{owner_id}:{x_clover_session_id}"` through `web_studio_server.py` -> `clover_lb_8790.py` -> `gateway.py` -> `fusion_router.py` -> `GenParams` -> `Qwen4Backend`.
  - [ ] Implement epoch-guarded prompt-end session snapshot continuation in `Qwen4Backend` while keeping stateless callers 100% `system_prefix_cache_only`.
- [ ] **4. Verification, Opus 5.5 Final QA Sign-Off & 4-GPU Live Deployment:**
  - [ ] Prove bit/greedy token parity (`T in {9, 16, 512, 14818}`, padding pairs, mixed slots) + `pytest` (`test_hg4_fusion_gateway.py`, `test_radical_simplicity_4_primitives.py`, new session-isolation & `<think>`-continuation tests).
  - [ ] Run **Claude Opus 5.5** Final QA Sign-Off and resolve every finding.
  - [ ] Merge PR to `main`, deploy `.so` + Python across all 4 GPUs on `151.237.25.16`, and capture full before/after `14,818`-token Turn-1 & Turn-2 telemetry.
