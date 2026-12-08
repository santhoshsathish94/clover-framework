# Feature `TODO.md` — `qwen4-chunk-prefill-and-session-cache`

Governed by `Context -> Direction -> Execution -> Outcome -> Growth` (`Copilot Lead` × `4-GPU Qwen4 Engineers` × `Claude Opus 5.5 Final Reviewer`).

- [x] **1. Stage 1 (`Context`) & Stage 2 (`Direction`):**
  - [x] Trace `14,818`-token `45.7s` cold prefill & `48.3s` Turn-2 re-prefill root causes in `hg_cuda_accel.cu` and `backends.py`.
  - [x] Convene 3-way Pre-Code Architecture Debate (`Claude Opus 5.5` + `4-GPU Qwen4-35B` batch) & lock bit-exact kernel + prompt-end session snapshot design.
  - [x] Capture `nsys` empirical kernel breakdown on `RTX 3090` (`151.237.25.16` GPU 3) across `14,818` tokens (`20.15s` GQA + `8.50s` MoE = `87.1%` of GPU time).
- [x] **2. Worktree 1 (`wt-cuda-prefill-kernels` / `feat/cuda-grouped-moe-and-tiled-gqa`):**
  - [x] Implement `k_hg_gqa_prefill_grouped_slotted` (`16×` KV reuse, `16`-byte-aligned `uint4` SMEM staging, causal NaN-safe skip, mixed-slot fallback, `0 / 248,320` ULP bit-exact parity).
  - [x] Implement deterministic 8-warp `k_moe_build_buckets_4` + `k_moe_grouped_up_4` + `k_moe_grouped_down_det_4` (`B_E = 4`, `1 KB` SMEM -> 100% SM occupancy, `0 / 248,320` ULP parity).
  - [x] Implement VRAM-aware `hg_engine_gpu_save_session` / `hg_engine_gpu_restore_session` + `qwen4_hg4_save_session` / `qwen4_hg4_restore_session` (`D2D` `0.45 ms` restore if `>=256 MiB` free VRAM, `cudaHostAlloc` pinned RAM `0 B` VRAM fallback for GPU 2, `restore_prefix` QSA dirty invalidation, `multi_slot_dirty`-independent `sess_kv_dirty` tracking).
- [x] **3. Worktree 2 (`wt-session-lcp-continuation` / `feat/qwen4-session-lcp-continuation`):**
  - [x] Propagate authenticated SHA-256 `session_scope` (`auth + owner_id + session_id`) through `web_studio_server.py` -> `coordinator_brain.py` -> `clover_lb_8790.py` -> `gateway.py` -> `fusion_router.py` -> `GenParams` -> `Qwen4Backend` (stripping untrusted `_clover_session_scope` across HTTP, batch, and MCP `tasks/create`).
  - [x] Implement prompt-end session snapshot continuation in `Qwen4Backend` while keeping stateless callers 100% `system_prefix_cache_only`.
- [x] **4. Verification, Opus 5.5 Final QA Sign-Off & 4-GPU Live Deployment:**
  - [x] Prove `0 / 248,320` ULP bit parity (`T in {9, 16, 512, 14818}`) + GPU `Finding1`/`Finding2` silicon assertions + `pytest` (`56/56` passing).
  - [x] Complete **Claude Opus 5.5** Round-2 Final QA Sign-Off (`SIGN-OFF APPROVED`).
  - [x] Merge to `main`, deploy `.so` + Python across all 4 GPUs on `151.237.25.16`, and capture full before/after `14,818`-token Turn-1 & Turn-2 telemetry.
