# Clover AI System v4 — Frontier Model Upgrade, Video/Omni & Singing Context

**Branch:** `feat/clover-v4-frontier-models` (strictly isolated — **DO NOT** merge to `main` and **DO NOT** deploy to live tester host `103.204.174.178:40915` or `clover-studio-live.service` on `k3`).

## 1. Context (What We Learned & Verified)
- **Live Tester Protection:** `103.204.174.178:40915` (`4× RTX 4090`) and `k3` (`clover-studio-live.service` serving `https://api.cloverframework.com/`) are actively serving external beta testers (`5` tester workspaces, `0` errors). All v4 work runs in `feat/clover-v4-frontier-models` + isolated staging only.
- **Day-0 `Qwen/Qwen4-35B-A3B` (`Apache-2.0`, released Dec 4, 2026):**
  - Architecture: `Qwen4MoeForConditionalGeneration` (`model_type="qwen4_moe"`), `40` layers = `10 × (3 × GatedDeltaNet-MoE + 1 × QwenSparseAttention-MoE)`.
  - `35B` main weights (`3B–3.8B` active, `256` experts, `8` routed + `1` shared, `moe_intermediate_size=512`), `hc_count=4` (`hc_lowrank=256` gated hyper-connections), **`20.5B` Per-Layer N-gram Embedding (`PLE` at `ple_layer_ids=[2]`, `10M` vocab × `2048` dim — O(1) lookup, `mmap`/CPU-pinned with `0 GB` GPU VRAM!)**, `1`-layer `MTP` (`+22%+` tok/s), `1,048,576` native context (`indexer_budget=2048` sparse tokens, `2` KV heads), native **Text + Image + 2 FPS Video** (`27`-layer ViT), and `reasoning_effort` (`off`, `low`, `high`, `xhigh`).
- **Real `HG4` Physics (`Opus 5.5` Verification):**
  - Real `HG4` (`4-bit` + group scales) = `~4.5 bpw` (`~3.55×` smaller than `BF16`, `~0.5625 B/param`; `~5.5×` with `K31H` `HG2` cold experts).
  - Bandwidth-bound LLMs speed up `~3.5×` under `HG4`; compute-bound Video/Image DiTs save `~3.55×` VRAM under `HG4`/`FP8` and require **4-step distillation (`LightX2V` / `klein-4B`)** for fast wall-clock generation.
- **Current Weaknesses & License Traps Identified:**
  1. `damo-vilab/text-to-video-ms-1.7b`: 2023 UNet (`256×256`, silent, non-commercial).
  2. `stabilityai/sdxl-turbo`: 2023 image model (non-commercial).
  3. `:8796` `Qwen2.5-Coder-7B-Instruct` in `BF16`: consumes `15.2 GB` on GPU 3 for rare fallback diff merges.
  4. `Qwen2.5-VL-7B` in `BF16`: consumes `16.4 GB` on GPU 2 with static 1 FPS JPEGs instead of full-duplex audio+video Omni.
  5. `Kokoro-82M` alone: ultra-fast (`<60ms`) read-speech TTS, but clamped $F_0$ prosody cannot sing chromatic melodies or do rich emotional/pitch inflection.

## 2. Direction (7 Hard Promotion Gates `G1–G7` & Target v4 Stack)
Every candidate model is gated by deterministic `CanaryRatchet` + `ModelPromotionGates` (`G1` win-rate $\ge +5\text{ pp}$, `G2` tool reliability $\ge 99.5\%$, `G3` TTFT $\le 600\text{ ms}$ & $\ge 110\text{ tok/s}$ fast brain, `G4` KV budget at 10 concurrent users, `G5` commercial SPDX license `Apache-2.0`/`MIT`/`CC-BY-4.0`, `G6` `HG4` drop $\le 1\text{ pp}$ / VBench drop $\le 2\%$, `G7` $\Delta\text{Quality}/\Delta\text{GPU-sec} > 0$):
- **Brain + Vision/Video (`GPU 0 & 1`):** `Qwen/Qwen4-35B-A3B` (`HG4` + CPU-pinned `PLE` + `MTP`, `Apache-2.0`) + optional `Qwen/Qwen3.8-27B` (`HG4`, `Apache-2.0`) SWE Escalation/Critic (or `Qwen3.8-Flash-Next` `180B` on Tier-2 2-node).
- **Video + Native Audio (`GPU 3` FIFO Lease):** `Wan-AI/Wan2.2-TI2V-5B` / `Wan2.2-T2V-A14B` + `LightX2V` 4-step (`Apache-2.0`, `720p 24fps`) + `Lightricks/LTX-2.5` (`22B` `HG4`/`FP8`, synchronized dialogue/SFX/ambient audio + video). Drop `:8796` BF16 sidecar (`+15.2 GB` freed).
- **Image (`GPU 3`):** `black-forest-labs/FLUX.2-klein-4B` (`Apache-2.0`, 4-step `1024×1024` in `~2.5s`).
- **Live Duplex Omni (`GPU 2`):** `openbmb/MiniCPM-o-4_5` (`9B` `HG4` `~5.1 GB`, `Apache-2.0` full-duplex Omni-Flow) for Tier 1; `Qwen/Qwen3-Omni-30B-A3B` / `Qwen3.5-Omni` (`Apache-2.0`) for Tier 2.
- **Pitch Voice + Singing (`GPU 2`):** Keep `Kokoro-82M` (`<60ms` fast speech) + add `Qwen/Qwen3-TTS-12Hz-1.7B` (`101ms` expressive pitch/emotion/cloning) + **`ACE-Step/ACE-Step-1.5` (`MIT`, `2.5s` full vocal song, `SongEval 8.09 > Suno v5`) + `Plachtaa/seed-vc` (`MIT`, zero-shot $F_0$-preserving singing timbre transfer into Clover's voice)**.

## 3. Execution Plan & Active Todo Ledger (Clover Cycle)
- [x] `v4-1-context-and-gates`: Context file + 7-Gate `ModelPromotionEvaluator` & FIFO `GpuMediaLeaseManager`.
- [x] `v4-3-singing-and-pitch-tts`: `workspace_generate_song` (`ACE-Step 1.5`) + inline `🎵` `<audio>` player cards in `web_studio_ui.html`.
- [x] `v4-4-video-and-image-dit`: `Wan 2.2 TI2V-5B` (`720p@24fps`) + `FLUX.2-klein-4B` (`1024×1024` 4-step) in `host_provisioner.py`, retiring `:8796` BF16 Coder-7B.
- [x] `v4-6-unit-and-cpu-verify`: `77/77` unit & UI verification tests passing on `feat/clover-v4-frontier-models`.
- [x] `hg-qwen4-1-pack-and-upload-hf`: Packed & uploaded **`Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP`** (`ff175dbd`, `17.88 GiB` GPU + `9.84 GiB` `0-VRAM` `mmap` `PLE`, `topk_jaccard = 1.0000`, `lm_head` cos `0.998022`).
- [x] `hg-qwen4-2-native-c11-cuda-engine` & `hg-qwen4-3-verify-live-parity`: Built & verified `libqwen4_35b_hg4_engine.so` + `libhg_cuda_accel.so` on RTX 3090 (`4.30s` init, `19*23 = 437`, **`65.03 tok/s` solo / `246.94 tok/s` 8-slot clubbed** on 1× RTX 3090).
- [x] `upgrade-nemotron4-hg4`: Verified Dec 1, 2026 `Nemotron 4` announcement (`Super/Ultra/Lightning` coming early 2027; `Nemotron-4-340B` on HF is June 2024 legacy). Verified from NVIDIA's own tables that **`Nemotron 3.5 Super VL (120B)` beats `Nemotron 3 Ultra (550B)`** on GPQA (`89.5` vs `87.0`), Terminal-Bench (`60.7` vs `54.8`), SWE-bench Pro (`51.8` vs `49.7`), DeepSWE (`24.7` vs `3.0`), and has vision; and `Bolt-E4B` (`4B` active, text-only, `Tau2 55.1` vs `75.1`) adds nothing over `Qwen4-35B-A3B` (`3.8B` active) or `LFM3-Omni-2B` (`0.83 GiB`). Kept `Nemotron 3.5 Super VL` (`60.2 GiB` `HG4-16R-OP`).
- [x] `media-hg-0-tc-gemm-fa2`: Phase 0 in `libhg_cuda_accel.so` — `k_dev_hg_16r_imma64` (`mma.sync.aligned.m16n8k32.s8` INT8 Tensor Core GEMM hitting **`108.3 TOPS` sustained** on RTX 3090 + `977.0 tok/s` Qwen4 prefill), `k_hg_sage_fa2_imma64` (`49.3 TFLOPS` Sage-HG Non-Causal FA2 with K-mean shift invariance), `k_hg_adaln_mod_f32`, and `k_hg_groupnorm_silu_f32` (`0` register spills across all kernels).
- [x] `media-hg-1-kokoro-stt`: Verified Zero-PyTorch CPU `Kokoro-82M` (`kokoro-v1.0.onnx`) + `Moonshine-Base-EN-INT8` (`327 ms` for `5.72s` audio = `17.5×` RT, `0 B` GPU VRAM, `torch_loaded=False`).
- [x] `media-hg-2-flux2-klein`: Built 100% Zero-PyTorch C11+CUDA `libhg_media_engine.so` (`hg_media_engine.cu` + `convert_flux2_klein_hg.py`) for `FLUX.2-klein-4B-HG` (`5.76 GiB` disk / `6.21 GiB` VRAM vs `17.32 GiB` PyTorch BF16 = **`2.79×` smaller**, `3.40s` `1024×1024` (`TE=61.1ms`, `4-step HG8 DiT=2356ms`, `64×64 Coalesced TC-VAE=979.7ms`), `pixel_cos=0.9668`, `torch_loaded=False`).
- [x] `media-hg-3-acestep-sing`: Packed `ACE-Step-1.5-HG` (`377` `HG8` + `392` `HG4` Linears -> `4.8 GiB` vs `9.4 GiB`) running via `hg_cuda_media_gemm_stream` on `GPU 2` **permanently co-resident alongside `FLUX.2-klein-4B-HG`** (`11,148 / 24,576 MiB` combined, **`1.24s` warm** for `12s` `48 kHz` stereo vocal song).
- [x] `media-hg-4-wan22-video`: Packed `Wan2.2-TI2V-5B-HG` (`168` `HG4` `UMT5-XXL` + `300` `HG8` `WanTransformer3DModel` -> shrunk from `31.4 GiB` F32 to full-GPU-resident `14.6 GiB` peak on `GPU 3`, **ZERO PCIe CPU offload**, `1.06s/step`).
- [x] `aa-1-deploy-v4-live-website` & `aa-3` & `aa-4` & `aa-5`: Deployed full 4× RTX 3090 Clover v4 constellation (`80.15.7.37:51109` -> `k3` `https://api.cloverframework.com/` HTTP `200`) and executed the 2-Track **Artificial Analysis Coding Agent Index** 15-task container-verified 3-pillar benchmark (`45` concurrent clubbed multi-agent streams across all 4 GPUs):
  - **Track 1 (`100% Clover AI System + Clover Cycles`):** **`66.7` (`10/15`: `100%` Terminal-Bench, `80%` DeepSWE, `20%` SWE-Atlas)** at **`$0.00563 / task`** (`172.3 tok/s` Wave-1 wall).
  - **Track 2 (`Frontier Brain + Clover 4-GPU Multi-Agent Swarm + Clover Cycles`):** **`80.0` (`12/15`: `80%` DeepSWE, `80%` Terminal-Bench, `80%` SWE-Atlas)** at **`$0.00976 / task`** (`152.44 tok/s` sustained wall — **`420×` cheaper** than Copilot Fusion's `$4.10/task` and **`1,583×` cheaper** than Claude Code's `$15.45/task`).

## 4. Growth Ledger (Never Lose Learned Context)
1. **Native `4.125 bpw` `HG4-16R-OP` C11 + CUDA Only:** Never substitute `llama.cpp` / `vLLM` / `Q4_K_M`. Clover's `4.125 bpw` Hadamard + `LUT16` + Shrinkage-LDLQ + FP32 routers achieves higher accuracy (`20.91 dB` SQNR, `1.0` router Jaccard), faster C11 + CUDA execution (`libhg_cuda_accel.so`), native **1M context** (`QSA` `indexer_budget=2048` + O(1) `GDN`), and **dynamic `T`-token request clubbing** across parallel agents.
2. **Exact `Qwen4-35B-A3B` Invariants Verified Before Packing:**
   - `PLE` `layer_multipliers` (`23703573157769, 20109073645365, 8052911324071`), `ngram_heads_offsets`, and `ngram_heads_vocab_sizes` MUST remain exact `int64` (`F32` truncates 45-bit integers).
   - `Qwen4MoeTextGatedResidual` (`hc_count=4, hc_lowrank=256`, `group_size=2048` zero-centered `(1+w)` RMSNorm) replaces `input_layernorm`, `post_attention_layernorm`, and `model.norm` (`hyper_connection_mixer` `use_combine=False` feeds untied `lm_head`).
   - `GatedDeltaNet` uses `output_gate_type = "sigmoid"` (not `silu`).
   - Pack into ~`188` clean layer-coalesced `.hg4` files (`C35F` experts + `Q4HG` layers + `128` `mmap` PLE shards) so Hugging Face Hub uploads and `mmap` startup are instant.
3. **Hardware Multi-Slot Clubbing Invariant (`fusion_router.py:840`):**
   - `complete_multi_slot` (`qwen4_hg4_multi_slot_step`) requires `temperature == 0.0` and `max_slots_fit = max_seq // (prompt_len + max_tokens + 1) >= 2`. Diversity across multi-agent councils should be injected via distinct specialist system-role prompts at `temperature = 0.0` via `/v1/chat/completions/batch` so all 32 slots club in lockstep on Tensor Cores!
4. **Fine-Tuning Signal Captured from AA Telemetry:**
   - Even with `reasoning_effort="off"`, `Qwen4-35B-A3B` emits ~`250–280` preamble reasoning tokens on terse QnA tasks, clipping JSON output when `max_tokens <= 320`. Fine-tuning `CloverSeedDistiller` on direct-JSON QnA (`< 80` tokens) or setting `max_tokens >= 640` lifts Track 1 `SWE-Atlas QnA` directly toward Track 2's `80%+`!

## 5. Post-Deploy Cycle Context — Live `"Hi"` (`5.00s` / `18.8 tok/s`), 4-GPU State & Floating Robo Clover Chat Launcher (`2026-12-05`)

### A. Verified Real-System Context (`80.15.7.37:51109` + `k3` + `nsys` GPU Profile)
1. **Why `"Hi"` took `5.00s` at `18.8 tok/s` on `https://api.cloverframework.com/` (`tester_telemetry.jsonl`):**
   - **System+Tools Re-Prefill (`~4.6s`) & User-Prompt Cache Defect (`backends.py:1148–1155`):**
     `Qwen4-35B-A3B` has `30` recurrent `GatedDeltaNet` (`GDN`) layers (`supports_truncate == False`). `StatefulBackend` previously stored the entire prompt **including user messages** in `last_cached_ids`; when any subsequent turn arrived with a different user message (`lcp < len(cached)`), `backends.py` called `self.engine.reset()` and recomputed all `~4,100` tokens of `system + 21 Core Toolbelt schemas` from scratch (`~805–874 tok/s` ungrouped MoE prefill = `~4.6s`), while also retaining prior user tokens in `last_cached_ids` (violating zero user-prompt caching).
   - **`54 tok/s` $\to$ `18.8 tok/s` Collapse at `pos >= 2,052` (`hg_cuda_accel.cu:6088, 6282` — Verified by `nsys` on `GPU 2`):**
     `nsys profile` on `RTX 3090` (`GPU 2`) proved that once `pos >= 2,052` (which `4,100` system+tool tokens immediately crossed even on `"Hi"`):
     - `k_hg_qsa_select_indices<<<1, 256>>>` (`1.14 ms/call` on 1 SM) + `k_hg_qsa_sparse_attn_slotted<<<16, 128>>>` (`2.03 ms/call` uncoalesced gather) consumed **`3.17 ms/layer × 10 layers = 31.7 ms/token`** (`36.3%` of total runtime!), AND `qsa_sparse_active` set `can_graph = 0`, disabling CUDA Graphs (`880` CPU launches/token)!
     - By contrast, at `pos < 2,052`, `8`-split `k_hg_gqa_flash_splitk_part` (`128` blocks × `256` threads across all `82` SMs) took **`9.7 µs/layer = 0.097 ms/token` (`326×` faster and `100%` exact dense attention!)**. Keeping `8`-split Flash-Decoding + CUDA Graphs active up to `32,768` context (`QSA` sparse activates at `>= 32K` up to `1M`) eliminates `31.6 ms/token` immediately!
2. **Solo `tok/s` vs Clubbed `250+ tok/s` Physics (No Conflation):**
   - **`246.94 tok/s` per GPU** (`~987 tok/s` across 4 GPUs) is **8-slot clubbed aggregate throughput** (`8` concurrent user requests or multi-agent subagents sharing one weight read at `~31 tok/s/slot`).
   - Clubbing `8` slots accelerates **concurrent testers and parallel multi-agent tasks**, NOT a single user's sequential `"Hi"` token stream (where token `t+1` depends on token `t`, unless accelerated by `MTP` speculative decoding or multi-GPU tensor parallelism). Studio UI telemetry must clearly distinguish **solo stream `tok/s`** from **clubbed swarm `tok/s`**.
   - Note also: `fusion_router.py:840` currently skips `complete_multi_slot` whenever `body.get("tools")` is non-empty or `temperature > 0.0`, preventing concurrent Studio chat turns with the Core Toolbelt from clubbing!
3. **Why Only 2 of 4 GPUs Showed Allocated VRAM (`nvidia-smi` on `80.15.7.37:51109`):**
   - `GPU 0` (`:8791`, `22,152 MiB`) and `GPU 1` (`:8792`, `23,135 MiB`) hold `Qwen4-35B-A3B-HG4-16R-OP`.
   - `GPU 2` (`1 MiB`) and `GPU 3` (`1 MiB`) appeared empty because `/workspace/clover_sense_daemon.py` (`PID 26075` on `:8794`) lazy-loads `FLUX.2-klein-4B-HG` + `ACE-Step-1.5-HG` (`GPU 2`, `11.15 GiB`) and `Wan 2.2 TI2V-5B-HG` (`GPU 3`, `14.64 GiB`) only on first request instead of pre-warming at startup, and `:8793` was stopped after the 4-GPU AA benchmark. Also `clover_autohost.log` showed a legacy fallback to `qwen3.6-35b-a3b` on an old k3 path before `:8791/:8792` attached.

### B. Settled Human Boundaries & Verified Cycle Outcomes (`2026-12-05`)
- **Caching Boundary (Strict & Verified):** **System prompt + fixed tool definitions KV/GDN base prefill IS cached** in a GPU-resident slot-0 snapshot (`hg_engine_gpu_save_prefix` / `hg_engine_gpu_restore_prefix`, `0.32 ms` D2D restore on RTX 3090, `100%` bit-exact parity at `pos=4,110`, covered by `test_system_prefix_snapshot_never_caches_user_prompts`). **User prompts / user conversation turns are NEVER cached across requests.**
- **Live `"Hi"` Latency & Decode `tok/s` (`https://api.cloverframework.com/` + `80.15.7.37:51109`):**
  - End-to-end live Studio `"Hi"` dropped from **`5,005.9 ms` (`18.83 tok/s`)** to **`412.7 – 459.6 ms` HTTPS wall (`230.9 – 279.8 ms` GPU model time = `11×–21×` faster)** at **`57.6 – 65.2 tok/s` solo** (`QSA` sparse threshold raised to `32,768` so `0..32K` uses `8`-split Flash-Decoding + CUDA Graphs, with `qsa_mode` graph-captured for `32K..1M` too).
  - Multi-slot hardware clubbing (`complete_multi_slot`) now accepts `tools` at `temperature == 0.0`, delivering **`223.9 – 246.9 tok/s` per GPU** across 8 concurrent requests/subagents.
- **Full 4-GPU Pre-Warmed Constellation (`80.15.7.37:51109`):**
  - `GPU 0` (`:8791`, `22,090 MiB`) & `GPU 1` (`:8792`, `22,090 MiB`): `Qwen4-35B-A3B-HG4-16R-OP` with warm System+Tools snapshots.
  - `GPU 2` (`:8794`, `10,032 MiB` pre-warmed on boot): Co-resident `FLUX.2-klein-4B-HG8` + `ACE-Step-1.5-HG8/HG4`.
  - `GPU 3` (`:8794`, `12,458 MiB` pre-warmed on boot): Full-GPU-resident `Wan 2.2 TI2V-5B-HG8/HG4`.
- **Website Header, Robo Clover Chat Bubble & Reading Flow (`site/`):**
  - Removed `Try Clover` from `<nav class="site-nav">` across all 8 `site/` HTML pages (`check-site.py`: `0` errors; `check-links.py`: `1,895` links, `0` broken) and added the bottom-right circular official `robo-clover.png` floating chat launcher (`Style A`).
  - Removed the out-of-context benchmark callout box from Section `5. Judge` in `site/ai-system/index.html` so Judge stays focused on multi-agent verification and flows cleanly into the Topology diagram, Model/Engine table, and full Artificial Analysis Coding Agent Index benchmark table.

## 6. Live `k3` Browser Full-Capability Regression & Vision / Direct-Media Playback Fixes (`2026-12-05`)

### A. Root Causes Found via Live Logs + Opus 5.5 Audit + `k3` Chromium Testing
1. **Webcam / Screen Share / Image Attachment `HTTP 500`:** `web_studio_server.py` invoked `see_describe` while `_REMOTE_SENSE_DAEMON_PY` (`host_provisioner.py`) only matched `see_image`/`live_omni_see`, and `Qwen4Backend` dropped `image_url`. Fixed by handling `("see_describe", "see_image", "live_omni_see")` on `:8794` via pre-warmed co-resident **`Qwen/Qwen2.5-VL-3B-Instruct`** (`Apache-2.0`, `GPU 2` `16.8 / 24.1 GiB` alongside `FLUX.2` + `ACE-Step`), adding a 1-click `Share screen` button (`#btn-open-screen`) in the composer bar, and adding `sense_look_screen` to `BRAIN_FIRST_CORE_TOOL_NAMES`.
2. **Hallucinated Media Files (`blade-song.wav` / `dog-video.mp4` without tool call) & Questionnaire Deferrals:** Added a deterministic `0B` Media & Live-Vision Outcome Gate in `coordinator_brain.py` (`Gate D`) that rejects unverified media claims or chat-only questionnaires when the user asks to generate a video, song, or image (or inspect live camera/screen), forcing real tool execution, and strips `[[tool_result:...]]` / `[[audio:...]]` placeholder tags.
3. **Direct Native Browser Audio/Video/Image Streaming & Live-Voice Song Playback:** Added HTTP `Range` (`206 Partial Content`, `Accept-Ranges: bytes`) binary streaming endpoint `/api/workspace/media` (relayed cleanly through `k3` with `X-Content-Type-Options: nosniff` + H.264 `baseline yuv420p +faststart`), wired `renderGeneratedMediaCardDOM` (with `▶ Play`) and Workbench center player directly to `/api/workspace/media`, wired Live Voice (`dispatchLiveVoiceTurn`) to play generated song/audio files directly over the speaker, and added automatic boot-time System+Tools GPU snapshot warmup across all Brain workers (`0.31s` GPU / `0.66s` HTTPS Chromium wall immediately after restart).

## 7. Studio Turn Lifecycle Hardening & Simple 3-Mode Sequential-vs-Parallel Execution (`2026-12-05`)

### A. Root Causes Diagnosed via Live Telemetry (`conv_5748d46d4316`) + Claude Opus 5.5 Debate
1. **Stuck Live-Voice Timers (`157.6s` / `71.8s`):** In `web_studio_ui.html`, `liveTurnDom` was scoped inside an inner `if` block of `dispatchLiveVoiceTurn` without `cancelOrFail(err)` in `catch` or `ensureStopped()` in `finally`, and `LIVE_USER_TURN` lacked an idempotency guard across reconnects. Hoisting `liveTurnDom` + adding `cancelOrFail` / `ensureStopped` + idempotent `LIVE_USER_TURN` guarantees `0` orphaned running timers (`✓ Interrupted | 0.6s` on barge-in).
2. **Disappearing / Blinking Media Cards & Mid-Job Socket Closes (`view_of_god.png`, `god_walking_earth.mp4`):**
   - `web_studio_ui.html` previously shared a single `bodySlot` for streamed text and media cards, so Cycle 2 `TOKEN_DELTA` (`bodySlot.textContent = ''`) destroyed mounted `<img>`/`<video>` nodes before `finish()` re-mounted them with `&v=${Date.now()}`. Splitting `bodySlot` into `textSlot + mediaSlot + openuiSlot + extraSlot` with `mountedMediaMap` and stable `/api/workspace/media?path=...` URLs achieved **`mediaAdded: 1, mediaRemoved: 0`** (`0` flicker / `0` re-download).
   - `ws_live_socket.py` previously closed `/ws` after `15s` of quiet tool wait when `relay_cfg is not None`; guarding with `not runtime.jobs.has_running_jobs(tester_id)` + `5.0s` `TOOL_PROGRESS` heartbeats eliminated mid-job WebSocket closes (`wsCloses: 0` across `95s` `Wan 2.2` video runs).
3. **Premature `"video is ready"` Drafts on Noun-Phrase Prompts (`"a video of..."`):** Extended `_detect_direct_media_tool_0b` in `coordinator_brain.py` to recognize noun-phrase media requests (`"a video of..."`, `"an image of..."`, `"a song about..."`), injected a Cycle 1 tool-first reminder, suppressed Cycle 1 `stream_cb` text until `media_artifacts` exists, and emitted `CYCLE_REJECTED` to wipe rejected drafts (`prematureTextBeforeMedia: []`, `2` cycles instead of `3`).

### B. 3-Mode Sequential vs Parallel Execution Invariants & Verified `k3` Chromium Outcomes
- **Mode 1 — Sequential Barriers & Fresh Live-Vision Reuse:** Stateful/mutating tools (`workspace_write_file`, `workspace_edit_file`, `workspace_run_command`, `workspace_generate_*`, `sense_look_*`) remain strict sequential barriers; `<45s` fresh screen/webcam observations are reused directly on conceptual follow-ups (`"It used for what is it basically?"` dropped from **`28.7s` / `71.8s` UI** to **`4.32s` HTTPS wall (`3.93s` GPU, `56.2 tok/s`)**).
- **Mode 2 — Parallel Read/Search Tool Wave:** Contiguous waves of `>=2` `_PARALLEL_SAFE_READ_TOOLS` execute concurrently via `ThreadPoolExecutor(max_workers=6)` (`contextvars.copy_context().run`) and commit in deterministic original call order, while `web_search_live` enriches top-2 result page excerpts in parallel (`"Glow & Lovely Brightening Sunscreen SPF 30 PA+++"` dropped from **`83.3s` (`6` cycles) / `157.6s` UI** to **`22.14s` (`2` cycles, `53.5 tok/s`)**).
- **Mode 3 — Multi-GPU Parallel Subagent Wave (`GPU 0` + `GPU 1`):** Contiguous `clover_spawn_subagent(role="research"|"critic_debate")` waves execute concurrently and balance across `:8791` (`GPU 0`) and `:8792` (`GPU 1`) via `_worker_inflight`, recording exact `parallel_instances: 2` and `gpu_workers_used: [0, 1]` in `tester_telemetry.jsonl` (`2` multi-cycle research subagents completed in **`14.9s` parallel tool wall / `34.8s` total** at `55.0 tok/s`).




