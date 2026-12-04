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

## 3. Execution Plan (Step-by-Step Todos)
- `v4-1-context-and-gates`: Context file + 7-Gate `ModelPromotionEvaluator` & FIFO `GpuMediaLeaseManager`.
- `v4-2-qwen4-hg4-port`: `qwen4_moe` support in `convert_to_hg.py`, `hg_universal_backend.py`, `clover_hg_serve.py`, and `coordinator_brain.py` (`reasoning_effort`, `PLE` mmap offload, `QSA`, `MTP`).
- `v4-3-singing-and-pitch-tts`: `workspace_generate_song` / `sense_sing` tool (`ACE-Step 1.5` + `Seed-VC`) + `Qwen3-TTS-12Hz-1.7B` expressive pitch mode + inline audio/song player cards in `web_studio_ui.html`.
- `v4-4-video-and-image-dit`: `Wan 2.2` (`LightX2V` 4-step) + `LTX-2.5` (native synced audio+video) + `FLUX.2-klein-4B` in `host_provisioner.py` (`clover_sense_daemon.py`) & `agent_workspace.py`, retiring `:8796` BF16 Coder-7B.
- `v4-5-live-duplex-omni`: `MiniCPM-o 4.5` / `Qwen3-Omni` full-duplex live AV session adapter.
- `v4-6-unit-and-cpu-verify`: Full deterministic unit & UI verification on `feat/clover-v4-frontier-models`.
- `v4-7-staging-gpu-benchmark`: Live `HG4` conversion & `G1–G7` GPU benchmark suite on isolated rented staging GPU.
