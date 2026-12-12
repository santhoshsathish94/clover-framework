# Clover-Engine.md — Layer 2: The Model-Independent `HG` Engine

> **Chain:** [`Clover-Framework.md`](./Clover-Framework.md) &rarr; **`Clover-Engine.md`** &rarr; [`Clover-System.md`](./Clover-System.md) &rarr; [`Clover-Team.md`](./Clover-Team.md) (Indexed by [`AGENTS.md`](./AGENTS.md))

---

## 1. What Clover Engine Is

Upstream open-weight models ship in `BF16`/`FP32` (`30–240+ GiB`), forcing unnecessary multi-GPU datacenter rent or unusable `<1 tok/s` CPU offloading.

**Clover Engine (`HG`)** is Clover's model-independent native **C11 + CUDA/ROCm** weight format and Tensor-Core execution engine (`clover-ai-system/src/tools/hg.py`, `universal_hg4_engine.c`, `hg_cuda_accel.cu`, `hg_media_pack_and_run.py`) — running **without** `vLLM` or `llama.cpp` bloat:

1. **Block-16 Walsh-Hadamard Orthogonal Rotation (`HG4-16R` / `HG8-16R` / `HG2`):**
   - Rotates weight/activation blocks before group quantization (`+6.0 to +20.9 dB` SQNR, `0.996–0.9985` cosine), eliminating outlier spikes cleanly.
2. **Direct Tensor-Core Execution (`libhg_cuda_accel.so`) + Selective Lossless Aux:**
   - Runs heavy Trunk/Attention/FFN/MoE/DiT projections directly inside `k_dev_hg_16r_imma64` INT8 Tensor Cores + `0-VRAM` `mmap` Per-Layer Embeddings (`PLE`), while keeping tiny sensitive layers (`AdaLN`, `patch_embedding`, `norm`, `proj_out`, `time`) lossless in `BF16`/`FP32`.

---

## 2. Works Across Every Modality (LLMs, Vision, Image, Video & Audio)

Any model whose bulk VRAM lives in `Linear` / `MoE` / `DiT` projections converts cleanly to `HG`:

| Modality & Example Model | Upstream `BF16` | Clover `HG` | Result on `24 GB` Consumer GPUs (`RTX 3090 / 4090`) |
|---|---|---|---|
| **Text / Code / VL (`Qwen4-35B-A3B`)** | `70.4 GiB` (`2× L40S`) | **`17.5 GiB` `HG4-16R-OP`** | 100% resident on **`1× 24 GB` GPU** (`895–1,226 tok/s` across 8 streams) |
| **Frontier Open VL (`Nemotron-120B`)** | `240.8 GiB` (`4× A100`) | **`60.5 GiB` `HG4-16R-OP`** | Fits `1× H100` (`53.1 tok/s`) or `4× 24 GB` GPUs (`-72%` cost) |
| **Multi-Ref Image (`Qwen-Image-Edit-2511`)** | `55.3 GiB` (OOMs on 24 GB) | **`15.96 GiB` `HG4-16R`** | Runs 5-reference character editing on **`1× 24 GB` GPU** (`~6.7 GiB` act VRAM) |
| **`720p@24fps` Video (`Wan 2.2 TI2V-5B`)** | `31.8 GiB` | **`7.65 GiB` (`HG4`+`HG8`)** | 100% resident on **`1× 24 GB` GPU** (`~8.2 GiB` VRAM, zero PCIe CPU offload) |
| **Music / Audio (`ACE-Step 1.5`, `Ear`)** | `9.40 GiB` | **`3.45 GiB` (`HG4`+`HG8`)** | Full song in `<10s` on RTX 3090; co-resident with image/video organs |
| **Edge & Formal Provers** | `4–64 GiB` | `0.10–15.8 GiB` `HG4` | `LFM3-Omni-2B` (`0.83 GiB`), `Goedel-Prover-32B` (`15.8 GiB`), `Chronos-Bolt` |

---

## 3. Two Rules AI Agents Must Always Follow

1. **Convert Oversized `BF16` Models to `HG` Instead of Fighting OOMs:**
   - Whenever a needed open model exceeds `24 GB` in `BF16` (or wastes VRAM across multiple cards), pack it into Clover `HG` (`convert_to_hg.py` for LLMs; `hg_media_pack_and_run.py` for Image/Video/Audio DiTs) so each `24 GB` GPU runs an independent full instance.
2. **Verify on `N = 1`, Then Upload Every Converted `HG` Model to Hugging Face:**
   - Verify cosine/output fidelity on `N = 1` real input first so broken packs are never published, then **upload every verified `.hg` / `.hgpack` repository to your Hugging Face namespace (`<your-hf-namespace>/<Model>-HG*`; in our workspace: `Santhoshsathish94/<Model>-HG*`) before releasing the rented GPU server** so every future node onboards in seconds.

---

## 4. Why the Engine Alone Is Not Enough (&rarr; `Clover-System.md`)

A fast `HG` kernel by itself only speeds up matrix math inside a single call. Without request clubbing, prefix caching, deterministic `0B` tools, `/dev/shm` persistent memory, host proprioception, and isolated per-feature worktrees, even the fastest engine stalls on orchestration bottlenecks. Read **[`Clover-System.md`](./Clover-System.md)** next.
