# CLOVER.md — The Complete Clover Stack (Engine · System · Team)

> **Part of the 3-file universal kit:** [`AGENTS.md`](AGENTS.md) (*Framework*) · [`RULES.md`](RULES.md) (*3 Universal Rules*) · **`CLOVER.md`** (*Full Stack: Engine + System + Team*).
> Read this file when building with or running Clover's AI-engineering stack. For non-AI projects, `AGENTS.md` + `RULES.md` are complete on their own.

---

## Part 1 — Clover Engine (`HG`): Five AI Myths Broken & `4×` Compression

Upstream AI infrastructure assumes every problem needs bigger chips, bigger VRAM pools, bigger servers, bigger monoliths, and zero humans. **Clover Engine (`HG`)** breaks those **five myths** with measured proofs:

### Five AI Myths Broken
1. **Compute — *"AI needs larger compute."*** Memory **wire bandwidth**, not compute, is the bottleneck — GPU cores sit idle waiting for `BF16` weights. Shrinking weights `4×` moves four times more across the same wire.
   - *Proof (`Nemotron-120B`):* Official `BF16` needs `4× A100-80GB` (`~$10.00/hr`) for `19.6 tok/s`. Clover `HG` fits **`1× H100-80GB`** (`$3.95/hr`, **`-60%`**) at **`53.1 tok/s` solo (`279` clubbed)** — or `8× RTX 3090` (`$2.82/hr`, **`-72%`**) at `82 tok/s` (`269` clubbed) / `2× 4× RTX 4090` at `130 tok/s` (`623` clubbed).
2. **Memory — *"AI needs larger memory."*** Once weights fit, combining more smaller memories in parallel beats one giant bus.
   - *Proof:* Expanding server RAM `2 → 128 GB` added **`+0.0 tok/s`** (4 small `32 GB` nodes beat one `128 GB` box `4.1×`). On `Qwen3.5-35B` (`70.4 → 17.5 GiB HG`), `2× L40S-48GB` (`$3.90/hr`) gives `~100 tok/s`, whereas **`8× 24 GB RTX 3090`** (`$2.82/hr`, **`-28%`**) gives **`895 tok/s` (`4,366` clubbed)** and **`2× 4× RTX 4090`** (`$3.84/hr`) gives **`1,226 tok/s` (`10,288` clubbed)** *(on `Qwen3-0.6B`, up to `3,252 tok/s` / `60,939` clubbed)*.
3. **Server — *"AI needs larger servers."*** Once weights sit in VRAM, GPU nodes show **`0 B` disk I/O, `99.5%` RAM empty, and `95%` CPU idle**. Lean GPU nodes connected over a **`4 Bytes/token` `tsock://` binary socket** (**`49×` smaller** than HTTP SSE) to one lightweight hub beat monolithic boxes (*"Don't put all your eggs in one basket"*).
4. **Models — *"AI needs larger models."*** Smaller specialized `HG` models on `1× 24 GB` GPU + `0B` deterministic libraries beat giant monoliths on accuracy and cost.
   - *Proof:* `Goedel-Prover-32B-HG` (`1× RTX 3090`, `$0.35/hr`) + `0B` exact math hit **`66.7%` Lean 4 proofs & `10/10` exact math (`< 1 ms`)**, beating a `120B` monolith on `4× A100` (`~$10/hr`) at `41.7%` proofs & `7/10` math — **`-96%` GPU cost**.
5. **Humans — *"AI needs no human."*** Without human goals and domain Direction, AI loops and burns tokens.
   - *Proof:* Autonomous AI alone reached **`0%` (`0/6`)** at `2×` tokens; **Human Direction** under Clover hit **`83.3%` (`5/6`)** with **`53%` fewer tokens (`-53%` cost)**.

### How `HG` Keeps Accuracy (Walsh–Hadamard Rotation)
Ordinary 4-bit quantization breaks on rare **`10×` outlier weights** that crush quiet useful weights to zero. Clover's native C11 + CUDA/ROCm engine (`clover-ai-system/src/tools/hg.py`, `universal_hg4_engine.c`, `libhg_cuda_accel.so`, `hg_media_pack_and_run.py` — zero `vLLM`/`llama.cpp` bloat) applies a fast, reversible **Block-16 / 128-element Walsh–Hadamard orthogonal rotation** (`HG4-16R` / `HG8-16R` / `HG2`, **`+6.0 to +20.9 dB` SQNR**, **`0.996–0.9985` cosine**) before 4-bit packing, executes heavy Linear/MoE/DiT blocks inside INT8 Tensor Cores (`k_dev_hg_16r_imma64`) + `0-VRAM` `mmap` Per-Layer Embeddings, and keeps tiny sensitive layers (`AdaLN`, `patch_embedding`, `norm`, `proj_out`, `time`) lossless in `BF16`/`FP32`.

| Modality & Example Model | Upstream Size | Clover `HG` | Result on Smaller / `24 GB` GPUs |
| :--- | :--- | :--- | :--- |
| **Small Fast Streams (`Qwen3-0.6B`)** | `1.5 GB` (`~110 tok/s` L40S) | **`0.39 GB` `HG`** | `2,499–3,252 tok/s` (`27,598–60,939` clubbed on `8×3090` / `2×4×4090`) |
| **Text / Code / VL (`Qwen3.5/4-35B-A3B`)** | `70.4 GiB` (`2× L40S`) | **`17.5 GiB` `HG4-16R-OP`** | Resident on **`1× 24 GB` GPU** (`895–1,226 tok/s` across 8 streams) |
| **Frontier Open VL (`Nemotron-120B`)** | `240.8 GiB` (`4× A100`) | **`60.5 GiB` `HG4-16R-OP`** | `1× H100` (`53.1 tok/s`) or `4× 24 GB` (`-60%` to `-72%` cost) |
| **Multi-Trillion (`Kimi K3.1 2.8T`)** | `1,393 GiB` (`16× H200`) | **`1,357 GiB` `HG` / `753 GiB` `K31H`** | All 92 layers packed & byte-verified for 1× 8-GPU node *(pending live run)* |
| **Multi-Ref Image (`Qwen-Image-Edit-2511`)** | `55.3 GiB` (OOM on 24 GB) | **`15.96 GiB` `HG4-16R`** | 5-ref editing on **`1× 24 GB` GPU** (`~6.7 GiB` act VRAM) |
| **`720p@24fps` Video (`Wan 2.2 TI2V-5B`)** | `31.8 GiB` | **`9.0 GiB` (`HG4`+`HG8`)** | Resident on **`1× 24 GB` GPU** (`~8.2 GiB` VRAM, zero CPU offload) |
| **Audio & Provers** | `4–64 GiB` | `0.83–15.8 GiB` `HG` | `ACE-Step 1.5` (`3.45 GiB`), `Goedel-Prover-32B` (`15.8 GiB`), `LFM3-Omni-2B` |

### Two Engine Rules (When Running GPU / ML Workloads)
1. **Pack oversized `BF16` models into `HG` instead of fighting OOMs** (`convert_to_hg.py` for LLMs; `hg_media_pack_and_run.py` for DiTs).
2. **Verify on `N = 1`, then upload every verified `.hg`/`.hgpack` to Hugging Face** (`<your-hf-namespace>/<Model>-HG*`) before releasing a rented GPU server so future nodes onboard in seconds.

---

## Part 2 — Clover System: Five Pillars Around the Engine

A fast engine alone is stateless and blind. **Clover System** (`clover-ai-system/`) wraps five pillars around it:

### 1. Persistence — Typed Graph Memory + PostgreSQL
- **In-RAM Markdown Graph (`hot_memory_graph.py`, `k3_memory_graph.py`, `companion_memory.py`):** Git-backed Markdown (`SKILL.md`, `GROWTH_JOURNAL.md`, `CONTEXT.md`, `topics/*.md`) in `/dev/shm/clover-memory` with directed edges (`corrects`, `refines`, `challenges`, `supports`, `caused_by`, `depends_on`). `trace_evolution_chain` collapses superseded notes in `< 0.4 ms` (BM25 + 384-d RRF across English, Tanglish & Tamil); `scrub_sensitive_secrets_0b` redacts secrets in `0 ms`; `MemoryGitRepoSyncer` commits asynchronously in `2.0 s`.
- **SQLite WAL vs PostgreSQL 16 MVCC:** SQLite WAL (`clover_db.py`) for single-device local sessions; **PostgreSQL on a persistent host** for multi-worker queues, telemetry, and Growth triads (never SQLite under concurrent workers, never stranded on disposable rented GPUs).

### 2. Awareness — Live Resources, Senses & Boundaries
- **Multi-Host Proprioception (`body_awareness.py`):** Samples `available`, `running`, `required`, and `changes` every `2.0 s` into `/dev/shm/clover-body/state.json` (`< 0.1 ms` read) across local machine, persistent SSH CPU servers (`~/.ssh/config`), and rented GPU nodes (CPU, RAM, `/dev/shm`, disk, NIC, toolchains, VRAM, `decode_tok_s`).
- **Byte-Static Prefix & Direct Senses (`proprioception.py`, `constitution.py`, `defeasible_rules.py`):** Keeps `messages[0]` byte-static in VRAM (`0.32 ms` restore, `33×` faster prefill) by placing dynamic state in the user-turn header; `16 kHz` audio via `< 5 ms` `SpeakerVoiceLock`; `1080px` screen via static-frame gating (`0` idle wakeups); `STOP_AND_ASK` boundary gate (`evaluate_boundary_gate`) before execution.

### 3. Orchestration — Worktrees, 32-Slot Clubbing & Host-RAM Parking
- **Isolated Feature Worktrees (`multi_agent_constellation.py`, `agent_workspace.py`):** Splits **Controller, Workers, and Verifiers**. Each parallel worker runs in its own `git worktree` with disjoint `owned_paths`, feature-scoped `CONTEXT.md`, and prerequisite-gated `TODO.md` (`clover_todos` + `clover_todo_deps`).
- **32-Slot Clubbing + Host-RAM KV/GDN Session Parking (`Qwen4-35B-A3B-HG4`, `1× RTX 3090`):** With `4` live GPU decode slots and `HG4_MAX_PARKED_SESSIONS=32`, each `2.2k–4k`-tok session (`20 KB/tok` KV + `60 MB/slot` GDN) parks in pinned Host RAM (`~106–142 MB`, `3.4–3.6 ms` restore, `4.3–4.5 ms` save). Verified live: **`N = 16` (`16/16 PASS`, `52.4s`, `53.3%` GPU util)** and **`N = 32` (`96/96` turns, `0` errors, `107.1s`, `63.1%` GPU util, `100%` hit rate, flat `22,768 MiB` VRAM, `+147 MiB` RAM)**. See [`ARCHITECTURE_HOST_PARK.md`](https://github.com/santhoshsathish94/hg4-engine/blob/feat/qwen4-multislot-scheduler/ARCHITECTURE_HOST_PARK.md).
- **Binary Wire & Out-of-Model Guards:** `43 KB` C11 `cloverd` (`4.20 B/tok` `tsock://`, `49.4×` smaller than JSON SSE); per-room Ed25519 SSH isolation (`host_provisioner.py`, `group_rooms.py`); `WorkspaceVerificationGuard` write-locks `tests/**` outside the model so Verifiers pick winners strictly by shadow-vault `verified_pass`, never majority vote.

### 4. Capabilities — `0B` First, Then Frontier or Expert `HG`
(`clover_v6_system.py`, `local_tool_packs.py`, `v4_frontier_specialists.py`, `TopKToolRouter` saving `> 90%` schema tokens):
1. **Deterministic `0B` Libraries First (*walk with legs*):** Exact big-int math (`x-cruncher` `< 1 ms`), spectral + conformal forecasting (`< 50 ms`), `180/180` defeasible rule resolver, `ExactSymbolTape`, `python_ast_verify`, and official APIs (`NCBI`, `arXiv`) on CPU at `$0` token cost.
2. **Frontier Models** where wide-domain synthesis or independent critique is needed (escalating strictly on objective test/compiler failures in `fusion_router.py`).
3. **Open-Weight `HG` Experts** on demand via `GpuMediaLeaseManager` (`Qwen4-35B-HG4`, `Goedel-Prover-32B-HG4`, `Z-Image-Turbo`, `Qwen-Image-Edit-HG4`, `Wan 2.2-HG`, `ACE-Step 1.5-HG`, `NatureLM-HG4`), unloaded right after.

### 5. Improvise — Live Monitoring & Non-Batched Adaptation
- **Motor Equivalence (`coordinator_brain.py`, `clover_lb_8790.py`):** `classify_tool_failure_0b` separates technical `obstacle` from human permission `boundary` and reroutes to free hands (other GPUs or CLI/terminal).
- **Non-Batched Stream & Self-Healing:** PostgreSQL `FOR UPDATE SKIP LOCKED` with zero wave barriers (fast tasks overtake slow tasks), `180s` dead-port circuit breakers, and `< 3 min` mid-run GPU onboarding.

---

## Part 3 — Clover Team: Customizable Hybrid Roles & Production Line

Combine **Human Direction + Frontier intelligence + Open/Hosted `HG` speed** without vendor lock-in. Swap any role below to fit your team, budget, and privacy boundary:

| Role | Responsibility | Customize (`Who / Which Model`) |
| :--- | :--- | :--- |
| **1. Lead** | Aligns plan with Reviewer & Architect first; builds `0B` gates; manages queues, worktrees, and live check-ins. | `<Preferred Lead Coordinator>` |
| **2. Reviewer** | Independent `O(1)` second pair of eyes on plans, `N = 1`, `N = 10`, and wave samples; turns flaws into `0B` gates. | `<Independent Reviewer Model or Senior Human>` |
| **3. Architect** | Owns Direction, taste, boundaries, accountability, and `N = 1` sign-off; decides when to scale or stop. | `<Human Architect / Domain Owner>` |
| **4. Engineers** | High-throughput `O(N)` coding/extraction/synthesis on multi-slot `HG` servers (`$0 / 1M` marginal tokens). | `<Core HG Model(s), e.g. Qwen4-35B-HG4>` |
| **5. Specialist** | Loaded strictly for its window (vision, image, video, audio, proofs, folding) and unloaded right after. | `<On-Demand Specialist, e.g. Wan 2.2-HG, Boltz-2>` |

### Two Behavioral Laws
- **Law A — Team Player (Never a Lone Wolf):** Align with the Reviewer *before* execution, keep the Human Architect in the loop at every small step, and respect each teammate's specialty (`0B` scripts, `HG` workers, Reviewer, Human Architect).
- **Law B — Turtle Cycle (`N = 1 → N = 10 → Continuous Stream`):**
  1. **`N = 1` First:** Build 1 real item end-to-end, verify it, get **Reviewer + Human Architect sign-off** before touching scale.
  2. **`N = 10` Pilot:** Run 10 diverse items, pack into one review file, record the Growth Triad, and turn every flaw into a `0B` gate.
  3. **Continuous Stream (`1 → Peak → 0`):** Stream with zero wave barriers, scale GPUs mid-flight only if measured throughput demands it, and release rented GPUs back to **`0` (`$0/hr`)** the moment the queue finishes.

### Concrete Reference Configuration & Verified Outcome
- **Roles:** Lead `Carbon` · Reviewer `Claude Opus 5.5` · Human Architect · Engineers `Qwen4-35B-A3B-HG4-16R-OP` (`1→6→0` for `11,416` screenings; `1→3→0` for `2,842` articles at `965.1 decode tok/s`) · Specialists `Z-Image-Turbo`, `Qwen-Image-Edit-2511-Lightning-HG4-16R`, `Wan2.2-TI2V-5B-HG`, `ACE-Step-1.5-HG`, `Boltz-2` (`boltz-2.2.1`, `16.1 GiB` VRAM, `~88s` / `311 aa`).
- **Verified AlphaFill Outcome ([`COST_AND_OUTCOMES_REPORT.md`](https://github.com/santhoshsathish94/clover-framework/blob/main/COST_AND_OUTCOMES_REPORT.md)):** Audited **`280` disjoint proteins (`7,376` ligands)**, shipped [`alphafill-qc`](https://github.com/santhoshsathish94/alphafill-qc) (`6/6` tests pass, `APPROVE`), filed [`PDB-REDO/alphafill#97`](https://github.com/PDB-REDO/alphafill/issues/97), proved **`29/29`** severe clashes clean (`≥ 2.0 Å`) and **`11/12`** stretched `22.4–32.3 Å` bonds valid (`≤ 3.0 Å`) in donor PDBs, separated **`6/10`** locally relaxable vs **`4/10`** backbone-blocked clashes (`176s`), and shipped [`alphafill-relax`](https://github.com/santhoshsathish94/alphafill-relax) where `Boltz-2` placed **`9/10`** complexes in the true active site (`0/0` clashes, `iptm = 0.960–0.994`), flipping `ABL1` `DFG PHE382` **`5.793 Å → 0.444 Å`** and catching the `5HEZ A:1203` crystal-packing artifact vs `A:1204` ATP site.
