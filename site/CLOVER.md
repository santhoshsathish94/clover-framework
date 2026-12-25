# CLOVER.md — Full Clover Stack Summary (`Engine · System · Team`)

> Part of the 3-file kit: [`AGENTS.md`](AGENTS.md) (*Framework*) · [`RULES.md`](RULES.md) (*3 Rules*) · **`CLOVER.md`** (*Stack Summary*).
> Key term: **`0B`** = *zero-parameter deterministic code* (scripts, compilers, math libraries, exact checks) run on CPU at `$0` LLM token cost.

---

## 1. Clover Engine (`HG4`) — Accuracy First, Then `4×` Speed
Ordinary 4-bit quantization breaks on rare `10×` outlier weights that crush quiet useful weights to zero. **`HG4`** applies a reversible **Walsh–Hadamard rotation** *before* 4-bit packing (keeping sensitive layers like `norm`/`AdaLN`/`proj_out` in `BF16`/`FP32`), preserving **`+6.0 to +20.9 dB` SQNR** and **`0.996–0.9985` cosine fidelity** while shrinking `BF16` weights **`4×`**.

**Five myths broken:**
1. **Compute:** Memory **wire speed**, not compute, bottlenecks inference. (`Nemotron-120B`: `4× A100` `~$10/hr` `19.6 tok/s` vs `HG4` on `1× H100` `$3.95/hr` `53.1 tok/s` solo / `279` clubbed, or `8× RTX 3090` `$2.82/hr` `-72%` at `82 tok/s` / `269` clubbed.)
2. **Memory:** More smaller parallel GPUs beat one giant bus. (`Qwen3.5-35B` `70.4 → 17.5 GiB`: `8× 24 GB RTX 3090` hits `895 tok/s` / `4,366` clubbed; `RAM 2 → 128 GB` added `+0.0 tok/s`.)
3. **Server:** Live GPU nodes show `0 B` disk I/O, `99.5%` RAM free, `95%` CPU idle. Lean nodes connected over **`4.20 B/tok` `tsock://`** (**`49.4×` smaller** than JSON SSE) beat monoliths.
4. **Models:** Small `HG` specialists + `0B` tools beat monoliths. (`Goedel-Prover-32B-HG` on `1× RTX 3090` + `0B` math: `66.7%` proofs, `10/10` math vs `120B` `41.7%`, `7/10` at `-96%` cost.)
5. **Humans:** Autonomous AI alone hit **`0%` (`0/6`)** at `2×` tokens; with Human Direction Clover hit **`83.3%` (`5/6`)** at `-53%` tokens.

*(Note: `Kimi K3.1 2.8T` is already non-`BF16` upstream, so its `HG`/`K31H` packs shrink `1,393 → 1,357 / 753 GiB` rather than `4×`, pending live 8-GPU run.)*

**Two Engine Rules:** (1) Pack oversized `BF16` models into `HG` instead of fighting OOMs. (2) Verify `N = 1`, then upload verified `.hg`/`.hgpack` weights to Hugging Face before releasing rented GPUs.

---

## 2. Clover System — Five Pillars Around the Engine
1. **Persistence:** Git-backed Markdown memory graph in RAM (`/dev/shm`, typed `corrects` edges, secret redaction in `0 ms`). SQLite WAL locally; **PostgreSQL** on a persistent host for multi-worker queues and Growth Triads (never trapped in a disposable GPU container).
2. **Awareness:** Live multi-host proprioception every `2 s` (CPU, RAM, disk, VRAM, toolchains, `tok/s`, running vs free resources) **before** choosing hardware or launching work. Byte-static system prompt prefix (`0.32 ms` restore, `33×` faster prefill); dynamic state goes in the user-turn header; `STOP_AND_ASK` gate protects human boundaries.
3. **Orchestration:** Separate **Controller, Workers, Verifiers**. Isolated `git worktree` per worker with disjoint `owned_paths`, feature-scoped `CONTEXT.md`, and prerequisite-gated `TODO.md`. Write-lock `tests/**` outside the model (`verified_pass`, never majority vote). **Host-RAM Session Parking:** on `Qwen4-35B-HG4` (`1× 24 GB RTX 3090`), `4` live decode slots + pinned Host RAM parked up to **`N = 32`** agent sessions (`96/96` turns, `0` errors, `100%` hit rate, `3.4–3.6 ms` restore, flat `22.7 GiB` VRAM).
4. **Capabilities (`0B` First):** Walk with deterministic `0B` CPU libraries first (*exact math via `x-cruncher`, `alphafill-qc`, AST/compiler/API checks, conformal forecasting*), escalate to Frontier models only on objective failures or wide-domain critique, and load specialist `HG` experts (image/video/audio/provers/folding) strictly for their window.
5. **Improvise:** Separate technical `obstacle` from human `boundary`; reroute to free hands (other GPUs/CLI); stream continuously via PostgreSQL `FOR UPDATE SKIP LOCKED` (no batch wave barriers); circuit-break hung ports (`180s`).

---

## 3. Clover Team — Five Roles & Two Laws
- **5 Customizable Roles** *(swap any vendor/model to fit your budget & privacy)*: **1. Lead** (plans, `0B` gates, queues) · **2. Reviewer** (independent `O(1)` eyes on plans, `N=1`, `N=10`) · **3. Architect** (Human owner of Direction & sign-off) · **4. Engineers** (`O(N)` multi-slot `HG` workers) · **5. Specialist** (on-demand domain expert, unloaded after use).
- **Law A — Team Player:** Align with the Reviewer *before* execution, keep the Human Architect updated concisely, and let each role do what it does best.
- **Law B — Turtle Cycle (`N = 1 → N = 10 → Continuous Stream`):** Build & verify **`1`** real item + get sign-off → run **`10`** diverse items to forge `0B` gates & log the Growth Triad → stream **`1 → Peak → 0`** (release rented GPUs back to `$0/hr` when done).

---

*Visual guides & benchmarks: [`cloverframework.com/hg-format/`](https://cloverframework.com/hg-format/) · [`/ai-system/`](https://cloverframework.com/ai-system/) · [`/team/`](https://cloverframework.com/team/) · [`/x-cruncher/`](https://cloverframework.com/x-cruncher/) · [`/alphafill-qc/`](https://cloverframework.com/alphafill-qc/) · [`COST_AND_OUTCOMES_REPORT.md`](https://github.com/santhoshsathish94/clover-framework/blob/main/COST_AND_OUTCOMES_REPORT.md).*
