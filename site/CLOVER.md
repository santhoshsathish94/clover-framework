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
4. **Models:** Small `HG` specialists + standard-library tools beat monoliths. (`Goedel-Prover-32B-HG` on `1× RTX 3090` + deterministic math: `66.7%` proofs, `10/10` math vs `120B` `41.7%`, `7/10` at `-96%` cost.)
5. **Humans:** Autonomous AI alone hit **`0%` (`0/6`)** at `2×` tokens; with Human Direction Clover hit **`83.3%` (`5/6`)** at `-53%` tokens.

*(Note: `Kimi K3.1 2.8T` is already non-`BF16` upstream, so its `HG`/`K31H` packs shrink `1,393 → 1,357 / 753 GiB` rather than `4×`, pending live 8-GPU run.)*

**Two Engine Rules:** (1) Pack oversized `BF16` models into `HG` instead of fighting OOMs. (2) Verify `N = 1`, then upload verified `.hg`/`.hgpack` weights to Hugging Face before releasing rented GPUs.

---

## 2. Clover System — Five Pillars Around the Engine
1. **Persistence & Compaction:** Git-backed Markdown memory graph in RAM (`/dev/shm`, typed `corrects` edges, secret redaction in `0 ms`). SQLite WAL locally; **PostgreSQL** on a persistent host for multi-worker queues and Growth Triads (never trapped in a disposable GPU container). **NVIDIA-style Structured Compaction (`8/8` tests):** replaces lossy summaries with deterministic deterministic handoff digests (`files_read`, `files_edited`, `verified_ok`, `failed_attempts`, atomic call/response pairs) + bounded `archive_recall(query)` over `turns.jsonl` so nothing is ever lost.
2. **Awareness & SWIFT Prefix Fan-Out:** Live multi-host proprioception every `2 s` (CPU, RAM, disk, VRAM, toolchains, `tok/s`, running vs free resources) **before** choosing hardware or launching work. Byte-static system prompt prefix (`0.32 ms` / `33×` prefill benchmark; `0.45 ms` on `Qwen4-35B-HG4`); dynamic state goes in the user-turn header; `STOP_AND_ASK` gate protects human boundaries. **SWIFT-style Shared KV Fan-Out (`4× 16,384`):** placing shared read-only docs in `messages[0]` enables **`4/4` `prefix_hit=True`** at **`11.3–11.5 ms`** Host-RAM restore (`~90×` faster than `~1,070 ms` re-prefill).
3. **Orchestration:** Separate **Controller, Workers, Verifiers**. Isolated `git worktree` per worker with disjoint `owned_paths`, feature-scoped `CONTEXT.md`, and prerequisite-gated `TODO.md`. Write-lock `tests/**` outside the model (`verified_pass`, never majority vote). **Host-RAM Session Parking:** on `Qwen4-35B-HG4` (`1× 24 GB RTX 3090`), `4` live decode slots + pinned Host RAM parked up to **`N = 32`** agent sessions (`96/96` turns, `0` errors, `100%` hit rate, `3.4–3.6 ms` restore, flat **`22.2 GiB` VRAM** = `22,768 MiB`). Across multiple GPUs, fleet capacity scales as **`GPUs × 4` active slots** over `4.20 B/tok` `tsock://`.
4. **Capabilities (deterministic First):** **Use deterministic code and tools where we already have efficiency — like `x-cruncher` — instead of guessing with AI.** Run deterministic CPU libraries first (*exact math, AST/compiler/API checks, conformal forecasting*), escalate to Frontier models only on objective failures or wide-domain critique, and load specialist `HG` experts strictly for their window. *(Desktop control example: Freefall + `18.4 µs` Micro-Eye finishes 5–7 step workflows in `0.41–0.75 s` on `1× 24 GB` GPU.)*
5. **Improvise:** Separate technical `obstacle` from human `boundary`; reroute to free hands (other GPUs/CLI); stream continuously via PostgreSQL `FOR UPDATE SKIP LOCKED` (no batch wave barriers); circuit-break hung ports (`180s`).

---

## 3. Clover Team — Five Roles & Two Laws

Clover Team and Clover System are **not tied to any specific model, vendor, or machine** — keep the roles and swap any GPU fleet or model to fit your budget and privacy:

- **1. Lead:** An **intelligent, efficient AI model** — plans, builds automated code checks, keeps token burn lean, manages queues, delegates heavy work, and **gets Architect sign-off before major changes to the system**.
- **2. Reviewer:** A **pro / strong AI model from a *different* model family than the Lead** — independent `O(1)` second pair of eyes on plans, `N = 1`, and `N = 10` (no self-review blind spots), and **gets Architect sign-off (with Lead) before major changes**.
- **3. Architect:** **The human** *(the only human role)* — owns Direction, taste, boundaries, and final sign-off before major changes or scaling past `N = 1`.
- **4. Engineers:** **Local / self-hosted AI models** — cost-effective high-throughput `O(N)` token burning across **multiple GPUs** connected over fast `tsock://` binary sockets (`$0` marginal API cost).
- **5. Specialist:** On-demand domain AI model (vision, image, video, audio, proofs, folding) — loaded only for its window and unloaded right after.

- **Law A — Team Player:** Lead and Reviewer align *before* execution, **get Architect sign-off before major system changes**, and let each role do what it does best.
- **Law B — Turtle Cycle (`N = 1 → N = 10 → Continuous Stream`):** Build & verify **`1`** real item + get Architect sign-off → run **`10`** diverse items to forge automated code checks & log the Growth Triad → stream **`1 → Peak → 0`** (release rented GPUs back to `$0/hr` when done).

*(Reference setups like `RTX 3090`, `Qwen4`, and `PostgreSQL` are measured examples across single or multi-GPU fleets — not locked requirements.)*

---

*Visual guides & benchmarks: [`cloverframework.com/hg-format/`](https://cloverframework.com/hg-format/) · [`/ai-system/`](https://cloverframework.com/ai-system/) · [`/team/`](https://cloverframework.com/team/) · [`/x-cruncher/`](https://cloverframework.com/x-cruncher/) · [`/alphafill-qc/`](https://cloverframework.com/alphafill-qc/) · [`COST_AND_OUTCOMES_REPORT.md`](https://github.com/cloverone/clover-framework/blob/main/COST_AND_OUTCOMES_REPORT.md).*
