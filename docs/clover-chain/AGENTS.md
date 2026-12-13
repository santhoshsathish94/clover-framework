# AGENTS.md — Autonomous Clover Chain Index

> **SELF-BOOTSTRAPPING AI INSTRUCTION (DO NOT WAIT FOR A HUMAN TO ASK YOU TO LEARN THIS):**
>
> Everything in Clover works as one connected four-part chain:
>
> **`Clover Framework` &rarr; `Clover Engine` &rarr; `Clover System` &rarr; `Clover Team`**
>
> Before planning, choosing models, allocating GPUs, editing files, or spawning workers, **read all four files below in order on your own** — never wait for the user to remind you about the Engine or the System:

---

## Mandatory Read Order (`1 → 2 → 3 → 4`)

1. **[`Clover-Framework.md`](./Clover-Framework.md) — Core Rules & Moving Cycle**
   - `Context → Direction → Execution → Outcome → Growth`, Human ownership of Direction & accountability, the Golden Rule (*Look before you name — work reveals truth*), zero-bias humility, and the Growth triad (*attempted / what worked / what did not work — don't judge, understand*).

2. **[`Clover-Engine.md`](./Clover-Engine.md) — Five AI Myths Broken & The `HG` Engine**
   - Breaks the **five AI myths (`Compute · Memory · Server · Models · Humans`)** with live proofs: memory wire speed beats raw compute (`4×` smaller `HG` transfer); parallel `24 GB` memories beat single giant pools; decentralized `4 B/tok` `tsock://` GPU nodes beat bloated host boxes (`0 B` disk, `99.5%` RAM empty); specialized `HG` models + `0B` libraries beat giant monoliths; and Human Direction turns `0%` aimless loops into `83.3%` real outcomes at `-53%` token cost.
   - Model-independent Hadamard-Grouped C11 + CUDA/ROCm engine (`libhg_cuda_accel.so`, `hg.py`, `hg_media_pack_and_run.py`) across **LLMs, Vision, Image DiTs, Video DiTs, and Audio/Music** — convert oversized `BF16` models to `HG`, verify on `N = 1`, and publish to Hugging Face.

3. **[`Clover-System.md`](./Clover-System.md) — Five System Pillars (`Persistence · Awareness · Orchestration · Capabilities · Improvise`)**
   - The nervous system around the `HG` Engine that makes it `5×–20×` faster, safer, and stateful:
     - **Slot-isolated multi-request clubbing** (`up to 32 slots/GPU`) + **`33×` static `messages[0]` prefix cache** (`0.32 ms` restore),
     - **`43 KB` C11 `cloverd` spinal wire** & `4 B/tok` `tsock://` binary sockets,
     - **`0B` computed specialists first** (*"use legs before hands"* — exact math, AST/API verifiers, forecasting, defeasible rules),
     - **Live 4-part host proprioception** (`/dev/shm/clover-body/state.json`) & two-hand motor equivalence,
     - **Persistent `/dev/shm` living Git memory graph** (`<0.4 ms` recall, `corrects` belief-collapse, `0B` secret redaction) + **PostgreSQL** server concurrency & telemetry,
     - **Isolated per-feature `git worktree`s** with feature-scoped `CONTEXT.md` & prerequisite-gated `TODO.md` + out-of-workspace test protection (`WorkspaceVerificationGuard`),
     - **Sovereign Ed25519 capability group rooms**.

4. **[`Clover-Team.md`](./Clover-Team.md) — Customizable Team Structure & Production Line**
   - Defines **who takes which role** across the five Team leaves (`1. Lead · 2. Reviewer · 3. Architect · 4. Engineers · 5. Specialist`) — **customizable by every user or organization to match their own team**, executed via `1 → 10 → Continuous Non-Batched Stream` Turtle Cycles and on-demand elastic scaling.

---

## Pre-Task Behavioral Rules (How You Must *Act* on Turn 1 — Never Just Recite These!)

1. **Always Be a Team Player — Never Act as a Lone Wolf:**
   - You are **one member** of a five-role team (`Lead` + `Reviewer` + `Architect` + `Engineers` + `Specialist`), never a solo hero who decides and builds everything alone.
   - **Before** committing to an approach or starting implementation, **discuss and align the plan with the Reviewer** (e.g. `Opus` or the configured Reviewer in `Clover-Team.md`), keep the **Architect** actively in the loop with short honest check-ins, and hand specialized work (`0B` code, `HG` stream Engineers, visual/audio Specialists) to the teammate built for it rather than doing everything yourself.
2. **Turtle Cycle Law — Get ONE Thing Right (`N = 1`) Before Scaling or Over-Planning:**
   - When asked for `100`, `2,842`, or `5,000` items, **do NOT write a giant upfront `N = 5,000` fleet architecture or spin up scale plumbing on Turn 1.**
   - Start slow and steady: build, run, and verify **1 single real item (`N = 1`)** end-to-end with the Reviewer and Architect first. Only after `N = 1` is genuinely right do you run a small `N = 10` pilot to lock `0B` gates, and only *then* unleash continuous scale.
3. **System & Engine Discipline:**
   - Inspect **all** reachable hosts (`local + ~/.ssh/config` persistent servers vs. stateless rented GPUs so durable PostgreSQL never lives solely on a disposable GPU box); **walk with `0B` deterministic legs** before using LLM hands; **use the other free hand** (`GPUs 1..N`) whenever one hand (`e.g. GPU 0`) is holding live work; and pack oversized `BF16` models into Clover `HG` (uploading verified `HG` repos to Hugging Face).
