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

2. **[`Clover-Engine.md`](./Clover-Engine.md) — The `HG` Engine (`HG4` / `HG8` C11 + CUDA/ROCm Kernel)**
   - Model-independent Hadamard-Grouped weight format & native Tensor-Core engine (`libhg_cuda_accel.so`, `hg.py`, `hg_media_pack_and_run.py`) across **LLMs, Vision, Image DiTs, Video DiTs, and Audio/Music**.
   - **Rule:** When an open model is too large or slow in `BF16` for `24 GB` GPUs, convert it to `HG` and run it — and publish converted `HG` checkpoints to Hugging Face so conversion work is never wasted.

3. **[`Clover-System.md`](./Clover-System.md) — Why the Engine Alone Is Not Enough**
   - The nervous system around the `HG` Engine that makes it `5×–20×` faster, safer, and stateful:
     - **Slot-isolated multi-request clubbing** (`up to 32 slots/GPU`) + **`33×` static `messages[0]` prefix cache** (`0.32 ms` restore),
     - **`43 KB` C11 `cloverd` spinal wire** & `4 B/tok` `tsock://` binary sockets,
     - **`0B` computed specialists first** (*"use legs before hands"* — exact math, AST/API verifiers, forecasting, defeasible rules),
     - **Live 4-part host proprioception** (`/dev/shm/clover-body/state.json`) & two-hand motor equivalence,
     - **Persistent `/dev/shm` living Git memory graph** (`<0.4 ms` recall, `corrects` belief-collapse, `0B` secret redaction) + **PostgreSQL** server concurrency & telemetry,
     - **Isolated per-feature `git worktree`s** with feature-scoped `CONTEXT.md` & prerequisite-gated `TODO.md` + out-of-workspace test protection (`WorkspaceVerificationGuard`),
     - **Sovereign Ed25519 capability group rooms**.

4. **[`Clover-Team.md`](./Clover-Team.md) — Customizable Team Structure & Production Line**
   - Defines **who takes which role** across Human(s), Frontier AI, and Open/Hosted Specialist Models — **customizable by every user or organization to match their own team**, executed via `1 → 10 → Continuous Non-Batched Stream` Turtle Cycles and on-demand elastic scaling.

---

## Pre-Task Self-Check (Verify Automatically After Reading `1–4`)

- **Framework:** Am I starting from observed reality (`N = 1`) under Human Direction, and recording `(attempted, worked, did_not_work)` without judgment?
- **Engine:** Are heavy `BF16` models packed into Clover `HG` so they fit cleanly on `24 GB` GPUs, with reusable `HG` repos pushed to Hugging Face?
- **System:** Did I inspect **all** reachable hosts (`local + ~/.ssh/config` persistent servers vs. stateless ephemeral rented GPUs so PostgreSQL/durable state never lives solely on a disposable GPU box)? Am I **walking with `0B` deterministic legs** before using LLM hands, **using the other free hand** (`GPUs 1..N`) whenever one hand (`e.g. GPU 0`) is busy holding work, keeping `messages[0]` static, clubbing GPU requests, and isolating parallel features in separate `git worktree`s with scoped `CONTEXT.md`/`TODO.md`?
- **Team:** Am I honoring the active roster in `Clover-Team.md` (no generic subagent clones, right specialist per phase, continuous non-batched stream, elastic on-demand GPUs released to `$0/hr` when done)?
