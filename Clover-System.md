# Clover-System.md — Layer 3: Persistence, Awareness, Orchestration, Capabilities & Improvise

> **Chain:** [`Clover-Framework.md`](./Clover-Framework.md) &rarr; [`Clover-Engine.md`](./Clover-Engine.md) &rarr; **`Clover-System.md`** &rarr; [`Clover-Team.md`](./Clover-Team.md) (Indexed by [`AGENTS.md`](./AGENTS.md))

---

## Why Clover System Exists

`Clover-Engine.md` (`HG`) makes open models compact and fast on `24 GB` GPUs, **but a fast model engine alone is never enough.** **Clover System** (`clover-ai-system/`) builds five essential system pillars around the engine so AI agents remember across cycles, know their live environment, coordinate cleanly without collisions, pick the right tool for each job, and adapt mid-flight:

---

## The Five Pillars of Clover System

### 1. Persistence — Long-Term Markdown + Relational Graph Memory + PostgreSQL
- **Canonical Markdown + In-RAM Typed Graph (`system/hot_memory_graph.py`, `k3_memory_graph.py`, `companion_memory.py`):** Human-readable Git Markdown files (`SKILL.md`, `GROWTH_JOURNAL.md`, `CONTEXT.md`, `topics/*.md`) live in RAM (`/dev/shm/clover-memory`) backed by typed directed edges (`corrects`, `refines`, `challenges`, `supports`, `caused_by`, `depends_on`). When note B `corrects` note A, `trace_evolution_chain` automatically collapses `A -> B` in `< 0.4 ms` (BM25 + 384-d RRF across English, Tanglish & Tamil), `scrub_sensitive_secrets_0b` redacts keys/tokens in `0 ms`, and `MemoryGitRepoSyncer` flushes async Git commits in `2.0 s`.
- **SQLite WAL Locally vs. PostgreSQL 16 MVCC for Fleets:** Single-device Studio sessions use `CloverDB` SQLite WAL (`system/clover_db.py`), while **concurrent multi-worker server queues, telemetry, and Growth triads (`attempted / worked / did_not_work`) always use PostgreSQL on a persistent host** (never SQLite under multi-worker load, and never stranded solely inside a disposable rented GPU container).

### 2. Awareness — Knowing Capabilities, Live Resources, Senses & Boundaries
- **Multi-Host Resource Awareness (`system/body_awareness.py`):** `GPUBodyAwarenessOrgan` samples `available`, `running`, `required`, and `changes` every `2.0 s` into `/dev/shm/clover-body/state.json` (`< 0.1 ms` read) across the local machine, persistent SSH servers (`~/.ssh/config`, e.g., any CPU server), and rented GPU servers (CPU threads/load, free RAM, `/dev/shm`, disk, NIC, CLI toolchains, per-GPU VRAM & `decode_tok_s`).
- **Static Prefix Cache + Direct Senses & Boundaries (`proprioception.py`, `constitution.py`, `defeasible_rules.py`):** Keeps `messages[0]` 100% byte-static in VRAM (`0.32 ms` prefix restore, `33×` faster prefill) by placing dynamic host/sense state on the user-turn header; perceives `16 kHz` audio directly via `< 5 ms` `SpeakerVoiceLock` and `1080px` screens via static-frame gating (`0` wakeups when unchanged); and enforces `STOP_AND_ASK` human boundaries (`evaluate_boundary_gate`) before execution.

### 3. Orchestration — Controller, Workers & Verifiers With Isolated Worktrees, Context & Todos
- **Isolated Per-Feature Worktrees (`system/multi_agent_constellation.py`, `agent_workspace.py`):** Separates work into **Controller, Workers, and Verifiers**. Every parallel worker runs in its own isolated **`git worktree`** with pairwise-disjoint `owned_paths`, receiving *only* the overall goal, its feature-scoped **`CONTEXT.md`**, and its prerequisite-gated **`TODO.md`** (`clover_todos` + `clover_todo_deps`).
- **32-Slot GPU Clubbing, Host-RAM Session Parking, C11 Binary Wire & Out-of-Model Test Guards:** Each `24 GB` GPU clubs active decode slots into shared-weight matrix waves (`clubbed[u] == solo[u]`) and parks up to `32` interleaved agent sessions (`KV + GDN`) in pinned Host RAM (`3.4–3.6 ms` restore, `100.0%` hit rate verified live at `N = 16` & `N = 32` on `1× RTX 3090`, `flat 22.2 GiB VRAM`) over the `43 KB` C11 `cloverd` wire (`4.20 B/tok` `tsock://`, `49.4×` smaller than JSON SSE); shared GPU servers isolate groups via per-room Ed25519 SSH keys (`host_provisioner.py`) and `#cap_` capability rooms (`group_rooms.py`); and `WorkspaceVerificationGuard` write-locks `tests/**` outside the model so Verifiers select winners strictly by shadow-vault `verified_pass` — never majority voting.

### 4. Capabilities — Selecting `0B` Libraries, Frontier Models, or Open-Weight `HG` Experts
- **Right Tool for Each Job (`clover_v6_system.py`, `local_tool_packs.py`, `v4_frontier_specialists.py`, `TopKToolRouter` saving `> 90%` schema tokens):**
  1. **Deterministic `0B` Libraries First (*walk with legs*):** Exact big-int math (`xcruncher_exact_math` `< 1 ms`), `0B` spectral + conformal forecasting (`< 50 ms`), `180/180` defeasible rule resolution, `ExactSymbolTape` quote/number checks, `python_ast_verify`, and official API verifiers (`NCBI`, `arXiv`) execute on CPU at `$0` token cost.
  2. **Frontier Models Where Wide-Domain Synthesis or Independent Critique Is Needed** (escalating strictly on objective test/compiler failures in `fusion_router.py`).
  3. **Expert Open-Weight `HG` Models Where Stream Speed & Domain Craft Shine:** `Qwen4-35B-HG4` (code/streams), `Goedel-Prover-32B-HG4` (Lean 4), `Z-Image-Turbo` / `Qwen-Image-Edit-HG4` (visuals), `Wan 2.2-HG` (`720p@24fps` video), `ACE-Step 1.5-HG` (music), and `NatureLM-HG4` — loaded on demand via `GpuMediaLeaseManager`, verified on `N = 1`, published to Hugging Face, and unloaded when done.

### 5. Improvise — Live Monitoring, Switching Free Hands & Non-Batched Adaptation
- **Motor Equivalence & Obstacle Switching (`coordinator_brain.py`, `clover_lb_8790.py`):** Continuously monitors live progress (`CloverMetricsLedger`, `body_awareness` `changes`). When one hand (`GPU 0` holding a live voice call, or Browser hitting a technical obstacle) is busy or blocked, `classify_tool_failure_0b` separates a technical `obstacle` from a human permission `boundary` and automatically routes work to the **other free hand** (`GPUs 1..N` or Linux Terminal/CLI).
- **Continuous Non-Batched Stream & Self-Healing Leases:** Workers pull via PostgreSQL `FOR UPDATE SKIP LOCKED` with zero batch wave barriers (fast tasks overtake slow tasks freely), `180s` dead-port circuit breakers quarantine hung endpoints so healthy workers reclaim stalled items, and extra GPU servers hot-onboard mid-run in `< 3 min`.

---

## Next Link in the Chain (&rarr; `Clover-Team.md`)

With these five Clover System pillars running around the `HG` Engine, read **[`Clover-Team.md`](./Clover-Team.md)** to configure how your Humans, Frontier AI, and Specialist `HG` GPUs operate together.
