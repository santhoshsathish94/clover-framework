# Clover-System.md — Layer 3: The Organism That Multiplies the Engine

> **Chain:** [`Clover-Framework.md`](./Clover-Framework.md) &rarr; [`Clover-Engine.md`](./Clover-Engine.md) &rarr; **`Clover-System.md`** &rarr; [`Clover-Team.md`](./Clover-Team.md) (Indexed by [`AGENTS.md`](./AGENTS.md))

---

## 1. Why Clover System Matters (The Vehicle Around the Engine — Not a Human Brain)

We do not compare AI systems to a human brain — **we are nowhere near a human brain**, and pretending otherwise confuses raw model capability with human judgment.

Instead, think of a **moddable hybrid car**:
- **The Human = The Driver at the Wheel** (chooses the destination, starts in 1st gear `N = 1`, and owns Direction and accountability).
- **`Clover-Framework.md` = The Rules of the Road** (look before accelerating; don't floor cold tires into a blind corner).
- **Main Engine (`Qwen4-HG4` GPU Servers) + Electric Hybrid Controller (`Carbon`):** `Qwen4-HG4` GPU servers are the scalable main engine (bolt in 1, 3, or 6 servers when you need raw `$0/1M token` horsepower); `Carbon` is the electric hybrid motor & ECU that reads the road and decides when a mile needs smart steering, `0B` mechanics, or full main-engine boost.
- **Safety Gear & Diagnostic Software (`Claude Opus` + `0B` Brakes):** Inspects `N = 1` and `N = 10` test laps and locks `0B` ABS/safety interlocks so nothing spins out at full speed.
- **`Clover-System.md` (`clover-ai-system/`) = Circuits, Sensors, Dashboard Monitors & Lanes** (`32`-slot clubbing gearbox, `43 KB` C11 `cloverd` wiring, sensors, multi-host monitors, `/dev/shm` Git logbook, PostgreSQL, and isolated `git worktree` lanes) **plus Custom Bolt-On Mods** (`nitro boost` / `flamethrower` specialists like `Z-Image`, `Qwen-Image-Edit-HG4`, `Wan2.2-HG`, `ACE-Step-HG` mounted strictly for today's mission and unbolted when done).

AI agents frequently remember the Framework and the Team while forgetting the Vehicle System in between. **Always apply all 7 Clover System subsystems below:**

---

## 2. Seven Core Clover System Mechanisms

### 1. Slot-Isolated Request Clubbing + `33×` Static Prefix Cache
- **Request Clubbing (`src/tools/hg4-fusion-gateway/`, `complete_multi_slot`):** Batches up to `32` concurrent independent requests per `24 GB` GPU into shared-weight CUDA matrix waves with bit-exact wall isolation (`clubbed[u] == solo[u]`). Each `24 GB` GPU operates like a standalone multi-slot server (`4,366–10,288 tok/s` clubbed on `Qwen-35B-HG4`).
- **Byte-Stable `messages[0]` Prefix Cache (`system/proprioception.py`):** System instructions (`messages[0]`) remain 100% static in GPU VRAM (`0.32 ms` prefix restore, `33×` faster prefill). Dynamic telemetry (clock, active senses, GPU pulse) is placed strictly on the current user-turn header (`LiveProprioceptionState.render_header()`).

### 2. `43 KB` C11 `cloverd` Spinal Wire & `4 B/tok` `tsock://` Binary Mesh
- Streams raw 32-bit token IDs over `tsock://` sockets at `4.0–4.2 Bytes/token` (`49.4×` smaller than JSON SSE) and coordinates sensory reflexes (`DirectSound` zero-ASR `16 kHz` voiceprint lock, `1080px` saccadic vision, `RTF 0.03` multilingual/Indic speech).

### 3. `0B` Computed Specialists First (*"Use Legs Before Hands"*)
- **Computed > Predicted (`studio/clover/clover_v6_system.py`, `local_tool_packs.py`):** Never burn LLM tokens where deterministic CPU code computes exact truth in milliseconds:
  - `xcruncher_exact_math`: Exact big-integer `A*B`, `A^B`, `N!`, and BBP $\pi$ (`<1 ms`).
  - `forecast_series_0b`: Periodogram + Harmonic OLS + Split-Conformal `P10/P50/P90` forecaster (`<50 ms`).
  - `resolve_defeasible_rules_0b`: Deterministic rule & exception resolver (`180/180`).
  - `python_ast_verify` & Deterministic API/Regex Verifiers (`NCBI`, `arXiv`, `Crossref`, unit/schema checks): Enforce hard quality gates at `$0` token cost.

### 4. Live Multi-Host Proprioception & Two-Hand Motor Equivalence (`system/body_awareness.py`)
- **Inspect *Every* Reachable Body (`Local + Persistent SSH Hosts + Ephemeral Rented GPUs`):** Always check both the local machine *and* configured SSH hosts (`~/.ssh/config`), distinguishing **persistent hosts** (durable Linux/VPS servers where PostgreSQL, Git mirrors, and long-lived state belong) from **ephemeral rented GPU nodes** (stateless `$0.80–$1.20/hr` compute muscles that can be destroyed at any moment with zero data loss — **never** host your primary PostgreSQL database solely inside an ephemeral rented GPU container!).
- `GPUBodyAwarenessOrgan` tracks **`available`**, **`running`**, **`required`**, and **`changes`** across all hosts (`CPU` threads/load, `RAM`, `/dev/shm` RAM-disk, `NVMe` free GiB, NIC bandwidth, per-GPU `VRAM`/`decode_tok_s`, `toolchains`, `extra_bodies`) in `/dev/shm/clover-body/state.json` (`<0.1 ms` read).
- **Walk With Legs, Reach With the Free Hand (Motor Equivalence):**
  - When deterministic code can answer or verify (`math`, `AST`, `API IDs`, `regex`), **walk with `0B` legs** rather than burning neural "hand" tokens.
  - When one GPU, port, or host ("one hand") is holding an active job (such as a live voice session on `GPU 0`), **leave that hand undisturbed and dispatch work to the other free hands (`GPUs 1..N` or another host)** automatically.

### 5. Persistent `/dev/shm` Living Git Memory + PostgreSQL Concurrency & Telemetry
- **In-RAM Relational Memory Graph (`system/hot_memory_graph.py`, `companion_memory.py`):** Keeps human-readable Markdown skills & `GROWTH_JOURNAL.md` in `/dev/shm/clover-memory` (`<0.4 ms` BM25 + 384-d RRF recall across English, Tanglish & Tamil; `2s` async Git sync). Typed edges (`corrects`, `refines`) collapse superseded beliefs automatically, and `scrub_sensitive_secrets_0b` blocks keys/tokens/cards from ever persisting.
- **PostgreSQL for Concurrent Server Work (`clover_db.py`):** Multi-worker queues, Growth triads (`attempted / worked / didn't work`), and `CloverMetricsLedger` telemetry (`used vs. unused models/tools`, `decode tok/s`, parallel instance count, retry cycles) **always use PostgreSQL** — never SQLite under concurrent multi-worker load.

### 6. Isolated Per-Feature Git Worktrees + Scoped `CONTEXT.md` & `TODO.md` (`multi_agent_constellation.py`, `agent_workspace.py`)
- Parallel workers never collide on one checkout or drown in global chat history:
  - Every feature/engineer gets an **isolated `git worktree`** with pairwise-disjoint `owned_paths`, plus only the overall goal and its feature-specific **`CONTEXT.md`** and prerequisite-gated **`TODO.md`** (`todos` + `todo_deps`).
  - **`WorkspaceVerificationGuard` & `run_pristine_verification`:** Locks `tests/**`, `conftest.py`, and `.venv/**` outside the model and runs acceptance tests from an out-of-workspace shadow vault (selecting winners strictly by `verified_pass`, never majority voting).

### 7. Sovereign Cryptographic Group Rooms (`system/group_rooms.py`)
- Isolates each shared GPU studio (`grp_...`) with dedicated Ed25519 SSH keys, `#capability` invite links, private `/dev/shm` memory, and 1-tap revoke.

---

## 3. Next Link in the Chain (&rarr; `Clover-Team.md`)

With Framework rules, `HG` Engine efficiency, and Clover System infrastructure in place, **[`Clover-Team.md`](./Clover-Team.md)** defines how Humans, Frontier AI, and Specialist `HG` GPUs organize into a customizable production team.
