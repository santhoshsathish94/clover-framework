# Clover AI System — Host-Native Multi-Agent Builder & Full `AGENTS.md` Architecture

**Branch:** `feat/clover-ai-system` (strictly no PRs to `main`)
**Primary Host:** `74.82.203.78:40915` (`4× NVIDIA RTX 4090` = `96 GiB VRAM`, `96-thread AMD EPYC 7K62`, `251 GiB RAM`, `250 GiB NVMe`)

---

## 1. Core Architectural Mandate (Human Direction)

1. **100% Host-Native Execution — Thin Web UI Only:**
   - Everything (`CloverCoordinatorBrain`, `MultiAgentConstellation`, `AgentWorkspaceSandbox`, `context.md`, `todo.md`, SQLite `SystemMetricsLedger`, 3× `Qwen3.6-35B-A3B-HG4` Brain workers on `GPUs 0..2`, and `PaddleOCR-VL-1.6` + `Parakeet-TDT-0.6B-v3` + `Kokoro-82M` Sense Daemon on `GPU 3`) runs **directly on the Host** (`127.0.0.1:8080` on the GPU/CPU server).
   - **Zero laptop compute pollution:**
     - **Direct SSH port-forward mode (`ssh -p 40915 root@74.82.203.78 -L 8080:localhost:8080`):** User opens `http://localhost:8080/` and gets the full Botanical OpenUI Studio v3 served directly from the Host.
     - **Local Thin Relay mode (`http://127.0.0.1:8765/`):** When a user launches the lightweight UI locally and enters an SSH host, `SSHHostManager` provisions/starts the **Host Clover Studio Daemon (`127.0.0.1:8080`)** on the remote server, opens a secure `127.0.0.1:<local> -> 127.0.0.1:8080` SSH tunnel, and proxies `/api/*` + `/api/events` directly to the Host Daemon so **100% of agent execution, CPU/RAM/Disk workspace builds, `context.md`/`todo.md`, and multi-GPU inference execute on the Host**.

2. **Real Agentic CPU / RAM / Disk Builder Sandbox (`agent_workspace.py`):**
   - Agents on the Host get structured, boundary-enforced access to CPU, RAM, and NVMe disk inside per-project/conversation workspaces (`/workspace/clover-workspaces/<workspace_id>/`):
     - `workspace_list_files(subpath=".")`: Inspect project directory tree & file sizes.
     - `workspace_read_file(path, start_line=1, end_line=200)`: Read source code, logs, configs, or `context.md` / `todo.md`.
     - `workspace_write_file(path, content)`: Create/overwrite source files inside workspace (guarded by extended `VerificationPolicy` from `docs/runtime-enforcement/write_guard.py` + `test_*.py`/`*_test.py`).
     - `workspace_edit_file(path, old_str, new_str)`: Exact surgical string replacement on existing files.
     - `workspace_search(pattern, subpath=".")`: Fast regex search across workspace files.
     - `workspace_install_packages(ecosystem="pip"|"npm", packages=[...])`: Installs libraries into an **isolated per-workspace `.venv` or `node_modules`** (never mutating the Host's `/venv/main` model-serving environment; strict package-name regex rejecting URLs/shell metacharacters; requires `STOP_AND_ASK` or explicit builder Direction boundary).
     - `workspace_run_command(argv_or_cmd, timeout_sec=60)`: Executes builds, compilers (`gcc`, `g++`, `nvcc`, `cargo`), apps, and test suites inside the workspace's isolated `.venv` using CPU/RAM limits (`RLIMIT_AS`, process-group timeout kill `os.killpg`), plus **out-of-model verification protection** (OS unprivileged user / `0444` lock when root on Linux + out-of-workspace SHA-256 shadow vault that detects & reverts any unauthorized mutation to trusted verification files).
     - `workspace_register_tool(tool_name, description, entrypoint_py, fn_name)`: Allows Clover agents to **build a brand-new Python tool on disk, self-test it, and hot-register it** into the session's `CloverCoordinatorBrain` tool registry!

3. **True Multi-Agent GPU Constellation (`multi_agent_constellation.py`):**
   - Fixes **both** reasons GPUs 1–3 were idle:
     1. Fixes `_REMOTE_PROBE_PY` missing outer `break` in `host_provisioner.py` AND exposes individual per-GPU worker endpoints (`:8791` `GPU 0`, `:8792` `GPU 1`, `:8793` `GPU 2`) alongside `:8790` gateway + `:8794` `GPU 3` Senses.
     2. Implements `AGENTS.md` §4 & §8 **Coherent Multi-Agent Delegation** with 3 automatic dispatch modes:
        - **Fast Single-Agent (`1 GPU` / `0B`):** Simple Q&A, `/math`, `/forecast`, `/pi`, `/ast` — coherent focus without wasted parallelism.
        - **Parallel Subagent Builder (`GPUs 0, 1, 2` concurrent `todo.md` workers):** Coordinator decomposes multi-part builds into `todo.md` items with `depends_on` and disjoint `owned_paths`, dispatches ready `todo` items concurrently across `GPU 0`, `GPU 1`, `GPU 2` (enforcing per-subagent `owned_paths` write locks so two subagents cannot race on the same file!), then runs independent integration verification.
        - **Parallel Diverse Solver + Goldfish Critic (`GPUs 0, 1, 2` concurrent reasoning):** For hard single-target math, code synthesis, or root-cause tasks, `GPU 0` (Analytical/Direct Solver) and `GPU 1` (Programmatic/Python-Sandbox Verification Solver) execute simultaneously, while `GPU 2` runs as a **Zero-Sunk-Cost Goldfish Critic** reviewing both candidates + deterministic tool/test outputs before Outcome acceptance.

4. **100% Authentic `AGENTS.md` (§§1–9) Living `context.md` & `todo.md` Engine:**
   - Every task/conversation maintains **two real, inspectable Markdown files** in `<workspace>/`:
     1. **`context.md`** — Updated **after EVERY cycle (favorable and unfavorable)** BEFORE the next cycle starts (`AGENTS.md` §§5–6), recording all 8 required Section 5 handoff sections:
        - *Human Direction & Boundaries*
        - *Intended Outcome*
        - *What Was Known*
        - *What Was Tried (including Subagent delegations & GPU assignments)*
        - *What the System Showed (verified tool/test outputs)*
        - *What Was Ruled Out*
        - *What Remains Unknown*
        - *What Changes in the Next Cycle (Growth)*
     2. **`todo.md`** — Dependency-tracked Markdown checklist (`- [ ]` / `- [~]` / `- [x]` / `- [!]`) with subtask IDs, `depends_on`, assigned Subagent/GPU, and verification status, synced with SQLite.
   - **4-State Discernment (`AGENTS.md` §9):** Explicit `PROCEED` | `ASK_CLARIFY` | `DO_NOT_KNOW` | `REFUSE` state machine — unknowns are surfaced rather than guessed, and boundary crossings pause cleanly.
   - **Stagnation Stop (`AGENTS.md` §§1, 6):** Computes a normalized failure signature each cycle; if 2 consecutive cycles produce the identical failure signature without new Context/tool evidence, stops deliberately and reports what was learned + what human input is needed instead of burning blind retries.
   - **Visible Record & Accountability (`AGENTS.md` §§5, 8):** Every response reports the exact path of `context.md` & `todo.md`, which GPUs/subagents executed, what boundaries held, and what was checked vs. unchecked — and Studio UI surfaces a live **`Context & Todo` + `Workspace`** view alongside symbol-first controls (`+`, `/`, camera, mic, speaker, `↑`).

---

## 1A. Grounded Context: Prior Clover Empirical Findings + 2025–2026 World Research

Before finalizing implementation, we gathered both **internal Clover repository evidence** and **external primary literature**:

### Internal Clover Empirical Findings & Reusable Modules (`clover-framework`)
1. **Reusable Audited Modules Already in Repo (`clover-ai-system/src/tools/hg4-fusion-gateway/` & `studio/clover/`):**
   - `clover_cycle_engine.py`: `AGENTS_MD_SHA256` provenance, 8-field `CloverContextRecord` (`AGENTS.md` §5), normalized attempt/error fingerprints, `blind_retry_blocked` (`AGENTS.md` §6), `check_verification_boundary_tamper`, and tail-only handoff notes (`to_compact_tail_note`) preserving `>95%` GPU LCP prefix cache hit rate!
   - `clover_todo_store.py`: Thread-safe SQLite WAL + `RLock` + `depends_on` cycle/prerequisite enforcement + atomic `NamedTemporaryFile` `<task_id>.todos.md` mirror.
   - `ReplicaPoolBackend` (`cluster_scheduler_mcp2.py`): Prefix-Affinity (`compute_prefix_hash`) sticky GPU routing + Least-In-Flight spillover + automatic peer failover.
   - `local_terminal.py` (`studio/clover/`): `QUIET_GIT` (`GIT_TERMINAL_PROMPT=0`, `GIT_PAGER=cat`, `GIT_EDITOR=true` — prevents `git` interactive hangs!), bounded output capture, and risky-command patterns.
   - `Santhoshsathish94/Qwen3.6-35B-A3B-Clover-Harness-LoRA` + `fold_lora_into_c35_hg4.py`: Zero-overhead folded LoRA (`620/620` tensors) trained specifically so `Qwen3.6-35B-A3B` emits concise `<=45`-token reasoning + clean tool calls instead of runaway `<think>` chains!
2. **Phases `S0 → S7` Sealed Ablation Lessons (`71` tasks, `clover-studio-capabilities-ablation-context.md`):**
   - Blind self-reflection (`S2-ctrl`) gave **`+0` flips at `+133.3%` token cost**.
   - Mutating Turn-1 system prompts or tool lists mid-session destroys LCP KV/GDN cache (`1.09s -> 10.09s`).
   - Always exposing a giant tool catalog degrades tool-declined & math accuracy (`7,954 -> 3,968` tokens when pruned).

### External Primary Literature (`2025–2026`)
1. **OpenHands (`arXiv:2407.16741v3`) & `mini-swe-agent` (`>74%` SWE-bench Verified):** Host-side `ActionExecutionServer` owns CPU/RAM/disk/bash/web while UI only streams events; a small orthogonal toolset (`run_command`, `read/write/edit_file`, `search`, `web_search/fetch`, `exact_math`, `context/todo`, `register_tool`) beats bloated schemas, with stateless per-call `subprocess` execution.
2. **Anthropic Multi-Agent Research (`+90.2%` breadth-first), Google Scaling Science (`arXiv:2512.08296`: `+80.8%` decomposable vs `-70.0%` coupled sequential), & Berkeley MAST (`arXiv:2503.13657`):**
   - **Helps:** (a) Breadth-first Subagents on genuinely independent `todo` modules/research with explicit 4-part briefs (*Objective, Output Format, Tools, Boundaries*); (b) Parallel Candidate Worktrees across GPUs `0, 1, 2` selected by **executable verification** (`run_pristine_verification` / `0B` math); (c) Fresh-context reviewer (`GPU 2`) checking code/assumptions against deterministic evidence.
   - **Hurts (Dropped):** Splitting coupled sequential edits across parallel agents; chatty peer-to-peer debates; majority voting among correlated same-model answers when an executable check exists; mutating `exposed_tools` mid-run (`Manus`: keep tool schema fixed per run!).
3. **Manus Context Engineering (`2025-07-18`):** Deterministic `sort_keys=True` JSON serialization + fixed system prefix + sticky session-to-GPU routing for `10×` KV-cache efficiency; offload large observations (`>4 KB`) to workspace files and pass path + preview; recite `todo.md` + compact `context.md` handoff at the **attention tail**; keep errors visible in trace.
4. **Alita (`arXiv:2505.20286`, `87.27%` GAIA):** Minimal predefined core + self-evolving MCP/CLI tools where every agent-authored tool must pass an **automated self-test execution (`sample_input` -> exit `0` + JSON output)** before `SHA-256` registration!

---

## 2. Opus 5.5 Adversarial Debate Outcomes (13 Hardening Upgrades Adopted)

1. **Loopback Auth & Non-Root Agent User (`F1`, `F2`, `F3`):** Vast containers disallow `unshare -n`, so every internal port (`:8080` Studio Daemon, `:8790` Gateway, `:8791..8793` Workers, `:8794` Senses) enforces a `0600` daemon token, `/api/resume` binds `(pause_id, conversation_id)` + human-only credential (`X-Clover-Human-Token`), and on Linux `root` hosts agent commands execute as unprivileged `clover_agent` with strict env allowlist (`CLOVER_*`, `SSH_AUTH_SOCK`, `HF_*` stripped, `CUDA_VISIBLE_DEVICES=""` by default) + secret scrubbing on stdout/stderr.
2. **Trusted Endpoint Discovery & Idle-GPU Diagnosis (`F4`):** Verified `host_provisioner.py` already had outer `if gw_port: break`; GPUs 1–2 sat idle because `run_task` only issued 1 sequential request in flight at a time. Probe now checks socket owner/process before sending any bearer key (never to untrusted fallback ports) and returns explicit per-GPU `worker_ports` (`:8791`, `:8792`, `:8793`) + `:8794` sense port + `:8080` Host Studio port.
3. **Pristine Out-of-Model Verification Runner & `O_NOFOLLOW` Guard (`F5`, `F6`):** Extended `VerificationPolicy` protects `tests/**`, `test_*.py`, `*_test.py`, `conftest.py`, `pytest.ini`, `.venv/**/site-packages/**`, `*.pth`, `sitecustomize.py`, and `.clover/**` (emitting structured ledger events, never stdout `print()`). Outcome verification runs `python -I -m pytest --noconftest -p no:cacheprovider -c /dev/null` against an out-of-workspace pristine test copy so rogue `conftest.py`/`pytest.ini` cannot spoof green tests.
4. **Subprocess-Isolated Custom Tools (`F7`):** `workspace_register_tool` never `import`s agent code into the daemon; it runs a JSON-stdin/stdout subprocess inside `AgentSandboxRunner`, namespaced `ws_<conv>__<name>`, `is_0b_component=False` (`agent_built`), scoped per conversation via router overlay, gated by `STOP_AND_ASK` pinned to script `SHA-256`.
5. **Provenance-Tagged Grounding & `contextvars` Isolation (`F8`, `F9`, `F10`):** Replaced `threading.local` / shared `self.tape` with `contextvars.ContextVar`; fenced code blocks & file:line/version tokens are excluded from prose numerical checks; `sandbox_observation` cannot self-certify arbitrary `echo` claims without deterministic/test verification; parallel builder subagents get isolated `git worktree` branches + serialized `flock` package installs (`pip --isolated` / `npm --ignore-scripts`).
6. **Out-of-Workspace Authoritative `context.md`/`todo.md` + `A->B->A` Stagnation + Pure Relay (`F11`, `F12`, `F13`):** Authoritative `context.md` (all 8 §5 fields, verbatim Direction/Boundaries + `<2k`-token cycle digest) and SQLite-backed `todo.md` live outside the mutable workspace (mirrored read-only into `.clover/`). Stagnation catches `A->A` and `A->B->A` normalized signatures. Critic can reject, never approve without deterministic/sandbox evidence; unresolved disagreement yields `DO_NOT_KNOW`. Relay mode runs zero local brain/state, validates `Origin`/`Host`/`CSRF`, caps upload length, bounds SSE queues, and closes upstream cleanly on disconnect.

---

## 3. Step-by-Step Todo List & Test Matrix

| # | Todo ID | Module(s) | Automated & Live Verification |
|---|---|---|---|
| 1 | `fix-constellation-probe` | `host_provisioner.py` | Unit test verifying `:8790` beats `:8791..8793` regardless of `ps` order + per-GPU worker discovery (`:8791,:8792,:8793`) + `:8080` Host Studio Daemon launch. |
| 2 | `build-agentic-workspace` | `agent_workspace.py` | Unit tests (`python -W error`) covering: workspace path traversal/symlink/hardlink escape rejection; `VerificationPolicy` blocking edits to existing `tests/test_*.py` both via tool AND via `run_command` SHA-256 shadow vault / permissions; isolated `.venv` creation & package-name validation; timeout + process-group kill; dynamic `workspace_register_tool` hot-registration. |
| 3 | `build-multiagent-agentsmd` | `coordinator_brain.py`, `multi_agent_constellation.py` | Unit tests verifying: `context.md` (all 8 §5 fields) and `todo.md` written *between* cycles and injected into Cycle 2 prompt; stagnation stop on duplicate failure signature; 4-state discernment (`ASK_CLARIFY`, `DO_NOT_KNOW`, `REFUSE`, `PROCEED`); parallel 3-GPU subagent execution with disjoint `owned_paths` lock; Goldfish Critic cross-check. |
| 4 | `host-native-ui-relay` | `web_studio_server.py`, `web_studio_ui.html` | Unit + integration tests verifying: Host `:8080` direct serving AND local `:8765` thin HTTP + `/api/events` SSE/NDJSON relay over SSH tunnel; `/api/workspace` endpoint returning live `context.md`, `todo.md`, and built files; symbol-first UI buttons (`+`, `/`, camera, mic, speaker, `↑`). |
| 5 | `verify-live-builds-and-bench` | Live `74.82.203.78:40915` (`4× RTX 4090`) | (a) Live prompt asking Clover to install a library + build & pytest a multi-file Python app + custom tool on the Host (`96-core EPYC` + `4× 4090`), confirming `nvidia-smi` shows GPUs `0, 1, 2, 3` active; (b) Live public benchmark pack (`GSM8K`, `AIME 2024`, `HumanEval`, `CORD-v2`, `LibriSpeech`) with Multi-Agent Constellation; (c) Live Playwright browser verification on `http://127.0.0.1:8765/`. |

---

## 4. Verified Outcomes & Growth Ledger (`2026-12-03`)

1. **Automated Unit & Red-Team Suite (`test_piece10_agent_workspace_and_multiagent.py` + Pieces 1–9):**
   - `60/60` passing under `python -B -W error` on Linux `root` (`7.80s`) and `59 passed, 1 skipped` on Windows (`36.66s`, zero `ResourceWarning`s).
   - Caught & fixed PEP 3147 sub-millisecond `.pyc` staleness (`PYTHONDONTWRITEBYTECODE=1` / `-B`), `executes_commands=False` on `workspace_write_file`/`workspace_edit_file`, and all 5 final Opus 5.5 security/concurrency findings (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` + pre-`sys.path` `pytest` import, non-root `clover_agent` `git` privilege drop with `core.attributesFile=/dev/null`, shared `STOP_AND_ASK` worker-brain & worktree preservation across `MultiAgentConstellation` `resume()`, per-solve isolated `CloverCoordinatorBrain`, and serialized `_reconnect_lock` in `SSHHostManager.check_tunnel_health`).
2. **Live `4× NVIDIA RTX 4090 (96 GiB VRAM) + 96-Thread EPYC` Verification ([clover_4xrtx4090_constellation_public_benchmarks.json](../../benchmarks/clover_4xrtx4090_constellation_public_benchmarks.json)):**
   - **GPU Constellation Telemetry (`1,179` `nvidia-smi` samples):** Peak `100%` utilization across all 4 GPUs (`GPU 0..3`), `max_simultaneous_busy_gpus = 4`, single-shot `Qwen3.6-35B-A3B-HG4` pure decode speed **`131.59 tok/s`** (`644.89 ms` total wall, `73.43 ms` prefill).
   - **Linux Host Red-Team (`5/5` blocked):** `clover_agent` non-root `uid=999`, `/root/.clover/daemon_token` denied, `:8795/api/solve/resume` self-approval `HTTP 403`, rogue `conftest.py` + `os._exit(0)` defeated by JUnit XML count check, built-in tool shadowing blocked.
   - **Public Benchmarks:** `HumanEval` jumped from **`75.0%` (`6/8`) single-agent -> `100.0%` (`8/8`) 3-GPU Constellation (`Topology B`)**, `GSM8K` `1.76×` throughput speedup, concurrent `GPU 3` Senses `CORD-v2` `8/8`, `LibriSpeech` `96.59%` word recall, `Kokoro-82M` `7.08s` WAV.
3. **Human-First UX, True Engine Telemetry & Feature-Scoped Context/Todo (`k3` Real Human Work Gauntlet — `4/4 VERIFIED`):**
   - Removed unclickable `See/Hear/Speak/Act/Judge` header tabs, removed `1×/1.2×` rate clutter, removed boxy icon borders, and replaced jargon-heavy welcome cards with an ultra-minimal `How can Clover help?` screen.
   - `AGENTS.md` operates strictly as the universal system rule; `context.md` & `todo.md` are **feature-scoped** (`features/<feature-slug>/{context.md,todo.md}`) with **zero** files created on pass-by chat turns.
   - Verified 4/4 real human tasks end-to-end: (1) pass-by `"primes under 50 and their sum?"` (`0` tools, `0` files), (2) interactive `Solar System Explorer` webpage (`compact-solar-system-explorer`, rendered in Playwright with `0` console errors), (3) 3D octahedron ASCII `.STL` mesh generator (`model3d-gen-3d-py`, `12` facets, `2,475` bytes), and (4) parallel Multi-Agent live Wikipedia REST research (`Topology C` across workers `[0, 1]`).
4. **Centered Robo Clover Mascot & Unified Live Voice (+ Camera / Screen) Conversation Mode:**
   - Centered `robo-clover-master.png` (`/assets/robo-clover.png`) seamlessly on the welcome canvas and inside the hands-free **Clover Live Conversation Overlay**.
   - Replaced fragmented voice toggles (`🔊` Auto-Speak + `⚡` Auto-Send) with two clear modes: quiet **Dictate to Text** (`🎙`) and hands-free **Live Conversation** (`ılı` waveform / `/live`), combining a same-origin `16 kHz` `AudioWorklet` (`/assets/clover-worklet.js`), adaptive noise-floor VAD, `Smart Turn` incomplete-clause silence patience (`740 ms` / `1180 ms`), `200 ms` debounced **Barge-In** (instant ducking + TTS/job cancellation), **clause-pipelined `Kokoro-82M` TTS** (`normalize_tts_text_0b` prefetching Clause `i+1` while Clause `i` plays, with automatic browser `SpeechRecognition` / `speechSynthesis` fallback offline), and **Gemini Live Camera/Screen frame grounding**.

