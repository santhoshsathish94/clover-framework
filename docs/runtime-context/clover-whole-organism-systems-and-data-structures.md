# Clover AI System — Radical Simplicity: Combining a `1M` Context Stream with Only the 4 Irreducible Systems Primitives

> **Authors:** Santhosh (`@Santhosh-N`) × GitHub Copilot × Claude Opus 5.5  
> **Guiding Razor:** *"The most important part is simplicity, not complication. AI already has a very good `1M` context window — think of new ways to combine both. Only use something if it's really needed rather than for the sake of keeping it there."*  
> **Falsifiability Rule:** **If deleting a wrapper, table, or router does not make a measured benchmark or latency number worse, delete it.**

---

## 1. Why 80% of Traditional Agent Scaffolding Is Obsolete in the `1M`-Context Era

Most multi-table agent architectures (goal stacks, aggressive `20K` context compactors, per-turn `TopKToolRouter` pruning, `TokenEconomizer` output trimmers, rule-engine DSLs, and multi-DB RAG pipelines) were invented in 2023 as **crutches for `4K–8K` context windows**.

Clover's Brain (`Qwen4-35B-A3B-HG4`) has a fundamentally different physics profile:
- **30 of 40 layers (`75%`) are Gated-DeltaNet (`GDN`) linear-recurrent layers:** Their state memory is **$O(1)$ constant size** regardless of whether the conversation is `1,000` tokens or `1,000,000` tokens.
- **Only 10 of 40 layers are QSA sparse-indexed attention layers** (`n_kv_heads = 2, head_dim = 256` = **`20 KB` KV per token total across the entire 35B model**: `64K` tokens = `1.25 GiB` FP16 or `~640 MiB` INT8 KV on RTX 3090; `256K–1M` tokens on `32–80 GB` GPUs).
- **GPU Prefix Snapshot (`qwen4_hg4_save_prefix` / `restore_prefix`):** Restores both GDN recurrent states and QSA KV caches in **`< 0.5 ms`** — *provided `messages[0]` stays byte-identical!*

When you combine a long-context GDN+QSA Brain with `4K`-era scaffolding, the scaffolding **actively hurts** both intelligence and speed (for example, `TopKToolRouter` changing the exposed tool list on every turn mutates `messages[0]`, **invalidating the GPU prefix cache on every single turn** and hiding tools the Brain needed!).

---

## 2. What to CUT / Collapse Across `clover-ai-system` (Occam's Razor Audit)

After auditing all 49 modules in `system/` and 22 modules in `src/tools/hg4-fusion-gateway/`, here is what is **redundant with a long-context Brain** vs. what was duplicated across eras:

| Component / Proposal Audited | Verdict | Why It Is Not Needed (or Hurts) | Simple Replacement |
|---|---|---|---|
| **`open_goals` SQLite Table / Call Stack** | **DO NOT BUILD** | In a long uncompacted stream, if you jump from Task A → Task B → Task C → back to Task A, Task A's question is *already verbatim in KV/GDN state*. External goal tables just drift out of sync. | Keep conversation turns verbatim in the living stream. |
| **Aggressive `20K` `context_compactor`** | **RELAX TO CEILING** | Summarizing every `~20K` tokens throws away exact code/numbers and breaks prefix continuity. | Do **zero** compaction until `~75%` of the actual GPU KV ceiling, then write **one** clean `.md` handoff committed to Git. |
| **Per-Turn `TopKToolRouter` (for `< 25` core tools)** | **BYPASS FOR CORE TOOLS** | Clover has `~14` core tools (`~2.5K` tokens). Filtering them per turn mutates `messages[0]`, breaking `<0.5ms` GPU `restore_prefix` and causing missed tool calls. (Keep search *only* if `100+` external MCP tools are attached.) | Put one **sorted, byte-stable core tool schema** in `messages[0]` — cached in GPU VRAM forever (`0 ms` re-prefill!). |
| **`TokenEconomizer` & `DefeasibleRuleBook` DSL** | **RETIRE / KEEP PLAIN MD** | Trimming tool outputs & running Poole specificity logic in Python duplicates reasoning the `35B` Brain does far better over plain English. | Put `AGENTS.md` + `rules.md` directly inside the cached `messages[0]` prefix. |
| **3 Separate Todo Stores** (`CloverTodoStore`, `TodoMetaSidecar`, regex `todo.md`) | **COLLAPSE TO 1** | Three copies of a 5-item checklist inevitably disagree. | Plain `.clover/todo.md` in context for normal work; 1 lightweight task list in `clover.db` *only* when parallel `Topology C` GPU workers need file locks. |
| **3 Separate Telemetry Stores** (`CloverMetricsLedger`, `SystemMetricsLedger`, `tester_telemetry.jsonl`) | **COLLAPSE TO 1** | Two `:memory:` SQLite DBs wipe on restart and never see Studio turns. | Append raw `JSONL` + index into **one** `events` table in `clover.db`. |
| **Elaborate Circuit-Breaker FSMs** | **DO NOT BUILD** | Too much state-machine ceremony for a single-organism tool bus. | Simple `timeout + 1 retry + honest error observation` to the Brain. |

---

## 3. The ONLY 4 Irreducible Primitives a `1M`-Context Brain Cannot Replace

Even an infinite-context Transformer cannot count reliably across *other* sessions, cannot ingest raw PCM/pixels as text without losing `9×` accuracy, cannot survive a dead OS process from inside its own weights, and loses VRAM on server swaps. **Everything Clover actually needs outside the Brain fits in 4 tiny, non-overlapping primitives:**

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 1. THE LIVING CONTEXT STREAM (GPU 0 :8791 — Qwen4-35B GDN + QSA + Static Prefix Cache) │
│    messages[0]: AGENTS.md + identity + sorted core tools  <-- BYTE-STABLE (0ms cached) │
│    messages[1]: active project / relationship .md summary <-- cached until Git commit  │
│    messages[2..]: append-only verbatim conversation & tool stream (no 20K chopping!)   │
└──────────────┬───────────────────────────┬───────────────────────────┬─────────────────┘
               │                           │                           │
               ▼                           ▼                           ▼
┌──────────────────────────┐ ┌───────────────────────────┐ ┌─────────────────────────────┐
│ 2. R^2048 SENSORY BUS    │ │ 3. ONE TINY `clover.db`   │ │ 4. ONE `0B` OS WATCHDOG     │
│    (GPUs 2 & 3 :8794)    │ │    (3 Tables ONLY, WAL)   │ │    + GPU SPLIT (~100 LOC)   │
│ • vision_encoder.hg8     │ │ • `people` (who, lang)    │ │ • GPU 0 = Human P0 ONLY     │
│   -> L0_in + 3D M-RoPE   │ │ • `sessions` (who, when,  │ │ • GPU 1 = Subagent/REM/Eval │
│ • MeetingEar + 60s Ring  │ │   summary, jsonl_path)    │ │ • 3s health check + bounded │
│   -> spoke1..7 + L39_out │ │ • `events` (tok/s, tools, │ │   restart (≤5/300s) + Xid   │
│   (9.0x HFE Multimodal!) │ │   cycles, retries, ok)    │ │   faulted-GPU quarantine    │
└──────────────────────────┘ └─────────────┬─────────────┘ └─────────────────────────────┘
                                           │ rebuilds in <1s from
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │ CANONICAL GIT TRUTH (clover-memory.git) │
                      │ Plain `.md` + append-only `.jsonl`      │
                      └─────────────────────────────────────────┘
```

---

## 4. The New Way to Combine `1M` Context + `clover.db` ("Pointers + Full-Stream Reading", Not 2023 RAG)

In 2023, small-context systems shredded conversations into `300`-token chunks in a vector DB, losing narrative order and dropping facts. With **`1M` context + 1 tiny 3-table SQLite file (`clover.db`)**, they combine in a much cleaner, radically simpler way:

1. **Inside an Active Project or Relationship — Zero Database Needed:**
   - Keep **one continuous append-only stream** (`messages[0]` byte-stable prefix + `messages[2..]` verbatim turns). Never edit earlier messages; only append. GPU prefix/GDN state stays valid, and the Brain sees every nuance, open question, and code snippet directly.
2. **Across All People, Peers, Time & Diagnostics — `sql_query` Returns Exact Counts & Pointers (`0.08 ms`):**
   - `clover.db` has **only 3 tables** (rebuilt automatically from Git `JSONL` + `voiceprints.json` on boot, updated write-through at turn end):
     - `people(person_id, name, kind ['owner'|'guest'|'ai_peer'], preferred_language, first_seen, last_seen, total_turns)`
     - `sessions(session_id, title, participants_csv, channel, started_at, updated_at, turn_count, summary_1line, jsonl_path)`
     - `events(id, ts, session_id, model, gpu_id, decode_tok_s, l0_tokens, cycles, retries, tools_csv, ok, wall_ms)`
   - When you ask *"Who all did you have a conversation with?"* or *"How fast were our GPU decodes today and which tools retried?"*, Clover calls **one** read-only tool (`query_clover_db`) and gets the **100% exact answer in `0.08 ms`**.
   - **And if Clover needs deep context from last Tuesday's session with ChatGPT?** `sessions` gives it `jsonl_path` — and because Clover has a huge context window, it loads **that entire session transcript whole** rather than guessing from mangled 200-word RAG fragments!
3. **Background Work & Self-Healing Without Complication (`~100` Lines Total):**
   - **Asymmetric 2-Line Routing Rule in `:8790` LB:** Interactive human requests (`P0`) go to **GPU 0 (`:8791`)**; background jobs (`Curiosity`, `Nightly REM`, `Topology B/C` subagents, benchmarks) go strictly to **GPU 1 (`:8792`)** so your live voice/chat never waits a single millisecond.
   - **One Tiny `0B` Watchdog Loop (`clover_watchdog.py`, `0` LLM tokens):** Checks `:8790/:8791/:8792/:8794/:8795/cloudflared` + `nvidia-smi` every `3s`. If a process dies, restarts it (max `5` in `300s`); if a GPU throws a PCIe `Xid` error (like `217` GPU 1), drops that worker port from `:8790` immediately. Nothing else — zero self-modifying daemons, zero competing supervisors.

---

## 5. Complete Whole-System Map on One Page (Every Piece Checked Against the Razor)

| Layer | Keep (Earns Its Keep by Physics / Math) | Cut / Simplify (Don't Keep for Its Own Sake) |
|---|---|---|
| **0. Hardware & Edge** | `4× RTX 3090` + direct `cloudflared --protocol http2` (`£0/mo`, `k3` retired) | Retired £250/mo `k3` middle relay |
| **1. C11/CUDA Engine** | `HG4/HG8` Tensor Cores + `d_soft_in` + 3D `M-RoPE` + `d_l39_last` + hot LoRA reload + GPU prefix snapshot | — |
| **2. `:8790` Load Balancer** | Pin `GPU 0 = Human P0`, `GPU 1 = Background/Subagents + P0 Failover` | Skip complex multi-lane aging batch schedulers |
| **3. Senses & $\mathbb{R}^{2048}$ Bus** | `vision_encoder.hg8` (`9.0×` HFE gain!), `MeetingEar` (`{ta,en}` prior), `60s` Audio Ring, `7/7` Spokes | Skip pre-warming legacy `7.2 GiB` `Qwen2.5-VL-3B` |
| **4. Tools & MCP** | Byte-stable core tool schema in `messages[0]` + `BoundaryGate` + `timeout/1-retry` | Bypass per-turn `TopKToolRouter` & `TokenEconomizer` for `<25` tools; skip circuit-breaker FSMs |
| **5–6. Brain & Multi-Agent** | Long uncompacted GDN+QSA stream + `Topology B/C` `git worktree` verification on GPU 1 | Cut `open_goals` table, cut `20K` compaction, collapse 3 Todo stores to `.clover/todo.md` |
| **7. Memory & Telemetry** | **1** `clover.db` (`people`, `sessions`, `events` + `query_clover_db`) + `HotMemoryGraph` (`corrects`) + Git `.md/.jsonl` | Collapse the 3 fragmented `:memory:`/JSONL telemetry stores into `clover.db:events` |
| **8. Autonomic Health** | **1** ~100-line `0B` watchdog (bounded process restart + `nvidia-smi` fault quarantine) + `23:30 IST` REM | Reject LLM watchdogs, multi-daemon actuators, & idle GPU busywork |
