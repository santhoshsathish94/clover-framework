# Clover AI System & Clover AI Studio (`v6.0.0`)

`clover-ai-system/` contains the self-hosted **Clover v6.0 HG4 Fusion & Specialist Mesh** (`src/tools/hg4-fusion-gateway/`, `studio/clover/clover_v6_system.py`) alongside the **Work in Progress (`WIP`)** standalone Desktop (`studio/`) and Android Mobile (`mobile/`) GUI wrappers — see [`CLOVER_FRAMEWORK_ARCHITECTURE.md`](CLOVER_FRAMEWORK_ARCHITECTURE.md) and [`../docs/reference/release-v6.md`](../docs/reference/release-v6.md).

> **Work in Progress Note:** Standalone Windows `.exe` and Android `.apk` GUI installers are **Work in Progress** and are not published for download ([`../download/README.md`](../download/README.md)). Run Clover v6.0 directly from Python/C source on your own Linux/Windows/GPU machine as shown below.

---

## 1. The Simpler v6.0 4-Part Steerable System

Instead of forcing every request through heavyweight post-inference neural layers, Clover v6.0 organizes every surface around four minimal, verifiable components ([`studio/clover/clover_v6_system.py`](studio/clover/clover_v6_system.py) and [`src/tools/hg4-fusion-gateway/clover_4part_agent.py`](src/tools/hg4-fusion-gateway/clover_4part_agent.py)):

1. **`AGENTS.md` (Human Steering & Epistemic Boundaries):**
   - Runs `Context → Direction → Execution → Outcome → Growth` with `STOP_AND_ASK` human approval gates before destructive or underspecified actions and a Tier-0 tool-exposure gate that prevents schema flooding on compact `2B` models.
2. **`mcp.json` (`0B` Computed Specialists First + `HG4` Specialist Mesh):**
   - **Computed > Predicted:** Built-in deterministic tools compute exact answers in `<50 ms` on any CPU with zero neural parameters:
     - `xcruncher_exact_math` / `calculate`: Exact big-integer multiplication (`A*B`), binary exponentiation (`A^B` past `6,000+` digits), factorials (`N!`), and BBP hexadecimal $\pi$ ([`studio/clover/local_tool_packs.py`](studio/clover/local_tool_packs.py)).
     - `forecast_series_0b`: `0B` Periodogram + Joint Harmonic OLS + Split-Conformal `P10/P50/P90` time-series forecaster (`MASE = 0.3084`).
     - `resolve_defeasible_rules_0b`: `0B` Defeasible Epistemic Rule Resolver (`180/180` accuracy, filtering `rejected` rules and honoring `unless` exceptions + specificity).
     - `python_ast_verify`: Deterministic Python AST syntax & structure verifier.
   - **`HG4` Specialist Mesh (`src/tools/hg4-fusion-gateway/`):** Connects `Qwen3.6-35B-A3B + Clover-Harness-LoRA`, `Goedel-Prover-V2-32B` (`Lean 4`), `Boltz-2` (3D biomolecular folding), `Chronos-Bolt`, `V-JEPA 2.1`, `Nemotron 3.5 Super VL` (`120B`, `1M` context), and `Kimi K3.1 Pro` (`2.8T`) over `4 Bytes/token` `tsock://` binary sockets and `MCP 2.0`.
3. **`<task_id>.md` (Durable Task Context & Private Git Memory):**
   - Writes human-readable per-task context files and keeps sessions, verified outcomes, and OS-encrypted credentials (`vault.py` via Windows DPAPI / Android KeyStore) on your device, with optional sync to your own **private** GitHub repository.
4. **Prerequisite-Gated SQLite Todo & `CloverMetricsLedger` Telemetry:**
   - Enforces step dependencies (`todos` + `todo_deps`) and exposes live telemetry (`GET /api/clover/metrics` / `GET /v1/clover/metrics`) tracking used vs. idle models and tools, measured decode `tok/s` (`mean`/`p50`/`p95`/`max`), cycle counts, and Cycle-2 self-repair signals.

---

## 2. Official `BF16` vs. Clover `HG` Speed & Server Requirements (`src/tools/hg.py`)

Deploy **1 model**, a **custom subset**, or the **complete Clover AI System** via `python src/tools/hg.py serve <model> --port 8000` (`100.0%` exact multi-user isolation `clubbed[u] == solo[u]`):

- **`Qwen3-0.6B` (`1.5 GB BF16 → 0.39 GB HG`):** Official `BF16` on `1× L40S` (`$1.95/hr`) → `~110 tok/s`. Clover `HG`: `1× L40S` → **`351 tok/s`** (`8,420` clubbed) · **`8× RTX 3090` (`$2.82/hr`) → `2,499 tok/s` (`8` streams · `27,598` clubbed)** · **`2× 4×4090` (`$3.84/hr`) → `3,252 tok/s` (`8` streams · `60,939` clubbed)**.
- **`Qwen3.5-35B` (`70.4 GiB BF16 → 17.5 GiB HG`, fits `1× 24 GB` GPU):** Official `BF16` needs `2× L40S` (`$3.90/hr`) → `~100 tok/s`. Clover `HG`: `1× L40S` (`-50%` cost) → **`127 tok/s`** (`1,042` clubbed) · **`8× RTX 3090` (`$2.82/hr`, `-28%` cost) → `895 tok/s` (`8` streams · `4,366` clubbed)** · **`2× 4×4090` (`$3.84/hr`) → `1,226 tok/s` (`8` streams · `10,288` clubbed)**.
- **`Nemotron-120B` (`240.8 GiB BF16 → 60.5 GiB HG`, fits `1× H100` or `4× 24 GB` GPUs):** Official `BF16` needs `4× A100-80GB` (`~$10/hr`) → `19.6 tok/s`. Clover `HG`: `1× H100` (`-60%` cost) → **`53.1 tok/s`** (`279` clubbed) · **`8× RTX 3090` (`$2.82/hr`, `-72%` cost) → `82 tok/s` (`2` streams · `269` clubbed)** · **`2× 4×4090` (`$3.84/hr`, `-62%` cost) → `130 tok/s` (`2` streams · `623` clubbed)**.
- **`Kimi K3.1 2.8T` (`1,393 GiB` Upstream → `1,357 GiB` Pure 4-Bit `HG` / `753 GiB K31H`):** Official upstream requires `16× H200` (2 servers). All 92 layers of pure 4-bit `HG` are packed and byte-verified — *live `HG` engine speed numbers are pending server availability on `8× B200` and `8× MI300X`* ([`gpu-roofline-and-multiuser-clubbing-2026-12-02.md`](../docs/runtime-context/gpu-roofline-and-multiuser-clubbing-2026-12-02.md)).
- **Specialized Petals & `0B` Libraries:** `Goedel-Prover-32B` (`15.8 GiB` on `1× 3090`, `66.7%` Lean 4 MiniF2F), `Boltz-2` (`0.52 GiB`), `Chronos-Bolt` (`0.10 GiB`), `LFM3-2B` (`0.83 GiB`, `159–201 tok/s`), and `0B` libraries (`10/10` exact math in `<1 ms`).

---

## 3. Directory Map

```text
clover-ai-system/
├── studio/
│   ├── clover/                        # Shared Studio v6.0 core (Windows, Android & Web)
│   │   ├── server.py                  # Studio HTTP/SSE + OpenAI /v1 + /api/clover/* server
│   │   ├── clover_v6_system.py        # 4-Part Harness, 0B Specialists, Setup Planner & Metrics Ledger
│   │   ├── local_tool_packs.py        # Deterministic Phase 1 & 2 local tools + x-cruncher math
│   │   ├── k3_host_engine.py          # Remote & k3 HG4 gateway engine client
│   │   └── web/                       # Canonical app.html & first-run setup.html UI
│   ├── studio/                        # Native C# Windows Launcher.cs, Setup.cs & build_setup.ps1
│   └── tests/                         # Studio v6, 41-check Unified UI & E2E quality suites
├── mobile/                            # Android Mobile packaging & ARMv9/Adreno C11 engines
├── vscode-extension/                  # VS Code LanguageModelChatProvider & Studio bridge (v6.0.0)
└── src/
    ├── tools/hg4-fusion-gateway/      # HG4 Fusion Gateway (:8790), tsock:// mesh & MCP 2.0 server
    ├── models/                        # HG4-16R / K31H C & CUDA kernels (LFM3, Qwen3.6-35B, Nemotron, Kimi)
    └── rust/                          # Validated Rust host-path memory & routing crates
```

---

## 4. Quick Run & Verification

```powershell
# Run Clover AI Studio locally on any port
python clover-ai-system\studio\clover\server.py --base C:\tmp\clover-studio --port 8765

# Run v6.0 Studio, Unified UI (41 checks), and HG4 Gateway (43 checks) test suites
python -W error clover-ai-system\studio\tests\test_clover_v6_studio_system.py
python clover-ai-system\studio\tests\test_studio_unified_ui.py
python -W error -m unittest discover -s clover-ai-system\src\tools\hg4-fusion-gateway -p "test_*.py"
```

*(Historical `v4–v5` `Kimi-K3` single-workstation CPU and `HybridAgent`/`NCM` experiments remain preserved in `src/code/`, `src/tools/hybrid-ncm-k3/`, and [`../research/clover-ai-system-paper/README.md`](../research/clover-ai-system-paper/README.md).)*
