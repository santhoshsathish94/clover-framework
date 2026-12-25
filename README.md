<p align="center">
  <a href="https://cloverframework.com/">
    <img src="assets/branding/social-preview.png" width="820"
         alt="Clover Framework — System, Human and AI working together for meaningful outcomes">
  </a>
</p>

<p align="center">
  <strong>Clover Framework</strong> · System, Human and AI working together for meaningful outcomes
</p>

<p align="center">
  <a href="https://cloverframework.com/"><strong>Framework</strong></a>
  ·
  <a href="https://github.com/santhoshsathish94/hg4-engine"><strong>HG4 Engine (Standalone)</strong></a>
  ·
  <a href="https://cloverframework.com/hg-format/"><strong>HG Format</strong></a>
  ·
  <a href="https://cloverframework.com/growth/"><strong>Growth (v1 → v7)</strong></a>
  ·
  <a href="https://cloverframework.com/atlas/"><strong>Science Atlas</strong></a>
  ·
  <a href="AGENTS.md">AGENTS.md</a>
</p>

---

# Clover (`v7.0.0`)

**Clover** rests on **four general pillars** that apply equally to humans, teams, engineering, and learning — served downstream by AI-specific layers (`Clover Engine`, `Clover System`, and `Clover Team`):

| General Pillar | Role | Core Principle |
| :--- | :--- | :--- |
| **1. Clover Framework** | **How to Work** | `Context → Direction → Execution → Outcome → Growth` *(Direction and accountability stay with a named human)* |
| **2. The Golden Rule** | **How to Look** | ***Look Before You Name*** — observe reality step by step before locking categories, labels, or expected outcomes |
| **3. The Craft Rule** | **How to Learn** | ***Do, Don't Just Watch*** — work is the teacher; active execution against real outcomes teaches what passive watching and style policing cannot |
| **4. The Clarity Rule** | **How to Explain** | ***Simplicity Is Clarity; Complexity Is Noise*** — break complexity apart so humans easily understand; when you help them, they can help you build great things together |

> **The model can propose. The system decides. Deterministic tools compute. Evidence verifies. Humans remain accountable.**

---

## Start Here — Repository Navigation Map

| What you want to do | Where to go |
| :--- | :--- |
| **Run Standalone `HG4 Engine` (`119.9 tok/s` MTP · `483 tok/s` 32-slot · `967 tok/s` 2× RTX 3090)** | [**`github.com/santhoshsathish94/hg4-engine`**](https://github.com/santhoshsathish94/hg4-engine) · [**1-Click Converter Space (`hg4-my-repo`)**](https://huggingface.co/spaces/Santhoshsathish94/hg4-my-repo) · [**cloverframework.com/hg-format/**](https://cloverframework.com/hg-format/) |
| **Explore Growth (`v1.0 → v7.0` Journey: Failures, Pivots & Visual Architecture)** | [**cloverframework.com/growth/**](https://cloverframework.com/growth/) · [`docs/reference/release-v7.md`](docs/reference/release-v7.md) · [`CHANGELOG.md`](CHANGELOG.md) |
| **Try Unobstructed Learning (`40 KB – 8.95 MB` Organs & `99 KB` Live Browser WASM)** | [**cloverframework.com/growth/v7/**](https://cloverframework.com/growth/v7/) · [`research/unobstructed-learning/README.md`](research/unobstructed-learning/README.md) · [**Hugging Face Collection**](https://huggingface.co/collections/Santhoshsathish94/clover-unobstructed-learning-6b201c1ecc3270efbf0a8720) |
| **Browse the `2,842`-Study Science Atlas (`Look Without Labels`)** | [**cloverframework.com/atlas/**](https://cloverframework.com/atlas/) · [`site/atlas/index.html`](site/atlas/index.html) |
| **Adopt the 6-File Autonomous Clover Chain (`Framework → Engine → System → Team`)** | [`AGENTS.md`](AGENTS.md) · [`RULES.md`](RULES.md) · [`Clover-Framework.md`](Clover-Framework.md) · [`Clover-Engine.md`](Clover-Engine.md) · [`Clover-System.md`](Clover-System.md) · [`Clover-Team.md`](Clover-Team.md) · [`docs/clover-chain/`](docs/clover-chain/) |
| **Understand the Clover Framework** | [**cloverframework.com**](https://cloverframework.com/) · [`QUICKSTART.md`](QUICKSTART.md) · [`docs/README.md`](docs/README.md) · [`docs/case-studies/`](docs/case-studies/) |
| **Read the 5 Myths Around AI Servers & `HG` Engine** | [**cloverframework.com/hg-format/**](https://cloverframework.com/hg-format/) · [`site/hg-format/REPRODUCE_AGENTS.md`](site/hg-format/REPRODUCE_AGENTS.md) · [`site/hg-format/reproduce_hg_myths.py`](site/hg-format/reproduce_hg_myths.py) |
| **Self-Host Clover System & Team (`Desktop/Mobile GUI Apps: WIP`)** | [**cloverframework.com/ai-system/**](https://cloverframework.com/ai-system/) · [**cloverframework.com/team/**](https://cloverframework.com/team/) · [`clover-ai-system/README.md`](clover-ai-system/README.md) |
| **Inspect raw public benchmark ledgers (`2026-11-26`)** | [`benchmarks/public-runs-20261126/README.md`](benchmarks/public-runs-20261126/README.md) · [`research/benchmarks/`](research/benchmarks/) |
| **Read Long-Horizon Multi-Sensory Research Context (`v7.x+`)** | [`docs/runtime-context/one-brain-five-senses-research-context.md`](docs/runtime-context/one-brain-five-senses-research-context.md) · [`TODO.md`](TODO.md) |

---

## Clover AI System (`v6.0.0` Self-Hosted Source · Desktop & Mobile GUI Apps in WIP)

In **Clover v6.0** ([`clover-ai-system/`](clover-ai-system/README.md), [`docs/reference/release-v6.md`](docs/reference/release-v6.md)), self-hosted deployments run one simpler **4-Part Steerable Clover System** directly from open source on your own hardware *(note: standalone Windows `.exe` and Android `.apk` GUI installers are **Work in Progress** and withheld until end-to-end UX verification completes)*:

1. **Part 1 — `AGENTS.md` Steering & Epistemic Boundaries:** Enforces `Context → Direction → Execution → Outcome → Growth`, pauses with `STOP_AND_ASK` before destructive or underspecified actions, and applies a Tier-0 tool-exposure gate so small `2B` models are never flooded with unrequested schemas.
2. **Part 2 — `mcp.json` (`0B` Computed Specialists First + `HG4` Specialist Mesh):**
   - **Computed > Predicted:** Built-in zero-parameter deterministic tools compute what neural weights should never guess: `x-cruncher` exact arbitrary-precision arithmetic (`A*B`, `A^B` past `6,000+` digits, `N!`, BBP hexadecimal $\pi$), a `0B` Periodogram + Split-Conformal `P10/P50/P90` time-series forecaster (`MASE = 0.3084` in `<110 ms` CPU, beating `2B/35B/120B` LLMs and `Chronos-0.2B`), a `0B` Defeasible Epistemic Rule Resolver (`180/180` accuracy), and Python AST verification.
   - **Hadamard-Grouped (`HG4-16R` / `K31H`) Models & `tsock://` `4 B/tok` Mesh:** Shrinks open models ~4× (`68.2 GiB` BF16 → `17.2 GiB` `HG4` / `17.4 GiB` w/ LoRA at `99.6%+` cosine fidelity) and streams binary token IDs at `4 Bytes/token` (`49.4×` smaller than HTTP JSON SSE).
3. **Part 3 — `<task_id>.md` Context Ledger & Local-First Git Memory:** Writes human-readable per-task context files and stores chats, verified outcomes, and encrypted credentials locally on your device (Windows DPAPI / Android KeyStore) with optional sync to your own **private** GitHub repository.
4. **Part 4 — Prerequisite-Gated SQLite Todo & `CloverMetricsLedger` Telemetry:** Tracks step dependencies (`todos` + `todo_deps`) and records live runtime metrics (`GET /api/clover/metrics`): used vs. idle models and tools, measured decode `tok/s` (`mean`/`p50`/`p95`/`max`), solver cycle counts, and Cycle-2 repair signals.

### What Clover `HG` Did to Every Model (`Official BF16` vs. `Clover HG`)

All raw JSON ledgers are committed in [`benchmarks/public-runs-20261126/`](benchmarks/public-runs-20261126/README.md):

- **`Qwen3-0.6B` (`1.5 GB BF16 → 0.39 GB HG`):** Official `BF16` needs `1× L40S` (`$1.95/hr`) → **`~110 tok/s`**. Clover `HG`: `1× L40S` → **`351 tok/s`** (`8,420` clubbed) · **`8× RTX 3090` (`$2.82/hr`) → `2,499 tok/s` (`8` streams · `27,598` clubbed)** · **`2× 4×4090` (`$3.84/hr`) → `3,252 tok/s` (`8` streams · `60,939` clubbed)**.
- **`Qwen3.5-35B` (`70.4 GiB BF16 → 17.5 GiB HG`, fits `1× 24 GB` GPU):** Official `BF16` needs **`2× L40S` (`$3.90/hr`)** → **`~100 tok/s`**. Clover `HG`: `1× L40S` (`-50%` cost) → **`127 tok/s`** (`1,042` clubbed) · **`8× RTX 3090` (`$2.82/hr`, `-28%` cost) → `895 tok/s` (`8` streams · `4,366` clubbed)** · **`2× 4×4090` (`$3.84/hr`) → `1,226 tok/s` (`8` streams · `10,288` clubbed)**.
- **`Nemotron-120B` (`240.8 GiB BF16 → 60.5 GiB HG`, fits `1× H100` or `4× 24 GB` GPUs):** Official `BF16` needs **`4× A100-80GB` (`~$10.00/hr`)** → **`19.6 tok/s`**. Clover `HG`: `1× H100` (`-60%` cost) → **`53.1 tok/s`** (`279` clubbed) · **`8× RTX 3090` (`$2.82/hr`, `-72%` cost) → `82 tok/s` (`2` streams · `269` clubbed)** · **`2× 4×4090` (`$3.84/hr`, `-62%` cost) → `130 tok/s` (`2` streams · `623` clubbed)**.
- **`Kimi K3.1 2.8T` (`1,393 GiB` Upstream → `1,357 GiB` Pure 4-Bit `HG` / `753 GiB K31H`):** Official upstream requires **`16× H200` (2 servers)**. All 92 layers of pure 4-bit `HG` are packed and byte-verified to fit a single 8-GPU server — *live `HG` engine speed numbers are pending server availability on `8× B200` and `8× MI300X`*.
- **Specialized Petals & `0B` Libraries:** `Goedel-Prover-32B` (`15.8 GiB` on `1× 3090` at `$0.35/hr`, **`66.7%`** Lean 4 proofs vs. `41.7%` on `120B`), `Boltz-2` (`0.52 GiB`), `Chronos-Bolt` (`0.10 GiB`), `LFM3-2B` (`0.83 GiB`, `159–201 tok/s`), and `0B` libraries (**`10/10`** exact math in `<1 ms`).

---

## Five Myths Around AI Servers — Verified Live

1. **Compute (*"AI needs larger compute"*):** **No — it needs faster data transfer.** Commercially, VRAM is the fastest highway we have today (not for long); `HG` shrinks weights `4×` (`120B`: `19.6 tok/s` on `4× A100 BF16` → **`53.1 tok/s` solo / `279` clubbed on `1× H100 HG`** at `-60%` cost).
2. **Memory (*"AI needs larger memory"*):** **No — whether RAM or VRAM, a larger single memory adds zero tokens once a model fits, and loses to smaller individual memories in parallel.** Expanding RAM `2 → 128 GB` added `+0.0 tok/s` (`4× 32 GB` nodes beat `1× 128 GB` by `4.1×`), and on `35B`, `8× 24 GB 3090` (`$2.82/hr`) & `2× 4×4090` (`$3.84/hr`) hit **`895–1,226 tok/s` (`8` streams · `4,366–10,288` clubbed)** vs. `~100 tok/s` on `2× L40S-48GB BF16` (`$3.90/hr`).
3. **Server (*"AI needs larger servers"*):** **No — once GPU memory holds the weights, host CPUs, RAM, and disks sit wasted; decentralized GPU nodes talking to one central hub beat one giant server.** Kernel audit on a 256 GB box: **`0 B` disk read, `99.5%` RAM empty, `95%` CPU idle**, and **`4 Bytes/token`** (`tsock://`, `49×` smaller than HTTP) between servers.
4. **Models (*"AI needs larger models"*):** **No — smaller specialized models and libraries outperform larger ones on specific expertise.** `32B Goedel-HG4` (`1× 3090`, `$0.35/hr`) beats `120B` (`4× A100`, `~$10/hr`) on Lean 4 proofs (**`66.7%` vs. `41.7%`**, `-96%` cost) + `0B` C11 math hits **`10/10`** in `<1 ms`.
5. **Humans (*"AI needs no human"*):** **No — humans are responsible for both the goals and the expertise direction that make AI reach outcomes; without them, AI loops and wastes tokens without reaching real outcomes.** Unsteered AI alone: **`0%` (`0/6`)** vs. Human Goals + Direction (Clover): **`83.3%` (`5/6`) using `53%` fewer tokens**.

---

## Prior Research Lineage (`v4–v5`, Archived in Repo)

Earlier neuro-symbolic research milestones — including the single-workstation `Kimi K3` CPU engine ([`clover-kimi-k3-cpu-context.md`](docs/runtime-context/engine-and-architecture/clover-kimi-k3-cpu-context.md)), the 11 Foundational Papers (`1943–2017`) & Direction B hardware data-movement study ([`research/clover-ai-system-paper/README.md`](research/clover-ai-system-paper/README.md), `33/70 → 70/70` across 3 backbones), Collective Problem-Solving Learning ([`research/collective-learning/`](research/collective-learning/README.md)), and SWE-Bench Pro V2 verification ([`benchmarks/swebench-pro-v2/`](benchmarks/swebench-pro-v2/README.md)) — remain preserved with full scripts and raw logs under `research/`, `benchmarks/`, and [`docs/reference/release-v4.md`](docs/reference/release-v4.md).

## Contributing

Clover is an open, evidence-driven project. Corrections, disagreements, independent reproductions, and practical improvements are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md).
