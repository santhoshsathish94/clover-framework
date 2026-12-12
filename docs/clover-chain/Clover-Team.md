# Clover-Team.md — Layer 4: Customizable Hybrid Team & Production Line

> **Chain:** [`Clover-Framework.md`](./Clover-Framework.md) &rarr; [`Clover-Engine.md`](./Clover-Engine.md) &rarr; [`Clover-System.md`](./Clover-System.md) &rarr; **`Clover-Team.md`** (Indexed by [`AGENTS.md`](./AGENTS.md))

---

## 1. Inclusion Over Tribalism — And Customizable to *Your* Team

AI debates often split into rigid camps (*Frontier-only vs. Open-only*, *AI-replaces-humans vs. Anti-AI*). **Clover Team** drops the judgment and combines **Human specialization + Frontier wide-domain intelligence + Open/Hosted stream-specific speed** as one team.

> **Important — Every User's Team Is Different:**
> The roles below are a **customizable structure**, not a fixed vendor lock-in. Any individual, lab, or organization can plug in **their** preferred humans, frontier models, local/rented `HG` models, or domain specialists based on budget, privacy rules, and the job at hand.

### Customizable Team Roster Template (Edit for Your Project)

| Role | Responsibility in the Production Line | Customize for Your Team (`Who / Which Model`) |
|---|---|---|
| **1. Human Architect(s)** | Sets real-world purpose, taste, boundaries, accountability, and final acceptance; decides when an approach doesn't fit and when to scale or stop. | `<Your Architect / Product / Domain Owner>` |
| **2. Team Lead** | Plans with the Gatekeeper first; builds `0B` Clover System verifiers; manages PostgreSQL queues, isolated feature `git worktree`s (`CONTEXT.md` + `TODO.md`), and continuous progress check-ins. | `<Your Preferred Lead Model — Frontier or Strong Local HG Coordinator>` |
| **3. Final Gatekeeper** | Independent high-bar reviewer on `N = 1`, `N = 10` pilots, and compact single-file wave samples (`O(1)` constant oversight cost); catches subtle flaws to codify into `0B` checks. | `<Your Preferred Independent Reviewer Model or Human Domain Expert>` |
| **4. Core Stream Engineers** | High-throughput `O(N)` execution (`coding`, `extraction`, `synthesis`, `verification`) running as multi-slot clubbed Clover `HG` servers on owned or on-demand GPUs (`$0 / 1M` marginal tokens). | `<Your Core HG Model(s), e.g. Qwen4-35B-HG4, Nemotron-HG4, Llama/DeepSeek-HG>` |
| **5. On-Demand Phase Specialists** | Hired **strictly for the phase** where their specialized craft excels (vision, image, video, audio/voice, formal Lean proofs, folding), then unloaded immediately so zero VRAM sits idle. | `<Loaded Only When Needed: e.g. Z-Image, Qwen-Image-Edit-HG4, Wan2.2-HG, ACE-Step-HG, Goedel-Prover-HG4>` |

---

## 2. How Every Clover Team Works as a Production Line (`Turtle Cycles`)

The biggest advantage of a Clover Team is not just lower cost — **it is faster wall-clock delivery because the Turtle starts slow and stays consistent on the goal instead of blindly jumping into scale:**

1. **Align Plan First (`Lead + Gatekeeper + Human Architect`):**
   - Discuss and align Direction and architecture with the Gatekeeper before rushing into execution.
2. **Cycle 1 — Single-Piece Proof (`N = 1`):**
   - Build **1** real end-to-end item, verify it visually/functionally across real viewports and tests, and iterate with the Human Architect until it is unmistakably right.
3. **Cycle 2 — Cross-Category Pilot (`N = 10`):**
   - Run **10** diverse items on **1** GPU server, audit verbatim outputs with the Gatekeeper, record the Growth triad (`attempted / worked / did_not_work`), and turn every failure mode into fast `0B` Clover System gates.
4. **Cycle 3 — Continuous Non-Batched Stream (`Zero Wave Barriers`):**
   - Never lock engineers into synchronized batch waves where fast tasks wait behind one slow task. Every GPU slot pulls the next item immediately (`11s` items overtake `28s` items freely), growing context per completed landing.
5. **Elastic On-Demand Scaling (`1 → Peak → 0`, `$0/hr` Idle):**
   - Start on **1** GPU server, observe real `tok/s` and throughput, add extra rented servers (`e.g. $0.80–$1.20/hr` `4× RTX 3090`) **mid-flight only when queue math justifies it** (`<3 min` onboarding from opposite ends of the queue), and destroy rented instances the minute the work completes.

---

## 3. Concrete Reference Configuration (Our Current Clover Team)

In our own workspace, the template above is configured as:
- **Human Architect:** Sets Direction, zero-bias product simplicity, visual approval, and hardware provisioning (e.g. calmly setting aside an early story-writer framing when simplified primary research facts proved truer to the goal).
- **Team Lead:** **`Carbon`** (`1×`) — orchestrates `0B` System gates, `HG` conversions/HF uploads, PostgreSQL queues, worktrees, and live Architect updates.
- **Final Gatekeeper:** **`Claude Opus 5.5`** (`15×`) — `O(1)` architectural alignment & pre-packed single-file pilot/wave audits.
- **Core Stream Engineers:** **`Qwen4-35B-A3B-HG4-16R-OP`** — `1` independent multi-slot clubbed `HG` server per `24 GB` GPU (`scaled on demand: 1 → 6 → 0` for `11,416` screenings; `1 → 3 → 0` for `2,842` final articles at `965.1 decode tok/s` / `40.3 papers/min`).
- **On-Demand Phase Specialists:** `Z-Image-Turbo` (`~1.2s/image` across ~3,000 visuals), `Qwen-Image-Edit-2511-Lightning-HG4-16R` (multi-reference character lock), `Wan2.2-TI2V-5B-HG` (`720p@24fps` video), and `ACE-Step-1.5-HG` (music) — loaded strictly for their window, published in `HG` format to Hugging Face, and unloaded right after.
