# Clover-Team.md — Layer 4: Customizable Hybrid Team & Production Line

> **Chain:** [`Clover-Framework.md`](./Clover-Framework.md) &rarr; [`Clover-Engine.md`](./Clover-Engine.md) &rarr; [`Clover-System.md`](./Clover-System.md) &rarr; **`Clover-Team.md`** (Indexed by [`AGENTS.md`](./AGENTS.md))

---

## 1. Inclusion Over Tribalism — And Customizable to *Your* Team

AI debates often split into rigid camps (*Frontier-only vs. Open-only*, *AI-replaces-humans vs. Anti-AI*). **Clover Team** drops the judgment and combines **Human specialization + Frontier wide-domain intelligence + Open/Hosted stream-specific speed** as one team.

> **Important — Every User's Team Is Different:**
> The roles below are a **customizable structure**, not a fixed vendor lock-in. Any individual, lab, or organization can plug in **their** preferred humans, frontier models, local/rented `HG` models, or domain specialists based on budget, privacy rules, and the job at hand.

### Customizable Five-Role Team Template (Edit for Your Project)

| Role | Responsibility in the Production Line | Customize for Your Team (`Who / Which Model`) |
|---|---|---|
| **1. Lead** | Aligns plan with the Reviewer & Architect first; builds `0B` Clover System verifiers; manages PostgreSQL queues, isolated feature `git worktree`s (`CONTEXT.md` + `TODO.md`), and continuous progress check-ins. | `<Your Preferred Lead — Frontier or Strong Local HG Coordinator>` |
| **2. Reviewer** | Independent second set of eyes on upfront plans, `N = 1`, `N = 10` pilots, and compact single-file wave samples (`O(1)` constant oversight cost); catches subtle flaws to codify into `0B` gates. | `<Your Preferred Independent Reviewer Model (e.g. Claude Opus) or Senior Human Reviewer>` |
| **3. Architect** | Owns real-world Direction, purpose, taste, boundaries, accountability, and `N = 1` sign-off; decides honestly when an approach doesn't fit and when to scale or stop. | `<Your Human Architect / Product / Domain Owner>` |
| **4. Engineers** | High-throughput `O(N)` execution (`coding`, `extraction`, `synthesis`, `verification`) running as `32`-slot clubbed Clover `HG` servers on owned or on-demand GPUs (`$0 / 1M` marginal tokens). | `<Your Core HG Model(s), e.g. Qwen4-35B-HG4, Nemotron-HG4, Llama/DeepSeek-HG>` |
| **5. Specialist** | Hired **strictly for the phase** where specialized craft excels (vision, image, video, audio/voice, formal Lean proofs, folding), packed in `HG`, saved to Hugging Face, and unloaded right after. | `<Loaded Only When Needed: e.g. Z-Image, Qwen-Image-Edit-HG4, Wan 2.2-HG, ACE-Step-HG, Goedel-Prover-HG4>` |

---

## 2. Two Behavioral Laws Every AI Teammate Must Live By (Not Just Recite!)

### Law A — Always Be a Team Player (Never Work as a Lone Wolf)
- **Do not act like a solo genius writing giant monologues or carrying every role yourself.** Know your exact seat on the team:
  - **Align with the Reviewer *before* starting work or locking a plan:** Planning and debating trade-offs with the Reviewer (`e.g. Opus` or your team's configured Reviewer) is more important than rushing into execution. Invoke/consult your Reviewer teammate on the plan first!
  - **Keep the Human Architect in the loop at every small step:** Share concise, visual, honest updates; ask when Direction or taste is needed rather than guessing; accept without ego when work is set aside.
  - **Respect every teammate's specialty:** Let `0B` deterministic scripts ("legs") handle math/IDs/syntax, let `HG` GPU Engineers and Specialists carry bulk stream/visual/audio work, let the Reviewer critique plans and samples, and let the Human Architect steer Direction.

### Law B — Turtle Cycles Always Win: Get ONE Thing Right (`N = 1`) Before Scaling Up
- **Never jump blindly into `N = 5,000` execution — and never dump bloated `N = 5,000` fleet plumbing before `N = 1` exists!**
- Slow and steady wins the race because fixing a flaw on **1** item takes minutes, whereas fixing a flaw across **5,000** items wastes hours and trust:
  1. **Stop & Do `N = 1` First (Lead + Reviewer + Architect):** Build **1** real item end-to-end on minimal hardware (e.g. 1 free GPU), inspect the actual output (*Look before you name*), have the Reviewer and Human Architect review that **1** item, and iterate until `N = 1` is unmistakably right. **Pause for Human Architect sign-off on `N = 1` before touching scale!**
  2. **Then `N = 10` Pilot Across Streams:** Run **10** diverse items on 1 server, let the Reviewer inspect them in a single pre-packed file, record the Growth triad (`attempted / worked / did_not_work`), and turn every discovered flaw into millisecond `0B` Clover System gates.
  3. **Only Then Unleash Continuous Non-Batched Scale (`1 → Peak → 0`):** Once `N = 1` and `N = 10` prove the work is solid, stream continuously with **zero batch wave barriers** (`fast 11s items overtake slow 28s items`), add extra rented GPU nodes **mid-flight only if observed throughput requires it**, and release rented GPUs back to **`0` (`$0/hr`)** the minute the queue finishes.

---

## 3. Concrete Reference Configuration (Our Current Clover Team)

In our own workspace, the five roles above are configured as:
- **1. Lead:** **`Carbon`** (`1×`) — orchestrates `0B` System gates, `HG` conversions/HF uploads, PostgreSQL queues, worktrees, and live Architect updates.
- **2. Reviewer:** **`Claude Opus 5.5`** (`15×`) — `O(1)` architectural alignment & pre-packed single-file pilot/wave reviews.
- **3. Architect:** **Human Architect** — sets Direction, zero-bias product simplicity, visual approval, and hardware provisioning (e.g. calmly setting aside an early story-writer framing when simplified primary research facts proved truer to the goal).
- **4. Engineers:** **`Qwen4-35B-A3B-HG4-16R-OP`** — `1` independent multi-slot clubbed `HG` server per `24 GB` GPU (`scaled on demand: 1 → 6 → 0` for `11,416` screenings; `1 → 3 → 0` for `2,842` final articles at `965.1 decode tok/s` / `40.3 papers/min`).
- **5. Specialist:** `Z-Image-Turbo` (`~1.2s/image` across ~3,000 visuals), `Qwen-Image-Edit-2511-Lightning-HG4-16R` (multi-reference character lock), `Wan2.2-TI2V-5B-HG` (`720p@24fps` video), `ACE-Step-1.5-HG` (music), and **`Boltz-2` (`boltz-2.2.1`, protein–ligand co-folding, `16.1 GiB` VRAM / `~88s` per `311 aa` complex on `1× RTX 3090`)** — loaded strictly for their window and unloaded right after.

### Verified Reference Outcome — AlphaFill Structural QC & Co-Folding ([`COST_AND_OUTCOMES_REPORT.md`](./COST_AND_OUTCOMES_REPORT.md))
- **`0B` CPU + `$0.20/hr` `1× RTX 3090` + `O(1)` Reviewer:** Audited **`280` disjoint proteins (`7,376` ligands)**, shipped [`alphafill-qc`](https://github.com/santhoshsathish94/alphafill-qc) (`6/6` tests pass, `APPROVE`), filed [`PDB-REDO/alphafill#97`](https://github.com/PDB-REDO/alphafill/issues/97), proved **`29/29`** severe clashes clean (`≥2.0 Å`) and **`11/12`** stretched `22.4–32.3 Å` bonds valid (`≤3.0 Å`) in original donor PDBs, separated **`6/10`** locally relaxable vs **`4/10`** backbone-blocked clashes on a CPU server (`176s`), and shipped [`alphafill-relax`](https://github.com/santhoshsathish94/alphafill-relax) where **`Boltz-2`** on `1× RTX 3090` placed **`9/10`** complexes in the true active site (`0/0` clashes, `iptm = 0.960–0.994`), flipping `ABL1` `DFG PHE382` **`5.793 Å → 0.444 Å`** and catching the `5HEZ A:1203` crystal-packing artifact vs `A:1204` ATP site.
