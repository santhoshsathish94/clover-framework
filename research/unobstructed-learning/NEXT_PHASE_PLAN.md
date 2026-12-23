# Next-Phase Plan: Unobstructed Learning Beyond Micro-Worlds

**Status:** `PARKED (Next Phase)` — saved for review when ready to start. No training code written yet; `clover-reviewer` pre-flight check required before running `N = 1`.

---

## 1. Starting Point (Already Verified — Cycles 1–50)

Across **50 consecutive cycles** (`40 KB`–`9.02 MB` organs, zero human answers), raw execution alone grew:

- **Discrete logic + multimodal binding (`Cycle 50`):** `99 KB` `.wasm` — `100%` 19-bit ALU, unlabeled RGB & `16 kHz` audio binding, live 3D surfel engine.
- **Pure C11 self-coder (`Cup 2`/`Cup 3`, `4.7M`):** `0.0%` human code, `2.20×` solved goals vs. frozen baseline.
- **Emergent geometry & math (`Cycles 20–28`, `20K`–`160K`):** exact `6D` Boolean hypercube from scrambled IDs, `DFT(97)` circles, `DFT(96)` discrete-log spiral, primes & derivatives.
- **Embodied 5-sense + lever spine (`Cycles 1–19`, `3.41M`):** off-center lever law `R² = 0.999999` from mechanical admittance alone.

## 2. The Honest Gap

All 50 cycles succeeded inside **small, exact micro-worlds**. Moving from micro-proofs to a genuinely useful open-world model requires two shifts:

1. **An open-world teacher governed by exact execution** — not text prediction, not memorized human datasets, and not hidden reward shaping.
2. **Compositional growth** — each cycle promotes genuinely discovered invariants into reusable primitives for the next cycle (just as gates → ALU → 3D in Cycle 50).

## 3. Core Scientific Framing (Why Math/Geometry, Not Human Physics Dogma)

Human physical theories keep evolving — treating any current textbook model as absolute truth risks locking the system into today's blind spots. What **does not** drift are **mathematical and geometric invariants**:

- **Symmetry & frame invariance** (`SE(3)` rotations/translations, equivariance, chirality/handedness).
- **Distance & packing geometry** (metric consistency, non-overlapping volumes, manifold connectivity, contact topology).
- **Group & conservation structure** (cycles, invariants, balance laws revealed directly by state transitions).

Instead of hard-coding human theories (rotamer libraries, heuristic scoring rules, or memorized crystal poses like the `5HEZ A:1203` dimer-packing artifact found in our AlphaFill audit), the organ starts as an **empty cup** with minimal geometric primitives and learns from raw execution outcomes.

> **Open research question to test, not assume:** When an empty-cup organ interacts with an open-world 3D system under exact geometric/energy execution, does it discover cleaner, more generalizable structure than supervised models trained on historical human-curated archives?

## 4. Proposed Cycle Sequence (`N = 1 → Unseen Gate → N = 10 → Compose`)

No hardware size is locked in upfront (do not anchor to `24 GB` GPUs). Measure the real compute footprint after `N = 1` works, then pick whatever hardware fits.

| Stage | Goal | Gate / Verification |
| :--- | :--- | :--- |
| **0. Pre-flight Review** | `clover-reviewer` audits the exact `N = 1` input primitives and execution oracle | Confirm **zero** label leakage, **zero** human heuristics, and **zero** disguised reward shaping |
| **1. `N = 1` Empty-Cup 3D Organ** | Feed only clean primitives (points/atoms, radii, rigid frames, torsions) + exact `0B` execution feedback (steric overlap, chirality, bond integrity, energy gradient) | Observe what geometric manifolds emerge before naming or shaping them (*Look Before You Name*) |
| **2. Honest Unseen Gate** | Evaluate strictly on **unseen / post-cutoff** complexes (plus hard structural cases like `ABL1` DFG-flip and `5HEZ` artifact rejection) | Compare head-to-head against `OpenMM` and `Boltz-2` with honest capability/incapability reporting |
| **3. `N = 10` & Compositional Growth** | Scale to `10` diverse cases, promote genuinely discovered invariants (contact frames, local manifolds, flip modes) into reusable primitives | Freeze only verified primitives; test whether composed organs solve larger structures zero-shot |

## 5. Existing Assets Ready to Reuse (Zero-Cost Oracles)

- **Audit & `0B` QC gate:** [`santhoshsathish94/alphafill-qc`](https://github.com/santhoshsathish94/alphafill-qc) (upstream issue: [PDB-REDO/alphafill#97](https://github.com/PDB-REDO/alphafill/issues/97))
- **Relaxation & `Boltz-2` benchmark:** [`santhoshsathish94/alphafill-relax`](https://github.com/santhoshsathish94/alphafill-relax) (note: historical PDBs predate `Boltz-2`'s training cutoff, so post-cutoff cases are mandatory for final claims)

## 6. Resume Trigger

When ready to pick this back up:
1. Decide scope: **3D geometric/molecular frontier first** (reusing the verified `0B` oracles above) **or** a general-purpose composition of existing C/math/gate organs.
2. Run **Stage 0** (`clover-reviewer` audit) before writing any training loop.
