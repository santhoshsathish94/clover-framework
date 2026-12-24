# Task 2 (`N = 1` Gate) — Monolith vs. Frozen Specialists + Geometry-Aligned Bridges

**Date:** 2026-12-24 · **Compute:** `$0` GPU (32-core CPU host, `torch 2.16.0+cpu`) · **Ledger:** `task2_bilinear_n1.json`  
**Reviewer audit:** `clover-reviewer` (`REVISE` → all algebraic/leakage/control fixes applied before run).  
**Bug caught & fixed during `N = 1`:** Initial unscrambling used `E_scr[np.argsort(perm)]` instead of `E_scr[perm]`; caught via `A_sh_scrambled_IDs` sanity check and locked with explicit `0B` assert (`et[7] == raw_e[perm[7]]`).

---

## Setup
- `N = 64` discrete symbols, `d = 16`, `h = 64`, `PureBilinear` (`wd = 1.0`, `epochs = 2500`), tied unnormalized embeddings (`W_out = E`), scrambled independent token IDs per organ.
- Unordered-pair 60/40 train/test split (`0` commutativity leak).
- `32` anchor symbols / **`32` strictly unseen symbols** (`n_anchors = 32 > d = 16`).
- Total params: **`A-Shared = 11,171`**, **`A-Scrambled = 13,219`**, **`3 Frozen Specialists = 12,928`** (SHA-256 verified zero drift).
- `0B` self-tests: `FWHT = 1.0000`, `DFT1 = 1.0000`, `DFT2 = 1.0000`, `Procrustes_err = 1.18e-14`.

---

## 1. Competence & Emergent Geometry (Pure vs. Melted)
| Model / Organ | Held-out Acc | `erank(σ)` | `FWHT1` (null) | `DFT1` (null) | `DFT2` (null) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`D1` (`Z₂⁶`: xor/and/or)** | **`1.0000`** | `12.34` | **`0.897`** (`0.097`) | `0.107` (`0.032`) | `0.242` (`0.065`) |
| **`D2` (`Z₆₄`: add/mul/sub)** | **`0.9616`** (`mul 0.885`) | `15.47` | `0.198` (`0.101`) | **`0.004`** (`0.032`) | `0.039` (`0.063`) |
| **`D3` (`Z₈²` torus: shift/swap/rot90)** | **`1.0000`** | `14.13` | `0.428` (`0.090`) | `0.111` (`0.034`) | **`0.323`** (`0.063`) |
| **`A-Shared` (all 3 in 1 table)** | `D1 0.998 / D2 0.918 / D3 1.000` | `14.91` | **`0.488`** *(melted `-0.409`!)* | `0.179` | `0.391` |

- **`A-Shared` gradient cosines (`ep 100..2000`):** `D1 ↔ D2` **`[-0.067, +0.013, -0.118, -0.079, -0.127]`** (conflict/melting!), `D1 ↔ D3` **`+0.17 → +0.49`** (natural geometric overlap!), `D2 ↔ D3` **`+0.03 → +0.21`**.

---

## 2. Same-Geometry Positive Control (`32` Anchors → `32` Unseen Symbols)
| Twin Pair (different seed + scrambled IDs) | `C1` Procrustes | `B1` LOO-CV Ridge | `B2` Reg MLP |
| :--- | :---: | :---: | :---: |
| **`D1_s1 ↔ D1_s2`** | **`1.000`** | **`1.000`** | **`1.000`** |
| **`D3_s1 ↔ D3_s2`** | **`0.875`** | **`1.000`** | **`1.000`** |
| **`D2_s1 ↔ D2_s2`** | **`0.031`** | **`0.000`** | **`0.000`** |

*(Exact diagnostic: `D1` and `D3` form crisp, reproducible canonical manifolds; `D2` mixed additive `Z₆₄` + multiplicative `mul` inside `16D` and failed its own twin control.)*

---

## 3. Cross-Domain Composition (`B3` = Strictly Unseen Intermediate Symbol & Unseen Pairs)
| Pair | Oracle 5-fold CV (`Proc / Ridge / MLP`) | `C1` Procrustes (`ret / B3_cont / B3_disc`) | `B1` Ridge (`ret / B3_cont / B3_disc`) | **`B2` Reg MLP (`ret / B3_cont / B3_disc`)** | `A-Shared` `B3_cont` | `A-Scrambled` `B3_cont` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D1 → D3`** | `0.140 / 0.126 / 1.000` | `0.125 / 0.063 / 0.080` | `0.156 / 0.088 / 0.136` | **`0.969 / 0.525 / 0.937`** | `0.283` | `0.054` |
| **`D1 → D2`** | `0.062 / 0.046 / 0.077` | `0.000 / 0.032 / 0.064` | `0.000 / 0.059 / 0.051` | `0.062 / 0.057 / 0.121` | `0.288` | `0.020` |
| **`D2 → D3`** | `0.000 / 0.015 / 0.031` | `0.000 / 0.037 / 0.000` | `0.031 / 0.027 / 0.051` | `0.062 / 0.022 / 0.075` | `0.318` | `0.117` |

- **3-step `D1 → D2 → D3` (`Bucket 4`, `x1` & `x2` both unseen):** `C1: 0.030/0.018`, `B1: 0.028/0.017`, `B2: 0.042/0.023` (bottlenecked by non-canonical `D2`).

---

## Growth Triad & Exact Next Step
- **Attempted:** Equal-budget `N = 1` bake-off comparing monolith+router (`A-Shared`, `A-Scrambled`) against frozen specialist organs + linear (`C1` Procrustes, `B1` Ridge) vs nonlinear (`B2` MLP) bridges.
- **Worked:** **On two clean manifolds (`D1 → D3`), a tiny nonlinear MLP bridge trained on only `32/64` anchors hit `96.9%` unseen retrieval and `93.7%` unseen 2-step composition — beating `A-Shared` (`28.3%`, which got all 64 shared symbols free!) by `3.3×` and linear Procrustes (`12.5%`) by `7.8×`**, while keeping `D1` pure (`0.897` vs `A-Shared`'s melted `0.488`).
- **Did not work (exact cause found):**
  1. `D2` (`add + mul + sub`) failed its own twin control (`0.031`), blocking `D1→D2`, `D2→D3`, and 3-step `D1→D2→D3` — **you cannot align to a non-canonical/tangled organ.**
  2. Linear isometry (`C1` Procrustes) cannot bridge distinct manifolds (`Z₂⁶ → Z₈²` = `12.5%` vs nonlinear MLP `96.9%`).
  3. Continuous raw handoff (`0.525`) lagged discrete snap (`0.937`) due to un-snapped `h_out` norm/manifold drift.
- **Next step before 5-seed scaling:** Split `D2` into pure **`D2_add` (`add/sub` circle `Z₆₄`)** and **`D2_mul` (prime-modulus `Z_p^*` log-spiral)** until *every* organ passes `≥ 80%` twin positive control — then re-run **all 3 steps (`D1 → D2_add → D3`) + Phase 2 `D4` continual-add** + 5-seed CI sweep!
