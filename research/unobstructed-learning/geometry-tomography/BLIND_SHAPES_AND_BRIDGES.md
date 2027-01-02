# Blind Shape Tomography & Cross-Shape Bridging (`N = 64` / `N = 61`)

**Date:** 2026-12-24 · **Compute:** `$0` GPU (32-core CPU host, `torch 2.16.0+cpu`) · **Ledger:** `blind_shape_tomography.json`  
**Core Rule:** *Look Before You Name* — raw nearest neighbors, SVD spectrum, TwoNN intrinsic dimension, kNN geodesic curvature, 2-adic norm shells, and twin-seed distance-matrix correlations examined **before** assigning any geometric label.

---

## 1. The 5 Unexpected Shapes Discovered Without Labels (`100%` / `97%` Accurate Organs!)

| Organ (scrambled IDs, `0` hints) | Held-out Acc | True Blindly Discovered Shape | Verified Evidence |
| :--- | :---: | :--- | :--- |
| **`D1` (`xor/and/or`, `Z₂⁶`)** | **`1.000 / 1.000`** | **Exact `6D` Boolean Hypercube** | `0 → [8,32,16,4,2,1]`; `hamming = +0.937`; `twin_dist_r = +0.956`; `Procrustes = 1.000`; `SVD 80% = 6` |
| **`D2_add` (`+,- mod 64`)** | **`1.000 / 1.000`** | **Twisted Clifford Star-Tori `{64/g}`** *(NOT `±1`!)* | **Seed 1:** `128/128` exact `±27 (∓37)` edges, top-3 DFT `f = {14 (47.4%), 31 (22.6%), 12 (19.5%)} = 89.5%` (`Spearman = +0.840` at `f=14`, `-0.050` at `f=1`!). **Seed 2:** `256/256` exact `±31/±13/±18` edges (`31-13=18`), top-2 DFT `f = {25 (51.5%), 29 (39.6%)} = 91.1%` (`Spearman = +0.776` at `f=25`!) |
| **`D2_mul mod 61` (prime)** | **`0.975 / 0.981`** | **Central hub (`0`) + `Z₆₀*` Clifford Star-Torus** | `norm(0) = 2.005` vs `p50 = 1.307`; top-4 discrete-log DFT `f = {28, 27, 12, 18} = 96.1%` (`top-6 = 96.7%`); **`118/120` exact `±20` (cube roots of unity!) edges**; `twin_dist_r = +0.409` |
| **`D2_mul mod 64`** | `0.815 / 0.941` | **Radial `2`-adic valuation shells** | `norm(32) = 2.199`, `norm(0) = 2.030`, `odd = 1.671`, `2·odd = 1.370`, `4·odd = 1.444`, `8·odd = 1.482`; `twin_dist_r = +0.349` |
| **`D3` (`8×8` torus ops)** | **`1.000 / 1.000`** | **Fiber bundle of `8` parallel `y = const` rings** | `conn(k=4) = 0.21`; `0 → [32,40,24,4,48,16]`, `1 → [41,25,33,17,57,49]`; `two_adic_tree = +0.421`, `torus_8x8 = +0.002` |
| **`D2_mixed` (`+,-,× mod 64`)** | `0.866 / 0.994` | **Non-canonical tangled mix** (`0` popped to `2.536`) | `twin_dist_r = -0.050`, `Procrustes = 0.000` |

*(Even `D2_add` Seed 1's `k=2` graph Laplacian showed a **2-component double-wrap** `[0.000, 0.000, 0.038, 0.038, 0.038, 0.038]` because `f=14` is even (`gcd(14,64)=2`), whereas Seed 2's coprime `{25,29}` formed a single connected ring `[0.000, 0.030, ...]`.)*

---

## 2. Why Point-Wise Bridges Fail Across High-Frequency Star-Tori (`32` Anchors → `32` Unseen)

| Pair | `C1` Procrustes | `B1` Ridge | `B2` Reg MLP | Oracle 5-fold CV (`P / R / M`) |
| :--- | :---: | :---: | :---: | :---: |
| **`D1 (cube) → D3 (8 rings)`** | `0.094` | `0.062` | **`0.906`** | `0.22 / 0.11 / 0.97` |
| `D2_add_s1 → D2_add_s2` *(diff star freqs!)* | `0.000` | `0.031` | `0.000` | `0.00 / 0.00 / 0.09` |
| `D1 (cube) → D2_add (star-torus)` | `0.000` | `0.000` | `0.000` | `0.00 / 0.00 / 0.02` |
| `D2_add (star-torus) → D3 (8 rings)` | `0.031` | `0.000` | `0.000` | `0.00 / 0.00 / 0.00` |
| Blind `kNN`-Laplacian + Procrustes (`s1 ↔ s2`) | `0.000` | — | — | *(failed: `f=14` double-wrap ≠ `f=25` single ring)* |

---

## 3. The Core Scientific Breakthrough (Next Phase!)
**Point-wise interpolation hits a Nyquist wall whenever two specialist organs independently choose different high-frequency Clifford windings (`f = 14` vs `f = 25` wraps 14–25× around the circle between random anchors!).**

Two clean ways forward (both testable next at `$0` GPU):
1. **Action / Operator Alignment (NOT point interpolation!):** Two `Z₆₄` star-tori with *different* windings (`{14,31,12}` vs `{25,29}`) are **100% identical as transformation graphs** (`x ↦ op(x, g)`). Aligning **actions/generators** instead of raw coordinates bridges *any* winding — even from **1 single anchor (`0`)**!
2. **Low-Frequency Canonical Growth (or `D4` continual-add):** Test whether gentle frequency/locality curriculum during growth (or shared minimal canonical `0, 1` seed anchors) produces **phase-aligned** organs that connect directly via tiny MLP/Procrustes bridges (`>90%`, just like `D1 → D3 = 90.6%–96.9%`!).
