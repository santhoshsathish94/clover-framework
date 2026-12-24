# Geometry Tomography: VibeThinker (`3B`/`1.5B`) & Unobstructed Specialist Organs

**Date:** 2026-12-24 · **Compute:** `$0` GPU (32-core CPU host, `torch 2.16.0+cpu` + pure-NumPy `float64` Gram)  
**Interactive 3D / 6D Explorers (standalone HTML, zero external CDNs besides Tailwind):**
- [**Clover Emergent Geometry (`D1`–`D3`)**](visuals/clover_shapes_3d_explorer.html) — real 6D PCA coordinates of all 6 organs, plain-English model & node guides, live 3D `a op b = c` calculator, `4D–6D` hyperspace rotation, and orbit tracer.
- [**VibeThinker `L00 → L35` Internal Layers**](visuals/vibethinker_internal_layers_3d.html) — live animated hidden-state unfolding across `0–63`, 4-bit binary (`0000–1111`), and 12-hour clock (`0–11`) vs. `Qwen2.5-Coder-3B` base.
- [**VibeThinker `3B` / `1.5B` Token Cloud**](visuals/vibethinker_shapes_3d.html) — 60 real tokens (`PC1–PC16` dimensionality breakdown, `0–9` curve, `<think>`/`</think>`/`<fim_middle>`).

---

## Verified Reports
1. [**FINDINGS_VT3B.md**](FINDINGS_VT3B.md) — `WeiboAI/VibeThinker-3B` vs `Qwen/Qwen2.5-Coder-3B` (`434/434` tensors, 3 nulls, `α*` weight-decay decomposition, RoPE `H>M>L`, `k_bias` spikes, `<think>`/`</think>` hub).
2. [**FINDINGS_VT_COMPARE.md**](FINDINGS_VT_COMPARE.md) — Cross-scale repeat check against `VibeThinker-1.5B` / `Qwen2.5-Math-1.5B` + live activation probes (**`91.9×` token-0 sink eliminated**, `L01` `94.2%` top-1% filter, orthogonal `<think> → </think>` switch).
3. [**TASK2_N1_RESULTS.md**](TASK2_N1_RESULTS.md) — `N = 1` bake-off: monolith melts `D1` (`0.897 → 0.488`, negative `D1↔D2` gradient cosine `-0.127`), while frozen `D1 + D3` + tiny nonlinear MLP bridge (`32/64` anchors) hit **`96.9%` unseen retrieval** and **`93.7%` unseen 2-step composition** (`3.3×` `A-Shared`).
4. [**BLIND_SHAPES_AND_BRIDGES.md**](BLIND_SHAPES_AND_BRIDGES.md) — Unlabeled shape discovery (**5 exotic exact manifolds:** `6D` hypercube, `{64/27}` & `{64/31}` Clifford star-tori `89.5%–91.1%` pure, `0`-hub + `Z₆₀*` discrete-log torus `96.1%` pure, concentric `2`-adic shells, and `8` parallel fiber rings) + **Nyquist wall** on point-wise bridges across high-frequency windings.

---

## Architectural Decision: 3 Paths Compared Honestly (No Hype)

| Path | How It Works | Verdict from Today's Evidence |
| :--- | :--- | :--- |
| **A. Train specialists → merge weights** | Train physics, chem, bio, math separately from one base, then merge weight deltas (`ΔW`) | **Risky for pure geometry.** Two independent organs invent *incommensurate* manifolds (`f = {14,31,12}` vs `{25,29}`!). Naive weight averaging destroys both (`0.000` alignment), and even `VibeThinker` melts unused capacity (`||E||: 0.98 → 0.54`, `<fim_middle>` erased) whenever one matrix holds everything. Only works well when locked to one shared dominant backbone (`u1 = 0.99`). |
| **B. Keep `Qwen4` (language/planning) + attach pure specialist organs** | **`Qwen4` handles language, intent, tool routing & messy real-world context**; frozen pure specialist organs handle exact math, geometry, physics, chemistry, biology via explicit verified calls | **Best practical path *right now*.** Zero melting of `Qwen4`, zero `92×` activation-sink corruption, every specialist stays `90%–96%`-pure and independently verifiable, and you can upgrade or swap one science organ without touching the rest. *(Exact evolution of Clover's `0B` tool architecture — replacing brittle scripts with pure learned geometric organs!)* |
| **C. Pure specialist organs talking directly in internal / action space** | No giant text monolith in the middle — separate un-melted organs talk via **aligned operators/actions** (`x ↦ op(x, g)`) instead of raw coordinates or text | **Best long-term research breakthrough.** Today proved point-space bridges hit a Nyquist wall on high-frequency windings (`0.000`), while **action/operator space is 100% isomorphic** (`64`-cycle = `64`-cycle from `1` anchor!). Solve that first on small `N = 1` organs before scaling. |

**Recommended order:** **Build `C` at tiny `N = 1` scale** (prove operator/action-space alignment across `D1 ↔ D2_add ↔ D3`, then physics/chem/bio invariants) **while using `B` in production** (`Qwen4` orchestrating verified specialists) so you get real-world outcomes immediately without waiting for `C` to mature.

---

## Reproducible Scripts
Located in [`scripts/`](scripts/): `tomography_vt3b.py`, `tomography_vt15b.py`, `probe_activations_vt3b.py`, `bakeoff_task2_n1.py`, `bakeoff_task2_bilinear_n1.py`, `blind_shape_tomography.py`.
