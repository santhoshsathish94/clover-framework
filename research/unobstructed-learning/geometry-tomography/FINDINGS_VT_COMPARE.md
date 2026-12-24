# VibeThinker-3B & VibeThinker-1.5B — Cross-Scale Weight + Activation Synthesis

**Date:** 2026-12-24 · **Compute:** `$0` GPU (32-core CPU host, `torch 2.16.0+cpu` + pure-NumPy `float64` Gram)  
**Pairs audited:**
- `WeiboAI/VibeThinker-3B` vs `Qwen/Qwen2.5-Coder-3B` (`434/434` tensors, identical `6,171,877,376` B, `bfloat16`)
- `WeiboAI/VibeThinker-1.5B` vs `Qwen/Qwen2.5-Math-1.5B` (`339` vs `338` tensors; extra `lm_head.weight` is exact duplicate of `embed_tokens.weight`, `rel_diff = 0.0000e+00`, `bfloat16`)

---

## 1. Universal Fingerprint (Repeats Across *Both* 3B Coder & 1.5B Math!)

| Signature | `VibeThinker-3B` (`L18` / all `36`) | `VibeThinker-1.5B` (`L14` / all `28`) | Verdict |
| :--- | :---: | :---: | :--- |
| **Shrink-and-carve `q_proj` `rel_dw` (`α*`)** | `0.612→0.869` (`0.607→0.428`) | `0.531→0.697` (`0.595→0.458`) | **UNIVERSAL** |
| **`final_norm` scaling ratio** | **`0.6454`** | **`0.6321`** | **UNIVERSAL** |
| **SwiGLU neuron product ratio** | `~0.59–0.65` (`L01` outlier `p50=0.199`) | **`~0.335–0.368`** (uniform) | Shrink **UNIVERSAL**; `L01` dip `3B`-specific |
| **Full-rank update (`erank(ΔW_⊥) / Rademacher`)** | `0.78–0.96` | `0.80–0.96` | **UNIVERSAL** (NOT low-rank!) |
| **Locked onto base top backbone axes** | `down u1=0.991`, `gate u1=0.958`, `gate U16r=90.0×`, `64/64` pos Rayleigh | `down u1=0.989`, `gate u1=0.968`, `gate U16r=71.9×`, `64/64` pos Rayleigh | **UNIVERSAL** |
| **RoPE `H > M > L` rewrite** | `L33: 1.03 / 0.82 / 0.65` | `L27: 0.85 / 0.72 / 0.61` *(note `rope_theta: 10K→640K`)* | **UNIVERSAL** |
| **`k_bias` spikes vs flat `q_bias`** | `k_b` up to `0.298` vs `q_b 0.007–0.033` | `k_b` up to **`0.341`** vs `q_b 0.012–0.034` | **UNIVERSAL** (`10×–25×`) |
| **4 special tokens grown from pad init** | `<\|im_start\|>`, `<\|im_end\|>`, `<think>`, `</think>` | `<\|im_start\|>`, `<\|im_end\|>`, `<think>`, `</think>` | **UNIVERSAL** |
| **Vocab carving (vs norm-matched ctrl)** | `digits 0.149` (ctrl `0.638`), `dnorm +0.012` (ctrl `-0.355`) | `digits 0.080` (ctrl `0.246`), `dnorm -0.056` (ctrl `-0.278`) | **UNIVERSAL** |
| **Ordered `0..9` geometry (mean-centered Mantel `r`)** | `+0.862 → +0.921` (`ΔE=+0.790`, `p=0.0005`) | `+0.871 → +0.855` (`ΔE=+0.834`, `p=0.0003`) | Base already owns `0..9`; post-training preserves/reinforces it |
| **Global mean vector flip `cos(μ_b, μ_v)`** | **`-0.2408`** | `+0.9672` | `3B`-specific |

---

## 2. Live Activation Probing on `VibeThinker-3B` vs `Qwen2.5-Coder-3B` (Task 1)

1. **Massive-activation attention sink *eliminated*:**
   - In base `Qwen2.5-Coder-3B`, token 0 (`'Compute'`) spikes to **`||h[0]|| = 2,710.5–2,892.3`** across `L06–L28` (**`91.92×`** larger than `mean||h[1:]|| = 29.5` at `L06`!).
   - In **`VibeThinker-3B`**, `||h[0]||` collapses to **`27.2–67.3`** (**`1.02–1.18×`** normal token norms!).
   - True `erank` *excluding token 0* stays nearly identical (`10.25–11.03` vs `9.70–11.49` in base) — checking the anomaly prevented a false "14× rank expansion" claim!
   - *(Side bonus for quantization engines like `HG4`: eliminating `92×` activation spikes makes low-bit compression dramatically cleaner.)*

2. **`L01` is a real super-sparse early filter in `3B`:**
   - `|act|` drops `4×` (`0.004 → 0.001`), while **top-1% neuron energy share climbs to `94.2%` / `93.5%` / `92.8%`** (`math`/`code`/`prose` — `~110` of `11,008` neurons carry `94%` of all energy).
   - Mid-layer `L18`/`L22` also doubles top-1% concentration (`0.198 → 0.334` math; `0.120 → 0.455` prose) and unifies domain cosines (`cos(math, prose)`: `L18 0.881 → 0.945`, `L22 0.897 → 0.957`).

3. **`<think> → </think>` performs an orthogonal mode switch:**
   - `open_think` (`<think>\n`): top next tokens `('We', 0.651), ('The', 0.348)`.
   - `mid_think` (after `remainder 11.`): **`('Alternatively', 0.933)`** — strong self-verification/branching trigger.
   - `close_think` (`</think>\n`): `('To', 0.897), ('First', 0.083)`.
   - `post_think_ans` (`The remainder is `): **100% digit mass in top-8** (`'1': 0.389, '6': 0.126, ...`).
   - Cosine between `open/mid/close` and `post_think_ans` collapses to **`-0.017 / +0.075 / +0.051`** (near-orthogonal readout transition!).

4. **Raw vs Chat-Wrapped `NLL`:**
   - Raw completion `NLL` jumped massively (`math 1.855 → 7.848`, `code 0.870 → 8.234`, `prose 4.093 → 11.006`), **but** inside `<|im_start|>...<|im_end|>` chat tags both are close (`base 5.390` vs `vt 5.631`) — proving most of the raw `NLL` jump reflects template specialization rather than total English loss.

---

## 3. Direct Design Lesson for Task 2 (Geometry Alignment Bake-Off)
Both VibeThinker models prove you get extreme reasoning power **without** destroying the base model's dominant axes (`u1 = 0.99`, `U16r = 72–90×`, `64/64` positive Rayleigh) — yet monolith specialization still forces **massive melting** of unused capabilities (`||E||: 0.98 → 0.54`, `<|fim_middle|>` erased).  
Next: test directly whether **separate un-melted specialist organs joined by a dominant-axis / Procrustes-aligned latent bridge** beat both (a) a routed monolith and (b) unaligned specialists on **unseen cross-domain composition** and **zero-forgetting Domain-4 addition**.
