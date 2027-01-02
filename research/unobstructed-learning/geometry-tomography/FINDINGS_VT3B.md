# VibeThinker-3B vs Qwen2.5-Coder-3B — Weight & Geometry Tomography

**Date:** 2026-12-24  
**Models (exact 1-to-1 pair, verified 434/434 tensors, `6,171,877,376` B each, `bfloat16`):**
- Post-trained: `WeiboAI/VibeThinker-3B` (SHA `77bd2cced09193c8b9a59a32bd8577bbd1f3e01c`, MIT, `arXiv:2606.16140`)
- Base: `Qwen/Qwen2.5-Coder-3B` (SHA `09d9bc5d376b0cfa0100a0694ea7de7232525803`)

**Method:** Pure-NumPy safetensors reader + `float64` Gram eigendecomposition (`svd_rel_err = 1.97e-15` on `k_proj`, `2.30e-13` on `q_proj[:512,:512]`), orthogonal weight-decay decomposition `ΔW = (α* - 1) W_base + ΔW_⊥`, 3 nulls (`Rademacher sign-flip`, `element shuffle`, `BF16-matched Gaussian`), BF16 ordinal ULP histograms, RMSNorm & SwiGLU gauge-invariant checks, RoPE frequency-band slicing, and full `151,936`-row embedding tomography with anisotropy centering & norm-matched controls.  
**Reviewer audit:** `clover-reviewer` (`REVISE` → all mathematical/null fixes applied prior to run).

---

## Core Takeaway (In Plain Terms)

**VibeThinker-3B did *not* apply a small LoRA-style patch or invent a totally alien geometry.**  
It ran a **massive, full-parameter "shrink-and-carve" rebuild**:
1. Replaced **`42%–87%`** of every matrix (`α* ≈ 0.43–0.73`), shrinking total Frobenius weight norms by `~14%–25%` (`final_norm` down to **`64.5%`**) and washing out rare/unused/FIM embeddings.
2. **Kept high rank** (`erank(ΔW_⊥) / Rademacher = 0.78–0.96` on Layer 18) — **not** a low-rank adapter.
3. **Preserved and *amplified* the base model's top backbone axes** (`down_proj` `u1` cos **`0.991`**, `gate_proj` `U16` overlap **`90.0×`** random baseline, **`64/64 = 100%` positive** Rayleigh diagonal on all Layer-18 MLP matrices).
4. **Sharpened pre-existing mathematical geometry** rather than inventing it from zero (`digits 0..9` Mantel distance correlation vs `|i-j|`: **`+0.862 → +0.921`**, `p = 0.0005` mean-centered; `a..j` stays null `+0.034`; `A..J` weakens `+0.509 → +0.434`).
5. **Rewired *local / high-frequency* attention channels far more than long-range ones** (`q_proj` RoPE H/M/L in `L33`: **`1.03 / 0.82 / 0.65`**) and carved out **`<think>` (`151665`) / `</think>` (`151666`)** control tokens plus elevated `k_bias` updates (`L33 = 0.298` vs `q_bias = 0.010`).

---

## Key Verified Numbers

### 1. Metadata Diff (Only Real Structural Changes)
- `max_position_embeddings`: `32768 → 131072` (no `rope_scaling`, `rope_theta = 1e6` unchanged)
- `max_new_tokens`: `2048 → 65536`
- Added 2 new tokens: **`151665: '<think>'`**, **`151666: '</think>'`** (22 → 24 added tokens)

### 2. Layer-18 Detailed Spectral & Alignment Audit (`n1.json`)
| Matrix | Shape | `rel_dw` | `α*` | `erank(ΔW_⊥)` vs `Rad` | `U16` / `V16` (× random) | Rayleigh `top64` (pos) | `max/std` base → vt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q_proj` | `2048×2048` | `0.788` | `0.534` | `913 / 1169 (0.78×)` | `8.9× / 18.1×` | `+0.052 (62/64)` | `11.1 → 8.3` |
| `k_proj` | `256×2048` | `0.653` | `0.658` | `192 / 212 (0.90×)` | `2.7× / 6.0×` | `+0.028 (61/64)` | `9.5 → 9.1` |
| `v_proj` | `256×2048` | `0.506` | `0.653` | `223 / 235 (0.95×)` | `1.9× / 1.8×` | `-0.001 (37/64)` | `7.7 → 6.5` |
| `o_proj` | `2048×2048` | `0.629` | `0.605` | `1019 / 1190 (0.86×)` | `9.2× / 1.7×` | `+0.046 (61/64)` | `21.4 → 16.3` |
| `gate_proj` | `11008×2048` | `0.764` | `0.515` | `1710 / 1847 (0.93×)` | `90.0× / 26.6×` | `+0.122 (64/64)` | `33.3 → 22.3` |
| `up_proj` | `11008×2048` | `0.700` | `0.569` | `1742 / 1846 (0.94×)` | `34.7× / 16.3×` | `+0.086 (64/64)` | `24.1 → 22.0` |
| `down_proj` | `2048×11008` | `0.694` | `0.576` | `1760 / 1841 (0.96×)` | `19.5× / 42.8×` | `+0.088 (64/64)` | `33.8 → 32.4` |

*(BF16 `ulp1` energy share = `0.000` across all 7 matrices; `frac_exact_eq = 0.0018–0.0025`. Bias `rel_dw` at L18: `q=0.015`, `k=0.037`, `v=0.059`.)*

### 3. Depth Profile (`L00..L35`)
- **`q_proj` `rel_dw`:** climbs smoothly **`0.612` (`L00`) → `0.869` (`L35`)** (`α*: 0.607 → 0.428`).
- **`gate_proj` `rel_dw`:** peaks mid-late **`L19–L22`** (`0.776–0.787`, `α*: 0.489–0.505`).
- **`q_rope` H/M/L shift:** flat at `L00` (`0.61/0.60/0.63`), strongly **high-frequency skewed** late (`L20: 0.87/0.84/0.64`, `L27: 0.88/0.83/0.62`, `L33: 1.03/0.82/0.65`).
- **`k_bias` spikes** (up to `0.298` at `L33`) vs flat tiny `q_bias` (`0.007–0.033`).
- **`L01` SwiGLU outlier:** median neuron product ratio **`0.199`** (`p01 = 0.187`, `max = 1.487`) vs `~0.59–0.65` in all other layers — turns `L01`'s MLP into a selective bottleneck.
- **`final_norm`:** `rel_dw = 0.3647`, `ratio_mean = 0.6454`.

### 4. Embedding & Geometry (`151,936 × 2048`, `tie_word_embeddings=True`)
- **Global mean flip:** `cos(μ_active_base, μ_active_vt) = -0.2408` (`||μ||: 0.269 → 0.341`), explaining why identical `unused_pad` rows (`n=269`, `cos(row0,row1)=+1.0000`) show raw `1 - cos = 1.130`. Mean-centered active BPE `1 - cos = 0.4373`.
- **Carving effect (norm-matched random BPE controls):**
  - `active_bpe` avg (`n=151,643`): `||E||: 0.976 → 0.540` (`dnorm = -0.437`), raw `1 - cos = 0.702`.
  - `<|fim_middle|>` (code FIM): `1.366 → 0.387` (`1 - cos = 0.730`, washed out).
  - `digits 0..9`: `1 - cos = 0.149` (ctrl `0.638`), `dnorm = +0.012` (ctrl `-0.355`).
  - `math_ops` (bare / space): `1 - cos = 0.189 / 0.219` (ctrl `0.655 / 0.813`).
  - `code_kw` (space): `1 - cos = 0.207` (ctrl `0.650`).
  - `reasoning` (`Wait`, `Therefore`, `Verify`…): `1 - cos = 0.304` (ctrl `0.803`).
- **4 special tokens grown from `0.388` init:** `<|im_start|>` (`0.612`), `<|im_end|>` (`0.690`), **`<think>` (`0.662`)**, **`</think>` (`0.717`)**.
  - Nearest neighbors of **`<think>`**: `'<|im_end|>' (0.40)`, `'<|im_start|>' (0.38)`, `'</think>' (0.28)`.
  - Nearest neighbors of **`</think>`**: `'\n\n' (0.44)`, `' Provide' (0.43)`, `' Ensure' (0.41)`, `'#endregion' (0.39)`, `' Done' (0.39)`.
- **Ordered `0..9` geometry (mean-centered Mantel `r` vs `|i-j|`, 2,000–5,000 perms):**
  - `digits 0..9`: `base = +0.862 (p=0.0005)` → **`vt = +0.921 (p=0.0005)`** (`ΔE = +0.790`, `k1 = 0.486`).
  - `ctrl a..j`: `base = +0.066` → `vt = +0.034` (null).
  - `ctrl A..J`: `base = +0.509` → `vt = +0.434` (weakened).

---

## Honest Limits (What Static Weight Tomography *Cannot* Tell Us)
1. Cannot separate SFT vs. RL vs. offline self-distillation contributions.
2. Parameter/delta norm ≠ causal activation importance.
3. Cannot prove whether `131k` context works or trace exact *multi-step* reasoning circuits — that requires **live activation probing** (Phase 2).
4. Spectral nulls were run on **Layer 18** (`n1.json`); full 36-layer spectral/null sweep is optional next step if needed.
