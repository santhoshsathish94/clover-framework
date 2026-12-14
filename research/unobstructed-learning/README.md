# Unobstructed Learning — Code, Exact Model Sizes & Reproducible Proofs

<p align="center">
  <img src="visuals/clover_linkedin_unobstructed_learning_cover.png" width="820"
       alt="Unobstructed Learning — Empty Cup + Raw Primitives + Real Execution = Emergent Geometry">
</p>

- **Live Website Essay:** [**cloverframework.com/unobstructed-learning/**](https://cloverframework.com/unobstructed-learning/)
- **Hugging Face Model Collection (`allow_pickle=False` `.npz` weights):** [**Clover — Unobstructed Learning (`Santhoshsathish94`)**](https://huggingface.co/collections/Santhoshsathish94/clover-unobstructed-learning-6b201c1ecc3270efbf0a8720)
- **LinkedIn Article Draft:** [`docs/articles/unobstructed-learning-linkedin.md`](../../docs/articles/unobstructed-learning-linkedin.md)

---

## 1. What Is Unobstructed Learning?

- **Supervised Learning** pours human answers and habits into the cup first — capping the model inside human blind spots and polluting internal geometry whenever training repositories contain wrappers or shortcuts.
- **Reinforcement Learning** steers behavior through human-engineered reward shaping.
- **Unobstructed Learning** starts with an **Empty Cup (`0%` human answers, `0` style policing)**, provides only the **raw primitives of the medium** plus **real physical execution**, and steps out of the way so **doing the work** forms the internal geometry.

Following our Golden Rule — ***Look Before You Name*** — we did not invent this name up front. We watched the exact same law prove itself across **46 consecutive cycles** spanning four domains before naming what happened.

---

## 2. Exact Clover Organ Sizes & Hugging Face Checkpoints

Every Clover organ is compact (`40 KB` to `8.95 MB` in `BF16` — roughly **`100,000×` to `400,000×` smaller** than `500B–2T` frontier LLMs) and serialized strictly in safe, zero-pickle `allow_pickle=False` NumPy `.npz` tensors:

| Clover Organ | Exact Parameters | `BF16` RAM | What Emerged Without Human Answers | Hugging Face Repo |
| :--- | ---: | ---: | :--- | :--- |
| **Unobstructed Pure C Self-Coder (`Cup 2` / `Cup 3`)** | **`4,694,568`** (`Cup 2`) / `4,731,432` (`Cup 3`) | **`8.95 MB`** / `9.02 MB` | **`0.0%` human code**: `2.20×` solved goals (`11/18` vs. `5/18` frozen; `12/18` combined), invented `(!x) == ((x - 1) & x)`, `(~x) < x`, `((~x) < (~y)) ? x : y`, `(~y) - (~x)`, `*(p + i)` loops | [`Clover-Unobstructed-Pure-C-4.7M`](https://huggingface.co/Santhoshsathish94/Clover-Unobstructed-Pure-C-4.7M) |
| **Prime Rhythm Simplicity Organ (`Cycle 28`)** | **`20,000`** (`20K`) | **`40 KB`** | `0` prime labels up to `10M`: uniform L1 kept `12/12` primes `[2..37]` & shed `27/27` composites | [`Clover-Emergent-Geometry-And-Math-160K`](https://huggingface.co/Santhoshsathish94/Clover-Emergent-Geometry-And-Math-160K) |
| **Emergent C Geometry Cube (`Cycles 20–21`)** | **`49,152`** (`49K`, `16.4K`/seed) | **`96 KB`** | Scrambled `perm[0..63]`, `0` hints: invented exact **`6D` Boolean Hypercube** (`73.99%` energy, `100%` unseen) + Circular DFT | [`Clover-Emergent-Geometry-And-Math-160K`](https://huggingface.co/Santhoshsathish94/Clover-Emergent-Geometry-And-Math-160K) |
| **Pure Math Realms 1–4 Brain (`Cycles 23–27`)** | **`99,522 – 160,147`** (`160K`) | **`313 KB`** | `97` mystery symbols (`0` digits): `DFT(97)` circles + `DFT(96)` Discrete-Log Spiral; discovered `0`, `1`, `24/24` primes, `71/71` factorizations, Fermat & derivatives (`98.1%`) | [`Clover-Emergent-Geometry-And-Math-160K`](https://huggingface.co/Santhoshsathish94/Clover-Emergent-Geometry-And-Math-160K) |
| **Embodied 5-Sense + Lever Spine (`Cycles 1–19`)** | **`3,410,475`** (`3.41M`) | **`6.51 MB`** | `100%` 3D views, `0`-string `16 kHz` Tamil audio, `32`-rotor mechanical admittance, off-center lever law `R² = 0.999999` (`20/20` launches) | [`Clover-Embodied-5Sense-3.4M`](https://huggingface.co/Santhoshsathish94/Clover-Embodied-5Sense-3.4M) |
| **Purified 8-Repo Multi-Idiom C Organ (`Cycle 42`)** | **`4,225,976`** (`4.23M`) | **`8.06 MB`** | `6/6` freestanding `-Wall -Werror`, `12` deterministic greedy human idioms (`2.0×` over `K=1`), zero-shot `llabs` (`61/64`) | [`Clover-8Repo-MultiIdiom-C-4.2M`](https://huggingface.co/Santhoshsathish94/Clover-8Repo-MultiIdiom-C-4.2M) |
| **Native CUDA `sm_86` Bit-Universe (`Cycle 30`)** | `0` neural params (`src/clover_bit_universe.cu`) | `32 KB` L1 SRAM | **`68.72 Billion` continuous numbers (`4 GB` bits) in `2.015s`** (`2.874B` primes) + `6,002`-digit & `8,192`-bit primes | [`src/clover_bit_universe.cu`](src/clover_bit_universe.cu) |

---

## 3. Directory Layout & Reproducible Proof Ledgers

- [`clover/`](clover/) — Core Python modules:
  - [`pure_self_coder.py`](clover/pure_self_coder.py) — Empty-cup `CloverPureSelfCoder3D` (`z_goal_io ⊗ z_way_k`), Dual Bit+Magnitude probe sensor, atomic C11 grammar babbler.
  - [`c_grokker.py`](clover/c_grokker.py) — Scrambled-ID C semantics grokker + blind `DFT` / `6D` Walsh–Hadamard `FWHT` / Spearman tomography.
  - [`math_explorer.py`](clover/math_explorer.py) — Multi-realm cumulative math brain (`N = 97`) + Discrete-Log `DFT(96)` & Legendre quadratic-residue discovery.
  - [`timetested_c_mastery.py`](clover/timetested_c_mastery.py) — 8-repository freestanding C11 extractor (`musl`, `OpenBSD`, `PDCLib`, `picolibc`, `Lua`, `libtommath`, `zlib`, `lz4`), compositional sub-morpheme tokenizer, and `z_what ⊗ z_how` `K = 8` Craft Eigenmodes.
  - [`organism.py`](clover/organism.py), [`absorption.py`](clover/absorption.py), [`ast_composer.py`](clover/ast_composer.py) — Embodied 5-sense spine, 4-gate zero-oracle tensor absorber (`7,815` floats), and statement-level AST composer.
- [`src/`](src/) — Native C11 & CUDA engines:
  - [`clover_bit_universe.cu`](src/clover_bit_universe.cu) — `nvcc -O3 -arch=sm_86` `4 GB` packed-bit prime universe (`68.72B` numbers in `2.015s`) + multi-KB/MB giant bit-limb Lucas–Lehmer / Miller–Rabin kernels.
  - [`clover_spine.c`](src/clover_spine.c) — `16 kHz` acoustic + `1 kHz` `32`-rotor mechanical admittance spine.
- [`tests/`](tests/) — End-to-end cycle runners (`Cycles 19, 20, 21, 27, 28, 30, 42, 43, 46`).
- [`proofs/`](proofs/) — Raw JSON verification ledgers and compact `<1.3 MB` emergent geometry `.npz` tensors (`cycle19..cycle46`).
- [`pure_c_discoveries/`](pure_c_discoveries/) — Verbatim untaught C11 functions invented by Clover (`500/500` unseen 64-bit & `mmap PROT_NONE` guard-page verified).
- [`visuals/`](visuals/) — Architectural & outcome scorecards across every milestone.
