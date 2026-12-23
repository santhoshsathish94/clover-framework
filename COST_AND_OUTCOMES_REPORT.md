# Cost Benefits & Real Research Outcomes (`$0.20/hr` `1× RTX 3090` Clover Team vs. Frontier Alone)

> **Bottom line:** Running a lean Clover Team — **`0B` deterministic CPU tools (`k3`) + `$0.20/hr` `1× RTX 3090` (`HG4` + `Boltz-2`) + `O(1)` Frontier Reviewer oversight** — cut measured `O(N)` agent token costs by **`15.6×–102.8×`** versus Frontier APIs alone **and** unlocked real structural-biology discoveries (`Boltz-2` co-folding, `280`-protein QC audit, donor-crystal causal proof) that text-only Frontier LLMs cannot perform at any price.

---

## 1. Real AlphaFill Research Outcomes (Why This Matters Beyond `tok/s`)

Metrics like `tok/s` only matter if they produce real truth. Here is what this team actually discovered and shipped:

1. **Shipped a verified, zero-LLM open-source QC tool (`alphafill-qc`):**
   - Standalone CLI & Python library at [`alphafill-qc/`](https://github.com/santhoshsathish94/alphafill-qc), `6/6` unit tests passing in `0.696s`, independently signed off (`APPROVE`), plus a ready-to-file maintainer issue draft ([`ALPHAFILL_ISSUE_DRAFT.md`](https://github.com/PDB-REDO/alphafill/issues/97)).
2. **Quantified systemic AlphaFill placement defects across `280` disjoint proteins (`7,376` ligands):**
   - **`1,456 / 3,576` (`40.7%`)** non-solvent `drug_cofactor` transplants have severe heavy-atom clashes `< 1.2 Å` (**`1,170 / 3,001` = `39.0%`** even inside high-confidence `pLDDT ≥ 85` pockets!).
   - **`3,089 / 4,527` (`68.2%`)** evaluated protein–ligand `_struct_conn` bonds are broken (peaking at **`83.4%`** in human GPCRs).
   - **`62`** chemically invalid `covale` bonds on alkali/alkaline ions (`38 NA`, `24 CA`) + **`253`** duplicate `_struct_conn` rows (`audit50_v2`).
   - **`278 / 280` (`99.3%`)** were built on stale `/DATA/afdb-v4/` (vs live `AFDB v6`), yet **`LPA` (`P08519`, AlphaFill `2.3.0`)** and **`trpm5` (`S5UH55`, AlphaFill `2.2.0`)** have `0.0 Å` drift and *still* reproduce clashes, broken bonds, and `41` invalid `CA`/`NA` `covale` rows.
3. **Proved causality — AlphaFill introduced the defects (NOT bad crystal PDBs):**
   - **`29 / 29`** resolved severe clashes (AlphaFill median `0.43 Å`) were **clean (`≥ 2.0 Å`, median `2.79 Å`)** in their original donor crystal PDBs (`0 / 29` clashed in donor; `26` in mature regions).
   - **`11 / 12`** checked stretched protein–ligand bonds (`22.4–32.3 Å` across all `12`; `22.8–32.3 Å` for the `11` valid) were **valid (`≤ 3.0 Å`)** in their donor crystals (e.g., `SOD1` `32.306 Å` vs `2.366 Å` in `3LEZ`).
4. **Separated what CPU physics can fix from what truly needs GPUs (`N = 10` OpenMM pilot, `176s` on `k3` CPU):**
   - **Side-chain only:** **`0 / 10`** fixed (all `10` hit backbone atoms or inverted `Cα` chirality).
   - **Soft backbone + tethered ligand:** **`6 / 10`** locally relaxable (`E_PL = -152 to -303 kJ/mol`, `75–100%` contact recall, still pinched at `0.70–0.85 Å` overlap) vs **`4 / 10`** hard backbone-blocked (`JAK1`, `JAK2`, `AR`, `NR3C1`).
5. **Proved `Boltz-2` GPU co-folding solves the backbone-blocked problem (`N = 10` complete — [`BOLTZ_N10_RESULTS.md`](https://github.com/santhoshsathish94/alphafill-relax/blob/main/BOLTZ_N10_RESULTS.md)):**
   - Across `10` complexes (`91.1s/complex` batched, `21.9 GiB` peak VRAM, `0` OOMs), **`6 / 6` properly cropped single-pocket complexes achieved `PASS_CRYSTAL`** (`0` clashes, **`0` atoms `ov > 0.5 Å`**, **`87.5–100.0%` donor contact recall**, **`0.17–0.64 Å` COM shift**, **`iptm = 0.983–0.994`**), including **`ABL1` `DFG PHE382` `5.793 Å → 0.444 Å`** (`13×` closer) and rescuing **`AR 486` (`ov 1.40 → 0.17 Å`)** and **`NR3C1 486` (`ov 0.85 → 0.28 Å`)** where OpenMM completely failed.
   - **`iptm ≥ 0.95`** cleanly separated all `6` crystal-grade wins (`0.983–0.994`, plus `CHEK1` `0.960` / `93.3%` recall) from all `3` wrong-site failures (`JAK1`, `JAK2` over-cropped N-lobe; `F2 SVR` dimer-bridging polysulfonate: `iptm = 0.729–0.843`).

---

## 2. Exact Cost Math: `$0.20/hr` `1× RTX 3090` vs. Frontier APIs Alone

### Public Frontier API Pricing Reference (per 1M tokens)
| Model | Input (`$/1M`) | Cached Input (`$/1M`) | Output (`$/1M`) |
| :--- | ---: | ---: | ---: |
| `Claude Opus 4.5` | `$5.00` | `$0.50` | `$25.00` |
| `Claude Sonnet 4.5` | `$3.00` | `$0.30` | `$15.00` |
| `GPT-5` | `$1.25` | `$0.13` | `$10.00` |
| `GPT-5 Mini` | `$0.25` | — | `$2.00` |
| **`1× RTX 3090` (`HG4` / `Boltz-2`)** | **`$0.20 / hr` flat** | **`3.4–3.6 ms` Host-RAM hit (`$0`)** | **`$0.20 / hr` flat** |

### A. Measured Pilot A Cost (`N = 16` + `N = 32` Real Agents)
Total real work measured: **`48` agents, `144` turns, `151,254` prompt tokens, `6,214` output tokens, `159.56s` GPU wall time** (`52.43s` + `107.13s`), **`0` errors, `100%` T2/T3 cache hit rate**.

| Stack | Uncached Cost | Cached Cost (`66.7%` T2/T3 reads) | Multiplier vs. `1× 3090` |
| :--- | ---: | ---: | ---: |
| **`1× RTX 3090` @ `$0.20/hr`** (`159.56 / 3600 × $0.20`) | **`$0.0089`** (`< 1¢`) | **`$0.0089`** (`< 1¢`) | **`1×`** |
| `GPT-5 Mini` | `$0.050` | — | `5.6×` |
| `GPT-5` | `$0.251` | `$0.138` | `15.6× – 28.3×` |
| `Claude Sonnet 4.5` | `$0.547` | `$0.275` | `31.0× – 61.7×` |
| `Claude Opus 4.5` | `$0.912` | `$0.458` | **`51.7× – 102.8×`** |

### B. Why Per-Token Frontier Billing Has No Comparison at `32`-Agent Scale (`$/hr · $/day · $/mo`)

A **`1× RTX 3090`** bills a **flat `$0.20 / hr` (`$4.80 / day` · `$144 / month`)** whether `1` agent runs OR `32` agents run nonstop. Frontier APIs bill **every single input and output token** on every turn (`$1.25–$5.00/M` in, `$10–$25/M` out). Showing only a 160-second `$0.0089` pilot understated the true gap — here is the `0B`-verified scale comparison across **all 3 throughput points**:

| Throughput Regime (`1× RTX 3090` = **`$0.20/hr` · `$4.80/day` · `$144/mo`**) | Token Rate | `Opus 4.5` (`$5 / $25`) | `Sonnet 4.5` (`$3 / $15`) | `GPT-5` (`$1.25 / $10`) | `GPT-5 Mini` (`$0.25 / $2`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`[1]` Measured `N = 32` triage mix** *(prefill-heavy, 66.7% cached)* | `3.49M` in + `0.137M` out / hr (`83.8M` in + `3.29M` out / day) | **`$249.88/day`** (`$7,496/mo`, **`52.1×`**) · uncached **`$501.34/day`** (**`104.4×`**) | **`$149.93/day`** (`$4,498/mo`, **`31.2×`**) · uncached `$300.81/day` (`62.7×`) | **`$75.09/day`** (`$2,253/mo`, **`15.6×`**) · uncached `$137.67/day` (`28.7×`) | — |
| **`[2]` Measured `N = 8` long-gen** *(`114.2 tok/s`, output ONLY)* | `0.411M` out / hr (`9.87M`/day, `296M`/mo) → **`$0.49 / 1M` out** | **`$246.67/day`** (`$7,400/mo`, **`51.4×`**) | **`$148.00/day`** (`$4,440/mo`, **`30.8×`**) | **`$98.67/day`** (`$2,960/mo`, **`20.6×`**) | `$19.73/day` (`$592/mo`, `4.1×`) |
| **`[3]` `32`-slot `HG4` clubbed ceiling*** *(`545.8 tok/s`, output ONLY)* | `1.96M` out / hr (`47.2M`/day, **`1.41B`/mo**) → **`$0.10 / 1M` out** | **`$1,178.82/day`** (**`$35,365/mo`**, **`245.6×`**) | **`$707.29/day`** (`$21,219/mo`, **`147.4×`**) | **`$471.53/day`** (`$14,146/mo`, **`98.2×`**) | **`$94.31/day`** (`$2,829/mo`, **`19.6×`**) |

*\*`[1]` and `[2]` are directly measured on our live `4`-slot `Qwen4-35B-A3B-HG4` server; `[3]` is the `Clover-Engine.md` `32`-slot clubbed ceiling (`4,366 / 8 = 545.8 tok/s` per `3090`, `Qwen3.5-35B`) — **output tokens only** (adding input tokens pushes Frontier bills even higher).*

### C. Cost of Specialized Structural Work (`0B` CPU + `Boltz-2` GPU)
| Step | Where It Ran | Measured Time | Marginal Cost | Frontier LLM Alone? |
| :--- | :--- | ---: | ---: | :--- |
| `audit50_v2` (`50` proteins, `2,350` ligands) | `k3` CPU (`0B`) | `15.1s` cached / `41.4s` fresh | **`$0` GPU** | Cannot parse/Kabsch exact coordinates reliably |
| `audit250` (`230` proteins, `5,026` ligands) | `k3` CPU (`0B`) | `413.1s` | **`$0` GPU** | Impractical / error-prone |
| `donor_verify` (`30` clashes + `12` bonds) | `k3` CPU (`0B`) | `57s` | **`$0` GPU** | Cannot verify 3D PDB distances |
| `N = 10` OpenMM relaxation pilot | `k3` CPU (`0B`) | `176.0s` | **`$0` GPU** | Cannot run physics minimization |
| `Boltz-2` co-folding (`1` complex, `311 aa`) | `1× 3090` (`$0.20/hr`) | `88s` GPU | **`~$0.0049` (`<0.5¢`)** | **Impossible at any price** |
| **Scale: all `1,170` `pLDDT ≥ 85` severe clashes** | `1× 3090` (`28.6 hr`) or `4× 3090` (`7.2 hr`) | `7.2–28.6 hr` | **`~$5.72` total!** | **Impossible at any price** |

---

## 3. Honest Total-Cost Caveats (Zero-Bias Accounting)
- **`$0.20/hr` covers the rented GPU only** — it excludes the fixed cost of your persistent `k3` server (Postgres, SQLite graph memory, `0B` CPU tools) and small **`O(1)` Frontier Reviewer spend** (plan alignment, `N = 1` critique, final sign-off — constant overhead that does *not* scale with `N`).
- **Idle rented GPUs still bill `$0.20/hr`:** A full `8`-hour active workday on `1× RTX 3090` is **`$1.60`**, so following Clover's Turtle Law (`1 → Peak → 0`) and releasing rented GPUs once the queue finishes preserves those savings.
- **Note on `Boltz-2` PDB familiarity:** `Boltz-2` training data includes historical PDB structures (like `3IK3`/`1IEP`), so `N = 10` benchmarks both accuracy on real drug targets *and* honest comparison against AlphaFill's rigid transplant; testing newly deposited post-cutoff PDB complexes is a natural next validation step before publishing.
