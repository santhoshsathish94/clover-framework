# Public Benchmark Ledgers — Clover v6.0 (`2026-11-26`)

This folder contains the raw JSON telemetry and outcome ledgers captured on `2026-11-26` across our `Hetzner k3` coordinator hub and `24 GB RTX 3090` `HG4-16R` GPU petals, plus the 1-command local reproducibility runner.

## Quick Autonomous Reproduction (Zero Human Setup)

Point any AI coding agent (`GitHub Copilot`, `Claude Code`, `Cursor`, `Codex`, `OpenCode`) at [`../../site/hg-format/REPRODUCE_AGENTS.md`](../../site/hg-format/REPRODUCE_AGENTS.md), or run directly:

```bash
python3 ../../site/hg-format/reproduce_hg_myths.py --verify-all --out ./local_repro_report.json
```

## Included Raw Run Ledgers

| File | What Was Measured | Key Verified Result |
|---|---|---|
| [`stage2_mesh_verify.json`](stage2_mesh_verify.json) | 14-petal `tsock://` (`4 B/tok`) cluster registration, `T=0` 4-way deterministic request clubbing, `mcp.json` stdio bridge, and `CloverMetricsLedger` `used_vs_unused` audit | `clubbing_answers_identical = true`, `clubbed_coalesced = 3`, `13` MCP tools verified |
| [`stage3_humaneval_164_arms1to4.json`](stage3_humaneval_164_arms1to4.json) | **Stage 3:** `164` canonical `HumanEval` Python tasks across `LFM3-Omni-2B` and `Qwen3.6-35B-A3B` (`Base` vs. `+ Clover-Harness-LoRA`) on `RTX 3090` petals | `LFM3-2B` solo **`64/164` (`39.02%`)** (`18.90%` pre-exposure-gate); `Qwen3.6-35B Base` solo **`113/164` (`68.90%`)**; `Qwen3.6-35B + LoRA` solo **`111/164` (`67.68%`)** |
| [`stage45_public_results.json`](stage45_public_results.json) | **Stage 4A:** `21` `Lean 4 v4.33.1 + Mathlib` theorems (`12` MiniF2F + `9` open RH Tier-2, executed on `k3` CPU) comparing `Nemotron-120B` solo vs. `Clover 4-Part + Goedel-Prover-V2-32B-HG4`<br>**Stage 4B:** `10` exact big-int obligations (`7/10` `120B` solo vs `6/10` pre-`ad3bc481` `A^B` addition)<br>**Stage 5:** Live `Chronos-Bolt-HG4`, `V-JEPA 2.1-HG4` (`1408-d`), and `Boltz-2` (`pLDDT 0.926 / 0.908` in `39.6–40.6 s`; `Boltz-2-HG4-16R` `529.55 MiB`, `7.57x` compression, `0.995939` cosine) | MiniF2F (`12` subset): `Goedel-32B + Clover` **`8/12` (`66.7%`, 3 Cycle-2 compiler repairs; `8/21` full suite)** + `0B` Lean tactic cascade **`6/12` (`50.0%`, 0 GPUs)** vs. `Nemotron-120B` **`5/12` (`41.7%`; `5/21` full suite)** |
| [`myth6_steering_results.json`](myth6_steering_results.json) | **Myth 6 (The Center Steering Wheel):** `6` underspecified domain-policy coding tasks (`AI Alone` unsteered vs. `Human Steering + AI`) | `AI Alone = 0/6 (0.0%, STOP_AND_ASK=0, 595.0 mean tokens)` vs. **`Human + AI = 5/6 (83.33%, 1.17 mean cycles, 277.5 mean tokens = -53% tokens)`** |
| [`opus_reality_probes_specialists.json`](opus_reality_probes_specialists.json) | Bidirectional reality probes co-designed in adversarial review with `Claude Opus 5.5`: Vision Step-0 pixel check (`sees_image_pixels_on_current_engine = false` on pure-C `HG4` text engines), `Probe 0` (`512 -> 48` time-series quantiles), `Probe 6` (`19` implicit discernment traps), and `Probes 1–4` (`yoshida4` `1/4` at `T=0.6`, KMP `10^18`, Peterson lock, `cube7`) | `0B` Periodogram+Conformal **`MASE = 0.3084`** & `Chronos-0.2B` **`0.4157` (`804.9 ms`)** vs. `2B/35B/120B` LLMs **`0/3`**; Implicit Discernment: `35B-LoRA` **`19/19` binary (`11/19` 4-way)** & `120B` **`19/19` binary (`14/19` 4-way)** vs. `Tier-0 regex` `5/19` & `Router-0.6B` `9/19` |
| [`local_repro_report.json`](local_repro_report.json) | Output of `reproduce_hg_myths.py --verify-all`: `FWHT-128` outlier rotation (`+7.36 dB` SQNR), `128 MiB vs 32 MiB` DRAM bus haul, `T=0` clubbing, `0xC107` `tsock://` `4 B/tok`, all `10/10` Stage-4B BigInt obligations (`<1 ms`), `180/180` defeasible rules, and Myth-6 oracle self-test | `all_passed = true` (`6/6` checks) |
| [`modal_l40s_rung0_uhg_clubbing.json`](modal_l40s_rung0_uhg_clubbing.json) | **Rung 0 (`HG` Universal Engine on `1× L40S`):** `Qwen/Qwen3-0.6B` (`100%` pure 4-bit `HG4`, `0.39 GB`) with CUDA Graph decode replay, `Wide-32` shared-weight tiling, and `1..64`-user + `512`-slot clubbing | **`351.26 tok/s`** solo (`313.17` cold micro-loop), **`8,420.37 tok/s`** (`64` users), **`21,460.63 tok/s`** (`2,048` tok) / **`21,112.24 tok/s`** (`32,768` tok, `512` slots) prefill, **`16/16` (`320/320` tokens) exact isolation** |
| [`modal_l40s_rung1_hg_35b.json`](modal_l40s_rung1_hg_35b.json) | **Rung 1 (`HG` Engine on `1× L40S 48GB`):** `Qwen3.5-35B-A3B` (`30 GDN + 10 GQA + 256E MoE`, `20.67 GiB` VRAM, 100% pure 4-bit `HG4`) | **`126.90 tok/s`** solo (`2×` fewer GPUs than `BF16`), **`1,041.51 tok/s`** (`32` users), **`2,117.21 tok/s`** prefill, **`8/8` (`128/128` tokens) exact isolation** |
| [`modal_h100_rung2_hg_120b.json`](modal_h100_rung2_hg_120b.json) | **Rung 2 (`HG` Engine on `1× H100 80GB`):** `Nemotron-3-Super-120B-A12B` (`Mamba-2 + GQA + 512E Latent MoE`, `62.49 GiB` VRAM, `16.71 GiB` free, 100% pure 4-bit `HG4`) | **`53.14 tok/s`** solo (`2.71×` faster than NVIDIA's `4× A100` `19.6 tok/s` = `10.8×` b=1/GPU), **`279.10 tok/s`** (`16` users = `5.25×` vs `HG` b=1), **`8/8` (`128/128` tokens) exact isolation** |
| [`modal_rung3_8xh200_full_kimi.json`](modal_rung3_8xh200_full_kimi.json) & [`modal_b200_kimi_pr5.json`](modal_b200_kimi_pr5.json) | **PR #5 `2.8T Kimi` Baselines & `B200` Precision Study:** Single-node `8× H200` `K31H` (`752.6 GiB`, `0.9567` cos) + `B200` pure `HG4` (`1,384 GiB` est. / `1,356.8 GiB` packed weights, **`0.9962` cos / `21.16 dB` SQNR**) | `5.55 tok/s` `T=1` / `3.97 tok/s` (`0.72×`) pre-GPU-KDA `5L-DSpark` (PR #5); **Pending live Rung 3:** `8× B200` & `AMD MI300X` `EP=8` + `8/16`-user clubbing on the staged `92/92` pure-`HG4` layers |

## Companion Runner Scripts

- [`../../site/hg-format/reproduce_hg_myths.py`](../../site/hg-format/reproduce_hg_myths.py) — Standalone `<5s` mathematical, wire-socket, and `0B` specialist verification script (no GPU or API key required; supports optional `--endpoint` live LLM A/B).
- [`../../research/benchmarks/run_stage45_public_bench.py`](../../research/benchmarks/run_stage45_public_bench.py) — Full `Lean 4 v4.33.1 + Mathlib`, `x-cruncher`, `Chronos-Bolt`, `V-JEPA 2.1`, and `Boltz-2` cluster runner.
- [`../../research/benchmarks/run_myth6_steering_bench.py`](../../research/benchmarks/run_myth6_steering_bench.py) — Live Myth-6 Human Steering vs. Unsteered Autopilot benchmark runner.
- [`../../research/benchmarks/run_opus_reality_probes.py`](../../research/benchmarks/run_opus_reality_probes.py) — Bidirectional multi-domain reality probe runner.
