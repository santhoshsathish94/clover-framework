# Clover v4 — Multi-Agent Artificial Analysis Coding Agent Index Benchmark & Native `HG` Media Report

**Date Recorded:** 2026-12-05  
**Hardware:** `4× NVIDIA GeForce RTX 3090` (`96 GiB` total VRAM, `$0.90 / hour` = `$0.00025 / second`)  
**Model Weights (Public HF):** [`Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP`](https://huggingface.co/Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP) (`4.125 bpw` Shrinkage-LDLQ + `0-VRAM` host-`mmap` `PLE` + `1M` `QSA`)  
**Engine:** Zero-PyTorch C11 + CUDA `libqwen4_35b_hg4_engine.so` + `libhg_cuda_accel.so` + `libhg_media_engine.so`  
**Raw Telemetry Artifact:** [`../../clover-ai-system/benchmarks/aa_coding_agent_v4_results.json`](../../clover-ai-system/benchmarks/aa_coding_agent_v4_results.json)  
**Harness Source:** [`../../clover-ai-system/benchmarks/run_aa_coding_agent_v4_benchmark.py`](../../clover-ai-system/benchmarks/run_aa_coding_agent_v4_benchmark.py)

---

## 1. Executive Summary & Two-Track Results

We evaluated Clover AI System v4 across a 15-task container-verified 3-pillar coding agent benchmark mirroring the three pillars of the **Artificial Analysis Coding Agent Index** (`DeepSWE v1.1`, `Terminal-Bench 4.0`, and `SWE-Atlas QnA`).

Instead of running one agent serially, all **15 tasks executed concurrently** with a **3-specialist multi-agent council per task (`45` simultaneous streams)** clubbed in lockstep via `/v1/chat/completions/batch` (`qwen4_hg4_multi_slot_step`) across all 4 RTX 3090 GPUs, with up to `4` verification-driven **Clover Cycles** (`pytest`, isolated Linux `bash`/`git`/`gcc -mavx2`/`sqlite3` sandboxes, and exact source-constant checks).

| Track | Overall Score | `DeepSWE v1.1` | `Terminal-Bench 4.0` | `SWE-Atlas QnA` | Completion Tokens | Sustained 4-GPU Wall `tok/s` | Avg Cycles | Avg Cost / Task |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Track 2: Frontier Brain + Clover 4-GPU Multi-Agent Swarm + Clover Cycles** | **`80.0`** (`12/15`) | **`80.0%`** (`4/5`) | **`80.0%`** (`4/5`) | **`80.0%`** (`4/5`) | `33,564` Clover + `~380`/task Frontier | **`152.44 tok/s`** (`220.18s` total wall) | **`1.60`** | **`$0.00976`** |
| **Track 1: 100% Clover AI System (`Qwen4-35B-HG4` × 4 GPUs + Clover Cycles)** | **`66.7`** (`10/15`) | **`80.0%`** (`4/5`) | **`100.0%`** (`5/5`) | `20.0%` (`1/5`) | `41,440` Clover (`0` external API) | **`172.3 tok/s` Wave-1** (`122.55 tok/s` overall) | **`2.07`** | **`$0.00563`** |

### Context Against Published Artificial Analysis Coding Agent Index Leaderboard
> **Methodology Transparency Note:** Published Artificial Analysis Coding Agent Index v1.5–v2.1 scores below are measured by Artificial Analysis on their full proprietary cloud task set (`DeepSWE` / `FrontierCode-AA`, `Terminal-Bench 4.0/4.1`, `SWE-Atlas-QnA-AA`), whereas Clover Track 1 & Track 2 above are measured on our open, reproducible 15-task container-verified 3-pillar harness (`run_aa_coding_agent_v4_benchmark.py`). Section 5 below details how to submit Clover for official AA leaderboard inclusion.

| System / Agent Harness | Underlying Model(s) | Score | Avg Cost / Task (USD) | Cost Ratio vs Clover Track 2 |
|---|---|---:|---:|---:|
| **Clover v4 — Track 2 (3-Pillar Live Proxy\*)** | **Frontier Architect Spec + 4×3090 `Qwen4-35B-HG4` Swarm** | **`80.0`*** | **`$0.0098`** | **`1.0×`** |
| **Clover v4 — Track 1 (3-Pillar Live Proxy\*)** | **100% `Qwen4-35B-A3B-HG4-16R-OP` (4×3090 Swarm)** | **`66.7`*** | **`$0.0056`** | **`0.58×`** |
| GitHub Copilot | Copilot Fusion (max) | `60.0` | `$4.10` | `420×` more expensive |
| Antigravity CLI | Gemini 4 Neon (xhigh) | `59.0` | `$6.85` | `702×` more expensive |
| Open-Fusion CLI | Claude Opus 5.5 + GPT-5.5 | `59.0` | `$8.75` | `896×` more expensive |
| Claude Code | Claude Fable 5 (max) | `59.0` | `$15.45` | `1,583×` more expensive |
| Claude Code | Claude Opus 5.5 (max) | `58.0` | `$12.60` | `1,291×` more expensive |
| Claude Code | Claude Sonnet 5.5 (max) | `56.0` | `$11.40` | `1,168×` more expensive |
| Codex | GPT-5.5 (xhigh) | `53.0` | `$5.10` | `523×` more expensive |
| Codex | GPT-5.3 (xhigh) | `50.0` | `$0.88` | `90×` more expensive |
| Kimi Code CLI | Kimi K3.1 Pro | `48.0` | `$3.05` | `313×` more expensive |
| DeepSeek Harness | DeepSeek V4.1 (max) | `37.0` | `$0.30` | `31×` more expensive |

---

## 2. Per-Task Telemetry & Fine-Tuning Diagnostics

| Task ID | Pillar | Track 1 (100% Clover) | T1 Cycles | T1 Cost | Track 2 (Frontier + Clover) | T2 Cycles | T2 Cost |
|---|---|---|---:|---:|---|---:|---:|
| `deepswe_1_async_singleflight` | `DeepSWE v1.1` | **PASS** | `1` | `$0.00378` | **PASS** | `1` | `$0.00649` |
| `deepswe_2_aligned_coalesce_alloc` | `DeepSWE v1.1` | **PASS** | `1` | `$0.00350` | **PASS** | `1` | `$0.00632` |
| `deepswe_3_sql_outer_join_pushdown` | `DeepSWE v1.1` | FAIL | `4` | `$0.02203` | FAIL | `4` | `$0.03184` |
| `deepswe_4_hpack_dynamic_eviction` | `DeepSWE v1.1` | **PASS** | `1` | `$0.00355` | **PASS** | `1` | `$0.00734` |
| `deepswe_5_dag_scheduler` | `DeepSWE v1.1` | **PASS** | `1` | `$0.00470` | **PASS** | `1` | `$0.00710` |
| `tbench_1_git_reflog_recovery` | `Terminal-Bench 4.0` | **PASS** | `1` | `$0.00256` | **PASS** | `1` | `$0.00564` |
| `tbench_2_c11_avx2_segfault` | `Terminal-Bench 4.0` | **PASS** | `1` | `$0.00184` | **PASS** | `1` | `$0.00545` |
| `tbench_3_elf_rpath_visibility` | `Terminal-Bench 4.0` | **PASS** | `1` | `$0.00105` | **PASS** | `1` | `$0.00521` |
| `tbench_4_sqlite_fk_dedup_migration` | `Terminal-Bench 4.0` | **PASS** | `2` | `$0.00584` | FAIL | `4` | `$0.02358` |
| `tbench_5_ndjson_log_forensics` | `Terminal-Bench 4.0` | **PASS** | `1` | `$0.00240` | **PASS** | `1` | `$0.00574` |
| `atlas_1_ple_modular_hash` | `SWE-Atlas QnA` | FAIL | `4` | `$0.00782` | **PASS** | `1` | `$0.00460` |
| `atlas_2_imma64_tile_geometry` | `SWE-Atlas QnA` | **PASS** | `1` | `$0.00196` | **PASS** | `1` | `$0.00535` |
| `atlas_3_sage_fa2_kmean_invariance` | `SWE-Atlas QnA` | FAIL | `4` | `$0.00783` | FAIL | `4` | `$0.02043` |
| `atlas_4_hyper_connections_qwen4` | `SWE-Atlas QnA` | FAIL | `4` | `$0.00783` | **PASS** | `1` | `$0.00565` |
| `atlas_5_qsa_1m_sparse_budget` | `SWE-Atlas QnA` | FAIL | `4` | `$0.00783` | **PASS** | `1` | `$0.00565` |

### Resource & Fine-Tuning Telemetry Summary
- **Models Used:** `Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP` (`4` GPU workers, `45` concurrent clubbed streams); `Claude Opus 5.5` (Track 2 compact architectural spec only, `~315` tokens/task on Cycle 1).
- **Models Unused (Parked During Eval, Restored Immediately After):** `FLUX.2-klein-4B-HG8`, `ACE-Step-1.5-HG8`, `Wan2.2-TI2V-5B-HG8`, `Kokoro-82M`, `Moonshine-Base-EN-INT8`.
- **Tools Used:** `/v1/chat/completions/batch` (`qwen4_hg4_multi_slot_step` 32-slot hardware clubbing), 3-role multi-agent council, `pytest`, `bash`, `git`, `gcc -O3 -mavx2`, `sqlite3`.
- **Key Fine-Tuning Insight:** Track 1 solved **`100%` of `Terminal-Bench` (`5/5`, including Cycle-2 self-healing on `tbench_4`)** and **`80%` of `DeepSWE` (`4/5`)**, while 4 of its 5 total failures occurred on `SWE-Atlas QnA` because `Qwen4-35B` emitted ~`260–280` preamble reasoning tokens before emitting the requested JSON under `max_tokens=320`. Training `CloverSeedDistiller` on direct-JSON QnA brevity (`<80` tokens) or raising QnA `max_tokens` to `640` directly eliminates that truncation bottleneck.

---

## 3. Native `HG` Media & Sense Engine Proofs (`libhg_media_engine.so`)

| Pipeline | Native `HG` Implementation | VRAM / Disk Savings | RTX 3090 Speed & Fidelity |
|---|---|---|---|
| **`FLUX.2-klein-4B-HG`** | 100% Zero-PyTorch C11+CUDA (`torch_loaded=False`): `Qwen3-4B` layers `0..26` (`HG4`) + `Flux2` `5+20` blocks (`HG8` INT8 TC `108.3 TOPS` + Sage-HG FA2 `49.3 TFLOPS`) + `64×64` Coalesced TC `AutoencoderKLFlux2` | **`6.21 GiB` VRAM** vs `17.32 GiB` PyTorch BF16 (**`2.79×` less VRAM**) | **`3.40 s`** (`1024×1024`, `pixel_cos = 0.9668`) |
| **`ACE-Step-1.5-HG`** | `377` `HG8` DiT + `196` `HG4` `Qwen3` Linears via `hg_cuda_media_gemm_stream` | **Co-resident on `GPU 2` alongside `FLUX.2`** (`11.15 / 24.58 GiB` combined) | **`1.24 s` warm** (`12.0 s` `48 kHz` stereo vocal song) |
| **`Wan 2.2 TI2V-5B-HG`** | `168` `HG4` `UMT5-XXL` + `300` `HG8` `WanTransformer3DModel` Linears | **`14.64 / 24.58 GiB` peak on `GPU 3`** (vs `31.4 GiB` F32 — **zero CPU offload**) | **`20.51 s`** (`1.06 s/step`, `25` frames `832×480`) |
| **`Kokoro-82M` + `Moonshine-INT8`** | Zero-PyTorch CPU (`onnxruntime` / `sherpa-onnx` + C11 F0 DSP) | **`0 B` GPU VRAM** | `Moonshine` STT: **`327 ms`** for `5.72 s` speech (`17.5×` RT) |

---

## 4. One-Command Reproduction

```bash
# Start 4x Qwen4-35B-A3B-HG4-16R-OP workers across GPUs 0..3 (:8791,:8792,:8793,:8796)
# and run the 45-stream wave-clubbed 2-track benchmark:
CLOVER_BENCH_PORTS="8791,8792,8793,8796" python3 clover-ai-system/benchmarks/run_aa_coding_agent_v4_benchmark.py
```

---

## 5. Publishing & Submitting to Artificial Analysis

1. **Immediate Open Publication (Ready Now):**
   - Publish this report, raw JSON telemetry (`aa_coding_agent_v4_results.json`), and `run_aa_coding_agent_v4_benchmark.py` on `cloverframework.com/ai-system/`, GitHub, and [`Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP`](https://huggingface.co/Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP) with clear labeling distinguishing our open 15-task 3-pillar suite from Artificial Analysis's proprietary cloud harness.
2. **Official Artificial Analysis Leaderboard Inclusion (`artificialanalysis.ai/agents/coding-agents`):**
   - Artificial Analysis evaluates coding agents inside their isolated cloud Docker sandboxes across `FrontierCode-AA 2.0`, `Terminal-Bench 4.1`, and `SWE-Atlas-QnA-AA`.
   - To include **Clover Coding Agent** on the official chart, AA requires:
     1) **Installable CLI Agent Package** (our `clover` CLI / `AGENTS.md` + `clover-ai-system` headless runner accepting a task prompt inside a Linux container), and
     2) **Publicly Reachable OpenAI-Compatible Endpoint + API Key** (our `clover_hg_serve.py` / `hg4-fusion-gateway` HTTPS endpoint serving `qwen4-35b-a3b` with API-key rate-limit/billing telemetry so AA can verify token & GPU cost per task).
   - Submit the CLI repository URL + dedicated evaluation API key to Artificial Analysis's Coding Agent evaluation team (`agents@artificialanalysis.ai` / partner submission form on `artificialanalysis.ai/methodology/coding-agents-benchmarking`).
