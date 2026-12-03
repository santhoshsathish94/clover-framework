# Clover AI System — Late-2026 Research & Components-vs-Models Master Plan

- **Branch:** `feat/clover-ai-system` *(active multi-step build branch; no PRs to `main` until milestones are complete and verified)*
- **Date:** `2026-12-02`
- **Governing Cycle:** `AGENTS.md` (`Context → Direction → Execution → Outcome → Growth`)
- **Core Design Rule:** **Never use a neural model where a deterministic component gives an exact answer; use sub-1B specialized converters only to translate raw sensory signals; keep one uncompromised coordinator brain in `HG` format for judgment and planning under Human Direction.**

---

## 1. Late-2026 Landscape Findings (What Changed & What Helps Us Most)

### A. Single-24GB-GPU Coordinator Brains (`Apache-2.0`, `HG4`-Ready)
1. **`Qwen3.8-27B` (Nov 2026, Apache-2.0 — Dense Multimodal `28B`):**
   - Architecture: `64` layers of `3:1` **Gated-DeltaNet + Gated-Attention** (already supported natively by Clover's C11/CUDA `HG` engine!).
   - Footprint: `~56 GB` BF16 → **`~14 GiB` in `HG4`**, leaving **`~10 GiB` free** on a single `24 GB` GPU for KV cache (`262K` native / `1M` YaRN) and sensory converters.
   - Capabilities: Native co-trained image + video projector, tunable `reasoning_effort` (`low`/`medium`/`xhigh`), preserved thinking across turns, **`84.3%` OSWorld-Verified**, **`73.0%` Terminal-Bench 2.1**, **`61.7%` SWE-bench Pro**, **`90.3%` LiveCodeBench v6**, **`89.2%` GPQA Diamond**.
2. **`Qwen3.6-35B-A3B` (Apache-2.0 — `35B` Total / `3B` Active MoE):**
   - Footprint: **`17.5 GiB` in `HG4`**, already verified on our `HG` engine at `112–155 tok/s` solo (`4,366–10,288 tok/s` clubbed across `8× 3090 / 4090`), `73.4%` SWE-bench Verified, with a co-trained `model.visual` projector ready to re-mount.
3. **Edge / Laptop Tier (`4 GB – 16 GB`):**
   - `LFM2.5-24B-A2B` (`2B` active tool-calling MoE), `Gemma 4 E4B / 12B` (`Apache-2.0`, native linear image + raw audio converter), and `Qwen3-0.6B` (`0.39 GB` `HG4`) for ultra-fast routing.

### B. Vision, Documents & GUI Grounding (`See`) — `Oct–Nov 2026`
- **Deterministic Components Win 100% on Digital Inputs (`0B`, `<5 ms`, `0` GPU watts):**
  - **Digital PDFs / Office / HTML / SVG / QR:** `PyMuPDF` + **Deterministic `ToUnicode` Entropy Gate** (catches broken font maps automatically) + `zbar` / `libxml`.
  - **Web & Desktop App Screens:** `Playwright` DOM snapshot + OS Accessibility Trees (`Windows UIAutomation` / `Linux AT-SPI` / `macOS AXUIElement`) give **`100.0%` exact clickable bounding boxes** with zero pixel guessing.
- **Sub-1.3B Specialized OCR Converters Crush `235B` VLMs (`180×` Smaller on `OmniDocBench v1.6`):**
  - `TeleOCR` (`1.2B`, Apache-2.0, **`96.91%`**), `MiniCPM-OCR 1.0` (`1.3B`, Apache-2.0, Nov 2026, **`96.44%`**, `1.2 pages/s`), and `PaddleOCR-VL 1.6` (`0.9B`, Apache-2.0, **`96.34%`**, tables/formulas/stamps) all beat `Qwen3-VL-235B` (`89.78%`)!
  - **Canvas / Photo / Video Fallback:** Brain's own co-trained Vision Projector (`Qwen3.8-27B` / `Qwen3.6-35B`) + `V-JEPA 2.1` (`0.51 GiB` `HG4`) for 3-signal foveated frame selection (`JEPA Surprise ∪ Brain Query ∪ Exact OCR Symbol Tape`).

### C. Hearing & Voice (`Hear` & `Speak`) — `Oct–Nov 2026` Commercial-Safe Open Stack
- **Deterministic Audio Components (`0B`, Pure C / CPU):**
  - `Silero VAD` (MIT) + `STFT` `80/128-band Log-Mel` + **Neutral Acoustic Telemetry** (`F0` contour, pause durations `ms`, RMS energy `dB`, speaking rate — passed neutrally without hardcoding rising pitch to "question" in Tamil/tonal languages) + **`sherpa-onnx` (`Apache-2.0`, zero-PyTorch C/ONNX runtime)**.
- **Sub-1B Ear Converters (`MIT` / `Apache-2.0`):**
  - **Fast English / Dictation:** `NVIDIA Parakeet TDT 0.6B v3` (**`2.77%` WER** at `3,332×` real-time factor, beating `Whisper-large-v3`!) + `Moonshine` (`61.5M`, pure CPU).
  - **All 22 Indian Languages:** `ai4bharat/indic-conformer-600m-multilingual` (`0.6B`, MIT).
  - **Global 99 Languages:** `Whisper-large-v3-turbo` (`0.8B`, MIT) / `Mistral Voxtral Realtime` (`Apache-2.0`).
- **Voice Converters (`Apache-2.0` / `MIT` — Strictly Commercial-Safe):**
  - **CPU / Zero-GPU Default:** **`Kokoro-82M`** (`82M`, **Apache-2.0**, `0 GB` GPU, `1,060 Elo` on laptop CPU) + **`IndicParler-TTS`** (Indian languages).
  - **Expressive GPU Option:** `Step Audio EditX` (`Apache-2.0`, `1,102 Elo`), `VoxCPM2` (`Apache-2.0`, pure C++/GGUF zero-PyTorch), or `Chatterbox` (`MIT`). *(Explicitly exclude non-commercial `Breeze TTS 2`, `Fish S2`, `Voxtral TTS CC-BY-NC`.)*

### D. Action, Code, Math, Memory & Verification (`Act` & `Judge`)
- **Where Components (`0B` Libraries) Must Own 100% of Execution & Verification:**
  1. **Exact & Symbolic Math / Constraints:** `x-cruncher` (BigInt, `N!`, `\pi`) + `SymPy` (algebra/calculus) + `Z3` (SMT logic/scheduling constraints).
  2. **Code Structure & Diagnostics:** `Tree-sitter` AST + `LSP` symbol/call graph + compiler/test runner exit codes.
  3. **Forecasting & Statistics:** `0B` Periodogram + Split-Conformal `P10/P50/P90` (`MASE 0.3084` in `<110 ms` CPU; `0.10 GiB Chronos-Bolt` only on non-periodic regimes).
  4. **Memory, Rules & Safety Gates:** `SQLite` (`todos` + `FTS5`) + `<task_id>.md` Git ledger + **`0B` Defeasible Rule Resolver** (`rejected` status + `unless` specificity) + **`0B` Verbatim Quote Gate** + **`0B` Exact Symbol Tape** (`⟦lit:k⟧` so 18-digit IDs, paths, and bounding boxes are copied bit-exact, never regenerated by neurons) + `STOP_AND_ASK` boundary gate.
  5. **Tool Scaling Without Prompt Flooding:** `0B` / tiny `BM25 + embedding` Top-K `mcp.json` tool selector (preventing the `39% → 18.9%` schema-flooding collapse on compact models; `Dual-Channel Tool-NCM` adopted only if it beats Top-K retrieval on a sealed 150-tool gate).

---

## 2. Step-by-Step Build Plan ("One Thing at a Time" on `feat/clover-ai-system`)

Each piece is built, unit-tested, and benchmark-verified cleanly before moving to the next:

1. **Piece 1 — Clean Modular Spine & Fail-Closed Truth Core (`clover_system/`):**
   - Clean package spine with **zero random-weight stubs** (`delete/forbid manual_seed(42)` fake adapters), **Exact Symbol Tape (`⟦lit:k⟧`)**, **`0B` Defeasible Rule & Quote Verifier**, `STOP_AND_ASK` gate, `CloverMetricsLedger`, and Sealed Canary regression runner.
2. **Piece 2 — Deterministic `Act` Component Pack (`0B` Compute & Code Spine):**
   - Unified `mcp.json` C/Python component server: `x-cruncher` BigInt + `SymPy`/`Z3` solver + `0B` Conformal Forecaster + `Tree-sitter` AST inspector + Top-K schema filter (`0` prompt bloat).
3. **Piece 3 — Sense 1 (`See`): Deterministic Document/UI Inspector + Sub-1B OCR Converter:**
   - `PyMuPDF` (with `ToUnicode` mojibake/entropy gate) + `Playwright`/OS Accessibility (`UIAutomation`) exact element tree → automatic fallback to `PaddleOCR-VL 1.6` / `TeleOCR` (`~1B`) on scans + Exact Symbol Tape bounding boxes.
4. **Piece 4 — Senses 2 & 3 (`Hear` & `Speak`): `0B` Audio DSP + Sub-1B Ear & `Kokoro-82M` Voice:**
   - `Silero VAD` + `STFT` + neutral pause/energy DSP + `sherpa-onnx` / `Parakeet-0.6B-v3` + `IndicConformer-600M` (22 Indian langs) + `Kokoro-82M` (`Apache-2.0` CPU TTS).
5. **Piece 5 — Sense 5 (`Judge`): Single-GPU `HG` Coordinator Brain (`Qwen3.8-27B` / `Qwen3.6-35B-A3B`) + Native Vision:**
   - Port `Qwen3.8-27B` (and re-mount `model.visual` on `Qwen3.6-35B-A3B`) into Clover's `HG` engine (`14–17.5 GiB` on `1× 24 GB` GPU), wired to Pieces 1–4 over `4 B/tok` `tsock://` sockets with multi-cycle verifier escalation.
6. **Piece 6 — Foveated `JEPA`, `Dual-Channel Tool-NCM` & `Clover-Seed` Experiments:**
   - Benchmark 3-signal foveated `V-JEPA 2.1`, `150`-tool `Dual-Channel Tool-NCM` vs. Top-K retrieval, and `Clover-Seed` distillation — promoting only what beats the simpler baseline on sealed canaries.

---

## 3. Verified Implementation & Benchmark Ledger (`clover-ai-system/system/`, `23/23` Tests Passing under `python -W error`)

All six pieces of the modular Clover AI System foundation are implemented and verified on `feat/clover-ai-system`:

| Piece | Module(s) | Key Verified Capability & Benchmark Result |
| :--- | :--- | :--- |
| **Piece 1 — Truth Spine** | `symbol_tape.py`, `fail_closed_loader.py`, `defeasible_rules.py`, `tool_router.py`, `canary_ratchet.py` | `ExactSymbolTape` (`⟦lit:k⟧`, `⟦box:k⟧`) bit-exact preservation; Fail-Closed Converter Gate (SHA-256, commercial license, convergence, shuffled-pair spike, beats `0B` cascade); `DefeasibleRuleBook` (`staging` quarantine + `unless`/specificity); `TopKToolRouter` prunes `150` MCP tools `5,853 → 330` est. tokens (**`94.36%` schema reduction**); `SystemMetricsLedger` + `SealedCanaryRatchet` auto-rollback. |
| **Piece 2 — `0B` Act Pack** | `act_components.py` | Divide-and-conquer arbitrary-digit `BigInt` (`10,000!` = `35,660` exact digits, BBP hex $\pi$); exact `Fraction` Gaussian solver (`0` residual on ill-conditioned `8×8` Hilbert matrix); MRV backtracking finite `CSP` solver; `16×` zero-padded Hann-periodogram + parabolic sub-bin + Split-Conformal `P10/P50/P90` forecaster (**`MASE = 0.00046`** on `512 → 48` multi-seasonal series); Python `AST` symbol/complexity inspector. |
| **Piece 3 — Sense 1 (`See`)** | `sense_see.py` | `0B` PDF extractor (`pypdf`) guarded by `ToUnicode` CMap mojibake/scanned-page quality gate (`inspect_text_layer_quality_0b`); `0B` HTML DOM interactive tree + live Windows `user32` desktop window rect enumerator bound to `⟦box:k⟧`; `0B` temporal frame-diff & spatial ink detector (**`>95%` static patches skipped**); fail-closed `VisionConverterAdapter` (`PaddleOCR-VL-1.6` / `TeleOCR`). |
| **Piece 4 — Senses 2 & 3 (`Hear` & `Speak`)** | `sense_hear_speak.py` | `0B` WAV PCM codec, VAD silence stripper (`>55%` dead air skipped, `0` neural ASR calls on pure silence), `80`-band Log-Mel filterbank, **language-neutral** autocorrelation `F0` / `dBFS` / pause telemetry (no hardcoded tonal `rising_pitch == question` bias), deterministic TTS currency/date/handle clause normalizer, **`60 ms` (`3×20 ms`)** `BargeInTurnController`, and fail-closed `EarConverterAdapter` / `VoiceConverterAdapter` (rejecting `CC-BY-NC` traps). |
| **Piece 5 — Single-GPU `HG` Brain** | `coordinator_brain.py` | `24 GB` single-GPU `HG4` profile selector (`Qwen3.6-35B-A3B-HG4` `18.4 GiB` `153.2 tok/s` solo, `Qwen3.8-27B-HG4` `14.2 GiB` native vision, `Goedel-Prover-V2-32B-HG4` `16.8 GiB`) + unified 5-Gate `CloverCoordinatorBrain` (`STOP_AND_ASK` → Defeasible Rules → Symbol Tape + Top-K Tools → Multi-Cycle `0B` Tool Execution → Verbatim Quote/Number + Oracle Verification with Cycle-2+ repair tracking & `<task_id>.md` ledger). |
| **Piece 6 — `JEPA`, `Tool-NCM` & `Clover-Seed`** | `foveated_jepa_ncm.py` | 3-Signal `FoveatedJEPAFilter` (`Surprise ∪ Query-Salience ∪ Scoped Symbol-Tape Anchor`, **`>85%` redundant chunks dropped** even with full-desktop container rects on tape); 3-way `BM25` vs `DualChannelToolNCM` (truncated-SVD `V_r` + 5-seed Ridge LOO) vs `RRF` with exact paired McNemar gate (honestly returning `promote_ncm_over_0b = False` on 6-query eval); `CloverSeedDistiller` with two-sided executable oracle + length-ratio DPO guards. |
| **Piece 7 — Multi-Round Opus 5.5 Hardening (`Spine v2`)** | All `system/*.py` + `tests/test_piece7_opus55_adversarial_regression.py` | Multi-round adversarial debate & live exploit verification with **Claude Opus 5.5** (`29/29` tests passing under `python -W error`, signed off **`READY TO COMMIT`**): moved `STOP_AND_ASK` to `validate_and_invoke` choke point (blocking `argv` lists, wrapped `bash -c`/`cmd /c`/`powershell -Command`, `$IFS`, `pwsh /enc` / `--encodedcommand` / `―enc` `CharTraits.IsDash` / `-token -c -enc`, piped `| sudo/timeout/exec/|& bash`, `Remove-Item -Re`/`―Re`, and SQL `/**/` comments); unified per-task nonce `ExactSymbolTape` + NFKC `Decimal` & paired-quote grounding (blocking echo-tool number laundering); Poole strict subset specificity; leakage-free Fisher-$g$ + rolling finite-sample conformal forecaster; Forward-Checking MRV CSP; hidden-ancestor DOM stack + DPI-aware Win32 DWM rects + script-aware mojibake detector; and `whisper_v3` (`n_fft=400`) + `parakeet_nemo` Mel presets + RAPT first-peak octave-free `F0` tracker. |

---

## 4. Live 5-Sense Verification on `k3` CPU Server (`benchmarks/clover_system_v2_live_k3_report.json`)

Executed end-to-end with **100% real commercial-safe weights (`0` mocks, `0` random stubs)** on Hetzner `k3` (`32` cores, `124 GiB` RAM):

1. **Sense 3 (`Speak`) $\to$ Sense 2 (`Hear`) Closed-Loop Live Round-Trip (`VERIFIED`):**
   - `Kokoro-82M` (`Apache-2.0` ONNX, SHA-256 `7d5df8ec…`) synthesized `11.52 s` (`276,480` samples @ `24 kHz`) from Symbol-Tape-encoded invoice text.
   - `0B` RAPT prosody telemetry measured `f0_median_hz = 194.49 Hz` (`voiced_fraction = 60.95%`, `5` natural clause pauses).
   - `Moonshine-Base` (`MIT` `sherpa-onnx`, SHA-256 `7e38770f…`) transcribed the synthesized WAV back to `"Invoice 984,512 for $1,250 and 50 cents was approved on November 27, 2026."`.
2. **Sense 1 (`See`) Live Scanned PDF & Hospital Invoice PNG OCR (`VERIFIED`):**
   - Image-only scanned PDF (`0` text layer) triggered `empty_or_scanned_page` in `inspect_text_layer_quality_0b`, routed automatically into `PP-OCRv4` (`Apache-2.0` ONNX, SHA-256 `48fc40f2…`), and recovered `CONTRACTID774499110022` and `TOTAL USD 48120.00` (+ all 6 lines of `img1_hospital_invoice.png`).
3. **Sense 4 (`Act`) 60-Query 5-Language (`EN, HI, ZH, FR, RU`) `150`-Tool Router Benchmark (`VERIFIED`):**
   - `0B` Unicode BM25 Top-1 = **`38.33%`** (`45.0%` Top-3).
   - Lexical-only `DualChannelToolNCM` Top-1 = **`51.67%`** (`16` vs `8` McNemar wins, `p = 0.0758 >= 0.05` $\to$ **honestly NOT promoted**, `promote_ncm_over_0b = False`).
   - With `minishlab/potion-multilingual-128M` (`MIT`, SHA-256 `14b5eb39…`): **`DualChannelToolNCM` Top-1 = `91.67%` (`55/60`), Top-3 = `96.67%` (`58/60`)**, `33` wins vs `1` loss (**exact paired McNemar $p < 10^{-8}$**, 5-seed Ridge LOO shuffled spike **`2.009×`** $\to$ **`promote_ncm_over_0b = True`**).
4. **Sense 5 (`Judge`) Live `clover-35b-a3b` `HG4` Coordinator Brain (`VERIFIED`):**
   - Preserved pure-alpha BPE-clean Symbol Tape handles (`⟦lit:<alpha8>:0⟧`, `⟦lit:<alpha8>:1⟧`), invoked `exact_bigint_math_0b` on two 18-digit integers (`123456789012345678 + 876543210987654321`), passed `verify_verbatim_quotes_and_numbers` + `oracle_fn` (`"The exact sum is 999999999999999999."` in `2` cycles), synthesized `12.88 s` of live `Kokoro-82M` speech, and transcribed back `"The exact sum is 999, quadrillion 999, trillion 999, billion 999, million 999, thousand 999."`.
   - Note on speed: DDR5 CPU decode on `35B` ran at `3.57 tok/s`; moving the exact same `HG4` Brain + `PaddleOCR-VL-1.6` (`0.9B`) + `Parakeet-TDT-0.6B-v3` onto **one `1× RTX 4090 (24 GB)`** (`~100 GB` disk) lifts Coordinator Brain decode to **`~155 tok/s` (`43×` faster)** and enables live `Qwen/Qwen3.5-27B` native-vision `HG4` conversion.

---

## 5. Single-24GB-GPU Co-Resident 5-Sense Verification on `1× RTX 4090` (`benchmarks/clover_1xrtx4090_5sense_coresident.json` & `benchmarks/qwen35_27b_hg4_conversion_summary.json`)

Verified live on a single consumer **`1× NVIDIA GeForce RTX 4090 (24,564 MiB)`**:

1. **All 5 Senses Co-Resident Inside One `24 GB` Card (`fits_single_24gb_gpu_coresident: true`, `26.36 s` full suite):**
   - `Qwen3.6-35B-A3B-HG4` (`35B` Coordinator Brain: `21,188 MiB` VRAM, **`110.5 tok/s` end-to-end HTTP** vs `3.57 tok/s` DDR5 CPU = **`31×` end-to-end speedup**) + **`PaddleOCR-VL-1.6`** (`0.9B` `Apache-2.0` Vision/Table OCR: `+2,424 MiB` $\to$ `23,612 MiB` co-resident, `23,874 MiB / 24,564 MiB` peak after full 5-sense run) + **`Parakeet-TDT-0.6B-v3`** (`CC-BY-4.0`, **`264.8 ms` for `9.07 s` speech = `34.2×` RTF**) + **`Kokoro-82M`** (`Apache-2.0`) + **`minishlab/potion-multilingual-128M`** (`MIT`, **`91.67%` Top-1 / `96.67%` Top-3** across 60 EN/HI/ZH/FR/RU queries, McNemar $p < 10^{-8}$).
   - **Mixed 2-Page Hospital Procurement Audit (`VERIFIED` in `3.65 s`, `2` cycles):**
     - Page 0 (`pypdf_0b`, `0` neural tokens) + Page 1 (`PaddleOCR-VL-1.6` GPU OCR in `2.24 s`, character-perfect extraction of `ST MARY'S HOSPITAL - BRISTOL`, `Invoice #7420`, `12 million pounds` + `6 million pounds` = `18 million pounds`).
     - Spoken audit instruction transcribed by `Parakeet-TDT-0.6B-v3` $\to$ `35B-A3B-HG4` called `exact_bigint_math_0b` $\to$ passed `verify_verbatim_quotes_and_numbers` $\to$ `Kokoro-82M` spoke clean Markdown-stripped `23.21 s` reply $\to$ `Parakeet-TDT-0.6B-v3` verified spoken transcript: *"The exact sum of 12 million and 6 million is 18 million. Audit verification for invoice number 7420… The invoice is mathematically consistent."*
2. **Live `Qwen/Qwen3.5-27B` Native-Vision `HG4-16R-OP` Conversion & Parity Verification:**
   - Converted all `617` quantized tensors + `582` passthrough vision/SSM/norm tensors on `1× RTX 4090`: **`51.75 GiB` (`52,988.88 MiB`) BF16 $\to$ `13.37 GiB` (`13,692.10 MiB`) `HG4-16R-OP` (`3.87×` smaller)**, leaving **`>10.6 GiB` free VRAM** on a single `24 GB` GPU!
   - Verified parity against `BF16`: **`HG Cosine = 0.995959` (`+20.92 dB` SQNR)** vs. Naive INT4 `0.993020` (`+18.50 dB` SQNR, **`+2.42 dB` advantage**; `embed_tokens` outlier Top-1 `81.25%` vs `62.50%`).

---

## 6. Piece 8: Any-Machine 5-Sense Web Studio UI & Any-SSH-Host Provisioner (`host_provisioner.py`, `web_studio_server.py`, `web_studio_ui.html`)

Built so **any laptop/desktop** runs a lightweight `0B` local Web UI (`python -m system --port 8765`) while connecting **any remote SSH host** (CPU-only or any single/multi-GPU box) as its compute backend:

1. **Injection-Safe SSH Target Parser & Hardware-Adaptive Topology Planner (`host_provisioner.py`):**
   - `parse_ssh_target_0b` parses `ssh -p PORT user@host [-i key]` or `~/.ssh/config` aliases (`ssh k3`), rejecting `-oProxyCommand`, `-F`, `-J`, leading-dash hostnames, shell metacharacters, and remote commands; omits `-p` when no explicit port was given so SSH config `Port` directives apply.
   - `plan_optimal_topology_0b` inspects live GPU count, per-GPU VRAM, vendor (`NVIDIA` / `AMD ROCm` / `CPU`), RAM, and disk, then assigns every GPU a concrete non-idle role across **7 tiers**:
     - `Tier 0` (`CPU-only`, $\ge 24\text{ GiB}$ RAM): `Qwen3.6-35B-A3B-HG4` CPU + `Moonshine-Base` + `Kokoro-82M` + `PP-OCRv4`.
     - `Tier 1` (`8–15 GB` GPU): `Qwen3.5-9B-HG4` (`~5.1 GiB`) + compact 5-sense stack.
     - `Tier 2` (`1× 16–22 GB` GPU): `Qwen3.5-27B-HG4` (`13.37 GiB` native vision) + `Parakeet` + `Kokoro` + `Potion-128M`.
     - `Tier 3` (`1× 24–36 GB` GPU): `Qwen3.6-35B-A3B-HG4` + co-resident `PaddleOCR-VL-1.6` + `Parakeet-TDT-0.6B` + `Kokoro-82M` (`23.3 GiB / 24 GiB`).
     - `Tier 4` (`1× 48–192 GB` GPU): `Qwen3.6-35B-A3B-HG4` (`128K` KV) + co-resident `Qwen3.5-27B-HG4` Vision + full audio/OCR.
     - `Tier 5` (`2–3 GPUs`, $\ge 40\text{ GB}$ total): **Zero-Contention Full-Duplex Split** (`GPU 0` dedicated `35B` Brain; `GPU 1` dedicated `27B` Vision + `PaddleOCR-VL-1.6` + `Parakeet` + `Kokoro`).
     - `Tier 6/7` (`4–8+ GPUs`): **Full Specialist Constellation** (`35B` Brain + `27B` Vision + `Goedel-Prover-V2-32B` + Duplex Audio, plus `Nemotron-3-Super-120B-HG4` or `Clover-2.8T` on `8+` GPUs).
2. **2-Stage Responsive Web Studio & Stateful Exact-Call `STOP_AND_ASK` Continuation (`web_studio_server.py`, `web_studio_ui.html`, `coordinator_brain.py`):**
   - Loopback-bound `ThreadingHTTPServer` protected by per-boot `X-Clover-Token` CSRF + `Origin` verification, serialized `_provision_lock`, thread-local `_ActiveTapeProxy`, and thread-safe SQLite `SystemMetricsLedger`.
   - Bijective zero-digit base-26 Symbol Tape handles (`⟦lit:<8alpha>:<base26>⟧`) + initial-call `goal_bigint_handles` check eliminate BPE digit-slot confusion on live `35B` models.
   - Exact-call scoped `STOP_AND_ASK` checkpoints (`stage="gate_a"` vs `"choke_point"`) preserve prior `tool_outputs` and `pending_cycle_errors` without re-executing earlier mutating calls or auto-approving unseen destructive tools (`33/33` tests green under `python -W error`, `Claude Opus 5.5` **`READY TO COMMIT`**).

