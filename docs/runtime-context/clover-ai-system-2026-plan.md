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
