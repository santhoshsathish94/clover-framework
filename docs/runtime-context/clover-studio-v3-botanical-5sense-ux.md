# Clover Studio v3 — Botanical Theme, Opinionated Hardware Tiers & Wise 5-Sense UX

- **Branch:** `feat/clover-ai-system` (no PRs to `main`)
- **Design System Source:** `https://cloverframework.com/botanical-design-system.css` (`v6.0.0`) + `https://cloverframework.com/ai-system/`
- **Agent UX Inspiration:** Google Antigravity 2.0 (Agent Manager + Artifact Stage + Inline Artifact Actions), Claude Code (compact monospace tool/latency trace, `/` slash command palette, inline write-confirm cards), Open WebUI / Canvas (turn edit/retry, multi-file paste/drop, Laptop/Phone zero-VRAM browser access).

---

## 1. Authentic `cloverframework.com` Botanical Design Tokens

| Token | Value | Role |
|---|---|---|
| `--bg` | `#faf8f2` | Sunlit parchment canvas (+ subtle radial moss & amber glow) |
| `--surface` | `#fffefb` | Elevated card paper surface |
| `--soft` / `--soft-2` | `#f2eee4` / `#e7e1d3` | Soft & deep moss linen surfaces |
| `--ink` / `--ink-2` | `#132018` / `#2d3e34` | Forest bark primary & pine needle secondary ink |
| `--muted` / `--subtle` | `#596a5f` / `#7c8c81` | Lichen muted & weathered subtle ink |
| `--line` / `--line-2` | `#dfd8c8` / `#c9c0ad` | Pressed-stem organic hairlines |
| `--accent` / `--accent-hover` | `#1b5e46` / `#124331` | Living Clover Leaf primary & hover accent |
| `--accent-soft` / `--accent-line` | `#e3efe8` / `#8bb7a4` | Clover soft wash & border accent |
| `--warn` / `--warn-soft` / `--warn-line` | `#7d5312` / `#fbf3e2` / `#dfc48d` | Amber sunlight warning / `STOP_AND_ASK` |
| `--serif` / `--font` / `--mono` | `Iowan Old Style / Palatino` · `Inter` · `JetBrains Mono` | Editorial headings · UI body · Monospace tool traces |
| **5-Leaf Botanical Mark** | `#clover-leaf` (`0°, 72°, 144°, 216°, 288°`) + `#clover-vein` | Interactive 5-Sense live indicator (`See · Hear · Speak · Act · Judge`) |

---

## 2. Opinionated 3-Tier Hardware Recommendation Hierarchy

1. **★ Primary Recommended Setup (Best for 95% of Solo Users — Complete 5-Sense Clover AI System):**
   - **Hardware:** **`1× 24 GB GPU` (`RTX 4090` / `RTX 3090` / `L4`, `~$0.28–$0.39/hr`)** — or **`2× 24 GB GPUs` (`48 GB`)** for zero stream contention during simultaneous live camera + voice.
   - **What runs:** `Qwen3.6-35B-A3B-HG4` (`110–155 tok/s`) + `Qwen3.5-27B-HG4` Vision (`13.4 GiB`) + `PaddleOCR-VL-1.6` (`0.9B` table/scan OCR) + `Parakeet-TDT-0.6B` (`34×` RTF voice) + `Kokoro-82M` speech + `Model2Vec` 5-language router + all `0B` deterministic libraries.
   - **Why primary:** Delivers `100%` of Clover's 5-sense capabilities at `~1/10th` the cost of datacenter nodes.
2. **⚡ Multi-GPU Parallelism & Scale-Out (`4×` to `8×+ GPUs` — Only When You Need Concurrency or `120B–2.8T`):**
   - **Hardware:** `4×/8× RTX 4090`, `A100`, `H100`, `H200`, `B200`, `MI300X`.
   - **What you gain:** Parallel sub-agents without queueing, `32–256+` concurrent clubbed streams (`1,226–10,288 tok/s`), always-hot `Goedel-Prover-V2-32B`, and 4-GPU `Nemotron-120B-HG4` (`68.5 tok/s`) / 8-GPU `2.8T` escalation.
   - **Explicit guidance:** Not needed for single-user interactive speed — `1×` or `2× 24 GB` already saturates single-stream responsiveness.
3. **💻📱 Minimal Local Setup (Laptop & Phone — Zero Cloud Cost, Explicit Missing-Capability Matrix):**
   - **Hardware:** Laptop (`16+ GB RAM` CPU-only or `8–12 GB` GPU) or Phone/Tablet browser (`0 GB` local weights).
   - **✓ What you get:** `<15 ms` deterministic `0B` math, rational linear solver, CSP scheduler, conformal forecaster, AST inspector, `0B` digital PDF/DOM extraction, `0B` camera tile-diff, `/` direct commands, and compact `2B–9B HG4` on 8–12 GB laptop GPUs.
   - **✕ What you DO NOT get (shown clearly before choosing):**
     - ✕ No `35B`/`27B` frontier reasoning speed (`~3.5 tok/s` on CPU vs `110–155 tok/s` on `1× 4090`; unavailable offline on phones).
     - ✕ No `PaddleOCR-VL-1.6` dense table/handwriting GPU OCR on scanned PDFs & camera photos.
     - ✕ No `34×` RTF instant voice transcription (`Parakeet-0.6B`) or `Kokoro-82M` neural voice synthesis without a host.
     - ✕ No `128K` long-context KV cache or parallel multi-agent clubbing.

---

## 3. Wise Per-Sense Interaction Design (`0B` First, Converter Second, Brain Only Where Needed)

1. **`See` (PDFs, Images, Camera, Screen):**
   - Born-digital PDFs stay `100%` in `0B` (`0` GPU tokens) with click-to-quote snippets; only scanned/mojibake pages route to warm `PaddleOCR-VL-1.6`.
   - Images show interactive `⟦box:k⟧` overlays (hover chip $\leftrightarrow$ highlight region) + drag-to-crop focused sub-queries.
   - Live Camera & Screen Share run `0B` `16×16` Foveated Tile-Diff locally + **Auto-Capture on Scene Stability** (`0.6s` low-motion lock) so blurry frames and idle frames never waste GPU compute.
2. **`Hear` (Live Mic & `.wav` Audio Files):**
   - `16 kHz` `AudioWorklet` with live RMS level bar + `Dictate to Edit` vs `Dictate & Send` mode.
   - Direct `.wav` audio attachment runs `0B` RAPT `F0` pitch/dBFS/pause telemetry + warm `Parakeet` ASR and renders an OpenUI Audio Telemetry surface.
3. **`Speak` (Natural Voice Output):**
   - Voice-vs-Visual Split: speaks concise verified `spoken_summary` (`<= 240` chars, zero Markdown/tables/handles), displays spoken summary preview + playback speed (`1.0×` / `1.2×`), and halts in `<60 ms` on Barge-In.
4. **`Act` (Deterministic `0B` Libraries + OpenUI Surfaces):**
   - Works both via Coordinator Brain tool calls AND via `<15 ms` **Direct `0B` Slash Commands** (`/math`, `/forecast`, `/linear`, `/schedule`, `/ast`) so even offline Laptop/Phone users get instant exact proofs & OpenUI charts.
5. **`Judge` (5-Gate Spine, Multi-Turn Memory & Human Accountability):**
   - Live 5-Leaf Clover header indicator, Claude-Code-style collapsible monospace trace (`ms` & `tok/s`), stateful multi-turn memory + media vault, turn `Edit & Retry`, and keyboard-driven `STOP_AND_ASK` cards.

---

## 4. Execution Log
- [x] Context file & sequential SQLite todo plan initialized (`v3-1` .. `v3-6`).
- [x] Opinionated 3-tier hardware recommender (`★ Primary Recommended 1x/2x 24 GB`, `⚡ 4x–8x+ Parallelism`, `💻📱 Minimal Local Laptop/Phone` + explicit `What you do NOT get` checklist) added to `host_provisioner.py` & Setup Dialog.
- [x] Direct `<15 ms` `0B` slash commands (`/math`, `/forecast`, `/pi`, `/ast`) + `.wav` audio file sense (`0B` RAPT `F0` prosody + warm ASR + OpenUI Audio card) + `senses_used` tracking added to `web_studio_server.py`.
- [x] Authentic `cloverframework.com` Botanical Design System (`botanical-design-system.css` v6.0.0) + Antigravity/Claude-Code workspace UX + wise 5-sense interactions (`Quote Passage`, `Hover Box Highlight`, `Auto-Capture When Steady`, `Mic RMS dB + Auto-Send Voice`, `Speak Speed + Voice-vs-Visual Split`, `renderSafeMarkdownDOM`) built in `web_studio_ui.html`.
- [x] Verified live end-to-end in Playwright against `1× RTX 4090` (`89.92.37.93:11966`) across desktop (`1440×900`) and mobile (`390×844`) with `0px` horizontal overflow.
- [x] Reviewed & signed off **`READY TO COMMIT`** by `Claude Opus 5.5` (`39/39` tests passing under `python -W error`).
- [ ] **Queued Next (`const-3b-symbol-first-icon-ui`, after `4× RTX 4090` setup & public benchmarks):** Replace wordy button labels with universally recognized, high-visibility symbols/SVG icons (`+` for attach, crisp mic, camera, `/` slash, speaker, upward send arrow) sized and contrasted clearly for effortless visual scanning.


