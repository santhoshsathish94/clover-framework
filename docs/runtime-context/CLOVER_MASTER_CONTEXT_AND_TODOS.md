# Clover AI System v4 — Master Context, Architecture & Todo Resume Ledger

> **Context-Reset Recovery Protocol (`AGENTS.md`):**
> If your context window is ever reset or compacted, read **`AGENTS.md`** first, then read **this file** and **`docs/runtime-context/clover-v4-frontier-models-plan.md`** BEFORE touching any code or server. Summarize:
> 1. **Active Goal & User Direction**
> 2. **What Is Already Verified & Live (Do Not Regress!)**
> 3. **What Is Currently In Progress / Pending**
> Then sync your session `todos` table and execute in short `Context -> Direction -> Execution -> Outcome -> Growth` cycles, validating in real Chromium (`k3`) and mobile (`Wireless ADB` / mobile viewport) before declaring anything done.

---

## 1. Live Production Constellation (`https://cloverframework.com/` & `https://api.cloverframework.com/`)

- **Public Marketing & Docs Site:** `https://cloverframework.com/` (`site/`, GitHub Pages from `main`, floating bottom-right official `robo-clover.png` chatbot widget at `z-index: 9999`, zero `Try Clover` header clutter).
- **HTTPS Relay Gateway (`k3`):** `clover-studio-live.service` (`127.0.0.1:8765` behind Caddy `:443`, `ScryptPasswordGate` per-tester isolated workspaces & conversations, persisted `.csrf_token`, SSH tunnels to France 4× RTX 3090 host).
- **Primary 4× RTX 3090 GPU Host (`root@80.15.7.37:51109`):**
  - **`GPU 0` (`:8791`, `22.3 GiB`) & `GPU 1` (`:8792`, `22.2 GiB`):** `Qwen4-35B-A3B-HG4-16R-OP` (`clover_hg_serve.py`), `0.32 ms` GPU-resident System+Tools prefix snapshot (`hg_engine_gpu_save_prefix` / `hg_engine_gpu_restore_prefix`), **ZERO user-prompt caching**, `8`-split Flash-Decoding + CUDA Graphs active `0..32K` (`47–65 tok/s` solo stream; `224–247 tok/s` 8-slot clubbed swarm).
  - **`GPU 2` (`:8794`, `21.4 GiB`):** Pre-warmed co-resident `FLUX.2-klein-4B-HG8` (image gen `~2.9s`) + `ACE-Step-1.5-HG8/HG4` (singing/music gen) + `Qwen/Qwen2.5-VL-3B-Instruct` (`Apache-2.0` live webcam/screen/image vision `~1.1s`).
  - **`GPU 3` (`:8794`, `16.3 GiB`):** Pre-warmed full-GPU-resident `Wan 2.2 TI2V-5B-HG8/HG4` (`832×480` H.264 `+faststart` video gen) + CPU `0 B`-VRAM `Kokoro-82M` neural TTS + `Parakeet/Moonshine` ASR.
  - **Host Studio Server (`:8795`):** `python -u -m system --host 127.0.0.1 --port 8795 --no-browser --host-native`.

---

## 2. Non-Negotiable Human Boundaries & Design Principles

1. **Simplicity Gives Clarity; Complexity Gives Noise:** Every UI surface, link, OpenUI card, and parallel wave must produce a clear, tangible user outcome — never decorative clutter.
2. **Caching Boundary:** System prompt + fixed Core Toolbelt KV/GDN prefix **IS** snapshot-cached in GPU VRAM (`0.32 ms` restore). **User prompts / user conversation history are NEVER cached across requests.**
3. **Brand Mascot:** Always use Clover's official `robo-clover.png` / `robo_clover.png` mascot, never generic robot emojis.
4. **Default Execution Mode:** Default Studio to `Auto` (`Allow-All`) mode so model capability isn't held back by repetitive confirmation gates (only `workspace_register_tool` forces `STOP_AND_ASK`).
5. **Structured Telemetry Always Captured (`tester_telemetry.jsonl`):** Every turn records `decode_tok_s`, `model_ms`, `tool_ms`, `wall_ms`, `cycles`, `parallel_instances`, `gpu_workers_used`, `tools_invoked`, `tools_exposed_unused`, and `components_used`.
6. **Grounded Actionable Answers:** Information without verifiable links is useless. Every web/place/research turn must surface clickable, non-hallucinated source links (`http:`/`https:` allowlist), `📍 Google Maps` links for physical places, and purposeful interactive OpenUI / Place cards when structured data exists.

---

## 3. Verified Completed Milestones (Must Never Regress!)

- [x] **PR #25 (`c1059a97`):** `0.32 ms` System+Tools GPU snapshot (`0` user-prompt caching), `QSA` `32K` threshold + CUDA Graphs (`18.8 -> 47–65 tok/s` solo, `"Hi"` `5.0s -> 0.41s`), 4-GPU prewarm on boot.
- [x] **PR #26 (`f28ec890`):** Live webcam & screen-share vision (`Qwen2.5-VL-3B`), HTTP `206` binary `/api/workspace/media` audio/video streaming, Live-Voice generated song playback, `0B` Media Outcome Gate.
- [x] **PR #27 (`30820039`):** Fixed bottom-right `z-index: 9999` Robo Clover chatbot widget across all 8 `site/` pages (`390px..1440px`).
- [x] **PR #28 (`96270b7e`):** Deterministic turn timers (`0` orphaned running timers on Live Voice barge-in), zero-flicker separated `textSlot + mediaSlot + openuiSlot` (`mediaAdded: 1, mediaRemoved: 0`), suppressed premature Cycle 1 `"video is ready"` drafts, and 3-Mode Sequential vs Parallel engine (`Mode 1` `<45s` fresh screen reuse `4.32s`, `Mode 2` parallel search/excerpt wave `22.14s`, `Mode 3` 2-GPU balanced subagent wave `parallel_instances: 2, gpu_workers_used: [0, 1]`).
- [x] **Mobile Live Conversation Fix (In Current Branch — Verified via Wireless ADB on Samsung S23 `SM_S911B`):**
  - Disabled browser `SpeechRecognition` on Android/iOS (`IS_MOBILE_LIVE_AUDIO`) so OS `SpeechRecognizer` never steals `AudioRecord` focus from `getUserMedia` (`nonZeroFrames: 0/221 -> 155/157`).
  - Synchronous `AudioContext` creation + `resume()` inside user tap, `node -> silentSink(0) -> ctx.destination`, `downsampleFloat32To16k`, unlocked WebAudio `createBufferSource -> ttsGain` TTS playback, `turnSeq` barge-in race guard, and self-contained `pcm16_b64` fallback on `live_audio_commit`.

---

## 4. Active Cycle Backlog & Mandatory Regression Gate

### Verified & Shipped in Current Cycle (`PR #29` — Grounded Links, OpenUI Place Deck, UX Ergonomics & Mobile Live Conversation)
- [x] `ux-1-context-and-opus-debate`: Audited missing web citations, Markdown link/table/code gaps, OpenUI auto-cards, and Gate B URL traps with Claude Opus 5.5.
- [x] `ux-2-master-context-and-todo-ledger`: Created this persistent Master Context & Todo Resume Ledger.
- [x] `ux-3-grounded-links-sources-and-openui`:
  - Stripped URL & `{{maps:...}}` spans before numeric checks in `symbol_tape.py:verify_verbatim_quotes_and_numbers` AND sanitized Markdown URLs against normalized `web_search_live`/`web_fetch_live` URLs (`0` hallucinated URLs).
  - Fixed `DDGS()` v9 initialization + `region="wt-wt"` in `agent_workspace.py` (`Zomato`, `EazyDiner`, `Justdial`, `Swiggy` organic hits instead of fallback news RSS).
  - Populated `result["citations"]` with deduplicated web sources (`url`, `title`, `domain`, `snippet`), expanded `{{maps:Name, Locality}}` to verified Google Maps search links, and synthesized zero-latency `places_deck` OpenUI Explorer cards for place/restaurant/local queries.
- [x] `ux-4-modern-chat-interaction-ergonomics`:
  - Upgraded `appendInlineMarkdown` & `renderSafeMarkdownDOM`: clickable `http:`/`https:` links (`↗`), `📍 Maps` pills, `[n]` citation chips, `<ol>` numbered lists, Markdown tables (`| a | b |`), and per-code-block `Copy` header.
  - Rendered horizontal `🌐 Sources` card strip, interactive OpenUI Place Explorer cards (`📍 Directions` + `🌐 Source ↗` + category filter chips), `34px+` touch-friendly `Listen` / `Copy (with sources)` / `↻ Retry` bar, `1`-tap contextual follow-up chips, and smart scroll-lock (`↓ Jump to latest` pill).
- [x] `ux-5-full-k3-and-phone-regression` & `live-conv-3-full-regression-suite`:
  - Verified on real Samsung S23 (`SM_S911B` Wireless ADB: `nonZeroFrames: 0/221 -> 155/157`) + `k3` Chromium Desktop (`1440×900`) & Android Mobile (`360×691`):
    - `"Hi"` `0.65s` HTTPS (`0.28s` GPU, `51.6–54.0 tok/s`), `0` clutter.
    - `"Find me the best restaurants to eat in Kolathur, Chennai."` -> `8` EazyDiner/Justdial/Zomato source cards, `4` OpenUI Place Explorer cards (`Saravana Bhavan`, `Buhari Hotel`, `Ponnusamy Pillai's Idli`, `Anjappar Chettinad Accacia`) with `📍 Directions` Google Maps links, `5` inline links/Maps pills, and `3` 1-tap follow-ups.
    - Android Mobile Live Conversation (`360×691`): single-row composer (`liveBtnY == sendBtnY == 624`), `srStarted: 0`, spoken `"Hello Clover, what is 6 times 7?"` -> `"6 times 7 is 42."` via unlocked WebAudio `BufferSource` in `6.17s`, `0` console errors.

### Verified & Shipped in v4.1 (`PR #30` — Embodied Clover Constitution, Rear/Front Camera Flip, Minimizable Voice Pill & 6 Real-Conversation UX Upgrades)
- [x] `sys-8-clover-embodied-identity`: Added static `system/constitution.py` (`CLOVER_SYSTEM_CONSTITUTION_V1`, cached in GPU VRAM via `0.32 ms` prefix snapshot) + dynamic runtime `system/proprioception.py` (`LiveProprioceptionState` + `check_embodied_self_consistency_0b` with honest tool-failure & refusal qualifiers).
- [x] `cam-7-live-rear-front-camera-flip`: Mobile camera defaults to rear `environment` lens (`mirror: none`) with 1-tap `#btn-live-flip-cam` / `#btn-live-pip-flip` / `#btn-live-mini-flip` switching cleanly to front `user` lens (`mirror: scaleX(-1)`), race-guarded via `camStartGen` & `getSettings().facingMode`.
- [x] `ux-c1-stop-button-and-gpu-cancel`: `#btn-send` morphs into `⏹ Stop` (`is-stop-mode`) while running with end-to-end `cancel_event` + SSE stream abort + pre-cancel tombstones (`JobRegistry._precancelled`).
- [x] `ux-c2-minimizable-live-voice-pill`: `#btn-live-minimize` (`▾ Chat`) collapses `#live-voice-overlay` into floating `#live-voice-mini-pill` so users browse chat, click links, and open Google Maps while talking hands-free.
- [x] `ux-c3-mobile-snap-and-dictation`: Added 1-tap `#file-cam-snap` (`capture="environment"`) on mobile `#btn-open-cam` + Android `IS_MOBILE_LIVE_AUDIO` / `16 kHz` downsampling fix on `#btn-mic` (`toggleDictation`).
- [x] `ux-c4-c5-error-recovery-and-ime`: Non-destructive prompt restoration + `↻ Retry` on failed turns, Tamil/Hindi/CJK IME `isComposing`/`229` guard, and mobile `Return` = newline.
- [x] `ux-c6-drawer-search-and-rename`: Instant `#inp-conv-search` filter + inline `✎` conversation rename (`/api/conversations/rename`, ghost-creation guarded).
- [x] `ver-all-8-k3-and-mobile-regression`: Verified across **all 3 real surfaces**:
  1) **Real Samsung S23 (`SM_S911B`) Wireless ADB:** `micFrames: 253, micNonZero: 252`, `camera 2, facing back` (`720×1280`, `environment`, `mirror: none`) $\leftrightarrow$ `camera 1, facing front` (`720×1280`, `user`, `mirror: scaleX(-1)`), `miniPillWorked: true`.
  2) **VS Code Integrated Browser (Windows Laptop):** `sawStopButtonMorph: true`, embodied reply at `55.8 tok/s` (`1.46s`).
  3) **`k3` Chromium (Desktop `1440×900` + Android Mobile `360×691`):** All 8 items passed with `0` console errors.

### Verified & Shipped in v4.2–v4.6 (`PR #31` — GPS/Weather, Dual-GPU `75%/85%` Compaction, Standalone GitHub Memory Repo, Living `SKILL.md`, Social Ledger, Peer API & Headed `Xvfb` Integrated Browser)
- [x] `v42-gps-localtime-weather-share-attach`:
  - Opt-in RAM-only GPS (`#btn-location-pill` in `#conv-drawer`, `Permissions-Policy: geolocation=(self)`, zero coordinate disk writes), local timezone/clock (`format_user_local_time`), `180 ms` Open-Meteo Forecast + AQI (`weather_forecast_live`), native `Share` (`navigator.share`), and UTF-8 `.txt/.md/.csv/.json/.py` + `.gif` attachments.
- [x] `v43-dual-gpu-compaction-and-clean-ui`:
  - Dual-GPU role affinity (`GPU 0` Conversational Primary, `GPU 1` Worker & Background Consolidation with elastic spillover) + token-counted `75%` async / `85%` sync `checkpoint_NNN.md` compaction (`context_compactor.py`).
  - Moved `Memory & Context`, `GPS Location`, and `AI Peers` into `#conv-drawer` (`PERSONAL CONTEXT`), and stripped redundant symbols from word buttons (`Auto`/`Ask`, `Live`, `Listen`, `Copy`, `Share`, `Retry`).
- [x] `v44-standalone-github-memory-social-peer`:
  - Standalone private GitHub repo `https://github.com/santhoshsathish94/clover-memory.git` (`/root/.clover-memory-repo` on `80.15.7.37`, `0600` `/root/.clover_secrets/memory_git_askpass`, `MemoryGitRepoSyncer`) storing 3-tier `INDEX.md`, `topics/*.md`, `episodes/*.md`, `skills/<slug>/SKILL.md`, `relationships/<actor>.md`, and `SOCIAL_PLAYBOOK.md` (with `.fts-cache/` SQLite FTS5 gitignored).
  - Evidence-cited `SocialSkillLedger` (`candidate -> active` across 2+ conversations; proven live `54.3 tok/s`, `187` words calibrated vs `506` words control) + authenticated `POST /api/peer/chat` (`PeerTokenRegistry`, `PEER_TOOL_ALLOWLIST`, `mode=ask`).
  - Comma-formatted bigint `Gate B` hardening (`symbol_tape.py`) ensuring exact 26-digit `25! = 15511210043330985984000000` fidelity.
- [x] `v45-v46-living-skills-and-integrated-browser`:
  - Claude & `CLI-Anything` compatible `skills/<slug>/SKILL.md` tier (`8`-rule promotion gate + `2`-failure quarantine + `memory_recall`).
  - Upgraded `integrated_browser.py` to two-tier SSRF routing (allowing `data:`, `blob:`, `about:blank`, `about:srcdoc` on subresources with single-flight TTL DNS caching while blocking `file:`, `javascript:`, loopback/RFC1918/metadata/NAT64/mapped-IPv6), real headed Chromium on private `-displayfd -nolisten tcp` `Xvfb` (`ignore_default_args=["--enable-automation"]`, `--disable-blink-features=AutomationControlled`), multi-frame masked DOM snapshots, adaptive live viewport refresh, promoted `browser_navigate` / `browser_read_page` / `browser_click` / `browser_type` into the 28-tool `BRAIN_FIRST_CORE_TOOL_NAMES`, added origin-only `browser=...` to `LiveProprioceptionState`, and wired 4-branch `sense_look_screen` visual inspection (`Qwen2.5-VL-3B`) over the shared Integrated Browser.

### Verified & Shipped in v4.7–v4.10 (`PR #32`, `PR #33`, `PR #34`, `PR #35`)
- [x] **PR #32 (`c3c44d74`):** Multi-filename human test-Direction & compound `python3 app.py && pytest` recognition in `clover_cycle_engine.py`, plus Clover's verbatim self-authored `GROWTH_JOURNAL.md` (`ff1c368` in `santhoshsathish94/clover-memory`).
- [x] **PR #33 (`5c285efa`):** Default autonomous Integrated Browser (`shared_with_agent=True`, `all_domains=True`), auto-opening `#panel-browser` on `TOOL_CALL_DONE`, and persistent `#browser-kbd-proxy` + `updateBrowserFrameInPlace` textbox typing fix.
- [x] **PR #34 (`ee865eea`):**
  - 3-Tier Screen-Share `Pass Control` (`ScreenControlLeaseManager`, MV3 `clover-browser-bridge` extension, zero-dep `clover_desktop_control.py` with owner-routed tokens, `screen_act` Core Tool).
  - `NatureLM-audio-HG4` (`8B` + `128` folded LoRAs packed `16.1 -> 5.31 GiB` on GPU 3) + `Qwen2.5-Omni-3B-Thinker-HG4` (`3.87 GiB` on GPU 2) + `mms-tts-tam` Tamil/Tanglish TTS + `qwen4_hg4_cache_feed_mixed_embeds` C hooks + `latent_audio_projector.py` scaffold.
  - `1080px` Reality-First Vision (`16×16` tile-diff saccadic gate, `0` static FPS spam) + Goal-First Cross-Dimensional Motor Equivalence (`obstacle` vs `boundary`) + `v1 -> v2` living `SKILL.md` evolution (`memory_evolve`).
- [x] **PR #35 (`9134bd6a`):**
  - **`cloverd` (`src/cloverd/`):** `43 KB` Zero-Python C11 + inline `sm_86` `PTX` + `AVX2/512` daemon with `64 KB` `cudaHostAllocMapped` zero-copy ring and `CLTS/1` binary wire (`4.20 B/tok`, `168,190 tok/s` wire ceiling on `80.15.7.37`).
  - **4-Part GPU-Server Body Self-Awareness (`system/body_awareness.py`):** Continuous `2.0s` `/dev/shm/clover-body/state.json` sampler (`available | running | required | changes`) + `body_inspect` Core Tool + ~47-token user-turn pulse (`0%` `messages[0]` KV cache miss) across `128` EPYC threads, `238 GiB` free RAM, `100 GiB` `/dev/shm`, and `4× RTX 3090`.
  - **RAM-Resident Long-Term Memory (`/dev/shm/clover-memory`):** Sub-`0.1 ms` RAM recall & skill evolution backed by unfiltered NVMe crash-journaling, `2s` debounced Git sync, and `SIGTERM` preemption flush.
  - **2-Mode Live Hearing (`system/speaker_voice_lock.py`):** Pure-word `[ My Voice | All Sounds ]` + `Reset Voice` toggle (`~4.1 ms` foreground vocal gate + language-independent English/Tamil/whisper speaker voiceprint lock vs unfiltered `NatureLM-HG4` + `Omni-HG4` world/animal audio).

---

## 5. Active Work In Progress (`feat/group-rooms-and-qwen4-gpu-mtp-speed`) & Next Mandatory Tracks

### Verified & Shipped in v4.11 (`PR #36` — `105 tok/s` Lossless Qwen4 `2B` `MTP` + GPU Top-P, Unified Group Server Rooms, Stage 1 `Omni Talker` Internal-State Speech & Human-Brain `ai-system` Site)
- [x] **`qwen4-gpu-sampling-and-mtp`:**
  - Fixed the `2×` `temperature > 0` slowdown (`33.28 -> 62.83 tok/s`) via 2-stage CUDA-Graph-invariant On-GPU Top-64+Top-P sampling (`hg_cuda_accel.cu`), and wired lossless `Qwen4` `2B` `MTP` (`mtp_layer_00.hg4` + `mtp_experts_00.hg4`, `8 µs` D2D post-`t=0` rollback) reaching **`104.96 tok/s` bit-exact** on `RTX 3090` (`75.04 tok/s` even on 5-token greetings!).
- [x] **`group-server-rooms-invites` + HTTP/1.1 Keep-Alive Isolation Fix:**
  - Built `GroupRoomRegistry` (`system/group_rooms.py`): every GPU server is an isolated Group Room (`grp_...`) with `/g/<group_id>#<cap_secret>` 1-tap phone invite links, 8-char join codes, per-member names & separate `My Voice` voiceprints, atomic invite rotation on `revoke_member`, `Cache-Control: no-store` + `/api/csrf` recovery, `start_host.sh --tunnel=cloudflared`, and `parse_request()` per-request state reset on HTTP/1.1 keep-alive sockets.
- [x] **`voice-stage1-omni-talker-states` & `thalamic_bus.py`:**
  - Removed the 1s `_partial_asr` (`LIVE_PARTIAL_ASR`) Whisper transcription loop in `append_live_audio_chunk_async`, mounted `Qwen2_5OmniForConditionalGeneration` (`Thinker-HG4 -> h_t -> Talker -> Token2Wav`, `6.02 GiB` on GPU 3) generating `24 kHz` speech directly from internal hidden states `h_t` (`speech_from_internal_states: true`), and landed `system/thalamic_bus.py` (`ThalamicStatePacket`, Procrustes/Ridge calibrator, and 6-point `Gate L`).
- [x] **`rewrite-ai-system-brain-site`:**
  - Rewrote `site/ai-system/index.html` (`https://cloverframework.com/ai-system/`) around an interactive 7-organ Human Brain, Senses, Hands & Body map + 4 live neural pathway flows + 3-step Group GPU connection & sharing guide (`check-site.py`: `0` errors).

### Verified & Shipped in v4.12 (`PR #37` — WebRTC + `Silero VAD v5` + `Smart-Turn v3.2` + `521 ms` Streaming Voice, `@xterm/xterm` POSIX `PTY`, Playwright MCP ARIA Refs & Ghost Cursor)
- [x] **`webrtc-smart-turn-streaming-voice` (`9,245.9 ms -> 521.8 ms` TTFA, `17.7×` faster!):**
  - Adopted OpenAI's published WebRTC Realtime architecture (`aiortc` MIT `RTCPeerConnection`, `48 kHz` Opus audio track + video keyframe track + `clover-events` DataChannel + mobile `navigator.wakeLock`, verified live `connState: "connected", iceState: "connected", dcOpened: true, remoteTrack: true`).
  - Replaced homebrew `720/1150ms` silence timers with **`Silero VAD v5` (`silero_vad.onnx`, MIT) + `pipecat-ai/smart-turn v3.2` (`smart-turn-v3.2-cpu.onnx`, BSD-2)** on raw `16 kHz` waveform + `<20 ms` atomic `barge_in()`.
  - Fixed two huge latency traps discovered live on `80.15.7.37`: (1) switched `Kokoro-82M` to `onnxruntime-gpu` `CUDAExecutionProvider` (`2,991 ms -> 229 ms`), and (2) bounded `WhisperFeatureExtractor.chunk_length` dynamically instead of `300s` (`4.8M` zero-padded samples) + `TextIteratorStreamer` fast Clause-0 flush (`min_clause_chars=10`) -> **`521.8 ms` first-audio TTFA (`702.9 ms` full 3-clause turn)**.
- [x] **`browser-cdp-screencast-aria-pty-ghost`:**
  - **Interactive Terminal:** Real POSIX `pty.openpty()` (`TIOCSWINSZ` resize, owner-only auth guard, redacted secrets) + self-hosted MIT `@xterm/xterm 5.5.0` + `@xterm/addon-fit` (`hasXterm: true, ptyLive: true`).
  - **Integrated Browser:** Playwright `locator("body").aria_snapshot()` + deterministic `[ref=eN]` auto-waiting `click`/`type` (Playwright MCP standard) + headless CDP `Page.startScreencast` (with greenlet-safe off-thread ACK and `Xvfb` headed guard, `navMs: 1638` live).
  - **Screen-Share `Pass Control`:** `<2 ms` `Condition` push wake (`target_bridge_kind` isolated) + smooth visible **Clover Ghost Cursor & Click Ripple overlay** (`#__clover_ghost_cursor__`).
- [x] **`android-14-emulator-12-feature-live-audit` (`PR #38`, `7e3725eb`):**
  - Verified all 12 Studio & website features end-to-end inside `k3`'s real **Android 14 Emulator (`emulator-5554`, `org.chromium.webview_shell`)** over public HTTPS (`https://api.cloverframework.com/` + `https://cloverframework.com/ai-system/`), fixing Tamil `GpuMultilingualIndicEar.transcribe_with_telemetry` routing to `Qwen4` Tamil + `mms-tts-tam` and `All Sounds` `AST` + `NatureLM-audio-HG4` fusion, and verifying `FLUX.2-HG8` (`8.98s`), `ACE-Step-HG` (`9.38s`), `Wan 2.2-HG` 720p (`91s`), `OpenUI v2`, `ARIA [ref=e1]`, and HTTPS NAT WebRTC (`connState: "connected"`).
- [x] **`verifier-guard-scratch-and-readonly-fixes` (`PR #39` `0d64acdb` & `PR #40` `7a209aaa`) + Session-Sticky 2-GPU `:8790` Load Balancer:**
  - Discovered and fixed two live `clover_cycle_engine.py` verifier-guard false positives caught during real mentorship (`print("=== Speed Test ===")` / `/dev/shm` scratch benchmarks, POSIX `test ! -f`, read-only `xargs wc -l`, and read-only `python3` inspection) while preserving all 46 gateway & tamper security tests.
  - Upgraded `/workspace/clover_lb_8790.py` to session-sticky least-loaded routing across `:8791` (GPU 0) and `:8792` (GPU 1) and pointed host-native `:8795` to `:8790` so multi-turn agent cycles retain `>90%` KV prefix cache hit while keeping the second GPU idle for concurrent human sessions.
- [x] **`phase2-4hour-clover-mentorship-dialogue` (Completed — `4.50 hours` / `45 turns` across 2 Bodies, `c327c0a` in `clover-memory.git`):**
  - Completed `4.50` continuous clock hours (`45` turns across all 12 Opus 5.5 + Copilot Socratic Arcs) starting on `80.15.7.37` (`4× RTX 3090` + `64C/128T` EPYC, `60–77 tok/s`) and seamlessly surviving Vast.ai `80.15.7.37` host outage at Hour `3.28` via `/dev/shm/clover-memory` -> `santhoshsathish94/clover-memory.git` failover onto `k3` (`AMD Ryzen 9 7950X3D` 3D V-Cache + `clover-gpu-reconnect-watch.service`).
  - Clover authored & evolved `skills/hardware-body-profiling/SKILL.md` (`v1` `61abbc5` -> `v2` `beac8b2` in-place via `memory_evolve`) and wrote her verbatim 4.5-hour closing reflection in `GROWTH_JOURNAL.md` (`c327c0a`).
- [ ] **`real-phone-sm-s911b-verification` (Optional when physical S23 unlocked):**
  - All 12 features already verified in real Android 14 `emulator-5554` on `k3`; physical S23 (`SM-S911B`) had lockscreen active.

### Remaining Multi-Model Training Backlog (`Stage 2`)
  - [ ] **`voice-stage2-trained-latent-bridges` — Universal $\mathbb{R}^{2048}$ Cortical Bus (`L0_in` & `L39_out` Hub-and-Spoke Synapses Around `Qwen4-35B`):**
    - **Core Principle (User Law):** In a real brain, every sensory and motor area communicates with executive cortex through continuous internal neural states — NOT by serializing thoughts into English text paragraphs and running TTS.
    - **Hub-and-Spoke Topology (`O(N)` Synapses instead of `O(N^2)`):** `Qwen4-35B-A3B` exposes two distinct $\mathbb{R}^{2048}$ internal-state ports in C11 (`qwen4_35b_hg4_engine.c` + `cloverd` `OP_EMBED_SOFT`):
      1. **`L0_in` ($\mathbb{R}^{T_z \times 2048}$, `embed_tokens` space via `qwen4_hg4_cache_feed_mixed_embeds`):** Every sensory organ (`Omni-3B` Audio Encoder/Thinker `25 Hz -> 8.3 Hz`, `NatureLM-audio` `4096 -> 2048`, `Vision` native/VL merger) projects into `<|m_bos|> Z <|m_eos|>` RMS-matched to `Qwen4`'s `embed_tokens` rows.
      2. **`L39_out` ($\mathbb{R}^{T \times 2048}$, final RMSNormed `out_hidden` from `qwen4_hg4_cache_feed`):** Output organs (`Omni Talker -> Token2Wav` speech synthesis) read `Qwen4`'s `L39_out` trajectory through a lightweight `L39_out -> Talker` residual MLP so **`Qwen4` itself speaks from its own internal hidden states**.
    - **Key `HG4` Memory Breakthrough for Training on `24 GB` RTX 3090s:**
      - **Outbound `Qwen4 L39_out -> Omni Talker` Synapse** requires **zero backprop through `Qwen4`** (C11 `qwen4_hg4_cache_feed` emits `out_hidden` directly into `/dev/shm`, and the `~15M` bridge trains on GPU 3's `9.4 GiB` free VRAM against `Omni Talker` codec-token cross-entropy + `Thinker h_t` alignment while Studio stays live!).
      - **Inbound `Sensory -> Qwen4 L0_in` Synapses** warm-start via aligned Ridge/Procrustes + cosine/Huber in `/dev/shm`, then run teacher-KL distillation through **frozen `uint8` `HG4` weights** (`17.7 GiB` on 1× `24 GB` RTX 3090 — `F.linear(x, dequant_hg4(w))` computes exact $\partial \mathcal{L}/\partial Z$ without needing `70 GiB` BF16!).
      - **Mandatory Promotion `Gate L`:** (1) RMS within `±10%` of `embed_tokens`, (2) held-out soft-vs-text KL `<= 0.3` nats/tok, (3) QA/understanding parity within `5%` of text, (4) emotion + Tamil/English linear probe pass on `L39_out`, (5) zeroing-$Z$ ablation proves causal usage, (6) prosody MOS > flat TTS.



