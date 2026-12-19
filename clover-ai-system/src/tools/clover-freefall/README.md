# Clover + Freefall: Microsecond Eyes & Ears + Open Multi-Model `2048` Tournament

- **Live Browser Tournament & Voice Arena:** <https://cloverframework.com/demos/>
- **Upstream Desktop Agent Protocol:** [`walidboulanouar/freefall`](https://github.com/walidboulanouar/freefall) (`MIT`)

This module pairs [`Freefall`](https://github.com/walidboulanouar/freefall)'s model-agnostic computer-use grammar (`press left|right|up|down`, `click #N`, `type #N "..."`, `point #N`, `SafetyGate`) with Clover's **C11 `AVX2` + discrete `{AND, OR, XOR}` Microsecond Sense Gates** (`clover_micro_senses.c`):

| Organ | Implementation | Measured Latency | What It Solves |
| :--- | :--- | :---: | :--- |
| **Micro-Eye (`clover_eye_gate_check`)** | C11 `AVX2` `_mm256_sad_epu8` + `{AND, OR, XOR}` Light Gate | **`18.4 µs`** *(1080p)* | **`135×` faster** than Python Pillow thumbnail diffing (`2,492 µs`); instantly flags blocked/unchanged moves (`STILL`) and outputs `[0..1000]` `NORM1000` dirty bounding boxes. |
| **Micro-Ear (`clover_ear_pcm16_metrics`)** | C11 `AVX2` `_mm256_madd_epi16` + `{AND, OR, XOR}` Sound Gate | **`0.85 – 1.95 µs`** *(20 ms PCM16)* | **`14×` faster** than Python loops; separates human speech (`ZCR` + `dBFS`) from steady 50/60 Hz ambient hum before waking speech-to-text. |
| **Model-Independent `2048` Tournament** | `clover_2048_arena_server.py` + `verify_tournament_trace.py` | **Any Model** | Benchmarks any local (`Ollama`, `vLLM`, `LM Studio`, `Clover-HG`) or cloud model on the exact same `Mulberry32(20261219)` board with deterministic anti-cheat trace verification. |

## Quick Start (Build C11 Micro-Senses & Run Local Voice + Model Arena)

```bash
# Linux
gcc -O3 -shared -fPIC clover_micro_senses.c -o libclover_micro_senses.so -lm

# Windows (MinGW-w64)
gcc -O3 -shared clover_micro_senses.c -o clover_micro_senses.dll

# Verify all recorded tournament traces deterministically (0B anti-cheat replay):
python verify_tournament_trace.py
```

## Submitting Your Model to the Public Leaderboard

1. Open **<https://cloverframework.com/demos/>** (or run `python clover_2048_arena_server.py 8799` locally).
2. Connect **any model** (`Ollama`, `LM Studio`, `vLLM`, `llama.cpp`, `Clover-HG`, or any OpenAI-compatible API) on official seed **`20261219`**.
3. Click **`⬇ Download Verified Tournament JSON`**, verify locally with `python verify_tournament_trace.py your_run.json`, and open a Pull Request adding it to `clover-ai-system/src/tools/clover-freefall/arena_traces/`.
