#!/usr/bin/env python3
"""Clover `HG4-16R` Converter & Native Direct-Sound Engine for `Qwen/Qwen2.5-Omni-3B` / `7B`.

Zero-ASR Native Direct Sound Understanding ("Sound understood in its core, not via transcription"):
  - **Acoustic Tower & Projector (`Native BF16`, ZERO quantization loss)**:
    `audio_tower` (`conv1`, `conv2`, 32-layer `AuT` Audio Transformer, `ln_post`, `proj`,
    `audio_bos_eos_token`) stays **100% in Native BF16** so delicate acoustic phase, pitch, sighs,
    laughter, whispering, Tamil (`தமிழ்`) / Indian-English phonemes, and environmental/animal sounds
    suffer zero quantization distortion.
  - **Thinker Language Model Trunk (`Clover HG4-16R` via `libhg_cuda_accel.so` INT8 Tensor Cores)**:
    Packs ONLY the heavy language-model `layers.*.self_attn.*` & `layers.*.mlp.*` 2D `Linear`
    matrices (`>=256x256`, `r%16==0`, `k%128==0`, skipping `audio_tower`, `visual`, `embed_tokens`,
    `lm_head`, `norm`) into `thinker_llm_hg4.hgpack` (`HGNativeLinear`), with seamless fallback or
    in-place upgrade on `Qwen2_5OmniThinkerForConditionalGeneration`.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import nullcontext
import gc
import glob
import inspect
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
from typing import Any
import wave

import numpy as np

try:
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - CPU/lightweight test hosts without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for _p in (HERE, HERE.parent / "qwen4-35b-a3b", REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_SKIP_PACK_SUBSTRINGS: tuple[str, ...] = (
    "audio_tower",
    "audio_projector",
    "multi_modal_projector",
    "visual",
    "talker",
    "token2wav",
    "embed_tokens",
    "shared",
    "lm_head",
    "norm",
)

_LLM_PROJ_RE = re.compile(
    r"(?:^|\.)layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))\.weight$"
)

OMNI_DIRECT_SOUND_SYSTEM_PROMPT = (
    "You are Clover, perceiving raw sound waveforms directly through your native auditory cortex "
    "(NOT a text transcription). Listen holistically to speech meaning in the human's spoken language "
    "(English, Tamil தமிழ், or mixed Tanglish) AND non-verbal vocalizations (laughter, sighing, "
    "whispering, hesitation, coughs, emotional warmth/frustration, music, animal calls, ambient sound).\n"
    "Respond in EXACTLY two parts:\n"
    "Line 1: ONE compact JSON object on a single line with exact keys:\n"
    '{"heard_summary": "<concise summary of what the human expressed or what sound occurred, for UI scrollback only>", '
    '"tone_and_emotion": "<calm|warm|excited|hesitant|laughing|sighing|whispering|frustrated|curious>", '
    '"sound_events": ["<speech|laughter|sigh|cough|music|animal|ambient_noise>"], '
    '"language": "<en|ta|mixed|non_speech>", '
    '"needs_workspace_or_web_tools": false}\n'
    "Line 2+: Your natural, warm, direct spoken conversational reply in the speaker's language "
    "(set needs_workspace_or_web_tools to true ONLY when answering requires reading/editing workspace code, "
    "running terminal commands, inspecting files, or live web search)."
)

# Official Qwen2.5-Omni system prompt required in `conv[0]` when `Talker` generates spoken audio
# from `Thinker`'s continuous 2048-dim internal hidden states `h_t`.
QWEN25_OMNI_OFFICIAL_TALKER_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)

_TAMIL_SCRIPT_RE = re.compile(r"[\u0B80-\u0BFF]")

_VOICE_TOOL_INTENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:search\s+(?:the\s+)?(?:web|internet|online|google|docs|github)|look\s+up\s+online|latest\s+news|current\s+(?:weather|stock|price))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:open\s+(?:the\s+)?(?:browser|website|url|page|tab)|navigate\s+to|go\s+to\s+https?://|click\s+(?:on\s+)?(?:the\s+)?button)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:run\s+(?:a\s+|the\s+)?(?:command|pytest|tests?|script|terminal|shell|git\s+\w+)|execute\s+(?:command|script|tests?))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:edit|modify|refactor|create|write|patch|fix|inspect|read)\s+(?:the\s+)?(?:code|file|script|function|module|repo|repository|workspace)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:generate|create|render|compose|make)\s+(?:an?\s+|the\s+)?(?:image|picture|photo|video|animation|song|music|3d\s+model|mesh)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:check|inspect|show)\s+(?:my\s+|the\s+|your\s+)?(?:gpu|vram|nvidia|cpu|memory\s+usage|system\s+body|hardware\s+telemetry)\b",
        re.IGNORECASE,
    ),
)


def encode_pcm16_wav_base64_0b(samples: np.ndarray, sample_rate: int = 24000) -> str:
    """Encode mono `float32` waveform in `[-1.0, 1.0]` to 16-bit PCM WAV base64 string."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    pcm16 = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(max(8000, int(sample_rate or 24000)))
        wf.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def detect_voice_tool_intent_0b(*texts: str) -> bool:
    """Detect explicit requests requiring external workspace, terminal, browser, web, media, or body tools."""
    combined = " ".join(str(t or "").strip() for t in texts if str(t or "").strip())
    if not combined:
        return False
    return any(pat.search(combined) is not None for pat in _VOICE_TOOL_INTENT_PATTERNS)


def build_omni_talker_user_prompt(context_hint: str = "") -> str:
    """Build user-turn guidance alongside `{\"type\": \"audio\", \"audio\": pcm_16k}` for `Thinker -> h_t -> Talker`."""
    ctx = str(context_hint or "").strip()
    guidance = (
        "You are speaking as Clover in live voice conversation. Listen directly to the raw audio "
        "(words, vocal tone, laughter, sighs, whispers, Tamil/English/Tanglish, or ambient sounds) "
        "and reply naturally, warmly, and concisely in plain spoken sentences (do not output JSON or markdown)."
    )
    if ctx:
        return f"{guidance}\nContext: {ctx}"
    return guidance


def normalize_thinker_tensor_key(raw_key: str) -> str | None:
    """Normalize Qwen2.5-Omni checkpoint tensor keys to Thinker-local paths; drop Talker/Token2Wav."""
    key = str(raw_key or "").strip()
    if not key or key.startswith(("talker.", "token2wav.")):
        return None
    if key.startswith("thinker."):
        key = key[len("thinker.") :]
    return key


def should_pack_omni_thinker_linear(name: str, shape: tuple[int, ...] | list[int]) -> bool:
    """Pack ONLY heavy Thinker LLM `layers.*.self_attn.*` & `layers.*.mlp.*` 2D Linears into `HG4-16R`.

    Keeps `audio_tower` (`AuT` + conv1d + `proj`), `visual`, `embed_tokens`, `lm_head`, and `norm`
    100% lossless in Native BF16/F32!
    """
    norm = normalize_thinker_tensor_key(name)
    if norm is None or len(shape) != 2:
        return False
    r, k = int(shape[0]), int(shape[1])
    if r < 256 or k < 256 or (r % 16) != 0 or (k % 128) != 0:
        return False
    low = norm.lower()
    if any(tok in low for tok in _SKIP_PACK_SUBSTRINGS):
        return False
    return bool(_LLM_PROJ_RE.search(norm))


def resample_audio_16k_mono(pcm: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Cleanly normalize & bandlimit-resample arbitrary PCM waveform to `16000 Hz` `float32` mono."""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim > 1:
        # Handle both (N, C) and (C, N) layouts cleanly
        channel_axis = -1 if arr.shape[-1] <= 8 else 0
        arr = arr.mean(axis=channel_axis, dtype=np.float32)
    arr = np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    if arr.size == 0:
        return np.zeros(1600, dtype=np.float32)

    peak = float(np.max(np.abs(arr)))
    if peak > 1.5:
        arr = (arr / 32768.0).astype(np.float32, copy=False)
    arr = np.clip(arr, -1.0, 1.0)

    sr = max(1, int(sample_rate or 16000))
    if sr != 16000 and arr.size > 1:
        new_len = max(1, int(round(arr.size * 16000.0 / float(sr))))
        pad = min(64, arr.size - 1)
        padded = np.pad(arr, (pad, pad), mode="reflect") if pad > 0 else arr
        pad_new = max(1, int(round(padded.size * 16000.0 / float(sr))))
        spec = np.fft.rfft(padded)
        resamp = np.fft.irfft(spec, n=pad_new) * (float(pad_new) / float(padded.size))
        trim = int(round(pad * 16000.0 / float(sr)))
        end = min(resamp.size, trim + new_len)
        arr = np.clip(resamp[trim:end], -1.0, 1.0).astype(np.float32)

    # Ensure minimum 0.1s (1600 samples) so AuT conv1/conv2 stride-4 frontend never underflows
    if arr.size < 1600:
        arr = np.pad(arr, (0, 1600 - arr.size)).astype(np.float32, copy=False)
    return np.ascontiguousarray(arr, dtype=np.float32)


def build_omni_direct_sound_prompts(context_hint: str = "", direct_reply_mode: bool = True) -> tuple[str, str]:
    """Build `(system_prompt, user_instruction)` for single-pass native audio perception."""
    sys_prompt = OMNI_DIRECT_SOUND_SYSTEM_PROMPT
    ctx = str(context_hint or "").strip()
    if direct_reply_mode:
        user_txt = (
            "Listen directly to this sound and emit the single-line JSON perception header followed "
            "on the next line by your natural spoken response."
        )
    else:
        user_txt = (
            "Listen directly to this sound and emit the single-line JSON perception header capturing "
            "meaning, tone/emotion, sound_events, language, and tool need (leave spoken reply brief)."
        )
    if ctx:
        user_txt = f"{user_txt}\nContext hint: {ctx}"
    return sys_prompt, user_txt


def _fallback_parse_omni_output(raw_text: str) -> dict[str, Any]:
    """Delegate to `system.direct_sound_organ.parse_omni_sound_response_0b` for 100% consistent parsing."""
    from system.direct_sound_organ import parse_omni_sound_response_0b

    return parse_omni_sound_response_0b(raw_text)


def _resolve_thinker_target_path(thinker_model: Any, norm_key: str) -> str:
    """Resolve normalized Thinker tensor/module path across `transformers` 4.x and 5.x hierarchies."""
    has_inner_model = hasattr(thinker_model, "model")
    inner = getattr(thinker_model, "model", None)

    if norm_key.startswith("audio_tower.") or norm_key == "audio_tower":
        if has_inner_model and hasattr(inner, "audio_tower"):
            return f"model.{norm_key}"
        return norm_key

    if norm_key.startswith("visual.") or norm_key == "visual":
        if has_inner_model and hasattr(inner, "visual"):
            return f"model.{norm_key}"
        return norm_key

    if norm_key.startswith("model."):
        sub = norm_key[len("model.") :]
        if has_inner_model and hasattr(inner, "language_model"):
            return f"model.language_model.{sub}"
        return norm_key

    if norm_key.startswith(("layers.", "embed_tokens.", "norm.")):
        if has_inner_model and hasattr(inner, "language_model"):
            return f"model.language_model.{norm_key}"
        if has_inner_model and hasattr(inner, "layers"):
            return f"model.{norm_key}"

    return norm_key


def pack_qwen25_omni_thinker_hg4(
    repo_id: str = "Qwen/Qwen2.5-Omni-3B",
    out_dir: str | Path = "/workspace/models/qwen2.5-omni-thinker-hg4",
    bits: int = 4,
    *,
    seed_base: int = 9700,
    force: bool = False,
) -> dict[str, Any]:
    """Pack `Qwen2.5-Omni-3B` / `7B` Thinker LLM into `HG4-16R` while keeping `audio_tower` 100% Native BF16."""
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required on the GPU host to pack Qwen2.5-Omni into HG4-16R.")
    if bits not in (4, 8):
        raise ValueError(f"Unsupported HG bitwidth: {bits} (expected 4 or 8)")

    import convert_qwen4_35b_full_hg4 as cq  # type: ignore[import-not-found]
    from huggingface_hub import snapshot_download

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hg_file = out / "thinker_llm_hg4.hgpack"
    cfg_file = out / "config.json"

    if hg_file.is_file() and cfg_file.is_file() and not force:
        sz_gib = hg_file.stat().st_size / (1024**3)
        print(f"[Omni-HG4] Already packed at {out} ({sz_gib:.3f} GiB)", flush=True)
        return {
            "ok": True,
            "repo_id": repo_id,
            "out_dir": str(out),
            "hgpack": str(hg_file),
            "size_gib": round(sz_gib, 3),
        }

    t0 = time.perf_counter()
    src_path = Path(repo_id)
    if src_path.is_dir():
        src_dir = src_path
    else:
        print(f"[Omni-HG4] Fetching `{repo_id}` snapshot...", flush=True)
        src_dir = Path(
            snapshot_download(
                repo_id,
                allow_patterns=[
                    "*.safetensors",
                    "*.json",
                    "tokenizer*",
                    "merges.txt",
                    "vocab.json",
                    "*.tiktoken",
                    "chat_template*",
                ],
            )
        )

    # Copy processor / tokenizer / config metadata (excluding safetensors index so HF doesn't expect raw shards)
    for item in src_dir.iterdir():
        if not item.is_file():
            continue
        if item.name.endswith(".safetensors") or item.name.endswith(".safetensors.index.json"):
            continue
        shutil.copy2(item, out / item.name)

    sf_paths = sorted(glob.glob(str(src_dir / "*.safetensors")))
    if not sf_paths:
        raise FileNotFoundError(f"No .safetensors shards found in {src_dir}")

    cq.get_fast_packer_lib()

    # Pass 1: Read headers across ALL shards so weight + bias pair cleanly even across shard boundaries
    shard_headers: list[tuple[str, dict[str, Any], int]] = []
    weight_shapes: dict[str, tuple[int, ...]] = {}
    for sfp in sf_paths:
        with open(sfp, "rb") as rf:
            hlen = struct.unpack("<Q", rf.read(8))[0]
            hdr = json.loads(rf.read(hlen).decode("utf-8"))
            hdr.pop("__metadata__", None)
            base = 8 + hlen
        shard_headers.append((sfp, hdr, base))
        for raw_k, info in hdr.items():
            norm_k = normalize_thinker_tensor_key(raw_k)
            if norm_k is not None and norm_k.endswith(".weight"):
                weight_shapes[norm_k] = tuple(int(d) for d in info["shape"])

    bias_map: dict[str, np.ndarray] = {}
    for sfp, hdr, base in shard_headers:
        mm = np.memmap(sfp, dtype=np.uint8, mode="r")
        mv = memoryview(mm)
        for raw_k, info in hdr.items():
            norm_k = normalize_thinker_tensor_key(raw_k)
            if norm_k is None or not norm_k.endswith(".bias"):
                continue
            shp = tuple(int(d) for d in info["shape"])
            if len(shp) != 1:
                continue
            w_key = norm_k[:-5] + ".weight"
            w_shp = weight_shapes.get(w_key)
            if w_shp is not None and should_pack_omni_thinker_linear(w_key, w_shp):
                s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                dt = info["dtype"]
                sl = mv[base + s : base + e]
                if dt == "BF16":
                    tb = torch.from_numpy(np.frombuffer(sl, dtype=np.uint16).copy()).view(torch.bfloat16).float()
                elif dt == "F16":
                    tb = torch.from_numpy(np.frombuffer(sl, dtype=np.float16).copy()).float()
                else:
                    tb = torch.from_numpy(np.frombuffer(sl, dtype=np.float32).copy())
                bias_map[w_key] = tb.contiguous().numpy()
        del mv, mm

    consumed_biases = {w_key[:-7] + ".bias" for w_key in bias_map}

    # Pass 2: Pack Thinker LLM Linears into HG4-16R; preserve `audio_tower` & aux in 100% Native BF16/F32
    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    off = 0
    idx_seed = int(seed_base)
    n_hg = 0
    n_aux = 0
    n_audio_tower_bf16 = 0

    for sfp, hdr, base in shard_headers:
        mm = np.memmap(sfp, dtype=np.uint8, mode="r")
        mv = memoryview(mm)
        for raw_k in sorted(hdr.keys()):
            norm_k = normalize_thinker_tensor_key(raw_k)
            if norm_k is None or norm_k in consumed_biases:
                continue
            info = hdr[raw_k]
            s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            dt = info["dtype"]
            shp = tuple(int(d) for d in info["shape"])
            sl = mv[base + s : base + e]

            if dt == "BF16":
                wt = torch.from_numpy(np.frombuffer(sl, dtype=np.uint16).copy()).view(torch.bfloat16)
            elif dt == "F16":
                wt = torch.from_numpy(np.frombuffer(sl, dtype=np.float16).copy())
            elif dt == "F32":
                wt = torch.from_numpy(np.frombuffer(sl, dtype=np.float32).copy())
            else:
                raw_b = bytes(sl)
                entries.append(
                    {
                        "name": norm_k,
                        "kind": "raw",
                        "dtype": dt,
                        "shape": list(shp),
                        "offset": off,
                        "nbytes": len(raw_b),
                    }
                )
                chunks.append(raw_b)
                off += len(raw_b)
                continue

            wt = wt.reshape(shp)
            if should_pack_omni_thinker_linear(norm_k, shp):
                idx_seed += 1
                wf = wt.float().contiguous()
                blob = cq.pack_hg8_16r_blob(wf, seed=idx_seed) if bits == 8 else cq.pack_hg4_16r_blob(wf, seed=idx_seed)
                b_arr = bias_map.get(norm_k)
                b_bytes = b_arr.tobytes() if b_arr is not None else b""
                tot_b = blob + b_bytes
                entries.append(
                    {
                        "name": norm_k[:-7],
                        "kind": "hg_linear",
                        "bits": bits,
                        "shape": list(shp),
                        "has_bias": b_arr is not None,
                        "blob_len": len(blob),
                        "bias_len": len(b_bytes),
                        "offset": off,
                        "nbytes": len(tot_b),
                    }
                )
                chunks.append(tot_b)
                off += len(tot_b)
                n_hg += 1
            else:
                if len(shp) >= 2:
                    ab = wt.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
                    adt = "bf16"
                else:
                    ab = wt.float().contiguous().numpy().tobytes()
                    adt = "f32"
                entries.append(
                    {
                        "name": norm_k,
                        "kind": "aux",
                        "dtype": adt,
                        "shape": list(shp),
                        "offset": off,
                        "nbytes": len(ab),
                    }
                )
                chunks.append(ab)
                off += len(ab)
                n_aux += 1
                if norm_k.startswith("audio_tower."):
                    n_audio_tower_bf16 += 1
        del mv, mm

    meta = {
        "magic": "HGPK",
        "bits": bits,
        "repo_id": repo_id,
        "audio_tower_precision": "native_bf16",
        "n_hg_linears": n_hg,
        "n_aux_tensors": n_aux,
        "n_audio_tower_bf16": n_audio_tower_bf16,
        "lut16_u8": cq.LUT16_U8.tolist(),
        "entries": entries,
    }
    hdr_b = json.dumps(meta).encode("utf-8")
    with open(hg_file, "wb") as wf_out:
        wf_out.write(struct.pack("<4sQ", b"HGPK", len(hdr_b)))
        wf_out.write(hdr_b)
        for ch in chunks:
            wf_out.write(ch)

    sz_gib = hg_file.stat().st_size / (1024**3)
    manifest = {
        "repo_id": repo_id,
        "bits": bits,
        "hgpack": hg_file.name,
        "size_gib": round(sz_gib, 3),
        "n_hg_linears": n_hg,
        "n_aux_tensors": n_aux,
        "n_audio_tower_bf16": n_audio_tower_bf16,
    }
    (out / "omni_hg4_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[Omni-HG4] Packed `{hg_file.name}` (bits={bits}): {n_hg} LLM HG Linears + "
        f"{n_audio_tower_bf16} Native-BF16 AuT tensors ({n_aux} total aux) -> {sz_gib:.3f} GiB "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {
        "ok": True,
        "repo_id": repo_id,
        "out_dir": str(out),
        "hgpack": str(hg_file),
        "size_gib": round(sz_gib, 3),
        "n_hg_linears": n_hg,
        "n_aux_tensors": n_aux,
        "n_audio_tower_bf16": n_audio_tower_bf16,
    }


def inject_omni_thinker_hgpack(
    thinker_model: Any,
    hgpack_path: str | Path,
    *,
    dev: int = 0,
    target_dtype: Any = None,
) -> dict[str, int]:
    """Materialize/upgrade `Qwen2_5OmniThinkerForConditionalGeneration` with `HGNativeLinear` + Native BF16 `audio_tower`."""
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to inject HGPK into Qwen2.5-Omni Thinker.")

    import ctypes
    from hg_media_pack_and_run import HGNativeLinear, get_hg_accel_lib

    use_dtype = target_dtype if target_dtype is not None else torch.bfloat16
    lib = get_hg_accel_lib()
    p = Path(hgpack_path)
    with open(p, "rb") as rf:
        magic, hlen = struct.unpack("<4sQ", rf.read(12))
        if magic != b"HGPK":
            raise ValueError(f"Invalid HGPK magic in {p}: {magic!r}")
        meta = json.loads(rf.read(hlen).decode("utf-8"))
        base = 12 + hlen

    mm = np.memmap(p, dtype=np.uint8, mode="r")
    mv = memoryview(mm)
    lut_arr = np.asarray(meta["lut16_u8"], dtype=np.uint8)
    device = torch.device(f"cuda:{dev}")

    aux_dict: dict[str, Any] = {}
    replaced = 0

    for ent in meta["entries"]:
        kind = ent["kind"]
        off = base + int(ent["offset"])
        if kind == "hg_linear":
            resolved_mod = _resolve_thinker_target_path(thinker_model, str(ent["name"]))
            R, K = int(ent["shape"][0]), int(ent["shape"][1])
            bits = int(ent["bits"])
            blen = int(ent["blob_len"])
            b_len = int(ent["bias_len"])
            blob_mv = mv[off : off + blen]

            pd_off = 8
            sc_off = pd_off + K * 4
            tl_off = sc_off + R * (K >> 7) * 2
            pd_np = np.frombuffer(blob_mv[pd_off:sc_off], dtype=np.float32)
            sc_np = np.frombuffer(blob_mv[sc_off:tl_off], dtype=np.uint16)
            tl_np = np.frombuffer(blob_mv[tl_off:blen], dtype=np.uint8)
            bias_ptr = ctypes.c_void_p(0)
            bias_np = None
            if ent.get("has_bias") and b_len > 0:
                bias_np = np.frombuffer(mv[off + blen : off + blen + b_len], dtype=np.float32)
                bias_ptr = ctypes.c_void_p(bias_np.ctypes.data)

            handle = lib.hg_cuda_media_upload_mat(
                ctypes.c_int(dev),
                ctypes.c_void_p(tl_np.ctypes.data),
                ctypes.c_void_p(sc_np.ctypes.data),
                ctypes.c_void_p(pd_np.ctypes.data),
                bias_ptr,
                ctypes.c_int(R),
                ctypes.c_int(R),
                ctypes.c_int(K),
                ctypes.c_int(bits),
                ctypes.c_void_p(lut_arr.ctypes.data),
            )
            if not handle:
                raise RuntimeError(f"hg_cuda_media_upload_mat failed for {resolved_mod}")

            hg_mod = HGNativeLinear(handle=handle, in_features=K, out_features=R, bits=bits, dev=dev)
            parts = resolved_mod.split(".")
            parent = thinker_model
            for pt in parts[:-1]:
                parent = getattr(parent, pt)
            setattr(parent, parts[-1], hg_mod)
            replaced += 1
        elif kind == "aux":
            resolved_param = _resolve_thinker_target_path(thinker_model, str(ent["name"]))
            nb = int(ent["nbytes"])
            shp = tuple(int(d) for d in ent["shape"])
            sl = mv[off : off + nb]
            if ent["dtype"] == "bf16":
                t = torch.from_numpy(np.frombuffer(sl, dtype=np.uint16).copy()).view(torch.bfloat16).reshape(shp)
            else:
                t = torch.from_numpy(np.frombuffer(sl, dtype=np.float32).copy()).reshape(shp)
            aux_dict[resolved_param] = t

    del mv, mm

    loaded_aux = 0
    for name, param in list(thinker_model.named_parameters(recurse=True, remove_duplicate=False)):
        src_t = aux_dict.get(name)
        if src_t is None and name == "lm_head.weight":
            src_t = aux_dict.get("model.language_model.embed_tokens.weight") or aux_dict.get("model.embed_tokens.weight")
        parts = name.split(".")
        parent = thinker_model
        for pt in parts[:-1]:
            parent = getattr(parent, pt)
        if src_t is not None:
            setattr(parent, parts[-1], nn.Parameter(src_t.to(device=device, dtype=use_dtype), requires_grad=False))
            loaded_aux += 1
        elif not param.is_meta:
            setattr(parent, parts[-1], nn.Parameter(param.data.to(device=device, dtype=use_dtype), requires_grad=False))

    for name, buf in list(thinker_model.named_buffers(recurse=True, remove_duplicate=False)):
        parts = name.split(".")
        parent = thinker_model
        for pt in parts[:-1]:
            parent = getattr(parent, pt)
        if name in aux_dict:
            b_src = aux_dict[name]
            b_dt = use_dtype if b_src.is_floating_point() else b_src.dtype
            parent._buffers[parts[-1]] = b_src.to(device=device, dtype=b_dt)
        elif buf is not None and not buf.is_meta:
            b_dt = use_dtype if (buf.is_floating_point() and buf.dtype == torch.float32 and "inv_freq" not in name) else buf.dtype
            parent._buffers[parts[-1]] = buf.to(device=device, dtype=b_dt if "inv_freq" not in name else buf.dtype)

    if hasattr(thinker_model, "tie_weights"):
        try:
            thinker_model.tie_weights()
        except Exception:
            pass

    return {"n_hg_linears": replaced, "n_aux_loaded": loaded_aux}


def _peek_hgpack_has_aux(hgpack_path: Path) -> bool:
    try:
        with open(hgpack_path, "rb") as rf:
            magic, hlen = struct.unpack("<4sQ", rf.read(12))
            if magic != b"HGPK":
                return False
            meta = json.loads(rf.read(hlen).decode("utf-8"))
        return any(e.get("kind") == "aux" for e in meta.get("entries", ()))
    except Exception:
        return False


class OmniDirectSoundHG4Engine:
    """Zero-ASR Native Direct-Sound & Internal-State Speech Engine (`Thinker-HG4 -> h_t -> Talker -> Token2Wav`)."""

    def __init__(
        self,
        model_dir: str | Path = "/workspace/models/qwen2.5-omni-thinker-hg4",
        *,
        repo_id: str = "Qwen/Qwen2.5-Omni-3B",
        dev: int = 0,
        use_hg4: bool = True,
        enable_talker: bool = True,
        speaker: str = "Chelsie",
        processor: Any | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.repo_id = str(repo_id)
        self.dev = int(dev)
        self.use_hg4 = bool(use_hg4)
        self.enable_talker = bool(enable_talker)
        self.speaker = str(speaker or "Chelsie")
        self.hg_stats: dict[str, int] = {"n_hg_linears": 0, "n_aux_loaded": 0}
        self.has_talker = False

        short_tag = Path(self.repo_id).name.lower().replace("_", "-")
        self.device_str = f"cuda:{self.dev}" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
        if processor is not None and model is not None:
            self.processor = processor
            self.model = model
            self.device = self.device_str
            self.has_talker = bool(
                self.enable_talker
                and (getattr(model, "talker", None) is not None or bool(getattr(model, "has_talker", False)))
            )
            role_tag = "talker" if self.has_talker else "thinker"
            self.converter_id = f"{short_tag}-{role_tag}-{'hg4-16r' if self.use_hg4 else 'bf16'}"
            return

        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch & transformers are required to initialize OmniDirectSoundHG4Engine on GPU.")

        import transformers as _tf
        from transformers import AutoConfig, AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
        from hg_media_pack_and_run import meta_heavy_layers_only

        self.device = torch.device(self.device_str)
        hg_file = self.model_dir / "thinker_llm_hg4.hgpack"
        proc_src = str(self.model_dir) if (self.model_dir / "preprocessor_config.json").is_file() else self.repo_id
        self.processor = AutoProcessor.from_pretrained(proc_src)

        omni_full_cls = getattr(_tf, "Qwen2_5OmniForConditionalGeneration", None) if self.enable_talker else None
        loaded_talker_model = False
        if omni_full_cls is not None:
            try:
                full_src = (
                    str(self.model_dir)
                    if (self.model_dir / "config.json").is_file() and list(self.model_dir.glob("*.safetensors"))
                    else self.repo_id
                )
                dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
                try:
                    full_model = omni_full_cls.from_pretrained(
                        full_src,
                        dtype=dt,
                        low_cpu_mem_usage=True,
                    )
                except TypeError:
                    full_model = omni_full_cls.from_pretrained(
                        full_src,
                        torch_dtype=dt,
                        low_cpu_mem_usage=True,
                    )
                if hasattr(full_model, "thinker") and full_model.thinker is not None:
                    if hasattr(full_model.thinker, "visual"):
                        full_model.thinker.visual = None
                    inner_m = getattr(full_model.thinker, "model", None)
                    if inner_m is not None and hasattr(inner_m, "visual"):
                        inner_m.visual = None
                gc.collect()
                if self.use_hg4 and hg_file.is_file() and torch.cuda.is_available():
                    self.hg_stats = inject_omni_thinker_hgpack(
                        full_model.thinker,
                        hg_file,
                        dev=self.dev,
                        target_dtype=torch.bfloat16,
                    )
                full_model = full_model.to(self.device_str)
                full_model.eval()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.model = full_model
                self.has_talker = getattr(self.model, "talker", None) is not None
                loaded_talker_model = True
                prec_tag = "hg4-16r" if (self.use_hg4 and self.hg_stats["n_hg_linears"] > 0) else "bf16"
                self.converter_id = f"{short_tag}-talker-{prec_tag}"
                print(
                    f"[Omni-Talker-{prec_tag.upper()}] Ready on {self.device_str} "
                    f"({self.hg_stats['n_hg_linears']} HG4 Thinker Linears + Native BF16 AuT + Talker + Token2Wav, "
                    f"speaker={self.speaker})",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[Omni-HG4] Talker load fallback to Thinker-only ({exc})",
                    flush=True,
                )
                loaded_talker_model = False

        if not loaded_talker_model:
            if self.use_hg4 and hg_file.is_file() and torch.cuda.is_available():
                cfg_src = str(self.model_dir) if (self.model_dir / "config.json").is_file() else self.repo_id
                loaded_meta = False
                if _peek_hgpack_has_aux(hg_file):
                    try:
                        raw_cfg = AutoConfig.from_pretrained(cfg_src)
                        thinker_cfg = getattr(raw_cfg, "thinker_config", raw_cfg)
                        for sub_cfg in (
                            thinker_cfg,
                            getattr(thinker_cfg, "text_config", None),
                            getattr(thinker_cfg, "audio_config", None),
                            getattr(thinker_cfg, "vision_config", None),
                        ):
                            if sub_cfg is not None and hasattr(sub_cfg, "_attn_implementation"):
                                sub_cfg._attn_implementation = "sdpa"
                        with meta_heavy_layers_only():
                            candidate = Qwen2_5OmniThinkerForConditionalGeneration(thinker_cfg)
                        self.hg_stats = inject_omni_thinker_hgpack(
                            candidate, hg_file, dev=self.dev, target_dtype=torch.bfloat16
                        )
                        if not any(p.is_meta for p in candidate.parameters()):
                            self.model = candidate.eval()
                            loaded_meta = True
                    except Exception:
                        loaded_meta = False

                if not loaded_meta:
                    base_src = str(self.model_dir) if (self.model_dir / "model.safetensors").is_file() else self.repo_id
                    try:
                        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                            base_src,
                            dtype=torch.bfloat16,
                            low_cpu_mem_usage=True,
                        ).to(self.device)
                    except TypeError:
                        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                            base_src,
                            torch_dtype=torch.bfloat16,
                            low_cpu_mem_usage=True,
                        ).to(self.device)
                    self.hg_stats = inject_omni_thinker_hgpack(
                        self.model, hg_file, dev=self.dev, target_dtype=torch.bfloat16
                    )
                    self.model.eval()
                    gc.collect()
                    torch.cuda.empty_cache()

                self.converter_id = f"{short_tag}-thinker-hg4-16r"
                print(
                    f"[Omni-HG4] Ready on cuda:{self.dev} ({self.hg_stats['n_hg_linears']} HG4 Tensor-Core Linears "
                    f"+ 100% Native BF16 AuT audio_tower)",
                    flush=True,
                )
            else:
                load_src = (
                    str(self.model_dir)
                    if (self.model_dir / "config.json").is_file() and list(self.model_dir.glob("*.safetensors"))
                    else self.repo_id
                )
                dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
                try:
                    self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                        load_src,
                        dtype=dt,
                        low_cpu_mem_usage=True,
                    ).to(self.device)
                except TypeError:
                    self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                        load_src,
                        torch_dtype=dt,
                        low_cpu_mem_usage=True,
                    ).to(self.device)
                self.model.eval()
                self.converter_id = f"{short_tag}-thinker-bf16"
                print(f"[Omni-BF16] Ready on {self.device} (`{load_src}`, full Native BF16)", flush=True)

    def _move_processor_inputs(self, proc_inputs: Any) -> dict[str, Any]:
        if _TORCH_AVAILABLE and hasattr(proc_inputs, "items"):
            moved: dict[str, Any] = {}
            model_dt = getattr(self.model, "dtype", torch.bfloat16)
            use_cuda_bf16 = "cuda" in str(self.device)
            for k, v in proc_inputs.items():
                if hasattr(v, "to"):
                    if torch.is_floating_point(v):
                        moved[k] = v.to(
                            device=self.device,
                            dtype=(model_dt if model_dt is not None else torch.bfloat16) if use_cuda_bf16 else v.dtype,
                        )
                    else:
                        moved[k] = v.to(device=self.device)
                else:
                    moved[k] = v
            return moved
        return dict(proc_inputs)

    def _resolve_generate_call(
        self,
        *,
        want_speech: bool,
        max_new_tokens: int,
        speaker: str,
    ) -> tuple[Any, dict[str, Any]]:
        """Build `(generate_fn, gen_kwargs)` dynamically from `inspect.signature(model.generate)`.

        In `transformers 5.26`, `Qwen2_5OmniForConditionalGeneration.generate` returns `(text_ids, wav_out)`
        by default when Talker is enabled and raises `ValueError: model_kwargs not used: ['return_audio']`
        if `return_audio` is passed when absent from `sig.parameters`.
        """
        eff_speaker = str(speaker or self.speaker or "Chelsie")
        if not want_speech and getattr(self.model, "thinker", None) is not None and hasattr(self.model.thinker, "generate"):
            return self.model.thinker.generate, {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": False,
            }

        gen_fn = self.model.generate
        try:
            sig = inspect.signature(gen_fn)
            param_names = set(sig.parameters.keys())
        except (TypeError, ValueError):
            param_names = set()

        talker_capable = bool(self.has_talker or ("thinker_max_new_tokens" in param_names))
        if want_speech and talker_capable:
            gen_kwargs: dict[str, Any] = {
                "thinker_max_new_tokens": int(max_new_tokens),
                "speaker": eff_speaker,
            }
            if "return_audio" in param_names:
                gen_kwargs["return_audio"] = True
            if "thinker_do_sample" in param_names:
                gen_kwargs["thinker_do_sample"] = False
            return gen_fn, gen_kwargs

        gen_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
        }
        if not want_speech and "return_audio" in param_names:
            gen_kwargs["return_audio"] = False
        return gen_fn, gen_kwargs

    @staticmethod
    def _extract_wav_float32(wav_raw: Any) -> np.ndarray | None:
        if wav_raw is None:
            return None
        if hasattr(wav_raw, "detach"):
            arr = wav_raw.detach().float().cpu().numpy().reshape(-1)
        else:
            arr = np.asarray(wav_raw, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return None
        return np.clip(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0).astype(np.float32, copy=False)

    def perceive_and_speak_from_states(
        self,
        pcm_16k: np.ndarray,
        context_hint: str = "",
        generate_speech: bool = True,
        speaker: str = "Chelsie",
        *,
        sample_rate: int = 16000,
        direct_reply_mode: bool = True,
        max_new_tokens: int = 96,
    ) -> dict[str, Any]:
        """Feed raw 16 kHz waveform directly into `Qwen2.5-Omni` so `Thinker` perceives continuous audio
        and `Talker -> Token2Wav` synthesizes 24 kHz speech directly from `Thinker`'s 2048-dim internal states `h_t`.
        """
        t0 = time.perf_counter()
        sig_16k = resample_audio_16k_mono(pcm_16k, sample_rate=int(sample_rate or 16000))
        eff_speaker = str(speaker or self.speaker or "Chelsie")

        try:
            sig_gen = inspect.signature(self.model.generate)
            talker_sig = "thinker_max_new_tokens" in sig_gen.parameters
        except (TypeError, ValueError):
            talker_sig = False
        use_talker_pass = bool(generate_speech and (self.has_talker or talker_sig))

        if use_talker_pass:
            sys_prompt = QWEN25_OMNI_OFFICIAL_TALKER_SYSTEM_PROMPT
            user_txt = build_omni_talker_user_prompt(context_hint=context_hint)
        else:
            sys_prompt, user_txt = build_omni_direct_sound_prompts(
                context_hint=context_hint,
                direct_reply_mode=direct_reply_mode,
            )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": sig_16k},
                    {"type": "text", "text": user_txt},
                ],
            },
        ]

        if hasattr(self.processor, "apply_chat_template"):
            prompt_text = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        else:
            prompt_text = (
                f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
                f"<|im_start|>user\n<|audio_bos|><|AUDIO|><|audio_eos|>{user_txt}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )

        try:
            proc_inputs = self.processor(
                text=[prompt_text],
                audio=[sig_16k],
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )
        except TypeError:
            proc_inputs = self.processor(
                text=[prompt_text],
                audios=[sig_16k],
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )

        model_inputs = self._move_processor_inputs(proc_inputs)
        gen_fn, gen_kwargs = self._resolve_generate_call(
            want_speech=bool(generate_speech),
            max_new_tokens=int(max_new_tokens),
            speaker=eff_speaker,
        )

        ctx_mgr = torch.inference_mode() if _TORCH_AVAILABLE else nullcontext()
        with ctx_mgr:
            gen_out = gen_fn(**model_inputs, **gen_kwargs)

        wav_raw = None
        if isinstance(gen_out, tuple):
            gen_ids = gen_out[0]
            if len(gen_out) >= 2:
                wav_raw = gen_out[1]
        else:
            gen_ids = gen_out

        in_ids = model_inputs.get("input_ids")
        if in_ids is not None and hasattr(gen_ids, "shape") and hasattr(in_ids, "shape"):
            prompt_len = int(in_ids.shape[1])
            if int(gen_ids.shape[1]) >= prompt_len:
                gen_ids = gen_ids[:, prompt_len:]

        decoded = self.processor.batch_decode(
            gen_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        parsed = _fallback_parse_omni_output(decoded)
        reply_text = str(parsed["direct_reply"] or "").strip()
        needs_tools = bool(parsed["needs_tools"]) or detect_voice_tool_intent_0b(
            decoded,
            reply_text,
            str(parsed["heard_summary"] or ""),
        )

        wav_f32 = self._extract_wav_float32(wav_raw) if generate_speech else None
        has_tamil = bool(_TAMIL_SCRIPT_RE.search(reply_text))
        if wav_f32 is not None and not has_tamil:
            spoken_wav_b64 = encode_pcm16_wav_base64_0b(wav_f32, sample_rate=24000)
            spoken_sr = 24000
            speech_from_states = True
            speech_mode = "omni_talker_internal_states"
            voice_engine = "qwen2.5-omni-talker-internal-states"
        else:
            spoken_wav_b64 = ""
            spoken_sr = 0
            speech_from_states = False
            speech_mode = "mms_tts_tam_required" if has_tamil else "text_only"
            voice_engine = "mms-tts-tam" if has_tamil else ""

        return {
            "ok": True,
            "zero_asr": True,
            "converter_id": self.converter_id,
            "raw_model_output": decoded,
            "direct_reply": reply_text,
            "reply_text": reply_text,
            "heard_summary": parsed["heard_summary"],
            "tone_and_emotion": parsed["tone_and_emotion"],
            "sound_events": parsed["sound_events"],
            "language": parsed["language"],
            "needs_tools": needs_tools,
            "spoken_wav_base64": spoken_wav_b64,
            "spoken_sample_rate": spoken_sr,
            "speech_from_internal_states": speech_from_states,
            "speech_mode": speech_mode,
            "voice_engine": voice_engine,
            "speaker": eff_speaker,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def speak_from_hidden_or_context(
        self,
        text_to_speak: str,
        audio_context_16k: np.ndarray | None = None,
        *,
        speaker: str = "Chelsie",
        max_new_tokens: int = 128,
    ) -> dict[str, Any]:
        """Vocalize `text_to_speak` through `Omni Talker -> Token2Wav` conditioned on optional `audio_context_16k`
        (unless `text_to_speak` contains Tamil script `[\\u0B80-\\u0BFF]`, which defers to `mms-tts-tam`).
        """
        t0 = time.perf_counter()
        clean_txt = str(text_to_speak or "").strip()
        if not clean_txt:
            return {
                "ok": False,
                "defer_to_tamil_tts": False,
                "reason": "empty_text",
                "spoken_wav_base64": "",
                "spoken_sample_rate": 0,
                "speech_from_internal_states": False,
            }
        if _TAMIL_SCRIPT_RE.search(clean_txt):
            return {
                "ok": False,
                "defer_to_tamil_tts": True,
                "reason": "tamil_script_requires_mms_tts_tam",
                "language": "ta",
                "voice_engine": "mms-tts-tam",
                "spoken_wav_base64": "",
                "spoken_sample_rate": 0,
                "speech_from_internal_states": False,
            }

        try:
            sig_gen = inspect.signature(self.model.generate)
            talker_sig = "thinker_max_new_tokens" in sig_gen.parameters
        except (TypeError, ValueError):
            talker_sig = False
        if not (self.has_talker or talker_sig):
            return {
                "ok": False,
                "defer_to_tamil_tts": False,
                "reason": "talker_not_loaded",
                "spoken_wav_base64": "",
                "spoken_sample_rate": 0,
                "speech_from_internal_states": False,
            }

        eff_speaker = str(speaker or self.speaker or "Chelsie")
        user_content: list[dict[str, Any]] = []
        audio_list: list[np.ndarray] | None = None
        if audio_context_16k is not None and np.asarray(audio_context_16k).size > 0:
            sig_ctx = resample_audio_16k_mono(audio_context_16k, sample_rate=16000)
            user_content.append({"type": "audio", "audio": sig_ctx})
            audio_list = [sig_ctx]
        user_content.append(
            {
                "type": "text",
                "text": (
                    "Speak the following Clover response naturally and warmly with matching vocal prosody, "
                    f"saying these exact words:\n{clean_txt}"
                ),
            }
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": QWEN25_OMNI_OFFICIAL_TALKER_SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content},
        ]

        if hasattr(self.processor, "apply_chat_template"):
            prompt_text = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        else:
            aud_tag = "<|audio_bos|><|AUDIO|><|audio_eos|>" if audio_list is not None else ""
            prompt_text = (
                f"<|im_start|>system\n{QWEN25_OMNI_OFFICIAL_TALKER_SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{aud_tag}{user_content[-1]['text']}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )

        if audio_list is not None:
            try:
                proc_inputs = self.processor(
                    text=[prompt_text],
                    audio=audio_list,
                    sampling_rate=16000,
                    return_tensors="pt",
                    padding=True,
                )
            except TypeError:
                proc_inputs = self.processor(
                    text=[prompt_text],
                    audios=audio_list,
                    sampling_rate=16000,
                    return_tensors="pt",
                    padding=True,
                )
        else:
            proc_inputs = self.processor(
                text=[prompt_text],
                return_tensors="pt",
                padding=True,
            )

        model_inputs = self._move_processor_inputs(proc_inputs)
        gen_fn, gen_kwargs = self._resolve_generate_call(
            want_speech=True,
            max_new_tokens=int(max_new_tokens),
            speaker=eff_speaker,
        )
        ctx_mgr = torch.inference_mode() if _TORCH_AVAILABLE else nullcontext()
        with ctx_mgr:
            gen_out = gen_fn(**model_inputs, **gen_kwargs)

        wav_raw = gen_out[1] if (isinstance(gen_out, tuple) and len(gen_out) >= 2) else None
        wav_f32 = self._extract_wav_float32(wav_raw)
        if wav_f32 is None:
            return {
                "ok": False,
                "defer_to_tamil_tts": False,
                "reason": "no_audio_returned",
                "spoken_wav_base64": "",
                "spoken_sample_rate": 0,
                "speech_from_internal_states": False,
            }
        return {
            "ok": True,
            "defer_to_tamil_tts": False,
            "reply_text": clean_txt,
            "spoken_wav_base64": encode_pcm16_wav_base64_0b(wav_f32, sample_rate=24000),
            "spoken_sample_rate": 24000,
            "speech_from_internal_states": True,
            "speech_mode": "omni_talker_internal_states",
            "voice_engine": "qwen2.5-omni-talker-internal-states",
            "speaker": eff_speaker,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def understand_raw_audio(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int = 16000,
        context_hint: str = "",
        direct_reply_mode: bool = True,
        *,
        generate_speech: bool = False,
        speaker: str = "Chelsie",
        max_new_tokens: int = 220,
    ) -> dict[str, Any]:
        """Perceive raw audio directly via `Qwen2.5-Omni` `audio_tower` + Thinker (and Talker when `generate_speech=True`)."""
        eff_max_tokens = 96 if (generate_speech and self.has_talker and max_new_tokens == 220) else int(max_new_tokens)
        return self.perceive_and_speak_from_states(
            pcm_f32,
            context_hint=context_hint,
            generate_speech=bool(generate_speech),
            speaker=speaker or self.speaker,
            sample_rate=int(sample_rate or 16000),
            direct_reply_mode=direct_reply_mode,
            max_new_tokens=eff_max_tokens,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pack & smoke-test Qwen2.5-Omni Thinker in Clover HG4-16R.")
    ap.add_argument("--repo-id", default="Qwen/Qwen2.5-Omni-3B")
    ap.add_argument("--out-dir", default="/workspace/models/qwen2.5-omni-thinker-hg4")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--no-hg4", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if not args.no_hg4:
        pack_res = pack_qwen25_omni_thinker_hg4(
            repo_id=args.repo_id,
            out_dir=args.out_dir,
            bits=args.bits,
        )
        print("PACK_RESULT:", json.dumps(pack_res), flush=True)

    if args.smoke_test:
        eng = OmniDirectSoundHG4Engine(
            args.out_dir,
            repo_id=args.repo_id,
            dev=args.dev,
            use_hg4=not args.no_hg4,
        )
        sr = 16000
        t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
        test_sig = (0.25 * np.sin(2.0 * np.pi * 220.0 * t) * np.hanning(t.size)).astype(np.float32)
        smoke = eng.understand_raw_audio(test_sig, sample_rate=sr, context_hint="Smoke test tone")
        print("SMOKE_RESULT:", json.dumps(smoke, ensure_ascii=False), flush=True)
