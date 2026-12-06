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
from contextlib import nullcontext
import gc
import glob
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
from typing import Any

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
    """Zero-ASR Native Direct-Sound Engine (`Qwen2.5-Omni` Thinker: Native BF16 `AuT` + `HG4-16R` LLM)."""

    def __init__(
        self,
        model_dir: str | Path = "/workspace/models/qwen2.5-omni-thinker-hg4",
        *,
        repo_id: str = "Qwen/Qwen2.5-Omni-3B",
        dev: int = 0,
        use_hg4: bool = True,
        processor: Any | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.repo_id = str(repo_id)
        self.dev = int(dev)
        self.use_hg4 = bool(use_hg4)
        self.hg_stats: dict[str, int] = {"n_hg_linears": 0, "n_aux_loaded": 0}

        short_tag = Path(self.repo_id).name.lower().replace("_", "-")
        if processor is not None and model is not None:
            self.processor = processor
            self.model = model
            self.device = f"cuda:{self.dev}" if _TORCH_AVAILABLE and torch.cuda.is_available() else "cpu"
            self.converter_id = f"{short_tag}-thinker-{'hg4-16r' if self.use_hg4 else 'bf16'}"
            return

        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch & transformers are required to initialize OmniDirectSoundHG4Engine on GPU.")

        from transformers import AutoConfig, AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
        from hg_media_pack_and_run import meta_heavy_layers_only

        self.device = torch.device(f"cuda:{self.dev}" if torch.cuda.is_available() else "cpu")
        hg_file = self.model_dir / "thinker_llm_hg4.hgpack"
        proc_src = str(self.model_dir) if (self.model_dir / "preprocessor_config.json").is_file() else self.repo_id
        self.processor = AutoProcessor.from_pretrained(proc_src)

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
            self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                load_src,
                torch_dtype=dt,
                low_cpu_mem_usage=True,
            ).to(self.device)
            self.model.eval()
            self.converter_id = f"{short_tag}-thinker-bf16"
            print(f"[Omni-BF16] Ready on {self.device} (`{load_src}`, full Native BF16)", flush=True)

    def understand_raw_audio(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int = 16000,
        context_hint: str = "",
        direct_reply_mode: bool = True,
        *,
        max_new_tokens: int = 220,
    ) -> dict[str, Any]:
        """Perceive raw audio directly via `Qwen2.5-Omni` `audio_tower` + Thinker LLM with ZERO ASR step."""
        t0 = time.perf_counter()
        sig_16k = resample_audio_16k_mono(pcm_f32, sample_rate=int(sample_rate or 16000))
        sys_prompt, user_txt = build_omni_direct_sound_prompts(
            context_hint=context_hint,
            direct_reply_mode=direct_reply_mode,
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": "raw_waveform_16k"},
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

        # Feed the raw 16 kHz waveform array DIRECTLY into the Omni processor (ZERO Whisper/ASR in front!)
        proc_inputs = self.processor(
            text=[prompt_text],
            audio=[sig_16k],
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )

        if _TORCH_AVAILABLE and hasattr(proc_inputs, "items"):
            moved: dict[str, Any] = {}
            for k, v in proc_inputs.items():
                if hasattr(v, "to"):
                    if torch.is_floating_point(v):
                        moved[k] = v.to(device=self.device, dtype=torch.bfloat16 if "cuda" in str(self.device) else v.dtype)
                    else:
                        moved[k] = v.to(device=self.device)
                else:
                    moved[k] = v
            model_inputs: dict[str, Any] = moved
        else:
            model_inputs = dict(proc_inputs)

        ctx_mgr = torch.inference_mode() if _TORCH_AVAILABLE else nullcontext()
        with ctx_mgr:
            gen_out = self.model.generate(
                **model_inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
            )

        gen_ids = gen_out[0] if isinstance(gen_out, tuple) else gen_out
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
        return {
            "ok": True,
            "converter_id": self.converter_id,
            "raw_model_output": decoded,
            "direct_reply": parsed["direct_reply"],
            "heard_summary": parsed["heard_summary"],
            "tone_and_emotion": parsed["tone_and_emotion"],
            "sound_events": parsed["sound_events"],
            "language": parsed["language"],
            "needs_tools": bool(parsed["needs_tools"]),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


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
