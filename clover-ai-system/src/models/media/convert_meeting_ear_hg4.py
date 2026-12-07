#!/usr/bin/env python3
"""Clover `HG4-16R` / `HG8-16R` Converter & Tensor-Core Loader for the Meeting-Grade Human Ear.

Packs all 4 open-weights Meeting-Ear neural backbones into Clover `.hgpack` archives and executes
qualifying Transformer/Conformer `nn.Linear` projections inside `libhg_cuda_accel.so`
(`hg_cuda_media_gemm_stream` -> `k_dev_hg_16r_imma64` INT8 Tensor Cores on RTX 3090/4090):

  1. `nemotron3_diar_hg8.hgpack` (`nvidia/Nemotron-3-Diarization`, `HG8-16R`):
     `80 ms` streaming & offline 8-speaker frame diarizer + simultaneous overlap matrix (`[T, 8]`).
  2. `wavlm_sv_hg8.hgpack` (`microsoft/wavlm-base-plus-sv`, `HG8-16R`):
     12-layer `WavLMForXVector` persistent speaker voiceprint extractor (`512-d` -> `192-d` L2 centroid).
  3. `tamil_qwen3_asr_hg4.hgpack` (`lemuralabs/tamil-asr-qwen3`, `HG4-16R`):
     `Qwen3ASRForConditionalGeneration` (`d_model=2048`, `25.27%` FLEURS-Tamil WER / `7.95%` CER).
  4. `whisper_v3_turbo_hg8.hgpack` (`openai/whisper-large-v3-turbo`, `HG8-16R`):
     32-layer Encoder + 4-layer Decoder (`d_model=1280`) for English/Tanglish code-switching & `12.5 Hz`
     vocal emotion / hesitation / laughter hidden-state extraction.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parent / "qwen4-35b-a3b") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "qwen4-35b-a3b"))

from hg_media_pack_and_run import (  # noqa: E402
    inject_hgpack_into_module,
    meta_heavy_layers_only,
    pack_safetensors_dir_to_hg,
)

MEETING_EAR_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "nemotron3_diar",
        "repo_id": "nvidia/Nemotron-3-Diarization",
        "hgpack_name": "nemotron3_diar_hg8.hgpack",
        "meta_subdir": "nemotron3_diar_meta",
        "bits": 8,
        "seed_base": 9600,
    },
    {
        "key": "wavlm_sv",
        "repo_id": "microsoft/wavlm-base-plus-sv",
        "hgpack_name": "wavlm_sv_hg8.hgpack",
        "meta_subdir": "wavlm_sv_meta",
        "bits": 8,
        "seed_base": 9700,
    },
    {
        "key": "tamil_qwen3_asr",
        "repo_id": "lemuralabs/tamil-asr-qwen3",
        "hgpack_name": "tamil_qwen3_asr_hg4.hgpack",
        "meta_subdir": "tamil_qwen3_asr_meta",
        "bits": 4,
        "seed_base": 9800,
    },
    {
        "key": "whisper_v3_turbo",
        "repo_id": "openai/whisper-large-v3-turbo",
        "hgpack_name": "whisper_v3_turbo_hg8.hgpack",
        "meta_subdir": "whisper_v3_turbo_meta",
        "bits": 8,
        "seed_base": 9900,
    },
)


def _ensure_safetensors_shards(src_dir: Path) -> list[str]:
    """Return `.safetensors` files in `src_dir`, converting `pytorch_model.bin` once if needed."""
    sf_files = sorted(glob.glob(str(src_dir / "*.safetensors")))
    if sf_files:
        return sf_files
    bin_fp = src_dir / "pytorch_model.bin"
    if not bin_fp.is_file():
        raise FileNotFoundError(f"No .safetensors or pytorch_model.bin found in {src_dir}")
    from safetensors.torch import save_file

    raw_sd = torch.load(str(bin_fp), map_location="cpu", weights_only=True)
    clean_sd = {k: v.contiguous() for k, v in raw_sd.items() if isinstance(v, torch.Tensor)}
    converted = Path("/tmp") / f"{src_dir.name}_converted.safetensors"
    save_file(clean_sd, str(converted))
    return [str(converted)]


def _copy_config_and_processor_files(src_dir: Path, dst_meta_dir: Path) -> None:
    dst_meta_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file() and (
            item.suffix in (".json", ".txt", ".jinja", ".model", ".tiktoken", ".yaml")
            or item.name in ("merges.txt", "vocab.json")
        ):
            shutil.copy2(item, dst_meta_dir / item.name)


def build_meeting_ear_hg_bundle(
    out_dir: str | Path = "/workspace/models/meeting-ear-hg4",
    *,
    hf_token: str | None = None,
    selected_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Download & pack all 4 Meeting-Grade Human Ear models into `.hgpack` archives (`HG4-16R` / `HG8-16R`)."""
    from huggingface_hub import snapshot_download

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = hf_token or os.environ.get("HF_TOKEN") or None
    manifest_fp = out / "meeting_ear_manifest.json"
    manifest: dict[str, Any] = {
        "bundle": "clover-meeting-ear-hg4",
        "engine": "libhg_cuda_accel.so (k_dev_hg_16r_imma64 INT8 Tensor Cores)",
        "models": {},
    }
    if manifest_fp.is_file():
        try:
            manifest = json.loads(manifest_fp.read_text(encoding="utf-8"))
        except Exception:
            pass

    t0 = time.perf_counter()
    for spec in MEETING_EAR_SPECS:
        key = str(spec["key"])
        if selected_keys and key not in selected_keys:
            continue
        hg_fp = out / str(spec["hgpack_name"])
        meta_dir = out / str(spec["meta_subdir"])
        if hg_fp.is_file() and meta_dir.is_dir() and any(meta_dir.glob("*.json")):
            sz_gib = round(hg_fp.stat().st_size / (1024**3), 4)
            print(f"[MeetingEar-HG] Cached `{key}` -> {hg_fp.name} ({sz_gib:.3f} GiB)", flush=True)
            manifest.setdefault("models", {})[key] = {
                "repo_id": spec["repo_id"],
                "hgpack": hg_fp.name,
                "meta_dir": meta_dir.name,
                "bits": spec["bits"],
                "size_gib": sz_gib,
            }
            continue

        print(f"[MeetingEar-HG] Downloading `{spec['repo_id']}`...", flush=True)
        dl_dir = Path(
            snapshot_download(
                str(spec["repo_id"]),
                token=tok,
                allow_patterns=[
                    "*.safetensors",
                    "pytorch_model.bin",
                    "*.json",
                    "merges.txt",
                    "*.jinja",
                    "*.txt",
                ],
            )
        )
        _copy_config_and_processor_files(dl_dir, meta_dir)
        sf_list = _ensure_safetensors_shards(dl_dir)
        stats = pack_safetensors_dir_to_hg(
            sf_list,
            hg_fp,
            bits=int(spec["bits"]),
            seed_base=int(spec["seed_base"]),
        )
        manifest.setdefault("models", {})[key] = {
            "repo_id": spec["repo_id"],
            "hgpack": hg_fp.name,
            "meta_dir": meta_dir.name,
            "bits": spec["bits"],
            "size_gib": round(float(stats["size_gib"]), 4),
            "n_hg_linears": int(stats["n_hg"]),
            "n_aux_tensors": int(stats["n_aux"]),
        }

    manifest["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    manifest["total_size_gib"] = round(
        sum(float(v.get("size_gib", 0.0)) for v in manifest.get("models", {}).values()), 4
    )
    manifest_fp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_hg_nemotron_diarizer(bundle_dir: str | Path, dev: int = 0) -> tuple[Any, Any]:
    """Load `Nemotron3DiarizationForAudioFrameClassification` onto `cuda:{dev}` via `HGNativeLinear`."""
    from transformers import AutoConfig, AutoProcessor, Nemotron3DiarizationForAudioFrameClassification

    bdir = Path(bundle_dir)
    meta_dir = bdir / "nemotron3_diar_meta"
    hg_fp = bdir / "nemotron3_diar_hg8.hgpack"
    proc = AutoProcessor.from_pretrained(str(meta_dir))
    cfg = AutoConfig.from_pretrained(str(meta_dir))
    with meta_heavy_layers_only():
        model = Nemotron3DiarizationForAudioFrameClassification(cfg)
    n_rep = inject_hgpack_into_module(model, hg_fp, dev=dev, target_dtype=torch.bfloat16, force_target_dtype=True)
    model.eval()
    print(f"[MeetingEar-HG] Loaded Nemotron-3-Diarization-HG8 on cuda:{dev} ({n_rep} HG Tensor-Core Linears)", flush=True)
    return model, proc


def load_hg_wavlm_speaker_encoder(bundle_dir: str | Path, dev: int = 0) -> tuple[Any, Any]:
    """Load `WavLMForXVector` onto `cuda:{dev}` via `HGNativeLinear`."""
    from transformers import AutoConfig, AutoFeatureExtractor, WavLMForXVector

    bdir = Path(bundle_dir)
    meta_dir = bdir / "wavlm_sv_meta"
    hg_fp = bdir / "wavlm_sv_hg8.hgpack"
    fe = AutoFeatureExtractor.from_pretrained(str(meta_dir))
    cfg = AutoConfig.from_pretrained(str(meta_dir))
    with meta_heavy_layers_only():
        model = WavLMForXVector(cfg)
    n_rep = inject_hgpack_into_module(model, hg_fp, dev=dev, target_dtype=torch.float32, force_target_dtype=True)
    model.eval()
    print(f"[MeetingEar-HG] Loaded WavLM-SV-HG8 on cuda:{dev} ({n_rep} HG Tensor-Core Linears)", flush=True)
    return model, fe


def load_hg_tamil_qwen3_asr(bundle_dir: str | Path, dev: int = 0) -> tuple[Any, Any]:
    """Load `lemuralabs/tamil-asr-qwen3` (`Qwen3ASRForConditionalGeneration`) onto `cuda:{dev}` via `HG4-16R`."""
    from transformers import AutoConfig, AutoProcessor, Qwen3ASRForConditionalGeneration

    bdir = Path(bundle_dir)
    meta_dir = bdir / "tamil_qwen3_asr_meta"
    hg_fp = bdir / "tamil_qwen3_asr_hg4.hgpack"
    proc = AutoProcessor.from_pretrained(str(meta_dir))
    cfg = AutoConfig.from_pretrained(str(meta_dir))
    with meta_heavy_layers_only():
        model = Qwen3ASRForConditionalGeneration(cfg)
    n_rep = inject_hgpack_into_module(model, hg_fp, dev=dev, target_dtype=torch.bfloat16, force_target_dtype=True)
    if getattr(cfg, "tie_word_embeddings", False) or (
        hasattr(model, "thinker")
        and hasattr(model.thinker, "lm_head")
        and getattr(model.thinker.lm_head.weight, "is_meta", False)
    ):
        model.tie_weights()
    elif hasattr(model, "lm_head") and getattr(model.lm_head.weight, "is_meta", False):
        model.tie_weights()
    model.eval()
    print(f"[MeetingEar-HG] Loaded Tamil-Qwen3-ASR-HG4 on cuda:{dev} ({n_rep} HG Tensor-Core Linears)", flush=True)
    return model, proc


def load_hg_whisper_v3_turbo(bundle_dir: str | Path, dev: int = 0) -> tuple[Any, Any]:
    """Load `openai/whisper-large-v3-turbo` onto `cuda:{dev}` via `HG8-16R` (`HGNativeLinear`)."""
    from transformers import AutoConfig, AutoProcessor, WhisperForConditionalGeneration

    bdir = Path(bundle_dir)
    meta_dir = bdir / "whisper_v3_turbo_meta"
    hg_fp = bdir / "whisper_v3_turbo_hg8.hgpack"
    proc = AutoProcessor.from_pretrained(str(meta_dir))
    cfg = AutoConfig.from_pretrained(str(meta_dir))
    with meta_heavy_layers_only():
        model = WhisperForConditionalGeneration(cfg)
    n_rep = inject_hgpack_into_module(model, hg_fp, dev=dev, target_dtype=torch.bfloat16, force_target_dtype=True)
    if getattr(model.proj_out.weight, "is_meta", False):
        model.proj_out.weight = model.model.decoder.embed_tokens.weight
    model.eval()
    print(f"[MeetingEar-HG] Loaded Whisper-v3-Turbo-HG8 on cuda:{dev} ({n_rep} HG Tensor-Core Linears)", flush=True)
    return model, proc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pack Clover Meeting-Grade Human Ear into HG4/HG8 archives")
    ap.add_argument("--out-dir", default="/workspace/models/meeting-ear-hg4")
    ap.add_argument("--upload-repo", default="")
    args = ap.parse_args()
    res = build_meeting_ear_hg_bundle(args.out_dir)
    print(json.dumps(res, indent=2))
    if args.upload_repo:
        from huggingface_hub import HfApi

        tok_u = os.environ.get("HF_TOKEN") or ""
        api = HfApi(token=tok_u or None)
        api.create_repo(repo_id=args.upload_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=args.out_dir, repo_id=args.upload_repo, repo_type="model")
        print(f"[MeetingEar-HG] Uploaded {args.out_dir} -> {args.upload_repo}", flush=True)
