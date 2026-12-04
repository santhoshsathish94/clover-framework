"""Clover v4 Frontier Model Catalog, Qwen4 HG4 Planner & Pitch/Singing Router (`v4_frontier_specialists.py`).

Implements the v4 model architecture on isolated branch `feat/clover-v4-frontier-models`:
  1. **Commercial-Safe v4 Model Catalog (`V4_MODEL_CATALOG`)**: Exact Hugging Face IDs, SPDX licenses,
     HG4 (`~4.5 bpw`) weight footprints, and `GpuMediaLeaseManager` reservations across Tier 1 (`4× 4090`)
     and Tier 2 (`8× 4090`).
  2. **`Qwen4-35B-A3B` (`qwen4_moe`) HG4 + Host-RAM `PLE` Conversion Planner**: Separates the `20.5B`
     Per-Layer N-gram Embedding (`ple_layer_ids=[2]`, `10M × 2048`) into a zero-GPU-VRAM `mmap` shard,
     preserves 4-branch Hyper-Connection (`hc_count=4, hc_lowrank=256`) & Qwen Sparse Attention (`QSA`,
     `indexer_budget=2048`) small gates in `FP16`/`FP32`, and packs the `35B` MoE + `MTP` weights into
     `HG4-16R` (`~17.5–19.5 GB` GPU VRAM).
  3. **2-Stage Expressive Pitch & Singing Router (`route_voice_or_singing_0b`)**:
     - Fast conversational clauses -> `Kokoro-82M` (`<60ms` RTF `~0.03`)
     - Pitch-inflected / emotional / whispered / excited speech -> `Qwen3-TTS-12Hz-1.7B` (`101ms` streaming)
     - Chromatic vocal singing / melody / lyrics -> `ACE-Step 1.5 XL` (`MIT`, `2.5s` full vocal song)
       piped through `Seed-VC` (`MIT`, zero-shot `F0`-preserving timbre conversion into Clover's voice).
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any

from .canary_ratchet import COMMERCIAL_SAFE_MODEL_LICENSES, GpuMediaLeaseManager


@dataclasses.dataclass(frozen=True)
class V4ModelSpec:
    key: str
    slot: str
    hf_repo_id: str
    license_spdx: str
    bf16_gb: float
    hg4_gb: float
    lease_mb: int
    modalities: tuple[str, ...]
    notes: str


V4_MODEL_CATALOG: dict[str, V4ModelSpec] = {
    "qwen4-35b-a3b": V4ModelSpec(
        key="qwen4-35b-a3b",
        slot="fast_brain",
        hf_repo_id="Qwen/Qwen4-35B-A3B",
        license_spdx="Apache-2.0",
        bf16_gb=70.0,
        hg4_gb=19.5,
        lease_mb=21800,
        modalities=("text", "image", "video", "tools"),
        notes="40L (30 DeltaNet + 10 QSA 2048-budget, 1M ctx), 4-stream HC, 20.5B PLE in host RAM (0 GPU GB), 2B MTP.",
    ),
    "qwen3.8-27b": V4ModelSpec(
        key="qwen3.8-27b",
        slot="escalation_brain",
        hf_repo_id="Qwen/Qwen3.8-27B",
        license_spdx="Apache-2.0",
        bf16_gb=56.0,
        hg4_gb=15.8,
        lease_mb=21500,
        modalities=("text", "image", "video", "tools"),
        notes="Dense 27B multimodal SWE escalation & peer critic (+12.2 pp SWE-bench Pro vs 3.6-35B).",
    ),
    "minicpm-o-4.5": V4ModelSpec(
        key="minicpm-o-4.5",
        slot="live_omni",
        hf_repo_id="openbmb/MiniCPM-o-4_5",
        license_spdx="Apache-2.0",
        bf16_gb=18.0,
        hg4_gb=5.1,
        lease_mb=7600,
        modalities=("text", "image", "video", "audio_in", "speech_out"),
        notes="Full-duplex Omni-Flow live video+audio perception while speaking.",
    ),
    "qwen3-omni-30b-a3b": V4ModelSpec(
        key="qwen3-omni-30b-a3b",
        slot="live_omni",
        hf_repo_id="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        license_spdx="Apache-2.0",
        bf16_gb=60.0,
        hg4_gb=19.9,
        lease_mb=22800,
        modalities=("text", "image", "video", "audio_in", "speech_out"),
        notes="Tier-2 234ms first-packet Thinker-Talker MoE; SOTA on 32/36 AV benchmarks.",
    ),
    "flux2-klein-4b": V4ModelSpec(
        key="flux2-klein-4b",
        slot="image_gen",
        hf_repo_id="black-forest-labs/FLUX.2-klein-4B",
        license_spdx="Apache-2.0",
        bf16_gb=8.2,
        hg4_gb=3.8,
        lease_mb=5800,
        modalities=("text_to_image",),
        notes="4-step rectified flow 1024x1024 image generation in ~2.5s on RTX 4090.",
    ),
    "wan2.2-ti2v-5b": V4ModelSpec(
        key="wan2.2-ti2v-5b",
        slot="video_gen",
        hf_repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        license_spdx="Apache-2.0",
        bf16_gb=10.5,
        hg4_gb=2.8,
        lease_mb=16500,
        modalities=("text_to_video", "image_to_video"),
        notes="5B high-compression 16x16x4 VAE hybrid T2V+I2V at 720p (1280x704) 24fps on 1x 24 GB GPU.",
    ),
    "wan2.2-a14b-lightx2v": V4ModelSpec(
        key="wan2.2-a14b-lightx2v",
        slot="video_gen",
        hf_repo_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        license_spdx="Apache-2.0",
        bf16_gb=54.0,
        hg4_gb=15.2,
        lease_mb=20500,
        modalities=("text_to_video", "image_to_video"),
        notes="27B MoE (14B active) + LightX2V 4-step distillation for 720p 24fps video.",
    ),
    "ltx-2.3-22b": V4ModelSpec(
        key="ltx-2.3-22b",
        slot="video_gen",
        hf_repo_id="Lightricks/LTX-2.3-fp8",
        license_spdx="LTX-2-Community-under-10M",
        bf16_gb=44.0,
        hg4_gb=12.4,
        lease_mb=21500,
        modalities=("text_to_video", "image_to_video", "synced_audio_out"),
        notes="Distilled FP8/HG4 22B single-pass video + synchronized dialogue, SFX & ambient audio.",
    ),
    "qwen3-tts-1.7b": V4ModelSpec(
        key="qwen3-tts-1.7b",
        slot="tts",
        hf_repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        license_spdx="Apache-2.0",
        bf16_gb=3.6,
        hg4_gb=1.8,
        lease_mb=2600,
        modalities=("expressive_tts", "voice_design", "voice_clone"),
        notes="97ms first-packet streaming TTS with natural-language pitch, tone & emotion control.",
    ),
    "ace-step-1.5-xl": V4ModelSpec(
        key="ace-step-1.5-xl",
        slot="singing",
        hf_repo_id="ACE-Step/Ace-Step1.5",
        license_spdx="MIT",
        bf16_gb=9.4,
        hg4_gb=4.2,
        lease_mb=5600,
        modalities=("lyrics_to_song", "singing_voice", "instrumental"),
        notes="MIT 8-step turbo singing + music DiT (<4 GB VRAM, SongEval 8.09 > Suno v5).",
    ),
    "seed-vc": V4ModelSpec(
        key="seed-vc",
        slot="singing",
        hf_repo_id="Plachtaa/seed-vc",
        license_spdx="MIT",
        bf16_gb=1.2,
        hg4_gb=0.8,
        lease_mb=1400,
        modalities=("singing_timbre_transfer",),
        notes="Zero-shot F0/vibrato-preserving singing voice conversion into Clover's exact voice.",
    ),
}


_EXPRESSIVE_CUE_RE = re.compile(
    r"\[(?:sing|singing|hum|humming|melody|vibrato|whisper|excited|happy|sad|laugh|sigh|warm|dramatic|pitch:[^\]]+)\]",
    re.IGNORECASE,
)
_SINGING_CUE_RE = re.compile(
    r"(?:\[(?:sing|singing|melody|chorus|verse)\]|♪|♫)",
    re.IGNORECASE,
)


def route_voice_or_singing_0b(text: str, *, style_hint: str = "") -> dict[str, Any]:
    """Deterministic `0B` voice router selecting between:
      - `kokoro-82m` (`<60ms` ultra-low-latency neutral read speech)
      - `qwen3-tts-1.7b` (`101ms` expressive pitch/intonation/emotion speech)
      - `ace-step-1.5-xl+seed-vc` (true chromatic musical singing with vibrato in Clover's voice)
    """
    raw = str(text or "").strip()
    hint = str(style_hint or "").strip().lower()
    clean_text = _EXPRESSIVE_CUE_RE.sub("", raw).replace("♪", "").replace("♫", "").strip()
    cues = [m.group(0).strip("[]").lower() for m in _EXPRESSIVE_CUE_RE.finditer(raw)]

    is_singing = bool(
        _SINGING_CUE_RE.search(raw)
        or any(k in hint for k in ("sing", "song", "melody", "ballad", "rap", "chorus", "vocal", "lullaby"))
    )
    if is_singing:
        return {
            "mode": "singing",
            "engine": "ace-step-1.5-xl+seed-vc",
            "timbre_transfer": True,
            "lyrics_or_text": clean_text or raw,
            "style_prompt": style_hint or "melodic expressive vocals, clear pitch and vibrato, studio acoustic",
            "cues": cues,
        }

    is_expressive = bool(
        cues
        or any(k in hint for k in ("expressive", "pitch", "excited", "whisper", "warm", "emotional", "dramatic", "cheerful"))
        or "!" in raw
    )
    if is_expressive:
        return {
            "mode": "expressive_pitch_tts",
            "engine": "qwen3-tts-1.7b",
            "timbre_transfer": False,
            "lyrics_or_text": clean_text or raw,
            "style_prompt": style_hint or (f"Natural expressive voice with {', '.join(cues)}" if cues else "Warm expressive conversational pitch"),
            "cues": cues,
        }

    return {
        "mode": "fast_tts",
        "engine": "kokoro-82m",
        "timbre_transfer": False,
        "lyrics_or_text": clean_text or raw,
        "style_prompt": "neutral",
        "cues": [],
    }


def plan_qwen4_hg4_conversion_0b(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Deterministic `0B` conversion & memory-placement plan for `Qwen/Qwen4-35B-A3B` (`qwen4_moe`)."""
    tcfg = dict(raw_config.get("text_config") or raw_config)
    vcfg = dict(raw_config.get("vision_config") or {})
    mtype = str(raw_config.get("model_type") or tcfg.get("model_type") or "").lower()
    if "qwen4" not in mtype:
        raise ValueError(f"Expected qwen4_moe config, got model_type={mtype!r}")

    layer_types = list(tcfg.get("layer_types") or [])
    n_layers = int(tcfg.get("num_hidden_layers") or len(layer_types) or 40)
    n_linear = sum(1 for x in layer_types if x == "linear_attention")
    n_qsa = sum(1 for x in layer_types if x == "full_attention")

    ple_layers = list(tcfg.get("ple_layer_ids") or [2])
    ngram_vocab = int(tcfg.get("ngram_vocab_size_base") or 10_000_000)
    ple_dim = int(tcfg.get("ple_embed_dim") or tcfg.get("hidden_size") or 2048)
    # 10M * 2048 = 20.48B params -> mmap in host DDR5/NVMe in INT8/HG4 (0 bytes GPU VRAM!)
    ple_params_b = round((ngram_vocab * ple_dim * len(ple_layers)) / 1e9, 2)
    ple_host_mmap_gb = round((ngram_vocab * ple_dim * len(ple_layers) * 0.5625) / (1024**3), 2)

    hc_count = int(tcfg.get("hc_count") or 4)
    hc_lowrank = int(tcfg.get("hc_lowrank") or 256)
    qsa_budget = int(tcfg.get("indexer_budget") or 2048)
    n_kv = int(tcfg.get("num_key_value_heads") or 2)
    head_dim = int(tcfg.get("head_dim") or 256)

    # KV bytes per token across ONLY the 10 QSA layers (FP8 KV = 1 byte * 2(K,V) * 2 heads * 256 dim * 10 layers = 10,240 bytes/tok!)
    kv_bytes_per_tok_fp8 = n_qsa * 2 * n_kv * head_dim
    # And QSA active attention window is capped at `qsa_budget` (2,048 tokens) even at 1,048,576 context!

    return {
        "ok": True,
        "model_type": mtype,
        "num_layers": n_layers,
        "deltanet_layers": n_linear,
        "qsa_sparse_attention_layers": n_qsa,
        "qsa_indexer_budget_tokens": qsa_budget,
        "max_position_embeddings": int(tcfg.get("max_position_embeddings") or 1048576),
        "hyper_connections": {"streams": hc_count, "lowrank": hc_lowrank, "precision": "fp16_passthrough"},
        "ple_ngram_offload": {
            "layer_ids": ple_layers,
            "params_billions": ple_params_b,
            "placement": "host_ram_mmap_zero_gpu_vram",
            "host_mmap_gb_hg4": ple_host_mmap_gb,
            "gpu_vram_gb": 0.0,
        },
        "mtp_drafter": {
            "enabled": bool(tcfg.get("mtp_num_hidden_layers", 0)),
            "layers": int(tcfg.get("mtp_num_hidden_layers") or 0),
        },
        "vision_encoder": {
            "enabled": bool(vcfg),
            "depth": int(vcfg.get("depth") or 0),
            "temporal_patch_size": int(vcfg.get("temporal_patch_size") or 2),
        },
        "kv_bytes_per_token_fp8": kv_bytes_per_tok_fp8,
        "estimated_gpu_weights_gb_hg4": 19.5,
    }


def verify_v4_catalog_licenses_0b() -> list[str]:
    """Ensure every model in `V4_MODEL_CATALOG` satisfies Gate G5 commercial-safe licensing."""
    violations: list[str] = []
    for key, spec in V4_MODEL_CATALOG.items():
        if spec.license_spdx.strip().lower() not in COMMERCIAL_SAFE_MODEL_LICENSES:
            violations.append(f"{key}: disallowed license {spec.license_spdx!r}")
    return violations
