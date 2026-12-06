"""Bioacoustic & Animal Vocalization Sense Organ (`sense_bioacoustic.py`).

Grounded in bioacoustics literature & `AGENTS.md` epistemic discipline (`Reality -> Knowledge -> Discernment -> Action`):
  1. **Zero-Hallucination Scientific Schema**: Separates measured `acoustics` (`f0_hz`, `hnr_db`,
     `calls_per_sec`, `spectral_centroid_hz`, `rms_db`, `arousal`) from probabilistic `taxon` /
     `call_type` / `context_hint` classifications (`AST-AudioSet` BSD-3 + optional CLAP zero-shot).
  2. **Non-Anthropomorphic Integrity Guard (`check_bioacoustic_anthropomorphism_0b`)**: Prevents
     fabricating fake English "Dr. Dolittle" sentences from animal sounds while preserving genuine
     behavioral context (alarm/territorial, contact/greeting, begging/food solicitation, song, purr, distress).
"""

from __future__ import annotations

import math
import re
from typing import Any
import numpy as np

_ANIMAL_AUDIOSET_KEYWORDS: dict[str, tuple[str, str]] = {
    "dog": ("Canis familiaris (Dog)", "vocalization"),
    "bark": ("Canis familiaris (Dog)", "bark"),
    "yip": ("Canis familiaris (Dog)", "yip / high-pitch contact"),
    "howl": ("Canis familiaris (Dog)", "howl / long-range contact"),
    "growl": ("Canis familiaris (Dog)", "growl / agonistic warning"),
    "whimper": ("Canis familiaris (Dog)", "whimper / distress-solicitation"),
    "cat": ("Felis catus (Cat)", "vocalization"),
    "meow": ("Felis catus (Cat)", "meow / human-directed solicitation"),
    "purr": ("Felis catus (Cat)", "purr / low-arousal affiliative"),
    "hiss": ("Felis catus (Cat)", "hiss / defensive warning"),
    "caterwaul": ("Felis catus (Cat)", "caterwaul / territorial-estrus"),
    "bird": ("Aves (Bird)", "avian vocalization"),
    "bird vocalization": ("Aves (Bird)", "bird call / song"),
    "chirp": ("Aves (Bird)", "contact / social chirp"),
    "tweet": ("Aves (Bird)", "short contact note"),
    "squawk": ("Aves (Bird)", "alarm / agitation squawk"),
    "crow": ("Corvus (Crow)", "caw / territorial-social call"),
    "caw": ("Corvus (Crow)", "caw / social-alert call"),
    "coo": ("Columbidae (Pigeon/Dove)", "coo / territorial-courtship"),
    "owl": ("Strigiformes (Owl)", "hoot / territorial call"),
    "rooster": ("Gallus gallus (Rooster/Fowl)", "crow / territorial display"),
    "duck": ("Anatidae (Duck)", "quack / social contact"),
    "frog": ("Anura (Frog/Toad)", "advertisement / chorus call"),
    "whale": ("Cetacea (Whale)", "click / coda / song"),
    "dolphin": ("Delphinidae (Dolphin)", "whistle / echolocation click"),
    "monkey": ("Primates (Monkey)", "social / alarm call"),
    "cattle": ("Bos taurus (Cattle)", "low / contact call"),
    "horse": ("Equus caballus (Horse)", "neigh / whinny contact"),
    "goat": ("Capra hircus (Goat)", "bleat / contact call"),
    "sheep": ("Ovis aries (Sheep)", "bleat / contact call"),
    "bee": ("Hymenoptera (Bee/Insect)", "wingbeat buzz"),
    "cricket": ("Gryllidae (Cricket)", "stridulation chirp"),
}

_CALL_CONTEXT_HINTS: dict[str, str] = {
    "bark": "alert, territorial boundary signaling, or play-solicitation depending on cadence & arousal",
    "yip": "high-arousal excitement, startle, or juvenile contact seeking",
    "howl": "long-distance social contact or separation vocalization",
    "growl": "defensive warning, resource guarding, or play-growl",
    "whimper": "appeasement, mild distress, or attention/care solicitation",
    "meow": "human-directed attention, greeting, or food/door solicitation (adult cats rarely meow at other cats)",
    "purr": "contentment/affiliative state (occasionally self-soothing under stress)",
    "hiss": "defensive distance-increasing warning",
    "bird call / song": "territorial advertisement, mate attraction (song), or flock contact/alarm (short calls)",
    "contact / social chirp": "flock cohesion, foraging contact, or begging call",
    "alarm / agitation squawk": "predator mobbing, startle, or territorial agitation",
    "caw / territorial-social call": "social recruitment, foraging alert, or mobbing signal",
}

_FAKE_DOLITTLE_QUOTE_RE = re.compile(
    r'(?i)\b(?:your\s+(?:dog|cat|bird|pet)\s+(?:literally\s+)?(?:said|says|is\s+saying|told\s+me))\s*[:,-]?\s*["“][^"”]{12,}["”]'
)


def extract_bioacoustic_physics_0b(pcm: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Deterministic `0B` numpy bioacoustic signal telemetry (`F0`, `HNR`, bout cadence, centroid, arousal)."""
    sr = max(8000, int(sample_rate or 16000))
    sig = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if sig.size < int(0.08 * sr):
        return {
            "duration_sec": round(sig.size / sr, 3),
            "rms_db": -80.0,
            "f0_hz": 0.0,
            "hnr_db": 0.0,
            "spectral_centroid_hz": 0.0,
            "calls_per_sec": 0.0,
            "arousal": "silent",
        }

    peak = float(np.max(np.abs(sig)))
    if peak > 1.5:
        sig = sig / 32768.0
    rms = float(np.sqrt(np.mean(sig * sig) + 1e-12))
    rms_db = round(20.0 * math.log10(max(rms, 1e-6)), 1)
    if rms < 0.004:
        return {
            "duration_sec": round(sig.size / sr, 3),
            "rms_db": rms_db,
            "f0_hz": 0.0,
            "hnr_db": 0.0,
            "spectral_centroid_hz": 0.0,
            "calls_per_sec": 0.0,
            "arousal": "silent",
        }

    # Frame-wise RMS envelope (20ms frames, 10ms hop) for bout/call cadence
    win = max(64, int(0.02 * sr))
    hop = max(32, int(0.01 * sr))
    n_frames = max(1, 1 + (sig.size - win) // hop)
    idx = np.arange(win)[None, :] + (np.arange(n_frames)[:, None] * hop)
    idx = np.clip(idx, 0, sig.size - 1)
    frames = sig[idx]
    env = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thr = max(0.008, float(np.percentile(env, 35)) * 1.9)
    active = env > thr
    rises = int(np.sum((~active[:-1]) & active[1:])) + (1 if active[0] else 0)
    dur_sec = max(0.1, sig.size / sr)
    calls_per_sec = round(rises / dur_sec, 2)

    # Autocorrelation F0 + HNR on loudest voiced/harmonic 40ms segment (75 Hz .. 3500 Hz covering dogs, cats & songbirds!)
    best_i = int(np.argmax(env)) * hop
    seg = sig[best_i : min(sig.size, best_i + int(0.05 * sr))]
    seg = seg - float(np.mean(seg))
    f0_hz = 0.0
    hnr_db = 0.0
    if seg.size >= 128:
        corr = np.correlate(seg, seg, mode="full")[seg.size - 1 :]
        r0 = float(corr[0]) + 1e-12
        min_lag = max(2, int(sr / 3600.0))
        max_lag = min(seg.size - 2, int(sr / 70.0))
        if max_lag > min_lag:
            sub = corr[min_lag:max_lag]
            pk_off = int(np.argmax(sub))
            r_max = float(sub[pk_off]) / r0
            r_clamped = max(0.01, min(0.995, r_max))
            if r_max > 0.18:
                f0_hz = round(sr / float(min_lag + pk_off), 1)
            hnr_db = round(10.0 * math.log10(r_clamped / max(1e-4, 1.0 - r_clamped)), 1)

    # Spectral centroid via FFT
    spec = np.abs(np.fft.rfft(sig[: min(sig.size, sr * 4)] * np.hanning(min(sig.size, sr * 4))))
    freqs = np.fft.rfftfreq(min(sig.size, sr * 4), d=1.0 / sr)
    spec_sum = float(np.sum(spec)) + 1e-12
    centroid_hz = round(float(np.sum(freqs * spec) / spec_sum), 1)

    # Morton's motivation-structural & mammalian arousal rules (pitch + call rate + harshness/low HNR)
    arousal_score = 0
    if calls_per_sec >= 2.2:
        arousal_score += 2
    elif calls_per_sec >= 1.0:
        arousal_score += 1
    if f0_hz >= 650.0 or centroid_hz >= 2200.0:
        arousal_score += 1
    if hnr_db < 3.5 and rms_db > -26.0:
        arousal_score += 1
    arousal = "high" if arousal_score >= 3 else ("moderate" if arousal_score >= 1 else "low_calm")

    return {
        "duration_sec": round(dur_sec, 2),
        "rms_db": rms_db,
        "f0_hz": f0_hz,
        "hnr_db": hnr_db,
        "spectral_centroid_hz": centroid_hz,
        "calls_per_sec": calls_per_sec,
        "arousal": arousal,
    }


def classify_bioacoustic_events(
    pcm: np.ndarray,
    sample_rate: int,
    *,
    ast_classifier: Any | None = None,
    min_animal_score: float = 0.22,
) -> dict[str, Any]:
    """Run AST-AudioSet (`MIT/ast-finetuned-audioset-10-10-0.4593`, BSD-3) + `0B` physics on audio."""
    acoustics = extract_bioacoustic_physics_0b(pcm, sample_rate)
    if acoustics["arousal"] == "silent" or ast_classifier is None:
        return {"detected": False, "acoustics": acoustics}

    sig = np.asarray(pcm, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(sig))) if sig.size else 0.0
    if peak > 1.5:
        sig = sig / 32768.0

    # Resample linearly to 16 kHz if needed for AST
    sr = int(sample_rate or 16000)
    if sr != 16000 and sig.size > 16:
        new_n = max(160, int(round(sig.size * 16000.0 / sr)))
        sig = np.interp(
            np.linspace(0.0, 1.0, new_n, endpoint=False),
            np.linspace(0.0, 1.0, sig.size, endpoint=False),
            sig,
        ).astype(np.float32)

    try:
        preds = ast_classifier({"array": sig, "sampling_rate": 16000}, top_k=8)
    except Exception as exc:
        return {"detected": False, "acoustics": acoustics, "error": str(exc)[:160]}

    matched_taxon = ""
    matched_call = ""
    best_score = 0.0
    raw_animal_hits: list[dict[str, Any]] = []
    speech_score = 0.0

    for item in preds or []:
        lbl = str(item.get("label") or "").strip()
        lbl_lc = lbl.lower()
        sc = float(item.get("score") or 0.0)
        if "speech" in lbl_lc or "conversation" in lbl_lc or "narration" in lbl_lc:
            speech_score = max(speech_score, sc)
        for kw, (taxon, call_kind) in _ANIMAL_AUDIOSET_KEYWORDS.items():
            if kw in lbl_lc:
                raw_animal_hits.append({"label": lbl, "score": round(sc, 3), "taxon": taxon, "call_type": call_kind})
                # Prefer specific call type ('bark', 'meow', 'purr', 'chirp') over generic 'Animal' / 'Domestic animals'
                specificity_bonus = 0.05 if kw not in ("dog", "cat", "bird") else 0.0
                if sc + specificity_bonus > best_score:
                    best_score = sc
                    matched_taxon = taxon
                    matched_call = call_kind
                break

    if not raw_animal_hits or best_score < float(min_animal_score):
        return {"detected": False, "speech_score": round(speech_score, 3), "acoustics": acoustics}

    # Refine purr vs meow / bark vs whimper with 0B physics when generic dog/cat label topped
    if "Felis catus" in matched_taxon and matched_call == "vocalization":
        matched_call = "purr / low-arousal affiliative" if (0 < acoustics["f0_hz"] < 140) else "meow / human-directed solicitation"
    elif "Canis familiaris" in matched_taxon and matched_call == "vocalization":
        matched_call = "whimper / distress-solicitation" if acoustics["f0_hz"] > 750 else "bark"

    base_call_key = matched_call.split("/")[0].strip()
    ctx_hint = _CALL_CONTEXT_HINTS.get(matched_call) or _CALL_CONTEXT_HINTS.get(
        base_call_key,
        "context-dependent animal vocalization; interpret alongside body posture and environment",
    )
    return {
        "detected": True,
        "taxon": matched_taxon,
        "taxon_confidence": round(best_score, 3),
        "call_type": matched_call,
        "context_hint": ctx_hint,
        "speech_overlap_score": round(speech_score, 3),
        "top_bioacoustic_labels": raw_animal_hits[:4],
        "acoustics": acoustics,
        "epistemic_note": (
            "Grounded bioacoustic classification (AST-AudioSet + signal acoustics: F0, HNR, cadence, arousal). "
            "Report species/taxon, call category, arousal, and likely behavioral context honestly — never fabricate literal human sentences."
        ),
    }


def check_bioacoustic_anthropomorphism_0b(reply_text: str, bio_obs: dict[str, Any] | None) -> list[str]:
    """Deterministic `0B` gate preventing fabricated 'Dr. Dolittle' literal quotes when reporting animal audio."""
    if not bio_obs or not bio_obs.get("detected") or not reply_text:
        return []
    if _FAKE_DOLITTLE_QUOTE_RE.search(reply_text):
        return [
            "[Outcome Gate — Bioacoustic Epistemic Integrity]: Do NOT invent literal quoted human sentences "
            "claiming an animal 'said' specific words. Report the measured acoustic evidence (pitch Hz, call rate, HNR, arousal), "
            "detected taxon/call type, and probabilistic behavioral context honestly."
        ]
    return []
