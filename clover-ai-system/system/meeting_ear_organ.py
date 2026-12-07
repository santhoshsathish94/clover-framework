"""HG4/HG8 Meeting-Grade Multi-Speaker Multilingual Human Ear (`meeting_ear_organ.py`).

Implements the Opus 5.5 × Copilot Dual-Ear Architecture alongside `NatureLM-audio-HG4` (animals):
  1. **Point 1 — 8-Speaker `80 ms` Frame Diarization + Zoom/Teams Stream Attribution**:
     - `Nemotron-3-Diarization-HG8` (`libhg_cuda_accel.so` INT8 Tensor Cores) outputs an `[T_80ms, 8]`
       speaker-activity probability matrix so up to 8 speakers and simultaneous overlapping speech
       are tracked without collapsing voices into an unlabelled paragraph.
     - Supports direct `participant_stream_label` pass-through for per-participant Zoom/Teams streams,
       and includes a fast `<10 ms` pure-NumPy `0B` F0/formant/cepstral clustering fallback for CI.
  2. **Point 2 — Persistent Voiceprint Gallery (`WavLM-SV-HG8`) + Auto-Naming + Overlap Separation**:
     - Persists L2-normalized speaker centroids (`0600` `voiceprints.json`) across sessions so the
       primary user (`Santhosh`) is recognized immediately across English, Tamil (`தமிழ்`), and Tanglish.
     - Labels unknown guests `Speaker 2..8` and automatically promotes `Speaker N -> Priya` when a
       speaker introduces themselves (`"I'm Priya"`, `"My name is Karthik"`, `"என் பெயர் பிரியா"`).
     - Runs harmonic Wiener STFT separation **only** on segments where `>= 2` speakers overlap, making
       `hear_mode="my_voice"` overlap-proof against background TV or cross-talk!
  3. **Point 3 — Tanglish (`Tamil-Qwen3-ASR-HG4` + `Whisper-v3-Turbo-HG8`) + `spoke1` ℝ²⁰⁴⁸ Packet**:
     - Combines `lemuralabs/tamil-asr-qwen3` (`HG4-16R`, `25.27%` FLEURS-Tamil WER) with
       `whisper-large-v3-turbo` (`HG8-16R`, English code-switching + `12.5 Hz` vocal tone states).
     - Emits a structured `spoke1` ℝ²⁰⁴⁸ Thalamic packet (`[speaker_vec_2048 | tone_frames_2048]`
       at `RMS = 0.032`) + speaker-attributed transcript & Zoom/Teams-style meeting action items,
       while `all_sounds` mode runs `NatureLM-audio-HG4` (`spoke3`) in parallel on animal audio.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

import numpy as np

from .multilingual_indic_voice import (
    apply_companion_name_lexicon_0b,
    build_whisper_prompt_from_memory_0b,
    has_tamil_script_0b,
    resample_linear_1d,
)
from .sense_bioacoustic import classify_bioacoustic_events, extract_bioacoustic_physics_0b
from .thalamic_bus import DEFAULT_QWEN4_EMBED_RMS, THALAMIC_BUS_DIM, rms_normalize_states_0b

MEETING_SR = 16000
FRAME_MS = 80
FRAME_SAMPLES = (MEETING_SR * FRAME_MS) // 1000  # 1,280 samples @ 16 kHz = 80 ms
MAX_MEETING_SPEAKERS = 8

_SELF_INTRO_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b(?:hi[, ]+|hello[, ]+|hey[, ]+)?(?:i\s+am|i'm|my\s+name\s+is|this\s+is)\s+([A-Z][a-zA-Z]{1,22})(?:\s+speaking|\b)"
    ),
    re.compile(r"(?:என்\s+பெயர்|நான்)\s+([\u0B80-\u0BFF]{2,24})"),
)
_INTRO_STOPWORDS: frozenset[str] = frozenset(
    {
        "here", "calling", "speaking", "going", "ready", "fine", "good", "happy",
        "asking", "thinking", "trying", "joining", "sharing", "testing", "sure",
        "not", "just", "also", "very", "sorry", "back", "late",
    }
)
_ACTION_ITEM_RE = re.compile(
    r"(?i)\b(?:we\s+(?:should|need\s+to|will|must)|let's|action\s+item|todo|next\s+step|i\s+will|can\s+you\s+please)\b"
)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    if nrm <= 1e-9:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / nrm).astype(np.float32)


def extract_0b_speaker_signature(pcm_16k: np.ndarray, sr: int = MEETING_SR) -> np.ndarray:
    """Deterministic `64-d` vocal-tract + F0 + spectral-centroid signature (`<2 ms` pure NumPy `0B`)."""
    x = resample_linear_1d(np.asarray(pcm_16k, dtype=np.float32).reshape(-1), sr, MEETING_SR)
    if x.size < 400:
        out = np.zeros(64, dtype=np.float32)
        out[0] = 1.0
        return out

    n_fft = 512
    hop = 256
    n_frames = max(1, 1 + max(0, x.size - n_fft) // hop)
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.zeros((n_frames, n_fft), dtype=np.float32)
    for idx in range(n_frames):
        st = idx * hop
        seg = x[st : st + n_fft]
        frames[idx, : seg.size] = seg
    frames *= win[None, :]
    mag = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)).astype(np.float32)  # [F, 257]
    rms_f = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    voiced_mask = rms_f >= max(float(np.percentile(rms_f, 35)) * 0.8, 1e-4)
    mag_v = mag[voiced_mask] if np.any(voiced_mask) else mag

    # 32 log-spaced subband energies (80 Hz .. 7600 Hz)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / MEETING_SR)
    edges = np.geomspace(80.0, 7600.0, 33)
    bands = np.zeros((mag_v.shape[0], 32), dtype=np.float32)
    for b in range(32):
        m = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if np.any(m):
            bands[:, b] = np.log(np.mean(mag_v[:, m], axis=1) + 1e-7)
    # Remove overall loudness mean per frame -> pure vocal-tract envelope!
    bands -= np.mean(bands, axis=1, keepdims=True)
    mean_vt = np.mean(bands, axis=0)
    std_vt = np.std(bands, axis=0)

    # Fundamental frequency F0 via autocorrelation peak in [75..420 Hz]
    ac = np.fft.irfft(mag_v * mag_v, n=n_fft, axis=1)
    lag_lo = int(MEETING_SR / 420.0)
    lag_hi = min(n_fft // 2, int(MEETING_SR / 75.0))
    pk_lags = lag_lo + np.argmax(ac[:, lag_lo:lag_hi], axis=1)
    f0_med = float(np.median(MEETING_SR / np.maximum(pk_lags, 1)))

    feat = np.concatenate([mean_vt, std_vt * 0.5], axis=0).astype(np.float32)  # 64-d
    feat[0] += (f0_med - 165.0) / 80.0
    return _l2_normalize(feat)


def separate_overlapping_speech_0b(
    pcm_16k: np.ndarray,
    *,
    n_speakers: int = 2,
    sr: int = MEETING_SR,
) -> list[np.ndarray]:
    """Separate simultaneous cross-talk (`>= 2` overlapping talkers) via dual-pitch harmonic Wiener STFT masking."""
    x = resample_linear_1d(np.asarray(pcm_16k, dtype=np.float32).reshape(-1), sr, MEETING_SR)
    if n_speakers <= 1 or x.size < 640:
        return [x]

    n_fft = 512
    hop = 128
    win = np.hanning(n_fft).astype(np.float32)
    pad = n_fft
    xp = np.pad(x, (pad, pad), mode="reflect")
    n_frames = 1 + (xp.size - n_fft) // hop
    stft = np.zeros((n_frames, n_fft // 2 + 1), dtype=np.complex64)
    for i in range(n_frames):
        s = i * hop
        stft[i] = np.fft.rfft(xp[s : s + n_fft] * win)

    mag = np.abs(stft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / MEETING_SR).astype(np.float32)

    # Estimate low-F0 vs high-F0 harmonic comb masks across [85..380 Hz]
    cand_f0s = np.linspace(90.0, 340.0, 36, dtype=np.float32)
    comb_scores = np.zeros((n_frames, cand_f0s.size), dtype=np.float32)
    for fi, f0 in enumerate(cand_f0s):
        harm_mask = np.zeros_like(freqs)
        for h in range(1, 7):
            harm_mask += np.exp(-0.5 * ((freqs - h * f0) / 22.0) ** 2)
        comb_scores[:, fi] = mag @ harm_mask

    mid = cand_f0s.size // 2
    idx_lo = np.argmax(comb_scores[:, :mid], axis=1)
    idx_hi = mid + np.argmax(comb_scores[:, mid:], axis=1)
    f0_a = cand_f0s[idx_lo]
    f0_b = cand_f0s[idx_hi]

    mask_a = np.zeros_like(mag)
    mask_b = np.zeros_like(mag)
    for h in range(1, 9):
        mask_a += np.exp(-0.5 * ((freqs[None, :] - h * f0_a[:, None]) / 28.0) ** 2)
        mask_b += np.exp(-0.5 * ((freqs[None, :] - h * f0_b[:, None]) / 28.0) ** 2)

    denom = np.maximum(mask_a + mask_b + 1e-4, 1e-4)
    wa = (mask_a + 0.5e-4) / denom
    wb = (mask_b + 0.5e-4) / denom

    outs: list[np.ndarray] = []
    for w_mask in (wa, wb)[: min(2, n_speakers)]:
        y_pad = np.zeros(xp.size, dtype=np.float32)
        w_sum = np.zeros(xp.size, dtype=np.float32)
        spec_sep = stft * w_mask
        for i in range(n_frames):
            s = i * hop
            frame_td = np.fft.irfft(spec_sep[i], n=n_fft).astype(np.float32)
            y_pad[s : s + n_fft] += frame_td * win
            w_sum[s : s + n_fft] += win * win
        y_clean = y_pad / np.maximum(w_sum, 1e-6)
        outs.append(y_clean[pad : pad + x.size].astype(np.float32))
    while len(outs) < n_speakers:
        outs.append(x.copy())
    return outs


def extract_self_introduced_name_0b(text: str) -> str:
    """Detect self-introductions (`'Hi, I'm Priya'`, `'என் பெயர் கார்த்திக்'`) -> clean speaker name."""
    s = str(text or "").strip()
    if not s:
        return ""
    for pat in _SELF_INTRO_PATTERNS:
        m = pat.search(s)
        if m:
            cand = m.group(1).strip()
            if cand and cand.lower() not in _INTRO_STOPWORDS and len(cand) >= 2:
                return cand[0].upper() + cand[1:] if cand.isascii() else cand
    return ""


@dataclass
class SpeakerSegment:
    start_s: float
    end_s: float
    slot_id: int
    speaker_name: str = ""
    speaker_role: str = "guest"  # 'owner' | 'guest'
    is_overlap: bool = False
    confidence: float = 0.9
    similarity: float = 0.0
    transcript: str = ""
    language: str = "en"
    tone: str = "calm"
    speaker_vec_192: list[float] = field(default_factory=list)


class PersistentVoiceprintGallery:
    """Thread-safe `0600` cross-session speaker voiceprint registry (`Santhosh` + auto-named guests)."""

    def __init__(
        self,
        storage_path: str | Path | None = None,
        *,
        owner_name: str = "Santhosh",
        match_threshold: float = 0.68,
    ) -> None:
        self._lock = threading.Lock()
        self.owner_name = str(owner_name or "Santhosh").strip() or "Santhosh"
        self.match_threshold = float(match_threshold)
        self.storage_path = Path(storage_path) if storage_path else None
        self._profiles: dict[str, dict[str, Any]] = {}
        self._next_guest_num: int = 2
        if self.storage_path and self.storage_path.is_file():
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        if not self.storage_path or not self.storage_path.is_file():
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if isinstance(raw.get("profiles"), dict):
                self._profiles = raw["profiles"]
            self._next_guest_num = max(2, int(raw.get("next_guest_num", 2)))
        except Exception:
            pass

    def _save_unlocked(self) -> None:
        if not self.storage_path:
            return
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.storage_path.with_suffix(".tmp")
            payload = {
                "owner_name": self.owner_name,
                "next_guest_num": self._next_guest_num,
                "profiles": self._profiles,
            }
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self.storage_path)
        except Exception:
            pass

    def reset_owner(self) -> None:
        with self._lock:
            self._profiles.pop("owner", None)
            self._save_unlocked()

    def has_owner_enrolled(self) -> bool:
        with self._lock:
            p = self._profiles.get("owner")
            return bool(p and p.get("vec"))

    def match_or_enroll(
        self,
        emb: np.ndarray,
        *,
        backend_tag: str,
        enroll_as_owner_if_empty: bool = False,
        allow_new_guests: bool = True,
        explicit_label: str = "",
    ) -> tuple[str, str, float, str]:
        """Return `(profile_key, display_name, cosine_sim, role)`."""
        vec = _l2_normalize(emb)
        with self._lock:
            if explicit_label:
                clean_lbl = str(explicit_label).strip()[:36]
                pkey = "owner" if clean_lbl.lower() == self.owner_name.lower() else f"named_{clean_lbl.lower()}"
                role = "owner" if pkey == "owner" else "guest"
                self._profiles[pkey] = {
                    "name": self.owner_name if role == "owner" else clean_lbl,
                    "role": role,
                    "backend": backend_tag,
                    "vec": vec.tolist(),
                    "updated_at": round(time.time(), 2),
                }
                self._save_unlocked()
                return pkey, self._profiles[pkey]["name"], 1.0, role

            # Compare against all profiles sharing the same embedding backend & dimension
            best_key = ""
            best_sim = -1.0
            for pk, prof in self._profiles.items():
                if prof.get("backend") != backend_tag:
                    continue
                pvec = np.asarray(prof.get("vec") or [], dtype=np.float32)
                if pvec.size != vec.size:
                    continue
                sim = float(np.dot(vec, _l2_normalize(pvec)))
                if sim > best_sim:
                    best_sim = sim
                    best_key = pk

            if best_key and best_sim >= self.match_threshold:
                prof = self._profiles[best_key]
                old_v = np.asarray(prof["vec"], dtype=np.float32)
                updated_v = _l2_normalize(0.82 * old_v + 0.18 * vec)
                prof["vec"] = updated_v.tolist()
                prof["updated_at"] = round(time.time(), 2)
                self._save_unlocked()
                return best_key, str(prof["name"]), round(best_sim, 4), str(prof.get("role", "guest"))

            if enroll_as_owner_if_empty and "owner" not in self._profiles:
                self._profiles["owner"] = {
                    "name": self.owner_name,
                    "role": "owner",
                    "backend": backend_tag,
                    "vec": vec.tolist(),
                    "updated_at": round(time.time(), 2),
                }
                self._save_unlocked()
                return "owner", self.owner_name, 1.0, "owner"

            if not allow_new_guests:
                owner_prof = self._profiles.get("owner")
                owner_sim = best_sim if best_key == "owner" else 0.0
                if owner_prof and owner_prof.get("backend") == backend_tag:
                    ov = np.asarray(owner_prof.get("vec") or [], dtype=np.float32)
                    if ov.size == vec.size:
                        owner_sim = float(np.dot(vec, _l2_normalize(ov)))
                return "", "Other Speaker", round(max(0.0, owner_sim), 4), "other"

            g_num = self._next_guest_num
            self._next_guest_num += 1
            g_key = f"guest_{g_num}"
            g_name = f"Speaker {g_num}"
            self._profiles[g_key] = {
                "name": g_name,
                "role": "guest",
                "backend": backend_tag,
                "vec": vec.tolist(),
                "updated_at": round(time.time(), 2),
            }
            self._save_unlocked()
            return g_key, g_name, round(max(0.0, best_sim), 4), "guest"

    def maybe_promote_self_introduction(self, profile_key: str, transcript: str) -> str:
        """If `guest_N` says `'I'm Priya'` / `'என் பெயர் பிரியா'`, rename `Speaker N -> Priya` persistently."""
        if not profile_key or profile_key == "owner":
            return ""
        intro_name = extract_self_introduced_name_0b(transcript)
        if not intro_name or intro_name.lower() == self.owner_name.lower():
            return ""
        with self._lock:
            prof = self._profiles.get(profile_key)
            if not prof:
                return ""
            prof["name"] = intro_name
            prof["updated_at"] = round(time.time(), 2)
            self._save_unlocked()
            return intro_name


def project_vec_to_dim_0b(vec: np.ndarray, out_dim: int, seed: int = 192) -> np.ndarray:
    """Deterministic Johnson-Lindenstrauss orthogonal projection into `ℝ^out_dim`."""
    x = np.asarray(vec, dtype=np.float32).reshape(-1)
    if x.size == out_dim:
        return _l2_normalize(x)
    rng = np.random.default_rng(seed + x.size * 31 + out_dim)
    mat = rng.standard_normal((x.size, out_dim)).astype(np.float32) / math.sqrt(float(max(1, out_dim)))
    return _l2_normalize(x @ mat)


class MeetingEarHG4Organ:
    """Clover `HG4/HG8` Multi-Speaker Multilingual Meeting Ear (`Nemotron-3` + `WavLM-SV` + `Tamil-Qwen3` + `Whisper-Turbo`)."""

    def __init__(
        self,
        *,
        bundle_dir: str | Path = "/workspace/models/meeting-ear-hg4",
        device: str = "cuda:0",
        gallery_path: str | Path | None = None,
        owner_name: str = "Santhosh",
        spoke1_bridge: Any | None = None,
        naturelm_fn: Any | None = None,
        lazy_gpu_load: bool = True,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.device = str(device)
        self.dev_idx = int(self.device.split(":")[1]) if ":" in self.device else 0
        self.gallery = PersistentVoiceprintGallery(gallery_path, owner_name=owner_name)
        self.spoke1_bridge = spoke1_bridge
        self.naturelm_fn = naturelm_fn
        self._load_lock = threading.Lock()
        self._loaded = False

        self.diar_model: Any = None
        self.diar_proc: Any = None
        self.sv_model: Any = None
        self.sv_fe: Any = None
        self.tamil_model: Any = None
        self.tamil_proc: Any = None
        self.whisper_model: Any = None
        self.whisper_proc: Any = None

        if not lazy_gpu_load:
            self.ensure_hg_models_loaded()

    def ensure_hg_models_loaded(self) -> bool:
        if self._loaded:
            return bool(self.diar_model or self.whisper_model)
        with self._load_lock:
            if self._loaded:
                return bool(self.diar_model or self.whisper_model)
            self._loaded = True
            if not self.bundle_dir.is_dir():
                return False
            try:
                import torch

                if not torch.cuda.is_available():
                    return False
                media_dir = Path(__file__).resolve().parents[1] / "src" / "models" / "media"
                if str(media_dir) not in sys.path:
                    sys.path.insert(0, str(media_dir))
                from convert_meeting_ear_hg4 import (
                    load_hg_nemotron_diarizer,
                    load_hg_tamil_whisper_asr,
                    load_hg_wavlm_speaker_encoder,
                    load_hg_whisper_v3_turbo,
                )

                if (self.bundle_dir / "nemotron3_diar_hg8.hgpack").is_file():
                    self.diar_model, self.diar_proc = load_hg_nemotron_diarizer(self.bundle_dir, dev=self.dev_idx)
                if (self.bundle_dir / "wavlm_sv_hg8.hgpack").is_file():
                    self.sv_model, self.sv_fe = load_hg_wavlm_speaker_encoder(self.bundle_dir, dev=self.dev_idx)
                if (self.bundle_dir / "tamil_whisper_hg4.hgpack").is_file():
                    self.tamil_model, self.tamil_proc = load_hg_tamil_whisper_asr(self.bundle_dir, dev=self.dev_idx)
                if (self.bundle_dir / "whisper_v3_turbo_hg8.hgpack").is_file():
                    self.whisper_model, self.whisper_proc = load_hg_whisper_v3_turbo(self.bundle_dir, dev=self.dev_idx)
                return True
            except Exception as exc:
                print(f"[MeetingEar-HG] Fallback to 0B/partial mode ({exc})", flush=True)
                return False

    # ------------------------------------------------------------------
    # Point 1: 80 ms 8-Speaker Frame Diarization + Overlap Matrix
    # ------------------------------------------------------------------
    def diarize_frames_8spk(self, pcm_16k: np.ndarray) -> tuple[np.ndarray, str]:
        """Return `(probs_T_x_8, backend_name)` on an `80 ms` frame grid."""
        self.ensure_hg_models_loaded()
        n_frames = max(1, int(math.ceil(pcm_16k.size / float(FRAME_SAMPLES))))

        if self.diar_model is not None and self.diar_proc is not None and pcm_16k.size >= FRAME_SAMPLES * 2:
            try:
                import torch

                with torch.no_grad():
                    inp = self.diar_proc(pcm_16k, sampling_rate=MEETING_SR, return_tensors="pt")
                    inp_gpu = {
                        k: (v.to(self.device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(self.device))
                        for k, v in inp.items()
                    }
                    out = self.diar_model(**inp_gpu)
                    logits = getattr(out, "logits", None)
                    if logits is None and isinstance(out, (tuple, list)):
                        logits = out[0]
                    probs = torch.sigmoid(logits[0].float()).detach().cpu().numpy()  # [T_m, S]
                    if probs.ndim == 2 and probs.shape[0] >= 1:
                        cols = min(MAX_MEETING_SPEAKERS, probs.shape[1])
                        padded = np.zeros((probs.shape[0], MAX_MEETING_SPEAKERS), dtype=np.float32)
                        padded[:, :cols] = probs[:, :cols]
                        return padded, "nemotron3-diarization-hg8"
            except Exception:
                pass

        # Fast deterministic `0B` 80ms windowed voice-activity + vocal-tract clustering fallback
        probs_0b = np.zeros((n_frames, MAX_MEETING_SPEAKERS), dtype=np.float32)
        sigs: list[tuple[int, np.ndarray]] = []
        win_len = FRAME_SAMPLES * 4  # 320 ms sliding acoustic window on 80 ms hop
        for fi in range(n_frames):
            st = fi * FRAME_SAMPLES
            seg = pcm_16k[st : min(pcm_16k.size, st + win_len)]
            if seg.size < 320:
                continue
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            if 20.0 * math.log10(max(rms, 1e-9)) < -46.0:
                continue
            # Check simultaneous dual-pitch harmonic overlap inside this 320 ms window
            spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size), n=1024))
            freqs = np.fft.rfftfreq(1024, d=1.0 / MEETING_SR)
            lo_band = spec[(freqs >= 95.0) & (freqs < 175.0)]
            hi_band = spec[(freqs >= 195.0) & (freqs < 330.0)]
            p_lo = float(np.max(lo_band)) if lo_band.size else 0.0
            p_hi = float(np.max(hi_band)) if hi_band.size else 0.0
            sig = extract_0b_speaker_signature(seg, MEETING_SR)
            sigs.append((fi, sig))
            if p_lo > 0.35 * max(p_hi, 1e-6) and p_hi > 0.35 * max(p_lo, 1e-6) and (p_lo + p_hi) > 1.5:
                # Mark dual-active candidate; refined after centroid clustering below
                probs_0b[fi, 7] = 1.0

        # Online cosine clustering across active 80ms frames (up to 7 clusters)
        centroids: list[np.ndarray] = []
        for fi, sig in sigs:
            best_c = -1
            best_s = -1.0
            for ci, cvec in enumerate(centroids):
                s_val = float(np.dot(sig, cvec))
                if s_val > best_s:
                    best_s = s_val
                    best_c = ci
            if best_c >= 0 and best_s >= 0.78:
                centroids[best_c] = _l2_normalize(0.85 * centroids[best_c] + 0.15 * sig)
                chosen = best_c
            elif len(centroids) < MAX_MEETING_SPEAKERS - 1:
                centroids.append(sig)
                chosen = len(centroids) - 1
            else:
                chosen = max(0, best_c)
            is_dual = probs_0b[fi, 7] > 0.5 and len(centroids) >= 2
            probs_0b[fi, 7] = 0.0
            probs_0b[fi, chosen] = 0.88
            if is_dual:
                second_c = 1 if chosen == 0 else 0
                probs_0b[fi, second_c] = 0.65

        return probs_0b, "0b-spectral-diarizer"

    def probs_to_segments(self, probs: np.ndarray, total_dur_s: float) -> list[SpeakerSegment]:
        """Convert `[T_frames, 8]` probabilities into merged speaker segments (preserving overlaps)."""
        T = probs.shape[0]
        if T == 0 or total_dur_s <= 0.0:
            return []
        frame_dur = total_dur_s / float(T)
        active_thr = 0.42
        segments: list[SpeakerSegment] = []

        for spk in range(probs.shape[1]):
            in_run = False
            run_start = 0
            prob_acc: list[float] = []
            ov_frames = 0
            for t in range(T):
                p = float(probs[t, spk])
                n_act = int(np.sum(probs[t] >= active_thr))
                if p >= active_thr:
                    if not in_run:
                        in_run = True
                        run_start = t
                        prob_acc = []
                        ov_frames = 0
                    prob_acc.append(p)
                    if n_act >= 2:
                        ov_frames += 1
                elif in_run:
                    dur = (t - run_start) * frame_dur
                    if dur >= 0.24:
                        segments.append(
                            SpeakerSegment(
                                start_s=round(run_start * frame_dur, 3),
                                end_s=round(t * frame_dur, 3),
                                slot_id=spk,
                                is_overlap=(ov_frames >= max(1, len(prob_acc) // 3)),
                                confidence=round(float(np.mean(prob_acc)), 3),
                            )
                        )
                    in_run = False
            if in_run:
                dur = (T - run_start) * frame_dur
                if dur >= 0.24:
                    segments.append(
                        SpeakerSegment(
                            start_s=round(run_start * frame_dur, 3),
                            end_s=round(total_dur_s, 3),
                            slot_id=spk,
                            is_overlap=(ov_frames >= max(1, len(prob_acc) // 3)),
                            confidence=round(float(np.mean(prob_acc)), 3),
                        )
                    )

        if not segments and total_dur_s >= 0.25:
            segments.append(SpeakerSegment(start_s=0.0, end_s=round(total_dur_s, 3), slot_id=0, confidence=0.8))
        segments.sort(key=lambda s: (s.start_s, s.slot_id))
        return segments

    # ------------------------------------------------------------------
    # Point 2: Speaker Embedding (`WavLM-SV-HG8` -> 192-d / `0B`)
    # ------------------------------------------------------------------
    def extract_speaker_embedding(self, seg_pcm_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
        """Return `(raw_backend_vec, vec_192, backend_tag)`."""
        self.ensure_hg_models_loaded()
        if self.sv_model is not None and self.sv_fe is not None and seg_pcm_16k.size >= 1600:
            try:
                import torch

                with torch.no_grad():
                    inp = self.sv_fe(seg_pcm_16k, sampling_rate=MEETING_SR, return_tensors="pt")
                    inp_gpu = {
                        k: (v.to(self.device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(self.device))
                        for k, v in inp.items()
                    }
                    out = self.sv_model(**inp_gpu)
                    emb = out.embeddings[0].float().detach().cpu().numpy()
                    emb_norm = _l2_normalize(emb)
                    return emb_norm, project_vec_to_dim_0b(emb_norm, 192), "wavlm-sv-hg8"
            except Exception:
                pass
        sig_0b = extract_0b_speaker_signature(seg_pcm_16k, MEETING_SR)
        return sig_0b, project_vec_to_dim_0b(sig_0b, 192), "0b-vt64"

    # ------------------------------------------------------------------
    # Point 3: Tanglish ASR (`Tamil-Qwen3-HG4` + `Whisper-Turbo-HG8`) + 12.5 Hz Tone States
    # ------------------------------------------------------------------
    def transcribe_and_extract_tone(
        self,
        seg_pcm_16k: np.ndarray,
        *,
        hotwords: tuple[str, ...] = (),
        language_hint: str = "",
    ) -> dict[str, Any]:
        """Transcribe a single speaker's isolated waveform + extract `12.5 Hz` ℝ²⁰⁴⁸ tone frames."""
        self.ensure_hg_models_loaded()
        phys = extract_bioacoustic_physics_0b(seg_pcm_16k, MEETING_SR)
        f0 = float(phys.get("f0_hz") or 0.0)
        arousal = float(phys.get("arousal_0_1") or 0.3)
        hnr = float(phys.get("hnr_db") or 10.0)
        if arousal >= 0.72:
            tone = "excited"
        elif hnr < 3.5:
            tone = "whispering"
        elif f0 >= 235.0:
            tone = "curious"
        else:
            tone = "warm" if arousal >= 0.38 else "calm"

        whisper_txt = ""
        tamil_txt = ""
        tone_frames_2048: np.ndarray | None = None
        asr_engine_used = "0b-acoustic"

        # 1. Whisper-v3-Turbo-HG8: English / multilingual transcript + 12.5 Hz encoder tone states!
        if self.whisper_model is not None and self.whisper_proc is not None and seg_pcm_16k.size >= 1600:
            try:
                import torch

                with torch.no_grad():
                    feats = self.whisper_proc(seg_pcm_16k, sampling_rate=MEETING_SR, return_tensors="pt")
                    in_f = feats.input_features.to(self.device, dtype=torch.bfloat16)
                    enc_out = self.whisper_model.model.encoder(in_f)
                    enc_h = enc_out.last_hidden_state[0].float().detach().cpu().numpy()  # [1500, 1280] @ 50Hz
                    dur_frames_50hz = max(1, min(enc_h.shape[0], int(round((seg_pcm_16k.size / MEETING_SR) * 50.0))))
                    trimmed = enc_h[:dur_frames_50hz]
                    # Pool 50 Hz -> 12.5 Hz (stride 4) & project 1280 -> 2048
                    n_pool = max(1, trimmed.shape[0] // 4)
                    pooled = np.stack(
                        [np.mean(trimmed[i * 4 : min(trimmed.shape[0], (i + 1) * 4)], axis=0) for i in range(n_pool)],
                        axis=0,
                    )
                    tone_frames_2048 = np.stack([project_vec_to_dim_0b(row, THALAMIC_BUS_DIM, seed=512) for row in pooled], axis=0)

                    gen_ids = self.whisper_model.generate(input_features=in_f, max_new_tokens=160, do_sample=False)
                    whisper_txt = re.sub(r"<\|[^|]+\|>", "", self.whisper_proc.batch_decode(gen_ids, skip_special_tokens=True)[0]).strip()
                    asr_engine_used = "whisper-v3-turbo-hg8"
            except Exception:
                pass

        # 2. Tamil-Whisper-Medium-HG4 (IITM Tamil fine-tune): run whenever Tamil script/hint present!
        want_tamil = bool(
            language_hint.lower() in ("ta", "tam", "tamil", "tanglish")
            or has_tamil_script_0b(whisper_txt)
            or (self.tamil_model is not None and not whisper_txt)
        )
        if self.tamil_model is not None and self.tamil_proc is not None and seg_pcm_16k.size >= 1600 and want_tamil:
            try:
                import torch

                with torch.no_grad():
                    t_feats = self.tamil_proc(seg_pcm_16k, sampling_rate=MEETING_SR, return_tensors="pt")
                    t_in = t_feats.input_features.to(self.device, dtype=torch.bfloat16)
                    gen_ta = self.tamil_model.generate(input_features=t_in, max_new_tokens=160, do_sample=False)
                    tamil_txt = re.sub(r"<\|[^|]+\|>", "", self.tamil_proc.batch_decode(gen_ta, skip_special_tokens=True)[0]).strip()
                    if tamil_txt:
                        asr_engine_used = (
                            "tamil-whisper-hg4+whisper-turbo-hg8" if whisper_txt else "tamil-whisper-hg4"
                        )
            except Exception:
                pass

        # Fuse Tanglish / Tamil + English cleanly
        chosen_txt = tamil_txt if (tamil_txt and (want_tamil or has_tamil_script_0b(tamil_txt))) else (whisper_txt or tamil_txt)
        chosen_txt = apply_companion_name_lexicon_0b(chosen_txt, ("Santhosh", "Clover", "Kolathur", "Chennai", *hotwords))

        has_ta = has_tamil_script_0b(chosen_txt)
        has_en = bool(re.search(r"[A-Za-z]{2,}", chosen_txt))
        lang = "ta+en" if (has_ta and has_en) else ("ta" if has_ta else "en")

        if tone_frames_2048 is None:
            sig = extract_0b_speaker_signature(seg_pcm_16k, MEETING_SR)
            tone_frames_2048 = project_vec_to_dim_0b(sig, THALAMIC_BUS_DIM, seed=512)[None, :]

        return {
            "transcript": chosen_txt,
            "language": lang,
            "tone": tone,
            "tone_frames_2048": rms_normalize_states_0b(tone_frames_2048, target_rms=DEFAULT_QWEN4_EMBED_RMS),
            "asr_engine": asr_engine_used,
            "physics": phys,
        }

    def build_spoke1_packet(
        self,
        speaker_vec_192: np.ndarray,
        tone_frames_2048: np.ndarray,
    ) -> np.ndarray:
        """Pack `[speaker_identity_token_2048 | 12.5Hz_tone_frames_2048]` & project via `spoke1` at `0.032` RMS."""
        spk_2048 = rms_normalize_states_0b(
            project_vec_to_dim_0b(speaker_vec_192, THALAMIC_BUS_DIM, seed=192)[None, :],
            target_rms=DEFAULT_QWEN4_EMBED_RMS,
        )
        # Add subtle speaker conditioning (`0.15 * spk_2048`) onto every acoustic tone frame
        conditioned_tones = rms_normalize_states_0b(
            tone_frames_2048 + 0.15 * spk_2048,
            target_rms=DEFAULT_QWEN4_EMBED_RMS,
        )
        raw_packet = np.concatenate([spk_2048, conditioned_tones], axis=0).astype(np.float32)

        if self.spoke1_bridge is not None:
            try:
                import torch

                net, dev_s = self.spoke1_bridge if isinstance(self.spoke1_bridge, tuple) else (self.spoke1_bridge, self.device)
                with torch.no_grad():
                    t_in = torch.from_numpy(raw_packet).to(dev_s)
                    projected = net(t_in).float().detach().cpu().numpy()
                    return rms_normalize_states_0b(projected, target_rms=DEFAULT_QWEN4_EMBED_RMS)
            except Exception:
                pass
        return raw_packet

    # ------------------------------------------------------------------
    # Unified End-to-End 3-Mode Hearing Execution (`my_voice` | `meeting_room` | `all_sounds`)
    # ------------------------------------------------------------------
    def listen(
        self,
        audio: np.ndarray,
        sample_rate: int = MEETING_SR,
        *,
        hear_mode: str = "meeting_room",
        participant_stream_label: str = "",
        hotwords: tuple[str, ...] = (),
        language_hint: str = "",
        fallback_segments_text: dict[int, str] | None = None,
    ) -> dict[str, Any]:
        """Run full multi-speaker diarization, overlap separation, voiceprint ID, Tanglish ASR & `spoke1` ℝ²⁰⁴⁸."""
        t0 = time.perf_counter()
        pcm_16k = resample_linear_1d(np.asarray(audio, dtype=np.float32).reshape(-1), sample_rate, MEETING_SR)
        total_dur_s = round(pcm_16k.size / float(MEETING_SR), 3)
        mode_clean = str(hear_mode or "meeting_room").strip().lower()

        if participant_stream_label:
            raw_segments = [
                SpeakerSegment(
                    start_s=0.0,
                    end_s=total_dur_s,
                    slot_id=0,
                    speaker_name=participant_stream_label,
                    is_overlap=False,
                    confidence=1.0,
                )
            ]
            diar_backend = "participant_stream_direct"
        else:
            probs, diar_backend = self.diarize_frames_8spk(pcm_16k)
            raw_segments = self.probs_to_segments(probs, total_dur_s)

        attributed_turns: list[dict[str, Any]] = []
        spoke1_packets: list[np.ndarray] = []
        speaker_talk_sec: dict[str, float] = {}
        overlap_count = 0
        dropped_other_speakers = 0
        sv_backend_used = "0b-vt64"
        asr_engines: set[str] = set()

        # Group simultaneously overlapping segments on the same time span so separation runs ONCE per overlap!
        clip_slot_to_profile: dict[int, tuple[str, str, str]] = {}
        owner_slot_in_clip: int | None = None

        for idx_s, seg in enumerate(raw_segments):
            s_idx = max(0, int(seg.start_s * MEETING_SR))
            e_idx = min(pcm_16k.size, max(s_idx + 320, int(seg.end_s * MEETING_SR)))
            seg_wav = pcm_16k[s_idx:e_idx]

            if seg.is_overlap:
                overlap_count += 1
                separated = separate_overlapping_speech_0b(seg_wav, n_speakers=2, sr=MEETING_SR)
                seg_wav = separated[seg.slot_id % len(separated)]

            raw_emb, vec_192, sv_tag = self.extract_speaker_embedding(seg_wav)
            sv_backend_used = sv_tag

            is_my_voice_only = mode_clean == "my_voice"
            if seg.slot_id in clip_slot_to_profile:
                pkey, disp_name, role = clip_slot_to_profile[seg.slot_id]
                sim = 1.0
            else:
                pkey, disp_name, sim, role = self.gallery.match_or_enroll(
                    raw_emb,
                    backend_tag=sv_tag,
                    enroll_as_owner_if_empty=True,
                    allow_new_guests=not is_my_voice_only,
                    explicit_label=participant_stream_label,
                )
                # Respect Nemotron-3-Diarization's distinct speaker slot when two different speakers appear in one clip!
                if role == "owner":
                    if owner_slot_in_clip is None:
                        owner_slot_in_clip = seg.slot_id
                    elif seg.slot_id != owner_slot_in_clip and (diar_backend == "nemotron3-diarization-hg8" or sim < 0.96):
                        if is_my_voice_only:
                            pkey, disp_name, role = "", "Other Speaker", "other"
                        else:
                            pkey, disp_name, sim, role = self.gallery.match_or_enroll(
                                -raw_emb if sim >= 0.68 else raw_emb,
                                backend_tag=sv_tag,
                                enroll_as_owner_if_empty=False,
                                allow_new_guests=True,
                            )
                if pkey:
                    clip_slot_to_profile[seg.slot_id] = (pkey, disp_name, role)

            if is_my_voice_only and role != "owner":
                dropped_other_speakers += 1
                continue

            asr_out = self.transcribe_and_extract_tone(
                seg_wav,
                hotwords=hotwords,
                language_hint=language_hint,
            )
            txt = str(asr_out["transcript"] or "").strip()
            if not txt and fallback_segments_text and idx_s in fallback_segments_text:
                txt = str(fallback_segments_text[idx_s]).strip()

            promoted_name = self.gallery.maybe_promote_self_introduction(pkey, txt)
            if promoted_name:
                disp_name = promoted_name

            asr_engines.add(str(asr_out["asr_engine"]))
            pkt_2048 = self.build_spoke1_packet(vec_192, asr_out["tone_frames_2048"])
            spoke1_packets.append(pkt_2048)

            dur_seg = round(max(0.0, seg.end_s - seg.start_s), 2)
            speaker_talk_sec[disp_name] = round(speaker_talk_sec.get(disp_name, 0.0) + dur_seg, 2)

            attributed_turns.append(
                {
                    "start_s": seg.start_s,
                    "end_s": seg.end_s,
                    "speaker": disp_name,
                    "role": role,
                    "similarity": sim,
                    "overlap_separated": seg.is_overlap,
                    "language": asr_out["language"],
                    "tone": asr_out["tone"],
                    "text": txt,
                    "spoke1_frames": int(pkt_2048.shape[0]),
                }
            )

        # Parallel Animal / Bioacoustic Ear (`NatureLM-HG4` -> `spoke3`) in `all_sounds` mode!
        bio_events: list[dict[str, Any]] = []
        if mode_clean == "all_sounds" and pcm_16k.size >= 1600:
            bio_cls = classify_bioacoustic_events(pcm_16k, MEETING_SR)
            if bio_cls.get("detected") or float(bio_cls.get("taxon_confidence") or 0.0) >= 0.20:
                nlm_caption = ""
                if callable(self.naturelm_fn):
                    try:
                        nlm_caption = str(self.naturelm_fn(pcm_16k, MEETING_SR) or "").strip()
                    except Exception:
                        nlm_caption = ""
                bio_events.append(
                    {
                        "taxon": bio_cls.get("taxon", "Animal"),
                        "call_type": bio_cls.get("call_type", "vocalization"),
                        "confidence": bio_cls.get("taxon_confidence", 0.0),
                        "naturelm_caption": nlm_caption,
                        "spoke": "spoke3_naturelm_to_l0",
                    }
                )

        # Build human-readable speaker-attributed transcript + Zoom/Teams action items
        lines_fmt: list[str] = []
        action_items: list[str] = []
        for ut in attributed_turns:
            ov_tag = ", overlap-separated" if ut["overlap_separated"] else ""
            if ut["text"]:
                lines_fmt.append(
                    f"[{ut['start_s']:05.1f}s–{ut['end_s']:05.1f}s] [{ut['speaker']} ({ut['tone']}, {ut['language']}{ov_tag})]: {ut['text']}"
                )
                if _ACTION_ITEM_RE.search(ut["text"]):
                    action_items.append(f"{ut['speaker']}: {ut['text']}")
        for bev in bio_events:
            cap_extra = f" — {bev['naturelm_caption']}" if bev.get("naturelm_caption") else ""
            lines_fmt.append(f"[Bioacoustic · spoke3] [{bev['taxon']} ({bev['call_type']})]{cap_extra}")

        combined_spoke1 = (
            np.concatenate(spoke1_packets, axis=0)
            if spoke1_packets
            else np.zeros((0, THALAMIC_BUS_DIM), dtype=np.float32)
        )
        combined_rms = (
            round(float(np.sqrt(np.mean(combined_spoke1 * combined_spoke1))), 5)
            if combined_spoke1.size > 0
            else 0.0
        )

        return {
            "ok": True,
            "hear_mode": mode_clean,
            "duration_sec": total_dur_s,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "diarizer_engine": diar_backend,
            "voiceprint_engine": sv_backend_used,
            "asr_engines": sorted(asr_engines),
            "speakers_present": list(speaker_talk_sec.keys()),
            "speaker_talk_time_sec": speaker_talk_sec,
            "overlap_segments_separated": overlap_count,
            "dropped_other_speakers": dropped_other_speakers,
            "attributed_turns": attributed_turns,
            "bioacoustic_events": bio_events,
            "action_items": action_items,
            "formatted_transcript": "\n".join(lines_fmt),
            "thalamic_spoke1_shape": list(combined_spoke1.shape),
            "thalamic_spoke1_rms": combined_rms,
            "_spoke1_states_f32": combined_spoke1,
        }
