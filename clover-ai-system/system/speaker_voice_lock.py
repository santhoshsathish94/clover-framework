"""2-Mode Live Hearing Gate & Language-Independent Speaker Voiceprint Lock (`speaker_voice_lock.py`).

Implements Clover's standalone 2-Mode Live Hearing core (`"my_voice"` vs. `"all_sounds"`):
  1. **Hearing Modes**:
     - `"my_voice"` (default): Responds strictly to the primary user's voice across English,
       Tamil (`தமிழ்`), Tanglish, and quiet/whispered speech; silently drops (`accepted=False`)
       non-speech noises (clicks, fans, keyboard, dishes, pure tones, coughs, animals) AND
       other human speakers (TV, background conversations, other people in the room).
     - `"all_sounds"` (alias `"world_audio"`): Accepts all meaningful audio — human voices,
       animal vocalizations (birds, dogs, cats, insects for `NatureLM-audio-HG4`), music, and
       environmental sounds — dropping only pure digital silence (`rms_db < -52 dBFS`) plus a
       `4.0s` anti-flood cooldown for repetitive non-speech ambient/animal loops unless human
       speech is present.
  2. **Stage A — Fast Foreground Human Speech Gate (`<5ms` pure NumPy `0B` + optional `ast_speech_score`)**:
     - Vectorized FFT + Boersma window-corrected autocorrelation pitch/harmonicity (`85–420 Hz`),
       `300–3400 Hz` vocal band ratio, `1.2–9 Hz` syllable envelope modulation, and aspirated
       whisper detector (`-42..-24 dBFS` core range with `800–4000 Hz` formant prominence and
       smooth spectral flatness `< 0.55`).
     - Rejects narrowband sine tones, short impulses/clicks (`< 0.28s` or extreme crest spike),
       stationary fan/hum noise, and high-frequency animal chirps (`F0 > 650 Hz`) in `"my_voice"`.
  3. **Stage B — Language-Independent Speaker Voiceprint Lock (`ECAPA-TDNN` / `WavLM-SV` + `0B` fallback)**:
     - Lazy-loads `speechbrain/spkrec-ecapa-voxceleb` or `microsoft/wavlm-base-plus-sv` when cached
       locally (strictly `try/except` safe so offline/CI never blocks or downloads unexpectedly).
     - Always-available `0B` Fant-residual 20-dim liftered Mel-cepstral vocal-tract envelope +
       `F0` / `F1..F4` vocal-tract-length dispersion embedding — invariant across English & Tamil.
     - Per-session / per-companion multi-centroid lock (`max 3 centroids`: normal, second-register,
       whisper), Turn-1 auto-enrollment (`voiced_duration >= 1.0s`), EMA centroid updates (`alpha=0.2`),
       `20s` conversational hysteresis, `-0.08` whisper relaxation, `3x` consecutive rejection
       `"Not you? Tap Reset Voice"` safety hint, and instant `reset_voice(session_key)`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
import os
import threading
import time
from typing import Any, Callable, Iterator

import numpy as np

from .sense_hear_speak import read_wav_pcm_0b

HEAR_MODE_AUTO = "auto"
HEAR_MODE_MY_VOICE = "my_voice"
HEAR_MODE_MEETING = "meeting_room"
HEAR_MODE_ALL_SOUNDS = "all_sounds"
VALID_HEAR_MODES: frozenset[str] = frozenset(
    {HEAR_MODE_AUTO, HEAR_MODE_MY_VOICE, HEAR_MODE_MEETING, HEAR_MODE_ALL_SOUNDS}
)

_AUTO_ALIASES: frozenset[str] = frozenset(
    {"auto", "smart", "unified", "adaptive", "selective_attention"}
)

_ALL_SOUNDS_ALIASES: frozenset[str] = frozenset(
    {
        "all_sounds",
        "allsounds",
        "world_audio",
        "worldaudio",
        "world",
        "all",
        "environment",
        "open_ears",
        "omni",
    }
)
_MEETING_ALIASES: frozenset[str] = frozenset(
    {
        "meeting_room",
        "meetingroom",
        "meeting",
        "room",
        "zoom",
        "teams",
        "multi_speaker",
        "multispeaker",
        "diarize",
    }
)
_MY_VOICE_ALIASES: frozenset[str] = frozenset(
    {
        "",
        "my_voice",
        "myvoice",
        "voice_only",
        "owner_only",
        "primary_speaker",
        "speaker_lock",
        "locked",
    }
)

SILENCE_FLOOR_DBFS = -52.0
MIN_SPEECH_ACTIVE_SEC = 0.28
MIN_ENROLL_VOICED_SEC = 1.0
MAX_SPEAKER_CENTROIDS = 3
EMA_ALPHA_HIGH_CONF = 0.20
CONVERSATIONAL_HYSTERESIS_SEC = 20.0
HYSTERESIS_THRESHOLD_RELAX = 0.06
WHISPER_THRESHOLD_RELAX = 0.08
CONSECUTIVE_REJECT_HINT_COUNT = 3
ALL_SOUNDS_COOLDOWN_SEC = 4.0
RESET_VOICE_HINT = "Not you? Tap Reset Voice"

TARGET_DSP_SR = 16000
_FRAME_WIN = 480       # 30.0 ms @ 16 kHz (covers >= 2.55 periods down to 85 Hz; 2*480-1 < 1024)
_FRAME_HOP = 320       # 20.0 ms @ 16 kHz (50 Hz envelope rate, Nyquist 25 Hz >> 1.2-9 Hz syllables)
_N_FFT = 1024          # Shared zero-wraparound FFT for both STFT (15.6 Hz bins) & Wiener-Khinchin autocorr
_AUTOCORR_NFFT = 1024
_N_MELS_VT = 32
_CEPSTRAL_DIM = 20
_LIFTER_Q = 22.0


def normalize_hear_mode_0b(mode: str | None) -> str:
    """Normalize hearing mode string to canonical `'auto'`, `'my_voice'`, `'meeting_room'`, or `'all_sounds'`."""
    clean = str(mode or "").strip().lower().replace("-", "_").replace(" ", "_")
    if clean in _AUTO_ALIASES:
        return HEAR_MODE_AUTO
    if clean in _ALL_SOUNDS_ALIASES:
        return HEAR_MODE_ALL_SOUNDS
    if clean in _MEETING_ALIASES:
        return HEAR_MODE_MEETING
    if clean in _MY_VOICE_ALIASES:
        return HEAR_MODE_MY_VOICE
    return HEAR_MODE_MY_VOICE


def _hz_to_mel_slaney(hz: np.ndarray | float) -> np.ndarray:
    f = np.asarray(hz, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        f >= min_log_hz,
        min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep,
        f / f_sp,
    )


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    m = np.asarray(mel, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def _build_dsp_constants() -> dict[str, Any]:
    """Precompute window, Boersma lag normalization, Mel filterbank, Fant prior, and DCT-II basis."""
    hann = np.hanning(_FRAME_WIN).astype(np.float32)
    hann_spec = np.fft.rfft(hann, n=_AUTOCORR_NFFT)
    hann_ac = np.fft.irfft(hann_spec.real * hann_spec.real + hann_spec.imag * hann_spec.imag, n=_AUTOCORR_NFFT)
    hann_ac = np.maximum(hann_ac[: _FRAME_WIN] / max(float(hann_ac[0]), 1e-12), 0.05).astype(np.float32)

    freqs = np.fft.rfftfreq(_N_FFT, d=1.0 / TARGET_DSP_SR).astype(np.float32)

    m_min = float(_hz_to_mel_slaney(80.0))
    m_max = float(_hz_to_mel_slaney(7600.0))
    mel_pts = np.linspace(m_min, m_max, _N_MELS_VT + 2, dtype=np.float64)
    hz_pts = _mel_to_hz_slaney(mel_pts)
    fb = np.zeros((_N_MELS_VT, freqs.size), dtype=np.float32)
    for m in range(_N_MELS_VT):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_l) / max(f_c - f_l, 1e-6)
        dn = (f_r - freqs) / max(f_r - f_c, 1e-6)
        tri = np.maximum(0.0, np.minimum(up, dn))
        enorm = 2.0 / max(f_r - f_l, 1e-6)
        fb[m] = (tri * enorm).astype(np.float32)

    mel_center_hz = hz_pts[1:-1].astype(np.float32)
    # Fant (1960) universal average human source + lip-radiation roll-off (-6 dB/octave around 500 Hz)
    fant_prior_db = (-6.0 * np.log2(np.maximum(mel_center_hz, 80.0) / 500.0)).astype(np.float32)
    fant_prior_db = fant_prior_db - float(np.mean(fant_prior_db))

    # Unit log-frequency tilt basis to project out linear source slope (voiced -6 dB/oct vs whisper +3 dB/oct)
    log_freq_axis = np.log2(np.maximum(mel_center_hz, 80.0) / 1000.0).astype(np.float32)
    log_freq_axis = log_freq_axis - float(np.mean(log_freq_axis))
    log_freq_unit = (log_freq_axis / max(float(np.linalg.norm(log_freq_axis)), 1e-8)).astype(np.float32)

    # Orthonormal-scaled Type-II DCT basis for c_1 .. c_20 across 32 Mel bands
    n_idx = np.arange(_N_MELS_VT, dtype=np.float64)[None, :]
    k_idx = np.arange(1, _CEPSTRAL_DIM + 1, dtype=np.float64)[:, None]
    dct_basis = (
        math.sqrt(2.0 / _N_MELS_VT) * np.cos(math.pi * k_idx * (n_idx + 0.5) / _N_MELS_VT)
    ).astype(np.float32)

    # Sinusoidal vocal-tract liftering + smooth speaker-cavity emphasis (c_1..c_12 > phone-fine c_13..c_20)
    k_1d = np.arange(1, _CEPSTRAL_DIM + 1, dtype=np.float32)
    lifter = 1.0 + 0.5 * _LIFTER_Q * np.sin(math.pi * k_1d / _LIFTER_Q)
    speaker_cavity_taper = np.exp(-0.045 * np.maximum(0.0, k_1d - 2.0)).astype(np.float32)
    cepstral_weight = (lifter * speaker_cavity_taper / float(np.mean(lifter * speaker_cavity_taper))).astype(
        np.float32
    )

    # Low-order IDCT smoothing matrix (k=0..9) to locate smooth formant resonances F1, F2, F3
    k_smooth = np.arange(0, 10, dtype=np.float64)[:, None]
    dct_smooth = np.cos(math.pi * k_smooth * (n_idx + 0.5) / _N_MELS_VT)
    dct_smooth[0, :] *= 1.0 / math.sqrt(2.0)
    dct_smooth *= math.sqrt(2.0 / _N_MELS_VT)
    smooth_proj = (dct_smooth.T @ dct_smooth).astype(np.float32)

    return {
        "hann": hann,
        "hann_ac": hann_ac,
        "freqs": freqs,
        "mel_fb": fb,
        "mel_center_hz": mel_center_hz,
        "fant_prior_db": fant_prior_db,
        "log_freq_unit": log_freq_unit,
        "dct_basis": dct_basis,
        "cepstral_weight": cepstral_weight,
        "smooth_proj": smooth_proj,
    }


_DSP = _build_dsp_constants()


def _coerce_mono_16k_0b(
    audio: np.ndarray | bytes,
    sample_rate: int = TARGET_DSP_SR,
) -> tuple[np.ndarray, float]:
    """Decode/normalize audio to mono `float32` in `[-1, 1]` at `16 kHz` plus raw duration in seconds."""
    if isinstance(audio, (bytes, bytearray, memoryview)):
        pcm, sr = read_wav_pcm_0b(bytes(audio))
    else:
        arr = np.asarray(audio)
        if arr.ndim == 2:
            if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                arr = arr.mean(axis=0)
            else:
                arr = arr.mean(axis=1)
        pcm = arr.astype(np.float32, copy=False).reshape(-1)
        sr = max(4000, int(sample_rate or TARGET_DSP_SR))

    if pcm.size == 0:
        return np.zeros(0, dtype=np.float32), 0.0

    if not np.all(np.isfinite(pcm)):
        pcm = np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    peak = float(np.max(np.abs(pcm)))
    if peak > 1.5:
        pcm = pcm / 32768.0

    duration_sec = float(pcm.size) / float(sr)
    if sr != TARGET_DSP_SR and pcm.size >= 8:
        out_len = max(1, int(round(pcm.size * float(TARGET_DSP_SR) / float(sr))))
        x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm).astype(np.float32)

    return pcm, duration_sec


def _estimate_frame_f0_and_harmonicity(
    active_power: np.ndarray,
    n_frames_total: int,
    active_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Boersma autocorrelation pitch (`60..4000 Hz`) reusing precomputed `active_power`."""
    f0_hz = np.zeros(n_frames_total, dtype=np.float32)
    harm = np.zeros(n_frames_total, dtype=np.float32)
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0:
        return f0_hz, harm

    # Zero DC bin so frame mean offset does not bias autocorrelation
    ac_power = active_power.copy()
    ac_power[:, 0] = 0.0
    ac = np.fft.irfft(ac_power, n=_AUTOCORR_NFFT, axis=1)[:, :_FRAME_WIN]

    r0 = np.maximum(ac[:, 0], 1e-12)
    norm_ac = (ac / r0[:, None]) / _DSP["hann_ac"][None, :]
    norm_ac = np.clip(norm_ac, -1.0, 1.0)

    min_lag = 4    # 4000 Hz upper check (catches 2.5 kHz bird chirps & 440 Hz tones at true period!)
    max_lag = 266  # ~60 Hz lower bound

    seg = norm_ac[:, min_lag : max_lag + 1]
    # Vectorized mask past initial autocorrelation main-lobe (first <= 0 or upward slope)
    turned_up = np.zeros_like(seg, dtype=bool)
    turned_up[:, 1:] = seg[:, 1:] > seg[:, :-1]
    past_main = np.maximum.accumulate((seg <= 0.0) | turned_up, axis=1)

    is_pk = np.zeros_like(seg, dtype=bool)
    is_pk[:, 1:-1] = (seg[:, 1:-1] >= seg[:, :-2]) & (seg[:, 1:-1] >= seg[:, 2:]) & past_main[:, 1:-1]

    has_any_pk = np.any(is_pk, axis=1)
    pk_vals = np.where(is_pk, seg, -2.0)
    g_max = np.max(pk_vals, axis=1)

    # Praat / McLeod shortest-period rule: FIRST local peak >= max(0.28, 0.82 * g_max)
    thresh = np.maximum(0.28, 0.82 * g_max)[:, None]
    viable = is_pk & (seg >= thresh)
    has_viable = np.any(viable, axis=1)

    best_rel = np.where(
        has_viable,
        np.argmax(viable, axis=1),
        np.where(has_any_pk, np.argmax(pk_vals, axis=1), np.argmax(seg, axis=1)),
    )
    row_arange = np.arange(active_idx.size)
    best_val = seg[row_arange, best_rel]
    lags = min_lag + best_rel

    # Vectorized parabolic lag refinement
    lag_prev = np.clip(lags - 1, 1, max_lag)
    lag_next = np.clip(lags + 1, 1, max_lag)
    y0 = norm_ac[row_arange, lag_prev]
    y1 = norm_ac[row_arange, lags]
    y2 = norm_ac[row_arange, lag_next]
    denom = y0 - 2.0 * y1 + y2
    valid_parab = (lags >= 1) & (lags < max_lag) & (np.abs(denom) > 1e-8)
    delta = np.where(valid_parab, 0.5 * (y0 - y2) / np.where(valid_parab, denom, 1.0), 0.0)
    delta = np.clip(delta, -0.6, 0.6)
    refined_lags = lags.astype(np.float32) + delta.astype(np.float32)

    harm_sub = np.clip(best_val, 0.0, 1.0).astype(np.float32)
    pitched_mask = (best_val >= 0.28) & has_any_pk & (refined_lags > 0.0)
    f0_sub = np.where(pitched_mask, float(TARGET_DSP_SR) / np.maximum(refined_lags, 1.0), 0.0).astype(np.float32)

    harm[active_idx] = harm_sub
    f0_hz[active_idx] = f0_sub
    return f0_hz, harm


def _compute_ambient_fingerprint_0b(log_mel_active: np.ndarray, rms_db: float, centroid_hz: float) -> np.ndarray:
    """Compact L2-normalized acoustic fingerprint for `4.0s` repetitive ambient/animal loop detection."""
    if log_mel_active.size == 0:
        vec = np.zeros(_N_MELS_VT + 2, dtype=np.float32)
        vec[-1] = 1.0
        return vec
    mean_mel = np.mean(log_mel_active, axis=0)
    mean_mel = mean_mel - float(np.mean(mean_mel))
    std_mel = float(np.std(log_mel_active))
    feat = np.concatenate(
        [
            mean_mel.astype(np.float32),
            np.array([std_mel * 0.5, (centroid_hz / 2500.0) * 3.0], dtype=np.float32),
        ]
    )
    norm = float(np.linalg.norm(feat))
    return (feat / norm).astype(np.float32) if norm > 1e-8 else feat


@dataclass(frozen=True)
class StageASpeechVerdict:
    """Fast `<5ms` foreground human speech gate result (`0B` DSP + optional `ast_speech_score`)."""

    is_silence: bool
    is_human_speech: bool
    is_whisper: bool
    reject_reason: str
    sound_category: str
    acoustics: dict[str, Any]
    ambient_fingerprint: np.ndarray = field(repr=False)
    voiced_log_mel_db: np.ndarray = field(repr=False)
    voiced_f0_hz: np.ndarray = field(repr=False)
    active_log_mel_db: np.ndarray = field(repr=False)


def analyze_foreground_speech_gate_0b(
    audio: np.ndarray | bytes,
    sample_rate: int = TARGET_DSP_SR,
    *,
    ast_speech_score: float | None = None,
    ast_animal_score: float | None = None,
) -> StageASpeechVerdict:
    """Stage A (`<5ms` pure NumPy): Separate foreground human speech/whisper from tones, clicks, fans & animals."""
    pcm, duration_sec = _coerce_mono_16k_0b(audio, sample_rate)
    empty_mel = np.zeros((0, _N_MELS_VT), dtype=np.float32)
    empty_f0 = np.zeros(0, dtype=np.float32)
    empty_fp = np.zeros(_N_MELS_VT + 2, dtype=np.float32)

    if pcm.size == 0:
        return StageASpeechVerdict(
            is_silence=True,
            is_human_speech=False,
            is_whisper=False,
            reject_reason="silence",
            sound_category="silence",
            acoustics={
                "duration_sec": 0.0,
                "active_duration_sec": 0.0,
                "voiced_duration_sec": 0.0,
                "rms_db": -96.0,
                "voiced_frame_ratio": 0.0,
                "f0_median_hz": 0.0,
                "harmonicity": 0.0,
                "vocal_band_ratio": 0.0,
                "formant_800_4000_ratio": 0.0,
                "spectral_flatness": 1.0,
                "syllable_mod_depth": 0.0,
                "crest_factor": 0.0,
                "narrowband_concentration": 0.0,
            },
            ambient_fingerprint=empty_fp,
            voiced_log_mel_db=empty_mel,
            voiced_f0_hz=empty_f0,
            active_log_mel_db=empty_mel,
        )

    global_rms = float(np.sqrt(np.mean(pcm * pcm) + 1e-16))
    rms_db = 20.0 * math.log10(max(global_rms, 1e-8))
    peak_amp = float(np.max(np.abs(pcm)))
    crest_factor = peak_amp / max(global_rms, 1e-8)

    if rms_db < SILENCE_FLOOR_DBFS:
        return StageASpeechVerdict(
            is_silence=True,
            is_human_speech=False,
            is_whisper=False,
            reject_reason="silence",
            sound_category="silence",
            acoustics={
                "duration_sec": round(duration_sec, 4),
                "active_duration_sec": 0.0,
                "voiced_duration_sec": 0.0,
                "rms_db": round(rms_db, 2),
                "voiced_frame_ratio": 0.0,
                "f0_median_hz": 0.0,
                "harmonicity": 0.0,
                "vocal_band_ratio": 0.0,
                "formant_800_4000_ratio": 0.0,
                "spectral_flatness": 1.0,
                "syllable_mod_depth": 0.0,
                "crest_factor": round(crest_factor, 2),
                "narrowband_concentration": 0.0,
            },
            ambient_fingerprint=empty_fp,
            voiced_log_mel_db=empty_mel,
            voiced_f0_hz=empty_f0,
            active_log_mel_db=empty_mel,
        )

    if pcm.size < _FRAME_WIN:
        padded = np.zeros(_FRAME_WIN, dtype=np.float32)
        padded[: pcm.size] = pcm
        frames = padded[None, :]
    else:
        frames = np.lib.stride_tricks.sliding_window_view(pcm, _FRAME_WIN)[::_FRAME_HOP]

    n_frames = frames.shape[0]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-16)
    frame_dbfs = 20.0 * np.log10(np.maximum(frame_rms, 1e-8))

    noise_floor_db = float(np.percentile(frame_dbfs, 15))
    active_thresh_db = max(SILENCE_FLOOR_DBFS, min(rms_db - 11.0, noise_floor_db + 8.0))
    active_mask = frame_dbfs >= active_thresh_db
    if not np.any(active_mask):
        active_mask = frame_dbfs >= (float(np.max(frame_dbfs)) - 12.0)

    n_active = int(np.sum(active_mask))
    active_duration_sec = n_active * (_FRAME_HOP / float(TARGET_DSP_SR))
    active_rms_db = float(np.mean(frame_dbfs[active_mask])) if n_active > 0 else rms_db

    # Longest contiguous active run via vectorized run-length boundaries
    padded_act = np.concatenate([[False], active_mask, [False]])
    transitions = np.flatnonzero(padded_act[1:] != padded_act[:-1])
    max_contig_active = int(np.max(transitions[1::2] - transitions[0::2])) if transitions.size >= 2 else 0
    max_contig_sec = max_contig_active * (_FRAME_HOP / float(TARGET_DSP_SR))

    # Single shared 1024-pt STFT power spectrum ONLY on active frames (serves both Mel-DSP & autocorr!)
    act_frames = frames[active_mask]
    act_frames_zm = act_frames - np.mean(act_frames, axis=1, keepdims=True)
    spec = np.fft.rfft(act_frames_zm * _DSP["hann"][None, :], n=_N_FFT, axis=1)
    act_power = (spec.real * spec.real + spec.imag * spec.imag + 1e-16).astype(np.float32)
    freqs = _DSP["freqs"]

    mean_power = np.mean(act_power, axis=0)
    total_p = float(np.sum(mean_power[1:])) + 1e-15

    # Narrowband single-tone detector: top-5 bin concentration (@ 15.6 Hz/bin, 5 bins = ~78 Hz span)
    sorted_bins = np.sort(mean_power[1:])
    top3_conc = float(np.sum(sorted_bins[-5:])) / total_p

    # Band energy ratios
    mask_85_450 = (freqs >= 85.0) & (freqs <= 450.0)
    mask_300_3400 = (freqs >= 300.0) & (freqs <= 3400.0)
    mask_800_4000 = (freqs >= 800.0) & (freqs <= 4000.0)
    mask_80_6000 = (freqs >= 80.0) & (freqs <= 6000.0)

    low_f0_band_ratio = float(np.sum(mean_power[mask_85_450])) / total_p
    vocal_band_ratio = float(np.sum(mean_power[mask_300_3400])) / total_p
    formant_800_4000_ratio = float(np.sum(mean_power[mask_800_4000])) / total_p
    centroid_hz = float(np.sum(freqs[1:] * mean_power[1:])) / total_p

    # Per-frame spectral flatness across 80..6000 Hz on active frames
    sub_p = act_power[:, mask_80_6000]
    geom_mean = np.exp(np.mean(np.log(np.maximum(sub_p, 1e-16)), axis=1))
    arith_mean = np.mean(sub_p, axis=1) + 1e-16
    spectral_flatness = float(np.median(geom_mean / arith_mean))

    # Log-Mel filterbank (dB) on active frames
    mel_energy = np.maximum(act_power @ _DSP["mel_fb"].T, 1e-14)
    active_log_mel_db = (10.0 * np.log10(mel_energy)).astype(np.float32)

    # Formant prominence (peak-to-smooth-baseline dynamic range in 300..4500 Hz Mel bands, Fant-corrected)
    mean_fant_res = np.mean(active_log_mel_db, axis=0) - _DSP["fant_prior_db"]
    formant_prominence_db = float(np.percentile(mean_fant_res[4:28], 90) - np.percentile(mean_fant_res[4:28], 20))

    # Syllable envelope modulation (1.2 - 9.0 Hz @ 50 Hz frame rate) + temporal variation
    if n_frames >= 10:
        env_norm = frame_rms / max(float(np.mean(frame_rms)), 1e-8)
        env_ac = env_norm - float(np.mean(env_norm))
        n_env_fft = max(64, 1 << (n_frames - 1).bit_length())
        env_spec = np.abs(np.fft.rfft(env_ac * np.hanning(n_frames), n=n_env_fft)) ** 2
        env_freqs = np.fft.rfftfreq(n_env_fft, d=_FRAME_HOP / float(TARGET_DSP_SR))
        syl_band = (env_freqs >= 1.2) & (env_freqs <= 9.0)
        syllable_mod_ratio = float(np.sum(env_spec[syl_band])) / (float(np.sum(env_spec[1:])) + 1e-12)
        env_cv = float(np.std(frame_rms[active_mask]) / max(float(np.mean(frame_rms[active_mask])), 1e-8))
        # Spectral flux across Mel bands (stationary fan/tone -> ~0; speech articulation -> high)
        if active_log_mel_db.shape[0] >= 3:
            mel_flux = float(np.mean(np.abs(np.diff(active_log_mel_db, axis=0)))) * 0.65
        else:
            mel_flux = 0.0
        syllable_mod_depth = round(min(1.5, 0.55 * env_cv * (0.5 + syllable_mod_ratio) + 0.08 * mel_flux), 4)
    else:
        syllable_mod_depth = 0.0
        mel_flux = 0.0

    # Frame-level true-period pitch + harmonicity reusing precomputed `act_power`
    f0_all, harm_all = _estimate_frame_f0_and_harmonicity(act_power, n_frames, active_mask)
    f0_act = f0_all[active_mask]
    harm_act = harm_all[active_mask]

    human_voiced_act = (f0_act >= 85.0) & (f0_act <= 420.0) & (harm_act >= 0.34)
    # Tonal high-frequency chirps/whistles have strong narrowband periodicity (harm >= 0.58), unlike aspirated whisper
    high_chirp_act = (f0_act > 650.0) & (harm_act >= 0.58)

    n_voiced = int(np.sum(human_voiced_act))
    voiced_duration_sec = n_voiced * (_FRAME_HOP / float(TARGET_DSP_SR))
    voiced_frame_ratio = float(n_voiced) / float(max(1, n_active))
    high_chirp_ratio = float(np.sum(high_chirp_act)) / float(max(1, n_active))

    all_pitched = f0_act[harm_act >= 0.50]
    if n_voiced >= 2:
        f0_median_hz = float(np.median(f0_act[human_voiced_act]))
        f0_std_hz = float(np.std(f0_act[human_voiced_act]))
    elif all_pitched.size > 0:
        f0_median_hz = float(np.median(all_pitched))
        f0_std_hz = float(np.std(all_pitched))
    else:
        f0_median_hz = 0.0
        f0_std_hz = 0.0

    harmonicity_med = float(np.median(harm_act[human_voiced_act])) if n_voiced >= 2 else float(np.median(harm_act))

    # Overtone richness above 1.65 * F0 (pure sine wave at 200 Hz or 440 Hz has ~0 overtone energy!)
    ref_f0 = f0_median_hz if f0_median_hz > 60.0 else 200.0
    overtone_mask = freqs >= min(7000.0, max(320.0, 1.65 * ref_f0))
    overtone_ratio = float(np.sum(mean_power[overtone_mask])) / total_p

    # Fundamental presence check: separates real vocal cords at F0 from missing-fundamental 2f+3f bell/chime chords
    if f0_median_hz >= 85.0:
        f0_band_mask = (freqs >= 0.78 * f0_median_hz) & (freqs <= 1.22 * f0_median_hz)
        f0_fundamental_ratio = float(np.sum(mean_power[f0_band_mask])) / total_p
    else:
        f0_fundamental_ratio = 0.0

    ambient_fp = _compute_ambient_fingerprint_0b(active_log_mel_db, rms_db, centroid_hz)
    voiced_log_mel = active_log_mel_db[human_voiced_act] if n_voiced > 0 else empty_mel
    voiced_f0 = f0_act[human_voiced_act] if n_voiced > 0 else empty_f0

    acoustics: dict[str, Any] = {
        "duration_sec": round(duration_sec, 4),
        "active_duration_sec": round(active_duration_sec, 4),
        "voiced_duration_sec": round(voiced_duration_sec, 4),
        "rms_db": round(rms_db, 2),
        "active_rms_db": round(active_rms_db, 2),
        "voiced_frame_ratio": round(voiced_frame_ratio, 4),
        "f0_median_hz": round(f0_median_hz, 1),
        "harmonicity": round(harmonicity_med, 4),
        "vocal_band_ratio": round(vocal_band_ratio, 4),
        "formant_800_4000_ratio": round(formant_800_4000_ratio, 4),
        "formant_prominence_db": round(formant_prominence_db, 2),
        "spectral_flatness": round(spectral_flatness, 4),
        "syllable_mod_depth": round(syllable_mod_depth, 4),
        "mel_flux_db": round(mel_flux, 3),
        "crest_factor": round(crest_factor, 2),
        "narrowband_concentration": round(top3_conc, 4),
        "overtone_ratio": round(overtone_ratio, 4),
        "centroid_hz": round(centroid_hz, 1),
    }
    if ast_speech_score is not None:
        acoustics["ast_speech_score"] = round(float(ast_speech_score), 4)
    if ast_animal_score is not None:
        acoustics["ast_animal_score"] = round(float(ast_animal_score), 4)

    # --- Ordered Stage-A Rejection / Acceptance Rules ---

    # 1. Impulses / clicks / short taps / dish clinks
    is_click_train = crest_factor > 9.5 and max_contig_sec < 0.14 and voiced_frame_ratio < 0.25
    if duration_sec < MIN_SPEECH_ACTIVE_SEC or active_duration_sec < 0.18 or is_click_train:
        if duration_sec < MIN_SPEECH_ACTIVE_SEC or crest_factor > 7.5 or max_contig_sec < 0.14:
            return StageASpeechVerdict(
                is_silence=False,
                is_human_speech=False,
                is_whisper=False,
                reject_reason="impulse_click",
                sound_category="impulse",
                acoustics=acoustics,
                ambient_fingerprint=ambient_fp,
                voiced_log_mel_db=voiced_log_mel,
                voiced_f0_hz=voiced_f0,
                active_log_mel_db=active_log_mel_db,
            )

    # 2. High-frequency animal vocalizations / tonal bird chirps (F0 > 650 Hz with strong periodicity)
    is_high_animal = (
        (high_chirp_ratio >= 0.22 and voiced_frame_ratio < 0.20)
        or (f0_median_hz > 650.0 and harmonicity_med >= 0.58 and voiced_frame_ratio < 0.20)
        or (centroid_hz > 2150.0 and low_f0_band_ratio < 0.04 and high_chirp_ratio >= 0.15)
    )
    if ast_animal_score is not None and ast_animal_score >= 0.40 and (ast_speech_score or 0.0) < 0.15:
        is_high_animal = True

    if is_high_animal:
        return StageASpeechVerdict(
            is_silence=False,
            is_human_speech=False,
            is_whisper=False,
            reject_reason="animal_or_high_freq",
            sound_category="animal_or_chirp",
            acoustics=acoustics,
            ambient_fingerprint=ambient_fp,
            voiced_log_mel_db=voiced_log_mel,
            voiced_f0_hz=voiced_f0,
            active_log_mel_db=active_log_mel_db,
        )

    # 3. Pure sine tones / narrowband test tones / steady electronic beeps (e.g., 440 Hz tone)
    is_narrowband_tone = (
        top3_conc >= 0.68
        or (overtone_ratio < 0.035 and spectral_flatness < 0.04)
        or (top3_conc >= 0.48 and mel_flux < 0.45 and syllable_mod_depth < 0.08)
    )
    if is_narrowband_tone:
        return StageASpeechVerdict(
            is_silence=False,
            is_human_speech=False,
            is_whisper=False,
            reject_reason="narrowband_tone",
            sound_category="tone",
            acoustics=acoustics,
            ambient_fingerprint=ambient_fp,
            voiced_log_mel_db=voiced_log_mel,
            voiced_f0_hz=voiced_f0,
            active_log_mel_db=active_log_mel_db,
        )

    # 4. Aspirated Whisper Detector (-42..-24 dBFS core window, smooth flatness < 0.55, 800-4000 Hz formants)
    rms_in_whisper_band = (-44.5 <= rms_db <= -21.5) or (-44.5 <= active_rms_db <= -21.5)
    is_whisper = (
        voiced_frame_ratio < 0.24
        and harmonicity_med < 0.58
        and top3_conc < 0.22
        and rms_in_whisper_band
        and active_duration_sec >= 0.28
        and formant_800_4000_ratio >= 0.38
        and 0.02 <= spectral_flatness < 0.55
        and formant_prominence_db >= 5.2
        and (syllable_mod_depth >= 0.16 or mel_flux >= 1.35)
    )

    # 5. Voiced Foreground Human Speech (English, Tamil, Tanglish, soft or projected)
    has_speech_modulation = syllable_mod_depth >= 0.11 or mel_flux >= 0.85
    is_mechanical_chord_or_chime = (
        (f0_median_hz >= 210.0 and f0_fundamental_ratio < 0.02)
        or (top3_conc >= 0.34 and f0_std_hz < 1.2)
    )
    is_voiced_speech = (
        active_duration_sec >= 0.24
        and max_contig_sec >= 0.12
        and voiced_frame_ratio >= 0.22
        and 85.0 <= f0_median_hz <= 420.0
        and vocal_band_ratio >= 0.18
        and spectral_flatness < 0.58
        and overtone_ratio >= 0.04
        and has_speech_modulation
        and not is_mechanical_chord_or_chime
    )

    # Optional AST-AudioSet fusion when available
    if ast_speech_score is not None:
        if ast_speech_score >= 0.38 and active_duration_sec >= 0.26 and spectral_flatness < 0.62:
            if 80.0 <= f0_median_hz <= 450.0 or rms_in_whisper_band:
                is_voiced_speech = True
        elif ast_speech_score < 0.05 and voiced_frame_ratio < 0.35 and not is_whisper:
            is_voiced_speech = False

    if is_whisper:
        return StageASpeechVerdict(
            is_silence=False,
            is_human_speech=True,
            is_whisper=True,
            reject_reason="",
            sound_category="whisper",
            acoustics=acoustics,
            ambient_fingerprint=ambient_fp,
            voiced_log_mel_db=voiced_log_mel,
            voiced_f0_hz=voiced_f0,
            active_log_mel_db=active_log_mel_db,
        )

    if is_voiced_speech:
        return StageASpeechVerdict(
            is_silence=False,
            is_human_speech=True,
            is_whisper=False,
            reject_reason="",
            sound_category="speech",
            acoustics=acoustics,
            ambient_fingerprint=ambient_fp,
            voiced_log_mel_db=voiced_log_mel,
            voiced_f0_hz=voiced_f0,
            active_log_mel_db=active_log_mel_db,
        )

    # Steady fan, broadband noise, dish clatter, coughs without sustained speech
    reason = "impulse_click" if (crest_factor > 8.0 and active_duration_sec < 0.32) else "non_speech_noise"
    return StageASpeechVerdict(
        is_silence=False,
        is_human_speech=False,
        is_whisper=False,
        reject_reason=reason,
        sound_category="ambient",
        acoustics=acoustics,
        ambient_fingerprint=ambient_fp,
        voiced_log_mel_db=voiced_log_mel,
        voiced_f0_hz=voiced_f0,
        active_log_mel_db=active_log_mel_db,
    )


def _estimate_formant_invariants_0b(mean_fant_residual_db: np.ndarray) -> tuple[float, float, float]:
    """Estimate smooth vocal-tract formant resonances `(F1, F2, F3)` in Hz from Fant-residual Mel envelope."""
    smoothed = _DSP["smooth_proj"] @ mean_fant_residual_db
    centers = _DSP["mel_center_hz"]

    def _band_peak_hz(f_lo: float, f_hi: float, fallback_hz: float) -> float:
        idx = np.flatnonzero((centers >= f_lo) & (centers <= f_hi))
        if idx.size == 0:
            return fallback_hz
        sub = smoothed[idx]
        # Softmax-weighted centroid around regional peak for continuous VTL sensitivity
        weights = np.exp(np.clip((sub - float(np.max(sub))) * 0.45, -12.0, 0.0))
        return float(np.sum(centers[idx] * weights) / max(float(np.sum(weights)), 1e-8))

    f1 = _band_peak_hz(260.0, 880.0, 500.0)
    f2 = _band_peak_hz(max(920.0, f1 + 280.0), 2350.0, 1500.0)
    f3 = _band_peak_hz(max(1950.0, f2 + 350.0), 3800.0, 2550.0)
    return f1, f2, f3


def extract_vocal_tract_embedding_0b(
    audio: np.ndarray | bytes,
    sample_rate: int = TARGET_DSP_SR,
    *,
    stage_a: StageASpeechVerdict | None = None,
) -> dict[str, Any]:
    """Extract deterministic `0B` language-independent speaker embedding (20-d liftered Mel-cepstrum + VTL/F0).

    Subtracts Fant's `-6 dB/octave` universal radiation curve before computing the 20-dim liftered
    Mel-cepstral vocal-tract transfer function across voiced frames (or aspirated formant frames for
    whispers), combined with vocal-tract length (`F1/F2/F3` dispersion) and centered `log2(F0)` invariants.
    """
    verdict = stage_a if stage_a is not None else analyze_foreground_speech_gate_0b(audio, sample_rate)
    if verdict.voiced_log_mel_db.shape[0] >= 3:
        mel_frames = verdict.voiced_log_mel_db
    elif verdict.active_log_mel_db.shape[0] >= 1:
        mel_frames = verdict.active_log_mel_db
    else:
        zero_emb = np.zeros(_CEPSTRAL_DIM + 6, dtype=np.float32)
        return {
            "embedding": zero_emb,
            "cepstral_20d": np.zeros(_CEPSTRAL_DIM, dtype=np.float32),
            "backend": "vocal-tract-0b-v1",
            "f1_hz": 0.0,
            "f2_hz": 0.0,
            "f3_hz": 0.0,
            "f0_hz": 0.0,
        }

    # Remove per-frame loudness (c_0 gain invariance)
    frame_centered = mel_frames - np.mean(mel_frames, axis=1, keepdims=True)

    # Trimmed 15..85% mean across frames suppresses transient English vs Tamil consonant bursts
    if frame_centered.shape[0] >= 8:
        lo_q = np.percentile(frame_centered, 15, axis=0)
        hi_q = np.percentile(frame_centered, 85, axis=0)
        clipped = np.clip(frame_centered, lo_q[None, :], hi_q[None, :])
        ltas_centered = np.mean(clipped, axis=0).astype(np.float32)
    else:
        ltas_centered = np.mean(frame_centered, axis=0).astype(np.float32)

    # Project out 1D linear log-frequency source slope so voiced (-6 dB/oct) & whispered (+3 dB/oct)
    # excitation share the exact same Vocal-Tract Cavity Transfer Function H_VT(f)!
    log_f_u = _DSP["log_freq_unit"]
    source_slope = float(np.dot(ltas_centered, log_f_u))
    ltas_vt = (ltas_centered - source_slope * log_f_u).astype(np.float32)

    # 20-dim liftered Mel-cepstral vocal-tract envelope (scaled to ~unit variance per coordinate)
    raw_cep = _DSP["dct_basis"] @ ltas_vt
    cepstral_20d = (raw_cep * _DSP["cepstral_weight"] * 0.16).astype(np.float32)

    # Formant-ratio & Vocal-Tract-Length (VTL) dispersion invariants
    f1_hz, f2_hz, f3_hz = _estimate_formant_invariants_0b(ltas_vt)
    vtl_f1 = math.log2(max(f1_hz, 200.0) / 500.0) * 1.6
    vtl_f2 = math.log2(max(f2_hz, 700.0) / 1500.0) * 1.8
    vtl_f3 = math.log2(max(f3_hz, 1500.0) / 2550.0) * 2.2
    vtl_mean_scale = ((vtl_f1 + vtl_f2 + vtl_f3) / 3.0) * 1.5
    formant_dispersion = math.log2(max(f3_hz - f1_hz, 800.0) / 2050.0) * 1.6

    f0_med = float(np.median(verdict.voiced_f0_hz)) if verdict.voiced_f0_hz.size >= 2 else 0.0
    if verdict.is_whisper or f0_med <= 0.0:
        # Whispered speech is unvoiced: keep F0 coordinate neutral so vocal-tract resonances drive match
        log_f0_inv = 0.0
    else:
        log_f0_inv = math.log2(f0_med / 155.0) * 2.25

    invariants = np.array(
        [vtl_f1, vtl_f2, vtl_f3, vtl_mean_scale, formant_dispersion, log_f0_inv],
        dtype=np.float32,
    )
    raw_vec = np.concatenate([cepstral_20d, invariants])
    norm = float(np.linalg.norm(raw_vec))
    emb = (raw_vec / norm).astype(np.float32) if norm > 1e-8 else raw_vec

    return {
        "embedding": emb,
        "cepstral_20d": cepstral_20d,
        "backend": "vocal-tract-0b-v1",
        "f1_hz": round(f1_hz, 1),
        "f2_hz": round(f2_hz, 1),
        "f3_hz": round(f3_hz, 1),
        "f0_hz": round(f0_med, 1),
    }


class _LazyNeuralSpeakerEmbedder:
    """Fail-safe lazy loader for cached `ECAPA-TDNN` (`speechbrain`) or `WavLM-SV` (`transformers`).

    Never blocks or downloads weights from the internet unless `allow_download=True` or
    `CLOVER_SPEAKER_ALLOW_HF_DOWNLOAD=1` is explicitly set, guaranteeing instant offline/CI safety.
    """

    def __init__(self, *, allow_download: bool = False, device: str | None = None) -> None:
        env_dl = str(os.environ.get("CLOVER_SPEAKER_ALLOW_HF_DOWNLOAD", "")).strip().lower() in {
            "1",
            "true",
            "yes",
        }
        self._allow_download = bool(allow_download or env_dl)
        self._requested_device = device
        self._lock = threading.Lock()
        self._probed = False
        self._backend_name = "none"
        self._runner: Callable[[np.ndarray], np.ndarray | None] | None = None

    @staticmethod
    def _has_hf_cached_repo(repo_id: str) -> bool:
        hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        hub_dir = os.environ.get("HUGGINGFACE_HUB_CACHE") or os.path.join(hf_home, "hub")
        folder = "models--" + repo_id.replace("/", "--")
        snaps = os.path.join(hub_dir, folder, "snapshots")
        return os.path.isdir(snaps) and bool(os.listdir(snaps))

    def _probe_once(self) -> None:
        if self._probed:
            return
        with self._lock:
            if self._probed:
                return
            self._probed = True
            if str(os.environ.get("CLOVER_DISABLE_NEURAL_SPEAKER_LOCK", "")).strip() == "1":
                return
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return

            dev = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")

            # Option 1: speechbrain/spkrec-ecapa-voxceleb
            ecapa_repo = "speechbrain/spkrec-ecapa-voxceleb"
            if self._allow_download or self._has_hf_cached_repo(ecapa_repo):
                try:
                    try:
                        from speechbrain.inference.speaker import EncoderClassifier  # type: ignore[import-not-found]
                    except ImportError:
                        from speechbrain.pretrained import EncoderClassifier  # type: ignore[import-not-found]

                    classifier = EncoderClassifier.from_hparams(
                        source=ecapa_repo,
                        run_opts={"device": dev},
                    )

                    def _run_ecapa(pcm_16k: np.ndarray) -> np.ndarray | None:
                        with torch.inference_mode():
                            wav_t = torch.from_numpy(pcm_16k).unsqueeze(0).to(dev)
                            emb_t = classifier.encode_batch(wav_t).squeeze().detach().float().cpu().numpy()
                        vec = np.asarray(emb_t, dtype=np.float32).reshape(-1)
                        nrm = float(np.linalg.norm(vec))
                        return (vec / nrm).astype(np.float32) if nrm > 1e-8 else None

                    self._backend_name = "ecapa-tdnn"
                    self._runner = _run_ecapa
                    return
                except Exception:
                    pass

            # Option 2: microsoft/wavlm-base-plus-sv via transformers
            wavlm_repo = "microsoft/wavlm-base-plus-sv"
            if self._allow_download or self._has_hf_cached_repo(wavlm_repo):
                try:
                    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector  # type: ignore[import-not-found]

                    fe = AutoFeatureExtractor.from_pretrained(
                        wavlm_repo,
                        local_files_only=not self._allow_download,
                    )
                    model = AutoModelForAudioXVector.from_pretrained(
                        wavlm_repo,
                        local_files_only=not self._allow_download,
                    ).to(dev)
                    model.eval()

                    def _run_wavlm(pcm_16k: np.ndarray) -> np.ndarray | None:
                        inputs = fe(
                            pcm_16k,
                            sampling_rate=TARGET_DSP_SR,
                            return_tensors="pt",
                            padding=True,
                        )
                        inputs = {k: v.to(dev) for k, v in inputs.items()}
                        with torch.inference_mode():
                            emb_t = model(**inputs).embeddings.squeeze().detach().float().cpu().numpy()
                        vec = np.asarray(emb_t, dtype=np.float32).reshape(-1)
                        nrm = float(np.linalg.norm(vec))
                        return (vec / nrm).astype(np.float32) if nrm > 1e-8 else None

                    self._backend_name = "wavlm-sv"
                    self._runner = _run_wavlm
                    return
                except Exception:
                    pass

    def embed(self, pcm_16k: np.ndarray) -> tuple[np.ndarray | None, str]:
        self._probe_once()
        if self._runner is None:
            return None, "none"
        try:
            vec = self._runner(pcm_16k)
            if vec is not None and vec.size >= 8 and np.all(np.isfinite(vec)):
                return vec, self._backend_name
        except Exception:
            pass
        return None, "none"


@dataclass
class _CentroidEntry:
    slot: str
    vector: np.ndarray
    updates: int = 1


@dataclass
class _SessionVoiceState:
    session_key: str
    mode: str = HEAR_MODE_MY_VOICE
    lock_status: str = "learning"
    centroids_by_backend: dict[str, list[_CentroidEntry]] = field(default_factory=dict)
    pending_learning_sec: float = 0.0
    pending_learning_vecs: dict[str, list[np.ndarray]] = field(default_factory=dict)
    enrolled_turns: int = 0
    last_owner_verified_ts: float = 0.0
    consecutive_other_speaker_rejects: int = 0
    last_non_speech_accept_ts: float = -1e9
    last_non_speech_fingerprint: np.ndarray | None = None
    updated_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class HearGateDecision:
    """Immutable decision from `SpeakerVoiceLockManager` supporting both attribute and dict access."""

    accepted: bool
    mode: str
    reject_reason: str
    lock_status: str
    is_human_speech: bool
    is_whisper: bool
    sound_category: str
    speaker_similarity: float | None
    speaker_threshold: float | None
    matched_centroid_slot: str
    embedding_backend: str
    centroid_count: int
    consecutive_rejects: int
    suggest_reset: bool
    reset_hint: str
    stage_a_ms: float
    total_ms: float
    acoustics: dict[str, Any]
    cooldown_remaining_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "mode": self.mode,
            "reject_reason": self.reject_reason,
            "lock_status": self.lock_status,
            "is_human_speech": self.is_human_speech,
            "is_whisper": self.is_whisper,
            "sound_category": self.sound_category,
            "speaker_similarity": self.speaker_similarity,
            "speaker_threshold": self.speaker_threshold,
            "matched_centroid_slot": self.matched_centroid_slot,
            "embedding_backend": self.embedding_backend,
            "centroid_count": self.centroid_count,
            "consecutive_rejects": self.consecutive_rejects,
            "suggest_reset": self.suggest_reset,
            "reset_hint": self.reset_hint,
            "stage_a_ms": self.stage_a_ms,
            "total_ms": self.total_ms,
            "acoustics": dict(self.acoustics),
            "cooldown_remaining_sec": self.cooldown_remaining_sec,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()

    def keys(self) -> Iterator[str]:
        return iter(self.to_dict().keys())


def _cosine_similarity(a: np.ndarray, b: np.ndarray, *, ignore_last_dim: bool = False) -> float:
    if a.shape != b.shape or a.size == 0:
        return 0.0
    va = a[:-1] if (ignore_last_dim and a.size > 4) else a
    vb = b[:-1] if (ignore_last_dim and b.size > 4) else b
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    return (arr / nrm).astype(np.float32) if nrm > 1e-8 else arr


class SpeakerVoiceLockManager:
    """Thread-safe 2-Mode Live Hearing (`My Voice` vs. `All Sounds`) & Multi-Centroid Voiceprint Manager."""

    def __init__(
        self,
        *,
        max_sessions: int = 256,
        neural_embed_fn: Callable[[np.ndarray, int], np.ndarray | None] | None = None,
        allow_neural_download: bool = False,
        base_threshold_0b: float = 0.56,
        high_conf_threshold_0b: float = 0.74,
        base_threshold_neural: float = 0.50,
        high_conf_threshold_neural: float = 0.68,
        ema_alpha: float = EMA_ALPHA_HIGH_CONF,
        hysteresis_sec: float = CONVERSATIONAL_HYSTERESIS_SEC,
        whisper_relaxation: float = WHISPER_THRESHOLD_RELAX,
        all_sounds_cooldown_sec: float = ALL_SOUNDS_COOLDOWN_SEC,
    ) -> None:
        self._max_sessions = max(8, int(max_sessions))
        self._custom_neural_fn = neural_embed_fn
        self._lazy_neural = _LazyNeuralSpeakerEmbedder(allow_download=allow_neural_download)
        self._base_thresh_0b = float(base_threshold_0b)
        self._high_conf_0b = float(high_conf_threshold_0b)
        self._base_thresh_neural = float(base_threshold_neural)
        self._high_conf_neural = float(high_conf_threshold_neural)
        self._ema_alpha = float(np.clip(ema_alpha, 0.01, 0.80))
        self._hysteresis_sec = float(max(0.0, hysteresis_sec))
        self._whisper_relax = float(max(0.0, whisper_relaxation))
        self._cooldown_sec = float(max(0.0, all_sounds_cooldown_sec))
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, _SessionVoiceState] = OrderedDict()

    def _get_or_create_session(self, session_key: str, now_ts: float) -> _SessionVoiceState:
        key = str(session_key or "default").strip() or "default"
        st = self._sessions.get(key)
        if st is not None:
            self._sessions.move_to_end(key)
            st.updated_at = now_ts
            return st
        st = _SessionVoiceState(session_key=key, updated_at=now_ts)
        self._sessions[key] = st
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return st

    def set_mode(self, session_key: str, mode: str) -> str:
        """Persist canonical hearing mode (`'my_voice'` or `'all_sounds'`) for `session_key`."""
        canon = normalize_hear_mode_0b(mode)
        with self._lock:
            st = self._get_or_create_session(session_key, time.monotonic())
            st.mode = canon
        return canon

    def get_mode(self, session_key: str) -> str:
        with self._lock:
            st = self._sessions.get(str(session_key or "default").strip() or "default")
            return st.mode if st is not None else HEAR_MODE_MY_VOICE

    def reset_voice(self, session_key: str = "default") -> dict[str, Any]:
        """Clear all learned speaker centroids immediately and return `lock_status='learning'`."""
        key = str(session_key or "default").strip() or "default"
        with self._lock:
            st = self._get_or_create_session(key, time.monotonic())
            st.centroids_by_backend.clear()
            st.pending_learning_sec = 0.0
            st.pending_learning_vecs.clear()
            st.enrolled_turns = 0
            st.last_owner_verified_ts = 0.0
            st.consecutive_other_speaker_rejects = 0
            st.lock_status = "learning"
            return {
                "session_key": st.session_key,
                "mode": st.mode,
                "lock_status": st.lock_status,
                "centroid_count": 0,
                "consecutive_rejects": 0,
                "suggest_reset": False,
            }

    def get_session_status(self, session_key: str = "default") -> dict[str, Any]:
        """Inspect current voice lock state (`mode`, `lock_status`, `centroid_count`, `suggest_reset`)."""
        key = str(session_key or "default").strip() or "default"
        with self._lock:
            st = self._sessions.get(key)
            if st is None:
                return {
                    "session_key": key,
                    "mode": HEAR_MODE_MY_VOICE,
                    "lock_status": "learning",
                    "centroid_count": 0,
                    "centroid_slots": [],
                    "consecutive_rejects": 0,
                    "suggest_reset": False,
                    "reset_hint": "",
                }
            best_list = max(st.centroids_by_backend.values(), key=len, default=[])
            suggest = st.consecutive_other_speaker_rejects >= CONSECUTIVE_REJECT_HINT_COUNT
            return {
                "session_key": st.session_key,
                "mode": st.mode,
                "lock_status": st.lock_status,
                "centroid_count": len(best_list),
                "centroid_slots": [c.slot for c in best_list],
                "consecutive_rejects": st.consecutive_other_speaker_rejects,
                "suggest_reset": suggest,
                "reset_hint": RESET_VOICE_HINT if suggest else "",
            }

    def check_all_sounds_cooldown(
        self,
        session_key: str,
        *,
        is_human_speech: bool,
        ambient_fingerprint: np.ndarray | None = None,
        now_ts: float | None = None,
        cooldown_sec: float | None = None,
    ) -> tuple[bool, float]:
        """`4.0s` anti-flood cooldown helper for repetitive non-speech loops unless human speech is present.

        Returns `(allowed, cooldown_remaining_sec)`.
        """
        if is_human_speech:
            return True, 0.0
        ts = float(now_ts) if now_ts is not None else time.monotonic()
        win_sec = self._cooldown_sec if cooldown_sec is None else float(max(0.0, cooldown_sec))
        if win_sec <= 0.0:
            return True, 0.0

        with self._lock:
            st = self._get_or_create_session(session_key, ts)
            elapsed = ts - st.last_non_speech_accept_ts
            if 0.0 <= elapsed < win_sec:
                # Throttle repetitive ambient/animal loop (if no fingerprint supplied, treat repeated calls as loop;
                # if fingerprint supplied, check acoustic loop similarity >= 0.85 so distinct new events pass!)
                is_repetitive = True
                if ambient_fingerprint is not None and st.last_non_speech_fingerprint is not None:
                    fp_sim = _cosine_similarity(ambient_fingerprint, st.last_non_speech_fingerprint)
                    is_repetitive = fp_sim >= 0.85
                if is_repetitive:
                    return False, round(win_sec - elapsed, 3)

            st.last_non_speech_accept_ts = ts
            if ambient_fingerprint is not None and ambient_fingerprint.size > 0:
                st.last_non_speech_fingerprint = ambient_fingerprint.copy()
            return True, 0.0

    def _extract_embeddings(
        self,
        pcm_16k: np.ndarray,
        stage_a: StageASpeechVerdict,
    ) -> tuple[str, np.ndarray, dict[str, np.ndarray]]:
        """Compute primary embedding (neural when available, else `0B` vocal-tract) + parallel `0B` backup."""
        vt_info = extract_vocal_tract_embedding_0b(pcm_16k, TARGET_DSP_SR, stage_a=stage_a)
        emb_0b = vt_info["embedding"]
        by_backend: dict[str, np.ndarray] = {"vocal-tract-0b-v1": emb_0b}

        neural_vec: np.ndarray | None = None
        neural_name = "none"
        if self._custom_neural_fn is not None:
            try:
                cand = self._custom_neural_fn(pcm_16k, TARGET_DSP_SR)
                if cand is not None:
                    arr = _l2_normalize(np.asarray(cand, dtype=np.float32))
                    if arr.size >= 4 and np.all(np.isfinite(arr)):
                        neural_vec = arr
                        neural_name = "custom-neural"
            except Exception:
                neural_vec = None
        else:
            neural_vec, neural_name = self._lazy_neural.embed(pcm_16k)

        if neural_vec is not None and neural_name != "none":
            by_backend[neural_name] = neural_vec
            return neural_name, neural_vec, by_backend

        return "vocal-tract-0b-v1", emb_0b, by_backend

    def evaluate(
        self,
        audio: np.ndarray | bytes,
        sample_rate: int = TARGET_DSP_SR,
        *,
        mode: str | None = None,
        session_key: str = "default",
        ast_speech_score: float | None = None,
        ast_animal_score: float | None = None,
        now_ts: float | None = None,
        enable_ambient_cooldown: bool = True,
    ) -> HearGateDecision:
        """Evaluate incoming audio clip under `'my_voice'` or `'all_sounds'` mode."""
        t_start = time.perf_counter()
        clock_now = float(now_ts) if now_ts is not None else time.monotonic()

        with self._lock:
            st = self._get_or_create_session(session_key, clock_now)
            if mode is not None:
                eff_mode = normalize_hear_mode_0b(mode)
                st.mode = eff_mode
            else:
                eff_mode = st.mode

        pcm_16k, _ = _coerce_mono_16k_0b(audio, sample_rate)
        verdict = analyze_foreground_speech_gate_0b(
            pcm_16k,
            TARGET_DSP_SR,
            ast_speech_score=ast_speech_score,
            ast_animal_score=ast_animal_score,
        )
        t_stage_a = (time.perf_counter() - t_start) * 1000.0

        # Both modes drop pure digital silence (< -52 dBFS)
        if verdict.is_silence:
            with self._lock:
                st = self._get_or_create_session(session_key, clock_now)
                c_count = max((len(v) for v in st.centroids_by_backend.values()), default=0)
                rej_cnt = st.consecutive_other_speaker_rejects
                sug = rej_cnt >= CONSECUTIVE_REJECT_HINT_COUNT
                lock_st = st.lock_status
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return HearGateDecision(
                accepted=False,
                mode=eff_mode,
                reject_reason="silence",
                lock_status=lock_st,
                is_human_speech=False,
                is_whisper=False,
                sound_category="silence",
                speaker_similarity=None,
                speaker_threshold=None,
                matched_centroid_slot="",
                embedding_backend="none",
                centroid_count=c_count,
                consecutive_rejects=rej_cnt,
                suggest_reset=sug,
                reset_hint=RESET_VOICE_HINT if sug else "",
                stage_a_ms=round(t_stage_a, 3),
                total_ms=round(total_ms, 3),
                acoustics=verdict.acoustics,
            )

        # --- Mode 2: "all_sounds" (alias "world_audio") ---
        if eff_mode == HEAR_MODE_ALL_SOUNDS:
            allowed = True
            rem_cd = 0.0
            if enable_ambient_cooldown and not verdict.is_human_speech:
                allowed, rem_cd = self.check_all_sounds_cooldown(
                    session_key,
                    is_human_speech=False,
                    ambient_fingerprint=verdict.ambient_fingerprint,
                    now_ts=clock_now,
                )
            with self._lock:
                st = self._get_or_create_session(session_key, clock_now)
                c_count = max((len(v) for v in st.centroids_by_backend.values()), default=0)
                lock_st = st.lock_status
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return HearGateDecision(
                accepted=allowed,
                mode=HEAR_MODE_ALL_SOUNDS,
                reject_reason="" if allowed else "ambient_cooldown",
                lock_status=lock_st,
                is_human_speech=verdict.is_human_speech,
                is_whisper=verdict.is_whisper,
                sound_category=verdict.sound_category,
                speaker_similarity=None,
                speaker_threshold=None,
                matched_centroid_slot="",
                embedding_backend="none",
                centroid_count=c_count,
                consecutive_rejects=0,
                suggest_reset=False,
                reset_hint="",
                stage_a_ms=round(t_stage_a, 3),
                total_ms=round(total_ms, 3),
                acoustics=verdict.acoustics,
                cooldown_remaining_sec=rem_cd,
            )

        # --- Mode 1.5: "auto" (Zero-Button Unified Attention) or "meeting_room" ---
        # Raw scene audio is already stored in the 60s Ring Buffer for retroactive animal/sound recall;
        # pass all human speech to MeetingEarHG4Organ + UnifiedAuditoryAttentionManager!
        if eff_mode in (HEAR_MODE_AUTO, HEAR_MODE_MEETING):
            with self._lock:
                st = self._get_or_create_session(session_key, clock_now)
                c_count = max((len(v) for v in st.centroids_by_backend.values()), default=0)
                lock_st = st.lock_status
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return HearGateDecision(
                accepted=bool(verdict.is_human_speech),
                mode=eff_mode,
                reject_reason="" if verdict.is_human_speech else (verdict.reject_reason or "non_speech_buffered_in_ring"),
                lock_status=lock_st,
                is_human_speech=verdict.is_human_speech,
                is_whisper=verdict.is_whisper,
                sound_category=verdict.sound_category,
                speaker_similarity=None,
                speaker_threshold=None,
                matched_centroid_slot="unified_attention" if eff_mode == HEAR_MODE_AUTO else "meeting_multi_speaker",
                embedding_backend="meeting_diarizer",
                centroid_count=c_count,
                consecutive_rejects=0,
                suggest_reset=False,
                reset_hint="",
                stage_a_ms=round(t_stage_a, 3),
                total_ms=round(total_ms, 3),
                acoustics=verdict.acoustics,
            )

        # --- Mode 1: "my_voice" ---
        # Stage A rejection: non-speech noises, pure tones, clicks, fans, animal chirps
        if not verdict.is_human_speech:
            with self._lock:
                st = self._get_or_create_session(session_key, clock_now)
                c_count = max((len(v) for v in st.centroids_by_backend.values()), default=0)
                rej_cnt = st.consecutive_other_speaker_rejects
                sug = rej_cnt >= CONSECUTIVE_REJECT_HINT_COUNT
                lock_st = st.lock_status
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return HearGateDecision(
                accepted=False,
                mode=HEAR_MODE_MY_VOICE,
                reject_reason=verdict.reject_reason or "non_speech_noise",
                lock_status=lock_st,
                is_human_speech=False,
                is_whisper=False,
                sound_category=verdict.sound_category,
                speaker_similarity=None,
                speaker_threshold=None,
                matched_centroid_slot="",
                embedding_backend="none",
                centroid_count=c_count,
                consecutive_rejects=rej_cnt,
                suggest_reset=sug,
                reset_hint=RESET_VOICE_HINT if sug else "",
                stage_a_ms=round(t_stage_a, 3),
                total_ms=round(total_ms, 3),
                acoustics=verdict.acoustics,
            )

        # Stage B: Language-Independent Speaker Voiceprint Lock
        primary_backend, primary_emb, all_embs = self._extract_embeddings(pcm_16k, verdict)
        voiced_sec = float(verdict.acoustics.get("voiced_duration_sec", 0.0))
        active_sec = float(verdict.acoustics.get("active_duration_sec", 0.0))

        is_neural = primary_backend != "vocal-tract-0b-v1"
        base_thresh = self._base_thresh_neural if is_neural else self._base_thresh_0b
        high_conf_thresh = self._high_conf_neural if is_neural else self._high_conf_0b
        min_floor = 0.34 if is_neural else 0.38

        with self._lock:
            st = self._get_or_create_session(session_key, clock_now)
            centroids = st.centroids_by_backend.get(primary_backend, [])

            # Turn 1 Auto-Enrollment (never lock owner out before centroid #0 exists!)
            if not centroids:
                st.consecutive_other_speaker_rejects = 0
                st.last_owner_verified_ts = clock_now
                qualifies_immediate = (not verdict.is_whisper) and (voiced_sec >= MIN_ENROLL_VOICED_SEC)
                if qualifies_immediate:
                    for b_name, b_vec in all_embs.items():
                        st.centroids_by_backend[b_name] = [_CentroidEntry(slot="normal", vector=b_vec.copy())]
                    st.pending_learning_sec = 0.0
                    st.pending_learning_vecs.clear()
                    st.enrolled_turns = 1
                    st.lock_status = "locked"
                    matched_slot = "enrolled_initial"
                    c_count = 1
                else:
                    # Short initial utterance (<1.0s voiced, e.g. "Hey Clover"): accept in "learning" & accumulate
                    gain_sec = voiced_sec if not verdict.is_whisper else active_sec * 0.5
                    st.pending_learning_sec += gain_sec
                    for b_name, b_vec in all_embs.items():
                        st.pending_learning_vecs.setdefault(b_name, []).append(b_vec.copy())
                    st.enrolled_turns += 1
                    if st.pending_learning_sec >= MIN_ENROLL_VOICED_SEC and not verdict.is_whisper:
                        for b_name, vec_list in st.pending_learning_vecs.items():
                            mean_v = _l2_normalize(np.mean(np.stack(vec_list, axis=0), axis=0))
                            st.centroids_by_backend[b_name] = [_CentroidEntry(slot="normal", vector=mean_v)]
                        st.pending_learning_sec = 0.0
                        st.pending_learning_vecs.clear()
                        st.lock_status = "locked"
                        matched_slot = "enrolled_initial"
                        c_count = 1
                    else:
                        st.lock_status = "learning"
                        matched_slot = "learning_pass"
                        c_count = 0

                total_ms = (time.perf_counter() - t_start) * 1000.0
                return HearGateDecision(
                    accepted=True,
                    mode=HEAR_MODE_MY_VOICE,
                    reject_reason="",
                    lock_status=st.lock_status,
                    is_human_speech=True,
                    is_whisper=verdict.is_whisper,
                    sound_category=verdict.sound_category,
                    speaker_similarity=1.0 if c_count >= 1 else None,
                    speaker_threshold=round(base_thresh, 4),
                    matched_centroid_slot=matched_slot,
                    embedding_backend=primary_backend,
                    centroid_count=c_count,
                    consecutive_rejects=0,
                    suggest_reset=False,
                    reset_hint="",
                    stage_a_ms=round(t_stage_a, 3),
                    total_ms=round(total_ms, 3),
                    acoustics=verdict.acoustics,
                )

            # Compute effective threshold with 20s conversational hysteresis + whisper relaxation (-0.08)
            eff_thresh = base_thresh
            if (
                st.last_owner_verified_ts > 0.0
                and 0.0 <= (clock_now - st.last_owner_verified_ts) <= self._hysteresis_sec
            ):
                eff_thresh -= HYSTERESIS_THRESHOLD_RELAX
            if verdict.is_whisper:
                eff_thresh -= self._whisper_relax
            eff_thresh = max(min_floor, eff_thresh)

            # Match against up to 3 owner centroids (for 0B whispers, ignore last F0-pitch coordinate)
            ignore_f0_dim = verdict.is_whisper and (primary_backend == "vocal-tract-0b-v1")
            best_idx = 0
            best_sim = -1.0
            for idx, entry in enumerate(centroids):
                sim = _cosine_similarity(primary_emb, entry.vector, ignore_last_dim=ignore_f0_dim)
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx

            if best_sim >= eff_thresh:
                # Owner verified!
                st.consecutive_other_speaker_rejects = 0
                st.last_owner_verified_ts = clock_now
                st.enrolled_turns += 1
                st.lock_status = "locked"
                matched_slot = centroids[best_idx].slot

                # Multi-centroid expansion (max 3: normal, second_register, whisper) + EMA alpha=0.2 update
                existing_slots = {c.slot for c in centroids}
                if (
                    verdict.is_whisper
                    and "whisper" not in existing_slots
                    and len(centroids) < MAX_SPEAKER_CENTROIDS
                    and active_sec >= 0.45
                ):
                    for b_name, b_vec in all_embs.items():
                        b_list = st.centroids_by_backend.setdefault(b_name, [])
                        if len(b_list) < MAX_SPEAKER_CENTROIDS:
                            b_list.append(_CentroidEntry(slot="whisper", vector=b_vec.copy()))
                    matched_slot = "whisper"
                elif (
                    not verdict.is_whisper
                    and voiced_sec >= 0.75
                    and best_sim < high_conf_thresh
                    and "second_register" not in existing_slots
                    and len(centroids) < MAX_SPEAKER_CENTROIDS
                ):
                    for b_name, b_vec in all_embs.items():
                        b_list = st.centroids_by_backend.setdefault(b_name, [])
                        if len(b_list) < MAX_SPEAKER_CENTROIDS:
                            b_list.append(_CentroidEntry(slot="second_register", vector=b_vec.copy()))
                    matched_slot = "second_register"
                elif best_sim >= high_conf_thresh and (voiced_sec >= 0.55 or verdict.is_whisper):
                    alpha = self._ema_alpha
                    for b_name, b_vec in all_embs.items():
                        b_list = st.centroids_by_backend.get(b_name)
                        if b_list and best_idx < len(b_list):
                            updated_v = _l2_normalize((1.0 - alpha) * b_list[best_idx].vector + alpha * b_vec)
                            b_list[best_idx].vector = updated_v
                            b_list[best_idx].updates += 1

                c_count = len(st.centroids_by_backend.get(primary_backend, []))
                total_ms = (time.perf_counter() - t_start) * 1000.0
                return HearGateDecision(
                    accepted=True,
                    mode=HEAR_MODE_MY_VOICE,
                    reject_reason="",
                    lock_status=st.lock_status,
                    is_human_speech=True,
                    is_whisper=verdict.is_whisper,
                    sound_category=verdict.sound_category,
                    speaker_similarity=round(best_sim, 4),
                    speaker_threshold=round(eff_thresh, 4),
                    matched_centroid_slot=matched_slot,
                    embedding_backend=primary_backend,
                    centroid_count=c_count,
                    consecutive_rejects=0,
                    suggest_reset=False,
                    reset_hint="",
                    stage_a_ms=round(t_stage_a, 3),
                    total_ms=round(total_ms, 3),
                    acoustics=verdict.acoustics,
                )

            # Rejected as other human speaker!
            st.consecutive_other_speaker_rejects += 1
            rej_cnt = st.consecutive_other_speaker_rejects
            sug = rej_cnt >= CONSECUTIVE_REJECT_HINT_COUNT
            c_count = len(centroids)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return HearGateDecision(
                accepted=False,
                mode=HEAR_MODE_MY_VOICE,
                reject_reason="other_speaker",
                lock_status=st.lock_status,
                is_human_speech=True,
                is_whisper=verdict.is_whisper,
                sound_category=verdict.sound_category,
                speaker_similarity=round(best_sim, 4),
                speaker_threshold=round(eff_thresh, 4),
                matched_centroid_slot="",
                embedding_backend=primary_backend,
                centroid_count=c_count,
                consecutive_rejects=rej_cnt,
                suggest_reset=sug,
                reset_hint=RESET_VOICE_HINT if sug else "",
                stage_a_ms=round(t_stage_a, 3),
                total_ms=round(total_ms, 3),
                acoustics=verdict.acoustics,
            )


_DEFAULT_MANAGER = SpeakerVoiceLockManager()


def get_default_voice_lock_manager() -> SpeakerVoiceLockManager:
    """Return the process-wide `SpeakerVoiceLockManager` singleton."""
    return _DEFAULT_MANAGER


def evaluate_hear_mode_gate(
    audio: np.ndarray | bytes,
    sample_rate: int = TARGET_DSP_SR,
    *,
    mode: str = HEAR_MODE_MY_VOICE,
    session_key: str = "default",
    manager: SpeakerVoiceLockManager | None = None,
    ast_speech_score: float | None = None,
    ast_animal_score: float | None = None,
    now_ts: float | None = None,
    enable_ambient_cooldown: bool = True,
) -> HearGateDecision:
    """Evaluate Clover's 2-Mode Live Hearing gate (`'my_voice'` vs. `'all_sounds'`) on an audio clip."""
    mgr = manager if manager is not None else _DEFAULT_MANAGER
    return mgr.evaluate(
        audio,
        sample_rate,
        mode=mode,
        session_key=session_key,
        ast_speech_score=ast_speech_score,
        ast_animal_score=ast_animal_score,
        now_ts=now_ts,
        enable_ambient_cooldown=enable_ambient_cooldown,
    )
