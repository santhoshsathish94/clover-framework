"""WebRTC Realtime Voice & Vision + `Silero VAD v5` + `pipecat-ai/smart-turn v3.2` (`webrtc_realtime_voice.py`).

Implements Track 1 of Clover Realtime Voice & Vision:
  1. `SileroSmartTurnDetector`:
     - Stateful `32 ms` (`512` samples @ `16 kHz`, `64`-sample context -> `[1, 576]` + `[2, 1, 128]` state)
       streaming voice activity & semantic turn-endpoint detector combining `silero_vad.onnx` (MIT) and
       `smart-turn-v3.2-cpu.onnx` (BSD-2-Clause, `pipecat-ai/smart-turn-v3`).
     - Computes Whisper-standard `80`-bin Slaney log-Mel spectrograms (`[1, 80, 800]`, `16 kHz`,
       `n_fft=400`, `hop_length=160`, left-padded / truncated to `8.0s` = `128,000` samples so the
       END of the user's utterance aligns to column `799`).
     - Supports `hear_mode="my_voice"` (`Silero VAD >= 0.50` for `>= 3` frames = `96 ms`, `< 160 ms`
       instant `barge_in`, `Smart-Turn v3.2` check at `224 ms` silence: immediate commit when
       `complete_prob >= 0.50`, else patient hold up to `1,750 ms`) and `hear_mode="all_sounds"`
       (triggers on any acoustic event `> -44 dBFS` for `>= 160 ms`).
     - Includes deterministic pure-NumPy fallbacks when `onnxruntime` or `.onnx` files are absent.
  2. `CloverWebRTCAudioTrack`, `CloverWebRTCLoopThread` & `CloverWebRTCSessionManager`:
     - Dedicated daemon `asyncio` loop thread bridging synchronous HTTP handlers
       (`POST /api/realtime/session` SDP Offer -> Answer) with `aiortc` `RTCPeerConnection`.
     - Inbound `48 kHz` Opus -> `16 kHz` mono -> `SileroSmartTurnDetector`.
     - Optional inbound camera/screen video track -> `<= 1080px` JPEG (`<= 1 Hz`, `16x16` tile-diff
       gated) -> `session.latest_video_jpeg_b64`.
     - Outbound `20 ms` (`960` samples @ `48 kHz` `s16`) `MediaStreamTrack` with continuous digital
       silence when idle (preserving mobile OS Hardware AEC) and `< 20 ms` atomic `barge_in()`.
"""
from __future__ import annotations

import asyncio
import base64
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Callable

import numpy as np

from .sense_hear_speak import read_wav_pcm_0b

try:
    import onnxruntime as _ort  # type: ignore[import-not-found]

    _ORT_AVAILABLE = True
except Exception:  # pragma: no cover - environments without onnxruntime
    _ort = None  # type: ignore[assignment]
    _ORT_AVAILABLE = False

try:
    import av as _av  # type: ignore[import-not-found]
    from aiortc import (  # type: ignore[import-not-found]
        MediaStreamTrack as _AiortcMediaStreamTrack,
        RTCPeerConnection,
        RTCSessionDescription,
    )
    from aiortc.mediastreams import MediaStreamError  # type: ignore[import-not-found]

    _AIORTC_AVAILABLE = True
except Exception:  # pragma: no cover - local unit-test hosts without aiortc/PyAV
    _av = None  # type: ignore[assignment]
    RTCPeerConnection = None  # type: ignore[assignment]
    RTCSessionDescription = None  # type: ignore[assignment]

    class MediaStreamError(Exception):
        """Fallback stream-closed exception when `aiortc` is not installed."""

    class _AiortcMediaStreamTrack:
        """Minimal `MediaStreamTrack` shim so track logic runs identically without `aiortc`."""

        kind = "audio"

        def __init__(self) -> None:
            self._ended = False

        def stop(self) -> None:
            self._ended = True

    _AIORTC_AVAILABLE = False

try:
    from PIL import Image as _PILImage

    _PIL_AVAILABLE = True
except Exception:  # pragma: no cover
    _PILImage = None  # type: ignore[assignment]
    _PIL_AVAILABLE = False


TURN_VAD_SEARCH_DIRS: tuple[str, ...] = (
    "/opt/clover-k3/models/turn_vad",
    "/workspace/models/turn_vad",
    "/mnt/nvme1/clover-system-live/models/turn_vad",
)

SILERO_VAD_FILENAME = "silero_vad.onnx"
SMART_TURN_FILENAMES: tuple[str, ...] = (
    "smart-turn-v3.2-cpu.onnx",
    "smart-turn-v3.onnx",
)

SILERO_SAMPLE_RATE = 16000
SILERO_FRAME_SAMPLES = 512  # 32.0 ms @ 16 kHz
SILERO_CONTEXT_SAMPLES = 64  # 64 + 512 = 576 input samples
SILERO_INPUT_SAMPLES = SILERO_CONTEXT_SAMPLES + SILERO_FRAME_SAMPLES
SILERO_FRAME_MS = 32.0

SMART_TURN_MAX_SECONDS = 8.0
SMART_TURN_MAX_SAMPLES = 128000  # 8.0s @ 16 kHz
WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160  # 10.0 ms @ 16 kHz
WHISPER_N_MELS = 80
WHISPER_N_FRAMES = 800

WEBRTC_OUT_SAMPLE_RATE = 48000
WEBRTC_FRAME_MS = 20
WEBRTC_FRAME_SAMPLES = 960  # 20.0 ms @ 48 kHz
WEBRTC_TIME_BASE = Fraction(1, WEBRTC_OUT_SAMPLE_RATE)


def aiortc_available() -> bool:
    """Return `True` when `aiortc` and `PyAV` are importable in this Python runtime."""
    return _AIORTC_AVAILABLE


def onnxruntime_available() -> bool:
    """Return `True` when `onnxruntime` is importable in this Python runtime."""
    return _ORT_AVAILABLE


def normalize_hear_mode(mode: str | None) -> str:
    """Canonicalize `hear_mode` to `'auto'`, `'my_voice'`, `'meeting_room'`, or `'all_sounds'`."""
    norm = str(mode or "my_voice").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in ("auto", "smart", "unified", "adaptive", "selective_attention"):
        return "auto"
    if norm in ("all_sounds", "allsounds", "world_audio", "worldaudio", "world", "all", "omni"):
        return "all_sounds"
    if norm in ("meeting_room", "meetingroom", "meeting", "room", "zoom", "teams", "multi_speaker", "multispeaker", "diarize"):
        return "meeting_room"
    return "my_voice"


def resolve_turn_vad_model_dir(explicit_dir: str | Path | None = None) -> Path | None:
    """Locate `/opt/clover-k3/models/turn_vad` or `/workspace/models/turn_vad` (or `CLOVER_TURN_VAD_DIR`)."""
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    env_dir = os.environ.get("CLOVER_TURN_VAD_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    for p_str in TURN_VAD_SEARCH_DIRS:
        candidates.append(Path(p_str))

    for cand in candidates:
        if cand.is_dir():
            return cand
    return Path(explicit_dir) if explicit_dir else None


def _build_slaney_mel_filterbank_80x201() -> np.ndarray:
    """Build exact Whisper-standard 80-bin Slaney-normalized Mel filterbank (`0..8000 Hz`, `n_fft=400`)."""
    f_min = 0.0
    f_max = 8000.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    def _hz_to_mel(hz: float) -> float:
        if hz < min_log_hz:
            return (hz - f_min) / f_sp
        return min_log_mel + math.log(hz / min_log_hz) / logstep

    def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
        hz = f_min + f_sp * mels
        log_mask = mels >= min_log_mel
        hz[log_mask] = min_log_hz * np.exp(logstep * (mels[log_mask] - min_log_mel))
        return hz

    mel_pts = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), WHISPER_N_MELS + 2, dtype=np.float64)
    hz_pts = _mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, f_max, WHISPER_N_FFT // 2 + 1, dtype=np.float64)

    fdiff = np.diff(hz_pts)
    ramps = np.subtract.outer(hz_pts, fft_freqs)
    weights = np.zeros((WHISPER_N_MELS, WHISPER_N_FFT // 2 + 1), dtype=np.float64)
    for i in range(WHISPER_N_MELS):
        lower = -ramps[i] / max(fdiff[i], 1e-12)
        upper = ramps[i + 2] / max(fdiff[i + 1], 1e-12)
        enorm = 2.0 / max(hz_pts[i + 2] - hz_pts[i], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    return weights.astype(np.float32)


_SLANEY_MEL_80_201: np.ndarray = _build_slaney_mel_filterbank_80x201()
_PERIODIC_HANN_400: np.ndarray = (
    0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(WHISPER_N_FFT, dtype=np.float64) / WHISPER_N_FFT))
).astype(np.float32)


def compute_whisper_log_mel_80x800_0b(pcm_16k: np.ndarray) -> np.ndarray:
    """Compute `[1, 80, 800]` `float32` Whisper log-Mel features left-padded so utterance END aligns to column `799`.

    Matches `pipecat-ai/smart-turn-v3` (`smart-turn-v3.2-cpu.onnx`):
      - `16 kHz`, `n_fft=400`, `hop_length=160` (`10 ms` per frame)
      - Truncates to last `8.0s` (`128,000` samples) or left-pads with zeros so the final sample of
        `pcm_16k` lands at sample `127,999` -> STFT frame column `799`!
      - Slaney 80-Mel filterbank `0..8000 Hz`
      - `log10(max(mel, 1e-10))`, clamped to `max_val - 8.0`, scaled `(log_spec + 4.0) / 4.0`.
    """
    arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size > 0 and float(np.max(np.abs(arr))) > 1.5:
        arr = arr / 32768.0
    arr = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)

    aligned_8s = np.zeros(SMART_TURN_MAX_SAMPLES, dtype=np.float32)
    if arr.size >= SMART_TURN_MAX_SAMPLES:
        aligned_8s[:] = arr[-SMART_TURN_MAX_SAMPLES:]
    elif arr.size > 0:
        aligned_8s[SMART_TURN_MAX_SAMPLES - arr.size :] = arr

    half_fft = WHISPER_N_FFT // 2
    centered = np.pad(aligned_8s, (half_fft, half_fft), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(centered, WHISPER_N_FFT)[::WHISPER_HOP_LENGTH][:WHISPER_N_FRAMES]
    windowed = frames * _PERIODIC_HANN_400
    spec = np.fft.rfft(windowed, n=WHISPER_N_FFT, axis=-1)
    mag_sq = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

    mel_spec = _SLANEY_MEL_80_201 @ mag_sq.T  # [80, 800]
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    max_val = float(np.max(log_spec))
    log_spec = np.maximum(log_spec, max_val - 8.0)
    norm_spec = ((log_spec + 4.0) / 4.0).astype(np.float32, copy=False)
    return norm_spec[np.newaxis, :, :]


def resample_pcm_mono_f32(pcm: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Convert arbitrary mono/multi-channel `int16`/`float32` PCM to mono `float32` in `[-1, 1]` at `target_sr`."""
    arr = np.asarray(pcm)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    is_int_pcm = np.issubdtype(arr.dtype, np.integer)
    arr_f = arr.astype(np.float32, copy=False)
    if arr_f.ndim > 1:
        # PyAV planar audio is (channels, samples); interleaved is (samples, channels)
        if arr_f.shape[0] <= 8 and arr_f.shape[-1] > 8:
            arr_f = arr_f.mean(axis=0, dtype=np.float32)
        else:
            arr_f = arr_f.mean(axis=-1, dtype=np.float32)
    arr_f = np.nan_to_num(arr_f.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if is_int_pcm or float(np.max(np.abs(arr_f))) > 1.5:
        arr_f = arr_f / 32768.0
    arr_f = np.clip(arr_f, -1.0, 1.0)

    src_sr = max(1, int(orig_sr or target_sr))
    dst_sr = max(1, int(target_sr))
    if src_sr == dst_sr:
        return np.ascontiguousarray(arr_f, dtype=np.float32)

    # Exact fast path 1: 48 kHz -> 16 kHz (3:1 anti-aliased box/triangular decimation)
    if src_sr == 48000 and dst_sr == 16000 and arr_f.size >= 3:
        n_triplets = arr_f.size // 3
        trimmed = arr_f[: n_triplets * 3].reshape(n_triplets, 3)
        decimated = (0.25 * trimmed[:, 0] + 0.50 * trimmed[:, 1] + 0.25 * trimmed[:, 2]).astype(np.float32)
        return np.ascontiguousarray(decimated, dtype=np.float32)

    # Exact fast path 2: 24 kHz -> 48 kHz (1:2 linear midpoint upsampling)
    if src_sr == 24000 and dst_sr == 48000:
        out = np.empty(arr_f.size * 2, dtype=np.float32)
        out[0::2] = arr_f
        if arr_f.size > 1:
            out[1:-1:2] = 0.5 * (arr_f[:-1] + arr_f[1:])
        out[-1] = arr_f[-1]
        return out

    # Exact fast path 3: 16 kHz -> 48 kHz (1:3 linear interpolation)
    if src_sr == 16000 and dst_sr == 48000:
        out = np.empty(arr_f.size * 3, dtype=np.float32)
        out[0::3] = arr_f
        if arr_f.size > 1:
            out[1:-2:3] = (2.0 / 3.0) * arr_f[:-1] + (1.0 / 3.0) * arr_f[1:]
            out[2:-1:3] = (1.0 / 3.0) * arr_f[:-1] + (2.0 / 3.0) * arr_f[1:]
        out[-2] = arr_f[-1]
        out[-1] = arr_f[-1]
        return out

    new_len = max(1, int(round(arr_f.size * float(dst_sr) / float(src_sr))))
    if arr_f.size == 1:
        return np.full(new_len, float(arr_f[0]), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, arr_f.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
    return np.interp(x_new, x_old, arr_f).astype(np.float32)


def _numpy_fallback_silero_vad_prob(frame_576: np.ndarray) -> float:
    """Deterministic `0B` NumPy voice-band (`85..3800 Hz`) probability fallback when `silero_vad.onnx` is absent."""
    seg = np.asarray(frame_576, dtype=np.float32).reshape(-1)[-SILERO_FRAME_SAMPLES:]
    rms = float(np.sqrt(np.mean(seg * seg) + 1e-16))
    dbfs = 20.0 * math.log10(max(rms, 1e-8))
    if dbfs <= -48.0:
        return 0.02

    win = np.hanning(seg.size).astype(np.float32)
    spec = np.abs(np.fft.rfft(seg * win))
    power = spec * spec + 1e-16
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / SILERO_SAMPLE_RATE)
    voice_band = (freqs >= 85.0) & (freqs <= 3800.0)
    band_ratio = float(np.sum(power[voice_band]) / np.sum(power))

    # Spectral flatness distinguishes tonal/voiced formants from flat white hiss
    v_pow = power[voice_band]
    geom_mean = float(np.exp(np.mean(np.log(v_pow))))
    arith_mean = float(np.mean(v_pow))
    tonality = 1.0 - min(1.0, geom_mean / max(arith_mean, 1e-16))

    energy_score = float(np.clip((dbfs + 44.0) / 18.0, 0.0, 1.0))
    raw = energy_score * (0.55 * band_ratio + 0.45 * max(0.35, tonality))
    return float(np.clip(raw * 1.25, 0.0, 0.99))


def _numpy_fallback_smart_turn_logit(mel_1x80x800: np.ndarray, pcm_16k: np.ndarray) -> float:
    """Deterministic `0B` NumPy prosodic endpoint fallback when `smart-turn-v3.2-cpu.onnx` is absent.

    Estimates turn finality from utterance duration + terminal `160 ms` energy/pitch settling vs
    mid-thought sustained/rising vowel hold (`'Let me think...'`).
    """
    sig = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
    dur_s = sig.size / float(SILERO_SAMPLE_RATE)
    if dur_s < 0.22:
        return -1.2  # ultra-short fragment -> incomplete (< 0.50)

    mel = np.asarray(mel_1x80x800, dtype=np.float32)[0]  # [80, 800]
    n_active_cols = min(WHISPER_N_FRAMES, max(16, int(round(dur_s * 100.0))))
    active = mel[:, WHISPER_N_FRAMES - n_active_cols :]

    # Compare terminal 12 frames (120 ms) against body frames before the end
    if active.shape[1] >= 28:
        body_e = float(np.mean(active[:, -28:-12]))
        tail_e = float(np.mean(active[:, -12:]))
        high_mel_tail = float(np.mean(active[40:, -10:]) - np.mean(active[:24, -10:]))
        energy_drop = body_e - tail_e
    else:
        energy_drop = 0.05
        high_mel_tail = -0.10

    logit = 0.65 + 1.8 * energy_drop - 0.9 * max(0.0, high_mel_tail)
    if dur_s >= 0.45:
        logit += 0.35
    return float(np.clip(logit, -4.0, 4.0))


class SileroSmartTurnDetector:
    """Stateful per-session `32 ms` streaming detector uniting `Silero VAD v5` + `Smart-Turn v3.2`."""

    def __init__(
        self,
        *,
        hear_mode: str = "my_voice",
        model_dir: str | Path | None = None,
        vad_threshold: float = 0.50,
        speech_trigger_frames: int = 3,
        all_sounds_dbfs_threshold: float = -44.0,
        all_sounds_trigger_frames: int = 5,
        fast_commit_silence_frames: int = 7,
        smart_turn_threshold: float = 0.50,
        max_hold_silence_ms: float = 1750.0,
        max_utterance_sec: float = 30.0,
        preroll_frames: int = 6,
        silero_session: Any | None = None,
        smart_turn_session: Any | None = None,
        vad_infer_fn: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray]] | None = None,
        smart_turn_infer_fn: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        self.hear_mode = normalize_hear_mode(hear_mode)
        self.vad_threshold = float(vad_threshold)
        self.speech_trigger_frames = max(1, int(speech_trigger_frames))
        self.all_sounds_dbfs_threshold = float(all_sounds_dbfs_threshold)
        self.all_sounds_trigger_frames = max(1, int(all_sounds_trigger_frames))
        self.fast_commit_silence_frames = max(1, int(fast_commit_silence_frames))
        self.smart_turn_threshold = float(smart_turn_threshold)
        self.max_hold_silence_ms = float(max_hold_silence_ms)
        self.max_hold_silence_frames = max(
            self.fast_commit_silence_frames,
            int(math.ceil(self.max_hold_silence_ms / SILERO_FRAME_MS)),
        )
        self.max_utterance_frames = max(32, int(round(float(max_utterance_sec) * 1000.0 / SILERO_FRAME_MS)))
        self.preroll_len = max(1, int(preroll_frames))

        self.resolved_model_dir = resolve_turn_vad_model_dir(model_dir)
        self._vad_infer_fn = vad_infer_fn
        self._smart_turn_infer_fn = smart_turn_infer_fn
        self._silero_sess = silero_session
        self._smart_turn_sess = smart_turn_session

        if _ORT_AVAILABLE and self.resolved_model_dir is not None:
            sess_opts = _ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            if self._silero_sess is None:
                vad_path = self.resolved_model_dir / SILERO_VAD_FILENAME
                if vad_path.is_file():
                    self._silero_sess = _ort.InferenceSession(
                        str(vad_path),
                        sess_options=sess_opts,
                        providers=["CPUExecutionProvider"],
                    )
            if self._smart_turn_sess is None:
                for st_name in SMART_TURN_FILENAMES:
                    st_path = self.resolved_model_dir / st_name
                    if st_path.is_file():
                        self._smart_turn_sess = _ort.InferenceSession(
                            str(st_path),
                            sess_options=sess_opts,
                            providers=["CPUExecutionProvider"],
                        )
                        break

        self.silero_backend = (
            "onnx"
            if self._silero_sess is not None
            else ("custom_fn" if self._vad_infer_fn is not None else "numpy_fallback")
        )
        self.smart_turn_backend = (
            "onnx"
            if self._smart_turn_sess is not None
            else ("custom_fn" if self._smart_turn_infer_fn is not None else "numpy_fallback")
        )

        self._sr_scalar = np.array(SILERO_SAMPLE_RATE, dtype=np.int64)
        self._vad_state = np.zeros((2, 1, 128), dtype=np.float32)
        self._vad_context = np.zeros(SILERO_CONTEXT_SAMPLES, dtype=np.float32)
        self._pending_16k = np.zeros(0, dtype=np.float32)
        self._preroll_frames: deque[np.ndarray] = deque(maxlen=self.preroll_len)
        self._utterance_frames: list[np.ndarray] = []
        self._in_speech = False
        self._saw_vad_speech = False
        self._consec_speech_frames = 0
        self._consec_sound_frames = 0
        self._silence_frames = 0
        self._last_active_frame_idx = 0
        self._last_complete_prob = 0.0
        self._smart_turn_checked_in_pause = False
        self._barge_in_emitted_this_turn = False
        self.last_mel_features: np.ndarray | None = None

    def set_hear_mode(self, hear_mode: str) -> str:
        self.hear_mode = normalize_hear_mode(hear_mode)
        return self.hear_mode

    def reset_vad_state(self) -> None:
        """Reset Silero VAD v5 recurrent state `[2, 1, 128]` and `64`-sample context."""
        self._vad_state = np.zeros((2, 1, 128), dtype=np.float32)
        self._vad_context = np.zeros(SILERO_CONTEXT_SAMPLES, dtype=np.float32)

    def reset(self) -> None:
        """Full per-turn detector reset (clears buffers + Silero recurrent state)."""
        self.reset_vad_state()
        self._pending_16k = np.zeros(0, dtype=np.float32)
        self._preroll_frames.clear()
        self._utterance_frames.clear()
        self._in_speech = False
        self._saw_vad_speech = False
        self._consec_speech_frames = 0
        self._consec_sound_frames = 0
        self._silence_frames = 0
        self._last_active_frame_idx = 0
        self._smart_turn_checked_in_pause = False
        self._barge_in_emitted_this_turn = False

    def infer_vad_frame(self, frame_512: np.ndarray) -> float:
        """Run one `32 ms` (`512` samples + `64` context = `[1, 576]`) Silero VAD v5 step."""
        chunk = np.asarray(frame_512, dtype=np.float32).reshape(SILERO_FRAME_SAMPLES)
        vad_in = np.empty((1, SILERO_INPUT_SAMPLES), dtype=np.float32)
        vad_in[0, :SILERO_CONTEXT_SAMPLES] = self._vad_context
        vad_in[0, SILERO_CONTEXT_SAMPLES:] = chunk
        self._vad_context = chunk[-SILERO_CONTEXT_SAMPLES:].copy()

        if self._silero_sess is not None:
            out_prob, next_state = self._silero_sess.run(
                ["output", "stateN"],
                {
                    "input": vad_in,
                    "state": self._vad_state,
                    "sr": self._sr_scalar,
                },
            )
            self._vad_state = np.asarray(next_state, dtype=np.float32).reshape(2, 1, 128)
            prob = float(np.asarray(out_prob, dtype=np.float32).reshape(-1)[0])
            return float(np.clip(prob, 0.0, 1.0))

        if self._vad_infer_fn is not None:
            prob, next_state = self._vad_infer_fn(vad_in, self._vad_state)
            self._vad_state = np.asarray(next_state, dtype=np.float32).reshape(2, 1, 128)
            return float(np.clip(prob, 0.0, 1.0))

        return _numpy_fallback_silero_vad_prob(vad_in[0])

    def predict_smart_turn(self, utterance_pcm_16k: np.ndarray) -> float:
        """Run `smart-turn-v3.2-cpu.onnx` (`input_features` `[1, 80, 800]` -> sigmoid(`logits`))."""
        mel_features = compute_whisper_log_mel_80x800_0b(utterance_pcm_16k)
        self.last_mel_features = mel_features

        if self._smart_turn_sess is not None:
            (logits_raw,) = self._smart_turn_sess.run(
                ["logits"],
                {"input_features": mel_features},
            )
            logit = float(np.asarray(logits_raw, dtype=np.float32).reshape(-1)[0])
            logit_clamped = max(-50.0, min(50.0, logit))
            return float(1.0 / (1.0 + math.exp(-logit_clamped)))

        if self._smart_turn_infer_fn is not None:
            prob = float(self._smart_turn_infer_fn(mel_features))
            return float(np.clip(prob, 0.0, 1.0))

        logit_fb = _numpy_fallback_smart_turn_logit(mel_features, utterance_pcm_16k)
        return float(1.0 / (1.0 + math.exp(-logit_fb)))

    def _commit_current_utterance(self, *, reason: str, complete_prob: float, silence_ms: float) -> dict[str, Any]:
        tail_keep = min(len(self._utterance_frames), max(1, self._last_active_frame_idx + 4))
        committed_pcm = (
            np.concatenate(self._utterance_frames[:tail_keep]).astype(np.float32, copy=False)
            if self._utterance_frames
            else np.zeros(SILERO_FRAME_SAMPLES, dtype=np.float32)
        )
        saw_speech = bool(self._saw_vad_speech)
        mode_now = self.hear_mode

        # Reset Silero VAD recurrent state + utterance buffers on commit
        self.reset_vad_state()
        self._preroll_frames.clear()
        self._utterance_frames.clear()
        self._in_speech = False
        self._saw_vad_speech = False
        self._consec_speech_frames = 0
        self._consec_sound_frames = 0
        self._silence_frames = 0
        self._last_active_frame_idx = 0
        self._smart_turn_checked_in_pause = False
        self._barge_in_emitted_this_turn = False

        return {
            "type": "turn_commit",
            "reason": reason,
            "hear_mode": mode_now,
            "complete_prob": round(float(complete_prob), 4),
            "silence_ms": round(float(silence_ms), 1),
            "duration_ms": round(committed_pcm.size * 1000.0 / float(SILERO_SAMPLE_RATE), 1),
            "sample_rate": SILERO_SAMPLE_RATE,
            "pcm_f32": committed_pcm,
            "saw_speech": saw_speech,
            "silero_backend": self.silero_backend,
            "smart_turn_backend": self.smart_turn_backend,
        }

    def process_pcm_16k(
        self,
        pcm_16k: np.ndarray,
        *,
        assistant_speaking: bool = False,
    ) -> list[dict[str, Any]]:
        """Feed arbitrary-length `16 kHz` mono PCM (`float32` or `int16`) and return emitted turn/barge-in events."""
        chunk = resample_pcm_mono_f32(pcm_16k, SILERO_SAMPLE_RATE, SILERO_SAMPLE_RATE)
        if chunk.size == 0:
            return []

        buf = np.concatenate([self._pending_16k, chunk]) if self._pending_16k.size else chunk
        n_full = buf.size // SILERO_FRAME_SAMPLES
        self._pending_16k = buf[n_full * SILERO_FRAME_SAMPLES :].copy()
        if n_full == 0:
            return []

        events: list[dict[str, Any]] = []
        for idx in range(n_full):
            frame = buf[idx * SILERO_FRAME_SAMPLES : (idx + 1) * SILERO_FRAME_SAMPLES]
            vad_prob = self.infer_vad_frame(frame)
            rms = float(np.sqrt(np.mean(frame * frame) + 1e-16))
            dbfs = 20.0 * math.log10(max(rms, 1e-8))

            is_speech_frame = vad_prob >= self.vad_threshold
            is_world_sound_frame = dbfs > self.all_sounds_dbfs_threshold

            if is_speech_frame:
                self._consec_speech_frames += 1
            else:
                self._consec_speech_frames = 0

            if is_speech_frame or is_world_sound_frame:
                self._consec_sound_frames += 1
            else:
                self._consec_sound_frames = 0

            if not self._in_speech:
                self._preroll_frames.append(frame.copy())
                speech_triggered = self._consec_speech_frames >= self.speech_trigger_frames
                world_triggered = (
                    self.hear_mode == "all_sounds"
                    and self._consec_sound_frames >= self.all_sounds_trigger_frames
                )
                if speech_triggered or world_triggered:
                    self._in_speech = True
                    self._saw_vad_speech = bool(speech_triggered or is_speech_frame)
                    self._utterance_frames = list(self._preroll_frames)
                    self._last_active_frame_idx = len(self._utterance_frames)
                    self._silence_frames = 0
                    self._smart_turn_checked_in_pause = False
                    trig_frames = (
                        self._consec_speech_frames if speech_triggered else self._consec_sound_frames
                    )
                    trig_ms = round(trig_frames * SILERO_FRAME_MS, 1)
                    events.append(
                        {
                            "type": "speech_start",
                            "hear_mode": self.hear_mode,
                            "vad_prob": round(vad_prob, 4),
                            "dbfs": round(dbfs, 1),
                            "trigger_ms": trig_ms,
                        }
                    )
                    if assistant_speaking and not self._barge_in_emitted_this_turn:
                        if speech_triggered or dbfs > -34.0:
                            self._barge_in_emitted_this_turn = True
                            events.append(
                                {
                                    "type": "barge_in",
                                    "hear_mode": self.hear_mode,
                                    "latency_ms": trig_ms,
                                    "vad_prob": round(vad_prob, 4),
                                }
                            )
                continue

            # Already inside an active speech / acoustic turn
            self._utterance_frames.append(frame.copy())
            if is_speech_frame:
                self._saw_vad_speech = True

            if (
                assistant_speaking
                and not self._barge_in_emitted_this_turn
                and self._consec_speech_frames >= self.speech_trigger_frames
            ):
                self._barge_in_emitted_this_turn = True
                events.append(
                    {
                        "type": "barge_in",
                        "hear_mode": self.hear_mode,
                        "latency_ms": round(self._consec_speech_frames * SILERO_FRAME_MS, 1),
                        "vad_prob": round(vad_prob, 4),
                    }
                )

            frame_active = (
                is_speech_frame
                if self.hear_mode in ("auto", "my_voice", "meeting_room")
                else (is_speech_frame or is_world_sound_frame)
            )
            if frame_active:
                self._last_active_frame_idx = len(self._utterance_frames)
                self._silence_frames = 0
                self._smart_turn_checked_in_pause = False
            else:
                self._silence_frames += 1
                silence_ms = self._silence_frames * SILERO_FRAME_MS

                if (
                    self._silence_frames >= self.fast_commit_silence_frames
                    and not self._smart_turn_checked_in_pause
                ):
                    self._smart_turn_checked_in_pause = True
                    active_pcm = np.concatenate(
                        self._utterance_frames[: max(1, self._last_active_frame_idx)]
                    )
                    complete_prob = self.predict_smart_turn(active_pcm)
                    self._last_complete_prob = complete_prob
                    if complete_prob >= self.smart_turn_threshold:
                        events.append(
                            self._commit_current_utterance(
                                reason="smart_turn_complete",
                                complete_prob=complete_prob,
                                silence_ms=silence_ms,
                            )
                        )
                        continue
                    events.append(
                        {
                            "type": "turn_hold",
                            "hear_mode": self.hear_mode,
                            "complete_prob": round(complete_prob, 4),
                            "silence_ms": round(silence_ms, 1),
                            "max_hold_silence_ms": self.max_hold_silence_ms,
                        }
                    )

                if self._silence_frames >= self.max_hold_silence_frames:
                    events.append(
                        self._commit_current_utterance(
                            reason="max_silence_timeout",
                            complete_prob=self._last_complete_prob,
                            silence_ms=silence_ms,
                        )
                    )
                    continue

            if len(self._utterance_frames) >= self.max_utterance_frames:
                events.append(
                    self._commit_current_utterance(
                        reason="max_utterance_duration",
                        complete_prob=1.0,
                        silence_ms=self._silence_frames * SILERO_FRAME_MS,
                    )
                )

        return events

    def feed_pcm(
        self,
        pcm: np.ndarray,
        sample_rate: int = 16000,
        *,
        assistant_speaking: bool = False,
    ) -> list[dict[str, Any]]:
        """Resample arbitrary `sample_rate` (`48 kHz` WebRTC Opus, etc.) to `16 kHz` mono and process."""
        pcm_16k = resample_pcm_mono_f32(pcm, int(sample_rate or 16000), SILERO_SAMPLE_RATE)
        return self.process_pcm_16k(pcm_16k, assistant_speaking=assistant_speaking)


@dataclass
class _CompatAudioFrame:
    """Lightweight `av.AudioFrame`-compatible container when `PyAV` is absent on test hosts."""

    pcm_i16: np.ndarray
    pts: int
    sample_rate: int = WEBRTC_OUT_SAMPLE_RATE
    time_base: Fraction = WEBRTC_TIME_BASE
    samples: int = WEBRTC_FRAME_SAMPLES

    def to_ndarray(self) -> np.ndarray:
        return self.pcm_i16.reshape(1, -1)


class CloverWebRTCAudioTrack(_AiortcMediaStreamTrack):
    """Outbound `20 ms` (`960` samples @ `48 kHz` `s16`) WebRTC audio track with continuous AEC silence & `<20 ms` `barge_in`."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._frame_queue: deque[np.ndarray] = deque()
        self._partial_48k = np.zeros(0, dtype=np.int16)
        self._silence_frame = np.zeros(WEBRTC_FRAME_SAMPLES, dtype=np.int16)
        self._last_speech_pop_ts: float = 0.0
        self._pts: int = 0
        self._start_wall_ts: float | None = None
        self._ended: bool = False

    @property
    def queued_frames(self) -> int:
        with self._lock:
            return len(self._frame_queue)

    @property
    def queued_ms(self) -> float:
        return float(self.queued_frames * WEBRTC_FRAME_MS)

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            if len(self._frame_queue) > 0:
                return True
            last_ts = self._last_speech_pop_ts
        return (time.monotonic() - last_ts) < 0.06

    def clear(self) -> int:
        """Atomically purge all pending outbound audio frames (`< 1 ms` immediate silence)."""
        with self._lock:
            dropped = len(self._frame_queue)
            self._frame_queue.clear()
            self._partial_48k = np.zeros(0, dtype=np.int16)
            self._last_speech_pop_ts = 0.0
            return dropped

    def push_pcm_chunk(
        self,
        pcm_f32_or_i16: np.ndarray | bytes,
        sample_rate: int = 24000,
        *,
        flush: bool = True,
    ) -> int:
        """Upsample/resample generated clause audio to `48 kHz` `s16` and enqueue `20 ms` (`960`-sample) frames."""
        if isinstance(pcm_f32_or_i16, (bytes, bytearray, memoryview)):
            raw_b = bytes(pcm_f32_or_i16)
            if len(raw_b) >= 12 and raw_b[:4] == b"RIFF" and raw_b[8:12] == b"WAVE":
                arr_in, wav_sr = read_wav_pcm_0b(raw_b)
                sample_rate = wav_sr
            else:
                n_i16 = len(raw_b) // 2
                arr_in = np.frombuffer(raw_b[: n_i16 * 2], dtype="<i2")
        else:
            arr_in = np.asarray(pcm_f32_or_i16)

        if arr_in.size == 0:
            return 0

        pcm_48k_f32 = resample_pcm_mono_f32(arr_in, int(sample_rate or 24000), WEBRTC_OUT_SAMPLE_RATE)
        pcm_48k_i16 = np.round(np.clip(pcm_48k_f32, -1.0, 1.0) * 32767.0).astype(np.int16)

        enqueued = 0
        with self._lock:
            combined = (
                np.concatenate([self._partial_48k, pcm_48k_i16])
                if self._partial_48k.size
                else pcm_48k_i16
            )
            n_frames = combined.size // WEBRTC_FRAME_SAMPLES
            for i in range(n_frames):
                sl = combined[i * WEBRTC_FRAME_SAMPLES : (i + 1) * WEBRTC_FRAME_SAMPLES].copy()
                self._frame_queue.append(sl)
                enqueued += 1
            rem = combined[n_frames * WEBRTC_FRAME_SAMPLES :]
            if flush and rem.size > 0:
                padded = np.zeros(WEBRTC_FRAME_SAMPLES, dtype=np.int16)
                padded[: rem.size] = rem
                self._frame_queue.append(padded)
                self._partial_48k = np.zeros(0, dtype=np.int16)
                enqueued += 1
            else:
                self._partial_48k = rem.copy()
        return enqueued

    def pop_frame_pcm16(self) -> tuple[np.ndarray, bool]:
        """Pop one `20 ms` `960`-sample `48 kHz` `int16` frame, or digital silence if idle."""
        with self._lock:
            if self._frame_queue:
                frame = self._frame_queue.popleft()
                self._last_speech_pop_ts = time.monotonic()
                return frame, True
        return self._silence_frame.copy(), False

    async def recv(self) -> Any:
        """`aiortc` `MediaStreamTrack.recv()` paced at exact `20 ms` (`960 / 48000`) intervals."""
        if getattr(self, "_ended", False):
            raise MediaStreamError("CloverWebRTCAudioTrack ended")

        now = time.monotonic()
        if self._start_wall_ts is None:
            self._start_wall_ts = now
            pts = 0
            self._pts = WEBRTC_FRAME_SAMPLES
        else:
            pts = self._pts
            target_ts = self._start_wall_ts + (pts / float(WEBRTC_OUT_SAMPLE_RATE))
            wait_s = target_ts - now
            if wait_s > 0.0005:
                await asyncio.sleep(wait_s)
            elif wait_s < -0.25:
                # Re-anchor wall clock if event loop paused > 250 ms
                self._start_wall_ts = time.monotonic() - (pts / float(WEBRTC_OUT_SAMPLE_RATE))
            self._pts += WEBRTC_FRAME_SAMPLES

        pcm_i16, _is_speech = self.pop_frame_pcm16()
        if _AIORTC_AVAILABLE and _av is not None:
            av_frame = _av.AudioFrame.from_ndarray(
                pcm_i16.reshape(1, WEBRTC_FRAME_SAMPLES),
                format="s16",
                layout="mono",
            )
            av_frame.sample_rate = WEBRTC_OUT_SAMPLE_RATE
            av_frame.pts = pts
            av_frame.time_base = WEBRTC_TIME_BASE
            return av_frame

        return _CompatAudioFrame(pcm_i16=pcm_i16, pts=pts)


class CloverWebRTCLoopThread:
    """Dedicated background daemon thread running a persistent `asyncio` loop for `aiortc`."""

    def __init__(self, *, name: str = "CloverWebRTCLoop") -> None:
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self._ready.set()
        try:
            self.loop.run_forever()
        finally:
            try:
                pending = asyncio.all_tasks(self.loop)
                for task in pending:
                    task.cancel()
                if pending:
                    self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            except Exception:
                pass
            self.loop.close()

    @property
    def is_running(self) -> bool:
        return self._thread.is_alive() and self.loop.is_running()

    def run_coro_sync(self, coro: Any, *, timeout: float = 20.0) -> Any:
        """Run an `asyncio` coroutine from synchronous `BaseHTTPRequestHandler` threads."""
        if not self.is_running:
            if hasattr(coro, "close"):
                coro.close()
            raise RuntimeError("CloverWebRTCLoopThread is not running")
        if threading.current_thread() is self._thread:
            if hasattr(coro, "close"):
                coro.close()
            raise RuntimeError("Cannot call run_coro_sync from inside CloverWebRTCLoopThread itself")
        fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return fut.result(timeout=timeout)

    def call_soon_threadsafe(self, callback: Callable[..., Any], *args: Any) -> None:
        if self.is_running:
            self.loop.call_soon_threadsafe(callback, *args)

    def shutdown(self, *, timeout: float = 3.0) -> None:
        with self._lock:
            if not self.is_running:
                return
            self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=timeout)


class CloverWebRTCSession:
    """Single full-duplex WebRTC voice + optional camera/screen session with `clover-events` DataChannel."""

    def __init__(
        self,
        *,
        session_id: str,
        conversation_id: str = "default",
        owner_id: str = "project",
        hear_mode: str = "my_voice",
        loop_thread: CloverWebRTCLoopThread | None = None,
        model_dir: str | Path | None = None,
        turn_detector: SileroSmartTurnDetector | None = None,
        on_turn_commit: Callable[["CloverWebRTCSession", dict[str, Any]], None] | None = None,
        on_barge_in: Callable[["CloverWebRTCSession", dict[str, Any]], None] | None = None,
        on_video_frame: Callable[["CloverWebRTCSession", str], None] | None = None,
        video_max_dim: int = 1080,
        video_min_interval_sec: float = 1.0,
        video_tile_diff_threshold: float = 3.0,
    ) -> None:
        self.session_id = str(session_id)
        self.conversation_id = str(conversation_id or "default")
        self.owner_id = str(owner_id or "project").strip() or "project"
        self.created_at = time.time()
        self._loop_thread = loop_thread
        self.outbound_audio = CloverWebRTCAudioTrack()
        self.turn_detector = turn_detector or SileroSmartTurnDetector(
            hear_mode=hear_mode,
            model_dir=model_dir,
        )
        self.turn_cancel_event = threading.Event()
        self.pc: Any | None = None
        self._data_channels: list[Any] = []
        self._tasks: list[Any] = []
        self._closed = False

        self.on_turn_commit = on_turn_commit
        self.on_barge_in = on_barge_in
        self.on_video_frame = on_video_frame

        # Optional live camera/screen keyframe state (`<= 1080px`, `<= 1 Hz`, `16x16` tile-diff gated)
        self._video_lock = threading.Lock()
        self.video_max_dim = max(128, int(video_max_dim))
        self.video_min_interval_sec = max(0.1, float(video_min_interval_sec))
        self.video_tile_diff_threshold = max(0.0, float(video_tile_diff_threshold))
        self.latest_video_jpeg_b64: str = ""
        self.latest_video_ts: float = 0.0
        self._last_video_capture_mono: float = -999.0
        self._prev_tile_16x16: np.ndarray | None = None
        self.sent_events_log: deque[dict[str, Any]] = deque(maxlen=64)

    @property
    def hear_mode(self) -> str:
        return self.turn_detector.hear_mode

    def set_hear_mode(self, hear_mode: str) -> str:
        return self.turn_detector.set_hear_mode(hear_mode)

    def attach_data_channel(self, channel: Any) -> None:
        """Bind a `clover-events` `RTCDataChannel` (client-created or server-created)."""
        if channel not in self._data_channels:
            self._data_channels.append(channel)

        if hasattr(channel, "on"):

            @channel.on("message")
            def _on_dc_msg(message: Any) -> None:
                try:
                    pkt = json.loads(message if isinstance(message, str) else message.decode("utf-8"))
                except Exception:
                    return
                if not isinstance(pkt, dict):
                    return
                msg_type = str(pkt.get("type") or "").strip().lower()
                if msg_type == "barge_in":
                    self.barge_in(reason="client_datachannel")
                elif msg_type == "set_hear_mode":
                    new_mode = self.set_hear_mode(str(pkt.get("hear_mode") or "my_voice"))
                    self.send_event({"type": "hear_mode_updated", "hear_mode": new_mode})
                elif msg_type == "ping":
                    self.send_event({"type": "pong", "ts": pkt.get("ts", time.time())})

    def send_event(self, payload: dict[str, Any]) -> None:
        """Send JSON telemetry (`barge_in`, `speech_start`, `turn_commit`, captions) on `clover-events`."""
        evt = dict(payload)
        evt.setdefault("session_id", self.session_id)
        self.sent_events_log.append(evt)
        encoded = json.dumps(evt, ensure_ascii=False)

        def _dispatch() -> None:
            for ch in list(self._data_channels):
                try:
                    if getattr(ch, "readyState", "open") == "open":
                        ch.send(encoded)
                except Exception:
                    pass

        if self._loop_thread is not None and self._loop_thread.is_running:
            self._loop_thread.call_soon_threadsafe(_dispatch)
        else:
            _dispatch()

    def begin_assistant_turn(self) -> threading.Event:
        """Clear cancellation flag before streaming a new multi-clause spoken response."""
        self.turn_cancel_event = threading.Event()
        return self.turn_cancel_event

    def barge_in(self, *, reason: str = "user_speech", latency_ms: float = 0.0) -> dict[str, Any]:
        """Atomically silence outbound PCM queue (`< 20 ms`), set `turn_cancel_event`, and emit `barge_in`."""
        t0 = time.perf_counter()
        dropped_frames = self.outbound_audio.clear()
        self.turn_cancel_event.set()
        clear_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        evt = {
            "type": "barge_in",
            "session_id": self.session_id,
            "reason": reason,
            "dropped_frames": dropped_frames,
            "clear_ms": clear_ms,
            "detector_latency_ms": round(float(latency_ms), 1),
        }
        self.send_event(evt)
        if self.on_barge_in is not None:
            try:
                self.on_barge_in(self, evt)
            except Exception:
                pass
        return evt

    def push_pcm_chunk(
        self,
        pcm_f32_or_i16: np.ndarray | bytes,
        sample_rate: int = 24000,
        *,
        flush: bool = True,
    ) -> int:
        """Slice generated clause audio into `20 ms` `48 kHz` frames unless cancelled by `barge_in`."""
        if self._closed or self.turn_cancel_event.is_set():
            return 0
        return self.outbound_audio.push_pcm_chunk(pcm_f32_or_i16, sample_rate=sample_rate, flush=flush)

    def push_wav_base64(self, wav_base64: str, *, flush: bool = True) -> int:
        """Decode base64 PCM WAV clause and enqueue `20 ms` `48 kHz` frames immediately."""
        if not wav_base64 or self._closed or self.turn_cancel_event.is_set():
            return 0
        raw_wav = base64.b64decode(wav_base64)
        return self.push_pcm_chunk(raw_wav, sample_rate=24000, flush=flush)

    def handle_inbound_pcm(self, pcm: np.ndarray, sample_rate: int) -> list[dict[str, Any]]:
        """Process inbound audio chunk through `SileroSmartTurnDetector` and trigger `barge_in` / `turn_commit`."""
        events = self.turn_detector.feed_pcm(
            pcm,
            sample_rate=sample_rate,
            assistant_speaking=self.outbound_audio.is_speaking,
        )
        for ev in events:
            ev_type = ev.get("type")
            if ev_type == "barge_in":
                self.barge_in(reason="vad_barge_in", latency_ms=float(ev.get("latency_ms") or 0.0))
            elif ev_type == "speech_start":
                self.send_event(
                    {
                        "type": "speech_start",
                        "hear_mode": ev["hear_mode"],
                        "trigger_ms": ev["trigger_ms"],
                    }
                )
            elif ev_type == "turn_commit":
                self.begin_assistant_turn()
                self.send_event(
                    {
                        "type": "turn_commit",
                        "reason": ev["reason"],
                        "complete_prob": ev["complete_prob"],
                        "silence_ms": ev["silence_ms"],
                        "duration_ms": ev["duration_ms"],
                        "hear_mode": ev["hear_mode"],
                    }
                )
                if self.on_turn_commit is not None:
                    threading.Thread(
                        target=self.on_turn_commit,
                        args=(self, ev),
                        daemon=True,
                    ).start()
        return events

    def ingest_video_frame_rgb(
        self,
        rgb_or_pil: Any,
        *,
        now_mono: float | None = None,
        force: bool = False,
    ) -> bool:
        """Capture `<= 1080px` JPEG throttled `<= 1 Hz` and `16x16` tile-diff gated into `latest_video_jpeg_b64`."""
        if not _PIL_AVAILABLE:
            return False
        now_t = float(now_mono if now_mono is not None else time.monotonic())
        with self._video_lock:
            elapsed = now_t - self._last_video_capture_mono
            if not force and elapsed < self.video_min_interval_sec:
                return False

            if isinstance(rgb_or_pil, _PILImage.Image):
                pil_im = rgb_or_pil.convert("RGB")
            else:
                arr_u8 = np.asarray(rgb_or_pil, dtype=np.uint8)
                pil_im = _PILImage.fromarray(arr_u8).convert("RGB")

            w, h = pil_im.size
            if max(w, h) > self.video_max_dim:
                scale = float(self.video_max_dim) / float(max(w, h))
                pil_im = pil_im.resize(
                    (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                    _PILImage.Resampling.BILINEAR,
                )

            tile_im = pil_im.resize((16, 16), _PILImage.Resampling.BILINEAR)
            tile_f32 = np.asarray(tile_im, dtype=np.float32)
            if (
                not force
                and self._prev_tile_16x16 is not None
                and elapsed < 5.0
            ):
                mean_diff = float(np.mean(np.abs(tile_f32 - self._prev_tile_16x16)))
                if mean_diff < self.video_tile_diff_threshold:
                    return False

            buf = io.BytesIO()
            pil_im.save(buf, format="JPEG", quality=82)
            jpeg_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            self._prev_tile_16x16 = tile_f32
            self._last_video_capture_mono = now_t
            self.latest_video_jpeg_b64 = jpeg_b64
            self.latest_video_ts = time.time()

        if self.on_video_frame is not None:
            try:
                self.on_video_frame(self, jpeg_b64)
            except Exception:
                pass
        return True

    async def _consume_inbound_audio(self, track: Any) -> None:
        while not self._closed:
            try:
                frame = await track.recv()
            except MediaStreamError:
                break
            except Exception:
                break
            try:
                raw_nd = frame.to_ndarray()
                sr = int(getattr(frame, "sample_rate", 48000) or 48000)
                layout_obj = getattr(frame, "layout", None)
                channels = len(getattr(layout_obj, "channels", ()) or ())
                # Packed stereo in PyAV s16 returns shape (1, samples * channels)
                if (
                    channels > 1
                    and raw_nd.ndim == 2
                    and raw_nd.shape[0] == 1
                    and raw_nd.shape[1] % channels == 0
                ):
                    raw_nd = raw_nd.reshape(-1, channels)
                self.handle_inbound_pcm(raw_nd, sr)
            except Exception:
                continue

    async def _consume_inbound_video(self, track: Any) -> None:
        while not self._closed:
            try:
                frame = await track.recv()
            except MediaStreamError:
                break
            except Exception:
                break
            if (time.monotonic() - self._last_video_capture_mono) < self.video_min_interval_sec:
                continue
            try:
                pil_im = frame.to_image() if hasattr(frame, "to_image") else frame.to_ndarray(format="rgb24")
                self.ingest_video_frame_rgb(pil_im)
            except Exception:
                continue

    async def close_async(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.turn_cancel_event.set()
        self.outbound_audio.clear()
        self.outbound_audio.stop()
        for t in list(self._tasks):
            try:
                t.cancel()
            except Exception:
                pass
        self._tasks.clear()
        if self.pc is not None:
            try:
                await self.pc.close()
            except Exception:
                pass
            self.pc = None


class CloverWebRTCSessionManager:
    """Manages persistent `CloverWebRTCLoopThread` and WebRTC sessions for `POST /api/realtime/session`."""

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        max_sessions: int = 64,
        max_sessions_per_owner: int = 4,
        on_turn_commit: Callable[[CloverWebRTCSession, dict[str, Any]], None] | None = None,
        on_barge_in: Callable[[CloverWebRTCSession, dict[str, Any]], None] | None = None,
        on_video_frame: Callable[[CloverWebRTCSession, str], None] | None = None,
    ) -> None:
        self.model_dir = resolve_turn_vad_model_dir(model_dir)
        self.max_sessions = max(1, int(max_sessions))
        self.max_sessions_per_owner = max(1, int(max_sessions_per_owner))
        self.on_turn_commit = on_turn_commit
        self.on_barge_in = on_barge_in
        self.on_video_frame = on_video_frame
        self.loop_thread = CloverWebRTCLoopThread()
        self._lock = threading.Lock()
        self._sessions: dict[str, CloverWebRTCSession] = {}

    def get_session(self, session_id: str) -> CloverWebRTCSession | None:
        with self._lock:
            return self._sessions.get(str(session_id or ""))

    def list_session_ids(self) -> list[str]:
        with self._lock:
            return list(self._sessions.keys())

    def _allocate_session(
        self,
        *,
        conversation_id: str = "default",
        owner_id: str = "project",
        hear_mode: str = "my_voice",
        turn_detector: SileroSmartTurnDetector | None = None,
    ) -> tuple[CloverWebRTCSession, list[CloverWebRTCSession]]:
        eff_owner = str(owner_id or "project").strip() or "project"
        evicted: list[CloverWebRTCSession] = []
        with self._lock:
            owner_sids = [sid for sid, s in self._sessions.items() if s.owner_id == eff_owner]
            while len(owner_sids) >= self.max_sessions_per_owner:
                oldest_owner_sid = owner_sids.pop(0)
                old_s = self._sessions.pop(oldest_owner_sid, None)
                if old_s is not None:
                    evicted.append(old_s)
            if len(self._sessions) >= self.max_sessions:
                raise RuntimeError(
                    f"Maximum active WebRTC sessions ({self.max_sessions}) reached; please try again shortly."
                )
            session_id = f"rtc_{secrets.token_hex(8)}"
            sess = CloverWebRTCSession(
                session_id=session_id,
                conversation_id=conversation_id,
                owner_id=eff_owner,
                hear_mode=hear_mode,
                loop_thread=self.loop_thread,
                model_dir=self.model_dir,
                turn_detector=turn_detector,
                on_turn_commit=self.on_turn_commit,
                on_barge_in=self.on_barge_in,
                on_video_frame=self.on_video_frame,
            )
            self._sessions[session_id] = sess
        return sess, evicted

    def _close_sessions_safely(self, sessions: list[CloverWebRTCSession], *, timeout: float = 3.0) -> None:
        if not sessions:
            return
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        on_loop_thread = running_loop is not None or (threading.current_thread() is self.loop_thread._thread)
        for old_sess in sessions:
            if running_loop is not None:
                asyncio.ensure_future(old_sess.close_async())
            elif on_loop_thread:
                if self.loop_thread.is_running:
                    self.loop_thread.call_soon_threadsafe(lambda s=old_sess: asyncio.ensure_future(s.close_async()))
            elif self.loop_thread.is_running:
                try:
                    self.loop_thread.run_coro_sync(old_sess.close_async(), timeout=timeout)
                except Exception:
                    pass

    def create_local_session(
        self,
        *,
        conversation_id: str = "default",
        owner_id: str = "project",
        hear_mode: str = "my_voice",
        turn_detector: SileroSmartTurnDetector | None = None,
    ) -> CloverWebRTCSession:
        """Create and register a `CloverWebRTCSession` (usable even without `aiortc` SDP transport)."""
        sess, evicted = self._allocate_session(
            conversation_id=conversation_id,
            owner_id=owner_id,
            hear_mode=hear_mode,
            turn_detector=turn_detector,
        )
        self._close_sessions_safely(evicted, timeout=3.0)
        return sess

    async def _negotiate_offer_async(
        self,
        *,
        offer_sdp: str,
        offer_type: str,
        conversation_id: str,
        hear_mode: str,
        owner_id: str = "project",
    ) -> dict[str, Any]:
        if not _AIORTC_AVAILABLE or RTCPeerConnection is None or RTCSessionDescription is None:
            raise RuntimeError("aiortc and PyAV are required for WebRTC SDP negotiation.")

        sess, evicted = self._allocate_session(
            conversation_id=conversation_id,
            owner_id=owner_id,
            hear_mode=hear_mode,
        )
        for old_sess in evicted:
            try:
                await old_sess.close_async()
            except Exception:
                pass

        pc: Any | None = None
        try:
            pc = RTCPeerConnection()
            sess.pc = pc

            # Server-created `clover-events` DataChannel if client didn't create one in Offer, plus listener
            @pc.on("datachannel")
            def _on_datachannel(channel: Any) -> None:
                if getattr(channel, "label", "") in ("clover-events", "events", ""):
                    sess.attach_data_channel(channel)

            @pc.on("track")
            def _on_track(track: Any) -> None:
                kind = getattr(track, "kind", "")
                if kind == "audio":
                    t_aud = asyncio.ensure_future(sess._consume_inbound_audio(track))
                    sess._tasks.append(t_aud)
                elif kind == "video":
                    t_vid = asyncio.ensure_future(sess._consume_inbound_video(track))
                    sess._tasks.append(t_vid)

            @pc.on("connectionstatechange")
            async def _on_conn_state() -> None:
                state = getattr(pc, "connectionState", "")
                if state in ("failed", "closed"):
                    with self._lock:
                        self._sessions.pop(sess.session_id, None)
                    await sess.close_async()

            await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type=offer_type))

            # Attach outbound `20 ms` `48 kHz` audio track onto existing audio transceiver or addTrack
            added_to_transceiver = False
            for tr in pc.getTransceivers():
                if getattr(tr, "kind", "") == "audio":
                    tr.sender.replaceTrack(sess.outbound_audio)
                    if getattr(tr, "direction", "") in ("recvonly", "sendrecv"):
                        tr.direction = "sendrecv"
                    added_to_transceiver = True
                    break
            if not added_to_transceiver:
                pc.addTrack(sess.outbound_audio)

            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)

            # Wait briefly for host ICE candidates so vanilla non-trickle HTTP SDP Offer/Answer completes cleanly
            deadline = time.monotonic() + 2.5
            while getattr(pc, "iceGatheringState", "complete") != "complete" and time.monotonic() < deadline:
                await asyncio.sleep(0.02)

            local_desc = pc.localDescription
            return {
                "ok": True,
                "sdp": local_desc.sdp,
                "type": local_desc.type,
                "session_id": sess.session_id,
                "conversation_id": sess.conversation_id,
                "owner_id": sess.owner_id,
                "hear_mode": sess.hear_mode,
                "silero_backend": sess.turn_detector.silero_backend,
                "smart_turn_backend": sess.turn_detector.smart_turn_backend,
            }
        except Exception:
            with self._lock:
                self._sessions.pop(sess.session_id, None)
            try:
                await sess.close_async()
            except Exception:
                pass
            if pc is not None:
                try:
                    await pc.close()
                except Exception:
                    pass
            raise

    def negotiate_offer(
        self,
        payload: dict[str, Any],
        *,
        owner_id: str | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Synchronous `POST /api/realtime/session` handler bridging `BaseHTTPRequestHandler` -> `aiortc`."""
        offer_sdp = str(payload.get("sdp") or "").strip()
        offer_type = str(payload.get("type") or "offer").strip().lower()
        if not offer_sdp or offer_type != "offer":
            return {"ok": False, "error": "Expected WebRTC SDP offer with non-empty 'sdp' and type='offer'."}
        if not _AIORTC_AVAILABLE:
            return {"ok": False, "error": "aiortc is not installed on this Python runtime."}

        conversation_id = str(payload.get("conversation_id") or "default").strip() or "default"
        hear_mode = normalize_hear_mode(str(payload.get("hear_mode") or "my_voice"))
        eff_owner = str(owner_id or payload.get("owner_id") or "project").strip() or "project"
        try:
            return self.loop_thread.run_coro_sync(
                self._negotiate_offer_async(
                    offer_sdp=offer_sdp,
                    offer_type=offer_type,
                    conversation_id=conversation_id,
                    hear_mode=hear_mode,
                    owner_id=eff_owner,
                ),
                timeout=timeout,
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def close_session(self, session_id: str) -> bool:
        with self._lock:
            sess = self._sessions.pop(str(session_id or ""), None)
        if sess is None:
            return False
        self._close_sessions_safely([sess], timeout=5.0)
        return True

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        self._close_sessions_safely(sessions, timeout=3.0)
        self.loop_thread.shutdown()
