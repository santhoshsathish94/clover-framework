"""Piece 4 — Senses 2 & 3 (`Hear` & `Speak`): `0B` Audio DSP + Fail-Closed Ear & Voice Bridges.

Design rules enforced from late-2026 research & Opus audit:
  1. `0B` DSP handles silence stripping (VAD), `80/128-bin` Log-Mel filterbanks, and
     **language-neutral** physical prosody telemetry (`f0_median_hz`, `f0_slope_st_per_sec`,
     `rms_db_mean`, `pause_spans_ms`). Never hardcode `rising F0 == question` (which breaks
     tonal languages such as Mandarin Tone 2, Cantonese, Thai, and Vietnamese).
  2. `0B` TTS normalization deterministically expands `ExactSymbolTape` handles, currencies,
     percentages, and ISO dates into clean clause-chunked text + deterministic sub-`60 ms`
     `BargeInTurnController` cancellation on user speech overlap.
  3. Neural Ear (`Parakeet-TDT-0.6B-v3`, `IndicConformer-600M`, `Moonshine-61.5M`) and Voice
     (`Kokoro-82M`, `VoxCPM2`, `Step-Audio-EditX`) converters must pass `validate_converter_gate`
     (blocking `CC-BY-NC` traps like `Breeze-TTS-2`, `Fish-Audio-S2`, and `Voxtral-TTS`).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
import re
from typing import Any, Callable
import wave

import numpy as np

from .fail_closed_loader import ConverterManifest, validate_converter_gate
from .symbol_tape import ExactSymbolTape
from .tool_router import ToolSpec


@dataclass(frozen=True)
class SpeechSpan:
    start_sec: float
    end_sec: float
    start_sample: int
    end_sample: int
    mean_dbfs: float


def read_wav_pcm_0b(wav_source: bytes | str | Path) -> tuple[np.ndarray, int]:
    """Decode `8/16/32-bit` PCM WAV to mono `float32` in `[-1.0, 1.0]` using stdlib `wave`."""
    stream: io.BytesIO | str
    if isinstance(wav_source, (str, Path)):
        stream = str(wav_source)
    else:
        stream = io.BytesIO(wav_source)

    with wave.open(stream, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        triplets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed24 = (
            triplets[:, 0].astype(np.int32)
            | (triplets[:, 1].astype(np.int32) << 8)
            | (triplets[:, 2].astype(np.int8).astype(np.int32) << 16)
        )
        pcm = signed24.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, int(sample_rate)


def write_wav_pcm16_0b(samples: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Encode mono `float32` audio in `[-1.0, 1.0]` to 16-bit PCM WAV bytes (`0B`)."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def segment_vad_speech_0b(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 20.0,
    energy_threshold_dbfs: float = -42.0,
    snr_margin_db: float = 10.0,
    preroll_frames: int = 1,
    hangover_frames: int = 4,
    min_speech_ms: float = 80.0,
) -> dict[str, Any]:
    """`0B` Adaptive Noise-Floor + RMS + ZCR Voice Activity Detector prior to ASR."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    total_samples = int(audio.size)
    frame_len = max(1, int(round(sample_rate * (frame_ms / 1000.0))))
    if total_samples < frame_len:
        return {
            "duration_sec": round(total_samples / max(1, sample_rate), 4),
            "speech_sec": 0.0,
            "skipped_silence_ratio": 1.0,
            "spans": [],
            "pause_spans_ms": [],
        }

    n_frames = total_samples // frame_len
    framed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-16)
    dbfs = 20.0 * np.log10(np.maximum(rms, 1e-8))

    # Zero-crossing rate per frame (rejects DC offset / sub-audible hum and catches unvoiced fricatives)
    signs = framed >= 0.0
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1) if frame_len > 1 else np.zeros(n_frames)

    # Adaptive threshold: catches quiet speech (e.g. -45 dBFS over -80 dBFS floor) while rejecting pure silence
    noise_floor_dbfs = float(np.percentile(dbfs, 15))
    adaptive_thresh = max(-58.0, min(energy_threshold_dbfs, noise_floor_dbfs + snr_margin_db))
    raw_active = (dbfs >= adaptive_thresh) & (zcr <= 0.48)

    smoothed = np.zeros(n_frames, dtype=bool)
    hold = 0
    for idx, is_on in enumerate(raw_active):
        if is_on:
            for pre_i in range(max(0, idx - preroll_frames), idx + 1):
                smoothed[pre_i] = True
            hold = hangover_frames
        elif hold > 0:
            smoothed[idx] = True
            hold -= 1

    min_frames = max(1, int(round(min_speech_ms / frame_ms)))
    spans: list[SpeechSpan] = []
    idx = 0
    while idx < n_frames:
        if not smoothed[idx]:
            idx += 1
            continue
        start_f = idx
        while idx < n_frames and smoothed[idx]:
            idx += 1
        end_f = idx
        if (end_f - start_f) >= min_frames:
            s_samp = start_f * frame_len
            e_samp = min(total_samples, end_f * frame_len)
            spans.append(
                SpeechSpan(
                    start_sec=round(s_samp / sample_rate, 4),
                    end_sec=round(e_samp / sample_rate, 4),
                    start_sample=s_samp,
                    end_sample=e_samp,
                    mean_dbfs=round(float(np.mean(dbfs[start_f:end_f])), 2),
                )
            )

    pause_spans_ms: list[dict[str, float]] = []
    for prev_sp, next_sp in zip(spans, spans[1:]):
        gap_ms = round((next_sp.start_sec - prev_sp.end_sec) * 1000.0, 1)
        if gap_ms >= frame_ms:
            pause_spans_ms.append(
                {"start_sec": prev_sp.end_sec, "end_sec": next_sp.start_sec, "duration_ms": gap_ms}
            )

    speech_samples = sum(sp.end_sample - sp.start_sample for sp in spans)
    total_sec = total_samples / max(1, sample_rate)
    speech_sec = speech_samples / max(1, sample_rate)
    return {
        "duration_sec": round(total_sec, 4),
        "speech_sec": round(speech_sec, 4),
        "skipped_silence_ratio": round(1.0 - (speech_samples / max(1, total_samples)), 4),
        "spans": [
            {
                "start_sec": sp.start_sec,
                "end_sec": sp.end_sec,
                "start_sample": sp.start_sample,
                "end_sample": sp.end_sample,
                "mean_dbfs": sp.mean_dbfs,
            }
            for sp in spans
        ],
        "pause_spans_ms": pause_spans_ms,
    }


def _slaney_hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    f = np.asarray(hz, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, f / f_sp)


def _slaney_mel_to_hz(mel: np.ndarray) -> np.ndarray:
    m = np.asarray(mel, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def _build_slaney_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
    *,
    ensure_non_empty: bool = False,
) -> np.ndarray:
    mel_pts = np.linspace(float(_slaney_hz_to_mel(f_min)), float(_slaney_hz_to_mel(f_max)), n_mels + 2)
    hz_pts = _slaney_mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - left) / max(1e-9, center - left)
        down = (right - fft_freqs) / max(1e-9, right - center)
        tri = np.maximum(0.0, np.minimum(up, down))
        # Slaney area normalization: 2 / (f_right - f_left)
        enorm = 2.0 / max(1e-9, right - left)
        tri = tri * enorm
        if ensure_non_empty and float(np.sum(tri)) <= 0.0:
            # Interpolate between the two bracketing FFT bins when Mel channel < FFT bin spacing
            nearest = int(np.argmin(np.abs(fft_freqs - center)))
            tri[nearest] = enorm
        fb[m] = tri
    return fb.astype(np.float32)


def compute_log_mel_spectrogram_0b(
    samples: np.ndarray,
    sample_rate: int = 16000,
    *,
    n_mels: int = 80,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
    f_min: float = 0.0,
    f_max: float | None = None,
    preset: str = "generic_slaney",
) -> np.ndarray:
    """Compute `(n_mels, n_frames)` log-Mel spectrogram (`0B` NumPy presets for Whisper & Parakeet/NeMo)."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    nyquist = sample_rate / 2.0
    hi_hz = min(nyquist, f_max if f_max is not None else nyquist)

    if preset == "whisper_v3":
        win_len = int(round(sample_rate * 0.025))  # 400 at 16 kHz (NOT 512!)
        hop_len = int(round(sample_rate * 0.010))  # 160 at 16 kHz
        n_fft = win_len
        if audio.size < win_len:
            audio = np.pad(audio, (0, win_len - audio.size))
        pad = n_fft // 2
        padded = np.pad(audio, (pad, pad), mode="reflect")
        window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_len) / win_len)).astype(np.float32)
        n_frames = 1 + (padded.size - win_len) // hop_len
        strides = (padded.strides[0] * hop_len, padded.strides[0])
        frames = np.lib.stride_tricks.as_strided(padded, shape=(n_frames, win_len), strides=strides)
        # Drop final center-padded frame per Whisper STFT spec
        if frames.shape[0] > 1:
            frames = frames[:-1]
        magnitudes = np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1)) ** 2
        fb = _build_slaney_mel_filterbank(sample_rate, n_fft, n_mels, 0.0, hi_hz, ensure_non_empty=False)
        mel_spec = magnitudes @ fb.T
        log_spec = np.log10(np.maximum(mel_spec, 1e-10))
        log_spec = np.maximum(log_spec, float(np.max(log_spec)) - 8.0)
        return ((log_spec + 4.0) / 4.0).T.astype(np.float32)

    if preset == "parakeet_nemo":
        win_len = max(16, int(round(sample_rate * (win_ms / 1000.0))))
        hop_len = max(8, int(round(sample_rate * (hop_ms / 1000.0))))
        n_fft = 1 << (win_len - 1).bit_length()  # 512 at 16 kHz
        if audio.size == 0:
            audio = np.zeros(win_len, dtype=np.float32)
        valid_frames = max(1, 1 + audio.size // hop_len)
        pre = np.empty_like(audio)
        pre[0] = audio[0]
        if audio.size > 1:
            pre[1:] = audio[1:] - 0.97 * audio[:-1]
        pad = n_fft // 2
        padded = np.pad(pre, (pad, pad), mode="constant", constant_values=0.0)
        window = np.hanning(win_len).astype(np.float32)  # symmetric Hann (`periodic=False`)
        n_frames = 1 + (padded.size - win_len) // hop_len
        strides = (padded.strides[0] * hop_len, padded.strides[0])
        frames = np.lib.stride_tricks.as_strided(padded, shape=(n_frames, win_len), strides=strides)
        frames = frames[:valid_frames]
        power_spec = np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1)) ** 2
        fb = _build_slaney_mel_filterbank(sample_rate, n_fft, n_mels, 0.0, hi_hz, ensure_non_empty=False)
        log_mel = np.log((power_spec @ fb.T) + float(2.0 ** -24)).T  # (n_mels, valid_frames)
        if log_mel.shape[1] >= 2:
            mean = np.mean(log_mel, axis=1, keepdims=True)
            std = np.std(log_mel, axis=1, ddof=1, keepdims=True) + 1e-5
            log_mel = (log_mel - mean) / std
        return log_mel.astype(np.float32)

    if preset != "generic_slaney":
        raise ValueError(f"Unknown preset {preset!r}; expected 'generic_slaney', 'whisper_v3', or 'parakeet_nemo'")

    win_len = max(16, int(round(sample_rate * (win_ms / 1000.0))))
    hop_len = max(8, int(round(sample_rate * (hop_ms / 1000.0))))
    n_fft = max(512, 1 << (win_len - 1).bit_length())
    if audio.size < win_len:
        audio = np.pad(audio, (0, win_len - audio.size))
    n_frames = 1 + (audio.size - win_len) // hop_len
    strides = (audio.strides[0] * hop_len, audio.strides[0])
    frames = np.lib.stride_tricks.as_strided(audio, shape=(n_frames, win_len), strides=strides)
    windowed = frames * np.hanning(win_len).astype(np.float32)
    power_spec = (np.abs(np.fft.rfft(windowed, n=n_fft, axis=1)) ** 2) / n_fft
    fb = _build_slaney_mel_filterbank(sample_rate, n_fft, n_mels, f_min, hi_hz, ensure_non_empty=True)
    mel_energy = np.maximum(power_spec @ fb.T, 1e-10)
    return np.log(mel_energy.T).astype(np.float32)


def extract_neutral_prosody_telemetry_0b(
    samples: np.ndarray,
    sample_rate: int,
    *,
    f0_min_hz: float = 75.0,
    f0_max_hz: float = 450.0,
) -> dict[str, Any]:
    """Extract **language-neutral** physical prosody cues (`F0`, `dBFS`, `voiced_fraction`).

    Uses a 64 ms analysis window (~5 periods at 75 Hz) and Cauchy-Schwarz lag-energy
    normalized cross-correlation so low-pitched male voices suffer zero lag-taper attenuation.
    """
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    vad = segment_vad_speech_0b(audio, sample_rate)
    frame_len = max(128, int(round(sample_rate * 0.064)))
    hop_len = max(32, int(round(sample_rate * 0.016)))
    min_lag = max(1, int(sample_rate / f0_max_hz))
    max_lag = max(min_lag + 1, int(sample_rate / f0_min_hz))

    f0_track: list[tuple[float, float]] = []
    total_frames = 0
    if audio.size >= max(frame_len, max_lag + 8):
        for start in range(0, audio.size - frame_len + 1, hop_len):
            total_frames += 1
            frame = audio[start : start + frame_len].astype(np.float64)
            frame = frame - float(np.mean(frame))
            energy = float(np.dot(frame, frame))
            if energy / frame_len < 1e-7:
                continue
            n_corr = 1 << (2 * frame_len - 1).bit_length()
            spec = np.fft.rfft(frame, n=n_corr)
            acf = np.fft.irfft(spec * np.conj(spec), n=n_corr)[: max_lag + 1]
            # Exact prefix/suffix energy at each lag k for unbiased [-1, 1] NCCF
            sq = frame * frame
            cum_sq = np.cumsum(sq)
            lags = np.arange(min_lag, max_lag + 1)
            overlap_lens = frame_len - lags
            valid_mask = overlap_lens >= max(16, min_lag)
            if not np.any(valid_mask):
                continue
            lags = lags[valid_mask]
            e_prefix = cum_sq[frame_len - 1 - lags]
            e_suffix = cum_sq[frame_len - 1] - np.where(lags > 0, cum_sq[lags - 1], 0.0)
            denom = np.sqrt(np.maximum(1e-18, e_prefix * e_suffix))
            nccf = acf[lags] / denom
            global_peak = float(np.max(nccf))
            if global_peak >= 0.55:
                # RAPT/YIN first-strong-peak rule: choose smallest lag (fundamental period T0,
                # avoiding 2*T0 / 3*T0 subharmonic octave errors) with local peak >= 0.90 * max
                thresh = max(0.55, 0.90 * global_peak)
                chosen_idx: int | None = None
                for k_i in range(1, nccf.size - 1):
                    if nccf[k_i] >= thresh and nccf[k_i] >= nccf[k_i - 1] and nccf[k_i] >= nccf[k_i + 1]:
                        chosen_idx = k_i
                        break
                if chosen_idx is None:
                    chosen_idx = int(np.argmax(nccf))

                # Parabolic sub-sample lag refinement
                if 0 < chosen_idx < nccf.size - 1:
                    y0, y1, y2 = float(nccf[chosen_idx - 1]), float(nccf[chosen_idx]), float(nccf[chosen_idx + 1])
                    d_par = y0 - 2.0 * y1 + y2
                    delta_lag = 0.5 * (y0 - y2) / d_par if abs(d_par) > 1e-12 else 0.0
                else:
                    delta_lag = 0.0
                refined_lag = float(lags[chosen_idx]) + delta_lag
                t_sec = (start + 0.5 * frame_len) / sample_rate
                f0_track.append((t_sec, float(sample_rate) / max(1.0, refined_lag)))

    rms_all = float(np.sqrt(np.mean(audio * audio) + 1e-16)) if audio.size else 1e-8
    peak_all = float(np.max(np.abs(audio))) if audio.size else 1e-8

    if f0_track:
        times = np.array([p[0] for p in f0_track], dtype=np.float64)
        hz_vals = np.array([p[1] for p in f0_track], dtype=np.float64)
        f0_median = float(np.median(hz_vals))
        if times.size >= 2 and (times[-1] - times[0]) > 1e-3:
            semitones = 12.0 * np.log2(hz_vals / max(1.0, f0_median))
            slope_st_s = float(np.polyfit(times, semitones, 1)[0])
        else:
            slope_st_s = 0.0
    else:
        f0_median = 0.0
        slope_st_s = 0.0

    return {
        "f0_median_hz": round(f0_median, 2),
        "f0_slope_semitones_per_sec": round(slope_st_s, 3),
        "voiced_fraction": round(len(f0_track) / max(1, total_frames), 4),
        "rms_dbfs": round(20.0 * math.log10(max(rms_all, 1e-8)), 2),
        "peak_dbfs": round(20.0 * math.log10(max(peak_all, 1e-8)), 2),
        "pause_spans_ms": vad["pause_spans_ms"],
        "speech_sec": vad["speech_sec"],
        "skipped_silence_ratio": vad["skipped_silence_ratio"],
    }


_USD_SCALE_RE = re.compile(
    r"\$(\d[\d,]*(?:\.\d+)?)\s+(thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)
_USD_RE = re.compile(r"\$(\d[\d,]*)(?:\.(\d{1,2}))?(?!\d|\.\d)")
_PCT_RE = re.compile(r"\b(\d+(?:\.\d+)?)%")
_ISO_DATE_RE = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_MONTHS = (
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_BULLET_RE = re.compile(r"(?m)^\s*(?:#{1,6}\s+|[*+-]\s+)")
_MD_DECOR_RE = re.compile(r"(\*{1,3}|_{1,3}|`+)")
_HASH_NUM_RE = re.compile(r"#(\d+)")


def normalize_tts_text_0b(
    text: str,
    *,
    tape: ExactSymbolTape | None = None,
    max_chunk_chars: int = 160,
) -> list[str]:
    """Deterministically strip Markdown, normalize currencies/dates/#IDs, and split into TTS clauses."""
    expanded = tape.resolve_text(text, strict=False) if tape is not None else text

    # Strip Markdown links, headings, bullet markers, bold/italic asterisks, and backticks
    expanded = _MD_LINK_RE.sub(r"\1", expanded)
    expanded = _MD_HEADING_BULLET_RE.sub("", expanded)
    expanded = _MD_DECOR_RE.sub("", expanded)
    expanded = _HASH_NUM_RE.sub(r"number \1", expanded)

    # Expand `$1.5 million` BEFORE plain `$X.YY` so `1.5` is never misread as `1 dollar and 5 cents`
    expanded = _USD_SCALE_RE.sub(
        lambda m: f"{m.group(1).replace(',', '')} {m.group(2).lower()} dollars",
        expanded,
    )

    def _sub_usd(m: re.Match[str]) -> str:
        dollars = m.group(1).replace(",", "")
        cents_raw = m.group(2)
        d_word = "dollar" if dollars == "1" else "dollars"
        if cents_raw:
            cents_val = int(cents_raw.ljust(2, "0"))  # `$2.5` -> 50 cents, `$2.05` -> 5 cents
            if cents_val > 0:
                c_word = "cent" if cents_val == 1 else "cents"
                return f"{dollars} {d_word} and {cents_val} {c_word}"
        return f"{dollars} {d_word}"

    expanded = _USD_RE.sub(_sub_usd, expanded)
    expanded = _PCT_RE.sub(r"\1 percent", expanded)
    expanded = _ISO_DATE_RE.sub(
        lambda m: f"{_MONTHS[int(m.group(2))]} {int(m.group(3))}, {m.group(1)}", expanded
    )
    expanded = " ".join(expanded.split())
    if not expanded:
        return []

    raw_clauses = re.split(r"(?<=[.!?;:])\s+", expanded)
    chunks: list[str] = []
    cur = ""
    for clause in raw_clauses:
        if not clause:
            continue
        while len(clause) > max_chunk_chars:
            cut = clause.rfind(" ", 0, max_chunk_chars)
            if cut <= 0:
                cut = max_chunk_chars
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(clause[:cut].strip())
            clause = clause[cut:].strip()
        if not cur:
            cur = clause
        elif len(cur) + 1 + len(clause) <= max_chunk_chars:
            cur = f"{cur} {clause}"
        else:
            chunks.append(cur)
            cur = clause
    if cur:
        chunks.append(cur)
    return chunks


class BargeInTurnController:
    """`0B` duplex turn-taking controller (`<= 60 ms` TTS cancellation on live user barge-in)."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: float = 20.0,
        trigger_dbfs: float = -36.0,
        consecutive_frames_to_interrupt: int = 3,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.trigger_dbfs = trigger_dbfs
        self.required_frames = max(1, consecutive_frames_to_interrupt)
        self._active_streak = 0
        self.tts_playing = False
        self.interrupted = False

    def start_tts_playback(self) -> None:
        self.tts_playing = True
        self.interrupted = False
        self._active_streak = 0

    def push_mic_frame(self, mic_samples: np.ndarray) -> bool:
        """Process one `20 ms` mic frame; returns `True` immediately when TTS must halt."""
        arr = np.asarray(mic_samples, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12)) if arr.size else 1e-7
        dbfs = 20.0 * math.log10(max(rms, 1e-7))
        if dbfs >= self.trigger_dbfs:
            self._active_streak += 1
        else:
            self._active_streak = 0

        if self.tts_playing and self._active_streak >= self.required_frames:
            self.tts_playing = False
            self.interrupted = True
            return True
        return False


class EarConverterAdapter:
    """Fail-closed adapter for `Parakeet-TDT-0.6B-v3`, `IndicConformer-600M`, or `Moonshine`."""

    def __init__(
        self,
        manifest_path: str | Path,
        transcribe_fn: Callable[[np.ndarray, int], str],
    ) -> None:
        self.manifest: ConverterManifest = validate_converter_gate(Path(manifest_path))
        if self.manifest.sense != "hear":
            raise ValueError(f"Expected sense='hear', got {self.manifest.sense!r}")
        self._transcribe_fn = transcribe_fn

    def transcribe_with_telemetry(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        tape: ExactSymbolTape | None = None,
    ) -> dict[str, Any]:
        vad = segment_vad_speech_0b(samples, sample_rate)
        telemetry = extract_neutral_prosody_telemetry_0b(samples, sample_rate)
        if not vad["spans"]:
            return {
                "converter_id": self.manifest.converter_id,
                "transcript": "",
                "neural_calls": 0,
                "span_offset_map": [],
                "telemetry": telemetry,
            }

        span_offset_map: list[dict[str, float]] = []
        concat_cursor_samp = 0
        chunks_to_join: list[np.ndarray] = []
        for sp in vad["spans"]:
            s_samp = int(sp["start_sample"])
            e_samp = int(sp["end_sample"])
            seg_len = e_samp - s_samp
            span_offset_map.append(
                {
                    "orig_start_sec": sp["start_sec"],
                    "orig_end_sec": sp["end_sec"],
                    "concat_start_sec": round(concat_cursor_samp / sample_rate, 4),
                    "concat_end_sec": round((concat_cursor_samp + seg_len) / sample_rate, 4),
                }
            )
            concat_cursor_samp += seg_len
            chunks_to_join.append(samples[s_samp:e_samp])

        voiced_audio = np.concatenate(chunks_to_join)
        raw_text = self._transcribe_fn(voiced_audio, sample_rate).strip()
        encoded_text = tape.encode_text(raw_text) if (tape is not None and raw_text) else raw_text
        return {
            "converter_id": self.manifest.converter_id,
            "transcript": encoded_text,
            "neural_calls": 1,
            "span_offset_map": span_offset_map,
            "telemetry": telemetry,
        }


class VoiceConverterAdapter:
    """Fail-closed adapter for `Kokoro-82M`, `VoxCPM2`, or `Step-Audio-EditX`."""

    def __init__(
        self,
        manifest_path: str | Path,
        synthesize_fn: Callable[[str], tuple[np.ndarray, int]],
    ) -> None:
        self.manifest: ConverterManifest = validate_converter_gate(Path(manifest_path))
        if self.manifest.sense != "speak":
            raise ValueError(f"Expected sense='speak', got {self.manifest.sense!r}")
        self._synthesize_fn = synthesize_fn

    def synthesize_clauses(
        self,
        text: str,
        *,
        tape: ExactSymbolTape | None = None,
        barge_in: BargeInTurnController | None = None,
        on_clause_audio: Callable[[int, str, np.ndarray, int], bool | None] | None = None,
    ) -> dict[str, Any]:
        clauses = normalize_tts_text_0b(text, tape=tape)
        if barge_in is not None:
            barge_in.start_tts_playback()
        audio_chunks: list[np.ndarray] = []
        sr = 24000
        spoken_clauses: list[str] = []
        for idx, clause in enumerate(clauses):
            if barge_in is not None and barge_in.interrupted:
                break
            pcm, sr = self._synthesize_fn(clause)
            arr_pcm = np.asarray(pcm, dtype=np.float32)
            audio_chunks.append(arr_pcm)
            spoken_clauses.append(clause)
            if on_clause_audio is not None:
                keep_going = on_clause_audio(idx, clause, arr_pcm, sr)
                if keep_going is False:
                    break

        merged = np.concatenate(audio_chunks) if audio_chunks else np.zeros(0, dtype=np.float32)
        return {
            "converter_id": self.manifest.converter_id,
            "clauses_total": len(clauses),
            "clauses_spoken": len(spoken_clauses),
            "sample_rate": sr,
            "audio_samples": int(merged.size),
            "audio": merged,
        }


def build_hear_speak_tool_specs(tape: ExactSymbolTape | None = None) -> list[ToolSpec]:
    """Register `0B` Sense-2 (`Hear`) and Sense-3 (`Speak`) DSP components for `TopKToolRouter`."""
    return [
        ToolSpec(
            name="hear_wav_telemetry_0b",
            description="Analyze WAV audio at 0B cost for VAD speech spans, silence ratio, and neutral F0/dBFS prosody telemetry.",
            input_schema={
                "type": "object",
                "properties": {"wav_path": {"type": "string"}},
                "required": ["wav_path"],
                "additionalProperties": False,
            },
            handler=lambda args: extract_neutral_prosody_telemetry_0b(
                *read_wav_pcm_0b(args["wav_path"])
            ),
            tags=("audio", "wav", "vad", "hear", "speech", "pitch", "prosody"),
        ),
        ToolSpec(
            name="speak_normalize_clauses_0b",
            description="Normalize currencies, percentages, dates, and Symbol Tape handles into streaming TTS clauses.",
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
            grounds_factual_claims=False,
            handler=lambda args: {"clauses": normalize_tts_text_0b(args["text"], tape=tape)},
            tags=("tts", "speak", "voice", "normalize", "audio"),
        ),
    ]
