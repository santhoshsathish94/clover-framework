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
    hangover_frames: int = 4,
    min_speech_ms: float = 80.0,
) -> dict[str, Any]:
    """`0B` RMS-energy + ZCR Voice Activity Detector that strips dead silence prior to ASR."""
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
    rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
    dbfs = 20.0 * np.log10(np.maximum(rms, 1e-7))

    raw_active = dbfs >= energy_threshold_dbfs
    smoothed = np.zeros(n_frames, dtype=bool)
    hold = 0
    for idx, is_on in enumerate(raw_active):
        if is_on:
            smoothed[idx] = True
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


def compute_log_mel_spectrogram_0b(
    samples: np.ndarray,
    sample_rate: int = 16000,
    *,
    n_mels: int = 80,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Compute `(n_mels, n_frames)` log-Mel spectrogram (`0B` `numpy` STFT + HTK Mel bank)."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    win_len = max(16, int(round(sample_rate * (win_ms / 1000.0))))
    hop_len = max(8, int(round(sample_rate * (hop_ms / 1000.0))))
    n_fft = 1 << (win_len - 1).bit_length()
    if audio.size < win_len:
        audio = np.pad(audio, (0, win_len - audio.size))

    n_frames = 1 + (audio.size - win_len) // hop_len
    strides = (audio.strides[0] * hop_len, audio.strides[0])
    frames = np.lib.stride_tricks.as_strided(audio, shape=(n_frames, win_len), strides=strides)
    windowed = frames * np.hanning(win_len).astype(np.float32)
    power_spec = (np.abs(np.fft.rfft(windowed, n=n_fft, axis=1)) ** 2) / n_fft

    nyquist = sample_rate / 2.0
    hi_hz = min(nyquist, f_max if f_max is not None else nyquist)

    def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_pts = np.linspace(_hz_to_mel(f_min), _hz_to_mel(hi_hz), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, nyquist, n_fft // 2 + 1)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - left) / max(1e-6, center - left)
        down = (right - fft_freqs) / max(1e-6, right - center)
        fb[m] = np.maximum(0.0, np.minimum(up, down))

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

    Intentionally avoids any hardcoded `rising_pitch == question` label so tonal languages
    (Mandarin, Cantonese, Thai, Vietnamese) and regional prosody are interpreted by the
    Coordinator Brain in full linguistic context.
    """
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    vad = segment_vad_speech_0b(audio, sample_rate)
    frame_len = max(64, int(round(sample_rate * 0.032)))
    hop_len = max(32, int(round(sample_rate * 0.016)))
    min_lag = max(1, int(sample_rate / f0_max_hz))
    max_lag = max(min_lag + 1, int(sample_rate / f0_min_hz))

    f0_track: list[tuple[float, float]] = []
    total_frames = 0
    if audio.size >= max(frame_len, max_lag + 2):
        for start in range(0, audio.size - frame_len + 1, hop_len):
            total_frames += 1
            frame = audio[start : start + frame_len]
            frame = frame - float(np.mean(frame))
            energy = float(np.dot(frame, frame))
            if energy / frame_len < 1e-5:
                continue
            n_corr = 1 << (2 * frame_len - 1).bit_length()
            spec = np.fft.rfft(frame, n=n_corr)
            acf = np.fft.irfft(spec * np.conj(spec), n=n_corr)[: max_lag + 1]
            if acf[0] <= 1e-9 or max_lag >= acf.size:
                continue
            norm_acf = acf / acf[0]
            window = norm_acf[min_lag : max_lag + 1]
            if window.size == 0:
                continue
            rel_idx = int(np.argmax(window))
            peak_corr = float(window[rel_idx])
            if peak_corr >= 0.45:
                lag = min_lag + rel_idx
                t_sec = (start + 0.5 * frame_len) / sample_rate
                f0_track.append((t_sec, float(sample_rate) / lag))

    rms_all = float(np.sqrt(np.mean(audio * audio) + 1e-12)) if audio.size else 1e-7
    peak_all = float(np.max(np.abs(audio))) if audio.size else 1e-7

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
        "rms_dbfs": round(20.0 * math.log10(max(rms_all, 1e-7)), 2),
        "peak_dbfs": round(20.0 * math.log10(max(peak_all, 1e-7)), 2),
        "pause_spans_ms": vad["pause_spans_ms"],
        "speech_sec": vad["speech_sec"],
        "skipped_silence_ratio": vad["skipped_silence_ratio"],
    }


_USD_RE = re.compile(r"\$(\d[\d,]*)(?:\.(\d{1,2}))?\b")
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


def normalize_tts_text_0b(
    text: str,
    *,
    tape: ExactSymbolTape | None = None,
    max_chunk_chars: int = 160,
) -> list[str]:
    """Deterministically normalize symbols/currencies/dates and split into low-latency TTS clauses."""
    expanded = tape.resolve_text(text, strict=False) if tape is not None else text

    def _sub_usd(m: re.Match[str]) -> str:
        dollars = m.group(1).replace(",", "")
        cents = m.group(2)
        if cents and int(cents) > 0:
            return f"{dollars} dollars and {int(cents)} cents"
        return f"{dollars} dollars"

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
                "telemetry": telemetry,
            }

        voiced_audio = np.concatenate(
            [samples[sp["start_sample"] : sp["end_sample"]] for sp in vad["spans"]]
        )
        raw_text = self._transcribe_fn(voiced_audio, sample_rate).strip()
        encoded_text = tape.encode_text(raw_text) if (tape is not None and raw_text) else raw_text
        return {
            "converter_id": self.manifest.converter_id,
            "transcript": encoded_text,
            "neural_calls": 1,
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
    ) -> dict[str, Any]:
        clauses = normalize_tts_text_0b(text, tape=tape)
        if barge_in is not None:
            barge_in.start_tts_playback()
        audio_chunks: list[np.ndarray] = []
        sr = 24000
        spoken_clauses: list[str] = []
        for clause in clauses:
            if barge_in is not None and barge_in.interrupted:
                break
            pcm, sr = self._synthesize_fn(clause)
            audio_chunks.append(np.asarray(pcm, dtype=np.float32))
            spoken_clauses.append(clause)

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
            handler=lambda args: {"clauses": normalize_tts_text_0b(args["text"], tape=tape)},
            tags=("tts", "speak", "voice", "normalize", "audio"),
        ),
    ]
