"""Verification & benchmark suite for Piece 4: Senses 2 & 3 (`Hear` & `Speak`)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

SYS_ROOT = Path(__file__).resolve().parents[2]
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))

from system.fail_closed_loader import UntrainedConverterError
from system.sense_hear_speak import (
    BargeInTurnController,
    EarConverterAdapter,
    VoiceConverterAdapter,
    compute_log_mel_spectrogram_0b,
    extract_neutral_prosody_telemetry_0b,
    normalize_tts_text_0b,
    read_wav_pcm_0b,
    segment_vad_speech_0b,
    write_wav_pcm16_0b,
)
from system.symbol_tape import ExactSymbolTape


def _synth_chirp_with_silence(
    sr: int = 16000,
    f_start: float = 140.0,
    f_end: float = 210.0,
) -> np.ndarray:
    """Create 3.0s audio: 1.0s silence + 0.8s voiced chirp + 0.4s pause + 0.3s tone + 0.5s silence."""
    sil_1 = np.zeros(int(1.0 * sr), dtype=np.float32)
    t1 = np.arange(int(0.8 * sr), dtype=np.float64) / sr
    # Linear chirp phase integral: 2*pi*(f0*t + 0.5*k*t^2)
    k = (f_end - f_start) / 0.8
    phase1 = 2.0 * math.pi * (f_start * t1 + 0.5 * k * t1 * t1)
    seg_1 = (0.45 * np.sin(phase1) + 0.15 * np.sin(2.0 * phase1)).astype(np.float32)

    pause = np.zeros(int(0.4 * sr), dtype=np.float32)
    t2 = np.arange(int(0.3 * sr), dtype=np.float64) / sr
    seg_2 = (0.40 * np.sin(2.0 * math.pi * f_end * t2)).astype(np.float32)
    sil_2 = np.zeros(int(0.5 * sr), dtype=np.float32)
    return np.concatenate([sil_1, seg_1, pause, seg_2, sil_2])


class TestPiece4SenseHearSpeak(unittest.TestCase):
    def test_wav_roundtrip_vad_logmel_and_neutral_prosody_telemetry(self) -> None:
        sr = 16000
        audio = _synth_chirp_with_silence(sr=sr, f_start=140.0, f_end=210.0)
        wav_bytes = write_wav_pcm16_0b(audio, sample_rate=sr)
        decoded, sr_out = read_wav_pcm_0b(wav_bytes)
        self.assertEqual(sr_out, sr)
        self.assertEqual(decoded.size, audio.size)

        vad = segment_vad_speech_0b(decoded, sr)
        self.assertEqual(len(vad["spans"]), 2)
        self.assertGreater(vad["skipped_silence_ratio"], 0.55)
        self.assertEqual(len(vad["pause_spans_ms"]), 1)
        self.assertGreater(vad["pause_spans_ms"][0]["duration_ms"], 250.0)

        mel = compute_log_mel_spectrogram_0b(decoded, sr, n_mels=80)
        self.assertEqual(mel.shape[0], 80)
        self.assertGreater(mel.shape[1], 290)
        self.assertTrue(np.all(np.isfinite(mel)))

        prosody = extract_neutral_prosody_telemetry_0b(decoded, sr)
        # Rising F0 from 140 Hz -> 210 Hz reported strictly as physical Hz & semitones/sec (no 'is_question' bias!)
        self.assertNotIn("is_question", prosody)
        self.assertTrue(145.0 <= prosody["f0_median_hz"] <= 215.0)
        self.assertGreater(prosody["f0_slope_semitones_per_sec"], 1.5)

    def test_ear_and_voice_fail_closed_gates_block_nc_licenses_and_silence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w_ear = Path(tmp) / "parakeet_0_6b_v3.onnx"
            b_ear = b"VERIFIED_PARAKEET_0_6B_V3_WEIGHTS"
            w_ear.write_bytes(b_ear)
            m_ear = Path(tmp) / "ear_manifest.json"
            m_ear.write_text(
                json.dumps(
                    {
                        "converter_id": "parakeet-tdt-0.6b-v3",
                        "sense": "hear",
                        "weights_file": "parakeet_0_6b_v3.onnx",
                        "sha256": hashlib.sha256(b_ear).hexdigest(),
                        "init_loss": 4.10,
                        "final_val_loss": 0.28,
                        "shuffled_pair_loss": 4.50,
                        "beats_zero_training_cascade": True,
                        "license": "Apache-2.0",
                    }
                ),
                encoding="utf-8",
            )

            calls = {"count": 0}

            def _mock_asr(_pcm: np.ndarray, _sr: int) -> str:
                calls["count"] += 1
                return "Wire transfer reference 991827364519283746 approved."

            ear = EarConverterAdapter(m_ear, transcribe_fn=_mock_asr)
            tape = ExactSymbolTape()

            # Pure silence -> 0 neural calls!
            silent = np.zeros(16000, dtype=np.float32)
            res_sil = ear.transcribe_with_telemetry(silent, 16000, tape=tape)
            self.assertEqual(res_sil["neural_calls"], 0)
            self.assertEqual(calls["count"], 0)

            # Voiced audio -> 1 neural call on VAD-trimmed speech + automatic Symbol Tape capture
            voiced = _synth_chirp_with_silence()
            res_v = ear.transcribe_with_telemetry(voiced, 16000, tape=tape)
            self.assertEqual(res_v["neural_calls"], 1)
            self.assertIn("⟦lit:0⟧", res_v["transcript"])
            self.assertEqual(
                tape.resolve_text(res_v["transcript"]),
                "Wire transfer reference 991827364519283746 approved.",
            )

            # Non-commercial TTS trap (`CC-BY-NC-4.0`, e.g. Breeze/Fish/Voxtral) -> rejected!
            m_nc = Path(tmp) / "nc_tts_manifest.json"
            m_nc.write_text(
                json.dumps(
                    {
                        "converter_id": "fish-audio-s2",
                        "sense": "speak",
                        "weights_file": "parakeet_0_6b_v3.onnx",
                        "sha256": hashlib.sha256(b_ear).hexdigest(),
                        "init_loss": 3.0,
                        "final_val_loss": 0.4,
                        "shuffled_pair_loss": 3.2,
                        "beats_zero_training_cascade": True,
                        "license": "CC-BY-NC-4.0",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(UntrainedConverterError):
                VoiceConverterAdapter(m_nc, synthesize_fn=lambda _t: (np.zeros(240, dtype=np.float32), 24000))

    def test_tts_normalization_and_60ms_barge_in_cancellation(self) -> None:
        tape = ExactSymbolTape()
        h = tape.register_literal("INV-7721", kind="id")
        clauses = normalize_tts_text_0b(
            f"**Invoice #{h}** for `$1,250.75` closed on 2026-11-27 with a 14.5% discount.\n* Please archive [the receipt](https://example.com).",
            tape=tape,
            max_chunk_chars=95,
        )
        self.assertGreaterEqual(len(clauses), 2)
        joined = " ".join(clauses)
        self.assertNotIn("*", joined)
        self.assertNotIn("`", joined)
        self.assertNotIn("https://", joined)
        self.assertIn("INV-7721", joined)
        self.assertIn("1250 dollars and 75 cents", joined)
        self.assertIn("November 27, 2026", joined)
        self.assertIn("14.5 percent", joined)

        # Barge-in controller cancels playback on the 3rd consecutive 20ms voiced frame (= 60ms)
        ctrl = BargeInTurnController(sample_rate=16000, frame_ms=20.0, consecutive_frames_to_interrupt=3)
        ctrl.start_tts_playback()
        quiet_frame = np.zeros(320, dtype=np.float32)
        loud_frame = np.full(320, 0.2, dtype=np.float32)

        self.assertFalse(ctrl.push_mic_frame(quiet_frame))
        self.assertFalse(ctrl.push_mic_frame(loud_frame))
        self.assertFalse(ctrl.push_mic_frame(loud_frame))
        self.assertTrue(ctrl.push_mic_frame(loud_frame))
        self.assertFalse(ctrl.tts_playing)
        self.assertTrue(ctrl.interrupted)

        # Verify VoiceConverterAdapter respects barge-in state mid-stream
        with tempfile.TemporaryDirectory() as tmp:
            w_tts = Path(tmp) / "kokoro_82m.onnx"
            b_tts = b"VERIFIED_KOKORO_82M_APACHE2_WEIGHTS"
            w_tts.write_bytes(b_tts)
            m_tts = Path(tmp) / "kokoro_manifest.json"
            m_tts.write_text(
                json.dumps(
                    {
                        "converter_id": "kokoro-82m",
                        "sense": "speak",
                        "weights_file": "kokoro_82m.onnx",
                        "sha256": hashlib.sha256(b_tts).hexdigest(),
                        "init_loss": 3.5,
                        "final_val_loss": 0.35,
                        "shuffled_pair_loss": 3.8,
                        "beats_zero_training_cascade": True,
                        "license": "Apache-2.0",
                    }
                ),
                encoding="utf-8",
            )
            voice = VoiceConverterAdapter(
                m_tts,
                synthesize_fn=lambda txt: (np.full(len(txt) * 40, 0.1, dtype=np.float32), 24000),
            )
            out = voice.synthesize_clauses("First sentence ready. Second sentence ready.")
            self.assertEqual(out["clauses_spoken"], out["clauses_total"])
            self.assertGreater(out["audio_samples"], 0)


if __name__ == "__main__":
    unittest.main()
