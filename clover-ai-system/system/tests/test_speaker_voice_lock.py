"""Comprehensive verification suite for Clover's 2-Mode Live Hearing (`speaker_voice_lock.py`).

Covers:
  1. `my_voice` mode Stage-A & Stage-B rejections:
     (a) 440 Hz pure sine tone (and 200 Hz in-band sine tone),
     (b) broadband transient clicks AND steady fan/hum noise,
     (c) 2.5 kHz bird chirp vocalization,
     (d) second synthetic speaker (Speaker B) with distinct F0 + vocal-tract formants after enrolling Speaker A.
  2. `my_voice` mode Stage-B acceptances & lifecycle:
     - Accepts Speaker A across English-cadence, Tamil-cadence, quiet, and whispered utterances,
     - Multi-centroid cap (`<= 3`), EMA updates, 20s conversational hysteresis,
     - 3 consecutive `other_speaker` rejections -> `suggest_reset=True` (`"Not you? Tap Reset Voice"`),
     - `reset_voice()` clears centroids (`lock_status="learning"`) and cleanly re-enrolls a new voice,
     - Neural (`ECAPA-TDNN` 192-d) embedding backend path + deterministic `0B` vocal-tract fallback.
  3. `all_sounds` (and `"world_audio"` alias) mode:
     - Accepts Speaker A, Speaker B, 2.5 kHz bird call, and environmental audio,
     - Rejects dead digital silence (`< -52 dBFS`),
     - Enforces `4.0s` anti-flood cooldown on repetitive ambient/animal loops while letting human speech pass immediately.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

SYS_ROOT = Path(__file__).resolve().parents[2]
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))

from system.sense_hear_speak import write_wav_pcm16_0b
from system.speaker_voice_lock import (
    HEAR_MODE_ALL_SOUNDS,
    HEAR_MODE_MY_VOICE,
    RESET_VOICE_HINT,
    SpeakerVoiceLockManager,
    analyze_foreground_speech_gate_0b,
    evaluate_hear_mode_gate,
    extract_vocal_tract_embedding_0b,
    normalize_hear_mode_0b,
)


def _biquad_resonator_filter(x: np.ndarray, sr: int, f_hz: float, bw_hz: float) -> np.ndarray:
    """Apply a 2nd-order Klatt vocal-tract formant resonator (`f_hz`, `bw_hz`) in pure NumPy."""
    r = math.exp(-math.pi * bw_hz / float(sr))
    theta = 2.0 * math.pi * f_hz / float(sr)
    a1 = 2.0 * r * math.cos(theta)
    a2 = -(r * r)
    b0 = 1.0 - a1 - a2
    y = np.zeros_like(x, dtype=np.float64)
    y1 = 0.0
    y2 = 0.0
    for i in range(x.size):
        yi = b0 * float(x[i]) + a1 * y1 + a2 * y2
        y[i] = yi
        y2 = y1
        y1 = yi
    return y.astype(np.float32)


def _synth_klatt_utterance(
    *,
    sr: int = 16000,
    duration_sec: float = 1.8,
    f0_hz: float = 128.0,
    vtl_scale: float = 0.88,
    syllable_rate_hz: float = 3.6,
    vowel_sequence: tuple[tuple[float, float, float], ...] = (
        (520.0, 1480.0, 2480.0),
        (380.0, 1950.0, 2620.0),
        (640.0, 1180.0, 2440.0),
        (460.0, 1680.0, 2540.0),
    ),
    whisper: bool = False,
    target_dbfs: float = -18.0,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize realistic source-filter speech (English/Tamil cadences or aspirated whisper)."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    if whisper:
        # Unvoiced aspirated glottal turbulence shaped by the speaker's exact vocal tract!
        source = rng.standard_normal(n).astype(np.float64)
        # Gentle high-pass characteristic of glottal aspiration
        source[1:] = source[1:] - 0.65 * source[:-1]
    else:
        # Natural intonation contour around speaker baseline F0 + rich glottal harmonics (1..26)
        f0_contour = f0_hz * (1.0 + 0.07 * np.sin(2.0 * math.pi * 1.4 * t) + 0.03 * np.cos(2.0 * math.pi * 2.9 * t))
        phase = 2.0 * math.pi * np.cumsum(f0_contour) / float(sr)
        source = np.zeros(n, dtype=np.float64)
        max_h = min(28, int((sr * 0.46) // max(f0_hz, 60.0)))
        for h in range(1, max_h + 1):
            # Glottal roll-off + lip radiation (~ -6 dB/octave net prior to vocal-tract resonances)
            amp = 1.0 / (float(h) ** 0.85)
            source += amp * np.sin(h * phase + 0.15 * h)

    # Pass syllable chunks through speaker-scaled vocal-tract formant cascade (F1, F2, F3, F4)
    n_syl = max(2, int(round(duration_sec * syllable_rate_hz)))
    seg_len = n // n_syl
    voiced_out = np.zeros(n, dtype=np.float32)
    f4_fixed = min(sr * 0.44, 3450.0 * vtl_scale)

    for s_idx in range(n_syl):
        i0 = s_idx * seg_len
        i1 = n if s_idx == (n_syl - 1) else (s_idx + 1) * seg_len
        chunk = source[i0:i1].astype(np.float32)
        base_f1, base_f2, base_f3 = vowel_sequence[s_idx % len(vowel_sequence)]
        f1 = base_f1 * vtl_scale
        f2 = base_f2 * vtl_scale
        f3 = base_f3 * vtl_scale

        # Parallel + cascade Klatt formant synthesis preserves spectral balance across F1..F4
        r1 = _biquad_resonator_filter(chunk, sr, f1, 75.0)
        r2 = _biquad_resonator_filter(chunk, sr, f2, 110.0)
        r3 = _biquad_resonator_filter(chunk, sr, f3, 150.0)
        r4 = _biquad_resonator_filter(chunk, sr, f4_fixed, 210.0)
        seg_y = 1.00 * r1 + 0.85 * r2 + 0.65 * r3 + 0.40 * r4

        # Natural syllable amplitude envelope (onset + vowel nucleus + brief inter-syllable dip)
        local_t = np.linspace(0.0, 1.0, i1 - i0, endpoint=False)
        syl_env = np.sin(math.pi * np.clip(local_t / 0.86, 0.0, 1.0)) ** 0.65
        syl_env = 0.12 + 0.88 * syl_env
        voiced_out[i0:i1] = (seg_y * syl_env).astype(np.float32)

    cur_rms = float(np.sqrt(np.mean(voiced_out * voiced_out) + 1e-16))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    scaled = voiced_out * (target_rms / cur_rms)
    return np.clip(scaled, -0.98, 0.98).astype(np.float32)


def _synth_pure_tone(sr: int = 16000, freq_hz: float = 440.0, duration_sec: float = 1.4) -> np.ndarray:
    t = np.arange(int(sr * duration_sec), dtype=np.float64) / float(sr)
    return (0.25 * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def _synth_broadband_clicks(sr: int = 16000, duration_sec: float = 1.2) -> np.ndarray:
    rng = np.random.default_rng(7)
    sig = np.zeros(int(sr * duration_sec), dtype=np.float32)
    for onset_sec in (0.12, 0.41, 0.77, 1.02):
        idx = int(onset_sec * sr)
        burst_len = int(0.008 * sr)
        decay = np.exp(-np.linspace(0.0, 6.0, burst_len)).astype(np.float32)
        sig[idx : idx + burst_len] = 0.75 * rng.standard_normal(burst_len).astype(np.float32) * decay
    return sig


def _synth_steady_fan_noise(sr: int = 16000, duration_sec: float = 1.5) -> np.ndarray:
    rng = np.random.default_rng(19)
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    white = rng.standard_normal(n)
    # Pink-ish low-passed blower rumble + subtle 120 Hz motor hum
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    pink_shape = 1.0 / np.sqrt(np.maximum(freqs, 40.0) / 40.0)
    fan = np.fft.irfft(spec * pink_shape, n=n)
    fan = fan / max(float(np.std(fan)), 1e-8) * 0.035
    hum = 0.012 * np.sin(2.0 * math.pi * 120.0 * t)
    return (fan + hum).astype(np.float32)


def _synth_bird_chirp_2500hz(sr: int = 16000, duration_sec: float = 1.4) -> np.ndarray:
    n = int(sr * duration_sec)
    sig = np.zeros(n, dtype=np.float32)
    for start_s in (0.10, 0.42, 0.74, 1.06):
        c_len = int(0.16 * sr)
        i0 = int(start_s * sr)
        t = np.arange(c_len, dtype=np.float64) / float(sr)
        # Rapid avian FM sweep 2250 Hz -> 2850 Hz (centered at ~2.5 kHz)
        k = (2850.0 - 2250.0) / 0.16
        phase = 2.0 * math.pi * (2250.0 * t + 0.5 * k * t * t)
        env = np.sin(math.pi * np.linspace(0.0, 1.0, c_len)) ** 1.2
        chirp = 0.30 * env * (np.sin(phase) + 0.25 * np.sin(2.0 * phase))
        sig[i0 : i0 + c_len] = chirp.astype(np.float32)
    return sig


def _synth_environmental_rain_and_chime(sr: int = 16000, duration_sec: float = 1.4) -> np.ndarray:
    rng = np.random.default_rng(101)
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    rain = 0.04 * rng.standard_normal(n)
    chime = 0.12 * np.exp(-2.2 * t) * (np.sin(2.0 * math.pi * 523.25 * t) + 0.6 * np.sin(2.0 * math.pi * 783.99 * t))
    return (rain + chime).astype(np.float32)


class TestSpeakerVoiceLock(unittest.TestCase):
    def test_mode_normalization_and_stage_a_sub_5ms_budget(self) -> None:
        self.assertEqual(normalize_hear_mode_0b(None), HEAR_MODE_MY_VOICE)
        self.assertEqual(normalize_hear_mode_0b("my_voice"), HEAR_MODE_MY_VOICE)
        self.assertEqual(normalize_hear_mode_0b("all_sounds"), HEAR_MODE_ALL_SOUNDS)
        self.assertEqual(normalize_hear_mode_0b("world_audio"), HEAR_MODE_ALL_SOUNDS)

        sp_a = _synth_klatt_utterance(f0_hz=128.0, vtl_scale=0.88, duration_sec=1.6)
        # Warm-up call, then verify Stage A latency < 5.0 ms (generous 15 ms ceiling for shared CI load)
        _ = analyze_foreground_speech_gate_0b(sp_a, 16000)
        mgr = SpeakerVoiceLockManager()
        res = mgr.evaluate(sp_a, 16000, mode="my_voice", session_key="perf_check")
        self.assertTrue(res.accepted)
        self.assertLess(res.stage_a_ms, 15.0)

    def test_my_voice_rejects_tones_clicks_fans_chirps_and_second_speaker(self) -> None:
        sr = 16000
        mgr = SpeakerVoiceLockManager()

        # Enroll Speaker A (adult baritone/tenor: F0=126 Hz, VTL scale=0.86)
        speaker_a_enroll = _synth_klatt_utterance(
            sr=sr,
            duration_sec=1.8,
            f0_hz=126.0,
            vtl_scale=0.86,
            syllable_rate_hz=3.5,
            seed=11,
        )
        enroll_res = mgr.evaluate(speaker_a_enroll, sr, mode="my_voice", session_key="santhosh", now_ts=100.0)
        self.assertTrue(enroll_res.accepted)
        self.assertEqual(enroll_res["lock_status"], "locked")
        self.assertEqual(enroll_res.centroid_count, 1)

        # (a) Reject 440 Hz pure sine tone (and 200 Hz in-band sine tone!)
        tone_440 = _synth_pure_tone(sr=sr, freq_hz=440.0, duration_sec=1.4)
        res_tone = mgr.evaluate(tone_440, sr, mode="my_voice", session_key="santhosh", now_ts=102.0)
        self.assertFalse(res_tone.accepted)
        self.assertEqual(res_tone.reject_reason, "narrowband_tone")

        tone_200 = _synth_pure_tone(sr=sr, freq_hz=200.0, duration_sec=1.4)
        res_tone_200 = mgr.evaluate(tone_200, sr, mode="my_voice", session_key="santhosh", now_ts=103.0)
        self.assertFalse(res_tone_200.accepted)
        self.assertEqual(res_tone_200.reject_reason, "narrowband_tone")

        # (b) Reject broadband clicks AND steady fan/hum noise
        clicks = _synth_broadband_clicks(sr=sr, duration_sec=1.2)
        res_clicks = mgr.evaluate(clicks, sr, mode="my_voice", session_key="santhosh", now_ts=104.0)
        self.assertFalse(res_clicks.accepted)
        self.assertIn(res_clicks.reject_reason, {"impulse_click", "non_speech_noise"})

        fan_noise = _synth_steady_fan_noise(sr=sr, duration_sec=1.5)
        res_fan = mgr.evaluate(fan_noise, sr, mode="my_voice", session_key="santhosh", now_ts=105.0)
        self.assertFalse(res_fan.accepted)
        self.assertEqual(res_fan.reject_reason, "non_speech_noise")

        # (c) Reject 2.5 kHz bird chirp in my_voice mode
        bird_2500 = _synth_bird_chirp_2500hz(sr=sr, duration_sec=1.4)
        res_bird = mgr.evaluate(bird_2500, sr, mode="my_voice", session_key="santhosh", now_ts=106.0)
        self.assertFalse(res_bird.accepted)
        self.assertEqual(res_bird.reject_reason, "animal_or_high_freq")

        # (d) Reject Speaker B (different fundamental F0=228 Hz & shorter vocal tract VTL=1.22)
        speaker_b = _synth_klatt_utterance(
            sr=sr,
            duration_sec=1.8,
            f0_hz=228.0,
            vtl_scale=1.22,
            syllable_rate_hz=4.2,
            vowel_sequence=(
                (550.0, 1550.0, 2520.0),
                (410.0, 1880.0, 2600.0),
                (610.0, 1250.0, 2460.0),
            ),
            seed=99,
        )
        res_spk_b = mgr.evaluate(speaker_b, sr, mode="my_voice", session_key="santhosh", now_ts=108.0)
        self.assertFalse(res_spk_b.accepted)
        self.assertTrue(res_spk_b.is_human_speech)
        self.assertEqual(res_spk_b.reject_reason, "other_speaker")
        self.assertIsNotNone(res_spk_b.speaker_similarity)
        assert res_spk_b.speaker_similarity is not None
        assert res_spk_b.speaker_threshold is not None
        self.assertLess(res_spk_b.speaker_similarity, res_spk_b.speaker_threshold)

    def test_my_voice_accepts_english_tamil_whisper_and_supports_reset_and_safety_hint(self) -> None:
        sr = 16000
        mgr = SpeakerVoiceLockManager()

        # Turn 1: Enroll Speaker A speaking English-cadence sentence (WAV PCM bytes input test too!)
        spk_a_english = _synth_klatt_utterance(
            sr=sr,
            duration_sec=1.9,
            f0_hz=130.0,
            vtl_scale=0.87,
            syllable_rate_hz=3.4,
            vowel_sequence=(
                (530.0, 1490.0, 2490.0),
                (390.0, 1980.0, 2630.0),
                (650.0, 1150.0, 2420.0),
                (470.0, 1650.0, 2530.0),
            ),
            seed=21,
        )
        wav_a_en = write_wav_pcm16_0b(spk_a_english, sample_rate=sr)
        r_en = mgr.evaluate(wav_a_en, sr, mode="my_voice", session_key="cmp_owner", now_ts=200.0)
        self.assertTrue(r_en.accepted)
        self.assertEqual(r_en.lock_status, "locked")

        # Turn 2: Speaker A switches to rapid Tamil-cadence (5.8 syl/s, distinct vowel order, same vocal tract!)
        spk_a_tamil = _synth_klatt_utterance(
            sr=sr,
            duration_sec=1.9,
            f0_hz=136.0,
            vtl_scale=0.87,
            syllable_rate_hz=5.8,
            vowel_sequence=(
                (680.0, 1320.0, 2460.0),
                (340.0, 2080.0, 2660.0),
                (370.0, 980.0, 2440.0),
                (490.0, 1790.0, 2560.0),
                (660.0, 1360.0, 2480.0),
            ),
            seed=22,
        )
        r_ta = mgr.evaluate(spk_a_tamil, sr, mode="my_voice", session_key="cmp_owner", now_ts=206.0)
        self.assertTrue(r_ta.accepted)
        self.assertEqual(r_ta.reject_reason, "")
        assert r_ta.speaker_similarity is not None
        self.assertGreaterEqual(r_ta.speaker_similarity, 0.70)

        # Turn 3: Speaker A whispers quietly (-32 dBFS, aspirated noise through same vocal tract)
        spk_a_whisper = _synth_klatt_utterance(
            sr=sr,
            duration_sec=1.6,
            f0_hz=130.0,
            vtl_scale=0.87,
            syllable_rate_hz=3.8,
            whisper=True,
            target_dbfs=-32.0,
            seed=23,
        )
        r_wh = mgr.evaluate(spk_a_whisper, sr, mode="my_voice", session_key="cmp_owner", now_ts=212.0)
        self.assertTrue(r_wh.accepted)
        self.assertTrue(r_wh.is_whisper)
        self.assertLessEqual(r_wh.centroid_count, 3)

        # Verify 3 consecutive `other_speaker` rejections trigger `suggest_reset=True`
        spk_b = _synth_klatt_utterance(sr=sr, duration_sec=1.7, f0_hz=232.0, vtl_scale=1.23, seed=55)
        r_b1 = mgr.evaluate(spk_b, sr, mode="my_voice", session_key="cmp_owner", now_ts=240.0)
        r_b2 = mgr.evaluate(spk_b, sr, mode="my_voice", session_key="cmp_owner", now_ts=242.0)
        r_b3 = mgr.evaluate(spk_b, sr, mode="my_voice", session_key="cmp_owner", now_ts=244.0)
        self.assertFalse(r_b1.suggest_reset)
        self.assertFalse(r_b2.suggest_reset)
        self.assertTrue(r_b3.suggest_reset)
        self.assertEqual(r_b3.consecutive_rejects, 3)
        self.assertEqual(r_b3.reset_hint, RESET_VOICE_HINT)

        # `reset_voice()` clears centroids -> `learning` -> cleanly enrolls Speaker B as the new owner!
        rst = mgr.reset_voice("cmp_owner")
        self.assertEqual(rst["lock_status"], "learning")
        self.assertEqual(rst["centroid_count"], 0)

        r_b_new = mgr.evaluate(spk_b, sr, mode="my_voice", session_key="cmp_owner", now_ts=250.0)
        self.assertTrue(r_b_new.accepted)
        self.assertEqual(r_b_new.lock_status, "locked")
        self.assertFalse(r_b_new.suggest_reset)

        # Now former Speaker A is rejected against newly enrolled Speaker B!
        r_a_after_reset = mgr.evaluate(spk_a_english, sr, mode="my_voice", session_key="cmp_owner", now_ts=280.0)
        self.assertFalse(r_a_after_reset.accepted)
        self.assertEqual(r_a_after_reset.reject_reason, "other_speaker")

    def test_neural_embedding_hook_prefers_neural_cosine_similarity(self) -> None:
        sr = 16000
        # Deterministic mock 192-d ECAPA-TDNN extractor keyed by signal F0 so we verify Stage-B neural path
        def _mock_ecapa(pcm_16k: np.ndarray, sample_rate: int) -> np.ndarray:
            vt = extract_vocal_tract_embedding_0b(pcm_16k, sample_rate)
            vec = np.zeros(192, dtype=np.float32)
            if vt["f0_hz"] < 175.0:
                vec[0] = 1.0
                vec[1] = 0.15
            else:
                vec[0] = -0.20
                vec[2] = 1.0
            return vec / float(np.linalg.norm(vec))

        mgr = SpeakerVoiceLockManager(neural_embed_fn=_mock_ecapa)
        spk_a = _synth_klatt_utterance(sr=sr, duration_sec=1.6, f0_hz=125.0, vtl_scale=0.90, seed=3)
        spk_b = _synth_klatt_utterance(sr=sr, duration_sec=1.6, f0_hz=220.0, vtl_scale=1.18, seed=4)

        r1 = mgr.evaluate(spk_a, sr, mode="my_voice", session_key="neural_sess", now_ts=10.0)
        self.assertTrue(r1.accepted)
        self.assertEqual(r1.embedding_backend, "custom-neural")

        r2 = mgr.evaluate(spk_b, sr, mode="my_voice", session_key="neural_sess", now_ts=15.0)
        self.assertFalse(r2.accepted)
        self.assertEqual(r2.reject_reason, "other_speaker")
        self.assertEqual(r2.embedding_backend, "custom-neural")

    def test_all_sounds_accepts_speakers_birds_and_environment_while_blocking_silence_and_flood(self) -> None:
        sr = 16000
        mgr = SpeakerVoiceLockManager()

        spk_a = _synth_klatt_utterance(sr=sr, duration_sec=1.5, f0_hz=128.0, vtl_scale=0.88, seed=31)
        spk_b = _synth_klatt_utterance(sr=sr, duration_sec=1.5, f0_hz=225.0, vtl_scale=1.22, seed=32)
        bird = _synth_bird_chirp_2500hz(sr=sr, duration_sec=1.4)
        env_audio = _synth_environmental_rain_and_chime(sr=sr, duration_sec=1.4)
        dead_silence = np.zeros(int(1.2 * sr), dtype=np.float32)

        # Enroll Speaker A in `my_voice` first, then switch to `all_sounds` (`world_audio` alias)
        _ = evaluate_hear_mode_gate(spk_a, sr, mode="my_voice", session_key="world_test", manager=mgr, now_ts=10.0)

        res_a = evaluate_hear_mode_gate(
            spk_a, sr, mode="all_sounds", session_key="world_test", manager=mgr, now_ts=12.0
        )
        res_b = evaluate_hear_mode_gate(
            spk_b, sr, mode="world_audio", session_key="world_test", manager=mgr, now_ts=13.0
        )
        res_bird = evaluate_hear_mode_gate(
            bird, sr, mode="all_sounds", session_key="world_test", manager=mgr, now_ts=14.0
        )
        res_env = evaluate_hear_mode_gate(
            env_audio, sr, mode="all_sounds", session_key="world_test", manager=mgr, now_ts=15.0
        )
        res_sil = evaluate_hear_mode_gate(
            dead_silence, sr, mode="all_sounds", session_key="world_test", manager=mgr, now_ts=16.0
        )

        self.assertTrue(res_a.accepted)
        self.assertTrue(res_b.accepted)
        self.assertTrue(res_bird.accepted)
        self.assertEqual(res_bird.sound_category, "animal_or_chirp")
        self.assertTrue(res_env.accepted)
        self.assertFalse(res_sil.accepted)
        self.assertEqual(res_sil.reject_reason, "silence")

        # Repetitive loop of the SAME environmental sound within 4.0s is throttled, unless human speech arrives!
        res_env_loop = evaluate_hear_mode_gate(
            env_audio, sr, mode="all_sounds", session_key="world_test", manager=mgr, now_ts=17.0
        )
        self.assertFalse(res_env_loop.accepted)
        self.assertEqual(res_env_loop.reject_reason, "ambient_cooldown")
        self.assertGreater(res_env_loop.cooldown_remaining_sec, 0.0)

        # Human speech bypasses ambient cooldown immediately even inside the 4.0s window
        res_b_during_cd = evaluate_hear_mode_gate(
            spk_b, sr, mode="all_sounds", session_key="world_test", manager=mgr, now_ts=17.5
        )
        self.assertTrue(res_b_during_cd.accepted)

        # After 4.0s elapses, the environmental/animal sound is accepted again
        res_env_after_cd = evaluate_hear_mode_gate(
            env_audio, sr, mode="all_sounds", session_key="world_test", manager=mgr, now_ts=20.0
        )
        self.assertTrue(res_env_after_cd.accepted)

    def test_short_impulse_24khz_resampling_and_ast_speech_score_integration(self) -> None:
        mgr = SpeakerVoiceLockManager()
        spk_a_16k = _synth_klatt_utterance(sr=16000, duration_sec=1.7, f0_hz=130.0, vtl_scale=0.87, seed=61)
        r_en = mgr.evaluate(spk_a_16k, 16000, mode="my_voice", session_key="sr_sess", now_ts=10.0)
        self.assertTrue(r_en.accepted)

        # Short < 0.28s dish clink / cough burst -> rejected as impulse_click
        short_burst = _synth_klatt_utterance(sr=16000, duration_sec=0.18, f0_hz=130.0, vtl_scale=0.87, seed=62)
        r_short = mgr.evaluate(short_burst, 16000, mode="my_voice", session_key="sr_sess", now_ts=12.0)
        self.assertFalse(r_short.accepted)
        self.assertEqual(r_short.reject_reason, "impulse_click")

        # 24 kHz stereo WebRTC input from same Speaker A resamples cleanly and matches enrolled 16 kHz profile
        spk_a_24k = _synth_klatt_utterance(sr=24000, duration_sec=1.7, f0_hz=132.0, vtl_scale=0.87, seed=63)
        stereo_24k = np.stack([spk_a_24k, spk_a_24k * 0.95], axis=1)
        r_24k = mgr.evaluate(stereo_24k, 24000, mode="my_voice", session_key="sr_sess", now_ts=15.0)
        self.assertTrue(r_24k.accepted)

        # Optional AST-AudioSet animal score integration blocks animal mimicry when ast_speech_score is near zero
        r_ast_block = mgr.evaluate(
            spk_a_16k,
            16000,
            mode="my_voice",
            session_key="sr_sess",
            ast_speech_score=0.03,
            ast_animal_score=0.68,
            now_ts=18.0,
        )
        self.assertFalse(r_ast_block.accepted)
        self.assertEqual(r_ast_block.reject_reason, "animal_or_high_freq")

    def test_learning_turn_accumulation_hysteresis_same_gender_and_3_centroid_cap(self) -> None:
        sr = 16000
        mgr = SpeakerVoiceLockManager()

        # Short 0.65s greeting (< 1.0s voiced) accepted in `learning` state without premature lock-out
        short_hi = _synth_klatt_utterance(sr=sr, duration_sec=0.65, f0_hz=128.0, vtl_scale=0.88, seed=71)
        r1 = mgr.evaluate(short_hi, sr, mode="my_voice", session_key="cap_sess", now_ts=50.0)
        self.assertTrue(r1.accepted)
        self.assertEqual(r1.lock_status, "learning")

        # Second short 0.70s phrase pushes cumulative voiced speech >= 1.0s -> transitions to `locked`!
        short_ok = _synth_klatt_utterance(sr=sr, duration_sec=0.70, f0_hz=130.0, vtl_scale=0.88, seed=72)
        r2 = mgr.evaluate(short_ok, sr, mode="my_voice", session_key="cap_sess", now_ts=52.0)
        self.assertTrue(r2.accepted)
        self.assertEqual(r2.lock_status, "locked")
        self.assertEqual(r2.centroid_count, 1)

        # Verify 20s conversational hysteresis relaxes threshold within 20s, and reverts after > 20s
        full_a = _synth_klatt_utterance(sr=sr, duration_sec=1.6, f0_hz=129.0, vtl_scale=0.88, seed=73)
        r_within_20s = mgr.evaluate(full_a, sr, mode="my_voice", session_key="cap_sess", now_ts=65.0)
        r_after_20s = mgr.evaluate(full_a, sr, mode="my_voice", session_key="cap_sess", now_ts=95.0)
        assert r_within_20s.speaker_threshold is not None
        assert r_after_20s.speaker_threshold is not None
        self.assertLess(r_within_20s.speaker_threshold, r_after_20s.speaker_threshold)

        # Feed whisper + second-register + multiple follow-ups -> centroid_count never exceeds 3
        wh_a = _synth_klatt_utterance(
            sr=sr, duration_sec=1.5, f0_hz=128.0, vtl_scale=0.88, whisper=True, target_dbfs=-31.0, seed=74
        )
        reg2_a = _synth_klatt_utterance(
            sr=sr, duration_sec=1.5, f0_hz=148.0, vtl_scale=0.91, syllable_rate_hz=5.5, seed=75
        )
        _ = mgr.evaluate(wh_a, sr, mode="my_voice", session_key="cap_sess", now_ts=98.0)
        _ = mgr.evaluate(reg2_a, sr, mode="my_voice", session_key="cap_sess", now_ts=100.0)
        _ = mgr.evaluate(full_a, sr, mode="my_voice", session_key="cap_sess", now_ts=102.0)
        st = mgr.get_session_status("cap_sess")
        self.assertLessEqual(st["centroid_count"], 3)
        self.assertGreaterEqual(st["centroid_count"], 2)

        # Distinct same-gender speaker (deep bass male F0=90 Hz, VTL=0.72) is still rejected!
        bass_male = _synth_klatt_utterance(sr=sr, duration_sec=1.7, f0_hz=90.0, vtl_scale=0.72, seed=88)
        r_bass = mgr.evaluate(bass_male, sr, mode="my_voice", session_key="cap_sess", now_ts=130.0)
        self.assertFalse(r_bass.accepted)
        self.assertEqual(r_bass.reject_reason, "other_speaker")

    def test_studio_commit_live_audio_job_my_voice_vs_all_sounds_and_http_voice_reset(self) -> None:
        import base64
        import json
        import tempfile
        import threading
        import time
        import urllib.request

        from system.coordinator_brain import BrainStepRequest, BrainStepResponse
        from system.web_studio_server import (
            RELAY_ALLOWED_POST_PATHS,
            CloverStudioRuntime,
            create_web_studio_server,
        )

        self.assertIn("/api/voice/reset", RELAY_ALLOWED_POST_PATHS)

        def _f32_to_pcm16_b64(arr: np.ndarray) -> str:
            i16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
            return base64.b64encode(i16.tobytes()).decode("ascii")

        def _wait_job(rt: CloverStudioRuntime, jid: str, timeout: float = 5.0) -> dict[str, object]:
            deadline = time.time() + timeout
            st = None
            while time.time() < deadline:
                st = rt.jobs.get_job_status(jid)
                if st and st["status"] in ("done", "error"):
                    return st
                time.sleep(0.02)
            self.fail(f"Job {jid} timed out: {st}")

        sr = 16000
        spk_a = _synth_klatt_utterance(sr=sr, duration_sec=1.6, f0_hz=128.0, vtl_scale=0.88, seed=101)
        spk_b = _synth_klatt_utterance(sr=sr, duration_sec=1.6, f0_hz=224.0, vtl_scale=1.22, seed=102)
        pure_tone = _synth_pure_tone(sr=sr, freq_hz=440.0, duration_sec=1.4)
        bird_call = _synth_bird_chirp_2500hz(sr=sr, duration_sec=1.4)

        with tempfile.TemporaryDirectory() as tmp_d:
            tmp_root = Path(tmp_d)
            rt = CloverStudioRuntime(
                workspace_root=tmp_root / "ws",
                state_root=tmp_root / "state",
            )
            self.assertIsInstance(rt.speaker_voice_lock, SpeakerVoiceLockManager)
            rt._local_sense_port = 9999

            sense_calls: list[tuple[str, dict[str, object]]] = []
            solve_calls: list[str] = []

            def _mock_sense(action: str, payload: dict[str, object]) -> dict[str, object]:
                sense_calls.append((action, dict(payload)))
                if action == "understand_sound_native":
                    hm = str(payload.get("hear_mode") or "my_voice")
                    if hm == "all_sounds":
                        return {
                            "ok": True,
                            "hear_mode": "all_sounds",
                            "heard_summary": "House sparrow territorial chirp sequence outdoors",
                            "sound_events": ["animal"],
                            "tone_and_emotion": "curious",
                            "needs_tools": False,
                            "direct_reply": "That sounds like a house sparrow chirping nearby.",
                        }
                    return {
                        "ok": True,
                        "hear_mode": "my_voice",
                        "heard_summary": "Hello Clover, good morning!",
                        "sound_events": ["speech"],
                        "tone_and_emotion": "warm",
                        "needs_tools": False,
                        "direct_reply": "Good morning! Speaker lock is listening only to you.",
                    }
                return {"wav_base64": "", "fallback_browser_tts": True}

            def _mock_brain(req: BrainStepRequest) -> BrainStepResponse:
                return BrainStepResponse(
                    model_id="mock-35b",
                    final_answer="Verified live voice response.",
                )

            orig_solve = rt.solve

            def _tracked_solve(goal: str, *args: object, **kwargs: object) -> dict[str, object]:
                solve_calls.append(goal)
                return orig_solve(goal, *args, **kwargs)  # type: ignore[arg-type]

            rt._invoke_sense = _mock_sense  # type: ignore[method-assign]
            rt._active_brain_fn = _mock_brain
            rt.solve = _tracked_solve  # type: ignore[method-assign]

            httpd = create_web_studio_server(rt, host="127.0.0.1", port=0, auth_gate=None)
            port = httpd.server_address[1]
            srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            srv_thread.start()
            try:
                conv_id = rt.create_new_conversation("Voice Lock E2E")["conversation_id"]
                seq0 = rt.jobs.current_seq

                # 1. Owner voice (Speaker A) in `my_voice` mode -> enrolled (`locked`), calls sense + solve!
                jid_a = rt.commit_live_audio_job(
                    conv_id,
                    pcm16_b64=_f32_to_pcm16_b64(spk_a),
                    sample_rate=sr,
                    hear_mode="my_voice",
                )
                st_a = _wait_job(rt, jid_a)
                res_a = st_a["result"]
                assert isinstance(res_a, dict)
                self.assertFalse(res_a.get("empty_utterance", False))
                self.assertEqual(res_a.get("lock_status"), "locked")
                self.assertEqual(res_a.get("hear_mode"), "my_voice")
                self.assertEqual(len(solve_calls), 1)
                us_calls = [p for act, p in sense_calls if act == "understand_sound_native"]
                self.assertEqual(len(us_calls), 1)
                self.assertEqual(us_calls[0].get("hear_mode"), "my_voice")

                evs = rt.jobs.wait_for_events(seq0, timeout=0.2)
                vl_evs = [e for e in evs if e.get("type") == "VOICE_LOCK_STATUS"]
                self.assertTrue(any(e.get("lock_status") == "locked" and e.get("accepted") is True for e in vl_evs))

                # 2. Pure 440 Hz tone in `my_voice` mode -> dropped at <5ms pre-gate BEFORE sense & solve!
                sense_cnt_before = len(sense_calls)
                solve_cnt_before = len(solve_calls)
                jid_tone = rt.commit_live_audio_job(
                    conv_id,
                    pcm16_b64=_f32_to_pcm16_b64(pure_tone),
                    sample_rate=sr,
                    hear_mode="my_voice",
                )
                st_tone = _wait_job(rt, jid_tone)
                res_tone = st_tone["result"]
                assert isinstance(res_tone, dict)
                self.assertTrue(res_tone.get("empty_utterance"))
                self.assertTrue(res_tone.get("ignored_sound"))
                self.assertEqual(res_tone["result"]["final_answer"], "")
                self.assertEqual(len(sense_calls), sense_cnt_before)
                self.assertEqual(len(solve_calls), solve_cnt_before)

                # 3. Non-owner Speaker B in `my_voice` mode -> rejected 3x -> `suggest_reset=True`!
                last_b_res: dict[str, object] = {}
                for _ in range(3):
                    jid_b = rt.commit_live_audio_job(
                        conv_id,
                        pcm16_b64=_f32_to_pcm16_b64(spk_b),
                        sample_rate=sr,
                        hear_mode="my_voice",
                    )
                    last_b_res = _wait_job(rt, jid_b)["result"]  # type: ignore[assignment]
                self.assertTrue(last_b_res.get("ignored_sound"))
                self.assertEqual(last_b_res.get("reason"), "other_speaker")
                self.assertTrue(last_b_res.get("suggest_reset"))
                self.assertEqual(len(solve_calls), solve_cnt_before)

                # 4. `POST /api/voice/reset` with `X-Clover-Token` clears lock -> `lock_status == "learning"`!
                req_rst = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/voice/reset",
                    data=json.dumps({"conversation_id": conv_id}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Clover-Token": rt.csrf_token,
                        "Origin": f"http://127.0.0.1:{port}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req_rst, timeout=5.0) as resp:
                    self.assertEqual(resp.status, 200)
                    rst_json = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(rst_json["ok"])
                self.assertEqual(rst_json["lock_status"], "learning")

                # Speaker B now enrolls cleanly as the new voice!
                jid_b_ok = rt.commit_live_audio_job(
                    conv_id,
                    pcm16_b64=_f32_to_pcm16_b64(spk_b),
                    sample_rate=sr,
                    hear_mode="my_voice",
                )
                res_b_ok = _wait_job(rt, jid_b_ok)["result"]
                assert isinstance(res_b_ok, dict)
                self.assertFalse(res_b_ok.get("empty_utterance", False))
                self.assertEqual(res_b_ok.get("lock_status"), "locked")
                self.assertEqual(len(solve_calls), solve_cnt_before + 1)

                # 5. `hear_mode="all_sounds"` accepts bird call AND pure tone, forwarding `hear_mode="all_sounds"`!
                jid_bird = rt.commit_live_audio_job(
                    conv_id,
                    pcm16_b64=_f32_to_pcm16_b64(bird_call),
                    sample_rate=sr,
                    hear_mode="all_sounds",
                )
                res_bird = _wait_job(rt, jid_bird)["result"]
                assert isinstance(res_bird, dict)
                self.assertFalse(res_bird.get("empty_utterance", False))
                self.assertEqual(res_bird.get("hear_mode"), "all_sounds")

                jid_tone_all = rt.commit_live_audio_job(
                    conv_id,
                    pcm16_b64=_f32_to_pcm16_b64(pure_tone),
                    sample_rate=sr,
                    hear_mode="all_sounds",
                )
                res_tone_all = _wait_job(rt, jid_tone_all)["result"]
                assert isinstance(res_tone_all, dict)
                self.assertFalse(res_tone_all.get("empty_utterance", False))
                all_us_modes = [p.get("hear_mode") for act, p in sense_calls if act == "understand_sound_native"]
                self.assertEqual(all_us_modes[-2:], ["all_sounds", "all_sounds"])

                # 6. Empty `pcm_bytes` + `fallback_transcript` preserves legacy unit-test behavior
                jid_fb = rt.commit_live_audio_job(
                    conv_id,
                    fallback_transcript="Text fallback utterance",
                    pcm16_b64="",
                )
                res_fb = _wait_job(rt, jid_fb)["result"]
                assert isinstance(res_fb, dict)
                self.assertFalse(res_fb.get("empty_utterance", False))
            finally:
                httpd.shutdown()
                httpd.server_close()
                rt.close()

    def test_ws_live_socket_direct_sound_hear_mode_and_pure_word_ui_wiring(self) -> None:
        import json
        import re

        from system.direct_sound_organ import DirectSoundSenseOrgan
        from system.host_provisioner import _REMOTE_SENSE_DAEMON_PY

        # 1. `host_provisioner.py` (`understand_sound_native`) extracts & forwards `hear_mode`
        self.assertIn('hear_mode = str(payload.get("hear_mode") or "my_voice")', _REMOTE_SENSE_DAEMON_PY)
        self.assertIn("hear_mode=hear_mode", _REMOTE_SENSE_DAEMON_PY)

        # 2. `DirectSoundSenseOrgan`: `hear_mode="my_voice"` skips NatureLM unless explicitly asked;
        #    `hear_mode="all_sounds"` enables NatureLM-audio-HG4 + Omni-HG4 world/animal perception!
        nlm_invocations: list[int] = []

        class _StubOmni:
            def understand_raw_audio(self, sig_16k: np.ndarray, sample_rate: int = 16000, **_kw: object) -> str:
                return json.dumps(
                    {
                        "heard_summary": "Hello Clover",
                        "tone_and_emotion": "calm",
                        "sound_events": ["speech"],
                        "language": "en",
                        "needs_workspace_or_web_tools": False,
                    }
                ) + "\nHi there!"

        class _StubNatureLM:
            def analyze_animal_audio(self, sig_16k: np.ndarray, sample_rate: int = 16000, **_kw: object) -> dict[str, object]:
                nlm_invocations.append(int(sig_16k.size))
                return {"ok": True, "converter_id": "naturelm-audio-hg4-16r", "naturelm_interpretation": "Bird chirp outdoors."}

        organ = DirectSoundSenseOrgan(
            device="cpu",
            omni_engine=_StubOmni(),
            naturelm_engine=_StubNatureLM(),
            ast_classifier=lambda _x, top_k=8: [{"label": "Bird", "score": 0.72}, {"label": "Speech", "score": 0.40}],
        )
        clip = _synth_bird_chirp_2500hz(sr=16000, duration_sec=1.4)

        out_my = organ.understand(clip, 16000, context_hint="", hear_mode="my_voice")
        self.assertEqual(out_my["hear_mode"], "my_voice")
        self.assertFalse(out_my["naturelm_triggered"])
        self.assertEqual(len(nlm_invocations), 0)

        out_all = organ.understand(clip, 16000, context_hint="", hear_mode="all_sounds")
        self.assertEqual(out_all["hear_mode"], "all_sounds")
        self.assertTrue(out_all["naturelm_triggered"])
        self.assertEqual(len(nlm_invocations), 1)

        # 3. `ws_live_socket.py` forwards `hear_mode` from `live_audio_commit`
        ws_src = (SYS_ROOT / "system" / "ws_live_socket.py").read_text(encoding="utf-8")
        self.assertIn('hear_mode = str(cmd.get("hear_mode", "my_voice") or "my_voice")', ws_src)
        self.assertIn("hear_mode=hear_mode", ws_src)

        # 4. `web_studio_ui.html` pure-word UI (ZERO icons/emojis in `#live-hear-bar`), mic DSP constraints & mobile CSS
        ui_html = (SYS_ROOT / "system" / "web_studio_ui.html").read_text(encoding="utf-8")
        m_bar = re.search(
            r'<div id="live-hear-bar"[\s\S]*?id="btn-live-reset-voice"[^>]*>Reset Voice</button>\s*</div>',
            ui_html,
        )
        self.assertIsNotNone(m_bar)
        hear_bar_html = m_bar.group(0)
        self.assertNotIn("<svg", hear_bar_html.lower())
        # Verify strictly ASCII pure words inside `#live-hear-bar` (zero emojis or symbol glyphs)
        self.assertTrue(all(ord(ch) < 128 for ch in hear_bar_html))
        for label in ("My Voice", "All Sounds", "Learning Voice", "Reset Voice"):
            self.assertIn(label, hear_bar_html)
        for status_lbl in ("Voice Locked", "World & Animals", "Not you? Tap Reset Voice"):
            self.assertIn(status_lbl, ui_html)
        self.assertIn("localStorage.getItem('clover_hear_mode') || 'my_voice'", ui_html)
        self.assertIn("applyHearModeMicConstraints", ui_html)
        self.assertIn("noiseSuppression: false, autoGainControl: false, voiceIsolation: false", ui_html)
        self.assertIn("noiseSuppression: true, autoGainControl: true, voiceIsolation: true", ui_html)
        self.assertIn("hear_mode: currentHearMode", ui_html)
        self.assertIn("'/api/voice/reset'", ui_html)
        self.assertIn("VOICE_LOCK_STATUS", ui_html)
        self.assertIn("min-height: 40px", ui_html)


if __name__ == "__main__":
    unittest.main()
