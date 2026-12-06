"""Tests for Zero-ASR Native Direct Sound Understanding (`convert_omni_audio_hg4.py` & `direct_sound_organ.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

MEDIA_DIR = Path(__file__).resolve().parents[2] / "src" / "models" / "media"
if str(MEDIA_DIR) not in sys.path:
    sys.path.insert(0, str(MEDIA_DIR))

import convert_omni_audio_hg4 as omni_mod  # noqa: E402
from system.direct_sound_organ import (  # noqa: E402
    DirectSoundSenseOrgan,
    build_coordinator_sound_perception_prompt_0b,
    parse_omni_sound_response_0b,
)
import system.multilingual_indic_voice as miv_mod  # noqa: E402


def _make_harmonic_wave(freq_hz: float = 240.0, sr: int = 16000, dur_sec: float = 0.8) -> np.ndarray:
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    env = np.hanning(t.size).astype(np.float32)
    sig = (0.45 * np.sin(2.0 * np.pi * freq_hz * t) + 0.15 * np.sin(4.0 * np.pi * freq_hz * t)) * env
    return sig.astype(np.float32)


def test_should_pack_omni_thinker_keeps_audio_tower_bf16_and_packs_only_llm_linears() -> None:
    # 1. Audio tower (`AuT`), conv1d, audio projector, vision, embed, lm_head, norms, talker -> NEVER packed!
    assert omni_mod.should_pack_omni_thinker_linear("thinker.audio_tower.conv1.weight", (1280, 128, 3)) is False
    assert omni_mod.should_pack_omni_thinker_linear("thinker.audio_tower.layers.0.fc1.weight", (5120, 1280)) is False
    assert (
        omni_mod.should_pack_omni_thinker_linear("thinker.audio_tower.layers.15.self_attn.q_proj.weight", (1280, 1280))
        is False
    )
    assert omni_mod.should_pack_omni_thinker_linear("thinker.audio_tower.proj.weight", (2048, 1280)) is False
    assert omni_mod.should_pack_omni_thinker_linear("audio_projector.linear.weight", (2048, 1280)) is False
    assert omni_mod.should_pack_omni_thinker_linear("thinker.visual.blocks.0.mlp.gate_proj.weight", (3420, 1280)) is False
    assert omni_mod.should_pack_omni_thinker_linear("thinker.model.embed_tokens.weight", (151936, 2048)) is False
    assert omni_mod.should_pack_omni_thinker_linear("thinker.lm_head.weight", (151936, 2048)) is False
    assert (
        omni_mod.should_pack_omni_thinker_linear("thinker.model.layers.0.input_layernorm.weight", (2048,))
        is False
    )
    assert omni_mod.should_pack_omni_thinker_linear("talker.model.layers.0.mlp.gate_proj.weight", (4864, 896)) is False
    assert omni_mod.normalize_thinker_tensor_key("talker.codec_head.weight") is None
    assert omni_mod.normalize_thinker_tensor_key("token2wav.bigvgan.weight") is None

    # 2. Heavy Thinker LLM self_attn & mlp 2D Linear matrices (>=256x256, r%16==0, k%128==0) -> PACKED!
    assert (
        omni_mod.should_pack_omni_thinker_linear("thinker.model.layers.0.self_attn.q_proj.weight", (2048, 2048))
        is True
    )
    assert (
        omni_mod.should_pack_omni_thinker_linear("thinker.model.layers.0.self_attn.k_proj.weight", (256, 2048))
        is True
    )
    assert (
        omni_mod.should_pack_omni_thinker_linear("thinker.model.layers.35.mlp.gate_proj.weight", (11008, 2048))
        is True
    )
    assert (
        omni_mod.should_pack_omni_thinker_linear("thinker.model.layers.35.mlp.down_proj.weight", (2048, 11008))
        is True
    )

    # 3. Undersized or unaligned shapes -> skipped safely
    assert omni_mod.should_pack_omni_thinker_linear("thinker.model.layers.0.self_attn.k_proj.weight", (128, 2048)) is False
    assert omni_mod.should_pack_omni_thinker_linear("thinker.model.layers.0.mlp.gate_proj.weight", (260, 2048)) is False
    assert omni_mod.should_pack_omni_thinker_linear("thinker.model.layers.0.mlp.gate_proj.weight", (256, 300)) is False

    # 4. Path resolver handles transformers 5.26 (`model.language_model.layers.*`) and 4.x (`model.layers.*`)
    class _InnerV5:
        audio_tower = object()
        visual = object()
        language_model = object()

    class _ThinkerV5:
        model = _InnerV5()

    assert (
        omni_mod._resolve_thinker_target_path(_ThinkerV5(), "model.layers.3.self_attn.q_proj")
        == "model.language_model.layers.3.self_attn.q_proj"
    )
    assert (
        omni_mod._resolve_thinker_target_path(_ThinkerV5(), "audio_tower.proj.weight")
        == "model.audio_tower.proj.weight"
    )


def test_parse_omni_sound_response_json_tamil_non_speech_and_lexicon_snapping() -> None:
    # 1. Structured JSON header + English reply + "Santos" -> "Santhosh" & "Kolatur" -> "Kolathur"
    raw_json = (
        '{"heard_summary": "Santos asked from Kolatur to inspect the failing pytest suite while sighing", '
        '"tone_and_emotion": "sighing", "sound_events": ["speech", "sigh"], '
        '"language": "en", "needs_workspace_or_web_tools": true}\n'
        "I hear that sigh, Santos—let me check the pytest failure in your workspace right away."
    )
    p1 = parse_omni_sound_response_0b(raw_json)
    assert p1["parsed_json"] is True
    assert "Santhosh" in p1["heard_summary"] and "Santos" not in p1["heard_summary"]
    assert "Kolathur" in p1["heard_summary"]
    assert "Santhosh" in p1["direct_reply"] and "Santos" not in p1["direct_reply"]
    assert p1["tone_and_emotion"] == "sighing"
    assert p1["sound_events"] == ["speech", "sigh"]
    assert p1["language"] == "en"
    assert p1["needs_tools"] is True

    # 2. Tamil (`தமிழ்`) & Tanglish inside code-fenced JSON
    raw_tamil = (
        "```json\n"
        '{"heard_summary": "வணக்கம் Clover, சந்தோஷ் சிரித்துக்கொண்டே நலம் விசாரித்தார்", '
        '"tone_and_emotion": "laughing", "sound_events": ["speech", "laugh"], '
        '"language": "ta", "needs_workspace_or_web_tools": false}\n'
        "```\n"
        "வணக்கம் சந்தோஷ்! உங்க சிரிப்பு கேட்க ரொம்ப சந்தோஷமா இருக்கு, இன்னைக்கு எப்படி போகுது?"
    )
    p2 = parse_omni_sound_response_0b(raw_tamil)
    assert p2["parsed_json"] is True
    assert p2["language"] == "ta"
    assert p2["tone_and_emotion"] == "laughing"
    assert "laughter" in p2["sound_events"] and "speech" in p2["sound_events"]
    assert "வணக்கம் சந்தோஷ்!" in p2["direct_reply"]
    assert p2["needs_tools"] is False

    # 3. Non-speech vocalization (pure sigh + laughter, zero words)
    raw_non_speech = (
        '{"heard_summary": "Soft relieved sigh followed by a brief chuckle", '
        '"tone_and_emotion": "sighing", "sound_events": ["exhale", "chuckle"], '
        '"language": "non_speech", "needs_workspace_or_web_tools": false}\n'
        "Sounds like that weight finally came off your shoulders!"
    )
    p3 = parse_omni_sound_response_0b(raw_non_speech)
    assert p3["language"] == "non_speech"
    assert p3["sound_events"] == ["sigh", "laughter"]
    assert p3["tone_and_emotion"] == "sighing"

    # 4. Graceful plain-text fallback when model answers without JSON
    raw_plain = "Haha hey Santos, வணக்கம்! I can hear you clearly in Chenai."
    p4 = parse_omni_sound_response_0b(raw_plain)
    assert p4["parsed_json"] is False
    assert "Santhosh" in p4["direct_reply"] and "Chennai" in p4["direct_reply"]
    assert p4["language"] == "mixed"
    assert p4["tone_and_emotion"] == "laughing"
    assert "laughter" in p4["sound_events"]
    assert p4["needs_tools"] is False
    assert p4["heard_summary"] != ""

    # 5. Leading <think>...</think> block before JSON header is stripped cleanly
    raw_think = (
        "<think>Listening to tone and Tamil prosody...</think>\n"
        '{"heard_summary": "Santhosh asked politely in Tanglish to search docs", '
        '"tone_and_emotion": "curious", "sound_events": ["speech"], '
        '"language": "mixed", "needs_workspace_or_web_tools": true}\n'
        "நிச்சயமா Santhosh, உடனே தேடி சொல்றேன்!"
    )
    p5 = parse_omni_sound_response_0b(raw_think)
    assert p5["parsed_json"] is True
    assert p5["needs_tools"] is True
    assert p5["language"] == "mixed"
    assert p5["direct_reply"].startswith("நிச்சயமா Santhosh")


def test_build_coordinator_sound_perception_prompt_with_and_without_naturelm_fusion() -> None:
    # 1. Human speech + sigh + tool need WITHOUT bioacoustic animal event
    human_pkt = {
        "heard_summary": "Santhosh whispered a request to check GPU memory usage after sighing",
        "direct_reply": "Let me inspect GPU memory for you right away, Santhosh.",
        "tone_and_emotion": "whispering",
        "sound_events": ["speech", "sigh"],
        "language": "en",
        "needs_tools": True,
        "acoustics": {
            "f0_hz": 132.4,
            "hnr_db": 9.8,
            "rms_db": -28.5,
            "spectral_centroid_hz": 1150.0,
            "calls_per_sec": 1.1,
            "arousal": "low_calm",
        },
    }
    env_human = build_coordinator_sound_perception_prompt_0b(human_pkt)
    assert "[Direct Sound Perception Envelope — Zero-ASR Native Audio]" in env_human
    assert "tone_and_emotion=whispering" in env_human
    assert "sound_events=speech, sigh" in env_human
    assert "needs_tools=True" in env_human
    assert "F0=132.4 Hz" in env_human
    assert "NatureLM-audio-HG4" not in env_human

    # 2. Animal vocalization WITH AST-AudioSet + NatureLM-audio-HG4 fusion
    animal_pkt = {
        "heard_summary": "Santhosh asked in Tamil what the bird outside is doing while a crow cawed",
        "tone_and_emotion": "curious",
        "sound_events": ["speech", "animal"],
        "language": "ta",
        "needs_tools": False,
    }
    bio_pkt = {
        "detected": True,
        "taxon": "Corvus (Crow)",
        "taxon_confidence": 0.84,
        "call_type": "caw / territorial-social call",
        "context_hint": "social recruitment, foraging alert, or mobbing signal",
        "naturelm_interpretation": "House crow (Corvus splendens) emitting rapid territorial alert caws.",
        "acoustics": {
            "f0_hz": 890.0,
            "hnr_db": 4.2,
            "rms_db": -16.0,
            "spectral_centroid_hz": 2450.0,
            "calls_per_sec": 2.8,
            "arousal": "high",
        },
    }
    env_bio = build_coordinator_sound_perception_prompt_0b(animal_pkt, bio_pkt)
    assert "Corvus (Crow)" in env_bio
    assert "conf=0.84" in env_bio
    assert "House crow (Corvus splendens) emitting rapid territorial alert caws." in env_bio
    assert "never fabricate literal quoted human sentences" in env_bio


def test_omni_engine_and_direct_sound_sense_organ_zero_asr_and_naturelm_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Poison legacy Whisper/ASR class to prove ZERO ASR pre-transcription ever runs!
    def _forbidden_asr(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("ASR transcription must NEVER be invoked in DirectSoundSenseOrgan!")

    monkeypatch.setattr(miv_mod, "GpuMultilingualIndicEar", _forbidden_asr)

    captured_proc_calls: list[dict[str, Any]] = []

    class _MockOmniProcessor:
        def apply_chat_template(self, messages: list[dict[str, Any]], add_generation_prompt: bool = True, tokenize: bool = False) -> str:
            assert tokenize is False and add_generation_prompt is True
            assert messages[1]["content"][0]["type"] == "audio"
            return f"<|audio_bos|><|AUDIO|><|audio_eos|>{messages[1]['content'][1]['text']}"

        def __call__(
            self,
            text: list[str],
            audio: list[np.ndarray],
            sampling_rate: int = 16000,
            return_tensors: str = "pt",
            padding: bool = True,
        ) -> dict[str, Any]:
            captured_proc_calls.append(
                {
                    "text": text[0],
                    "audio_dtype": audio[0].dtype,
                    "audio_shape": audio[0].shape,
                    "sampling_rate": sampling_rate,
                    "return_tensors": return_tensors,
                }
            )
            return {"input_ids": np.array([[10, 11, 12]], dtype=np.int64)}

        def batch_decode(self, gen_ids: np.ndarray, skip_special_tokens: bool = True, clean_up_tokenization_spaces: bool = False) -> list[str]:
            assert gen_ids.shape == (1, 2)
            return [
                '{"heard_summary": "Santos chuckled and greeted Clover", '
                '"tone_and_emotion": "laughing", "sound_events": ["speech", "laughter"], '
                '"language": "en", "needs_workspace_or_web_tools": false}\n'
                "Hey Santos, great to hear you!"
            ]

    class _MockOmniModel:
        def generate(self, **kwargs: Any) -> np.ndarray:
            assert "input_ids" in kwargs
            return np.array([[10, 11, 12, 99, 100]], dtype=np.int64)

    omni_eng = omni_mod.OmniDirectSoundHG4Engine(
        repo_id="Qwen/Qwen2.5-Omni-3B",
        processor=_MockOmniProcessor(),
        model=_MockOmniModel(),
    )

    nlm_calls: list[int] = []

    class _MockNatureLM:
        def analyze_animal_audio(self, pcm: np.ndarray, sample_rate: int = 16000, **_kw: Any) -> dict[str, Any]:
            nlm_calls.append(int(pcm.size))
            return {
                "ok": True,
                "converter_id": "naturelm-audio-hg4-16r",
                "naturelm_interpretation": "Domestic dog (Canis familiaris) playful contact bark.",
            }

    # 1. Human speech at 48 kHz stereo -> resampled to 16 kHz mono, ZERO ASR, NatureLM NOT called when AST < 0.20
    wav_48k_mono = _make_harmonic_wave(freq_hz=210.0, sr=48000, dur_sec=0.6)
    wav_48k_stereo = np.stack([wav_48k_mono, wav_48k_mono * 0.8], axis=-1)

    organ_human = DirectSoundSenseOrgan(
        device="cuda:1",
        omni_engine=omni_eng,
        naturelm_engine=_MockNatureLM(),
        ast_classifier=lambda _inp, top_k=8: [{"label": "Speech", "score": 0.94}, {"label": "Dog", "score": 0.08}],
    )
    res_human = organ_human.understand_raw_audio(wav_48k_stereo, sample_rate=48000, context_hint="Live voice mic")

    assert res_human["ok"] is True
    assert res_human["zero_asr"] is True
    assert len(captured_proc_calls) == 1
    assert captured_proc_calls[0]["sampling_rate"] == 16000
    assert captured_proc_calls[0]["audio_dtype"] == np.float32
    assert captured_proc_calls[0]["audio_shape"] == (9600,)
    assert "Santhosh" in res_human["heard_summary"]
    assert "Santhosh" in res_human["direct_reply"]
    assert res_human["naturelm_triggered"] is False
    assert nlm_calls == []

    # 2. AST-AudioSet detects animal >= 0.20 -> automatically fuses NatureLMAudioHG4Engine!
    organ_animal = DirectSoundSenseOrgan(
        device="cuda:1",
        omni_engine=omni_eng,
        naturelm_engine=_MockNatureLM(),
        ast_classifier=lambda _inp, top_k=8: [{"label": "Bark", "score": 0.62}, {"label": "Speech", "score": 0.35}],
    )
    res_animal = organ_animal.understand_raw_audio(_make_harmonic_wave(freq_hz=420.0, sr=16000, dur_sec=0.8), sample_rate=16000)
    assert res_animal["ok"] is True
    assert "animal" in res_animal["sound_events"]
    assert res_animal["naturelm_triggered"] is True
    assert "Canis familiaris" in res_animal["naturelm_interpretation"]
    assert "Domestic dog (Canis familiaris) playful contact bark." in res_animal["coordinator_perception_prompt"]
    assert len(nlm_calls) == 1

    # 3. Omni itself detects "animal" in `sound_events` (even without AST classifier) -> triggers NatureLM!
    class _OmniAnimalStub:
        def understand_raw_audio(self, pcm_f32: np.ndarray, sample_rate: int = 16000, **_kw: Any) -> dict[str, Any]:
            assert sample_rate == 16000 and pcm_f32.dtype == np.float32
            return {
                "converter_id": "qwen2.5-omni-3b-thinker-hg4-16r",
                "raw_model_output": json.dumps(
                    {
                        "heard_summary": "A cat meowing softly near the microphone",
                        "tone_and_emotion": "warm",
                        "sound_events": ["meow"],
                        "language": "non_speech",
                        "needs_workspace_or_web_tools": False,
                    }
                )
                + "\nAw, sounds like a cat asking gently for attention!",
            }

    organ_omni_animal = DirectSoundSenseOrgan(
        device="cuda:1",
        omni_engine=_OmniAnimalStub(),
        naturelm_engine=_MockNatureLM(),
        enable_ast_classifier=False,
    )
    res_cat = organ_omni_animal.perceive_sound(_make_harmonic_wave(freq_hz=520.0, sr=16000, dur_sec=0.7), sample_rate=16000)
    assert res_cat["sound_events"] == ["animal"]
    assert res_cat["language"] == "non_speech"
    assert res_cat["naturelm_triggered"] is True
    assert len(nlm_calls) == 2
