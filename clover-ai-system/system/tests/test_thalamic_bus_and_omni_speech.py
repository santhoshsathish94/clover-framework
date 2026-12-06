"""Tests for Stage 1 Internal-State Speech (`Thinker-HG4 -> h_t -> Talker -> Token2Wav`),
Zero-Partial-ASR Live Buffering, and `ThalamicCorticalBus` (`Gate L`).
"""
from __future__ import annotations

import base64
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pytest

MEDIA_DIR = Path(__file__).resolve().parents[2] / "src" / "models" / "media"
if str(MEDIA_DIR) not in sys.path:
    sys.path.insert(0, str(MEDIA_DIR))

import convert_omni_audio_hg4 as omni_mod  # noqa: E402
from system.coordinator_brain import BrainStepRequest, BrainStepResponse  # noqa: E402
from system.direct_sound_organ import DirectSoundSenseOrgan  # noqa: E402
from system.host_provisioner import _REMOTE_SENSE_DAEMON_PY  # noqa: E402
from system.sense_hear_speak import read_wav_pcm_0b, write_wav_pcm16_0b  # noqa: E402
from system.thalamic_bus import (  # noqa: E402
    DEFAULT_QWEN4_EMBED_RMS,
    THALAMIC_BUS_DIM,
    ThalamicCorticalBus,
    ThalamicStatePacket,
    ThalamicSynapseMLP,
    apply_synapse_0b,
    cache_thalamic_pair_shm_0b,
    compute_rms_0b,
    distill_from_shm_cache_step,
    evaluate_thalamic_gate_l_0b,
    fit_procrustes_or_ridge_synapse_0b,
    load_thalamic_pair_shm_0b,
    mean_token_cosine_similarity_0b,
)
from system.web_studio_server import CloverStudioRuntime  # noqa: E402


def _make_voice_like_pcm16_b64(sr: int = 16000, dur_sec: float = 0.6, f0: float = 175.0) -> str:
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    sig = (
        0.35 * np.sin(2.0 * np.pi * f0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    ) * np.hanning(t.size).astype(np.float32)
    pcm16 = np.round(np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("ascii")


def _make_24k_spoken_wav_b64(dur_sec: float = 0.35, sr: int = 24000) -> str:
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    wav = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    return base64.b64encode(write_wav_pcm16_0b(wav, sample_rate=sr)).decode("ascii")


def _wait_job_done(rt: CloverStudioRuntime, jid: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = rt.jobs.get_job_status(jid)
        if st is not None and st["status"] in ("done", "error"):
            return st
        time.sleep(0.02)
    raise TimeoutError(f"Job {jid} did not finish within {timeout}s")


def test_append_live_audio_chunk_async_never_calls_hear_or_emits_partial_asr(tmp_path: Path) -> None:
    rt = CloverStudioRuntime(workspace_root=tmp_path / "ws", state_root=tmp_path / "state")
    rt._local_sense_port = 9999
    sense_calls: list[str] = []

    def _poison_sense(action: str, payload: dict[str, Any]) -> dict[str, Any]:
        sense_calls.append(action)
        raise AssertionError(f"Sense action {action!r} must NEVER be called during live audio chunk buffering!")

    rt._invoke_sense = _poison_sense  # type: ignore[method-assign]
    try:
        conv_id = rt.create_new_conversation("Zero Partial ASR")["conversation_id"]
        seq0 = rt.jobs.current_seq

        # Feed 2.5 seconds of 16 kHz PCM16 in five 0.5-second chunks
        chunk_500ms_b64 = _make_voice_like_pcm16_b64(sr=16000, dur_sec=0.5)
        for _ in range(5):
            rt.append_live_audio_chunk_async(conv_id, chunk_500ms_b64, sample_rate=16000)

        # Give any hypothetical stray background thread time to surface
        time.sleep(0.08)
        assert sense_calls == []

        conv = rt.get_or_create_conversation(conv_id)
        assert len(conv.live_audio_pcm16) == 5 * 8000 * 2

        evs = rt.jobs.wait_for_events(seq0, timeout=0.05)
        assert all(ev.get("type") != "LIVE_PARTIAL_ASR" for ev in evs)
        level_evs = [ev for ev in evs if ev.get("type") == "LIVE_AUDIO_LEVEL"]
        # 2.5s of audio -> at most 2 once-per-second acoustic RMS pulses, strictly non-text
        assert 1 <= len(level_evs) <= 2
        for lev in level_evs:
            assert isinstance(lev["rms_db"], float)
            assert "text" not in lev
    finally:
        rt.close()


def test_commit_live_audio_job_internal_state_speech_zero_tts_zero_llm_vs_tool_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLOVER_VOICE_LOCK_ENABLED", "0")
    rt = CloverStudioRuntime(workspace_root=tmp_path / "ws", state_root=tmp_path / "state")
    rt._local_sense_port = 9999

    spoken_wav_b64 = _make_24k_spoken_wav_b64(dur_sec=0.4, sr=24000)
    sense_calls: list[tuple[str, dict[str, Any]]] = []
    brain_calls: list[str] = []
    next_sound_response: dict[str, Any] = {}

    def _mock_sense(action: str, payload: dict[str, Any]) -> dict[str, Any]:
        sense_calls.append((action, dict(payload)))
        if action == "understand_sound_native":
            return dict(next_sound_response)
        if action == "speak":
            return {"wav_base64": _make_24k_spoken_wav_b64(dur_sec=0.2, sr=24000), "sample_rate": 24000}
        raise AssertionError(f"Unexpected sense action: {action}")

    def _mock_brain(req: BrainStepRequest) -> BrainStepResponse:
        brain_calls.append(req.encoded_goal)
        return BrainStepResponse(
            model_id="qwen4-35b-a3b",
            final_answer="Checked GPU memory via workspace tools: 6.02 GiB allocated on GPU 3.",
        )

    rt._invoke_sense = _mock_sense  # type: ignore[method-assign]
    rt._active_brain_fn = _mock_brain

    try:
        conv_id = rt.create_new_conversation("Internal State Speech")["conversation_id"]
        pcm_b64 = _make_voice_like_pcm16_b64(sr=16000, dur_sec=0.6)

        # Case 1: Conversational turn (`speech_from_internal_states=True`, `needs_tools=False`)
        # -> Emits `AUDIO_CLAUSE` directly from `spoken_wav_base64` with 0 `"speak"` TTS calls & 0 Qwen4 hops!
        next_sound_response = {
            "ok": True,
            "zero_asr": True,
            "converter_id": "qwen2.5-omni-3b-talker-hg4-16r",
            "heard_summary": "Santhosh greeted Clover warmly with a light chuckle",
            "reply_text": "Hey Santhosh! Good to hear that laugh—how is your day going?",
            "direct_reply": "Hey Santhosh! Good to hear that laugh—how is your day going?",
            "tone_and_emotion": "laughing",
            "sound_events": ["speech", "laughter"],
            "language": "en",
            "needs_tools": False,
            "speech_from_internal_states": True,
            "speech_mode": "omni_talker_internal_states",
            "spoken_wav_base64": spoken_wav_b64,
            "spoken_sample_rate": 24000,
        }
        seq_before_1 = rt.jobs.current_seq
        jid_1 = rt.commit_live_audio_job(conv_id, pcm16_b64=pcm_b64, sample_rate=16000)
        st_1 = _wait_job_done(rt, jid_1)
        assert st_1["status"] == "done"

        # Verify ZERO `"speak"` TTS calls and ZERO Qwen4 LLM hops!
        assert [act for act, _ in sense_calls] == ["understand_sound_native"]
        assert sense_calls[0][1].get("generate_speech") is True
        assert brain_calls == []

        evs_1 = rt.jobs.wait_for_events(seq_before_1, timeout=0.1)
        audio_clauses = [e for e in evs_1 if e.get("type") == "AUDIO_CLAUSE"]
        assert len(audio_clauses) == 1
        assert audio_clauses[0]["wav_base64"] == spoken_wav_b64
        assert audio_clauses[0]["sample_rate"] == 24000
        assert audio_clauses[0]["voice_engine"] == "qwen2.5-omni-talker-internal-states"
        assert audio_clauses[0]["speech_from_internal_states"] is True
        assert audio_clauses[0]["zero_asr"] is True

        conv = rt.get_or_create_conversation(conv_id)
        assert len(conv.turns) == 2
        assistant_turn = conv.turns[-1]
        assert assistant_turn["role"] == "assistant"
        assert assistant_turn["voice_engine"] == "qwen2.5-omni-talker-internal-states"
        assert assistant_turn["zero_asr"] is True
        assert assistant_turn["speech_from_internal_states"] is True
        assert "Hey Santhosh!" in assistant_turn["text"]

        # Case 2: Tool-requiring voice turn (`needs_tools=True`) -> routes through `Qwen4` (`solve`) cleanly!
        next_sound_response = {
            "ok": True,
            "zero_asr": True,
            "converter_id": "qwen2.5-omni-3b-talker-hg4-16r",
            "heard_summary": "Santhosh asked to check GPU VRAM usage and run pytest",
            "reply_text": "Let me inspect your GPU memory and run pytest right away.",
            "direct_reply": "Let me inspect your GPU memory and run pytest right away.",
            "tone_and_emotion": "curious",
            "sound_events": ["speech"],
            "language": "en",
            "needs_tools": True,
            "speech_from_internal_states": True,
            "spoken_wav_base64": spoken_wav_b64,
            "spoken_sample_rate": 24000,
        }
        jid_2 = rt.commit_live_audio_job(conv_id, pcm16_b64=pcm_b64, sample_rate=16000)
        st_2 = _wait_job_done(rt, jid_2)
        assert st_2["status"] == "done"
        assert len(brain_calls) == 1
        assert "Santhosh asked to check GPU VRAM usage" in brain_calls[0]
        assert "6.02 GiB" in st_2["result"]["result"]["final_answer"]
    finally:
        rt.close()


def test_omni_engine_transformers_526_talker_signature_tamil_guard_and_daemon_gpu3_pinning() -> None:
    # 1. Verify `_REMOTE_SENSE_DAEMON_PY` places `DirectSoundSenseOrgan` on `cuda:1` (GPU 3) when >=2 GPUs
    #    and forwards `generate_speech=bool(payload.get("generate_speech", True))`
    assert 'omni_dev = "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2)' in _REMOTE_SENSE_DAEMON_PY
    assert 'generate_speech = bool(payload.get("generate_speech", True))' in _REMOTE_SENSE_DAEMON_PY
    assert "generate_speech=generate_speech" in _REMOTE_SENSE_DAEMON_PY

    # 2. Simulate `transformers 5.26` `Qwen2_5OmniForConditionalGeneration.generate`:
    #    - `return_audio` is NOT in `sig.parameters` and passing `return_audio` raises `ValueError`!
    #    - Returns `(text_ids, wav_24k)` tuple by default and requires official Qwen system prompt in `conv[0]`.
    seen_messages: list[list[dict[str, Any]]] = []
    seen_gen_kwargs: list[dict[str, Any]] = []

    class _MockV526Processor:
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            add_generation_prompt: bool = True,
            tokenize: bool = False,
        ) -> str:
            seen_messages.append(messages)
            return "<|im_start|>system\n...<|im_end|>\n<|audio_bos|><|AUDIO|><|audio_eos|>"

        def __call__(
            self,
            text: list[str],
            audio: list[np.ndarray] | None = None,
            sampling_rate: int = 16000,
            return_tensors: str = "pt",
            padding: bool = True,
        ) -> dict[str, Any]:
            return {"input_ids": np.array([[1, 2, 3]], dtype=np.int64)}

        def batch_decode(
            self,
            gen_ids: np.ndarray,
            skip_special_tokens: bool = True,
            clean_up_tokenization_spaces: bool = False,
        ) -> list[str]:
            return ["Hey Santos, I can hear you loud and clear!"]

    class _MockV526OmniModel:
        talker = object()

        def generate(
            self,
            input_ids: Any = None,
            *,
            thinker_max_new_tokens: int = 96,
            speaker: str = "Chelsie",
            **unused_kwargs: Any,
        ) -> tuple[np.ndarray, np.ndarray]:
            if unused_kwargs:
                raise ValueError(f"model_kwargs not used: {sorted(unused_kwargs.keys())}")
            seen_gen_kwargs.append({"thinker_max_new_tokens": thinker_max_new_tokens, "speaker": speaker})
            t = np.linspace(0.0, 0.25, 6000, endpoint=False, dtype=np.float32)
            wav_24k = (0.4 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
            return np.array([[1, 2, 3, 42, 43]], dtype=np.int64), wav_24k

    eng = omni_mod.OmniDirectSoundHG4Engine(
        processor=_MockV526Processor(),
        model=_MockV526OmniModel(),
        enable_talker=True,
        speaker="Chelsie",
    )
    organ = DirectSoundSenseOrgan(device="cpu", omni_engine=eng, enable_ast_classifier=False)

    raw_16k = np.sin(2.0 * np.pi * 180.0 * np.linspace(0.0, 0.5, 8000, dtype=np.float32)).astype(np.float32)
    out = organ.understand_raw_audio(raw_16k, sample_rate=16000, generate_speech=True, speaker="Chelsie")

    assert out["ok"] is True
    assert out["speech_from_internal_states"] is True
    assert out["speech_mode"] == "omni_talker_internal_states"
    assert out["spoken_sample_rate"] == 24000
    assert out["needs_tools"] is False
    assert "Santhosh" in out["reply_text"]  # Companion lexicon snapped "Santos" -> "Santhosh"
    assert seen_messages[0][0]["content"][0]["text"] == omni_mod.QWEN25_OMNI_OFFICIAL_TALKER_SYSTEM_PROMPT
    assert seen_gen_kwargs[-1] == {"thinker_max_new_tokens": 96, "speaker": "Chelsie"}

    decoded_pcm, decoded_sr = read_wav_pcm_0b(base64.b64decode(out["spoken_wav_base64"]))
    assert decoded_sr == 24000
    assert decoded_pcm.size == 6000

    # 3. `speak_from_hidden_or_context`: speaks English via Talker, defers Tamil `[\u0B80-\u0BFF]` to `mms-tts-tam`
    spk_en = organ.speak_from_hidden_or_context("All unit tests passed cleanly!", audio_context_16k=raw_16k)
    assert spk_en["ok"] is True
    assert spk_en["speech_from_internal_states"] is True
    assert spk_en["spoken_sample_rate"] == 24000
    assert spk_en["spoken_wav_base64"] != ""

    spk_ta = organ.speak_from_hidden_or_context("வணக்கம் சந்தோஷ்! எல்லாம் தயாராக உள்ளது.", audio_context_16k=raw_16k)
    assert spk_ta["ok"] is False
    assert spk_ta["defer_to_tamil_tts"] is True
    assert spk_ta["voice_engine"] == "mms-tts-tam"
    assert spk_ta["spoken_wav_base64"] == ""


def test_thalamic_cortical_bus_r2048_procrustes_ridge_rms_matching_and_gate_l(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261206)
    d = THALAMIC_BUS_DIM  # 2048

    # Construct an exact ground-truth 2048x2048 orthogonal rotation via chained Householder reflections:
    # Q = (I - 2 u1 u1^T)(I - 2 u2 u2^T)(I - 2 u3 u3^T) in O(2048) (fast O(K * D^2) construction!)
    q_true = np.eye(d, dtype=np.float64)
    for _ in range(4):
        v = rng.standard_normal((d, 1))
        v /= np.linalg.norm(v)
        q_true = q_true - 2.0 * (q_true @ v) @ v.T

    # Verify Q_true is strictly orthogonal in R^2048
    ident_err = float(np.max(np.abs(q_true.T @ q_true - np.eye(d))))
    assert ident_err < 1e-12

    # Generate paired training (N=2304 >= 2048) and unseen test (N=128) states with anisotropic spectrum
    col_scales = np.linspace(0.5, 2.0, d, dtype=np.float64)
    X_train = (rng.standard_normal((2304, d)) * col_scales).astype(np.float32)
    X_test = (rng.standard_normal((128, d)) * col_scales).astype(np.float32)

    raw_Y_train = X_train.astype(np.float64) @ q_true
    raw_Y_test = X_test.astype(np.float64) @ q_true
    scale_to_qwen4 = DEFAULT_QWEN4_EMBED_RMS / compute_rms_0b(raw_Y_train, eps=0.0)
    Y_train = (raw_Y_train * scale_to_qwen4).astype(np.float32)
    Y_test = (raw_Y_test * scale_to_qwen4).astype(np.float32)

    synapse = fit_procrustes_or_ridge_synapse_0b(
        X_train,
        Y_train,
        l2_reg=1e-2,
        target_embed_rms=DEFAULT_QWEN4_EMBED_RMS,
    )
    Z_test = apply_synapse_0b(X_test, synapse, match_rms=True)

    # 1. Recovers ground-truth 2048-D orthogonal rotation on held-out test vectors (`cosine_sim > 0.99`)
    cos_test = mean_token_cosine_similarity_0b(Z_test, Y_test)
    assert cos_test > 0.99, f"Expected cosine_sim > 0.99 on R^2048 test set, got {cos_test:.6f}"

    # 2. RMS-matches `Qwen4` `embed_tokens` target RMS (`0.032`) within ±1%!
    measured_rms = compute_rms_0b(Z_test, eps=0.0)
    rms_rel_err = abs(measured_rms - DEFAULT_QWEN4_EMBED_RMS) / DEFAULT_QWEN4_EMBED_RMS
    assert rms_rel_err < 0.01, f"Expected RMS error < 1%, got {rms_rel_err * 100:.4f}%"

    # 3. Deterministic 6-point `evaluate_thalamic_gate_l_0b` passes calibrated synapse & rejects every violation
    verdict_pass = evaluate_thalamic_gate_l_0b(
        projected_states=Z_test,
        target_embed_rms=DEFAULT_QWEN4_EMBED_RMS,
        kl_nats_per_tok=0.14,
        qa_delta_pct=1.8,
        affect_lang_probe_acc=0.89,
        ablation_delta=0.22,
        prosody_win_rate=0.68,
    )
    assert verdict_pass["passed"] is True
    assert verdict_pass["rms_within_10pct"] is True
    assert verdict_pass["failed_checks"] == []

    # Check each of the 6 Gate L failure modes individually
    bad_rms = evaluate_thalamic_gate_l_0b(
        projected_rms=DEFAULT_QWEN4_EMBED_RMS * 1.15,
        target_embed_rms=DEFAULT_QWEN4_EMBED_RMS,
        kl_nats_per_tok=0.10,
        qa_delta_pct=1.0,
        affect_lang_probe_acc=0.90,
        ablation_delta=0.20,
        prosody_win_rate=0.65,
    )
    assert bad_rms["passed"] is False and bad_rms["failed_checks"] == ["rms_within_10pct"]

    bad_kl = evaluate_thalamic_gate_l_0b(
        projected_states=Z_test,
        kl_nats_per_tok=0.35,
        qa_delta_pct=1.0,
        affect_lang_probe_acc=0.90,
        ablation_delta=0.20,
        prosody_win_rate=0.65,
    )
    assert bad_kl["passed"] is False and bad_kl["failed_checks"] == ["kl_ok"]

    bad_qa = evaluate_thalamic_gate_l_0b(
        projected_states=Z_test,
        kl_nats_per_tok=0.12,
        qa_delta_pct=5.4,
        affect_lang_probe_acc=0.90,
        ablation_delta=0.20,
        prosody_win_rate=0.65,
    )
    assert bad_qa["passed"] is False and bad_qa["failed_checks"] == ["qa_retention_ok"]

    bad_probe = evaluate_thalamic_gate_l_0b(
        projected_states=Z_test,
        kl_nats_per_tok=0.12,
        qa_delta_pct=1.5,
        affect_lang_probe_acc=0.75,
        ablation_delta=0.20,
        prosody_win_rate=0.65,
    )
    assert bad_probe["passed"] is False and bad_probe["failed_checks"] == ["affect_lang_probe_ok"]

    bad_ablation = evaluate_thalamic_gate_l_0b(
        projected_states=Z_test,
        kl_nats_per_tok=0.12,
        qa_delta_pct=1.5,
        affect_lang_probe_acc=0.88,
        ablation_delta=0.05,  # strictly > 0.05 required
        prosody_win_rate=0.65,
    )
    assert bad_ablation["passed"] is False and bad_ablation["failed_checks"] == ["ablation_ok"]

    bad_prosody = evaluate_thalamic_gate_l_0b(
        projected_states=Z_test,
        kl_nats_per_tok=0.12,
        qa_delta_pct=1.5,
        affect_lang_probe_acc=0.88,
        ablation_delta=0.18,
        prosody_win_rate=0.50,  # strictly > 0.50 required
    )
    assert bad_prosody["passed"] is False and bad_prosody["failed_checks"] == ["prosody_ok"]

    # 4. `ThalamicCorticalBus` blocks failed/unregistered synapses and seals `ThalamicStatePacket` on pass
    bus = ThalamicCorticalBus(target_embed_rms=DEFAULT_QWEN4_EMBED_RMS)
    with pytest.raises(PermissionError):
        bus.register_synapse("omni_audio_aut", "L0_in", synapse, bad_kl)
    with pytest.raises(PermissionError):
        bus.encode_sensory_l0_in("omni_audio_aut", X_test[:8])

    bus.register_synapse("omni_audio_aut", "L0_in", synapse, verdict_pass)
    pkt_in = bus.encode_sensory_l0_in("omni_audio_aut", X_test[:8])
    assert isinstance(pkt_in, ThalamicStatePacket)
    assert pkt_in.port == "L0_in"
    assert pkt_in.states_f32.shape == (8, THALAMIC_BUS_DIM)
    assert abs(pkt_in.rms_scale - DEFAULT_QWEN4_EMBED_RMS) / DEFAULT_QWEN4_EMBED_RMS < 0.01
    assert len(pkt_in.sha256) == 64
    assert pkt_in.verify_integrity() is True

    # 5. `ThalamicSynapseMLP` (`L39_out` Talker adapter) + `/dev/shm` cached distillation step helper
    mlp_out = ThalamicSynapseMLP(in_dim=64, out_dim=64, port="L39_out", hidden_dim=96, target_rms=DEFAULT_QWEN4_EMBED_RMS)
    src_small = rng.standard_normal((32, 64)).astype(np.float32)
    q_small, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    tgt_small = ((src_small.astype(np.float64) @ q_small) * 0.032).astype(np.float32)

    shm_dir = tmp_path / "shm_cache"
    cache_file = cache_thalamic_pair_shm_0b("utt_001", src_small, tgt_small, cache_dir=shm_dir)
    loaded_pair = load_thalamic_pair_shm_0b(cache_file)
    assert np.allclose(loaded_pair["src_states"], src_small)

    m0 = distill_from_shm_cache_step(mlp_out, [cache_file], lr=5e-2)
    m_last = m0
    for _ in range(15):
        m_last = distill_from_shm_cache_step(mlp_out, [cache_file], lr=5e-2)
    assert m_last["cos_dist"] < m0["cos_dist"]
    assert abs(m_last["pred_rms"] - DEFAULT_QWEN4_EMBED_RMS) / DEFAULT_QWEN4_EMBED_RMS < 0.02
