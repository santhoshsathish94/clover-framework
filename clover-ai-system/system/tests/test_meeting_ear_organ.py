from __future__ import annotations

from pathlib import Path
import numpy as np

from system.meeting_ear_organ import (
    MEETING_SR,
    MeetingEarHG4Organ,
    PersistentVoiceprintGallery,
    extract_self_introduced_name_0b,
    separate_overlapping_speech_0b,
)
from system.speaker_voice_lock import (
    HEAR_MODE_ALL_SOUNDS,
    HEAR_MODE_MEETING,
    HEAR_MODE_MY_VOICE,
    SpeakerVoiceLockManager,
    normalize_hear_mode_0b,
)
from system.thalamic_bus import DEFAULT_QWEN4_EMBED_RMS, compute_rms_0b
from system.tests.test_speaker_voice_lock import _synth_klatt_utterance
from system.webrtc_realtime_voice import normalize_hear_mode


def _synth_voice(f0_hz: float, dur_s: float = 1.4, vtl: float = 0.90, seed: int = 42) -> np.ndarray:
    return _synth_klatt_utterance(sr=MEETING_SR, duration_sec=dur_s, f0_hz=f0_hz, vtl_scale=vtl, seed=seed)


def test_three_hear_modes_normalization_and_meeting_gate() -> None:
    assert normalize_hear_mode_0b("my_voice") == HEAR_MODE_MY_VOICE
    assert normalize_hear_mode_0b("meeting_room") == HEAR_MODE_MEETING
    assert normalize_hear_mode_0b("zoom") == HEAR_MODE_MEETING
    assert normalize_hear_mode_0b("teams") == HEAR_MODE_MEETING
    assert normalize_hear_mode_0b("all_sounds") == HEAR_MODE_ALL_SOUNDS

    assert normalize_hear_mode("meeting") == "meeting_room"
    assert normalize_hear_mode("zoom") == "meeting_room"
    assert normalize_hear_mode("all_sounds") == "all_sounds"
    assert normalize_hear_mode("my_voice") == "my_voice"

    mgr = SpeakerVoiceLockManager()
    voice_a = _synth_voice(125.0, 1.5, 0.88, seed=11)
    voice_b = _synth_voice(235.0, 1.5, 1.18, seed=22)

    # Enroll owner in my_voice mode, then ensure my_voice rejects guest while meeting_room accepts guest!
    d1 = mgr.evaluate(voice_a, MEETING_SR, mode="my_voice", session_key="s_meet", now_ts=1.0)
    assert d1.accepted is True
    d_rej = mgr.evaluate(voice_b, MEETING_SR, mode="my_voice", session_key="s_meet", now_ts=30.0)
    assert d_rej.accepted is False
    d2 = mgr.evaluate(voice_b, MEETING_SR, mode="meeting_room", session_key="s_meet", now_ts=31.0)
    assert d2.accepted is True
    assert d2.mode == HEAR_MODE_MEETING


def test_persistent_voiceprints_auto_intro_renaming_overlap_and_spoke1_rms(tmp_path: Path) -> None:
    assert extract_self_introduced_name_0b("Hi, I'm Priya and we should ship the HG4 ear today.") == "Priya"
    assert extract_self_introduced_name_0b("வணக்கம் என் பெயர் கார்த்திக்") == "கார்த்திக்"

    vp_file = tmp_path / "voiceprints.json"
    ear = MeetingEarHG4Organ(gallery_path=vp_file, owner_name="Santhosh", lazy_gpu_load=False)

    santhosh_wav = _synth_voice(120.0, 1.2, 0.86, seed=101)
    guest_wav = _synth_voice(240.0, 1.2, 1.22, seed=202)
    silence_gap = np.zeros(int(0.32 * MEETING_SR), dtype=np.float32)

    # 1. Two-speaker meeting clip: Santhosh speaks, then Guest introduces herself as Priya with an action item
    two_spk = np.concatenate([santhosh_wav, silence_gap, guest_wav])
    res_meet = ear.listen(
        two_spk,
        MEETING_SR,
        hear_mode="meeting_room",
        fallback_segments_text={
            0: "Hello team, welcome to the Clover review.",
            1: "Hi, I'm Priya — we should benchmark Tanglish DER today.",
        },
    )
    assert res_meet["ok"] is True
    assert "Santhosh" in res_meet["speakers_present"]
    assert "Priya" in res_meet["speakers_present"]
    assert any("Priya:" in item for item in res_meet["action_items"])
    assert res_meet["thalamic_spoke1_shape"][1] == 2048
    assert abs(res_meet["thalamic_spoke1_rms"] - DEFAULT_QWEN4_EMBED_RMS) < 0.004

    # 2. Reload PersistentVoiceprintGallery from disk -> both Santhosh & Priya persist across sessions!
    reloaded = PersistentVoiceprintGallery(vp_file, owner_name="Santhosh")
    assert reloaded.has_owner_enrolled() is True
    raw_g, _, sv_tag = ear.extract_speaker_embedding(guest_wav)
    _, matched_name, sim_g, role_g = reloaded.match_or_enroll(raw_g, backend_tag=sv_tag, allow_new_guests=False)
    assert matched_name == "Priya" and role_g == "guest" and sim_g >= 0.70

    # 3. `my_voice` mode drops Priya's segment and keeps ONLY Santhosh!
    res_my = ear.listen(
        two_spk,
        MEETING_SR,
        hear_mode="my_voice",
        fallback_segments_text={0: "Only my command", 1: "Background talker"},
    )
    assert res_my["speakers_present"] == ["Santhosh"]
    assert res_my["dropped_other_speakers"] >= 1

    # 4. Overlap separation isolates mixed simultaneous speech into 2 waveforms of matching length
    mixed = santhosh_wav + guest_wav
    sep_list = separate_overlapping_speech_0b(mixed, n_speakers=2, sr=MEETING_SR)
    assert len(sep_list) == 2
    assert sep_list[0].shape == mixed.shape and sep_list[1].shape == mixed.shape
    assert compute_rms_0b(sep_list[0]) > 0.01 and compute_rms_0b(sep_list[1]) > 0.01
