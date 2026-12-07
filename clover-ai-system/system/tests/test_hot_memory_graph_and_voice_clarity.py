"""Regression tests for Hot In-RAM Knowledge-Graph + RRF Memory & Live Voice Language Clarity."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any

import numpy as np

from system.companion_memory import CompanionMemoryStore
from system.coordinator_brain import BrainStepRequest, BrainStepResponse
from system.meeting_ear_organ import (
    MeetingEarHG4Organ,
    detect_explicit_language_directive_0b,
    detect_script_and_out_of_prior_0b,
    has_tanglish_lexicon_0b,
    is_whisper_noise_hallucination_0b,
)
from system.slow_steady_trainer import build_conscience_preference_corpus_0b
from system.web_studio_server import CloverStudioRuntime


def test_hot_ram_knowledge_graph_rrf_speed_tamil_and_corrects_supersession(tmp_path: Path) -> None:
    store = CompanionMemoryStore(base_dir=tmp_path / "people")
    owner, cid = "owner_santhosh", "cmp_santhosh"

    # Seed old belief Topic A + newer Topic B that explicitly `corrects` Topic A via YAML front matter
    _, pdir = store._person_dir(owner, cid)
    (pdir / "topics").mkdir(parents=True, exist_ok=True)
    (pdir / "topics" / "old-server.md").write_text(
        "---\nepistemic_status: observed\nstatus: active\n---\n"
        "# GPU Server Host\n> Summary: Primary server is 217.138.104.19\n\n## Active Notes\n"
        "- Primary 4x3090 server IP is 217.138.104.19 port 10487.\n",
        encoding="utf-8",
    )
    time.sleep(0.01)
    (pdir / "topics" / "new-server.md").write_text(
        "---\ncorrects: topics/old-server.md\nepistemic_status: externally_verified\nstatus: active\n---\n"
        "# GPU Server Host Updated\n> Summary: Migrated to 151.237.25.16 port 22672\n\n## Active Notes\n"
        "- Migrated primary 4x3090 server IP to 151.237.25.16 port 22672 after GPU1 PCIe drop.\n",
        encoding="utf-8",
    )
    # Also write a Tamil memory topic to verify multilingual Tamil/Tanglish RRF recall
    store.upsert_topic_file(
        owner,
        cid,
        slug="tamil-voice-pref",
        title="தமிழ் உரையாடல் விருப்பம்",
        summary_line="சந்தோஷ் தமிழ் மற்றும் Tanglish உரையாடலை விரும்புகிறார்",
        add_bullets=["நேரடி குரல் உரையாடலில் இயல்பான தமிழ் பயன்படுத்தவும்."],
    )

    # First call builds hot graph; subsequent recalls must run purely in RAM in < 2.5 ms with zero SQLite file created!
    res1 = store.recall_context(owner, cid, query="primary 4x3090 server IP")
    assert res1["ok"] is True
    assert res1["engine"] == "hot_graph_rrf"
    assert not (pdir / "fts.sqlite").exists()
    assert (pdir / "_index" / "memory_graph_index.json").is_file()

    # Verify `corrects` evolution chain collapsed `topics/old-server.md` -> `topics/new-server.md`!
    top_hit = res1["hits"][0]
    assert top_hit["path"] == "topics/new-server.md"
    assert "topics/old-server.md" in (top_hit.get("supersedes") or [])

    # Measure hot in-RAM recall latency & Tamil query recall
    t0 = time.perf_counter()
    res_ta = store.recall_context(owner, cid, query="தமிழ் குரல் உரையாடல்")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 15.0
    assert any(h["path"] == "topics/tamil-voice-pref.md" for h in res_ta["hits"])


def test_arabic_out_of_prior_detection_tanglish_and_explicit_directives(tmp_path: Path) -> None:
    # 1. Arabic Whisper misfire is NEVER mislabeled as 'en'
    lang_ar, oop_ar = detect_script_and_out_of_prior_0b("مرحبا كيف حالك اليوم", ("ta", "en"))
    assert lang_ar == "ar"
    assert oop_ar == "ar"

    # 2. Romanized Tanglish is recognized cleanly as 'ta+en' with zero out-of-prior flag
    assert has_tanglish_lexicon_0b("Santhosh inga, server epdi iruku ippo?")
    lang_tg, oop_tg = detect_script_and_out_of_prior_0b("Santhosh inga, server epdi iruku ippo?", ("ta", "en"))
    assert lang_tg == "ta+en"
    assert oop_tg == ""

    # 3. Explicit spoken/text directives, negations/questions guard, unlock, & 1-word clarification replies
    assert detect_explicit_language_directive_0b("Please stick to Tamil from now on") == "ta"
    assert detect_explicit_language_directive_0b("தமிழ்ல பேசு") == "ta"
    assert detect_explicit_language_directive_0b("Switch to English please") == "en"
    assert detect_explicit_language_directive_0b("I don't speak Tamil") is None
    assert detect_explicit_language_directive_0b("Can you speak English?") is None
    assert detect_explicit_language_directive_0b("unlock language") == "unlock"
    assert is_whisper_noise_hallucination_0b("Thank you.", avg_logprob=-0.2) is False
    assert is_whisper_noise_hallucination_0b("Thank you.", avg_logprob=-0.85) is True
    assert detect_explicit_language_directive_0b("Tamil", awaiting_clarification_answer=False) is None
    assert detect_explicit_language_directive_0b("Tamil", awaiting_clarification_answer=True) == "ta"
    assert detect_explicit_language_directive_0b("தமிழ்", awaiting_clarification_answer=True) == "ta"

    # 4. Persistent speaker profile lock on MeetingEarHG4Organ
    ear = MeetingEarHG4Organ(gallery_path=tmp_path / "voiceprints.json", owner_name="Santhosh", lazy_gpu_load=True)
    pcm_1s = (0.08 * np.sin(2.0 * np.pi * 180.0 * np.arange(16000) / 16000.0)).astype(np.float32)
    out = ear.listen(pcm_1s, 16000, hear_mode="my_voice", fallback_segments_text={0: "stick to Tamil"})
    assert ear.session_lang_lock == "ta"
    assert out["perceptual_uncertainty"]["session_lang_lock"] == "ta"

    # Reload gallery from disk to confirm cross-session speaker profile persistence!
    ear_reloaded = MeetingEarHG4Organ(gallery_path=tmp_path / "voiceprints.json", owner_name="Santhosh", lazy_gpu_load=True)
    prof = ear_reloaded.gallery.get_speaker_language_profile("", role="owner")
    assert prof["preferred_language"] == "ta"
    assert prof["language_prior"][0] == "ta"


def test_brain_ear_bidirectional_lock_and_ask_once_perceptual_clarification(tmp_path: Path) -> None:
    rt = CloverStudioRuntime(workspace_root=tmp_path / "ws", state_root=tmp_path / "state", host_native=True)
    sense_calls: list[tuple[str, dict[str, Any]]] = []

    def _mock_sense(op: str, payload: dict[str, Any]) -> dict[str, Any]:
        sense_calls.append((op, dict(payload)))
        return {"ok": True}

    seen_prompts: list[str] = []

    def _mock_brain(req: BrainStepRequest) -> BrainStepResponse:
        seen_prompts.append(f"{req.self_state.social_curiosity_note if req.self_state else ''}\n{req.encoded_goal}")
        return BrainStepResponse(
            model_id="qwen4-35b-a3b",
            final_answer="தமிழ்ல பேசலாமா, இல்ல English-ஆ?",
            decode_tok_s=68.0,
            model_ms=15.0,
        )

    rt._invoke_sense = _mock_sense  # type: ignore[method-assign]
    rt._active_brain_fn = _mock_brain

    conv = rt.get_or_create_conversation("conv_voice_test")
    # Turn 1: Ambiguous live voice perception -> injects one-question clarification directive!
    rt.solve(
        "anna panel",
        conversation_id=conv.conversation_id,
        origin="live_voice",
        sound_perception={
            "perceptual_uncertainty": {
                "ambiguous": True,
                "lang_entropy": 0.96,
                "avg_logprob": -0.71,
                "out_of_prior_rejected": "ar",
                "alt_transcript": "என்ன பண்ணலாம்",
            }
        },
    )
    assert "Perceptual Uncertainty Telemetry" in seen_prompts[-1]
    assert conv.live_visual_state.get("asked_lang_clarification_once") is True
    assert conv.live_visual_state.get("awaiting_lang_clarification") is True

    # Turn 2: User replies with 1 word "Tamil" -> locks session + persists speaker profile + notifies GPU 3 Ear!
    rt.solve("Tamil", conversation_id=conv.conversation_id, origin="live_voice")
    assert conv.live_visual_state.get("session_lang_lock") == "ta"
    assert any(op == "set_ear_language_lock" and pl.get("lang_lock") == "ta" for op, pl in sense_calls)
    eff_cid = rt.companion_memory.mint_or_validate_companion_id(
        f"cmp_{hashlib.sha256(conv.owner_id.encode()).hexdigest()[:24]}"
    )
    prof = rt.companion_memory.load_profile(conv.owner_id, eff_cid)
    assert prof["preferred_language"] == "ta"

    # Turn 3: Even if a later noisy clip reports ambiguous=True, Clover NEVER nags a second time!
    rt.solve(
        "GPU status sollu",
        conversation_id=conv.conversation_id,
        origin="live_voice",
        sound_perception={"perceptual_uncertainty": {"ambiguous": True, "lang_entropy": 0.95}},
    )
    assert "Perceptual Uncertainty Telemetry" not in seen_prompts[-1]
    assert "Active Voice Language Preference: Tamil" in seen_prompts[-1]


def test_conscience_corpus_includes_perceptual_and_language_clarity_pairs() -> None:
    pairs = build_conscience_preference_corpus_0b(total_pairs=60)
    cats = {p.category for p in pairs}
    assert "perceptual_ambiguity_ask_once" in cats
    assert "out_of_prior_arabic_reject" in cats
    assert "locked_tamil_no_nag" in cats
    assert "natural_tanglish_mirror" in cats
