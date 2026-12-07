from __future__ import annotations

import datetime as dt
from pathlib import Path
import numpy as np

from system.auditory_attention import (
    DECISION_IGNORE_HALLUCINATION,
    DECISION_RESPOND,
    DECISION_SILENT_OBSERVE,
    DECISION_SOUND_RECALL,
    STATE_FOCUS_1ON1,
    STATE_OBSERVE_MEETING,
    SensoryAudioRingBuffer60s,
    UnifiedAuditoryAttentionManager,
    detect_direct_clover_vocative_0b,
    detect_sound_or_animal_recall_intent_0b,
    is_prompt_echo_or_hallucination_0b,
)
from system.lifelong_curiosity_and_rem_daemon import (
    IST_OFFSET,
    ensure_open_questions_ledger,
    next_nightly_rem_utc,
    parse_open_questions_md,
)
from system.sense_hear_speak import read_wav_pcm_0b
import base64


def test_prompt_echo_vocative_and_sound_recall_detectors() -> None:
    # Exact live bug caught from turns 61-68 MUST be blocked!
    assert is_prompt_echo_or_hallucination_0b("Santhosh is curious about meeting and asks about Companion vocabulary.") is True
    assert is_prompt_echo_or_hallucination_0b("Thank you for watching.") is True
    assert is_prompt_echo_or_hallucination_0b("Clover, what did Priya suggest for the benchmark?") is False

    # 2nd-person vocative vs 3rd-person reference
    assert detect_direct_clover_vocative_0b("Clover, what do you think?") == (True, False)
    assert detect_direct_clover_vocative_0b("We can ask Clover later after lunch.") == (False, True)
    assert detect_direct_clover_vocative_0b("Clover's architecture uses four GPUs.") == (False, True)

    # Sound / animal recall intent (English + Tamil)
    assert detect_sound_or_animal_recall_intent_0b("Can you identify that sound?") is True
    assert detect_sound_or_animal_recall_intent_0b("What is this animal saying right now?") is True
    assert detect_sound_or_animal_recall_intent_0b("இந்த பறவை என்ன சொல்கிறது?") is True


def test_zero_button_attention_state_machine_all_4_scenarios() -> None:
    mgr = UnifiedAuditoryAttentionManager()

    # Scenario 1: 1-on-1 Focus -> Santhosh answered, unaddressed background speaker silently observed!
    d1 = mgr.evaluate_turn(
        "s1",
        attributed_turns=[{"speaker": "Santhosh", "role": "owner", "text": "How are my four GPUs doing?"}],
        now_ts=10.0,
    )
    assert d1.action == DECISION_RESPOND and d1.state == STATE_FOCUS_1ON1
    mgr.record_clover_reply("s1", "All four RTX 3090 GPUs are cool and online.", addressed_to="Santhosh", now_ts=12.0)

    d_side = mgr.evaluate_turn(
        "s1",
        attributed_turns=[{"speaker": "Speaker 2", "role": "guest", "text": "Pass me the coffee mug."}],
        now_ts=15.0,
    )
    assert d_side.action == DECISION_SILENT_OBSERVE

    # Scenario 2: Spoken meeting entry OR human-to-human alternation -> SILENT_OBSERVE across human turns!
    d_enter = mgr.evaluate_turn(
        "s1",
        attributed_turns=[{"speaker": "Santhosh", "role": "owner", "text": "Clover, we're in a meeting now, just listen quietly."}],
        now_ts=20.0,
    )
    assert d_enter.state == STATE_OBSERVE_MEETING and d_enter.entered_meeting_by_command is True

    d_hh1 = mgr.evaluate_turn(
        "s1",
        attributed_turns=[{"speaker": "Priya", "role": "guest", "text": "Let's ship the Tamil benchmark before Friday."}],
        now_ts=30.0,
    )
    assert d_hh1.action == DECISION_SILENT_OBSERVE

    d_hh2 = mgr.evaluate_turn(
        "s1",
        attributed_turns=[{"speaker": "Santhosh", "role": "owner", "text": "Agreed, Priya, and we'll ask Clover later to chart it."}],
        now_ts=38.0,
    )
    # 3rd-person "ask Clover later" MUST stay silent!
    assert d_hh2.action == DECISION_SILENT_OBSERVE

    # Scenario 3: Direct question to Clover in meeting -> RESPOND with full observed meeting memory!
    d_ask = mgr.evaluate_turn(
        "s1",
        attributed_turns=[{"speaker": "Priya", "role": "guest", "text": "Clover, what deadline did I just propose?"}],
        now_ts=45.0,
    )
    assert d_ask.action == DECISION_RESPOND
    assert "ship the Tamil benchmark before Friday" in d_ask.meeting_context_block

    # Scenario 4: Retroactive Sound / Animal Recall + 60s Ring Buffer!
    ring = mgr.get_ring_buffer("s1")
    bird_chirp = (0.3 * np.sin(2.0 * np.pi * 3200.0 * np.arange(16000 * 4) / 16000.0)).astype(np.float32)
    ring.append_audio(bird_chirp, 16000, now_ts=50.0)
    wav_b64, dur_s = ring.slice_recent_wav_b64(lookback_sec=10.0)
    assert dur_s == 4.0 and len(wav_b64) > 100
    pcm_out, sr_out = read_wav_pcm_0b(base64.b64decode(wav_b64))
    assert sr_out == 16000 and abs(pcm_out.size - 64000) <= 16

    d_bird = mgr.evaluate_turn(
        "s1",
        attributed_turns=[{"speaker": "Santhosh", "role": "owner", "text": "What is this bird saying?"}],
        now_ts=52.0,
    )
    assert d_bird.action == DECISION_SOUND_RECALL


def test_lifelong_open_questions_and_next_2330_ist_schedule(tmp_path: Path) -> None:
    # At 22:08 IST on Dec 7 -> next REM MUST be 23:30 IST tonight on Dec 7 (~1.37h away)!
    now_ist = dt.datetime(2026, 12, 7, 22, 8, 0, tzinfo=IST_OFFSET)
    nxt = next_nightly_rem_utc(now_ist.astimezone(dt.timezone.utc))
    nxt_ist = nxt.astimezone(IST_OFFSET)
    assert (nxt_ist.year, nxt_ist.month, nxt_ist.day, nxt_ist.hour, nxt_ist.minute) == (2026, 12, 7, 23, 30)

    mem_d = tmp_path / "clover-memory"
    stats = ensure_open_questions_ledger(mem_d)
    assert stats["open_count"] >= 1
    parsed = parse_open_questions_md((mem_d / "OPEN_QUESTIONS.md").read_text(encoding="utf-8"))
    assert len(parsed) >= 1 and parsed[0]["status"] == "OPEN"
