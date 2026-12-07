"""Zero-Button Unified Auditory Attention, Addressee Detection & 60s Sensory Ring Buffer (`auditory_attention.py`).

Replaces manual `[My Voice] [Meeting] [All Sounds]` UI toggles with human-like **Selective Auditory
Attention** (Cherry 1953; Mesgarani & Chang *Nature* 2012; Apple Addressee Detection arXiv:2403.14438):

  1. **Always Hear the Whole Scene (`SensoryAudioRingBuffer60s`)**:
     - Keeps a rolling `60.0s` full-spectrum `16 kHz` RAM ring buffer per session (`~1.92 MB`,
       automatically overwritten, never persisted to disk unless explicitly requested).
     - Excludes Clover's own TTS playback spans so self-echo never pollutes recall.
     - Enables **Retroactive Sound / Animal Recall**: when anyone asks *"Can you identify that sound?"*
       or *"What is this bird/animal saying?"*, slices the preceding `15.0s` of raw room audio straight
       into `NatureLM-audio-HG4` (`spoke3`) — with **zero mode buttons**!
  2. **Automatic Context-Driven Social Attention (`UnifiedAuditoryAttentionManager`)**:
     - `focus_1on1` (Default): Attends to the primary speaker (`Santhosh`); side voices / background TV
       that do not address Clover go to `SILENT_OBSERVE` without interrupting.
     - `observe_meeting`: Entered automatically when a speaker says *"we're in a meeting / just listen"*
       OR when `>= 2` human speakers alternate turns talking *to each other*. Clover stays **100% silent**
       (`SILENT_OBSERVE`), logging speaker-attributed notes & decisions in working memory, and **only
       speaks (`RESPOND`)** when addressed (`"Clover, ..."` in 2nd-person vocative, NOT 3rd-person
       `"ask Clover later"`) or within an `8.0s` follow-up continuation window after answering!
     - `sound_recall`: Triggered automatically by sound/animal identification questions, routing the
       rolling `60s` sensory buffer + current clip through `NatureLM-audio-HG4`.
  3. **Prompt-Echo & Whisper Hallucination Firewall (`is_prompt_echo_or_hallucination_0b`)**:
     - Blocks 3rd-person system-prompt echoes (e.g. `"Santhosh is curious about meeting and asks about
       Companion vocabulary"`) and classic Whisper silence hallucinations (`"Thank you for watching"`).
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import math
import re
import threading
import time
from typing import Any, Callable

import numpy as np

from .multilingual_indic_voice import resample_linear_1d
from .sense_hear_speak import write_wav_pcm16_0b

RING_SR = 16000
RING_MAX_SECONDS = 60.0
RING_MAX_SAMPLES = int(RING_SR * RING_MAX_SECONDS)

STATE_FOCUS_1ON1 = "focus_1on1"
STATE_OBSERVE_MEETING = "observe_meeting"

DECISION_RESPOND = "RESPOND"
DECISION_SILENT_OBSERVE = "SILENT_OBSERVE"
DECISION_SOUND_RECALL = "SOUND_RECALL"
DECISION_IGNORE_HALLUCINATION = "IGNORE_HALLUCINATION"

# Vocative / direct-address patterns ("Hey Clover", "Clover, what...", "... right, Clover?", Tamil "குளோவர்")
_DIRECT_VOCATIVE_RE = re.compile(
    r"(?i)(?:^\s*(?:hey|hi|hello|okay|ok|yo|listen|dear)?\s*[, ]*\bclover\b[,:!?. ]|"
    r"[,—–-]\s*clover\s*[?.!]*\s*$|"
    r"\b(?:hey|hi|ok|okay)\s+clover\b|"
    r"குளோவர்)"
)
# Third-person mentions ("ask Clover later", "Clover's architecture", "tell Clover", "in Clover") -> NOT direct address!
_THIRD_PERSON_CLOVER_RE = re.compile(
    r"(?i)\b(?:ask\s+clover|tell\s+clover|clover's|clover\s+(?:is|was|has|will|would|can|should|might|framework|system|studio|ai)|"
    r"about\s+clover|in\s+clover|with\s+clover|for\s+clover|build(?:ing)?\s+clover)\b"
)

# Natural spoken transitions into Silent Meeting Observer mode
_ENTER_MEETING_INTENT_RE = re.compile(
    r"(?i)\b(?:we\s+are\s+in\s+a\s+meeting|we're\s+in\s+a\s+meeting|in\s+a\s+meeting\s+now|"
    r"start\s+meeting|meeting\s+mode|just\s+listen|listen\s+quietly|observe\s+(?:quietly|the\s+meeting|our\s+conversation|us)|"
    r"take\s+notes\s+quietly|don't\s+interrupt|do\s+not\s+interrupt|be\s+an?\s+observer|stay\s+silent\s+until\s+asked|"
    r"மீட்டிங்|கவனித்துக்\s*கொள்|அமைதியாக\s+கவனி)\b"
)

# Natural spoken transitions back to active 1-on-1 / free participation
_EXIT_MEETING_INTENT_RE = re.compile(
    r"(?i)\b(?:meeting\s+is\s+over|end\s+meeting|meeting\s+ended|back\s+to\s+one\s+on\s+one|"
    r"talk\s+to\s+me\s+normally|you\s+can\s+speak\s+freely|focus\s+on\s+me\s+now)\b"
)

# Retroactive Sound / Animal / Bioacoustic Recall triggers (English + Tamil + Tanglish!)
_SOUND_RECALL_INTENT_RE = re.compile(
    r"(?i)(?:\b(?:what\s+(?:is|was)\s+(?:that|this)\s+(?:sound|noise|bird|animal|call|chirp|bark)|"
    r"can\s+you\s+(?:identify|hear|recognize)\s+(?:that|this|the)\s+(?:sound|noise|bird|animal|audio)|"
    r"did\s+you\s+hear\s+(?:that|this)|"
    r"what\s+(?:does|is)\s+(?:this|that|the)\s+(?:animal|bird|dog|cat|crow|parrot|frog|insect)\s+(?:say|saying|mean|doing)|"
    r"what\s+(?:bird|animal|species)\s+(?:is\s+(?:that|this)|was\s+that|made\s+that)|"
    r"identify\s+(?:the|this|that)\s+(?:sound|bird|animal|vocalization)|"
    r"listen\s+to\s+(?:this|that)\s+(?:sound|bird|animal))\b|"
    r"(?:இந்த|அந்த)\s*(?:சத்தம்|ஒலி|பறவை|விலங்கு)|"
    r"(?:பறவை|விலங்கு|நாய்|பூனை)\s*என்ன\s*சொல்கிறது)"
)

# Prompt-echo & Whisper silence hallucinations caught from live logs!
_HALLUCINATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bcompanion\s+vocabulary\b"),
    re.compile(r"(?i)\b(?:santhosh|user|speaker)\s+is\s+curious\s+about\b"),
    re.compile(r"(?i)^\s*(?:thank\s+you\s+for\s+watching|thanks\s+for\s+watching|subtitles\s+by|amara\.org|mbc\s+news)\s*[.!]*\s*$"),
    re.compile(r"(?i)^\s*(?:you|thank\s+you|bye)\s*[.]*\s*$"),
)


def is_prompt_echo_or_hallucination_0b(text: str) -> bool:
    """Detect 3rd-person Omni prompt echoes & classic Whisper silence hallucinations."""
    s = str(text or "").strip()
    if not s:
        return True
    for pat in _HALLUCINATION_PATTERNS:
        if pat.search(s):
            return True
    return False


def detect_sound_or_animal_recall_intent_0b(text: str) -> bool:
    """Return `True` when the speaker asks Clover to identify or interpret a sound / animal vocalization."""
    return bool(_SOUND_RECALL_INTENT_RE.search(str(text or "")))


def detect_direct_clover_vocative_0b(text: str) -> tuple[bool, bool]:
    """Return `(is_direct_vocative, is_third_person_mention)`."""
    s = str(text or "").strip()
    if not s:
        return False, False
    has_clover = bool(re.search(r"(?i)\bclover\b|குளோவர்", s))
    if not has_clover:
        return False, False
    is_3p = bool(_THIRD_PERSON_CLOVER_RE.search(s))
    is_voc = bool(_DIRECT_VOCATIVE_RE.search(s))
    if is_voc and not is_3p:
        return True, False
    if is_3p and not is_voc:
        return False, True
    # Bare mention like "Clover what do you think?" at start -> direct vocative!
    if re.match(r"(?i)^\s*clover\b", s) and not re.match(r"(?i)^\s*clover's\b|\s*clover\s+(?:is|was|has)\b", s):
        return True, False
    return is_voc, is_3p


class SensoryAudioRingBuffer60s:
    """Thread-safe RAM-only `60s` `16 kHz` sensory audio buffer for retroactive sound & animal recall."""

    def __init__(self, max_seconds: float = RING_MAX_SECONDS) -> None:
        self._lock = threading.Lock()
        self.max_samples = max(RING_SR * 5, int(round(max_seconds * RING_SR)))
        self._chunks: deque[tuple[float, np.ndarray]] = deque()
        self._total_samples = 0

    def append_audio(
        self,
        audio: np.ndarray | bytes,
        sample_rate: int = RING_SR,
        *,
        is_assistant_tts: bool = False,
        now_ts: float | None = None,
    ) -> None:
        """Append raw room audio into the 60s RAM ring (ignoring Clover's own TTS playback spans)."""
        if is_assistant_tts:
            return
        if isinstance(audio, (bytes, bytearray, memoryview)):
            arr_i16 = np.frombuffer(audio, dtype="<i2")
            if arr_i16.size == 0:
                return
            pcm = np.clip(arr_i16.astype(np.float32) / 32768.0, -1.0, 1.0)
        else:
            pcm = np.asarray(audio, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return
        pcm_16k = resample_linear_1d(pcm, int(sample_rate or RING_SR), RING_SR)
        ts_end = float(now_ts if now_ts is not None else time.monotonic())
        with self._lock:
            self._chunks.append((ts_end, pcm_16k))
            self._total_samples += pcm_16k.size
            while self._total_samples > self.max_samples and len(self._chunks) > 1:
                _, old = self._chunks.popleft()
                self._total_samples -= old.size

    def slice_recent_wav_b64(
        self,
        *,
        lookback_sec: float = 16.0,
        extra_tail_pcm_16k: np.ndarray | None = None,
    ) -> tuple[str, float]:
        """Extract the last `lookback_sec` of full-spectrum room audio as base64 `.wav` + duration_sec."""
        import base64

        want_samples = max(RING_SR, int(round(lookback_sec * RING_SR)))
        with self._lock:
            parts = [c for _, c in self._chunks]
        if extra_tail_pcm_16k is not None and extra_tail_pcm_16k.size > 0:
            parts.append(np.asarray(extra_tail_pcm_16k, dtype=np.float32).reshape(-1))
        if not parts:
            return "", 0.0
        full = np.concatenate(parts, axis=0)
        if full.size > want_samples:
            full = full[-want_samples:]
        dur_s = round(full.size / float(RING_SR), 2)
        wav_bytes = write_wav_pcm16_0b(full, sample_rate=RING_SR)
        return base64.b64encode(wav_bytes).decode("ascii"), dur_s


@dataclass
class ObservedUtterance:
    ts: float
    speaker: str
    role: str  # 'owner' | 'guest' | 'clover'
    text: str
    tone: str = "calm"
    language: str = "en"
    responded: bool = False


@dataclass
class AttentionDecision:
    action: str  # 'RESPOND' | 'SILENT_OBSERVE' | 'SOUND_RECALL' | 'IGNORE_HALLUCINATION'
    state: str  # 'focus_1on1' | 'observe_meeting'
    ui_badge_text: str
    ui_badge_kind: str  # 'focus' | 'observe' | 'recall'
    primary_speaker: str
    speakers_seen: list[str]
    score: float
    reason: str
    effective_transcript: str
    meeting_context_block: str = ""
    entered_meeting_by_command: bool = False


@dataclass
class _SessionAttentionState:
    session_key: str
    state: str = STATE_FOCUS_1ON1
    explicit_meeting_latch: bool = False
    primary_speaker: str = "Santhosh"
    engaged_speaker: str = ""
    engaged_until_ts: float = 0.0
    last_clover_spoke_ts: float = 0.0
    history: deque[ObservedUtterance] = field(default_factory=lambda: deque(maxlen=48))
    ring_buffer: SensoryAudioRingBuffer60s = field(default_factory=SensoryAudioRingBuffer60s)
    updated_at: float = field(default_factory=time.monotonic)


class UnifiedAuditoryAttentionManager:
    """Zero-Button Context-Driven Auditory Attention & Addressee Discernment Engine."""

    def __init__(self, *, max_sessions: int = 128, followup_window_sec: float = 9.0) -> None:
        self._lock = threading.Lock()
        self._max_sessions = max(8, int(max_sessions))
        self.followup_window_sec = float(followup_window_sec)
        self._sessions: OrderedDict[str, _SessionAttentionState] = OrderedDict()

    def _get_session_unlocked(self, session_key: str, now_ts: float) -> _SessionAttentionState:
        key = str(session_key or "default").strip() or "default"
        st = self._sessions.get(key)
        if st is not None:
            self._sessions.move_to_end(key)
            st.updated_at = now_ts
            return st
        st = _SessionAttentionState(session_key=key, updated_at=now_ts)
        self._sessions[key] = st
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return st

    def get_ring_buffer(self, session_key: str) -> SensoryAudioRingBuffer60s:
        now = time.monotonic()
        with self._lock:
            return self._get_session_unlocked(session_key, now).ring_buffer

    def record_clover_reply(self, session_key: str, reply_text: str, *, addressed_to: str = "", now_ts: float | None = None) -> None:
        now = float(now_ts if now_ts is not None else time.monotonic())
        with self._lock:
            st = self._get_session_unlocked(session_key, now)
            st.last_clover_spoke_ts = now
            if addressed_to:
                st.engaged_speaker = addressed_to
                st.engaged_until_ts = now + self.followup_window_sec
            if reply_text.strip():
                st.history.append(
                    ObservedUtterance(
                        ts=now,
                        speaker="Clover",
                        role="clover",
                        text=reply_text.strip()[:400],
                        responded=True,
                    )
                )

    def format_observed_room_context(self, session_key: str, max_turns: int = 18) -> str:
        """Render recent silent/spoken room turns so Clover recalls everything discussed in the meeting!"""
        now = time.monotonic()
        with self._lock:
            st = self._get_session_unlocked(session_key, now)
            recent = [u for u in list(st.history)[-max_turns:] if u.role != "clover"]
        if not recent:
            return ""
        lines = ["[Live Room & Meeting Observation Memory (who said what so far):"]
        for u in recent:
            lines.append(f"  - [{u.speaker} ({u.tone}, {u.language})]: {u.text}")
        lines.append("]")
        return "\n".join(lines)

    def evaluate_turn(
        self,
        session_key: str,
        *,
        attributed_turns: list[dict[str, Any]] | None = None,
        fallback_transcript: str = "",
        fallback_speaker: str = "Santhosh",
        fallback_role: str = "owner",
        camera_gaze_on_screen: bool = False,
        stage2_logit_fn: Callable[[str], bool] | None = None,
        now_ts: float | None = None,
    ) -> AttentionDecision:
        """Decide `RESPOND` vs `SILENT_OBSERVE` vs `SOUND_RECALL` with ZERO manual mode buttons."""
        now = float(now_ts if now_ts is not None else time.monotonic())

        # Normalize incoming diarized speaker turns (or single fallback utterance)
        turns_in: list[dict[str, Any]] = []
        for ut in attributed_turns or []:
            txt_u = str(ut.get("text") or "").strip()
            if txt_u and not is_prompt_echo_or_hallucination_0b(txt_u):
                turns_in.append(
                    {
                        "speaker": str(ut.get("speaker") or fallback_speaker),
                        "role": str(ut.get("role") or "guest"),
                        "text": txt_u,
                        "tone": str(ut.get("tone") or "calm"),
                        "language": str(ut.get("language") or "en"),
                    }
                )
        if not turns_in:
            clean_fb = str(fallback_transcript or "").strip()
            if is_prompt_echo_or_hallucination_0b(clean_fb):
                with self._lock:
                    st0 = self._get_session_unlocked(session_key, now)
                    cur_st = st0.state
                    prim = st0.primary_speaker
                return AttentionDecision(
                    action=DECISION_IGNORE_HALLUCINATION,
                    state=cur_st,
                    ui_badge_text=f"Attending to {prim} · 1-on-1" if cur_st == STATE_FOCUS_1ON1 else "Observing quietly · notes live",
                    ui_badge_kind="focus" if cur_st == STATE_FOCUS_1ON1 else "observe",
                    primary_speaker=prim,
                    speakers_seen=[],
                    score=0.0,
                    reason="filtered_prompt_echo_or_hallucination",
                    effective_transcript="",
                )
            turns_in.append(
                {
                    "speaker": fallback_speaker,
                    "role": fallback_role,
                    "text": clean_fb,
                    "tone": "calm",
                    "language": "en",
                }
            )

        combined_raw_text = " ".join(t["text"] for t in turns_in).strip()

        with self._lock:
            st = self._get_session_unlocked(session_key, now)

            # 1. Always record every valid human turn into Clover's Hippocampal Room Observation Log!
            for t in turns_in:
                if t["role"] == "owner" and t["speaker"]:
                    st.primary_speaker = t["speaker"]
                st.history.append(
                    ObservedUtterance(
                        ts=now,
                        speaker=t["speaker"],
                        role=t["role"],
                        text=t["text"],
                        tone=t["tone"],
                        language=t["language"],
                        responded=False,
                    )
                )

            # Compute recent 60s multi-human turn alternation statistics
            recent_60s = [u for u in st.history if (now - u.ts) <= 60.0 and u.role != "clover"]
            distinct_humans_60s = list(dict.fromkeys(u.speaker for u in recent_60s))
            hh_switches = 0
            prev_h_spk = ""
            for u in recent_60s:
                if prev_h_spk and u.speaker != prev_h_spk:
                    hh_switches += 1
                prev_h_spk = u.speaker

            # 2. Check explicit spoken state transitions ("we're in a meeting / just listen" vs "meeting is over")
            if _EXIT_MEETING_INTENT_RE.search(combined_raw_text):
                st.explicit_meeting_latch = False
                st.state = STATE_FOCUS_1ON1
            elif _ENTER_MEETING_INTENT_RE.search(combined_raw_text):
                st.explicit_meeting_latch = True
                st.state = STATE_OBSERVE_MEETING
                speakers_lbl = ", ".join(distinct_humans_60s[:3]) or st.primary_speaker
                # Acknowledge entering silent observer mode briefly ONLY if they addressed Clover directly;
                # if they said "Clover, we're in a meeting, just listen", give a 4-word confirmation then stay silent!
                is_voc_cmd, _ = detect_direct_clover_vocative_0b(combined_raw_text)
                ctx_blk = self._format_context_unlocked(st)
                if is_voc_cmd:
                    return AttentionDecision(
                        action=DECISION_RESPOND,
                        state=STATE_OBSERVE_MEETING,
                        ui_badge_text=f"Observing quietly · {speakers_lbl} (notes live)",
                        ui_badge_kind="observe",
                        primary_speaker=turns_in[-1]["speaker"],
                        speakers_seen=distinct_humans_60s,
                        score=0.98,
                        reason="entered_meeting_observer_ack",
                        effective_transcript=(
                            f"[{turns_in[-1]['speaker']}]: {combined_raw_text}\n"
                            "[System Note: Acknowledge in ONE ultra-short 5-word sentence (e.g. 'Got it — listening quietly.') "
                            "and then stay silent until addressed!]"
                        ),
                        meeting_context_block=ctx_blk,
                        entered_meeting_by_command=True,
                    )
                return AttentionDecision(
                    action=DECISION_SILENT_OBSERVE,
                    state=STATE_OBSERVE_MEETING,
                    ui_badge_text=f"Observing quietly · {speakers_lbl} (notes live)",
                    ui_badge_kind="observe",
                    primary_speaker=st.primary_speaker,
                    speakers_seen=distinct_humans_60s,
                    score=0.05,
                    reason="entered_meeting_silent_latch",
                    effective_transcript=self._format_turns_text(turns_in),
                    meeting_context_block=ctx_blk,
                    entered_meeting_by_command=True,
                )

            # Automatic organic state transition:
            # - >= 2 distinct humans alternating with each other (>= 2 switches in 60s, OR 2 speakers in same clip without calling Clover) -> OBSERVE_MEETING!
            # - Single owner speaking alone after >= 90s of no multi-speaker alternation (when not explicitly latched) -> back to FOCUS_1ON1!
            is_voc, is_3p = detect_direct_clover_vocative_0b(combined_raw_text)
            if not st.explicit_meeting_latch:
                if len(distinct_humans_60s) >= 2 and (hh_switches >= 2 or (len(turns_in) >= 2 and not is_voc)):
                    st.state = STATE_OBSERVE_MEETING
                elif st.state == STATE_OBSERVE_MEETING and len(distinct_humans_60s) <= 1 and not is_3p:
                    st.state = STATE_FOCUS_1ON1

            # 3. Retroactive Sound / Animal Recall ("Can you identify that sound?" / "What is this animal saying?")
            if detect_sound_or_animal_recall_intent_0b(combined_raw_text):
                last_spk = turns_in[-1]["speaker"]
                ctx_blk = self._format_context_unlocked(st)
                return AttentionDecision(
                    action=DECISION_SOUND_RECALL,
                    state=st.state,
                    ui_badge_text="Analyzing sound · NatureLM Bioacoustics",
                    ui_badge_kind="recall",
                    primary_speaker=last_spk,
                    speakers_seen=distinct_humans_60s,
                    score=0.99,
                    reason="retroactive_sound_or_animal_query",
                    effective_transcript=f"[{last_spk}]: {combined_raw_text}",
                    meeting_context_block=ctx_blk,
                )

            # 4. Stage-1 Addressee & Should-I-Speak Score (`p_reply` in [0, 1])
            last_turn = turns_in[-1]
            spk_now = last_turn["speaker"]
            role_now = last_turn["role"]
            in_engaged_window = bool(
                st.engaged_speaker
                and spk_now == st.engaged_speaker
                and now <= st.engaged_until_ts
            )
            secs_since_clover = (now - st.last_clover_spoke_ts) if st.last_clover_spoke_ts > 0 else 999.0
            has_question = "?" in combined_raw_text or bool(
                re.search(
                    r"(?i)\b(?:what|why|how|when|where|who|can\s+you|could\s+you|please|summarize|explain|check|tell\s+me|என்ன|எப்படி|ஏன்)\b",
                    combined_raw_text,
                )
            )
            # Check if speaker addressed ANOTHER human present in the room by name!
            addressed_other_human = any(
                h_name.lower() in combined_raw_text.lower()
                for h_name in distinct_humans_60s
                if h_name and h_name != spk_now
            )

            if st.state == STATE_OBSERVE_MEETING:
                # In a meeting, default is SILENT_OBSERVE (`threshold = 0.88`)!
                p_reply = 0.08
                reason = "meeting_human_to_human_observe"
                if is_voc and not is_3p:
                    p_reply = 0.96
                    reason = "direct_vocative_in_meeting"
                elif is_3p:
                    p_reply = 0.04
                    reason = "third_person_clover_mention_ignored"
                elif in_engaged_window and not addressed_other_human and has_question:
                    p_reply = 0.91
                    reason = "engaged_speaker_followup_in_meeting"
                elif camera_gaze_on_screen and has_question and not addressed_other_human:
                    p_reply = 0.62  # Ambiguous -> Stage 2 logit tie-breaker if available!
                    reason = "screen_gaze_question_in_meeting"

                if 0.45 <= p_reply < 0.88 and callable(stage2_logit_fn):
                    if stage2_logit_fn(self._format_context_unlocked(st)):
                        p_reply = 0.92
                        reason = "stage2_qwen4_respond_logit"
                    else:
                        p_reply = 0.15
                        reason = "stage2_qwen4_silent_observe_logit"

                speakers_lbl = ", ".join(distinct_humans_60s[:3]) or st.primary_speaker
                ctx_blk = self._format_context_unlocked(st)
                if p_reply >= 0.88:
                    st.engaged_speaker = spk_now
                    st.engaged_until_ts = now + self.followup_window_sec
                    st.history[-1].responded = True
                    return AttentionDecision(
                        action=DECISION_RESPOND,
                        state=STATE_OBSERVE_MEETING,
                        ui_badge_text=f"Answering {spk_now} · Meeting ({len(distinct_humans_60s)} voices)",
                        ui_badge_kind="focus",
                        primary_speaker=spk_now,
                        speakers_seen=distinct_humans_60s,
                        score=round(p_reply, 3),
                        reason=reason,
                        effective_transcript=f"[{spk_now}]: {last_turn['text']}",
                        meeting_context_block=ctx_blk,
                    )
                return AttentionDecision(
                    action=DECISION_SILENT_OBSERVE,
                    state=STATE_OBSERVE_MEETING,
                    ui_badge_text=f"Observing quietly · {speakers_lbl} (notes live)",
                    ui_badge_kind="observe",
                    primary_speaker=st.primary_speaker,
                    speakers_seen=distinct_humans_60s,
                    score=round(p_reply, 3),
                    reason=reason,
                    effective_transcript=self._format_turns_text(turns_in),
                    meeting_context_block=ctx_blk,
                )

            # --- STATE_FOCUS_1ON1 (1-on-1 Dyadic Focus on Primary Speaker) ---
            # Filter turns: if 2 voices appeared in one clip (e.g. Santhosh + TV/hallway), keep ONLY owner or vocative!
            owner_turns = [t for t in turns_in if t["role"] == "owner"]
            voc_turns = [t for t in turns_in if detect_direct_clover_vocative_0b(t["text"])[0]]
            chosen_turns = voc_turns or owner_turns

            if not chosen_turns:
                # Another voice spoke in the background without addressing Clover -> SILENT_OBSERVE (zero interruption!)
                ctx_blk = self._format_context_unlocked(st)
                return AttentionDecision(
                    action=DECISION_SILENT_OBSERVE,
                    state=STATE_FOCUS_1ON1,
                    ui_badge_text=f"Attending to {st.primary_speaker} · side voice ignored",
                    ui_badge_kind="focus",
                    primary_speaker=st.primary_speaker,
                    speakers_seen=distinct_humans_60s,
                    score=0.12,
                    reason="unaddressed_background_speaker_ignored",
                    effective_transcript=self._format_turns_text(turns_in),
                    meeting_context_block=ctx_blk,
                )

            # Even for the primary speaker, if they mention Clover purely in 3rd person to someone else ("tell Clover later")
            # while addressing another name, stay politely silent!
            eff_text = " ".join(t["text"] for t in chosen_turns).strip()
            eff_spk = chosen_turns[-1]["speaker"]
            if is_3p and not is_voc and addressed_other_human:
                ctx_blk = self._format_context_unlocked(st)
                return AttentionDecision(
                    action=DECISION_SILENT_OBSERVE,
                    state=STATE_FOCUS_1ON1,
                    ui_badge_text=f"Observing quietly · {eff_spk}",
                    ui_badge_kind="observe",
                    primary_speaker=st.primary_speaker,
                    speakers_seen=distinct_humans_60s,
                    score=0.20,
                    reason="owner_speaking_to_other_human_3p",
                    effective_transcript=eff_text,
                    meeting_context_block=ctx_blk,
                )

            p_1on1 = 0.85 + (0.10 if secs_since_clover <= 15.0 else 0.0) + (0.04 if is_voc else 0.0)
            st.engaged_speaker = eff_spk
            st.engaged_until_ts = now + self.followup_window_sec
            st.history[-1].responded = True
            ctx_blk = self._format_context_unlocked(st)
            return AttentionDecision(
                action=DECISION_RESPOND,
                state=STATE_FOCUS_1ON1,
                ui_badge_text=f"Attending to {eff_spk} · 1-on-1",
                ui_badge_kind="focus",
                primary_speaker=eff_spk,
                speakers_seen=distinct_humans_60s,
                score=round(min(0.99, p_1on1), 3),
                reason="1on1_attended_speaker",
                effective_transcript=eff_text if len(distinct_humans_60s) <= 1 else f"[{eff_spk}]: {eff_text}",
                meeting_context_block=ctx_blk if len(distinct_humans_60s) >= 2 else "",
            )

    @staticmethod
    def _format_turns_text(turns: list[dict[str, Any]]) -> str:
        return "\n".join(f"[{t['speaker']}]: {t['text']}" for t in turns if t.get("text"))

    @staticmethod
    def _format_context_unlocked(st: _SessionAttentionState, max_turns: int = 16) -> str:
        recent = [u for u in list(st.history)[-max_turns:] if u.role != "clover"]
        if not recent:
            return ""
        lines = ["[Live Room & Meeting Observation Memory (who said what so far):"]
        for u in recent:
            lines.append(f"  - [{u.speaker} ({u.tone}, {u.language})]: {u.text}")
        lines.append("]")
        return "\n".join(lines)
