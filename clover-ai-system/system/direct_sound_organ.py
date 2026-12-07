"""Zero-ASR Native Direct Sound Understanding Organ (`direct_sound_organ.py`).

Implements Santhosh's foundational auditory design principle:
  "Transcribe itself is not right — sound should be understood in its core, not using text or words."

Architecture:
  1. `parse_omni_sound_response_0b`:
     Deterministically parses the `Qwen2.5-Omni` Thinker single-pass JSON perception header + direct
     spoken reply (with graceful plain-text fallback), snaps phonetic companion names (`"Santos"` ->
     `"Santhosh"`), preserves Tamil (`தமிழ்`) / Tanglish script, and canonicalizes `sound_events`,
     `tone_and_emotion`, `language`, and `needs_tools`.
  2. `build_coordinator_sound_perception_prompt_0b`:
     Formats a holistic **Direct Sound Perception Envelope** for `Qwen4-35B-A3B` Coordinator turns
     (when `needs_tools == True` or deep multi-tool reasoning is active) uniting vocal meaning,
     `tone_and_emotion`, `sound_events`, `0B` acoustic physics (`F0`, `HNR`, `arousal`), and
     `NatureLM-audio-HG4` bioacoustic interpretation when animal audio is present.
  3. `DirectSoundSenseOrgan`:
     Lazily loads `OmniDirectSoundHG4Engine` on the designated GPU (`cuda:1` = physical GPU 3),
     computes `extract_bioacoustic_physics_0b` + `AST-AudioSet` event telemetry, and triggers
     `NatureLMAudioHG4Engine` automatically whenever `"animal"` is in `sound_events` or
     `AST-AudioSet` detects animal audio `>= 0.20` — with **ZERO ASR pre-transcription**.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from .multilingual_indic_voice import apply_companion_name_lexicon_0b, has_tamil_script_0b, resample_linear_1d
from .sense_bioacoustic import classify_bioacoustic_events, extract_bioacoustic_physics_0b
from .sense_hear_speak import write_wav_pcm16_0b

_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_THINK_BLOCK_RE = re.compile(r"^\s*<think>[\s\S]*?</think>\s*", re.IGNORECASE)
_LEADING_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*", re.IGNORECASE)
_CLOSING_CODE_FENCE_RE = re.compile(r"^\s*```\s*")

_CANONICAL_TONES: frozenset[str] = frozenset(
    {
        "calm",
        "warm",
        "excited",
        "hesitant",
        "laughing",
        "sighing",
        "whispering",
        "frustrated",
        "curious",
    }
)

_TONE_SYNONYM_MAP: dict[str, str] = {
    "neutral": "calm",
    "relaxed": "calm",
    "steady": "calm",
    "friendly": "warm",
    "happy": "warm",
    "cheerful": "warm",
    "joyful": "excited",
    "enthusiastic": "excited",
    "energetic": "excited",
    "unsure": "hesitant",
    "uncertain": "hesitant",
    "nervous": "hesitant",
    "amused": "laughing",
    "chuckling": "laughing",
    "giggling": "laughing",
    "tired": "sighing",
    "weary": "sighing",
    "exhausted": "sighing",
    "relieved": "sighing",
    "soft": "whispering",
    "quiet": "whispering",
    "hushed": "whispering",
    "whisper": "whispering",
    "annoyed": "frustrated",
    "stressed": "frustrated",
    "upset": "frustrated",
    "inquisitive": "curious",
    "questioning": "curious",
}

_CANONICAL_SOUND_EVENTS: frozenset[str] = frozenset(
    {
        "speech",
        "laughter",
        "sigh",
        "cough",
        "music",
        "animal",
        "ambient_noise",
    }
)

_EVENT_SYNONYM_MAP: dict[str, str] = {
    "voice": "speech",
    "talking": "speech",
    "speaking": "speech",
    "conversation": "speech",
    "whisper": "speech",
    "whispering": "speech",
    "laugh": "laughter",
    "laughing": "laughter",
    "chuckle": "laughter",
    "giggle": "laughter",
    "sighing": "sigh",
    "exhale": "sigh",
    "groan": "sigh",
    "yawn": "sigh",
    "coughing": "cough",
    "throat_clearing": "cough",
    "throat_clear": "cough",
    "sneeze": "cough",
    "singing": "music",
    "song": "music",
    "instrument": "music",
    "melody": "music",
    "bird": "animal",
    "chirp": "animal",
    "dog": "animal",
    "bark": "animal",
    "cat": "animal",
    "meow": "animal",
    "purr": "animal",
    "rooster": "animal",
    "crow": "animal",
    "bioacoustic": "animal",
    "wildlife": "animal",
    "noise": "ambient_noise",
    "background": "ambient_noise",
    "background_noise": "ambient_noise",
    "wind": "ambient_noise",
    "rain": "ambient_noise",
    "silence": "ambient_noise",
}


def _coerce_bool_0b(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val or "").strip().lower()
    return s in {"true", "1", "yes", "y"}


def _normalize_tone_0b(raw_tone: Any, fallback_text: str = "") -> str:
    tokens = re.findall(r"[a-z_]+", str(raw_tone or "").strip().lower())
    for tok in tokens:
        if tok in _CANONICAL_TONES:
            return tok
        if tok in _TONE_SYNONYM_MAP:
            return _TONE_SYNONYM_MAP[tok]

    low_fb = fallback_text.lower()
    if any(w in low_fb for w in ("haha", "hehe", "laugh")):
        return "laughing"
    if "sigh" in low_fb:
        return "sighing"
    if "whisper" in low_fb:
        return "whispering"
    return "calm"


def _normalize_sound_events_0b(raw_events: Any, tone: str, language: str, has_verbal: bool) -> list[str]:
    items: list[str]
    if isinstance(raw_events, str):
        items = [p.strip() for p in re.split(r"[,;|/]+", raw_events) if p.strip()]
    elif isinstance(raw_events, (list, tuple, set)):
        items = [str(x).strip() for x in raw_events if str(x).strip()]
    else:
        items = []

    out: list[str] = []
    for raw in items:
        key = re.sub(r"[\s\-]+", "_", raw.lower()).strip("_")
        mapped = key if key in _CANONICAL_SOUND_EVENTS else _EVENT_SYNONYM_MAP.get(key, "")
        if not mapped:
            for sub_kw, sub_target in _EVENT_SYNONYM_MAP.items():
                if sub_kw in key:
                    mapped = sub_target
                    break
        if mapped and mapped not in out:
            out.append(mapped)

    if tone == "laughing" and "laughter" not in out:
        out.append("laughter")
    elif tone == "sighing" and "sigh" not in out:
        out.append("sigh")

    if not out:
        if language != "non_speech" and has_verbal:
            out.append("speech")
        else:
            out.append("ambient_noise")
    return out


def _normalize_language_0b(raw_lang: Any, sample_texts: tuple[str, ...]) -> str:
    combined = " ".join(t for t in sample_texts if t)
    has_ta = has_tamil_script_0b(combined)
    has_lat = bool(_LATIN_WORD_RE.search(combined))

    s = str(raw_lang or "").strip().lower()
    if s in {"non_speech", "nonspeech", "none", "non-speech", "silent", "animal", "sfx"}:
        return "non_speech"
    if s in {"mixed", "tanglish", "ta+en", "en+ta", "code-switched"}:
        return "mixed"
    if s in {"ta", "tam", "tamil", "ta-in", "ta_in"}:
        return "ta"
    if s in {"en", "eng", "english", "en-in", "en_in", "en-us"}:
        if has_ta:
            return "mixed" if has_lat else "ta"
        return "en"

    if has_ta and has_lat:
        return "mixed"
    if has_ta:
        return "ta"
    if has_lat:
        return "en"
    return "non_speech"


def _extract_leading_json_and_tail_0b(raw_output: str) -> tuple[dict[str, Any] | None, str]:
    txt = _THINK_BLOCK_RE.sub("", str(raw_output or "")).strip()
    if not txt:
        return None, ""

    stripped = _LEADING_CODE_FENCE_RE.sub("", txt, count=1)
    brace_idx = stripped.find("{")
    if brace_idx != -1 and brace_idx <= 24:
        candidate = stripped[brace_idx:]
        try:
            obj, end_idx = json.JSONDecoder().raw_decode(candidate)
            if isinstance(obj, dict):
                tail = candidate[end_idx:]
                tail = _CLOSING_CODE_FENCE_RE.sub("", tail, count=1).strip()
                return obj, tail
        except json.JSONDecodeError:
            # Handle single-line JSON header if braces inside tail confused raw_decode
            first_line, _, rest = candidate.partition("\n")
            first_clean = first_line.strip().rstrip("`").strip()
            try:
                obj2 = json.loads(first_clean)
                if isinstance(obj2, dict):
                    tail2 = _CLOSING_CODE_FENCE_RE.sub("", rest, count=1).strip()
                    return obj2, tail2
            except json.JSONDecodeError:
                pass
    return None, txt


_CHAT_TURN_LEAK_STOP_MARKERS: tuple[str, ...] = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|im_start|>",
    "\nHuman:",
    "Human:",
    "\nUser:",
    "<tool_call>",
)


def _strip_chat_turn_leakage_0b(text: str) -> str:
    s = str(text or "")
    if not s:
        return ""
    cut = -1
    for m in _CHAT_TURN_LEAK_STOP_MARKERS:
        pos = s.find(m)
        if pos != -1 and (cut == -1 or pos < cut):
            cut = pos
    if cut != -1:
        s = s[:cut]
    return s.strip()


def parse_omni_sound_response_0b(
    raw_model_output: str,
    *,
    companion_names: tuple[str, ...] = ("Santhosh", "Kolathur", "Chennai", "Clover"),
) -> dict[str, Any]:
    """Deterministically parse Omni JSON sound header + direct reply (with graceful plain-text fallback)."""
    raw_str = _strip_chat_turn_leakage_0b(raw_model_output)
    if not raw_str:
        return {
            "heard_summary": "",
            "direct_reply": "",
            "tone_and_emotion": "calm",
            "sound_events": ["ambient_noise"],
            "language": "non_speech",
            "needs_tools": False,
            "needs_workspace_or_web_tools": False,
            "parsed_json": False,
        }

    hdr_obj, tail_reply = _extract_leading_json_and_tail_0b(raw_str)
    names_tuple = tuple(companion_names or ())

    if hdr_obj is not None:
        raw_summary = str(
            hdr_obj.get("heard_summary")
            or hdr_obj.get("summary")
            or hdr_obj.get("meaning")
            or ""
        ).strip()
        raw_reply = tail_reply or str(hdr_obj.get("direct_reply") or hdr_obj.get("reply") or "").strip()

        heard_summary = apply_companion_name_lexicon_0b(raw_summary, names_tuple)
        direct_reply = apply_companion_name_lexicon_0b(raw_reply, names_tuple)
        if not heard_summary and direct_reply:
            heard_summary = "Direct audio cue understood by Clover"

        tone = _normalize_tone_0b(
            hdr_obj.get("tone_and_emotion") or hdr_obj.get("emotion") or hdr_obj.get("tone"),
            fallback_text=f"{heard_summary} {direct_reply}",
        )
        lang = _normalize_language_0b(hdr_obj.get("language"), (heard_summary, direct_reply))
        events = _normalize_sound_events_0b(
            hdr_obj.get("sound_events") if "sound_events" in hdr_obj else hdr_obj.get("events"),
            tone=tone,
            language=lang,
            has_verbal=bool(heard_summary or direct_reply),
        )
        needs_raw = (
            hdr_obj["needs_workspace_or_web_tools"]
            if "needs_workspace_or_web_tools" in hdr_obj
            else hdr_obj.get("needs_tools", False)
        )
        needs_tools = _coerce_bool_0b(needs_raw)
        return {
            "heard_summary": heard_summary,
            "direct_reply": direct_reply,
            "tone_and_emotion": tone,
            "sound_events": events,
            "language": lang,
            "needs_tools": needs_tools,
            "needs_workspace_or_web_tools": needs_tools,
            "parsed_json": True,
        }

    # Plain-text fallback when the model answered directly without emitting the JSON header
    direct_reply = apply_companion_name_lexicon_0b(raw_str, names_tuple)
    tone = _normalize_tone_0b("", fallback_text=direct_reply)
    lang = _normalize_language_0b("", (direct_reply,))
    events = _normalize_sound_events_0b([], tone=tone, language=lang, has_verbal=bool(direct_reply))
    heard_summary = "Spoken/acoustic turn perceived directly (plain-reply fallback)"
    return {
        "heard_summary": heard_summary,
        "direct_reply": direct_reply,
        "tone_and_emotion": tone,
        "sound_events": events,
        "language": lang,
        "needs_tools": False,
        "needs_workspace_or_web_tools": False,
        "parsed_json": False,
    }


def build_coordinator_sound_perception_prompt_0b(
    sound_pkt: dict[str, Any],
    bio_pkt: dict[str, Any] | None = None,
) -> str:
    """Format a holistic Direct Sound Perception Envelope for `Qwen4-35B-A3B` Coordinator turns."""
    pkt = dict(sound_pkt or {})
    bio = dict(bio_pkt or pkt.get("bioacoustic") or {})

    heard_summary = str(pkt.get("heard_summary") or "Direct acoustic signal perceived").strip()
    tone = str(pkt.get("tone_and_emotion") or "calm").strip()
    lang = str(pkt.get("language") or "en").strip()
    events_raw = pkt.get("sound_events") or ["speech"]
    events = [str(e).strip() for e in events_raw if str(e).strip()] if isinstance(events_raw, (list, tuple)) else [str(events_raw)]
    needs_tools = bool(pkt.get("needs_tools") or pkt.get("needs_workspace_or_web_tools"))

    acoustics = dict(bio.get("acoustics") or pkt.get("acoustics") or {})
    f0_hz = float(acoustics.get("f0_hz") or 0.0)
    hnr_db = float(acoustics.get("hnr_db") or 0.0)
    rms_db = float(acoustics.get("rms_db") or -80.0)
    arousal = str(acoustics.get("arousal") or "low_calm")
    calls_per_sec = float(acoustics.get("calls_per_sec") or 0.0)
    centroid_hz = float(acoustics.get("spectral_centroid_hz") or 0.0)

    lines: list[str] = [
        "[Direct Sound Perception Envelope — Zero-ASR Native Audio]",
        f"- Perceived Meaning / Event Summary: {heard_summary}",
        f"- Delivery & Affect: tone_and_emotion={tone} | sound_events={', '.join(events)} | language={lang} | needs_tools={needs_tools}",
        (
            f"- Physical Acoustics (0B): F0={f0_hz:.1f} Hz, HNR={hnr_db:.1f} dB, "
            f"RMS={rms_db:.1f} dBFS, centroid={centroid_hz:.1f} Hz, cadence={calls_per_sec:.2f}/s, arousal={arousal}"
        ),
    ]

    omni_draft = str(pkt.get("direct_reply") or "").strip()
    if omni_draft:
        lines.append(f"- Omni Auditory Intuitive Draft: {omni_draft}")

    naturelm_caption = str(
        bio.get("naturelm_interpretation") or pkt.get("naturelm_interpretation") or ""
    ).strip()
    has_animal = ("animal" in events) or bool(bio.get("detected")) or bool(naturelm_caption)
    if has_animal:
        taxon = str(bio.get("taxon") or "Animal / Bioacoustic source").strip()
        conf = float(bio.get("taxon_confidence") or 0.0)
        call_type = str(bio.get("call_type") or "vocalization").strip()
        ctx_hint = str(bio.get("context_hint") or "").strip()
        bio_parts = [f"taxon={taxon} (conf={conf:.2f})", f"call_type={call_type}"]
        if ctx_hint:
            bio_parts.append(f"ethological_context={ctx_hint}")
        lines.append(f"- Bioacoustic Classification (AST-AudioSet): {'; '.join(bio_parts)}")
        if naturelm_caption:
            lines.append(f"- NatureLM-audio-HG4 Interpretation: {naturelm_caption}")
        lines.append(
            "- Bioacoustic Epistemic Rule: Ground animal interpretation in measured acoustics, species/call type, "
            "and behavioral context — never fabricate literal quoted human sentences for an animal."
        )

    lines.append(
        "- Coordinator Guidance: Respond naturally in the speaker's language (Tamil தமிழ், English, or Tanglish), "
        "attuning to how it sounded (sighs, laughter, whispering, warmth, hesitation, or animal/ambient sounds) "
        "and execute workspace/web tools if needed."
    )
    return "\n".join(lines)


def _parse_cuda_device_index(device: str | int) -> tuple[str, int]:
    if isinstance(device, int):
        return (f"cuda:{device}" if device >= 0 else "cpu"), max(0, device)
    dev_s = str(device or "cuda:1").strip().lower()
    if dev_s.startswith("cuda:"):
        idx = int(dev_s.split(":", 1)[1])
        return dev_s, idx
    if dev_s == "cuda":
        return "cuda:0", 0
    return "cpu", 0


def _ensure_media_models_on_sys_path() -> Path:
    media_dir = Path(__file__).resolve().parents[1] / "src" / "models" / "media"
    for cand in (
        media_dir,
        Path("/workspace/clover-framework/clover-ai-system/src/models/media"),
        Path("/workspace/clover-ai-system/src/models/media"),
    ):
        if cand.is_dir():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            return cand
    return media_dir


class DirectSoundSenseOrgan:
    """Zero-ASR Native Direct Sound Organ (`OmniDirectSoundHG4Engine` + `0B` Bioacoustics + `NatureLM-HG4`)."""

    def __init__(
        self,
        *,
        device: str | int = "cuda:1",
        omni_model_dir: str | Path = "/workspace/models/qwen2.5-omni-thinker-hg4",
        omni_repo_id: str = "Qwen/Qwen2.5-Omni-3B",
        use_hg4: bool = True,
        enable_talker: bool = True,
        speaker: str = "Chelsie",
        naturelm_model_dir: str | Path = "/workspace/models/naturelm-audio-hg4",
        ast_model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
        animal_ast_threshold: float = 0.20,
        companion_names: tuple[str, ...] = ("Santhosh", "Kolathur", "Chennai", "Clover"),
        omni_engine: Any | None = None,
        naturelm_engine: Any | None = None,
        ast_classifier: Any | None = None,
        voice_organ: Any | None = None,
        enable_ast_classifier: bool = True,
    ) -> None:
        self.device_str, self.dev_idx = _parse_cuda_device_index(device)
        self.omni_model_dir = Path(omni_model_dir)
        self.omni_repo_id = str(omni_repo_id)
        self.use_hg4 = bool(use_hg4)
        self.enable_talker = bool(enable_talker)
        self.speaker = str(speaker or "Chelsie")
        self.naturelm_model_dir = Path(naturelm_model_dir)
        self.ast_model_id = str(ast_model_id)
        self.animal_ast_threshold = float(animal_ast_threshold)
        self.companion_names = tuple(companion_names)

        self._omni_engine = omni_engine
        self._naturelm_engine = naturelm_engine
        self._ast_classifier = ast_classifier
        self._voice_organ = voice_organ
        self._ast_load_attempted = ast_classifier is not None or not enable_ast_classifier
        self._naturelm_load_attempted = naturelm_engine is not None

    def _get_omni_engine(self) -> Any:
        if self._omni_engine is None:
            _ensure_media_models_on_sys_path()
            from convert_omni_audio_hg4 import OmniDirectSoundHG4Engine  # type: ignore[import-not-found]

            self._omni_engine = OmniDirectSoundHG4Engine(
                self.omni_model_dir,
                repo_id=self.omni_repo_id,
                dev=self.dev_idx,
                use_hg4=self.use_hg4,
                enable_talker=self.enable_talker,
                speaker=self.speaker,
            )
        return self._omni_engine

    def _get_ast_classifier(self) -> Any | None:
        if not self._ast_load_attempted:
            self._ast_load_attempted = True
            try:
                import torch
                from transformers import pipeline

                pipe_dev = self.dev_idx if (self.device_str.startswith("cuda") and torch.cuda.is_available()) else -1
                self._ast_classifier = pipeline(
                    "audio-classification",
                    model=self.ast_model_id,
                    device=pipe_dev,
                )
            except Exception:
                self._ast_classifier = None
        return self._ast_classifier

    def _get_naturelm_engine(self) -> Any | None:
        if not self._naturelm_load_attempted:
            self._naturelm_load_attempted = True
            hgpack = self.naturelm_model_dir / "llama_merged_hg4.hgpack"
            if os.path.isfile(hgpack):
                try:
                    _ensure_media_models_on_sys_path()
                    from convert_naturelm_audio_hg4 import NatureLMAudioHG4Engine  # type: ignore[import-not-found]

                    self._naturelm_engine = NatureLMAudioHG4Engine(
                        self.naturelm_model_dir,
                        dev=self.dev_idx,
                    )
                except Exception:
                    self._naturelm_engine = None
        return self._naturelm_engine

    def understand_raw_audio(
        self,
        pcm: np.ndarray,
        sample_rate: int = 16000,
        *,
        context_hint: str = "",
        direct_reply_mode: bool = True,
        extra_hotwords: list[str] | tuple[str, ...] = (),
        hear_mode: str = "all_sounds",
        generate_speech: bool = True,
        speaker: str = "",
    ) -> dict[str, Any]:
        """Perceive raw audio directly (ZERO ASR) + internal-state speech (`Talker -> Token2Wav`) + `0B` bioacoustics."""
        t0 = time.perf_counter()
        eff_speaker = str(speaker or self.speaker or "Chelsie")
        hm_norm = str(hear_mode or "all_sounds").strip().lower().replace("-", "_").replace(" ", "_")
        allow_world_animals = hm_norm in ("all_sounds", "allsounds", "world_audio", "worldaudio", "world", "all", "omni")
        is_meeting_mode = hm_norm in ("meeting_room", "meetingroom", "meeting", "room", "zoom", "teams", "multi_speaker")
        _ensure_media_models_on_sys_path()
        from convert_omni_audio_hg4 import (  # type: ignore[import-not-found]
            detect_voice_tool_intent_0b,
            resample_audio_16k_mono,
        )

        sig_16k = resample_audio_16k_mono(pcm, sample_rate=int(sample_rate or 16000))
        acoustics = extract_bioacoustic_physics_0b(sig_16k, 16000)

        ast_clf = self._get_ast_classifier()
        if ast_clf is not None:
            bio_res = classify_bioacoustic_events(
                sig_16k,
                16000,
                ast_classifier=ast_clf,
                min_animal_score=self.animal_ast_threshold,
            )
            acoustics = bio_res.get("acoustics") or acoustics
        else:
            bio_res = {"detected": False, "acoustics": acoustics}

        merged_names = tuple(
            dict.fromkeys(str(n).strip() for n in (*self.companion_names, *(extra_hotwords or ())) if str(n).strip())
        )
        vocab_hint = f"Companion vocabulary: {', '.join(merged_names)}." if merged_names else ""
        full_hint = f"{context_hint.strip()} {vocab_hint}".strip()

        omni_eng = self._get_omni_engine()
        if generate_speech and hasattr(omni_eng, "perceive_and_speak_from_states"):
            omni_out = omni_eng.perceive_and_speak_from_states(
                sig_16k,
                context_hint=full_hint,
                generate_speech=True,
                speaker=eff_speaker,
                sample_rate=16000,
                direct_reply_mode=direct_reply_mode,
            )
        else:
            try:
                omni_out = omni_eng.understand_raw_audio(
                    sig_16k,
                    sample_rate=16000,
                    context_hint=full_hint,
                    direct_reply_mode=direct_reply_mode,
                    generate_speech=bool(generate_speech),
                    speaker=eff_speaker,
                )
            except TypeError:
                omni_out = omni_eng.understand_raw_audio(
                    sig_16k,
                    sample_rate=16000,
                    context_hint=full_hint,
                    direct_reply_mode=direct_reply_mode,
                )

        # Normalize either raw string output or structured dict via `parse_omni_sound_response_0b`
        spoken_wav_b64 = ""
        spoken_sr = 0
        speech_from_states = False
        speech_mode = "text_only"
        voice_engine = ""
        omni_needs_tools = False
        if isinstance(omni_out, str):
            parsed = parse_omni_sound_response_0b(omni_out, companion_names=merged_names)
            converter_id = "qwen2.5-omni-thinker-hg4-16r"
        elif isinstance(omni_out, dict):
            spoken_wav_b64 = str(omni_out.get("spoken_wav_base64") or "")
            spoken_sr = int(omni_out.get("spoken_sample_rate") or (24000 if spoken_wav_b64 else 0))
            speech_from_states = bool(omni_out.get("speech_from_internal_states", False) and spoken_wav_b64)
            speech_mode = str(
                omni_out.get("speech_mode")
                or ("omni_talker_internal_states" if speech_from_states else "text_only")
            )
            voice_engine = str(
                omni_out.get("voice_engine")
                or ("qwen2.5-omni-talker-internal-states" if speech_from_states else "")
            )
            omni_needs_tools = bool(
                omni_out.get("needs_tools") or omni_out.get("needs_workspace_or_web_tools")
            )
            if "raw_model_output" in omni_out:
                parsed = parse_omni_sound_response_0b(str(omni_out["raw_model_output"]), companion_names=merged_names)
            else:
                synth_hdr = json.dumps(
                    {
                        "heard_summary": omni_out.get("heard_summary", ""),
                        "tone_and_emotion": omni_out.get("tone_and_emotion", "calm"),
                        "sound_events": omni_out.get("sound_events", ["speech"]),
                        "language": omni_out.get("language", "en"),
                        "needs_workspace_or_web_tools": omni_needs_tools,
                    },
                    ensure_ascii=False,
                )
                synth_raw = f"{synth_hdr}\n{omni_out.get('direct_reply') or omni_out.get('reply_text') or ''}".strip()
                parsed = parse_omni_sound_response_0b(synth_raw, companion_names=merged_names)
            converter_id = str(omni_out.get("converter_id") or "qwen2.5-omni-thinker-hg4-16r")
        else:
            parsed = parse_omni_sound_response_0b(str(omni_out or ""), companion_names=merged_names)
            converter_id = "qwen2.5-omni-thinker-hg4-16r"

        reply_text = str(parsed["direct_reply"] or "").strip()
        if has_tamil_script_0b(reply_text):
            spoken_wav_b64 = ""
            spoken_sr = 0
            speech_from_states = False
            speech_mode = "mms_tts_tam_required"
            voice_engine = "mms-tts-tam"

        needs_tools = (
            bool(parsed["needs_tools"])
            or omni_needs_tools
            or detect_voice_tool_intent_0b(reply_text, str(parsed["heard_summary"] or ""))
        )

        explicit_animal_ask = any(
            kw in f"{context_hint} {parsed['heard_summary']} {reply_text}".lower()
            for kw in ("animal", "bird", "dog", "cat", "bark", "chirp", "meow", "crow", "species", "bioacoustic", "naturelm")
        )
        enable_naturelm = allow_world_animals or explicit_animal_ask

        sound_events = list(parsed["sound_events"])
        if not enable_naturelm and "animal" in sound_events and len(sound_events) > 1:
            sound_events = [ev for ev in sound_events if ev != "animal"]
        ast_conf = float(bio_res.get("taxon_confidence") or 0.0)
        ast_animal_hit = enable_naturelm and bool(bio_res.get("detected")) and ast_conf >= self.animal_ast_threshold
        if ast_animal_hit and "animal" not in sound_events:
            sound_events.append("animal")

        naturelm_triggered = False
        naturelm_interpretation = ""
        if enable_naturelm and (("animal" in sound_events) or ast_animal_hit):
            nlm_eng = self._get_naturelm_engine()
            if nlm_eng is not None:
                try:
                    nlm_res = nlm_eng.analyze_animal_audio(
                        sig_16k,
                        16000,
                        query="What species, vocalization type, and behavioral context are in the audio? <AudioHere>",
                        max_new_tokens=96,
                    )
                    naturelm_interpretation = str(nlm_res.get("naturelm_interpretation") or "").strip()
                    if naturelm_interpretation:
                        bio_res["naturelm_interpretation"] = naturelm_interpretation
                        bio_res["naturelm_converter_id"] = str(nlm_res.get("converter_id") or "naturelm-audio-hg4-16r")
                        naturelm_triggered = True
                except Exception as exc:
                    bio_res["naturelm_error"] = str(exc)[:180]

        sound_pkt: dict[str, Any] = {
            "ok": True,
            "zero_asr": True,
            "hear_mode": "all_sounds" if allow_world_animals else ("meeting_room" if is_meeting_mode else "my_voice"),
            "converter_id": converter_id,
            "direct_reply": reply_text,
            "reply_text": reply_text,
            "heard_summary": parsed["heard_summary"],
            "tone_and_emotion": parsed["tone_and_emotion"],
            "sound_events": sound_events,
            "language": parsed["language"],
            "needs_tools": needs_tools,
            "spoken_wav_base64": spoken_wav_b64,
            "spoken_sample_rate": spoken_sr,
            "speech_from_internal_states": speech_from_states,
            "speech_mode": speech_mode,
            "voice_engine": voice_engine,
            "acoustics": acoustics,
            "bioacoustic": bio_res if enable_naturelm else {"detected": False, "acoustics": acoustics},
            "naturelm_triggered": naturelm_triggered,
            "naturelm_interpretation": naturelm_interpretation,
        }
        sound_pkt["coordinator_perception_prompt"] = build_coordinator_sound_perception_prompt_0b(
            sound_pkt,
            sound_pkt["bioacoustic"],
        )
        sound_pkt["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return sound_pkt

    def perceive_and_speak_from_states(
        self,
        pcm_16k: np.ndarray,
        context_hint: str = "",
        generate_speech: bool = True,
        speaker: str = "Chelsie",
        *,
        sample_rate: int = 16000,
        hear_mode: str = "all_sounds",
        extra_hotwords: list[str] | tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Perceive raw audio and generate 24 kHz speech directly from `Thinker` internal states `h_t`."""
        return self.understand_raw_audio(
            pcm_16k,
            sample_rate=sample_rate,
            context_hint=context_hint,
            extra_hotwords=extra_hotwords,
            hear_mode=hear_mode,
            generate_speech=generate_speech,
            speaker=speaker,
        )

    def speak_from_hidden_or_context(
        self,
        text_to_speak: str,
        audio_context_16k: np.ndarray | None = None,
        *,
        speaker: str = "Chelsie",
        tamil_voice_router: Any | None = None,
    ) -> dict[str, Any]:
        """Vocalize `text_to_speak` conditioned on `audio_context_16k` via `Omni Talker`,
        deferring Tamil script `[\\u0B80-\\u0BFF]` to `mms-tts-tam`.
        """
        clean_txt = str(text_to_speak or "").strip()
        if has_tamil_script_0b(clean_txt):
            if tamil_voice_router is not None and hasattr(tamil_voice_router, "synthesize_clauses"):
                from .sense_hear_speak import write_wav_pcm16_0b
                import base64

                out = tamil_voice_router.synthesize_clauses(clean_txt)
                sr_ta = int(out.get("sample_rate") or 16000)
                wav_b = write_wav_pcm16_0b(out["audio"], sample_rate=sr_ta)
                return {
                    "ok": True,
                    "defer_to_tamil_tts": True,
                    "language": "ta",
                    "voice_engine": str(out.get("converter_id") or "mms-tts-tam"),
                    "spoken_wav_base64": base64.b64encode(wav_b).decode("ascii"),
                    "spoken_sample_rate": sr_ta,
                    "speech_from_internal_states": False,
                    "speech_mode": "mms_tts_tam",
                    "reply_text": clean_txt,
                }
            return {
                "ok": False,
                "defer_to_tamil_tts": True,
                "reason": "tamil_script_requires_mms_tts_tam",
                "language": "ta",
                "voice_engine": "mms-tts-tam",
                "spoken_wav_base64": "",
                "spoken_sample_rate": 0,
                "speech_from_internal_states": False,
            }

        omni_eng = self._get_omni_engine()
        if hasattr(omni_eng, "speak_from_hidden_or_context"):
            return omni_eng.speak_from_hidden_or_context(
                clean_txt,
                audio_context_16k=audio_context_16k,
                speaker=speaker or self.speaker,
            )
        return {
            "ok": False,
            "defer_to_tamil_tts": False,
            "reason": "speak_from_hidden_or_context_unavailable",
            "spoken_wav_base64": "",
            "spoken_sample_rate": 0,
            "speech_from_internal_states": False,
        }

    def stream_direct_sound_clauses(
        self,
        pcm: np.ndarray,
        sample_rate: int = 16000,
        *,
        context_hint: str = "",
        extra_hotwords: list[str] | tuple[str, ...] = (),
        hear_mode: str = "my_voice",
        voice_organ: Any | None = None,
        style_hint: str = "",
        min_clause_chars: int = 10,
        max_clause_chars: int = 60,
        max_new_tokens: int = 160,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Sub-`400 ms` clause-streamed Direct Sound perception + immediate TTS (`Thinker-HG4` ONLY, `0` `Token2WavDiT`).

        Streams `Thinker-HG4` tokens over the raw `16 kHz` waveform (`zero_asr=True`), splits at the first
        natural short clause boundary (`>= 24` chars ending in `, . ! ? ; : — \\n`, or `>= 60` chars),
        synthesizes each clause immediately via warm `MultilingualIndicVoiceRouter` (`Kokoro-82M` `~70 ms`
        English / `mms-tts-tam` `~90 ms` Tamil `தமிழ்`), and yields `audio_clause` events on the fly!
        """
        t0 = time.perf_counter()
        hm_norm = str(hear_mode or "my_voice").strip().lower().replace("-", "_").replace(" ", "_")
        allow_world_animals = hm_norm in ("all_sounds", "allsounds", "world_audio", "worldaudio", "world", "all", "omni")
        is_meeting_stream = hm_norm in ("meeting_room", "meetingroom", "meeting", "room", "zoom", "teams", "multi_speaker")

        _ensure_media_models_on_sys_path()
        from convert_omni_audio_hg4 import (  # type: ignore[import-not-found]
            StreamingClauseSplitter,
            detect_voice_tool_intent_0b,
            resample_audio_16k_mono,
        )

        sig_16k = resample_audio_16k_mono(pcm, sample_rate=int(sample_rate or 16000))
        acoustics = extract_bioacoustic_physics_0b(sig_16k, 16000)

        bio_hint = ""
        if allow_world_animals:
            ast_clf = self._get_ast_classifier()
            bio_res_s: dict[str, Any] = {"detected": False}
            if ast_clf is not None:
                try:
                    bio_res_s = classify_bioacoustic_events(
                        sig_16k,
                        16000,
                        ast_classifier=ast_clf,
                        min_animal_score=self.animal_ast_threshold,
                    )
                except Exception:
                    bio_res_s = {"detected": False}
            f0_now = float(acoustics.get("f0_hz") or 0.0)
            is_animal_or_non_speech = bool(bio_res_s.get("detected")) or f0_now >= 480.0
            if is_animal_or_non_speech:
                nlm_cap_s = ""
                nlm_eng_s = self._get_naturelm_engine()
                if nlm_eng_s is not None:
                    try:
                        nlm_r = nlm_eng_s.analyze_animal_audio(
                            sig_16k,
                            16000,
                            query="What species, vocalization type, and behavioral context are in the audio? <AudioHere>",
                            max_new_tokens=72,
                        )
                        nlm_cap_s = str(nlm_r.get("naturelm_interpretation") or "").strip()
                    except Exception:
                        nlm_cap_s = ""
                taxon_s = str(bio_res_s.get("primary_taxon") or ("high-frequency avian/bioacoustic call" if f0_now >= 480.0 else "ambient sound"))
                bio_hint = (
                    f"[World/Bioacoustic Sound Heard: classification={taxon_s}; "
                    f"NatureLM={nlm_cap_s or 'rapid tonal vocalization'}; "
                    f"F0={f0_now:.0f} Hz, cadence={float(acoustics.get('calls_per_sec') or 0.0):.1f}/s, "
                    f"arousal={acoustics.get('arousal', 'moderate')}. Describe what this animal or sound is expressing!]"
                )

        merged_names = tuple(
            dict.fromkeys(str(n).strip() for n in (*self.companion_names, *(extra_hotwords or ())) if str(n).strip())
        )
        vocab_hint = f"Companion vocabulary: {', '.join(merged_names)}." if merged_names else ""
        full_hint = " ".join(p for p in (context_hint.strip(), bio_hint, vocab_hint) if p).strip()

        eff_voice = voice_organ if voice_organ is not None else self._voice_organ

        def _synth_cb(clause_text: str, _lang: str) -> tuple[str, int, str]:
            if eff_voice is None:
                return "", 0, ""
            wav_b64, sr_out, eng_id, _aud = synthesize_voice_clause_fast(
                clause_text,
                eff_voice,
                style_hint=style_hint,
            )
            return wav_b64, sr_out, eng_id

        omni_eng = self._get_omni_engine()
        done_pkt: dict[str, Any] | None = None

        if hasattr(omni_eng, "stream_direct_sound_clauses"):
            for evt in omni_eng.stream_direct_sound_clauses(
                sig_16k,
                sample_rate=16000,
                context_hint=full_hint,
                max_new_tokens=max_new_tokens,
                min_clause_chars=min_clause_chars,
                max_clause_chars=max_clause_chars,
                clause_synthesizer=_synth_cb if eff_voice is not None else None,
                companion_names=merged_names,
                cancel_event=cancel_event,
            ):
                if evt.get("event") == "done":
                    done_pkt = dict(evt)
                else:
                    yield evt
        else:
            # Fallback if a lightweight stub in unit tests only implements `understand_raw_audio`
            u_res = self.understand_raw_audio(
                sig_16k,
                sample_rate=16000,
                context_hint=context_hint,
                extra_hotwords=extra_hotwords,
                hear_mode=hear_mode,
                generate_speech=False,
            )
            splitter = StreamingClauseSplitter(min_clause_chars=min_clause_chars, max_clause_chars=max_clause_chars)
            raw_clauses = splitter.push(str(u_res.get("direct_reply") or "")) + splitter.flush()
            first_ttfa: float | None = None
            for idx, cl_txt in enumerate(raw_clauses):
                if cancel_event is not None and cancel_event.is_set():
                    break
                wav_b64, sr_out, eng_id = _synth_cb(cl_txt, "ta" if has_tamil_script_0b(cl_txt) else "en")
                now_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if first_ttfa is None:
                    first_ttfa = now_ms
                yield {
                    "event": "audio_clause",
                    "index": idx,
                    "text": cl_txt,
                    "language": "ta" if has_tamil_script_0b(cl_txt) else "en",
                    "wav_base64": wav_b64,
                    "sample_rate": sr_out,
                    "voice_engine": eng_id,
                    "ttfa_ms": first_ttfa,
                    "elapsed_ms": now_ms,
                    "needs_tools": bool(u_res.get("needs_tools")),
                    "zero_asr": True,
                }
            done_pkt = {
                "event": "done",
                **u_res,
                "clauses_emitted": len(raw_clauses),
                "ttfa_ms": first_ttfa if first_ttfa is not None else round((time.perf_counter() - t0) * 1000.0, 1),
            }

        if done_pkt is None:
            done_pkt = {"event": "done", "ok": True, "zero_asr": True}

        reply_text = str(done_pkt.get("direct_reply") or done_pkt.get("reply_text") or "").strip()
        heard_summary = str(done_pkt.get("heard_summary") or "").strip()
        needs_tools = bool(done_pkt.get("needs_tools")) or detect_voice_tool_intent_0b(
            reply_text,
            heard_summary,
            context_hint,
        )

        explicit_animal_ask = any(
            kw in f"{context_hint} {heard_summary} {reply_text}".lower()
            for kw in ("animal", "bird", "dog", "cat", "bark", "chirp", "meow", "crow", "species", "bioacoustic", "naturelm")
        )
        enable_naturelm = allow_world_animals or explicit_animal_ask
        bio_res: dict[str, Any] = {"detected": False, "acoustics": acoustics}
        sound_events = list(done_pkt.get("sound_events") or ["speech"])
        naturelm_triggered = False
        naturelm_interpretation = ""

        if enable_naturelm and (cancel_event is None or not cancel_event.is_set()):
            ast_clf = self._get_ast_classifier()
            if ast_clf is not None:
                bio_res = classify_bioacoustic_events(
                    sig_16k,
                    16000,
                    ast_classifier=ast_clf,
                    min_animal_score=self.animal_ast_threshold,
                )
                acoustics = bio_res.get("acoustics") or acoustics
            ast_conf = float(bio_res.get("taxon_confidence") or 0.0)
            ast_animal_hit = bool(bio_res.get("detected")) and ast_conf >= self.animal_ast_threshold
            if ast_animal_hit and "animal" not in sound_events:
                sound_events.append("animal")
            if ("animal" in sound_events) or ast_animal_hit:
                nlm_eng = self._get_naturelm_engine()
                if nlm_eng is not None:
                    try:
                        nlm_res = nlm_eng.analyze_animal_audio(
                            sig_16k,
                            16000,
                            query="What species, vocalization type, and behavioral context are in the audio? <AudioHere>",
                            max_new_tokens=96,
                        )
                        naturelm_interpretation = str(nlm_res.get("naturelm_interpretation") or "").strip()
                        if naturelm_interpretation:
                            bio_res["naturelm_interpretation"] = naturelm_interpretation
                            naturelm_triggered = True
                    except Exception as exc:
                        bio_res["naturelm_error"] = str(exc)[:180]
        elif not enable_naturelm and "animal" in sound_events and len(sound_events) > 1:
            sound_events = [ev for ev in sound_events if ev != "animal"]

        done_pkt.update(
            {
                "event": "done",
                "ok": True,
                "zero_asr": True,
                "hear_mode": "all_sounds" if allow_world_animals else ("meeting_room" if is_meeting_stream else "my_voice"),
                "needs_tools": needs_tools,
                "sound_events": sound_events,
                "acoustics": acoustics,
                "bioacoustic": bio_res,
                "naturelm_triggered": naturelm_triggered,
                "naturelm_interpretation": naturelm_interpretation,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        )
        done_pkt["coordinator_perception_prompt"] = build_coordinator_sound_perception_prompt_0b(
            done_pkt,
            bio_res,
        )
        yield done_pkt

    understand = understand_raw_audio
    perceive_sound = understand_raw_audio
    understand_sound = understand_raw_audio
    understand_sound_stream = stream_direct_sound_clauses


def synthesize_voice_clause_fast(
    clause_text: str,
    voice_organ: Any,
    *,
    style_hint: str = "",
) -> tuple[str, int, str, np.ndarray]:
    """Synthesize one short spoken clause immediately (`Kokoro-82M` `~70 ms` English / `mms-tts-tam` `~90 ms` Tamil).

    Prefers warm local GPU `mms_ta_model` (`facebook/mms-tts-tam`) for Tamil script `[\\u0B80-\\u0BFF]`
    so realtime streaming never blocks on external network TTS round-trips.
    """
    txt = str(clause_text or "").strip()
    if not txt or voice_organ is None:
        empty = np.zeros(0, dtype=np.float32)
        return "", 0, "", empty

    if callable(voice_organ) and not hasattr(voice_organ, "synthesize_clauses"):
        res_cb = voice_organ(txt)
        if isinstance(res_cb, dict):
            aud = np.asarray(res_cb.get("audio", ()), dtype=np.float32).reshape(-1)
            sr = int(res_cb.get("sample_rate") or 24000)
            cid = str(res_cb.get("converter_id") or "custom-voice")
            wb64 = str(res_cb.get("wav_base64") or "")
            if not wb64 and aud.size > 0:
                wb64 = base64.b64encode(write_wav_pcm16_0b(aud, sample_rate=sr)).decode("ascii")
            return wb64, sr, cid, aud

    # Fast local GPU path for pure Tamil clauses when `mms-tts-tam` VitsModel is warm on GPU
    mms_mod = getattr(voice_organ, "mms_ta_model", None)
    mms_tok = getattr(voice_organ, "mms_ta_tokenizer", None)
    prefer_local_mms = os.environ.get("CLOVER_REALTIME_ALLOW_EDGE_TTS", "0") != "1"
    if (
        prefer_local_mms
        and has_tamil_script_0b(txt)
        and not _LATIN_WORD_RE.search(txt)
        and mms_mod is not None
        and mms_tok is not None
    ):
        try:
            import torch

            dev = getattr(voice_organ, "device", "cpu")
            target_sr = int(getattr(voice_organ, "target_sr", 24000) or 24000)
            inputs = mms_tok(txt, return_tensors="pt").to(dev)
            with torch.inference_mode():
                wav = mms_mod(**inputs).waveform
            arr = wav.squeeze().cpu().to(torch.float32).numpy().reshape(-1)
            src_sr = int(getattr(mms_mod.config, "sampling_rate", 16000) or 16000)
            aud_24k = resample_linear_1d(arr, src_sr, target_sr)
            pk = float(np.max(np.abs(aud_24k))) if aud_24k.size else 0.0
            if pk > 1e-4:
                aud_24k = (aud_24k / pk) * 0.85
            wav_b = write_wav_pcm16_0b(aud_24k, sample_rate=target_sr)
            return base64.b64encode(wav_b).decode("ascii"), target_sr, "mms-tts-tam", aud_24k
        except Exception:
            pass

    try:
        out = voice_organ.synthesize_clauses(txt, style_hint=style_hint)
    except TypeError:
        out = voice_organ.synthesize_clauses(txt)
    aud_arr = np.asarray(out.get("audio", ()), dtype=np.float32).reshape(-1)
    sr_out = int(out.get("sample_rate") or 24000)
    conv_id = str(out.get("converter_id") or "multilingual-indic-voice")
    wav_bytes = write_wav_pcm16_0b(aud_arr, sample_rate=sr_out)
    return base64.b64encode(wav_bytes).decode("ascii"), sr_out, conv_id, aud_arr


def stream_text_clauses_to_voice(
    text_chunks: Iterable[str],
    voice_organ: Any,
    *,
    min_clause_chars: int = 10,
    max_clause_chars: int = 60,
    style_hint: str = "",
    companion_names: tuple[str, ...] = ("Santhosh", "Kolathur", "Chennai", "Clover"),
    cancel_event: threading.Event | None = None,
    webrtc_session: Any | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream arbitrary LLM text tokens (e.g. `Qwen4-35B` tool-turn reply) clause-by-clause into voice & WebRTC."""
    _ensure_media_models_on_sys_path()
    from convert_omni_audio_hg4 import StreamingClauseSplitter  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    splitter = StreamingClauseSplitter(min_clause_chars=min_clause_chars, max_clause_chars=max_clause_chars)
    names_tuple = tuple(companion_names or ())
    idx = 0
    first_ttfa_ms: float | None = None

    def _handle_clause(raw_cl: str) -> dict[str, Any]:
        nonlocal idx, first_ttfa_ms
        clean_cl = apply_companion_name_lexicon_0b(raw_cl, names_tuple)
        wav_b64, sr_out, conv_id, aud_arr = synthesize_voice_clause_fast(
            clean_cl,
            voice_organ,
            style_hint=style_hint,
        )
        if webrtc_session is not None and aud_arr.size > 0:
            webrtc_session.push_pcm_chunk(aud_arr, sample_rate=sr_out, flush=True)
        now_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if first_ttfa_ms is None:
            first_ttfa_ms = now_ms
        cur_i = idx
        idx += 1
        return {
            "event": "audio_clause",
            "index": cur_i,
            "text": clean_cl,
            "language": "ta" if has_tamil_script_0b(clean_cl) else "en",
            "wav_base64": wav_b64,
            "sample_rate": sr_out,
            "voice_engine": conv_id,
            "ttfa_ms": first_ttfa_ms,
            "elapsed_ms": now_ms,
        }

    for tok in text_chunks:
        if cancel_event is not None and cancel_event.is_set():
            break
        for cl in splitter.push(str(tok or "")):
            if cancel_event is not None and cancel_event.is_set():
                break
            yield _handle_clause(cl)

    if cancel_event is None or not cancel_event.is_set():
        for cl in splitter.flush():
            yield _handle_clause(cl)

