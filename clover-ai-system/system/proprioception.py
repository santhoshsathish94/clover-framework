"""Truthful Runtime Proprioception & Deterministic `0B` Embodied Self-Consistency Gate.

Keeps dynamic body/sense telemetry (`modality`, `speak`, `hear`, `see`, `organs`, `mode`) on the
current user turn (`LiveProprioceptionState.render_header()`) so `messages[0]` remains 100% static
in GPU VRAM (`0.32 ms` prefix restore), while preventing disembodied or third-party vendor
hallucinations via `check_embodied_self_consistency_0b`.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

_FENCED_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")

_VENDOR_IDENTITY_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:i\s+am|i['’]m)\s+(?:"
    r"qwen\b|chatgpt\b"
    r"|(?:developed|created|built|trained)\s+by\s+(?:alibaba|openai)\b"
    r"|an?\s+alibaba\b"
    r"|(?:an?\s+)?(?:large\s+)?language\s+model\s+(?:developed|created|built|trained)\s+by\s+(?:alibaba|openai)\b"
    r")"
    r"|my\s+name\s+is\s+(?:qwen|chatgpt)\b"
    r")"
)

_TEXT_ONLY_DENIAL_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:i\s+am|i['’]m)\s+(?:just|only|purely|merely)\s+an?\s+text[- ](?:based|only)\b"
    r"|(?:i\s+am|i['’]m|as)\s+an?\s+text[- ](?:based|only)\s+(?:ai|model|assistant|llm|chatbot|system|(?:large\s+)?language\s+model)\b"
    r")"
)

_LIVE_VOICE_AUDIO_DENIAL_RE = re.compile(
    r"(?i)\b(?:"
    r"i\s+(?:cannot|can['’]t|am\s+unable\s+to|do\s+not\s+have\s+the\s+ability\s+to)\s+"
    r"(?:hear|listen|speak(?:\s+aloud|\s+out\s+loud)?|talk(?:\s+aloud)?)\b"
    r"|i\s+(?:do\s+not|don['’]t)\s+have\s+(?:a\s+voice|ears|audio\s+capabilities|speech\s+capabilities)\b"
    r")"
)

_SENSE_ONLINE_AUDIO_DENIAL_RE = re.compile(
    r"(?i)\b(?:"
    r"i\s+(?:cannot|can['’]t|am\s+unable\s+to)\s+(?:hear(?:\s+audio|\s+voice|\s+speech|\s+you)?|speak\s+(?:aloud|out\s+loud))\b"
    r"|i\s+(?:do\s+not|don['’]t)\s+have\s+(?:a\s+voice|voice\s+output|speech\s+synthesis)\b"
    r")"
)

_ENABLE_MIC_HINT_RE = re.compile(
    r"(?i)\b(?:turn\s+on|enable|start|click|tap|switch\s+to|use)\b[^\n.!?]{0,60}\b(?:live\s+voice|mic|microphone)\b"
)

_MEDIA_GEN_DENIAL_RE = re.compile(
    r"(?i)\bi\s+(?:cannot|can['’]t|am\s+unable\s+to|do\s+not\s+have\s+the\s+ability\s+to)\s+"
    r"(?:generate|create|make|render|produce|sing|compose)\s+(?:any\s+|an?\s+)?(?:images?|pictures?|photos?|videos?|clips?|songs?|music)\b"
)

_ACTIVE_EYES_DENIAL_RE = re.compile(
    r"(?i)\b(?:"
    r"i\s+(?:cannot|can['’]t|am\s+unable\s+to)\s+see\s+"
    r"(?:you\b|your\s+(?:camera|webcam|screen|video|feed)\b|through\s+your\s+(?:camera|webcam)\b|what\s+you\b)"
    r"|i\s+(?:do\s+not|don['’]t)\s+have\s+access\s+to\s+your\s+(?:camera|webcam|screen)\b"
    r")"
)


def normalize_eyes_source(source: str, facing_mode: str = "", *, active: bool = True) -> str:
    """Normalize live visual source + browser `facingMode` into canonical `eyes_source`."""
    if not active:
        return "idle"
    src = str(source or "webcam").strip().lower()
    if src == "screen":
        return "screen"
    facing = str(facing_mode or "").strip().lower()
    if facing in ("environment", "rear", "back", "webcam-rear") or src == "webcam-rear":
        return "webcam-rear"
    if facing in ("user", "front", "selfie", "webcam-front") or src == "webcam-front":
        return "webcam-front"
    return "webcam"


@dataclass(frozen=True)
class LiveProprioceptionState:
    modality: str = "text"
    voice_out: str = "kokoro-82m-ready"
    ears_in: str = "mic-ready"
    eyes_source: str = "idle"
    scene_age_s: int | None = None
    scene_summary: str = ""
    brain_gpus: int = 1
    sense_organs_online: bool = True
    execution_mode: str = "auto"

    def render_header(self) -> str:
        """Render a compact, deterministic `[Clover Self-State: ...]` block for the current user turn."""
        eyes_clean = str(self.eyes_source or "idle").strip().lower() or "idle"
        see_field = f"{eyes_clean}:live" if eyes_clean != "idle" else "idle"
        organs_field = "online" if self.sense_organs_online else "offline"
        gpus_count = max(1, int(self.brain_gpus or 1))
        header = (
            f"[Clover Self-State: modality={self.modality} | speak={self.voice_out} | "
            f"hear={self.ears_in} | see={see_field} | organs={organs_field} | "
            f"gpus={gpus_count} | mode={self.execution_mode}]"
        )
        summary_clean = str(self.scene_summary or "").strip()
        fresh_scene = bool(summary_clean and (self.scene_age_s is None or int(self.scene_age_s) <= 45))
        if eyes_clean != "idle":
            vis_tool = "sense_look_screen" if eyes_clean == "screen" else "sense_look_camera"
            if fresh_scene:
                age_s = max(0, int(self.scene_age_s)) if self.scene_age_s is not None else 0
                vis_line = (
                    f"[Live {eyes_clean} stream ACTIVE — recent observation ({age_s}s ago): {summary_clean} "
                    f"(Answer follow-up questions directly from this observation; call `{vis_tool}` ONLY if the user asks to look again or inspect a new change)]"
                )
            else:
                vis_line = f"[Live {eyes_clean} stream ACTIVE — call `{vis_tool}` to inspect a fresh live frame right now]"
            return f"{header}\n{vis_line}"
        if fresh_scene and self.scene_age_s is not None:
            age_s = max(0, int(self.scene_age_s))
            return f"{header}\n[Recent visual observation ({age_s}s ago): {summary_clean}]"
        return header


def check_embodied_self_consistency_0b(
    reply_text: str,
    state: LiveProprioceptionState | None,
    *,
    observations: tuple[dict[str, object], ...] | list[dict[str, object]] = (),
    had_tool_errors: bool = False,
) -> list[str]:
    """Deterministic `0B` gate catching clear vendor-identity or disembodied contradictions against `state`."""
    if state is None or not reply_text or not reply_text.strip():
        return []

    prose = _FENCED_CODE_BLOCK_RE.sub(" ", reply_text)
    errors: list[str] = []

    if _VENDOR_IDENTITY_RE.search(prose):
        errors.append(
            "[Outcome Gate — Embodied Identity]: Never identify yourself as Qwen, Alibaba Cloud, OpenAI, or ChatGPT. "
            "You are Clover — the central Brain of the Clover 5-Sense AI System."
        )

    if state.modality == "live_voice" or state.sense_organs_online:
        if _TEXT_ONLY_DENIAL_RE.search(prose):
            errors.append(
                f"[Outcome Gate — Embodied Proprioception]: Do NOT claim to be a text-only / text-based AI "
                f"(current state: modality={state.modality}, speak={state.voice_out}, hear={state.ears_in}, organs={'online' if state.sense_organs_online else 'offline'})."
            )

    if state.modality == "live_voice":
        if _LIVE_VOICE_AUDIO_DENIAL_RE.search(prose):
            errors.append(
                f"[Outcome Gate — Live Voice Proprioception]: You ARE in live_voice mode right now "
                f"(hear={state.ears_in}, speak={state.voice_out}) — never claim you cannot hear or speak aloud!"
            )
    elif state.sense_organs_online:
        if _SENSE_ONLINE_AUDIO_DENIAL_RE.search(prose) and not _ENABLE_MIC_HINT_RE.search(prose):
            errors.append(
                f"[Outcome Gate — Audio Sense Proprioception]: Your Hear (`{state.ears_in}`) and Speak (`{state.voice_out}`) "
                "sense organs are online — never claim you lack speech or hearing capabilities!"
            )

    any_obs_failed = had_tool_errors or any(
        isinstance(o, dict)
        and isinstance(o.get("output"), dict)
        and (o["output"].get("ok") is False or bool(o["output"].get("error")))
        for o in (observations or ())
    )
    has_qualified_reason = bool(
        re.search(
            r"(?i)\b(?:because|right\s+now|offline|error|failed|unavailable|timeout|of\s+real\s+people|without\s+consent|policy|copyright|explicit|nsfw)\b",
            prose,
        )
    )

    if state.sense_organs_online and not any_obs_failed and not has_qualified_reason:
        if _MEDIA_GEN_DENIAL_RE.search(prose):
            errors.append(
                "[Outcome Gate — Media Organ Proprioception]: Your GPU media organs (`FLUX.2-klein`, `Wan 2.2`, `ACE-Step-1.5`) "
                "are online — never claim you cannot generate images, videos, or songs; invoke `workspace_generate_image`, "
                "`workspace_generate_video`, or `workspace_generate_song` when requested!"
            )
        if state.eyes_source != "idle" and _ACTIVE_EYES_DENIAL_RE.search(prose):
            vis_tool = "sense_look_screen" if state.eyes_source == "screen" else "sense_look_camera"
            errors.append(
                f"[Outcome Gate — Vision Sense Proprioception]: Live `{state.eyes_source}` feed IS active right now — "
                f"never claim you cannot see the user's camera/screen; use `{vis_tool}` (or the live observation in `[Clover Self-State]`)!"
            )

    return errors
