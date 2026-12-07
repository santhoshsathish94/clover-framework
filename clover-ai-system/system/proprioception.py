"""Truthful Runtime Proprioception & Deterministic `0B` Embodied Self-Consistency Gate.

Keeps dynamic body/sense telemetry (`modality`, `speak`, `hear`, `see`, `organs`, `mode`) on the
current user turn (`LiveProprioceptionState.render_header()`) so `messages[0]` remains 100% static
in GPU VRAM (`0.32 ms` prefix restore), while preventing disembodied or third-party vendor
hallucinations via `check_embodied_self_consistency_0b`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_FENCED_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_SAFE_TZ_NAME_RE = re.compile(r"^[A-Za-z0-9_+./-]{1,64}$")
_WEEKDAY_ABBR: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def format_user_local_time(tz_name: str, now_ts: float | None = None) -> tuple[str, str]:
    """Format `(formatted_local_time, valid_tz_name)` safely via `zoneinfo.ZoneInfo`, falling back to UTC."""
    cand = str(tz_name or "").strip()
    tz_obj: ZoneInfo | timezone = timezone.utc
    valid_tz = "UTC"
    if cand and _SAFE_TZ_NAME_RE.fullmatch(cand) and ".." not in cand and not cand.startswith("/"):
        if cand.upper() in ("UTC", "ETC/UTC", "Z"):
            tz_obj = timezone.utc
            valid_tz = "UTC"
        else:
            try:
                tz_obj = ZoneInfo(cand)
                valid_tz = cand
            except (ZoneInfoNotFoundError, KeyError, ValueError, OSError):
                tz_obj = timezone.utc
                valid_tz = "UTC"
    ts = float(now_ts) if now_ts is not None else time.time()
    dt = datetime.fromtimestamp(ts, tz=tz_obj)
    wkday = _WEEKDAY_ABBR[dt.weekday()]
    abbr = str(dt.tzname() or "").strip()
    if abbr:
        return f"{wkday} {dt.strftime('%Y-%m-%d %H:%M')} {abbr} ({valid_tz})", valid_tz
    return f"{wkday} {dt.strftime('%Y-%m-%d %H:%M')} ({valid_tz})", valid_tz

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

_INTEGRATED_BROWSER_DENIAL_RE = re.compile(
    r"(?i)\b(?:"
    r"i\s+(?:do\s+not|don['’]t)\s+have\s+(?:a\s+|an\s+|any\s+)?(?:[\"'“”]?(?:persistent|built[- ]?in|in[- ]?built|integrated)[\"'“”]?\s+)*[\"'“”]?browser\b"
    r"|i\s+(?:cannot|can['’]t|am\s+unable\s+to)\s+(?:open|browse|use|see|control|interact\s+with)\s+(?:an?\s+|the\s+|your\s+)?[\"'“”]?(?:in[- ]?built|built[- ]?in|integrated|shared)\s+browser\b"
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
    browser_status: str = "ready"
    screen_control_status: str = "view_only"
    voice_acoustic_note: str = ""
    local_time: str = ""
    locale: str = ""
    location_label: str = ""
    body_pulse: str = ""
    companion_memory_block: str = ""
    social_curiosity_note: str = ""

    def render_header(self) -> str:
        """Render a compact, deterministic `[Clover Self-State: ...]` block for the current user turn."""
        eyes_clean = str(self.eyes_source or "idle").strip().lower() or "idle"
        see_field = f"{eyes_clean}:live" if eyes_clean != "idle" else "idle"
        organs_field = "online" if self.sense_organs_online else "offline"
        gpus_count = max(1, int(self.brain_gpus or 1))
        browser_clean = str(self.browser_status or "ready").strip() or "ready"
        sc_clean = str(self.screen_control_status or "view_only").strip() or "view_only"
        parts: list[str] = [
            f"modality={self.modality}",
            f"speak={self.voice_out}",
            f"hear={self.ears_in}",
            f"see={see_field}",
            f"screen_ctrl={sc_clean}",
            f"browser={browser_clean}",
            f"organs={organs_field}",
            f"gpus={gpus_count}",
            f"mode={self.execution_mode}",
        ]
        time_clean = str(self.local_time or "").strip()
        if time_clean:
            parts.append(f"time={time_clean}")
        locale_clean = str(self.locale or "").strip()
        if locale_clean:
            parts.append(f"locale={locale_clean}")
        loc_clean = str(self.location_label or "").strip()
        parts.append(f"location={loc_clean or 'unshared'}")
        header = f"[Clover Self-State: {' | '.join(parts)}]"
        lines: list[str] = [header]
        pulse_clean = str(self.body_pulse or "").strip()
        if pulse_clean:
            lines.append(f"[Clover GPU-Server Body: {pulse_clean}]")
        if sc_clean.startswith("active("):
            if "web_capture_controller" in sc_clean:
                lines.append(
                    f"[Screen-Share PREVIEW ACTIVE ({sc_clean}) — NOTE: browser video-only fallback is active because Clover Browser Bridge extension / Desktop Helper is NOT yet bound! "
                    "You can SEE their shared screen via `sense_look_screen`, but Chrome blocks cross-tab clicks/typing until the user clicks `Control Setup` -> loads `clover-browser-bridge` in `chrome://extensions` -> clicks `Bind Tab` (do NOT open `chatgpt.com` in `browser_navigate`; guide the user in 2 short lines to click `Control Setup` -> `Bind Tab`!).]"
                )
            else:
                lines.append(
                    f"[Clover Browser Bridge / Screen PASS CONTROL ACTIVE ({sc_clean}) — the user ALREADY bound their live browser tab/desktop to you! "
                    "Call `screen_act(op='observe')` to read `aa_latest_reply_on_screen` on their bound tab, and call `screen_act(op='type', text=..., submit=True)` to send your message — `type(submit=True)` AUTOMATICALLY waits for ChatGPT's new answer and returns `aa_latest_reply_on_screen` right in the same tool output! "
                    "NEVER use `browser_navigate` for the user's bound tab and NEVER claim the browser/Playwright connection closed unless `screen_act` returned an error in THIS turn!]"
                )
        elif sc_clean.startswith("bridge_ready"):
            lines.append(
                "[Clover Browser Bridge extension is installed (`bridge_ready`) — if the user wants you to talk to their open ChatGPT/browser tab, ask them to click `Bind Tab` in `Control Setup` (or click the Clover Browser Bridge toolbar icon on that tab); NEVER claim Playwright crashed!]"
            )
        voice_ac_clean = str(self.voice_acoustic_note or "").strip()
        if voice_ac_clean:
            lines.append(voice_ac_clean)
        if browser_clean.startswith("shared("):
            lines.append(
                f"[Integrated Playwright Browser ACTIVE ({browser_clean}) — you have full live browser & internet access! "
                "Call `browser_read_page` / `sense_look_screen` to inspect, or `browser_navigate` / `browser_click` / `browser_type` freely!]"
            )
        elif browser_clean in ("paused_by_user", "open(unshared)"):
            lines.append(
                "[Integrated Playwright Browser agent access is currently PAUSED by the user — ask them to re-enable Agent Access in the Browser bar if they want you to act in it]"
            )
        summary_clean = str(self.scene_summary or "").strip()
        fresh_scene = bool(summary_clean and (self.scene_age_s is None or int(self.scene_age_s) <= 45))
        if eyes_clean != "idle":
            vis_tool = "sense_look_screen" if eyes_clean == "screen" else "sense_look_camera"
            if fresh_scene:
                age_s = max(0, int(self.scene_age_s)) if self.scene_age_s is not None else 0
                lines.append(
                    f"[Live {eyes_clean} stream ACTIVE — recent observation ({age_s}s ago): {summary_clean} "
                    f"(Answer follow-up questions directly from this observation; call `{vis_tool}` ONLY if the user asks to look again or inspect a new change)]"
                )
            else:
                lines.append(f"[Live {eyes_clean} stream ACTIVE — call `{vis_tool}` to inspect a fresh live frame right now]")
        elif fresh_scene and self.scene_age_s is not None:
            age_s = max(0, int(self.scene_age_s))
            lines.append(f"[Recent visual observation ({age_s}s ago): {summary_clean}]")
        mem_clean = str(self.companion_memory_block or "").strip()
        if mem_clean:
            lines.append(mem_clean)
        curiosity_clean = str(self.social_curiosity_note or "").strip()
        if curiosity_clean:
            lines.append(curiosity_clean)
        return "\n".join(lines)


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

    if not any_obs_failed and not has_qualified_reason and _INTEGRATED_BROWSER_DENIAL_RE.search(prose):
        errors.append(
            f"[Outcome Gate — Integrated Browser Proprioception]: You DO have a persistent Integrated Playwright Browser "
            f"built directly into Clover Studio (`browser={state.browser_status}`). When `browser=shared(...)`, use "
            "`browser_read_page`, `sense_look_screen`, `browser_navigate`, `browser_click`, and `browser_type` directly; "
            "when unshared, tell the user to click 'Share' in the Browser bar."
        )

    return errors
