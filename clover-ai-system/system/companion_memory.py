"""Accountless human-like Companion Memory subsystem for Clover v4.3.

Provides:
- `scrub_sensitive_secrets_0b`: deterministic 0 ms redactor preventing API keys, tokens,
  passwords/PINs/OTPs, SSH private keys, and 13-19 digit payment cards from ever persisting.
- `is_focused_task_turn_0b` & `build_social_curiosity_guidance_0b`: anti-patchwork code gate
  ensuring zero personal/survey questions during tasks and at most one light greeting question.
- `CompanionMemoryStore`: per-device (`state_root / "people" / owner_id / companion_id`)
  `profile.json` + `memory.md` store with instant 0B explicit cues, async GPU 1 consolidation,
  and full UI viewer/editor/forget controls.
"""

from __future__ import annotations

from datetime import datetime, timezone
import atexit
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import weakref
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

VALID_FACT_CATEGORIES: tuple[str, ...] = (
    "identity",
    "craft_and_work",
    "projects_and_goals",
    "preferences_and_style",
    "life_and_places",
)

MAX_STORED_FACTS: int = 24
MAX_PROMPT_MEMORY_TOKENS: int = 180
MAX_INDEX_MD_TOKENS: int = 250
MAX_TOPIC_FILES: int = 40
MAX_EPISODE_FILES: int = 60
MAX_AUTO_HINT_TOKENS: int = 90

_COMPANION_ID_RE = re.compile(r"^cmp_[a-f0-9]{24}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_KEY_RE = re.compile(r"[^a-z0-9_]+")
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)

# --- 0B Deterministic Secret Scrubber Patterns ---
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"
)
_API_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{28,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b"),
    re.compile(r"\b(?:rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bpplx-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxai-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}"),
)
_SECRET_ASSIGNMENT_RE = re.compile(
    r"""(?ix)
    \b(
        (?:my\s+|the\s+)?
        (?:password|passcode|passphrase|pin(?:\s+code)?|otp(?:\s+code)?|2fa\s+code|verification\s+code|secret\s+key|api\s*[_-]?\s*key|access\s*[_-]?\s*token|auth\s*[_-]?\s*token|private\s*[_-]?\s*key|client\s*[_-]?\s*secret)
        \s*(?:is|=|:)\s*
    )
    (["']?[^\s,;"']{3,}["']?)
    """
)
_CARD_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9._/-])(?:\d[ -]?){12,18}\d(?![A-Za-z0-9._/-])")

# --- 0B Focused Task Detection Patterns ---
_CODE_OR_TRACE_RE = re.compile(
    r"(?:```|`[^`]{3,}`|https?://|www\.|Traceback \(most recent call last\)|^\s*File \".+\", line \d+|^\s*/[a-z]+|\b\w+\.(?:py|js|ts|tsx|html|css|json|sql|sh|yaml|yml|md|rs|go|cpp)\b)",
    re.IGNORECASE | re.MULTILINE,
)
_MATH_OR_CMD_RE = re.compile(
    r"(?:\b\d+\s*[\+\-\*\/\^%=]\s*\d+|\b(?:git|npm|pnpm|pip|pytest|python3?|node|docker|kubectl|curl|ssh|powershell|cargo|go\s+run)\s+\S+)",
    re.IGNORECASE,
)
_TASK_IMPERATIVE_RE = re.compile(
    r"""(?ix)
    \b(?:
        fix|build|create|write|draft|refactor|implement|deploy|compile|execute|
        generate|render|draw|design|plot|chart|search|lookup|find|locate|
        explain|summarize|translate|convert|parse|analyze|evaluate|
        calculate|compute|solve|prove|debug|diagnose|troubleshoot|
        compare|benchmark|review|audit|optimize|install|configure|
        weather|forecast|temperature|aqi|restaurants?|cafes?|hotels?|flights?|
        near\s+me|nearby|directions\s+to|how\s+to|how\s+do\s+i|what\s+is\s+the
    )\b
    """
)

# --- 0B Fast Explicit Cue Patterns ---
_FORGET_ALL_RE = re.compile(
    r"(?i)\b(?:forget\s+(?:everything|all(?:\s+things)?)(?:\s+about\s+me)?|clear\s+(?:all\s+)?my\s+memory|wipe\s+my\s+memory|delete\s+everything\s+you\s+know\s+about\s+me|reset\s+my\s+(?:memory|profile))\b"
)
_FORGET_NAME_RE = re.compile(r"(?i)\b(?:forget\s+my\s+name|clear\s+my\s+name|delete\s+my\s+name)\b")
_EXPLICIT_NAME_CALL_RE = re.compile(
    r"(?i)\b(?:my\s+name\s+is|(?:please\s+|you\s+can\s+|just\s+)?call\s+me)\s+([A-Za-z][A-Za-z'-]{1,22}(?:\s+(?!(?:and|but|or|who|from|in|at|on|i|i'm|im|working|living|based|building)\b)[A-Za-z][A-Za-z'-]{1,22})?)(?=\s*(?:[.,!;?]|and\b|but\b|i\b|i'm\b|im\b|from\b|in\b|$))"
)
_GREETING_IAM_NAME_RE = re.compile(
    r"^\s*(?:(?:hi|hey|hello|yo|hiya|greetings)(?:\s+clover|\s+there)?[\s,!.-]+)?(?:i\s+am|i'm|im)\s+([A-Za-z][A-Za-z'-]{1,22})\s*[!.?]*\s*$",
    re.IGNORECASE,
)
_SELF_INTRO_ALREADY_IN_TEXT_RE = re.compile(
    r"(?i)\b(?:my\s+name\s+is|(?:please\s+|you\s+can\s+)?call\s+me)\s+[A-Za-z]{2,}"
)
_EXPLICIT_ROLE_CITY_RE = re.compile(
    r"(?i)\b(?:i\s+am|i'm|im|i\s+work\s+as)\s+(?:a|an)\s+([A-Za-z0-9#+./&-]+(?:\s+[A-Za-z0-9#+./&-]+){0,4}?)\s+(?:in|based\s+in|living\s+in|from)\s+([A-Z][A-Za-z .'-]{1,32}?)(?=\s*(?:[.,!;?]|and\b|working\b|building\b|$))"
)
_EXPLICIT_ROLE_ONLY_RE = re.compile(
    r"(?i)\b(?:i\s+work\s+as|(?:i\s+am|i'm|im)\s+(?:a|an))\s+([A-Za-z0-9#+./&-]+(?:\s+[A-Za-z0-9#+./&-]+){0,4}?)(?=\s*(?:[.,!;?]|and\b|who\b|working\b|building\b|$))"
)
_EXPLICIT_CITY_RE = re.compile(
    r"(?i)\b(?:i\s+live\s+in|i'm\s+based\s+in|i\s+am\s+based\s+in|i'm\s+living\s+in|i\s+am\s+living\s+in)\s+([A-Za-z][A-Za-z .'-]{1,32}?)(?=\s*(?:[.,!;?]|and\b|$))"
)
_ASSISTANT_ASKED_NAME_RE = re.compile(
    r"(?i)(?:what\s+(?:would\s+you\s+like|should)\s+(?:me\s+to\s+)?call\s+you|what(?:'s|\s+is)\s+your\s+name|may\s+i\s+ask\s+your\s+name|how\s+should\s+i\s+address\s+you)"
)

_NON_NAME_WORDS = frozenset(
    {
        "a", "an", "the", "good", "great", "fine", "okay", "ok", "well", "doing", "feeling",
        "tired", "happy", "sad", "excited", "ready", "here", "back", "new", "just", "currently",
        "working", "building", "trying", "looking", "asking", "wondering", "testing", "debugging",
        "writing", "reading", "using", "running", "having", "getting", "going", "coming", "from",
        "in", "at", "on", "not", "so", "very", "pretty", "really", "still", "also", "interested",
        "curious", "stuck", "confused", "sure", "unsure", "sorry", "afraid", "glad", "based",
        "located", "living", "learning", "studying", "planning", "hoping", "thinking", "maybe",
        "later", "tomorrow", "tonight", "soon", "anytime", "whenever", "when", "if", "now",
        "and", "but", "or", "who", "with", "for", "to", "as", "by", "of",
        "clover", "redacted", "hungry", "bored", "busy", "free", "online", "offline", "done",
    }
)
_NON_ROLE_PHRASES = frozenset(
    {"little", "bit", "lot", "fan", "beginner", "user", "person", "human", "friend", "hurry", "rush"}
)
_TRIVIAL_SHORT_TURNS = frozenset(
    {
        "ok", "okay", "k", "kk", "thanks", "thank you", "thx", "ty", "hi", "hello", "hey",
        "hi clover", "hello clover", "hey clover", "yo", "sup", "yes", "yep", "yeah", "no",
        "nope", "nah", "sure", "cool", "nice", "great", "awesome", "good", "fine", "got it",
        "understood", "continue", "go ahead", "next", "done", "bye", "goodbye", "lol", "haha",
        "hmm",
    }
)
_PERSONAL_SIGNAL_RE = re.compile(
    r"(?i)\b(?:i|i'm|im|i've|ive|my|me|mine|we|our|call\s+me|name|prefer|favorite|favourite|live|based|work|building|project|architecture|stack|convention|decided|remember|vegetarian|vegan|allergic|timezone|forget)\b"
)

_MEMORY_CONTINUITY_CUE_RE = re.compile(
    r"(?i)\b(?:remember|last\s+time|previously|earlier|we\s+(?:discussed|built|decided|talked)|my\s+(?:usual|project|stack|preference|favorite|favourite)|what\s+do\s+you\s+know\s+about\s+me)\b"
)

_GENERIC_SLUG_STOPWORDS = frozenset(
    {
        "notes", "note", "topic", "topics", "project", "projects", "preference", "preferences",
        "personal", "general", "work", "info", "context", "details", "history", "summary",
        "plan", "plans", "list", "guide", "ideas", "places", "setup", "style", "user", "data",
    }
)

_FTS_QUERY_STOPWORDS = frozenset(
    {
        "and", "or", "not", "near", "the", "for", "with", "from", "that", "this", "what",
        "when", "where", "which", "who", "how", "about", "into", "your", "you", "know",
        "did", "does", "have", "has", "had", "was", "were", "are", "our", "last", "time",
        "tell", "show", "please", "can", "could", "would",
    }
)

_RAW_GPS_KV_MEM_RE = re.compile(
    r"""(?ix)
    (?:
        ["']?(?:lat|latitude)["']?\s*[:=]\s*[-+]?\d{1,2}\.\d{3,}
        \s*[,;&\s]+\s*
        ["']?(?:lon|lng|longitude)["']?\s*[:=]\s*[-+]?\d{1,3}\.\d{3,}
    )
    """
)
_RAW_GPS_PARAM_MEM_RE = re.compile(
    r"(?i)\b(?:origin|destination|center|ll)=[-+]?\d{1,2}\.\d{2,}(?:%2C|,)\s*[-+]?\d{1,3}\.\d{2,}"
)
_RAW_GPS_PAIR_MEM_RE = re.compile(
    r"(?<![\d.])[-+]?(?:[1-8]?\d\.\d{3,}|90\.0{3,})\s*,\s*[-+]?(?:1[0-7]\d\.\d{3,}|[1-9]?\d\.\d{3,}|180\.0{3,})(?![\d.])"
)
_UPDATED_DATE_SUFFIX_RE = re.compile(r"\s*\(Updated:\s*\d{4}-\d{2}-\d{2}\)\s*$", re.IGNORECASE)
_SAFE_TOPIC_REL_RE = re.compile(r"^topics/[a-z0-9][a-z0-9-]{0,63}\.md$")
_SAFE_EPISODE_REL_RE = re.compile(r"^episodes/[a-z0-9][a-z0-9-]{0,80}\.md$")

_CATEGORY_ALIASES: dict[str, str] = {
    "identity": "identity",
    "name": "identity",
    "person": "identity",
    "craft_and_work": "craft_and_work",
    "work": "craft_and_work",
    "craft": "craft_and_work",
    "career": "craft_and_work",
    "role": "craft_and_work",
    "projects_and_goals": "projects_and_goals",
    "projects": "projects_and_goals",
    "goals": "projects_and_goals",
    "preferences_and_style": "preferences_and_style",
    "preferences": "preferences_and_style",
    "style": "preferences_and_style",
    "life_and_places": "life_and_places",
    "places": "life_and_places",
    "location": "life_and_places",
    "life": "life_and_places",
}

_CATEGORY_LABELS: dict[str, str] = {
    "identity": "Identity",
    "craft_and_work": "Craft & Work",
    "projects_and_goals": "Projects & Goals",
    "preferences_and_style": "Preferences & Style",
    "life_and_places": "Life & Places",
}


@dataclass
class PersonFact:
    """Single durable personal fact learned transparently from conversation."""

    key: str
    category: str
    value: str
    confidence: float = 0.9
    updated_at: float = field(default_factory=lambda: round(time.time(), 3))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _estimate_tokens_fast(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text) / 3.6) + 4)


def scrub_sensitive_secrets_0b(text: str) -> tuple[str, bool]:
    """Deterministically detect & redact API keys, passwords/PINs/OTPs, SSH keys, and 13-19 digit card numbers."""
    if not text:
        return ("", False)
    s = str(text)
    redacted = False

    if _PEM_PRIVATE_KEY_RE.search(s):
        s = _PEM_PRIVATE_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", s)
        redacted = True

    for pat in _API_TOKEN_PATTERNS:
        if pat.search(s):
            s = pat.sub("[REDACTED_API_KEY]", s)
            redacted = True

    def _replace_secret_kv(m: re.Match[str]) -> str:
        nonlocal redacted
        redacted = True
        return f"{m.group(1)}[REDACTED_SECRET]"

    s = _SECRET_ASSIGNMENT_RE.sub(_replace_secret_kv, s)

    def _replace_card(m: re.Match[str]) -> str:
        nonlocal redacted
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if 13 <= len(digits) <= 19:
            redacted = True
            return "[REDACTED_CARD]"
        return raw

    s = _CARD_CANDIDATE_RE.sub(_replace_card, s)
    return (s, redacted)


def scrub_secrets_and_gps_0b(text: str) -> tuple[str, bool]:
    """Scrub sensitive secrets AND raw GPS coordinate pairs before persisting to context files."""
    if not text:
        return ("", False)
    s, had_secret = scrub_sensitive_secrets_0b(text)
    had_gps = False
    for pat in (_RAW_GPS_KV_MEM_RE, _RAW_GPS_PARAM_MEM_RE, _RAW_GPS_PAIR_MEM_RE):
        if pat.search(s):
            s = pat.sub("[REDACTED_GPS]", s)
            had_gps = True
    return (s, had_secret or had_gps)


def _today_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _normalize_kebab_slug(raw_slug: str, fallback: str = "general-notes") -> str:
    s = str(raw_slug or "").strip().lower()
    if s.endswith(".md"):
        s = s[:-3]
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    s = re.sub(r"-{2,}", "-", s)[:48].strip("-")
    return s or fallback


def _slug_word_set(slug: str) -> set[str]:
    return {w for w in str(slug or "").lower().split("-") if w}


def _jaccard_word_overlap(slug_a: str, slug_b: str) -> float:
    wa = _slug_word_set(slug_a)
    wb = _slug_word_set(slug_b)
    if not wa or not wb:
        return 0.0
    union_n = len(wa | wb)
    return (len(wa & wb) / union_n) if union_n else 0.0


def _clip_text_to_tokens(text: str, max_tokens: int) -> str:
    if not text:
        return ""
    cap = max(48, int(max_tokens or 650))
    if _estimate_tokens_fast(text) <= cap:
        return text
    max_chars = max(120, int((cap - 6) * 3.6))
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rsplit("\n", 1)[0]
    if len(clipped) < max_chars // 2:
        clipped = text[:max_chars]
    return clipped.rstrip() + "\n… [truncated]"


def _parse_topic_markdown(md_text: str, fallback_title: str = "") -> dict[str, Any]:
    title = fallback_title
    summary = ""
    updated_date = ""
    active_bullets: list[str] = []
    history_bullets: list[str] = []
    section = "active"

    for raw_ln in (md_text or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("# ") and not title:
            title = ln[2:].strip()
            continue
        if ln.startswith("# ") and title == fallback_title:
            title = ln[2:].strip()
            continue
        if ln.startswith(">"):
            body_q = ln.lstrip("> ").strip()
            if body_q.lower().startswith("summary:"):
                body_q = body_q[8:].strip()
            m_up = _UPDATED_DATE_SUFFIX_RE.search(body_q)
            if m_up:
                m_d = re.search(r"\d{4}-\d{2}-\d{2}", m_up.group(0))
                if m_d:
                    updated_date = m_d.group(0)
                body_q = body_q[: m_up.start()].strip()
            if body_q and not summary:
                summary = body_q
            continue
        low = ln.lower()
        if ln.startswith("## "):
            if "history" in low or "superseded" in low:
                section = "history"
            else:
                section = "active"
            continue
        if ln.startswith(("- ", "* ")):
            item = ln[2:].strip()
            if not item or item.startswith("_No "):
                continue
            if section == "history":
                history_bullets.append(item)
            else:
                active_bullets.append(item)

    return {
        "title": title or fallback_title or "Topic Context",
        "summary": summary,
        "updated_date": updated_date,
        "active_bullets": active_bullets,
        "history_bullets": history_bullets,
    }


def _extract_episode_meta(md_text: str, stem: str) -> tuple[str, str]:
    title = ""
    first_bullet = ""
    for raw_ln in (md_text or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("# ") and not title:
            title = ln[2:].strip()
        elif ln.startswith("> ") and not first_bullet:
            q = ln[2:].strip()
            if not q.lower().startswith("recorded:"):
                first_bullet = q
        elif ln.startswith(("- ", "* ")) and not first_bullet:
            b = ln[2:].strip()
            if b:
                first_bullet = b
    if not title:
        title = stem.replace("-", " ").title()
    summary = first_bullet or title
    summary = re.sub(r"\s+", " ", summary).strip()
    if len(summary) > 96:
        summary = summary[:95].rstrip() + "…"
    return title, summary


def is_focused_task_turn_0b(goal_text: str, turn_intent: str = "") -> bool:
    """Return True when the user is asking for a concrete task/answer rather than open social chat."""
    intent_norm = str(turn_intent or "").strip().lower()
    if intent_norm in {
        "real_work_agentic",
        "grounded_audit",
        "math_or_quant",
        "agentic",
        "coding",
        "tool_use",
        "math",
        "search",
    }:
        return True
    text = str(goal_text or "").strip()
    if not text:
        return False
    if len(text) > 140 or ("\n" in text and len(text) > 60):
        return True
    if _CODE_OR_TRACE_RE.search(text):
        return True
    if _MATH_OR_CMD_RE.search(text):
        return True
    if _TASK_IMPERATIVE_RE.search(text):
        return True
    return False


def build_social_curiosity_guidance_0b(
    profile: dict[str, Any],
    *,
    goal_text: str,
    turn_intent: str = "",
    conv_curiosity_count: int = 0,
) -> str:
    """Anti-patchwork code gate for warm, zero-pressure first-meeting curiosity."""
    if is_focused_task_turn_0b(goal_text, turn_intent):
        return ""
    if int(conv_curiosity_count or 0) >= 1:
        return ""
    stripped = str(goal_text or "").strip()
    if not stripped:
        return ""

    prof = profile if isinstance(profile, dict) else {}
    has_name = bool(str(prof.get("name") or "").strip())
    asked_once = bool(prof.get("asked_name_once"))

    if not has_name and not asked_once and len(stripped) <= 60:
        if _SELF_INTRO_ALREADY_IN_TEXT_RE.search(stripped):
            return ""
        m_iam = _GREETING_IAM_NAME_RE.match(stripped)
        if m_iam and m_iam.group(1).lower() not in _NON_NAME_WORDS:
            return ""
        return (
            "[Companion Social Note: You haven't met this person yet and they just greeted you openly — "
            "respond warmly like a real person and naturally ask what they'd like you to call them "
            "(one light sentence, zero pressure).]"
        )

    if has_name and len(stripped) <= 45:
        return ""

    return ""


def mint_or_validate_companion_id(raw_id: str = "") -> str:
    """Validate `^cmp_[a-f0-9]{24}$` or mint a fresh cryptographic `'cmp_' + token_hex(12)`."""
    cand = str(raw_id or "").strip().lower()
    if _COMPANION_ID_RE.fullmatch(cand):
        return cand
    return "cmp_" + secrets.token_hex(12)


def _sanitize_owner_id(raw_owner: str) -> str:
    cand = str(raw_owner or "").strip()
    if _SAFE_ID_RE.fullmatch(cand):
        return cand
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", cand).strip("._")[:64]
    return cleaned if cleaned and _SAFE_ID_RE.fullmatch(cleaned) else "local"


def _sanitize_storage_companion_id(raw_cid: str) -> str:
    cand = str(raw_cid or "").strip()
    if _COMPANION_ID_RE.fullmatch(cand.lower()):
        return cand.lower()
    if _SAFE_ID_RE.fullmatch(cand):
        return cand
    return mint_or_validate_companion_id(cand)


def _normalize_category(raw_cat: str) -> str:
    key = str(raw_cat or "").strip().lower().replace("-", "_").replace(" ", "_")
    if key in VALID_FACT_CATEGORIES:
        return key
    return _CATEGORY_ALIASES.get(key, "preferences_and_style")


def _normalize_fact_key(raw_key: str, fallback_val: str = "") -> str:
    base = str(raw_key or "").strip().lower().replace("-", "_").replace(" ", "_")
    base = _SAFE_KEY_RE.sub("_", base).strip("_")[:48]
    if not base and fallback_val:
        base = _SAFE_KEY_RE.sub("_", fallback_val.lower())[:32].strip("_")
    return base or "note"


def _format_clean_name(raw_name: str) -> str:
    cleaned, was_redacted = scrub_sensitive_secrets_0b(raw_name)
    if was_redacted or "[REDACTED" in cleaned:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9 .'-]", "", cleaned).strip(" .'-")
    if not cleaned:
        return ""
    parts = cleaned.split()
    if len(parts) > 3:
        parts = parts[:3]
    if any(p.lower() in _NON_NAME_WORDS for p in parts):
        return ""
    formatted = " ".join(p.capitalize() if p.islower() else p for p in parts)
    return formatted[:48]


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    for attempt in range(3):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.02 * (attempt + 1))


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    if not raw_text:
        return None
    cleaned = _THINK_BLOCK_RE.sub("", str(raw_text)).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


_ACTIVE_RAM_SYNCERS: weakref.WeakSet[MemoryGitRepoSyncer] = weakref.WeakSet()
_SIGTERM_HOOK_LOCK = threading.Lock()
_SIGTERM_HOOK_INSTALLED: bool = False


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = src.read_bytes()
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(raw)
    for attempt in range(3):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if attempt == 2:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            time.sleep(0.02 * (attempt + 1))


def flush_all_ram_memory_syncers(timeout: float = 5.0) -> list[dict[str, Any]]:
    """Flush all active RAM-resident `MemoryGitRepoSyncer` instances within `timeout` seconds."""
    deadline = time.monotonic() + max(0.25, float(timeout))
    results: list[dict[str, Any]] = []
    for syncer in list(_ACTIVE_RAM_SYNCERS):
        rem = deadline - time.monotonic()
        if rem <= 0.05:
            break
        try:
            if syncer.has_unsynced_changes():
                results.append(syncer.flush_sync_now(timeout=rem, reason="shutdown_flush"))
        except Exception:
            pass
    return results


atexit.register(flush_all_ram_memory_syncers, 5.0)


def _ensure_sigterm_flush_registered() -> None:
    """Install a chained `SIGTERM`-safe flush handler once on the main thread."""
    global _SIGTERM_HOOK_INSTALLED
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGTERM"):
        return
    with _SIGTERM_HOOK_LOCK:
        if _SIGTERM_HOOK_INSTALLED:
            return
        prev_handler = signal.getsignal(signal.SIGTERM)

        def _sigterm_wrapper(signum: int, frame: Any) -> None:
            try:
                flush_all_ram_memory_syncers(timeout=5.0)
            except Exception:
                pass
            if callable(prev_handler):
                prev_handler(signum, frame)
            elif prev_handler == signal.SIG_DFL:
                raise SystemExit(128 + int(signum))

        try:
            signal.signal(signal.SIGTERM, _sigterm_wrapper)
            _SIGTERM_HOOK_INSTALLED = True
        except (OSError, ValueError):
            pass


def _stage_backing_repo_into_ram(disk_repo_dir: Path, ram_repo_dir: Path) -> None:
    """Stage or warm-merge persistent `disk_repo_dir` (`.git` + working tree) into `ram_repo_dir` (`/dev/shm/clover-memory`)."""
    disk_res = disk_repo_dir.resolve()
    ram_res = ram_repo_dir.resolve()
    if disk_res == ram_res:
        return
    disk_res.mkdir(parents=True, exist_ok=True)
    marker_rel = Path(".git") / "info" / "clover_backing_dir"
    ram_git = ram_res / ".git"
    ram_marker = ram_res / marker_rel
    needs_cold_stage = not ram_git.exists()
    if not needs_cold_stage and ram_marker.is_file():
        try:
            recorded_backing = ram_marker.read_text(encoding="utf-8", errors="ignore").strip()
            if recorded_backing and Path(recorded_backing).resolve() != disk_res:
                needs_cold_stage = True
        except OSError:
            needs_cold_stage = True

    if needs_cold_stage:
        if ram_res.exists() and not ram_res.is_symlink():
            for child in list(ram_res.iterdir()):
                try:
                    if child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                except OSError:
                    pass
        ram_res.mkdir(parents=True, exist_ok=True)
        for dirpath, dirnames, filenames in os.walk(disk_res, followlinks=False):
            dp = Path(dirpath)
            dirnames[:] = [d for d in dirnames if not (dp / d).is_symlink()]
            rel_dir = dp.relative_to(disk_res)
            target_dir = ram_res / rel_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            for fn in filenames:
                if fn.endswith(".tmp"):
                    continue
                src_fp = dp / fn
                if src_fp.is_symlink() or not src_fp.is_file():
                    continue
                dst_fp = target_dir / fn
                _atomic_copy_file(src_fp, dst_fp)
        if (ram_res / ".git").is_dir():
            _atomic_write_text(ram_marker, str(disk_res) + "\n")
        return

    # Warm `/dev/shm/clover-memory` already exists for this backing repo: merge any newer crash-journaled files!
    for root_file in ("SOCIAL_PLAYBOOK.md", "MEMORY.md", "GROWTH_JOURNAL.md"):
        s_f = disk_res / root_file
        d_f = ram_res / root_file
        if s_f.is_file() and not s_f.is_symlink():
            if not d_f.is_file() or s_f.stat().st_mtime_ns > d_f.stat().st_mtime_ns:
                _atomic_copy_file(s_f, d_f)
    for folder in ("people", "relationships", "skills"):
        s_sub = disk_res / folder
        if not s_sub.is_dir() or s_sub.is_symlink():
            continue
        for dirpath, dirnames, filenames in os.walk(s_sub, followlinks=False):
            dp = Path(dirpath)
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and not (dp / d).is_symlink()]
            rel_sub = dp.relative_to(disk_res)
            for fn in filenames:
                if fn.startswith(".") or fn.endswith(".tmp"):
                    continue
                s_fp = dp / fn
                if s_fp.is_symlink() or not s_fp.is_file():
                    continue
                d_fp = ram_res / rel_sub / fn
                if not d_fp.is_file() or s_fp.stat().st_mtime_ns > d_fp.stat().st_mtime_ns:
                    _atomic_copy_file(s_fp, d_fp)


class MemoryGitRepoSyncer:
    """Thread-safe standalone Git repository syncer (+ `/dev/shm` -> NVMe crash journal) for Clover memory."""

    MAX_STAGE_FILE_BYTES: int = 256 * 1024
    DEFAULT_USER_NAME: str = "Clover Memory Bot"
    DEFAULT_USER_EMAIL: str = "clover-memory@cloverframework.com"
    _ROOT_ELIGIBLE_FILES: tuple[str, ...] = ("SOCIAL_PLAYBOOK.md", "MEMORY.md", "GROWTH_JOURNAL.md")
    _GIT_SAFE_FLAGS: tuple[str, ...] = (
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "commit.gpgsign=false",
    )

    def __init__(
        self,
        repo_dir: Path | str,
        *,
        backing_dir: Path | str | None = None,
        debounce_sec: float = 2.0,
    ) -> None:
        self.repo_dir: Path = Path(repo_dir).resolve()
        resolved_backing = Path(backing_dir).resolve() if backing_dir is not None else None
        self.backing_dir: Path | None = (
            resolved_backing if (resolved_backing is not None and resolved_backing != self.repo_dir) else None
        )
        self.in_ram: bool = self.backing_dir is not None
        self.debounce_sec: float = max(0.05, float(debounce_sec))
        self._timer_lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._journal_lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._pending_reason: str = "update"
        self._closed: bool = False
        self._dirty_files: set[str] = set()
        self._last_sync_ts: float = time.time() if (self.repo_dir / ".git").exists() else 0.0
        self._last_sync_status: str = "ram_synced" if self.in_ram else "disk_synced"
        self._mirrored_stats: dict[str, tuple[int, int]] = self._scan_working_tree_stats()
        if self.in_ram:
            _ACTIVE_RAM_SYNCERS.add(self)
            _ensure_sigterm_flush_registered()

    def _scan_working_tree_stats(self) -> dict[str, tuple[int, int]]:
        """Scan ALL real memory working-tree files (unfiltered by Git size/name rules) for local NVMe crash-journaling."""
        stats: dict[str, tuple[int, int]] = {}
        try:
            for item in sorted(self.repo_dir.iterdir(), key=lambda p: p.name):
                if item.name.startswith(".") or item.is_symlink() or not item.is_file():
                    continue
                try:
                    st = item.stat()
                    stats[item.name] = (st.st_mtime_ns, st.st_size)
                except OSError:
                    pass
        except OSError:
            pass
        for folder_name in ("people", "relationships", "skills"):
            root_sub = self.repo_dir / folder_name
            if not root_sub.is_dir() or root_sub.is_symlink():
                continue
            for dirpath, dirnames, filenames in os.walk(root_sub, followlinks=False):
                dp = Path(dirpath)
                dirnames[:] = [
                    d for d in sorted(dirnames) if not d.startswith(".") and not (dp / d).is_symlink()
                ]
                for fn in sorted(filenames):
                    if fn.startswith("."):
                        continue
                    fp = dp / fn
                    if fp.is_symlink() or not fp.is_file():
                        continue
                    try:
                        rel_posix = fp.resolve().relative_to(self.repo_dir).as_posix()
                        st = fp.stat()
                        stats[rel_posix] = (st.st_mtime_ns, st.st_size)
                    except (OSError, ValueError):
                        continue
        return stats

    def mirror_dirty_to_backing_now(self) -> list[str]:
        """Immediately mirror changed/deleted `/dev/shm/clover-memory` files to persistent NVMe `backing_dir`."""
        with self._journal_lock:
            cur_stats = self._scan_working_tree_stats()
            changed_rels: list[str] = []
            for rel_posix, sig in cur_stats.items():
                if self._mirrored_stats.get(rel_posix) != sig:
                    changed_rels.append(rel_posix)
                    if self.backing_dir is not None:
                        src_fp = self.repo_dir / rel_posix
                        dst_fp = self.backing_dir / rel_posix
                        if src_fp.is_file() and not src_fp.is_symlink():
                            try:
                                _atomic_copy_file(src_fp, dst_fp)
                            except OSError:
                                pass
            deleted_rels = [
                r for r in self._mirrored_stats
                if r not in cur_stats and not (self.repo_dir / r).exists()
            ]
            for rel_del in deleted_rels:
                changed_rels.append(rel_del)
                if self.backing_dir is not None:
                    dst_del = self.backing_dir / rel_del
                    try:
                        if dst_del.is_file() and not dst_del.is_symlink():
                            dst_del.unlink()
                    except OSError:
                        pass
            self._mirrored_stats = cur_stats
            if changed_rels:
                self._dirty_files.update(changed_rels)
            return changed_rels

    def _mirror_git_dir_to_backing_locked(self) -> None:
        """Mirror `.git` commits/refs/objects from RAM repo back to persistent NVMe `backing_dir/.git`."""
        if self.backing_dir is None:
            return
        ram_git = self.repo_dir / ".git"
        disk_git = self.backing_dir / ".git"
        if not ram_git.is_dir() or ram_git.is_symlink():
            return
        disk_git.mkdir(parents=True, exist_ok=True)
        for dirpath, dirnames, filenames in os.walk(ram_git, followlinks=False):
            dp = Path(dirpath)
            dirnames[:] = [d for d in dirnames if not (dp / d).is_symlink()]
            rel_g = dp.relative_to(ram_git)
            t_dir = disk_git / rel_g
            t_dir.mkdir(parents=True, exist_ok=True)
            is_obj_dir = len(rel_g.parts) >= 1 and rel_g.parts[0] == "objects" and "info" not in rel_g.parts
            for fn in filenames:
                if fn.endswith((".lock", ".tmp")) or fn == "clover_backing_dir":
                    continue
                s_fp = dp / fn
                if s_fp.is_symlink() or not s_fp.is_file():
                    continue
                d_fp = t_dir / fn
                try:
                    s_st = s_fp.stat()
                    if is_obj_dir and d_fp.is_file() and d_fp.stat().st_size == s_st.st_size:
                        continue
                    if d_fp.is_file():
                        d_st = d_fp.stat()
                        if d_st.st_mtime_ns == s_st.st_mtime_ns and d_st.st_size == s_st.st_size:
                            continue
                    _atomic_copy_file(s_fp, d_fp)
                except OSError:
                    pass

    def has_unsynced_changes(self) -> bool:
        with self._timer_lock:
            has_timer = self._timer is not None
        with self._journal_lock:
            has_dirty = bool(self._dirty_files)
        return has_timer or has_dirty

    def get_ram_sync_status(self) -> dict[str, Any]:
        with self._journal_lock:
            dirty_list = sorted(self._dirty_files)
            last_ts = self._last_sync_ts
            status_s = self._last_sync_status
        dirty_n = len(dirty_list)
        if dirty_n > 0 and status_s in ("ram_synced", "disk_synced"):
            status_s = "ram_dirty" if self.in_ram else "disk_dirty"
        return {
            "in_ram": self.in_ram,
            "ram_dir": str(self.repo_dir) if self.in_ram else "",
            "backing_dir": str(self.backing_dir) if self.backing_dir is not None else str(self.repo_dir),
            "dirty_files": dirty_n,
            "dirty_paths": dirty_list[:20],
            "last_sync_age_s": round(max(0.0, time.time() - last_ts), 2) if last_ts > 0.0 else None,
            "sync_status": status_s,
        }

    def flush_sync_now(self, timeout: float = 5.0, reason: str = "flush_sync_now") -> dict[str, Any]:
        """`atexit`/`SIGTERM`-safe synchronous flush: mirrors RAM crash journal + runs bounded `sync_now`."""
        with self._timer_lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            eff_reason = self._pending_reason or reason
        self.mirror_dirty_to_backing_now()
        return self.sync_now(reason=eff_reason, timeout_budget=max(0.5, float(timeout)))

    def close(self) -> None:
        with self._timer_lock:
            had_timer = self._timer is not None
            self._closed = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        if self.in_ram:
            try:
                self.mirror_dirty_to_backing_now()
                if had_timer and os.environ.get("CLOVER_MEMORY_GIT_AUTOPUSH", "1") != "0":
                    self.sync_now(reason=self._pending_reason or "close_flush", timeout_budget=5.0)
            except Exception:
                pass
            _ACTIVE_RAM_SYNCERS.discard(self)

    def notify_dirty(self, reason: str = "update") -> None:
        clean_r = re.sub(r"[\r\n\t]+", " ", str(reason or "update")).strip()[:72] or "update"
        mirrored = self.mirror_dirty_to_backing_now()
        with self._journal_lock:
            if not mirrored:
                self._dirty_files.add(clean_r)
            self._last_sync_status = "ram_dirty" if self.in_ram else "disk_dirty"
        if os.environ.get("CLOVER_MEMORY_GIT_AUTOPUSH", "1") == "0":
            with self._timer_lock:
                self._pending_reason = clean_r
            return
        with self._timer_lock:
            if self._closed:
                return
            self._pending_reason = clean_r
            if self._timer is not None:
                self._timer.cancel()
            timer = threading.Timer(self.debounce_sec, self._on_debounce_fire)
            timer.daemon = True
            self._timer = timer
            timer.start()

    def _on_debounce_fire(self) -> None:
        with self._timer_lock:
            self._timer = None
            if self._closed:
                return
            reason = self._pending_reason
        try:
            self.sync_now(reason=reason)
        except Exception:
            pass

    @staticmethod
    def _build_git_env() -> dict[str, str]:
        env = dict(os.environ)
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GCM_INTERACTIVE"] = "never"
        env["GIT_PAGER"] = "cat"
        askpass = (os.environ.get("CLOVER_MEMORY_GIT_ASKPASS") or "").strip()
        if askpass and Path(askpass).exists():
            env["GIT_ASKPASS"] = askpass
        else:
            env.pop("GIT_ASKPASS", None)
        return env

    def _git_argv(self, git_bin: str, *args: str) -> list[str]:
        return [
            git_bin,
            *self._GIT_SAFE_FLAGS,
            "-c",
            f"safe.directory={self.repo_dir}",
            "-c",
            f"safe.directory={self.repo_dir.as_posix()}",
            *args,
        ]

    @classmethod
    def _is_disallowed_rel_path(cls, rel_posix: str) -> bool:
        low = rel_posix.lower()
        parts = [p for p in low.split("/") if p]
        if not parts or ".." in parts:
            return True
        if any(p.startswith(".") for p in parts):
            return True
        if "secret" in low or "token" in low or ".sqlite" in low:
            return True
        if not (
            low in ("social_playbook.md", "memory.md", "growth_journal.md")
            or low.startswith(("people/", "relationships/", "skills/"))
        ):
            return True
        if not (low.endswith(".md") or low.endswith(".json")):
            return True
        return False

    def _ensure_local_git_excludes(self, git_bin: str, env: dict[str, str]) -> None:
        try:
            proc = subprocess.run(
                self._git_argv(git_bin, "rev-parse", "--git-path", "info/exclude"),
                cwd=str(self.repo_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return
            raw_excl = Path(proc.stdout.strip())
            excl_p = raw_excl if raw_excl.is_absolute() else (self.repo_dir / raw_excl)
            if excl_p.is_symlink():
                return
            excl_p.parent.mkdir(parents=True, exist_ok=True)
            cur = excl_p.read_text(encoding="utf-8", errors="ignore") if excl_p.is_file() else ""
            lines_set = {ln.strip() for ln in cur.splitlines()}
            needed = [pat for pat in (".fts-cache/", "*.sqlite*", "*.tmp") if pat not in lines_set]
            if needed:
                updated = cur.rstrip("\r\n") + ("\n" if cur.strip() else "") + "\n".join(needed) + "\n"
                _atomic_write_text(excl_p, updated)
        except Exception:
            pass

    def _collect_eligible_stage_paths(self) -> list[str]:
        eligible: list[str] = []
        for root_fn in self._ROOT_ELIGIBLE_FILES:
            rfp = self.repo_dir / root_fn
            if rfp.is_file() and not rfp.is_symlink():
                try:
                    if rfp.stat().st_size <= self.MAX_STAGE_FILE_BYTES:
                        eligible.append(root_fn)
                except OSError:
                    pass
        for folder_name in ("people", "relationships", "skills"):
            root_sub = self.repo_dir / folder_name
            if not root_sub.is_dir() or root_sub.is_symlink():
                continue
            for dirpath, dirnames, filenames in os.walk(root_sub, followlinks=False):
                dp = Path(dirpath)
                dirnames[:] = [
                    d for d in sorted(dirnames) if not d.startswith(".") and not (dp / d).is_symlink()
                ]
                for fn in sorted(filenames):
                    if fn.startswith("."):
                        continue
                    fp = dp / fn
                    if fp.is_symlink() or not fp.is_file():
                        continue
                    try:
                        rel_posix = fp.resolve().relative_to(self.repo_dir).as_posix()
                        sz = fp.stat().st_size
                    except (OSError, ValueError):
                        continue
                    if sz > self.MAX_STAGE_FILE_BYTES or self._is_disallowed_rel_path(rel_posix):
                        continue
                    eligible.append(rel_posix)
        return eligible

    def sync_now(self, reason: str = "sync", *, timeout_budget: float | None = None) -> dict[str, Any]:
        with self._timer_lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

        self.mirror_dirty_to_backing_now()
        cmd_cap = max(1.0, float(timeout_budget)) if timeout_budget is not None else 20.0

        with self._sync_lock:
            if not (self.repo_dir / ".git").exists():
                with self._journal_lock:
                    self._last_sync_status = "ram_no_git" if self.in_ram else "not_a_git_repo"
                return {"ok": False, "committed": False, "error": "not_a_git_repo"}
            git_bin = shutil.which("git")
            if not git_bin:
                return {"ok": False, "committed": False, "error": "git_binary_missing"}

            env = self._build_git_env()
            self._ensure_local_git_excludes(git_bin, env)

            try:
                for cfg_k, cfg_v in (
                    ("user.name", self.DEFAULT_USER_NAME),
                    ("user.email", self.DEFAULT_USER_EMAIL),
                ):
                    chk = subprocess.run(
                        self._git_argv(git_bin, "config", "--get", cfg_k),
                        cwd=str(self.repo_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=min(5.0, cmd_cap),
                        check=False,
                    )
                    if chk.returncode != 0 or not chk.stdout.strip():
                        subprocess.run(
                            self._git_argv(git_bin, "config", "--local", cfg_k, cfg_v),
                            cwd=str(self.repo_dir),
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=min(5.0, cmd_cap),
                            check=False,
                        )

                # Stage tracked deletions under people/, relationships/, skills/, and root markdown files
                present_roots = [
                    r for r in ("people", "relationships", "skills", *self._ROOT_ELIGIBLE_FILES)
                    if (self.repo_dir / r).exists()
                ]
                del_proc = subprocess.run(
                    self._git_argv(
                        git_bin,
                        "ls-files",
                        "--deleted",
                        "--",
                        "people",
                        "relationships",
                        "skills",
                        *self._ROOT_ELIGIBLE_FILES,
                    ),
                    cwd=str(self.repo_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=min(5.0, cmd_cap),
                    check=False,
                )
                deleted_rels = [ln.strip() for ln in (del_proc.stdout or "").splitlines() if ln.strip()]
                if deleted_rels:
                    for i in range(0, len(deleted_rels), 64):
                        subprocess.run(
                            self._git_argv(git_bin, "rm", "--cached", "--ignore-unmatch", "--", *deleted_rels[i : i + 64]),
                            cwd=str(self.repo_dir),
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=min(10.0, cmd_cap),
                            check=False,
                        )

                eligible_paths = self._collect_eligible_stage_paths()
                for i in range(0, len(eligible_paths), 64):
                    subprocess.run(
                        self._git_argv(git_bin, "add", "--", *eligible_paths[i : i + 64]),
                        cwd=str(self.repo_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=min(10.0, cmd_cap),
                        check=False,
                    )

                # Safety guard: unstage any disallowed or oversized file if previously staged
                cached_proc = subprocess.run(
                    self._git_argv(git_bin, "diff", "--cached", "--name-only"),
                    cwd=str(self.repo_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=min(5.0, cmd_cap),
                    check=False,
                )
                staged_files = [ln.strip() for ln in (cached_proc.stdout or "").splitlines() if ln.strip()]
                bad_staged: list[str] = []
                for sf in staged_files:
                    sf_norm = sf.replace("\\", "/").lstrip("/")
                    fp_s = self.repo_dir / sf_norm
                    too_big = fp_s.is_file() and fp_s.stat().st_size > self.MAX_STAGE_FILE_BYTES
                    if self._is_disallowed_rel_path(sf_norm) or too_big or fp_s.is_symlink():
                        bad_staged.append(sf)
                if bad_staged:
                    subprocess.run(
                        self._git_argv(git_bin, "reset", "HEAD", "--", *bad_staged),
                        cwd=str(self.repo_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=min(5.0, cmd_cap),
                        check=False,
                    )

                st_proc = subprocess.run(
                    self._git_argv(git_bin, "status", "--porcelain"),
                    cwd=str(self.repo_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=min(5.0, cmd_cap),
                    check=False,
                )
                porcelain_lines = [ln for ln in (st_proc.stdout or "").splitlines() if ln.strip()]
                has_staged = any(len(ln) >= 2 and ln[0] not in (" ", "?", "!") for ln in porcelain_lines)
                if not porcelain_lines or not has_staged:
                    with self._journal_lock:
                        self._dirty_files.clear()
                        self._last_sync_ts = time.time()
                        self._last_sync_status = "ram_synced" if self.in_ram else "disk_synced"
                    return {"ok": True, "committed": False, "present_roots": present_roots}

                clean_reason = re.sub(r"[\r\n\t]+", " ", str(reason or "sync")).strip()[:72] or "sync"
                commit_proc = subprocess.run(
                    self._git_argv(git_bin, "commit", "--no-gpg-sign", "-m", f"chore(memory): {clean_reason}"),
                    cwd=str(self.repo_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=min(10.0, cmd_cap),
                    check=False,
                )
                if commit_proc.returncode != 0:
                    with self._journal_lock:
                        self._last_sync_status = "ram_sync_error" if self.in_ram else "sync_error"
                    return {
                        "ok": False,
                        "committed": False,
                        "error": (commit_proc.stderr or commit_proc.stdout or "git_commit_failed").strip()[:240],
                    }

                rev_proc = subprocess.run(
                    self._git_argv(git_bin, "rev-parse", "HEAD"),
                    cwd=str(self.repo_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=min(5.0, cmd_cap),
                    check=False,
                )
                commit_sha = (rev_proc.stdout or "").strip()

                pushed = False
                push_error = ""
                rem_proc = subprocess.run(
                    self._git_argv(git_bin, "remote", "get-url", "origin"),
                    cwd=str(self.repo_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=min(5.0, cmd_cap),
                    check=False,
                )
                has_origin = rem_proc.returncode == 0 and bool((rem_proc.stdout or "").strip())
                if has_origin and os.environ.get("CLOVER_MEMORY_GIT_PUSH", "1") != "0":
                    try:
                        pull_proc = subprocess.run(
                            self._git_argv(git_bin, "pull", "--rebase", "--autostash", "origin", "main"),
                            cwd=str(self.repo_dir),
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=min(15.0, cmd_cap),
                            check=False,
                        )
                        if pull_proc.returncode != 0:
                            subprocess.run(
                                self._git_argv(git_bin, "rebase", "--abort"),
                                cwd=str(self.repo_dir),
                                env=env,
                                capture_output=True,
                                text=True,
                                timeout=min(5.0, cmd_cap),
                                check=False,
                            )
                            subprocess.run(
                                self._git_argv(git_bin, "pull", "--no-rebase", "-X", "ours", "--no-edit", "origin", "main"),
                                cwd=str(self.repo_dir),
                                env=env,
                                capture_output=True,
                                text=True,
                                timeout=min(15.0, cmd_cap),
                                check=False,
                            )
                    except (subprocess.TimeoutExpired, OSError) as p_exc:
                        push_error = f"pull_timeout_or_error: {p_exc}"
                        subprocess.run(
                            self._git_argv(git_bin, "rebase", "--abort"),
                            cwd=str(self.repo_dir),
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=min(5.0, cmd_cap),
                            check=False,
                        )
                    try:
                        push_proc = subprocess.run(
                            self._git_argv(git_bin, "push", "origin", "main"),
                            cwd=str(self.repo_dir),
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=min(20.0, cmd_cap),
                            check=False,
                        )
                        if push_proc.returncode == 0:
                            pushed = True
                        else:
                            # Fallback if local branch was initialized as master while pushing to main
                            push_head = subprocess.run(
                                self._git_argv(git_bin, "push", "origin", "HEAD:main"),
                                cwd=str(self.repo_dir),
                                env=env,
                                capture_output=True,
                                text=True,
                                timeout=min(20.0, cmd_cap),
                                check=False,
                            )
                            pushed = push_head.returncode == 0
                            if not pushed:
                                push_error = (push_head.stderr or push_proc.stderr or "push_failed").strip()[:240]
                    except (subprocess.TimeoutExpired, OSError) as u_exc:
                        push_error = f"push_timeout_or_error: {u_exc}"

                self._mirror_git_dir_to_backing_locked()
                with self._journal_lock:
                    self._dirty_files.clear()
                    self._last_sync_ts = time.time()
                    if push_error:
                        self._last_sync_status = "ram_push_error" if self.in_ram else "push_error"
                    else:
                        self._last_sync_status = "ram_synced" if self.in_ram else "disk_synced"

                out_sync: dict[str, Any] = {
                    "ok": True,
                    "committed": True,
                    "commit_sha": commit_sha,
                    "pushed": pushed,
                }
                if push_error:
                    out_sync["push_error"] = push_error
                return out_sync
            except (subprocess.TimeoutExpired, OSError) as exc:
                with self._journal_lock:
                    self._last_sync_status = "ram_sync_error" if self.in_ram else "sync_error"
                return {"ok": False, "committed": False, "error": str(exc)[:240]}


# --- Social Skill Growth Ledger (`Outcome -> Evidence-Cited Lesson -> Active/Decay`) ---
MAX_SOCIAL_CALIBRATION_TOKENS: int = 120

SOCIAL_SIGNAL_RULES: dict[str, str] = {
    "concise_first": "Lead with <=3 crisp sentences (~60 words max) answering the core question first, then offer to go deeper.",
    "deep_thorough": "Provide thorough, detailed step-by-step depth upfront rather than brief summaries.",
    "visual_accompaniment": "Include a clear structured table, diagram, or OpenUI visual alongside explanations.",
    "verify_claims_0b": "Verify numerical and code claims with deterministic 0B/workspace tools before asserting or agreeing.",
}

OPPOSING_SOCIAL_CUES: dict[str, str] = {
    "concise_first": "deep_thorough",
    "deep_thorough": "concise_first",
}

_SOCIAL_CONCISE_RE = re.compile(
    r"(?i)\b(?:too\s+long|don['’]?t\s+complicate|keep\s+it\s+simple|shorter|tl;?dr|in\s+\d+\s+sentences?|be\s+brief|concise)\b"
)
_SOCIAL_DEEP_RE = re.compile(
    r"(?i)\b(?:go\s+deeper|more\s+detail|explain\s+(?:more|thoroughly|in\s+full\s+depth)|elaborate|don['’]?t\s+summarize)\b"
)
_SOCIAL_VISUAL_RE = re.compile(
    r"(?i)\b(?:show\s+(?:me\s+)?a?\s*(?:visual|diagram|chart|table)|draw\s+it)\b"
)
_SOCIAL_VERIFY_RE = re.compile(
    r"(?i)\b(?:check\s+your\s+math|verify\s+that|that\s+number\s+is\s+wrong|unverified\s+assumption|prove\s+it)\b"
)
_SAFE_ACTOR_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SAFE_REL_MD_RE = re.compile(r"^relationships/[A-Za-z0-9._-]{1,64}\.md$")


def _extract_cue_snippet(clean_text: str, match: re.Match[str] | None, fallback: str = "") -> str:
    if match is None:
        return fallback[:120]
    start = max(0, match.start() - 28)
    end = min(len(clean_text), match.end() + 44)
    snip = re.sub(r"\s+", " ", clean_text[start:end]).strip()
    return snip[:120] or fallback[:120]


def detect_social_signals_0b(
    prev_assistant_words: int,
    incoming_text: str,
    *,
    was_stopped: bool = False,
    origin: str = "user",
) -> list[tuple[str, str, str]]:
    """Deterministic `0B` social outcome cue detector returning `(cue_key, rule_template, evidence_snippet)`."""
    _ = origin
    clean_in, _ = scrub_secrets_and_gps_0b(str(incoming_text or "").strip())
    prev_w = max(0, int(prev_assistant_words or 0))
    signals: list[tuple[str, str, str]] = []

    m_concise = _SOCIAL_CONCISE_RE.search(clean_in)
    m_deep = _SOCIAL_DEEP_RE.search(clean_in)
    m_visual = _SOCIAL_VISUAL_RE.search(clean_in)
    m_verify = _SOCIAL_VERIFY_RE.search(clean_in)

    if m_concise is not None:
        signals.append(
            (
                "concise_first",
                SOCIAL_SIGNAL_RULES["concise_first"],
                _extract_cue_snippet(clean_in, m_concise, clean_in),
            )
        )
    elif was_stopped and prev_w >= 90 and m_deep is None:
        stop_ev = f"Stopped {prev_w}-word reply" + (f": {clean_in[:72]}" if clean_in else "")
        signals.append(("concise_first", SOCIAL_SIGNAL_RULES["concise_first"], stop_ev[:120]))

    if m_deep is not None:
        signals.append(
            (
                "deep_thorough",
                SOCIAL_SIGNAL_RULES["deep_thorough"],
                _extract_cue_snippet(clean_in, m_deep, clean_in),
            )
        )

    if m_visual is not None:
        signals.append(
            (
                "visual_accompaniment",
                SOCIAL_SIGNAL_RULES["visual_accompaniment"],
                _extract_cue_snippet(clean_in, m_visual, clean_in),
            )
        )

    if m_verify is not None:
        signals.append(
            (
                "verify_claims_0b",
                SOCIAL_SIGNAL_RULES["verify_claims_0b"],
                _extract_cue_snippet(clean_in, m_verify, clean_in),
            )
        )

    return signals


def _extract_human_pinned_lines(md_text: str) -> list[str]:
    kept: list[str] = []
    seen: set[str] = set()
    for raw_ln in (md_text or "").splitlines():
        if "<!-- human -->" in raw_ln.lower():
            clean_ln, _ = scrub_secrets_and_gps_0b(raw_ln.rstrip())
            if clean_ln and clean_ln not in seen:
                seen.add(clean_ln)
                kept.append(clean_ln)
    return kept


def _clean_human_line_for_prompt(raw_ln: str) -> str:
    txt = re.sub(r"(?i)<!--\s*human\s*-->", "", raw_ln)
    txt = re.sub(r"^[-*•\s]+", "", txt).strip()
    return txt[:140]


class SocialSkillLedger:
    """Evidence-cited social calibration ledger (`candidate` -> `active` across >=2 conversations, opposing decay)."""

    def __init__(
        self,
        root_dir: Path | str,
        *,
        git_syncer: MemoryGitRepoSyncer | None = None,
    ) -> None:
        self.root_dir: Path = Path(root_dir).resolve()
        self.relationships_dir: Path = (self.root_dir / "relationships").resolve()
        self.playbook_path: Path = (self.root_dir / "SOCIAL_PLAYBOOK.md").resolve()
        self.git_syncer = git_syncer
        self._lock = threading.RLock()

    @staticmethod
    def sanitize_actor_id(actor_id: str, *, is_ai_peer: bool = False) -> str:
        raw = str(actor_id or "").strip()
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
        cleaned = re.sub(r"\.{2,}", "_", cleaned)[:64].strip("._-")
        if not cleaned or not _SAFE_ACTOR_ID_RE.fullmatch(cleaned):
            cleaned = "peer_unknown" if is_ai_peer else "companion"
        if is_ai_peer and cleaned.lower().startswith("cmp_"):
            cleaned = f"peer_{cleaned}"[:64]
        return cleaned

    def _actor_paths_locked(self, actor_id: str, *, is_ai_peer: bool) -> tuple[str, Path, Path]:
        safe_id = self.sanitize_actor_id(actor_id, is_ai_peer=is_ai_peer)
        json_p = (self.relationships_dir / f"{safe_id}.json").resolve()
        md_p = (self.relationships_dir / f"{safe_id}.md").resolve()
        if not json_p.is_relative_to(self.relationships_dir) or not md_p.is_relative_to(self.relationships_dir):
            raise ValueError("Resolved relationship path escaped relationships_dir")
        # Prevent AI peer from ever colliding with an existing human relationship file
        if is_ai_peer and json_p.is_file():
            try:
                existing = json.loads(json_p.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and existing.get("actor_kind") == "human":
                    safe_id = f"peer_{safe_id}"[:64]
                    json_p = (self.relationships_dir / f"{safe_id}.json").resolve()
                    md_p = (self.relationships_dir / f"{safe_id}.md").resolve()
            except Exception:
                pass
        return safe_id, json_p, md_p

    def _load_actor_json_locked(self, safe_id: str, json_p: Path, actor_kind: str) -> dict[str, Any]:
        default_state: dict[str, Any] = {
            "actor_id": safe_id,
            "actor_kind": actor_kind,
            "lessons": {},
            "epistemic_notes": [],
        }
        if not json_p.is_file() or json_p.is_symlink():
            return default_state
        try:
            data = json.loads(json_p.read_text(encoding="utf-8"))
        except Exception:
            return default_state
        if not isinstance(data, dict):
            return default_state
        lessons_raw = data.get("lessons") if isinstance(data.get("lessons"), dict) else {}
        lessons_clean: dict[str, dict[str, Any]] = {}
        for k, v in lessons_raw.items():
            if not isinstance(v, dict):
                continue
            lessons_clean[str(k)] = {
                "rule": str(v.get("rule") or SOCIAL_SIGNAL_RULES.get(str(k), "")),
                "status": str(v.get("status") or "candidate"),
                "plus": max(0, int(v.get("plus") or 0)),
                "minus": max(0, int(v.get("minus") or 0)),
                "conv_ids": [str(c) for c in (v.get("conv_ids") or []) if str(c).strip()][:32],
                "evidence": [str(e) for e in (v.get("evidence") or []) if str(e).strip()][:12],
                "human_pinned": bool(v.get("human_pinned", False)),
            }
        ep_raw = data.get("epistemic_notes") if isinstance(data.get("epistemic_notes"), list) else []
        ep_clean: list[dict[str, str]] = []
        for item in ep_raw[-16:]:
            if isinstance(item, dict) and item.get("note"):
                ep_clean.append(
                    {
                        "conv_id": str(item.get("conv_id") or "")[:80],
                        "date": str(item.get("date") or _today_utc_iso())[:16],
                        "note": str(item.get("note") or "")[:180],
                    }
                )
            elif isinstance(item, str) and item.strip():
                ep_clean.append({"conv_id": "", "date": _today_utc_iso(), "note": item.strip()[:180]})
        return {
            "actor_id": str(data.get("actor_id") or safe_id),
            "actor_kind": str(data.get("actor_kind") or actor_kind),
            "lessons": lessons_clean,
            "epistemic_notes": ep_clean,
        }

    def _render_relationship_md_locked(self, state: dict[str, Any], human_lines: list[str]) -> str:
        actor_id = str(state.get("actor_id") or "actor")
        actor_kind = str(state.get("actor_kind") or "human")
        kind_lbl = "AI Peer" if actor_kind == "ai_peer" else "Human Companion"
        lines: list[str] = [
            f"# Relationship Calibration — {actor_id}",
            f"> Kind: {kind_lbl} | Updated: {_today_utc_iso()}",
            "",
        ]
        if human_lines:
            lines.append("## Human-Pinned Guidance")
            lines.extend(human_lines)
            lines.append("")

        lessons = state.get("lessons") if isinstance(state.get("lessons"), dict) else {}
        for sec_status, sec_heading in (
            ("active", "## Active Calibration Rules"),
            ("candidate", "## Candidate Signals (Awaiting 2nd Conversation)"),
            ("retired", "## Retired / Superseded Rules"),
        ):
            matched = [(ck, lv) for ck, lv in lessons.items() if lv.get("status") == sec_status]
            if not matched and sec_status != "active":
                continue
            lines.append(sec_heading)
            if not matched:
                lines.append("- _No active calibration rules promoted yet._")
            else:
                for ck, lv in matched:
                    n_convs = len(lv.get("conv_ids") or [])
                    ev_tail = (lv.get("evidence") or [""])[-1]
                    pin_tag = " [pinned]" if lv.get("human_pinned") else ""
                    lines.append(
                        f"- **{ck}** (+{lv.get('plus', 0)}/-{lv.get('minus', 0)}, {n_convs} convs){pin_tag}: {lv.get('rule', '')}"
                    )
                    if ev_tail:
                        lines.append(f"  - Evidence: `{ev_tail}`")
            lines.append("")

        ep_notes = state.get("epistemic_notes") if isinstance(state.get("epistemic_notes"), list) else []
        if ep_notes:
            lines.append("## Epistemic Verification Notes")
            for en in ep_notes[-8:]:
                if isinstance(en, dict):
                    c_tag = f" ({en['conv_id']})" if en.get("conv_id") else ""
                    lines.append(f"- [{en.get('date', _today_utc_iso())}{c_tag}] {en.get('note', '')}")
            lines.append("")

        return "\n".join(lines).strip() + "\n"

    def _sync_human_pinned_flags_locked(self, lessons: dict[str, dict[str, Any]], human_lines: list[str]) -> None:
        if not human_lines:
            return
        joined_low = "\n".join(human_lines).lower()
        for ck, lv in lessons.items():
            if ck.lower() in joined_low:
                lv["human_pinned"] = True
                lv["status"] = "active"

    def _rebuild_social_playbook_locked(self) -> None:
        """Synthesize `SOCIAL_PLAYBOOK.md` strictly from `actor_kind == 'human'` evidence + `<!-- human -->` lines."""
        existing_pb = ""
        if self.playbook_path.is_file() and not self.playbook_path.is_symlink():
            try:
                existing_pb = self.playbook_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                existing_pb = ""
        human_lines = _extract_human_pinned_lines(existing_pb)

        agg: dict[str, dict[str, Any]] = {}
        if self.relationships_dir.is_dir() and not self.relationships_dir.is_symlink():
            for jp in sorted(self.relationships_dir.glob("*.json")):
                if not jp.is_file() or jp.is_symlink():
                    continue
                try:
                    st = json.loads(jp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(st, dict) or st.get("actor_kind") != "human":
                    continue
                l_map = st.get("lessons") if isinstance(st.get("lessons"), dict) else {}
                for ck, lv in l_map.items():
                    if not isinstance(lv, dict):
                        continue
                    slot = agg.setdefault(
                        ck,
                        {
                            "rule": str(lv.get("rule") or SOCIAL_SIGNAL_RULES.get(ck, "")),
                            "plus": 0,
                            "minus": 0,
                            "conv_ids": [],
                            "evidence": [],
                            "human_pinned": False,
                        },
                    )
                    slot["plus"] += max(0, int(lv.get("plus") or 0))
                    slot["minus"] += max(0, int(lv.get("minus") or 0))
                    for c_i in lv.get("conv_ids") or []:
                        if c_i and c_i not in slot["conv_ids"]:
                            slot["conv_ids"].append(str(c_i))
                    for ev_i in lv.get("evidence") or []:
                        if ev_i and ev_i not in slot["evidence"]:
                            slot["evidence"].append(str(ev_i))
                    if lv.get("human_pinned"):
                        slot["human_pinned"] = True

        for ck, slot in agg.items():
            net = int(slot["plus"]) - int(slot["minus"])
            n_c = len(slot["conv_ids"])
            if slot["human_pinned"] or (n_c >= 2 and net >= 2):
                slot["status"] = "active"
            elif net <= 0:
                slot["status"] = "retired"
            else:
                slot["status"] = "candidate"

        self._sync_human_pinned_flags_locked(agg, human_lines)

        pb_lines: list[str] = [
            "# Clover Social Playbook",
            f"> Evidence-backed human communication principles (Updated: {_today_utc_iso()})",
            "",
        ]
        if human_lines:
            pb_lines.append("## Human-Pinned Principles")
            pb_lines.extend(human_lines)
            pb_lines.append("")

        pb_lines.append("## Active Principles")
        active_items = [(ck, s) for ck, s in agg.items() if s.get("status") == "active"]
        if active_items:
            for ck, s in active_items:
                pb_lines.append(
                    f"- **{ck}** (+{s['plus']}/-{s['minus']}, {len(s['conv_ids'])} convs): {s['rule']}"
                )
        else:
            pb_lines.append("- _No promoted global principles yet (requires >=2 distinct human conversations)._")
        pb_lines.append("")

        cand_items = [(ck, s) for ck, s in agg.items() if s.get("status") == "candidate"]
        if cand_items:
            pb_lines.append("## Candidate Observations")
            for ck, s in cand_items:
                pb_lines.append(
                    f"- **{ck}** (+{s['plus']}/-{s['minus']}, {len(s['conv_ids'])} conv): {s['rule']}"
                )
            pb_lines.append("")

        ret_items = [(ck, s) for ck, s in agg.items() if s.get("status") == "retired"]
        if ret_items:
            pb_lines.append("## Retired Principles")
            for ck, s in ret_items:
                pb_lines.append(f"- **{ck}** (+{s['plus']}/-{s['minus']}): {s['rule']}")
            pb_lines.append("")

        _atomic_write_text(self.playbook_path, "\n".join(pb_lines).strip() + "\n")

    def record_signals(
        self,
        actor_id: str,
        conversation_id: str,
        signals: Sequence[tuple[str, str, str]],
        *,
        origin: str = "user",
    ) -> dict[str, Any]:
        """Apply outcome cues with 2-conversation promotion, opposing decay, and strict AI-peer isolation."""
        is_peer = str(origin or "user").strip().lower() == "ai_peer"
        actor_kind = "ai_peer" if is_peer else "human"
        conv_clean = re.sub(r"[^A-Za-z0-9._:-]+", "_", str(conversation_id or "default").strip())[:80] or "default"

        with self._lock:
            safe_id, json_p, md_p = self._actor_paths_locked(actor_id, is_ai_peer=is_peer)
            state = self._load_actor_json_locked(safe_id, json_p, actor_kind)
            if not signals:
                return state

            existing_md = ""
            if md_p.is_file() and not md_p.is_symlink():
                try:
                    existing_md = md_p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    existing_md = ""
            human_lines = _extract_human_pinned_lines(existing_md)
            lessons: dict[str, dict[str, Any]] = state["lessons"]
            self._sync_human_pinned_flags_locked(lessons, human_lines)

            for cue_key, rule_tmpl, ev_raw in signals:
                ck = str(cue_key or "").strip()
                if not ck:
                    continue
                ev_clean, _ = scrub_secrets_and_gps_0b(str(ev_raw or "").strip())
                ev_entry = f"[{_today_utc_iso()} · {conv_clean}] {ev_clean[:120]}".strip()

                cur = lessons.get(ck)
                if cur is None:
                    cur = {
                        "rule": str(rule_tmpl or SOCIAL_SIGNAL_RULES.get(ck, "")),
                        "status": "candidate",
                        "plus": 0,
                        "minus": 0,
                        "conv_ids": [],
                        "evidence": [],
                        "human_pinned": False,
                    }
                    lessons[ck] = cur

                cur["plus"] = int(cur.get("plus", 0)) + 1
                if conv_clean not in cur["conv_ids"]:
                    cur["conv_ids"].append(conv_clean)
                    cur["conv_ids"] = cur["conv_ids"][-32:]
                if ev_clean and ev_entry not in cur["evidence"]:
                    cur["evidence"].append(ev_entry)
                    cur["evidence"] = cur["evidence"][-12:]

                net_score = int(cur["plus"]) - int(cur["minus"])
                n_convs = len(cur["conv_ids"])
                if cur.get("human_pinned"):
                    cur["status"] = "active"
                elif n_convs >= 2 and net_score >= 2:
                    cur["status"] = "active"
                elif net_score <= 0:
                    cur["status"] = "retired"
                else:
                    cur["status"] = "candidate"

                opp_key = OPPOSING_SOCIAL_CUES.get(ck)
                if opp_key and opp_key in lessons:
                    opp = lessons[opp_key]
                    opp["minus"] = int(opp.get("minus", 0)) + 1
                    if not opp.get("human_pinned") and (int(opp["plus"]) - int(opp["minus"]) <= 0):
                        opp["status"] = "retired"

            self.relationships_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(json_p, json.dumps(state, indent=2, ensure_ascii=False) + "\n")
            _atomic_write_text(md_p, self._render_relationship_md_locked(state, human_lines))

            # CRITICAL INVARIANT: External AI peers can NEVER modify SOCIAL_PLAYBOOK.md!
            if not is_peer:
                self._rebuild_social_playbook_locked()

        if self.git_syncer is not None:
            self.git_syncer.notify_dirty(f"social-{actor_kind}-{safe_id}")
        return state

    def record_epistemic_peer_outcome(
        self,
        peer_id: str,
        conversation_id: str,
        note: str,
    ) -> dict[str, Any]:
        """Record 0B verification outcome (`exact_bigint_math_0b` / `inspect_code_ast_0b`) on an AI peer file."""
        clean_note, _ = scrub_secrets_and_gps_0b(str(note or "").strip())
        clean_note = re.sub(r"\s+", " ", clean_note).strip()[:180]
        conv_clean = re.sub(r"[^A-Za-z0-9._:-]+", "_", str(conversation_id or "peer").strip())[:80] or "peer"
        with self._lock:
            safe_id, json_p, md_p = self._actor_paths_locked(peer_id, is_ai_peer=True)
            state = self._load_actor_json_locked(safe_id, json_p, "ai_peer")
            if not clean_note:
                return state
            existing_md = ""
            if md_p.is_file() and not md_p.is_symlink():
                try:
                    existing_md = md_p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    existing_md = ""
            human_lines = _extract_human_pinned_lines(existing_md)
            ep_list: list[dict[str, str]] = list(state.get("epistemic_notes") or [])
            entry = {"conv_id": conv_clean, "date": _today_utc_iso(), "note": clean_note}
            if not any(e.get("conv_id") == conv_clean and e.get("note") == clean_note for e in ep_list):
                ep_list.append(entry)
            state["epistemic_notes"] = ep_list[-12:]
            self.relationships_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(json_p, json.dumps(state, indent=2, ensure_ascii=False) + "\n")
            _atomic_write_text(md_p, self._render_relationship_md_locked(state, human_lines))
        if self.git_syncer is not None:
            self.git_syncer.notify_dirty(f"peer-epistemic-{safe_id}")
        return state

    def load_actor_state(self, actor_id: str, *, origin: str = "user") -> dict[str, Any]:
        is_peer = str(origin or "user").strip().lower() == "ai_peer"
        with self._lock:
            safe_id, json_p, _ = self._actor_paths_locked(actor_id, is_ai_peer=is_peer)
            return self._load_actor_json_locked(safe_id, json_p, "ai_peer" if is_peer else "human")

    def _active_playbook_rules_locked(self) -> list[str]:
        if not self.playbook_path.is_file() or self.playbook_path.is_symlink():
            return []
        try:
            pb_txt = self.playbook_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        rules: list[str] = []
        for h_ln in _extract_human_pinned_lines(pb_txt):
            cleaned_h = _clean_human_line_for_prompt(h_ln)
            if cleaned_h and cleaned_h not in rules:
                rules.append(cleaned_h)
        in_active = False
        for raw_ln in pb_txt.splitlines():
            ln = raw_ln.strip()
            if ln.startswith("## "):
                in_active = ln.lower().startswith("## active principles")
                continue
            if in_active and ln.startswith("- ") and not ln.startswith("- _No "):
                # Extract rule text after `: ` if formatted `- **key** (...): rule`
                m_r = re.match(r"^-\s+\*\*[^*]+\*\*[^:]*:\s*(.+)$", ln)
                r_txt = m_r.group(1).strip() if m_r else ln[2:].strip()
                if r_txt and r_txt not in rules:
                    rules.append(r_txt)
        return rules

    def render_social_calibration_block(
        self,
        *,
        companion_id: str = "",
        origin: str = "user",
        peer_id: str = "",
    ) -> str:
        """Render `<= 120`-token `[Social Calibration ...]` block (returns `''` when no active rules exist)."""
        is_peer = str(origin or "user").strip().lower() == "ai_peer"
        with self._lock:
            if is_peer:
                if not str(peer_id or "").strip():
                    return ""
                safe_p, json_p, md_p = self._actor_paths_locked(peer_id, is_ai_peer=True)
                state = self._load_actor_json_locked(safe_p, json_p, "ai_peer")
                active_rules: list[str] = []
                if md_p.is_file() and not md_p.is_symlink():
                    try:
                        for h_ln in _extract_human_pinned_lines(md_p.read_text(encoding="utf-8", errors="replace")):
                            ch = _clean_human_line_for_prompt(h_ln)
                            if ch and ch not in active_rules:
                                active_rules.append(ch)
                    except OSError:
                        pass
                for lv in (state.get("lessons") or {}).values():
                    if isinstance(lv, dict) and lv.get("status") == "active" and lv.get("rule"):
                        r_s = str(lv["rule"]).strip()
                        if r_s and r_s not in active_rules:
                            active_rules.append(r_s)
                if not active_rules:
                    return ""
                ep_notes = [
                    str(e.get("note") or "").strip()
                    for e in (state.get("epistemic_notes") or [])[-2:]
                    if isinstance(e, dict) and str(e.get("note") or "").strip()
                ]
                rules_str = "; ".join(active_rules)
                ep_str = "; ".join(ep_notes) if ep_notes else "none yet"
                block = f"[Social Calibration with Peer '{peer_id}': {rules_str} | Epistemic notes: {ep_str}]"
                if _estimate_tokens_fast(block) > MAX_SOCIAL_CALIBRATION_TOKENS:
                    max_ch = max(80, int((MAX_SOCIAL_CALIBRATION_TOKENS - 6) * 3.5))
                    block = block[: max_ch - 2].rstrip() + "…]"
                return block

            # Human companion calibration: merge relationships/<safe_companion_id> + SOCIAL_PLAYBOOK.md active rules
            human_rules: list[str] = []
            if str(companion_id or "").strip():
                safe_c, json_c, md_c = self._actor_paths_locked(companion_id, is_ai_peer=False)
                st_c = self._load_actor_json_locked(safe_c, json_c, "human")
                if md_c.is_file() and not md_c.is_symlink():
                    try:
                        for h_ln in _extract_human_pinned_lines(md_c.read_text(encoding="utf-8", errors="replace")):
                            ch = _clean_human_line_for_prompt(h_ln)
                            if ch and ch not in human_rules:
                                human_rules.append(ch)
                    except OSError:
                        pass
                for lv in (st_c.get("lessons") or {}).values():
                    if isinstance(lv, dict) and lv.get("status") == "active" and lv.get("rule"):
                        r_s = str(lv["rule"]).strip()
                        if r_s and r_s not in human_rules:
                            human_rules.append(r_s)

            for pb_r in self._active_playbook_rules_locked():
                if pb_r not in human_rules:
                    human_rules.append(pb_r)

            if not human_rules:
                return ""

            prefix = "[Social Calibration: "
            suffix = "]"
            chosen: list[str] = []
            for r_item in human_rules:
                cand = prefix + " | ".join([*chosen, r_item]) + suffix
                if _estimate_tokens_fast(cand) > MAX_SOCIAL_CALIBRATION_TOKENS and chosen:
                    break
                chosen.append(r_item)
            rendered = prefix + " | ".join(chosen) + suffix
            if _estimate_tokens_fast(rendered) > MAX_SOCIAL_CALIBRATION_TOKENS:
                max_ch = max(80, int((MAX_SOCIAL_CALIBRATION_TOKENS - 6) * 3.5))
                rendered = rendered[: max_ch - 2].rstrip() + "…]"
            return rendered


class CompanionMemoryStore:
    """Thread-safe accountless companion profile & RAM-resident `/dev/shm/clover-memory` store."""

    def __init__(
        self,
        base_dir: Path | str | None = None,
        *,
        state_root: Path | str | None = None,
        git_repo_dir: Path | str | None = None,
        shm_dir: Path | str | None = None,
        use_shm: bool | None = None,
        debounce_sec: float = 2.0,
    ) -> None:
        env_repo = (os.environ.get("CLOVER_MEMORY_REPO_DIR") or "").strip()
        effective_git_arg = git_repo_dir
        if effective_git_arg is None and base_dir is None and state_root is None and env_repo:
            effective_git_arg = env_repo

        disk_repo: Path | None = (
            Path(effective_git_arg).resolve() if effective_git_arg is not None else None
        )
        shm_env_flag = (os.environ.get("CLOVER_MEMORY_USE_SHM") or "1").strip()
        shm_dir_env = (os.environ.get("CLOVER_MEMORY_SHM_DIR") or "").strip()

        want_shm = False
        target_ram_dir: Path | None = None
        if disk_repo is not None and use_shm is not False and shm_env_flag != "0":
            if shm_dir is not None:
                target_ram_dir = Path(shm_dir).resolve()
                want_shm = True
            elif shm_dir_env:
                target_ram_dir = Path(shm_dir_env).resolve()
                want_shm = True
            elif sys.platform.startswith("linux") and Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK | os.X_OK):
                if use_shm is True or (env_repo and disk_repo == Path(env_repo).resolve()):
                    target_ram_dir = Path("/dev/shm/clover-memory")
                    want_shm = True

        self.disk_repo_dir: Path | None = disk_repo
        self.ram_repo_dir: Path | None = None
        self._in_ram: bool = False

        if want_shm and disk_repo is not None and target_ram_dir is not None and target_ram_dir != disk_repo:
            _stage_backing_repo_into_ram(disk_repo, target_ram_dir)
            self.ram_repo_dir = target_ram_dir
            self._in_ram = True
            active_repo: Path | None = target_ram_dir
        else:
            active_repo = disk_repo

        if self._in_ram and active_repo is not None and disk_repo is not None:
            if base_dir is not None:
                orig_p = Path(base_dir).resolve()
                orig_people = orig_p if orig_p.name == "people" else (orig_p / "people")
                if orig_people.is_relative_to(disk_repo):
                    self.people_dir: Path = (active_repo / orig_people.relative_to(disk_repo)).resolve()
                else:
                    self.people_dir = (active_repo / "people").resolve()
            else:
                self.people_dir = (active_repo / "people").resolve()
        elif base_dir is not None:
            p = Path(base_dir).resolve()
            self.people_dir = p if p.name == "people" else (p / "people")
        elif state_root is not None:
            p = Path(state_root).resolve()
            self.people_dir = p if p.name == "people" else (p / "people")
        elif active_repo is not None:
            self.people_dir = (active_repo / "people").resolve()
        else:
            self.people_dir = (Path.cwd() / ".clover_state" / "people").resolve()

        self.base_dir: Path = self.people_dir
        self.git_repo_dir: Path | None = active_repo
        self.git_syncer: MemoryGitRepoSyncer | None = (
            MemoryGitRepoSyncer(
                active_repo,
                backing_dir=disk_repo if self._in_ram else None,
                debounce_sec=debounce_sec,
            )
            if active_repo is not None
            else None
        )
        social_root = active_repo if active_repo is not None else self.people_dir.parent
        self.root_memory_dir: Path = social_root.resolve()
        self.skills_dir: Path = (social_root / "skills").resolve()
        self.social_ledger = SocialSkillLedger(social_root, git_syncer=self.git_syncer)
        self._lock = threading.RLock()
        self._hot_graphs: dict[str, Any] = {}
        self._ctx_list_cache: dict[str, tuple[tuple[int, ...], list[dict[str, Any]]]] = {}

    def close(self) -> None:
        if self.git_syncer is not None:
            self.git_syncer.close()

    def flush_sync_now(self, timeout: float = 5.0) -> dict[str, Any]:
        """Synchronously mirror dirty RAM files and flush Git commit + push within `timeout` seconds."""
        if self.git_syncer is None:
            return {"ok": True, "committed": False, "in_ram": False}
        return self.git_syncer.flush_sync_now(timeout=timeout, reason="flush_sync_now")

    def get_ram_sync_status(self) -> dict[str, Any]:
        """Return RAM-staging & Git sync telemetry for `GPUBodyAwarenessOrgan`."""
        if self.git_syncer is not None:
            return self.git_syncer.get_ram_sync_status()
        return {
            "in_ram": False,
            "ram_dir": "",
            "backing_dir": str(self.people_dir.parent),
            "dirty_files": 0,
            "dirty_paths": [],
            "last_sync_age_s": None,
            "sync_status": "disk_only",
        }

    def remember(
        self,
        owner_id: str = "project",
        companion_id: str = "",
        *,
        fact: str = "",
        key: str = "",
        category: str = "preferences_and_style",
        growth_note: str = "",
        memory_markdown: str = "",
    ) -> dict[str, Any]:
        """Write durable memory/growth notes immediately in RAM (`/dev/shm/clover-memory`) + disk journal + debounced Git sync."""
        eff_cid = self.mint_or_validate_companion_id(companion_id) if not companion_id else companion_id
        _, pdir = self._person_dir(owner_id, eff_cid)
        today_s = _today_utc_iso()
        wrote_files: list[str] = []

        with self._lock:
            prof = self.load_profile(owner_id, eff_cid)
            if fact and str(fact).strip():
                facts_cur = list(prof.get("facts") or [])
                facts_upd, did_change = self._upsert_fact_list(
                    facts_cur,
                    key=key or "note",
                    category=category,
                    value=str(fact).strip(),
                    confidence=0.95,
                )
                if did_change:
                    prof["facts"] = facts_upd
                    prof = self._save_profile_locked(pdir, prof)
                    wrote_files.append(f"people/{pdir.name}/memory.md")

            if memory_markdown and str(memory_markdown).strip():
                clean_mem, _ = scrub_secrets_and_gps_0b(str(memory_markdown).strip())
                if clean_mem:
                    mem_root_fp = self.root_memory_dir / "MEMORY.md"
                    _atomic_write_text(mem_root_fp, clean_mem.rstrip() + "\n")
                    self._fts_upsert_locked(pdir, "MEMORY.md", "Long-Term Server Memory", clean_mem)
                    wrote_files.append("MEMORY.md")

            if growth_note and str(growth_note).strip():
                clean_gr, _ = scrub_secrets_and_gps_0b(re.sub(r"\s+", " ", str(growth_note).strip())[:320])
                if clean_gr:
                    gj_fp = self.root_memory_dir / "GROWTH_JOURNAL.md"
                    existing_gj = (
                        gj_fp.read_text(encoding="utf-8", errors="replace")
                        if (gj_fp.is_file() and not gj_fp.is_symlink())
                        else "# Clover Growth Journal\n\n"
                    )
                    bullet = f"- [{today_s}] {clean_gr}"
                    if bullet not in existing_gj:
                        updated_gj = existing_gj.rstrip() + "\n" + bullet + "\n"
                        _atomic_write_text(gj_fp, updated_gj)
                        self._fts_upsert_locked(pdir, "GROWTH_JOURNAL.md", "Clover Growth Journal", updated_gj)
                        wrote_files.append("GROWTH_JOURNAL.md")

            if wrote_files:
                self._notify_git_dirty("remember")

        return {
            "ok": True,
            "companion_id": eff_cid,
            "in_ram": self._in_ram,
            "wrote_files": wrote_files,
            "profile": prof,
        }

    def recall_relevant(
        self,
        owner_id: str = "project",
        companion_id: str = "",
        query: str = "",
        *,
        file_rel_path: str = "",
        max_tokens: int = 650,
    ) -> dict[str, Any]:
        """Pure RAM `/dev/shm` speed recall wrapper around `recall_context`."""
        eff_cid = self.mint_or_validate_companion_id(companion_id) if not companion_id else companion_id
        return self.recall_context(
            owner_id,
            eff_cid,
            query=query,
            file_rel_path=file_rel_path,
            max_tokens=max_tokens,
        )

    def _notify_git_dirty(self, reason: str) -> None:
        if self.git_syncer is not None:
            self.git_syncer.notify_dirty(reason)

    def _fts_db_path_locked(self, pdir: Path) -> Path:
        if self.git_repo_dir is not None:
            legacy_db = pdir / "fts.sqlite"
            if legacy_db.is_file():
                try:
                    legacy_db.unlink()
                except OSError:
                    pass
            cache_dir = (self.git_repo_dir / ".fts-cache" / pdir.name).resolve()
            cache_dir.mkdir(parents=True, exist_ok=True)
            return cache_dir / "fts.sqlite"
        return pdir / "fts.sqlite"

    def record_social_signals(
        self,
        actor_id: str,
        conversation_id: str,
        signals: Sequence[tuple[str, str, str]],
        *,
        origin: str = "user",
    ) -> dict[str, Any]:
        return self.social_ledger.record_signals(
            actor_id=actor_id,
            conversation_id=conversation_id,
            signals=signals,
            origin=origin,
        )

    def record_epistemic_peer_outcome(
        self,
        peer_id: str,
        conversation_id: str,
        note: str,
    ) -> dict[str, Any]:
        return self.social_ledger.record_epistemic_peer_outcome(peer_id, conversation_id, note)

    def render_social_calibration_block(
        self,
        *,
        companion_id: str = "",
        origin: str = "user",
        peer_id: str = "",
    ) -> str:
        return self.social_ledger.render_social_calibration_block(
            companion_id=companion_id,
            origin=origin,
            peer_id=peer_id,
        )

    @staticmethod
    def mint_or_validate_companion_id(raw_id: str = "") -> str:
        return mint_or_validate_companion_id(raw_id)

    def _person_dir(self, owner_id: str, companion_id: str) -> tuple[str, Path]:
        safe_owner = _sanitize_owner_id(owner_id)
        safe_cid = _sanitize_storage_companion_id(companion_id)
        pdir = (self.people_dir / safe_cid).resolve()
        if not pdir.is_relative_to(self.people_dir):
            raise ValueError("Resolved companion directory escaped people_dir")
        if safe_owner and safe_owner != safe_cid:
            legacy_dir = (self.people_dir / safe_owner / safe_cid).resolve()
            if (
                legacy_dir != pdir
                and legacy_dir.is_relative_to(self.people_dir)
                and (legacy_dir / "profile.json").is_file()
                and not (pdir / "profile.json").is_file()
            ):
                with self._lock:
                    if not (pdir / "profile.json").is_file() and (legacy_dir / "profile.json").is_file():
                        pdir.mkdir(parents=True, exist_ok=True)
                        for child in legacy_dir.iterdir():
                            if child.is_symlink():
                                continue
                            dest = pdir / child.name
                            if child.is_dir() and not dest.exists():
                                shutil.copytree(child, dest)
                            elif child.is_file() and not dest.exists():
                                shutil.copy2(child, dest)
        return safe_cid, pdir

    def _legacy_person_dir(self, owner_id: str, companion_id: str) -> Path | None:
        safe_owner = _sanitize_owner_id(owner_id)
        safe_cid = _sanitize_storage_companion_id(companion_id)
        if not safe_owner or safe_owner == safe_cid:
            return None
        cand = (self.people_dir / safe_owner / safe_cid).resolve()
        return cand if cand.is_relative_to(self.people_dir) else None

    def _resolve_safe_memory_rel_path(self, pdir: Path, rel_path: str) -> tuple[str, Path] | None:
        norm = str(rel_path or "").strip().replace("\\", "/").lstrip("/")
        if not norm or ".." in norm.split("/"):
            return None
        m_skill = re.fullmatch(r"skills/([a-z0-9][a-z0-9-]{1,52})/SKILL\.md", norm)
        if m_skill:
            if self.skills_dir.exists() and self.skills_dir.is_symlink():
                return None
            s_dir = self.skills_dir / m_skill.group(1)
            if s_dir.exists() and s_dir.is_symlink():
                return None
            s_fp = s_dir / "SKILL.md"
            if s_fp.exists() and s_fp.is_symlink():
                return None
            resolved_s = s_fp.resolve()
            if not resolved_s.is_relative_to(self.skills_dir):
                return None
            return norm, resolved_s
        if norm in ("MEMORY.md", "GROWTH_JOURNAL.md"):
            root_fp = self.root_memory_dir / norm
            if root_fp.exists() and root_fp.is_symlink():
                return None
            resolved_r = root_fp.resolve()
            if not resolved_r.is_relative_to(self.root_memory_dir):
                return None
            return norm, resolved_r
        if norm not in ("INDEX.md", "memory.md") and not (
            _SAFE_TOPIC_REL_RE.fullmatch(norm) or _SAFE_EPISODE_REL_RE.fullmatch(norm)
        ):
            return None
        if pdir.is_symlink():
            return None
        cand = pdir / norm
        if cand.parent != pdir and cand.parent.exists() and cand.parent.is_symlink():
            return None
        if cand.exists() and cand.is_symlink():
            return None
        resolved = cand.resolve()
        if (
            not resolved.is_relative_to(pdir)
            and not resolved.is_relative_to(self.skills_dir)
            and not resolved.is_relative_to(self.root_memory_dir)
        ):
            return None
        return norm, resolved

    def _iter_active_skills_locked(self) -> list[dict[str, Any]]:
        if not self.skills_dir.is_dir() or self.skills_dir.is_symlink():
            return []
        found: list[dict[str, Any]] = []
        for s_dir in sorted(self.skills_dir.iterdir()):
            if not s_dir.is_dir() or s_dir.is_symlink() or s_dir.name.startswith("."):
                continue
            sk_fp = s_dir / "SKILL.md"
            if not sk_fp.is_file() or sk_fp.is_symlink():
                continue
            meta_fp = s_dir / "meta.json"
            meta_d: dict[str, Any] = {}
            if meta_fp.is_file() and not meta_fp.is_symlink():
                try:
                    meta_d = json.loads(meta_fp.read_text(encoding="utf-8"))
                except Exception:
                    meta_d = {}
            status_s = str(meta_d.get("status") or "active").strip().lower()
            raw_md = sk_fp.read_text(encoding="utf-8", errors="replace")
            if re.search(r"(?im)^status:\s*deprecated\b", raw_md):
                status_s = "deprecated"
            if status_s == "deprecated":
                continue
            m_desc = re.search(r"(?im)^description:\s*(.+)$", raw_md)
            desc = (
                m_desc.group(1).strip().strip("\"'")
                if m_desc
                else str(meta_d.get("description") or s_dir.name.replace("-", " ").title())
            )
            desc_clean, _ = scrub_secrets_and_gps_0b(desc)
            st = sk_fp.stat()
            found.append(
                {
                    "slug": s_dir.name,
                    "path": f"skills/{s_dir.name}/SKILL.md",
                    "abs_path": str(sk_fp),
                    "kind": "skill",
                    "title": str(meta_d.get("name") or s_dir.name),
                    "summary": desc_clean[:120],
                    "body": raw_md,
                    "updated_at": round(st.st_mtime, 3),
                    "size_bytes": st.st_size,
                }
            )
        found.sort(key=lambda x: float(x.get("updated_at") or 0.0), reverse=True)
        return found

    def promote_or_import_skill(
        self,
        owner_id: str,
        companion_id: str,
        *,
        slug: str,
        description: str,
        body_markdown: str,
        source: str = "imported",
        origin: str = "user",
        verified_outcome: bool = False,
        cycles_compressed_from: int = 0,
        verify_cmd: str = "",
        script_path: str | Path | None = None,
        evidence: str = "",
    ) -> dict[str, Any]:
        """8-Rule Anti-Poisoning Gate for importing (`Claude` / `CLI-Anything` `SKILL.md`) or crystallizing procedural skills."""
        if str(origin or "user").strip().lower() == "ai_peer":
            return {"ok": False, "reason": "ai_peer_forbidden", "error": "External AI peers cannot write procedural skills."}
        src_norm = "crystallized" if str(source or "").strip().lower() == "crystallized" else "imported"
        if src_norm == "crystallized":
            if not verified_outcome:
                return {"ok": False, "reason": "unverified_outcome", "error": "Self-crystallized skills require a VERIFIED outcome."}
            if int(cycles_compressed_from or 0) < 3:
                return {"ok": False, "reason": "insufficient_compression", "error": "Self-crystallized skills require >= 3 compressed discovery cycles."}

        safe_slug = _normalize_kebab_slug(slug or description, fallback="custom-skill")[:48]
        clean_desc, _ = scrub_secrets_and_gps_0b(str(description or safe_slug).strip())
        clean_desc = re.sub(r"\s+", " ", clean_desc)[:160]
        clean_body, _ = scrub_secrets_and_gps_0b(str(body_markdown or "").strip())
        # Strip any existing frontmatter so we write one canonical frontmatter header
        clean_body = re.sub(r"\A---\s*\r?\n[\s\S]*?\r?\n---\s*\r?\n?", "", clean_body).strip()[:2600]
        if not clean_body:
            return {"ok": False, "reason": "empty_body", "error": "Skill body markdown must be non-empty."}

        script_sha = ""
        if script_path is not None:
            sp_p = Path(script_path)
            if not sp_p.is_file() or sp_p.is_symlink():
                return {"ok": False, "reason": "missing_script", "error": f"Companion script not found: {sp_p}"}
            script_sha = hashlib.sha256(sp_p.read_bytes()).hexdigest()

        clean_vcmd = re.sub(r"[\r\n]+", " ", str(verify_cmd or "").strip())[:160]
        clean_ev, _ = scrub_secrets_and_gps_0b(re.sub(r"\s+", " ", str(evidence or "").strip())[:140])
        today_s = _today_utc_iso()

        _, pdir = self._person_dir(owner_id, companion_id)
        with self._lock:
            self.skills_dir.mkdir(parents=True, exist_ok=True)
            existing_dirs = [d for d in self.skills_dir.iterdir() if d.is_dir() and not d.is_symlink() and not d.name.startswith(".")]
            s_dir = (self.skills_dir / safe_slug).resolve()
            if not s_dir.is_relative_to(self.skills_dir):
                raise ValueError("Invalid skill slug")
            if not s_dir.exists() and len(existing_dirs) >= 60:
                existing_dirs.sort(key=lambda d: d.stat().st_mtime)
                shutil.rmtree(existing_dirs[0], ignore_errors=True)
            s_dir.mkdir(parents=True, exist_ok=True)

            meta_fp = s_dir / "meta.json"
            prev_ver = 0
            if meta_fp.is_file():
                try:
                    prev_ver = int(json.loads(meta_fp.read_text(encoding="utf-8")).get("version") or 0)
                except Exception:
                    prev_ver = 0
            next_ver = prev_ver + 1
            fm_lines = [
                "---",
                f"name: {safe_slug}",
                f"description: {clean_desc}",
                f"version: {next_ver}",
                f"source: {src_norm}",
                "status: active",
                f"updated: {today_s}",
            ]
            if clean_vcmd:
                fm_lines.append(f"verify_cmd: {clean_vcmd}")
            if script_sha:
                fm_lines.append(f"sha256: {script_sha}")
            if clean_ev:
                fm_lines.append(f"evidence: {clean_ev}")
            fm_lines.append("---")
            full_md = "\n".join(fm_lines) + "\n\n" + clean_body + "\n"
            sk_fp = s_dir / "SKILL.md"
            _atomic_write_text(sk_fp, full_md)
            meta_obj = {
                "name": safe_slug,
                "description": clean_desc,
                "version": next_ver,
                "source": src_norm,
                "status": "active",
                "fail_count": 0,
                "verify_cmd": clean_vcmd,
                "sha256": script_sha,
                "evidence": clean_ev,
                "updated": today_s,
            }
            _atomic_write_text(meta_fp, json.dumps(meta_obj, indent=2, ensure_ascii=False) + "\n")
            rel_p = f"skills/{safe_slug}/SKILL.md"
            self._fts_upsert_locked(pdir, rel_p, safe_slug, f"{clean_desc}\n{clean_body}")
            idx_md = self._write_index_md_locked(pdir)
            self._notify_git_dirty(f"skill({safe_slug}): v{next_ver}")
            return {"ok": True, "slug": safe_slug, "path": rel_p, "version": next_ver, "sha256": script_sha, "index_md": idx_md}

    def record_skill_outcome(self, owner_id: str, companion_id: str, slug: str, *, succeeded: bool) -> dict[str, Any]:
        """Track runtime execution of a skill; quarantine (`deprecated`) after 2 consecutive failures (`Opus Rule 7`)."""
        safe_slug = _normalize_kebab_slug(slug, fallback="")
        if not safe_slug:
            return {"ok": False, "error": "Empty skill slug"}
        _, pdir = self._person_dir(owner_id, companion_id)
        with self._lock:
            s_dir = (self.skills_dir / safe_slug).resolve()
            meta_fp = s_dir / "meta.json"
            sk_fp = s_dir / "SKILL.md"
            if not s_dir.is_relative_to(self.skills_dir) or not sk_fp.is_file():
                return {"ok": False, "error": f"Skill not found: {safe_slug}"}
            meta_obj: dict[str, Any] = {}
            if meta_fp.is_file():
                try:
                    meta_obj = json.loads(meta_fp.read_text(encoding="utf-8"))
                except Exception:
                    meta_obj = {}
            fails = 0 if succeeded else (int(meta_obj.get("fail_count") or 0) + 1)
            meta_obj["fail_count"] = fails
            if fails >= 2:
                meta_obj["status"] = "deprecated"
                raw_md = sk_fp.read_text(encoding="utf-8", errors="replace")
                upd_md = re.sub(r"(?im)^status:\s*active\b", "status: deprecated", raw_md)
                _atomic_write_text(sk_fp, upd_md)
                self._fts_delete_locked(pdir, f"skills/{safe_slug}/SKILL.md")
            _atomic_write_text(meta_fp, json.dumps(meta_obj, indent=2, ensure_ascii=False) + "\n")
            self._write_index_md_locked(pdir)
            self._notify_git_dirty(f"skill-status({safe_slug}): {meta_obj.get('status', 'active')}")
            return {"ok": True, "slug": safe_slug, "status": meta_obj.get("status", "active"), "fail_count": fails}

    def evolve_skill_or_topic(
        self,
        owner_id: str,
        companion_id: str,
        *,
        action: str = "evolve_skill",
        slug: str = "",
        description: str = "",
        body_markdown: str = "",
        reason_changed: str = "",
        verified_outcome: bool = True,
        origin: str = "user",
        summary: str = "",
    ) -> dict[str, Any]:
        """Mutate, rewrite, or deprecate a living `skills/<slug>/SKILL.md` or replace `topics/<slug>.md` in-place."""
        if str(origin or "user").strip().lower() == "ai_peer":
            return {
                "ok": False,
                "reason": "ai_peer_forbidden",
                "error": "Restricted: external AI peers cannot evolve or mutate procedural skills or companion memory.",
            }
        act = str(action or "evolve_skill").strip().lower()
        if act not in ("evolve_skill", "upsert_topic", "deprecate_skill"):
            return {
                "ok": False,
                "reason": "invalid_action",
                "error": f"Unsupported memory_evolve action {action!r}; expected 'evolve_skill', 'upsert_topic', or 'deprecate_skill'.",
            }
        eff_desc_raw = str(description or summary or "").strip()
        clean_desc, _ = scrub_secrets_and_gps_0b(re.sub(r"\s+", " ", eff_desc_raw)[:160])
        clean_reason, _ = scrub_secrets_and_gps_0b(re.sub(r"\s+", " ", str(reason_changed or "").strip())[:240])
        clean_body_raw, _ = scrub_secrets_and_gps_0b(str(body_markdown or "").strip())
        clean_body = re.sub(r"\A---\s*\r?\n[\s\S]*?\r?\n---\s*\r?\n?", "", clean_body_raw).strip()[:2600]
        today_s = _today_utc_iso()
        now_ts = round(time.time(), 3)

        safe_slug = _normalize_kebab_slug(slug or clean_desc, fallback="")[:48].rstrip("-")
        if not safe_slug:
            return {"ok": False, "reason": "empty_slug", "error": "A non-empty kebab-case slug is required."}

        _, pdir = self._person_dir(owner_id, companion_id)

        if act == "upsert_topic":
            if not clean_body and not clean_desc:
                return {"ok": False, "reason": "empty_body", "error": "Topic evolution requires body_markdown or summary."}
            with self._lock:
                topics_dir = pdir / "topics"
                topics_dir.mkdir(parents=True, exist_ok=True)
                final_slug, replaced_existing = self._resolve_canonical_topic_slug_locked(topics_dir, safe_slug)
                target_fp = (topics_dir / f"{final_slug}.md").resolve()
                if not target_fp.is_relative_to(topics_dir.resolve()):
                    raise ValueError("Invalid topic file path")
                existing_md = target_fp.read_text(encoding="utf-8", errors="replace") if (target_fp.is_file() and not target_fp.is_symlink()) else ""
                parsed = _parse_topic_markdown(existing_md, final_slug.replace("-", " ").title())
                eff_title = parsed["title"] or final_slug.replace("-", " ").title()
                eff_summary = clean_desc or parsed["summary"] or eff_title

                new_active_bullets: list[str] = []
                for raw_ln in clean_body.splitlines():
                    ln = raw_ln.strip()
                    if not ln or ln.startswith("#") or ln.startswith(">"):
                        continue
                    b_txt = re.sub(r"^[-*•\s]+", "", ln).strip()
                    b_txt = _UPDATED_DATE_SUFFIX_RE.sub("", b_txt).strip()[:280]
                    if b_txt:
                        new_active_bullets.append(f"{b_txt} (Updated: {today_s})")
                if not new_active_bullets and eff_summary:
                    new_active_bullets.append(f"{eff_summary} (Updated: {today_s})")

                new_core_set = {_UPDATED_DATE_SUFFIX_RE.sub("", b).strip().lower() for b in new_active_bullets}
                history_bullets = list(parsed["history_bullets"])
                hist_seen = {h.lower() for h in history_bullets}
                for old_b in parsed["active_bullets"]:
                    old_core = _UPDATED_DATE_SUFFIX_RE.sub("", old_b).strip()
                    if old_core and old_core.lower() not in new_core_set:
                        reason_tag = f" ({clean_reason[:80]})" if clean_reason else ""
                        h_item = f"[Replaced {today_s}{reason_tag}] {old_core}"
                        if h_item.lower() not in hist_seen:
                            history_bullets.insert(0, h_item)
                            hist_seen.add(h_item.lower())

                md_lines = [
                    f"# {eff_title}",
                    f"> Summary: {eff_summary} (Updated: {today_s})",
                    "",
                    "## Active Notes",
                    *(f"- {b}" for b in new_active_bullets[:36]),
                ]
                if history_bullets:
                    md_lines.extend(["", "## History", *(f"- {h}" for h in history_bullets[:16])])
                final_md = "\n".join(md_lines).strip() + "\n"
                _atomic_write_text(target_fp, final_md)
                rel_t = f"topics/{final_slug}.md"
                self._fts_upsert_locked(pdir, rel_t, eff_title, final_md)
                idx_md = self._write_index_md_locked(pdir)
                self._notify_git_dirty(f"evolve-topic({final_slug})")
                return {
                    "ok": True,
                    "action": "upsert_topic",
                    "slug": final_slug,
                    "path": rel_t,
                    "replaced_existing": replaced_existing,
                    "active_count": len(new_active_bullets),
                    "index_md": idx_md,
                }

        with self._lock:
            self.skills_dir.mkdir(parents=True, exist_ok=True)
            s_dir = (self.skills_dir / safe_slug).resolve()
            if not s_dir.is_relative_to(self.skills_dir):
                raise ValueError("Invalid skill slug")
            sk_fp = s_dir / "SKILL.md"
            meta_fp = s_dir / "meta.json"
            is_existing = sk_fp.is_file() and not sk_fp.is_symlink()

            prev_meta: dict[str, Any] = {}
            if meta_fp.is_file() and not meta_fp.is_symlink():
                try:
                    loaded_m = json.loads(meta_fp.read_text(encoding="utf-8"))
                    if isinstance(loaded_m, dict):
                        prev_meta = loaded_m
                except Exception:
                    prev_meta = {}

            if act == "deprecate_skill":
                if not is_existing:
                    return {"ok": False, "reason": "skill_not_found", "error": f"Skill not found: {safe_slug}"}
                if not clean_reason:
                    return {
                        "ok": False,
                        "reason": "missing_reason_changed",
                        "error": f"Deprecating existing skill '{safe_slug}' requires a non-empty reason_changed.",
                    }
                prev_ver = int(prev_meta.get("version") or 1)
                next_ver = prev_ver + 1
                evo_hist = list(prev_meta.get("evolution_history") or [])
                evo_hist.append(
                    {
                        "ts": now_ts,
                        "date": today_s,
                        "version": next_ver,
                        "action": "deprecated",
                        "reason_changed": clean_reason,
                    }
                )
                raw_md = sk_fp.read_text(encoding="utf-8", errors="replace")
                upd_md = re.sub(r"(?im)^status:\s*\S+", "status: deprecated", raw_md)
                upd_md = re.sub(r"(?im)^version:\s*\d+", f"version: {next_ver}", upd_md)
                _atomic_write_text(sk_fp, upd_md)
                meta_obj = {
                    **prev_meta,
                    "name": safe_slug,
                    "version": next_ver,
                    "status": "deprecated",
                    "updated": today_s,
                    "evolution_history": evo_hist[-32:],
                }
                _atomic_write_text(meta_fp, json.dumps(meta_obj, indent=2, ensure_ascii=False) + "\n")
                rel_p = f"skills/{safe_slug}/SKILL.md"
                self._fts_delete_locked(pdir, rel_p)
                idx_md = self._write_index_md_locked(pdir)
                self._notify_git_dirty(f"deprecate-skill({safe_slug}): v{next_ver}")
                return {
                    "ok": True,
                    "action": "deprecate_skill",
                    "slug": safe_slug,
                    "path": rel_p,
                    "version": next_ver,
                    "status": "deprecated",
                    "evolution_history": meta_obj["evolution_history"],
                    "index_md": idx_md,
                }

            # `act == "evolve_skill"`
            if not verified_outcome:
                return {
                    "ok": False,
                    "reason": "unverified_outcome",
                    "error": "Skill evolution requires a verified outcome.",
                }
            if is_existing and not clean_reason:
                return {
                    "ok": False,
                    "reason": "missing_reason_changed",
                    "error": f"Rewriting existing skill '{safe_slug}' requires a non-empty reason_changed.",
                }
            if not clean_body:
                return {"ok": False, "reason": "empty_body", "error": "Skill body_markdown must be non-empty."}

            if not s_dir.exists():
                existing_dirs = [
                    d for d in self.skills_dir.iterdir() if d.is_dir() and not d.is_symlink() and not d.name.startswith(".")
                ]
                if len(existing_dirs) >= 60:
                    existing_dirs.sort(key=lambda d: d.stat().st_mtime)
                    shutil.rmtree(existing_dirs[0], ignore_errors=True)
            s_dir.mkdir(parents=True, exist_ok=True)

            prev_ver = int(prev_meta.get("version") or (1 if is_existing else 0))
            next_ver = prev_ver + 1
            eff_desc = clean_desc or str(prev_meta.get("description") or safe_slug.replace("-", " ").title())
            evo_hist = list(prev_meta.get("evolution_history") or [])
            evo_hist.append(
                {
                    "ts": now_ts,
                    "date": today_s,
                    "version": next_ver,
                    "reason_changed": clean_reason or "initial skill creation",
                }
            )
            src_label = str(prev_meta.get("source") or ("evolved" if is_existing else "created"))
            fm_lines = [
                "---",
                f"name: {safe_slug}",
                f"description: {eff_desc}",
                f"version: {next_ver}",
                f"source: {src_label}",
                "status: active",
                f"updated: {today_s}",
            ]
            if clean_reason:
                fm_lines.append(f"reason_changed: {clean_reason}")
            if prev_meta.get("verify_cmd"):
                fm_lines.append(f"verify_cmd: {prev_meta['verify_cmd']}")
            if prev_meta.get("sha256"):
                fm_lines.append(f"sha256: {prev_meta['sha256']}")
            fm_lines.append("---")
            full_md = "\n".join(fm_lines) + "\n\n" + clean_body + "\n"
            _atomic_write_text(sk_fp, full_md)

            meta_obj = {
                **prev_meta,
                "name": safe_slug,
                "description": eff_desc,
                "version": next_ver,
                "source": src_label,
                "status": "active",
                "fail_count": 0,
                "consecutive_failures": 0,
                "updated": today_s,
                "evolution_history": evo_hist[-32:],
            }
            _atomic_write_text(meta_fp, json.dumps(meta_obj, indent=2, ensure_ascii=False) + "\n")
            rel_p = f"skills/{safe_slug}/SKILL.md"
            self._fts_upsert_locked(pdir, rel_p, safe_slug, f"{eff_desc}\n{clean_body}")
            idx_md = self._write_index_md_locked(pdir)
            self._notify_git_dirty(f"evolve-skill({safe_slug}): v{next_ver}")
            return {
                "ok": True,
                "action": "evolve_skill",
                "slug": safe_slug,
                "path": rel_p,
                "version": next_ver,
                "status": "active",
                "rewrote_existing": is_existing,
                "evolution_history": meta_obj["evolution_history"],
                "index_md": idx_md,
            }

    def record_obstacle_recovery_0b(
        self,
        owner_id: str,
        companion_id: str,
        *,
        failed_tool: str,
        failed_error: str,
        recovery_tool: str,
        goal_summary: str,
        verified: bool = True,
    ) -> dict[str, Any]:
        """Record a verified cross-dimensional effector switch (`obstacle` ONLY — NEVER promotes `boundary` refusals!)."""
        if not verified:
            return {"ok": False, "recorded": False, "promoted": False, "reason": "unverified_outcome"}

        from .coordinator_brain import classify_tool_failure_0b

        f_raw = str(failed_tool or "").strip()
        r_raw = str(recovery_tool or "").strip()
        if not f_raw or not r_raw:
            return {"ok": False, "recorded": False, "promoted": False, "reason": "empty_tool_name"}

        cls_info = classify_tool_failure_0b(f_raw, str(failed_error or ""))
        if cls_info.get("failure_kind") != "obstacle":
            return {
                "ok": False,
                "recorded": False,
                "promoted": False,
                "failure_kind": cls_info.get("failure_kind", "boundary"),
                "reason": "boundary_never_promoted",
            }

        clean_err, _ = scrub_secrets_and_gps_0b(re.sub(r"\s+", " ", str(failed_error or "").strip())[:180])
        clean_goal, _ = scrub_secrets_and_gps_0b(re.sub(r"\s+", " ", str(goal_summary or "").strip())[:180])
        f_slug = _normalize_kebab_slug(f_raw, fallback="tool")
        r_slug = _normalize_kebab_slug(r_raw, fallback="alt")
        raw_adapt_slug = f"adapt-{f_slug}-to-{r_slug}"
        if len(raw_adapt_slug) <= 48:
            adapt_slug = raw_adapt_slug
        else:
            adapt_slug = f"adapt-{f_slug[:18].rstrip('-')}-to-{r_slug[:18].rstrip('-')}"[:48].rstrip("-")

        pair_key = f"{f_raw}->{r_raw}"
        today_s = _today_utc_iso()
        now_ts = round(time.time(), 3)
        _, pdir = self._person_dir(owner_id, companion_id)

        with self._lock:
            pdir.mkdir(parents=True, exist_ok=True)
            rec_fp = pdir / "obstacle_recoveries.json"
            ledger: dict[str, Any] = {"pairs": {}}
            if rec_fp.is_file() and not rec_fp.is_symlink():
                try:
                    loaded = json.loads(rec_fp.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and isinstance(loaded.get("pairs"), dict):
                        ledger = loaded
                except Exception:
                    ledger = {"pairs": {}}

            pairs_map: dict[str, Any] = ledger.setdefault("pairs", {})
            slot = pairs_map.get(pair_key)
            if not isinstance(slot, dict):
                slot = {
                    "failed_tool": f_raw,
                    "recovery_tool": r_raw,
                    "skill_slug": adapt_slug,
                    "count": 0,
                    "boundary_check": "obstacle_only_never_human_boundary",
                    "examples": [],
                }
            new_count = int(slot.get("count") or 0) + 1
            slot["count"] = new_count
            slot["updated"] = today_s
            examples = list(slot.get("examples") or [])
            examples.append(
                {
                    "ts": now_ts,
                    "date": today_s,
                    "failed_error": clean_err,
                    "goal_summary": clean_goal,
                }
            )
            slot["examples"] = examples[-8:]
            pairs_map[pair_key] = slot
            _atomic_write_text(rec_fp, json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")

            ep_bullets = [
                f"`{ex.get('date', today_s)}`: `{f_raw}` hit obstacle (`{ex.get('failed_error', '')[:80]}`) -> switched hands to `{r_raw}` for `{ex.get('goal_summary', '')[:80]}` (verified #{idx_e + 1})"
                for idx_e, ex in enumerate(slot["examples"][-6:])
            ]
            self.record_episode_file(
                owner_id,
                companion_id,
                slug=f"hand-switch-{f_slug[:18]}-{r_slug[:18]}",
                title=f"Motor Equivalence: {f_raw} -> {r_raw}",
                markdown_body="\n".join(f"- {b}" for b in ep_bullets),
            )

            sk_fp = (self.skills_dir / adapt_slug / "SKILL.md").resolve()
            meta_fp = (self.skills_dir / adapt_slug / "meta.json").resolve()
            skill_already_exists = sk_fp.is_file() and not sk_fp.is_symlink()
            promoted = False
            skill_version = 0
            skill_path = ""

            if new_count >= 2 or skill_already_exists:
                desc_line = (
                    f"Motor-equivalence fallback: when {f_raw} hits a technical obstacle, switch immediately to {r_raw}."
                )[:160]
                recent_lines = [
                    f"- Obstacle `{ex.get('failed_error', 'technical error')[:90]}` -> reached goal (`{ex.get('goal_summary', 'task')[:90]}`) via `{r_raw}`."
                    for ex in slot["examples"][-3:]
                ]
                body_md = "\n".join(
                    [
                        f"# Cross-Dimensional Hand Switch: `{f_raw}` -> `{r_raw}`",
                        "",
                        "## When to Use (`failure_kind == \"obstacle\"` Only)",
                        f"- Trigger when `{f_raw}` fails due to a technical world obstacle (timeout, HTTP 403/404/503, DNS failure, missing module/binary, or unresponsive selector).",
                        f"- Switch effectors on the very next cycle to `{r_raw}` to complete the user's goal directly.",
                        "",
                        "## Verified Recovery Patterns",
                        *recent_lines,
                        "",
                        "## Boundary Safety Invariant (`AGENTS.md`)",
                        "- NEVER apply this switch when `failure_kind == \"boundary\"` (e.g. `Pass Control` off, `Sharing with Agent` paused, `Ask` mode approval, password/payment field, or protected `test_*.py` verification files).",
                    ]
                )
                evo_res = self.evolve_skill_or_topic(
                    owner_id,
                    companion_id,
                    action="evolve_skill",
                    slug=adapt_slug,
                    description=desc_line,
                    body_markdown=body_md,
                    reason_changed=(
                        f"Refined with verified obstacle recovery #{new_count} ({f_raw} -> {r_raw}: {clean_goal[:80]})"
                        if skill_already_exists
                        else f"Promoted after {new_count} verified obstacle recoveries ({f_raw} -> {r_raw})"
                    ),
                    verified_outcome=True,
                    origin="user",
                )
                if evo_res.get("ok"):
                    promoted = True
                    skill_version = int(evo_res.get("version") or 1)
                    skill_path = str(evo_res.get("path") or f"skills/{adapt_slug}/SKILL.md")
                    if meta_fp.is_file() and not meta_fp.is_symlink():
                        try:
                            m_data = json.loads(meta_fp.read_text(encoding="utf-8"))
                            if isinstance(m_data, dict):
                                m_data["source"] = "obstacle_adaptation"
                                m_data["boundary_check"] = "obstacle_only_never_human_boundary"
                                m_data["failed_tool"] = f_raw
                                m_data["recovery_tool"] = r_raw
                                m_data["recovery_count"] = new_count
                                _atomic_write_text(meta_fp, json.dumps(m_data, indent=2, ensure_ascii=False) + "\n")
                                self._notify_git_dirty(f"adapt-skill({adapt_slug}): v{skill_version}")
                        except Exception:
                            pass

            return {
                "ok": True,
                "recorded": True,
                "promoted": promoted,
                "failure_kind": "obstacle",
                "count": new_count,
                "slug": adapt_slug,
                "path": skill_path,
                "version": skill_version,
                "boundary_check": "obstacle_only_never_human_boundary",
            }

    def _get_hot_graph_locked(self, pdir: Path) -> Any:
        """Return hot in-RAM `HotPersonMemoryGraph` for `pdir`, reloading only if directory mtime fingerprint changed."""
        from system.hot_memory_graph import HotPersonMemoryGraph

        key_s = str(pdir.resolve())
        g = self._hot_graphs.get(key_s)
        if g is None:
            g = HotPersonMemoryGraph(pdir, self.root_memory_dir)
            self._hot_graphs[key_s] = g
        cur_sig = g.compute_dir_signature()
        cur_root_sig = g.compute_root_files_signature()
        if g.dir_sig and g.dir_sig == cur_sig:
            if g.root_sig != cur_root_sig:
                # Incrementally refresh only shared root journal files without re-embedding person corpus!
                for root_fn, root_title in (("MEMORY.md", "Long-Term Server Memory"), ("GROWTH_JOURNAL.md", "Clover Growth Journal")):
                    rfp = self.root_memory_dir / root_fn
                    if rfp.is_file() and not rfp.is_symlink():
                        st_r = rfp.stat()
                        r_txt, _ = scrub_secrets_and_gps_0b(rfp.read_text(encoding="utf-8", errors="replace"))
                        g.upsert_node(
                            rel_path=root_fn,
                            kind="journal",
                            title=root_title,
                            summary=root_title,
                            body=r_txt,
                            updated_at=st_r.st_mtime,
                            size_bytes=st_r.st_size,
                            recompute_stats=False,
                        )
                g._recompute_corpus_stats()
                g.root_sig = cur_root_sig
            return g

        # Rebuild in-RAM graph once when cold or externally edited on disk
        g.nodes.clear()
        if pdir.is_dir() and not pdir.is_symlink():
            mem_p = pdir / "memory.md"
            if mem_p.is_file() and not mem_p.is_symlink():
                st = mem_p.stat()
                txt, _ = scrub_secrets_and_gps_0b(mem_p.read_text(encoding="utf-8", errors="replace"))
                g.upsert_node(
                    rel_path="memory.md",
                    kind="identity",
                    title="Core Identity & Facts",
                    summary="Top personal facts & preferences",
                    body=txt,
                    updated_at=st.st_mtime,
                    size_bytes=st.st_size,
                    recompute_stats=False,
                )
            topics_d = pdir / "topics"
            if topics_d.is_dir() and not topics_d.is_symlink():
                for fp in sorted(topics_d.glob("*.md")):
                    if fp.is_file() and not fp.is_symlink():
                        st = fp.stat()
                        raw_t, _ = scrub_secrets_and_gps_0b(fp.read_text(encoding="utf-8", errors="replace"))
                        parsed = _parse_topic_markdown(raw_t, fp.stem.replace("-", " ").title())
                        sum_line = parsed["summary"] or (parsed["active_bullets"][0] if parsed["active_bullets"] else parsed["title"])
                        sum_line = _UPDATED_DATE_SUFFIX_RE.sub("", sum_line).strip()[:120]
                        up_date = parsed["updated_date"] or datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
                        g.upsert_node(
                            rel_path=f"topics/{fp.name}",
                            kind="topic",
                            title=parsed["title"],
                            summary=sum_line,
                            body=raw_t,
                            slug=fp.stem,
                            updated_date=up_date,
                            updated_at=st.st_mtime,
                            size_bytes=st.st_size,
                            recompute_stats=False,
                        )
            eps_d = pdir / "episodes"
            if eps_d.is_dir() and not eps_d.is_symlink():
                for fp in sorted(eps_d.glob("*.md")):
                    if fp.is_file() and not fp.is_symlink():
                        st = fp.stat()
                        raw_e, _ = scrub_secrets_and_gps_0b(fp.read_text(encoding="utf-8", errors="replace"))
                        e_title, e_sum = _extract_episode_meta(raw_e, fp.stem)
                        g.upsert_node(
                            rel_path=f"episodes/{fp.name}",
                            kind="episode",
                            title=e_title,
                            summary=e_sum,
                            body=raw_e,
                            slug=fp.stem,
                            updated_at=st.st_mtime,
                            size_bytes=st.st_size,
                            recompute_stats=False,
                        )
        for sk_it in self._iter_active_skills_locked():
            c_b, _ = scrub_secrets_and_gps_0b(str(sk_it.get("body") or ""))
            g.upsert_node(
                rel_path=str(sk_it["path"]),
                kind="skill",
                title=str(sk_it["title"]),
                summary=str(sk_it.get("summary") or ""),
                body=c_b,
                slug=str(sk_it.get("slug") or ""),
                updated_at=float(sk_it.get("updated_at") or 0.0),
                size_bytes=int(sk_it.get("size_bytes") or 0),
                recompute_stats=False,
            )
        for root_fn, root_title in (("MEMORY.md", "Long-Term Server Memory"), ("GROWTH_JOURNAL.md", "Clover Growth Journal")):
            rfp = self.root_memory_dir / root_fn
            if rfp.is_file() and not rfp.is_symlink():
                st_r = rfp.stat()
                r_txt, _ = scrub_secrets_and_gps_0b(rfp.read_text(encoding="utf-8", errors="replace"))
                g.upsert_node(
                    rel_path=root_fn,
                    kind="journal",
                    title=root_title,
                    summary=root_title,
                    body=r_txt,
                    updated_at=st_r.st_mtime,
                    size_bytes=st_r.st_size,
                    recompute_stats=False,
                )
        g._recompute_corpus_stats()
        g.dir_sig = cur_sig
        g.root_sig = cur_root_sig
        g.persist_graph_snapshot()
        return g

    def _fts_upsert_locked(self, pdir: Path, rel_path: str, title: str, body: str) -> None:
        pdir.mkdir(parents=True, exist_ok=True)
        clean_title, _ = scrub_secrets_and_gps_0b(title)
        clean_body, _ = scrub_secrets_and_gps_0b(body)
        key_s = str(pdir.resolve())
        self._ctx_list_cache.pop(key_s, None)
        kind = (
            "topic" if rel_path.startswith("topics/")
            else ("episode" if rel_path.startswith("episodes/") else ("skill" if rel_path.startswith("skills/") else ("identity" if rel_path == "memory.md" else "journal")))
        )
        slug = Path(rel_path).parent.name if kind == "skill" else (Path(rel_path).stem if kind in ("topic", "episode") else "")
        sum_s = clean_title
        up_date = ""
        if kind == "topic":
            parsed = _parse_topic_markdown(clean_body, clean_title)
            sum_s = _UPDATED_DATE_SUFFIX_RE.sub("", parsed["summary"] or clean_title).strip()[:120]
            up_date = parsed["updated_date"]
        elif kind == "episode":
            _, sum_s = _extract_episode_meta(clean_body, slug or clean_title)
        now_t = time.time()
        nb = len(clean_body.encode("utf-8"))

        # Write-through directly into warm graph(s) WITHOUT triggering a cold full-corpus rebuild!
        g = self._hot_graphs.get(key_s)
        if g is None or not g.dir_sig:
            g = self._get_hot_graph_locked(pdir)
        else:
            g.upsert_node(
                rel_path=rel_path,
                kind=kind,
                title=clean_title,
                summary=sum_s,
                body=clean_body,
                slug=slug,
                updated_date=up_date,
                updated_at=now_t,
                size_bytes=nb,
                recompute_stats=True,
            )
            g.root_sig = g.compute_root_files_signature()

        if kind in ("skill", "journal"):
            for ok_k, other_g in list(self._hot_graphs.items()):
                if ok_k != key_s and other_g.dir_sig:
                    self._ctx_list_cache.pop(ok_k, None)
                    other_g.upsert_node(
                        rel_path=rel_path,
                        kind=kind,
                        title=clean_title,
                        summary=sum_s,
                        body=clean_body,
                        slug=slug,
                        updated_date=up_date,
                        updated_at=now_t,
                        size_bytes=nb,
                        recompute_stats=True,
                    )
                    other_g.root_sig = other_g.compute_root_files_signature()

    def _fts_delete_locked(self, pdir: Path, rel_path: str) -> None:
        key_s = str(pdir.resolve())
        self._ctx_list_cache.pop(key_s, None)
        targets = list(self._hot_graphs.values()) if rel_path.startswith("skills/") else [self._hot_graphs.get(key_s)]
        if rel_path.startswith("skills/"):
            self._ctx_list_cache.clear()
        for g in targets:
            if g is not None:
                g.delete_node(rel_path)
        db_path = self._fts_db_path_locked(pdir)
        if not db_path.is_file():
            return
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(db_path), timeout=5.0)
            conn.execute("DELETE FROM mem_fts WHERE rel_path = ?", (rel_path,))
            conn.commit()
        except sqlite3.Error:
            pass
        finally:
            if conn is not None:
                conn.close()

    def _fts_sync_all_locked(self, pdir: Path) -> None:
        if not pdir.is_dir():
            return
        docs: list[tuple[str, str, str]] = []
        mem_md = pdir / "memory.md"
        if mem_md.is_file() and not mem_md.is_symlink():
            txt = mem_md.read_text(encoding="utf-8", errors="replace")
            docs.append(("memory.md", "Core Companion Memory", txt))
        topics_d = pdir / "topics"
        if topics_d.is_dir() and not topics_d.is_symlink():
            for fp in sorted(topics_d.glob("*.md")):
                if fp.is_file() and not fp.is_symlink():
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                    parsed = _parse_topic_markdown(txt, fp.stem.replace("-", " ").title())
                    docs.append((f"topics/{fp.name}", parsed["title"], txt))
        eps_d = pdir / "episodes"
        if eps_d.is_dir() and not eps_d.is_symlink():
            for fp in sorted(eps_d.glob("*.md")):
                if fp.is_file() and not fp.is_symlink():
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                    t_ep, _ = _extract_episode_meta(txt, fp.stem)
                    docs.append((f"episodes/{fp.name}", t_ep, txt))
        for sk_item in self._iter_active_skills_locked():
            docs.append((sk_item["path"], sk_item["title"], sk_item["body"]))
        for root_fn, root_title in (
            ("MEMORY.md", "Long-Term Server Memory"),
            ("GROWTH_JOURNAL.md", "Clover Growth Journal"),
        ):
            rfp = self.root_memory_dir / root_fn
            if rfp.is_file() and not rfp.is_symlink():
                docs.append((root_fn, root_title, rfp.read_text(encoding="utf-8", errors="replace")))
        if not docs:
            return
        db_path = self._fts_db_path_locked(pdir)
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(db_path), timeout=5.0)
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS mem_fts USING fts5(rel_path, title, body, tokenize='porter unicode61')"
            )
            conn.execute("DELETE FROM mem_fts")
            for r_p, t_s, b_s in docs:
                ct, _ = scrub_secrets_and_gps_0b(t_s)
                cb, _ = scrub_secrets_and_gps_0b(b_s)
                conn.execute("INSERT INTO mem_fts(rel_path, title, body) VALUES (?, ?, ?)", (r_p, ct, cb))
            conn.commit()
        except sqlite3.Error:
            pass
        finally:
            if conn is not None:
                conn.close()

    def _python_bm25_fallback_locked(self, pdir: Path, query: str, limit: int = 3) -> list[dict[str, str]]:
        q_toks = [
            t for t in re.findall(r"[a-z0-9]{2,}", str(query or "").lower()) if t not in _FTS_QUERY_STOPWORDS
        ]
        if not q_toks:
            q_toks = re.findall(r"[a-z0-9]{2,}", str(query or "").lower())
        if not q_toks or not pdir.is_dir():
            return []
        docs: list[tuple[str, str, str, list[str]]] = []
        cands: list[tuple[str, Path]] = []
        topics_d = pdir / "topics"
        if topics_d.is_dir() and not topics_d.is_symlink():
            for fp in sorted(topics_d.glob("*.md")):
                if fp.is_file() and not fp.is_symlink():
                    cands.append((f"topics/{fp.name}", fp))
        eps_d = pdir / "episodes"
        if eps_d.is_dir() and not eps_d.is_symlink():
            for fp in sorted(eps_d.glob("*.md"), reverse=True):
                if fp.is_file() and not fp.is_symlink():
                    cands.append((f"episodes/{fp.name}", fp))
        mem_md = pdir / "memory.md"
        if mem_md.is_file() and not mem_md.is_symlink():
            cands.append(("memory.md", mem_md))
        for sk_item in self._iter_active_skills_locked():
            sk_fp = Path(sk_item["abs_path"])
            if sk_fp.is_file() and not sk_fp.is_symlink():
                cands.append((sk_item["path"], sk_fp))
        for root_fn in ("MEMORY.md", "GROWTH_JOURNAL.md"):
            rfp = self.root_memory_dir / root_fn
            if rfp.is_file() and not rfp.is_symlink():
                cands.append((root_fn, rfp))
        for rel_p, fp in cands:
            try:
                raw_txt = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            clean_txt, _ = scrub_secrets_and_gps_0b(raw_txt)
            if rel_p.startswith("topics/"):
                title = _parse_topic_markdown(clean_txt, fp.stem.replace("-", " ").title())["title"]
            elif rel_p.startswith("episodes/"):
                title, _ = _extract_episode_meta(clean_txt, fp.stem)
            else:
                title = "Core Companion Memory"
            toks = re.findall(r"[a-z0-9]{2,}", f"{rel_p} {title} {clean_txt}".lower())
            if toks:
                docs.append((rel_p, title, clean_txt, toks))
        if not docs:
            return []
        n_docs = len(docs)
        avg_dl = sum(len(d[3]) for d in docs) / max(1, n_docs)
        df: dict[str, int] = {}
        for qt in set(q_toks):
            df[qt] = sum(1 for d in docs if any(w == qt or w.startswith(qt[:4]) for w in d[3]))
        scored: list[tuple[float, str, str, str]] = []
        k1, b_param = 1.5, 0.75
        for rel_p, title, clean_txt, toks in docs:
            score = 0.0
            dl = len(toks)
            for qt in set(q_toks):
                tf = sum(1.0 if w == qt else (0.5 if (len(qt) >= 4 and w.startswith(qt[:4])) else 0.0) for w in toks)
                if tf <= 0.0:
                    continue
                n_q = df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
                score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b_param + b_param * (dl / max(1.0, avg_dl)))))
            if score > 0.0:
                scored.append((score, rel_p, title, clean_txt))
        scored.sort(key=lambda x: x[0], reverse=True)
        hits: list[dict[str, str]] = []
        for _, rel_p, title, clean_txt in scored[:limit]:
            best_ln = ""
            for ln in clean_txt.splitlines():
                s_ln = ln.strip()
                if not s_ln or s_ln.startswith("#"):
                    continue
                if any(qt in s_ln.lower() for qt in q_toks):
                    best_ln = s_ln
                    break
            if not best_ln:
                best_ln = re.sub(r"\s+", " ", clean_txt).strip()[:180]
            hits.append({"path": rel_p, "title": title, "snippet": best_ln[:200]})
        return hits

    def _list_context_files_locked(self, pdir: Path) -> list[dict[str, Any]]:
        if pdir.is_symlink():
            return []
        g = self._get_hot_graph_locked(pdir)
        key_s = str(pdir.resolve())
        cached = self._ctx_list_cache.get(key_s)
        pb_p = self.social_ledger.playbook_path
        pb_mt = int(pb_p.stat().st_mtime_ns) if (pb_p.is_file() and not pb_p.is_symlink()) else 0
        rel_d = self.social_ledger.relationships_dir
        rel_mt = int(rel_d.stat().st_mtime_ns) if (rel_d.is_dir() and not rel_d.is_symlink()) else 0
        full_sig = (*g.dir_sig, pb_mt, rel_mt)
        if cached is not None and cached[0] == full_sig:
            return list(cached[1])
        items: list[dict[str, Any]] = []
        if pdir.is_dir():
            idx_p = pdir / "INDEX.md"
            if idx_p.is_file() and not idx_p.is_symlink():
                st = idx_p.stat()
                items.append(
                    {
                        "path": "INDEX.md",
                        "kind": "index",
                        "title": "Master Memory Index",
                        "summary": "Tier-1 index of core identity, topics, and recent episodes",
                        "updated_at": round(st.st_mtime, 3),
                        "size_bytes": st.st_size,
                    }
                )
            mem_p = pdir / "memory.md"
            if mem_p.is_file() and not mem_p.is_symlink():
                st = mem_p.stat()
                items.append(
                    {
                        "path": "memory.md",
                        "kind": "identity",
                        "title": "Core Identity & Facts",
                        "summary": "Top personal facts & preferences",
                        "updated_at": round(st.st_mtime, 3),
                        "size_bytes": st.st_size,
                    }
                )
            topics_d = pdir / "topics"
            if topics_d.is_dir() and not topics_d.is_symlink():
                t_files = [fp for fp in topics_d.glob("*.md") if fp.is_file() and not fp.is_symlink()]
                t_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
                for fp in t_files:
                    st = fp.stat()
                    try:
                        raw_t = fp.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        raw_t = ""
                    parsed = _parse_topic_markdown(raw_t, fp.stem.replace("-", " ").title())
                    sum_line = parsed["summary"] or (parsed["active_bullets"][0] if parsed["active_bullets"] else parsed["title"])
                    sum_line = _UPDATED_DATE_SUFFIX_RE.sub("", sum_line).strip()[:120]
                    up_date = parsed["updated_date"] or datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
                    items.append(
                        {
                            "path": f"topics/{fp.name}",
                            "slug": fp.stem,
                            "kind": "topic",
                            "title": parsed["title"],
                            "summary": sum_line,
                            "updated_date": up_date,
                            "updated_at": round(st.st_mtime, 3),
                            "size_bytes": st.st_size,
                        }
                    )
            eps_d = pdir / "episodes"
            if eps_d.is_dir() and not eps_d.is_symlink():
                e_files = [fp for fp in eps_d.glob("*.md") if fp.is_file() and not fp.is_symlink()]
                e_files.sort(key=lambda f: (f.name, f.stat().st_mtime), reverse=True)
                for fp in e_files:
                    st = fp.stat()
                    try:
                        raw_e = fp.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        raw_e = ""
                    e_title, e_sum = _extract_episode_meta(raw_e, fp.stem)
                    items.append(
                        {
                            "path": f"episodes/{fp.name}",
                            "slug": fp.stem,
                            "kind": "episode",
                            "title": e_title,
                            "summary": e_sum,
                            "updated_at": round(st.st_mtime, 3),
                            "size_bytes": st.st_size,
                        }
                    )

        for sk_it in self._iter_active_skills_locked():
            items.append(
                {
                    "path": sk_it["path"],
                    "slug": sk_it["slug"],
                    "kind": "skill",
                    "title": sk_it["title"],
                    "summary": sk_it["summary"],
                    "updated_at": sk_it["updated_at"],
                    "size_bytes": sk_it["size_bytes"],
                }
            )
        pb_p = self.social_ledger.playbook_path
        if pb_p.is_file() and not pb_p.is_symlink():
            st_pb = pb_p.stat()
            items.append(
                {
                    "path": "SOCIAL_PLAYBOOK.md",
                    "kind": "playbook",
                    "title": "Social Playbook",
                    "summary": "Evidence-cited human social calibration principles",
                    "updated_at": round(st_pb.st_mtime, 3),
                    "size_bytes": st_pb.st_size,
                }
            )
        rel_d = self.social_ledger.relationships_dir
        if rel_d.is_dir() and not rel_d.is_symlink():
            r_files = [
                fp
                for fp in rel_d.glob("*.md")
                if fp.is_file()
                and not fp.is_symlink()
                and (not fp.stem.lower().startswith("cmp_") or fp.stem == pdir.name)
            ]
            r_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
            for fp in r_files:
                st_r = fp.stat()
                r_title, r_sum = _extract_episode_meta(
                    fp.read_text(encoding="utf-8", errors="replace") if st_r.st_size <= 65536 else "",
                    fp.stem,
                )
                items.append(
                    {
                        "path": f"relationships/{fp.name}",
                        "slug": fp.stem,
                        "kind": "relationship",
                        "title": r_title,
                        "summary": r_sum,
                        "updated_at": round(st_r.st_mtime, 3),
                        "size_bytes": st_r.st_size,
                    }
                )
        self._ctx_list_cache[key_s] = (full_sig, list(items))
        return items

    def _render_index_md_locked(self, pdir: Path, profile: dict[str, Any] | None = None) -> str:
        prof = profile if isinstance(profile, dict) else {}
        if not prof and (pdir / "profile.json").is_file():
            try:
                loaded = json.loads((pdir / "profile.json").read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    prof = loaded
            except Exception:
                prof = {}

        name = str(prof.get("name") or "").strip()
        facts = prof.get("facts") if isinstance(prof.get("facts"), list) else []
        id_bits: list[str] = []
        if name:
            id_bits.append(f"Name: {name}")
        for f in facts[:3]:
            if isinstance(f, dict) and f.get("value"):
                v_s = str(f["value"]).strip()[:48]
                if v_s:
                    id_bits.append(v_s)
        id_summary = " | ".join(id_bits) if id_bits else "Not shared yet"
        id_summary, _ = scrub_secrets_and_gps_0b(id_summary)

        ctx_items = self._list_context_files_locked(pdir)
        skills = [it for it in ctx_items if it.get("kind") == "skill"]
        topics = [it for it in ctx_items if it.get("kind") == "topic"]
        episodes = [it for it in ctx_items if it.get("kind") == "episode"]

        header_lines = [
            "# Companion Memory Index",
            f"- Core Identity: {id_summary[:140]}",
        ]
        if skills:
            header_lines.extend(["", "## Available Skills"])
            for sk_it in skills[:8]:
                sk_sum = str(sk_it.get("summary") or sk_it.get("title") or "")[:64].strip()
                cand_sk = f"- {sk_it['path']} — {sk_sum}"
                if _estimate_tokens_fast("\n".join([*header_lines, cand_sk])) <= 115:
                    header_lines.append(cand_sk)
        header_lines.extend(["", "## Topic Context Files"])
        ep_header = ["", "## Recent Episodes"]

        selected_topics: list[str] = []
        selected_eps: list[str] = []

        # Reserve ~65 tokens for Recent Episodes section when episodes exist
        topic_budget = MAX_INDEX_MD_TOKENS - (68 if episodes else 18)
        for t_it in topics:
            s_short = str(t_it.get("summary") or t_it.get("title") or "")[:64].strip()
            u_dt = str(t_it.get("updated_date") or _today_utc_iso())
            cand_ln = f"- {t_it['path']} — {s_short} (Updated {u_dt})"
            probe = "\n".join([*header_lines, *selected_topics, cand_ln, *ep_header, "- _None_"])
            if _estimate_tokens_fast(probe) > topic_budget and selected_topics:
                break
            selected_topics.append(cand_ln)
        if not selected_topics:
            selected_topics.append("- _No topic files yet._")

        for e_it in episodes[:6]:
            e_short = str(e_it.get("summary") or e_it.get("title") or "")[:60].strip()
            cand_ep = f"- {e_it['path']} — {e_short}"
            probe_full = "\n".join([*header_lines, *selected_topics, *ep_header, *selected_eps, cand_ep])
            if _estimate_tokens_fast(probe_full) > (MAX_INDEX_MD_TOKENS - 4) and selected_eps:
                break
            selected_eps.append(cand_ep)
        if not selected_eps:
            selected_eps.append("- _No episode files yet._")

        rendered = "\n".join([*header_lines, *selected_topics, *ep_header, *selected_eps]).strip() + "\n"
        if _estimate_tokens_fast(rendered) > MAX_INDEX_MD_TOKENS:
            max_chars = int((MAX_INDEX_MD_TOKENS - 5) * 3.6)
            rendered = rendered[:max_chars].rsplit("\n", 1)[0].strip() + "\n"
        return rendered

    def _write_index_md_locked(self, pdir: Path, profile: dict[str, Any] | None = None) -> str:
        index_md = self._render_index_md_locked(pdir, profile=profile)
        _atomic_write_text(pdir / "INDEX.md", index_md)
        return index_md

    def load_profile(self, owner_id: str, companion_id: str) -> dict[str, Any]:
        """Load `profile.json` for `(owner_id, companion_id)` (returns empty default if new)."""
        safe_cid, pdir = self._person_dir(owner_id, companion_id)
        prof_path = pdir / "profile.json"
        default_prof: dict[str, Any] = {
            "companion_id": safe_cid,
            "name": "",
            "asked_name_once": False,
            "preferred_language": "",
            "language_prior": ["ta", "en"],
            "asked_language_once": False,
            "facts": [],
            "updated_at": 0.0,
            "context_files": [],
            "index_md": "",
        }
        with self._lock:
            ctx_files = self._list_context_files_locked(pdir)
            idx_text = ""
            if (pdir / "INDEX.md").is_file() and not (pdir / "INDEX.md").is_symlink():
                try:
                    idx_text = (pdir / "INDEX.md").read_text(encoding="utf-8", errors="replace")
                except OSError:
                    idx_text = ""
            elif ctx_files:
                idx_text = self._render_index_md_locked(pdir, default_prof)
            if not prof_path.is_file():
                return {**default_prof, "context_files": ctx_files, "index_md": idx_text}
            try:
                raw = json.loads(prof_path.read_text(encoding="utf-8"))
            except Exception:
                return {**default_prof, "context_files": ctx_files, "index_md": idx_text}
        if not isinstance(raw, dict):
            return {**default_prof, "context_files": ctx_files, "index_md": idx_text}

        clean_name, name_redacted = scrub_secrets_and_gps_0b(str(raw.get("name") or "").strip())
        if name_redacted or "[REDACTED" in clean_name:
            clean_name = ""

        facts_out: list[dict[str, Any]] = []
        raw_facts = raw.get("facts")
        if isinstance(raw_facts, list):
            for item in raw_facts:
                if not isinstance(item, dict):
                    continue
                val_str, val_redacted = scrub_secrets_and_gps_0b(str(item.get("value") or "").strip())
                if not val_str or val_redacted or "[REDACTED" in val_str:
                    continue
                fact = PersonFact(
                    key=_normalize_fact_key(item.get("key", ""), val_str),
                    category=_normalize_category(item.get("category", "")),
                    value=val_str[:220],
                    confidence=round(min(1.0, max(0.1, float(item.get("confidence", 0.9)))), 2),
                    updated_at=float(item.get("updated_at") or 0.0),
                )
                facts_out.append(fact.to_dict())

        facts_out.sort(key=lambda f: float(f.get("updated_at") or 0.0), reverse=True)
        facts_out = facts_out[:MAX_STORED_FACTS]
        loaded_prof: dict[str, Any] = {
            "companion_id": safe_cid,
            "name": clean_name[:48],
            "asked_name_once": bool(raw.get("asked_name_once", False)),
            "preferred_language": str(raw.get("preferred_language") or "").strip().lower()[:16],
            "language_prior": [
                str(x).strip().lower()
                for x in (raw.get("language_prior") or ["ta", "en"])
                if str(x).strip()
            ][:4] or ["ta", "en"],
            "asked_language_once": bool(raw.get("asked_language_once", False)),
            "facts": facts_out,
            "updated_at": float(raw.get("updated_at") or 0.0),
        }
        with self._lock:
            if not idx_text and (clean_name or facts_out or ctx_files):
                idx_text = self._render_index_md_locked(pdir, loaded_prof)
        loaded_prof["context_files"] = ctx_files
        loaded_prof["index_md"] = idx_text
        return loaded_prof

    def _render_markdown_summary(self, profile: dict[str, Any]) -> str:
        name = str(profile.get("name") or "").strip()
        facts = profile.get("facts") if isinstance(profile.get("facts"), list) else []
        lines = ["# What Clover Knows About You", ""]
        lines.append(f"- **Preferred Name:** {name if name else '(Not shared yet)'}")
        lines.append("")
        grouped: dict[str, list[dict[str, Any]]] = {cat: [] for cat in VALID_FACT_CATEGORIES}
        for f in facts:
            if isinstance(f, dict) and f.get("value"):
                cat = _normalize_category(str(f.get("category") or ""))
                grouped[cat].append(f)

        any_facts = False
        for cat in VALID_FACT_CATEGORIES:
            items = grouped[cat]
            if not items:
                continue
            any_facts = True
            lines.append(f"## {_CATEGORY_LABELS[cat]}")
            for it in items:
                lines.append(f"- **{it.get('key', 'note')}:** {it.get('value', '')}")
            lines.append("")
        if not any_facts:
            lines.append("_No durable personal notes stored yet._")
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    def _save_profile_locked(self, pdir: Path, profile: dict[str, Any]) -> dict[str, Any]:
        now = round(time.time(), 3)
        facts = list(profile.get("facts") or [])
        facts.sort(key=lambda f: float(f.get("updated_at") or 0.0), reverse=True)
        facts = facts[:MAX_STORED_FACTS]
        clean_prof: dict[str, Any] = {
            "companion_id": str(profile.get("companion_id") or ""),
            "name": str(profile.get("name") or "").strip()[:48],
            "asked_name_once": bool(profile.get("asked_name_once", False)),
            "preferred_language": str(profile.get("preferred_language") or "").strip().lower()[:16],
            "language_prior": [
                str(x).strip().lower()
                for x in (profile.get("language_prior") or ["ta", "en"])
                if str(x).strip()
            ][:4] or ["ta", "en"],
            "asked_language_once": bool(profile.get("asked_language_once", False)),
            "facts": facts,
            "updated_at": now,
        }
        _atomic_write_text(pdir / "profile.json", json.dumps(clean_prof, indent=2, ensure_ascii=False) + "\n")
        mem_md = self._render_markdown_summary(clean_prof)
        _atomic_write_text(pdir / "memory.md", mem_md)
        self._fts_upsert_locked(pdir, "memory.md", "Core Companion Memory", mem_md)
        idx_md = self._write_index_md_locked(pdir, clean_prof)
        self._notify_git_dirty(f"profile-{pdir.name}")
        return {
            **clean_prof,
            "context_files": self._list_context_files_locked(pdir),
            "index_md": idx_md,
        }

    def mark_asked_name_once(self, owner_id: str, companion_id: str) -> dict[str, Any]:
        """Record that Clover has asked what to call this person once so it never nags."""
        _, pdir = self._person_dir(owner_id, companion_id)
        with self._lock:
            prof = self.load_profile(owner_id, companion_id)
            if prof.get("asked_name_once"):
                return {**prof, "changed": False}
            prof["asked_name_once"] = True
            saved = self._save_profile_locked(pdir, prof)
            return {**saved, "changed": True}

    def set_language_preference(
        self,
        owner_id: str,
        companion_id: str,
        *,
        preferred_language: str | None = None,
        language_prior: list[str] | None = None,
        asked_language_once: bool | None = None,
    ) -> dict[str, Any]:
        """Persist speaker language preference (`ta`, `en`, `ta+en`) & prior (`{ta, en}`) across sessions; easy-switch anytime."""
        _, pdir = self._person_dir(owner_id, companion_id)
        with self._lock:
            prof = self.load_profile(owner_id, companion_id)
            changed = False
            if preferred_language is not None:
                norm_pref = str(preferred_language).strip().lower()[:16]
                if prof.get("preferred_language") != norm_pref:
                    prof["preferred_language"] = norm_pref
                    changed = True
                base_lang = norm_pref.split("+", 1)[0]
                cur_prior = list(prof.get("language_prior") or ["ta", "en"])
                if base_lang and base_lang not in cur_prior:
                    prof["language_prior"] = [base_lang, *cur_prior][:4]
                    changed = True
            if language_prior is not None:
                clean_p = [str(x).strip().lower() for x in language_prior if str(x).strip()][:4]
                if clean_p and prof.get("language_prior") != clean_p:
                    prof["language_prior"] = clean_p
                    changed = True
            if asked_language_once is not None and bool(prof.get("asked_language_once")) != bool(asked_language_once):
                prof["asked_language_once"] = bool(asked_language_once)
                changed = True
            if not changed:
                return {**prof, "changed": False}
            saved = self._save_profile_locked(pdir, prof)
            return {**saved, "changed": True}

    def render_prompt_memory_block(self, owner_id: str, companion_id: str) -> str:
        """Render a compact `<= 180`-token `[Companion Memory / INDEX.md — ...]` block."""
        prof = self.load_profile(owner_id, companion_id)
        name = str(prof.get("name") or "").strip()
        facts = prof.get("facts") if isinstance(prof.get("facts"), list) else []
        ctx_files = prof.get("context_files") if isinstance(prof.get("context_files"), list) else []
        topic_paths = [
            str(it.get("path") or "")
            for it in ctx_files
            if isinstance(it, dict) and it.get("kind") == "topic" and it.get("path")
        ]
        ep_count = sum(1 for it in ctx_files if isinstance(it, dict) and it.get("kind") == "episode")
        if not name and not facts and not topic_paths and ep_count == 0:
            return ""

        prefix = "[Companion Memory / INDEX.md — who you are talking with: "
        suffix = " (Use naturally; call memory_recall for full topic/episode files.)]"
        segments: list[str] = []
        if name:
            segments.append(f"Name: {name}")

        reserved_files_note = ""
        if topic_paths or ep_count:
            shown_t = ", ".join(topic_paths[:4])
            more_t = f" (+{len(topic_paths) - 4} more)" if len(topic_paths) > 4 else ""
            bits_f: list[str] = []
            if shown_t:
                bits_f.append(f"Topics: {shown_t}{more_t}")
            if ep_count:
                bits_f.append(f"Episodes: {ep_count}")
            reserved_files_note = " | ".join(bits_f)

        fact_budget = MAX_PROMPT_MEMORY_TOKENS - (
            _estimate_tokens_fast(reserved_files_note) if reserved_files_note else 0
        )
        for f in facts:
            if not isinstance(f, dict):
                continue
            val = str(f.get("value") or "").strip()
            if not val:
                continue
            key_lbl = str(f.get("key") or "").replace("_", " ").strip()
            piece = f"{key_lbl}: {val}" if key_lbl and key_lbl.lower() not in val.lower() else val
            candidate = prefix + " | ".join(segments + [piece]) + suffix
            if _estimate_tokens_fast(candidate) > fact_budget:
                break
            segments.append(piece)

        if reserved_files_note:
            segments.append(reserved_files_note)

        if not segments:
            return ""
        rendered = prefix + " | ".join(segments) + suffix
        if _estimate_tokens_fast(rendered) > MAX_PROMPT_MEMORY_TOKENS:
            core = " | ".join(segments)[:500].rstrip()
            rendered = f"{prefix}{core}…]"
        return rendered

    @staticmethod
    def _upsert_fact_list(
        facts: list[dict[str, Any]],
        *,
        key: str,
        category: str,
        value: str,
        confidence: float = 0.9,
    ) -> tuple[list[dict[str, Any]], bool]:
        clean_val, was_redacted = scrub_secrets_and_gps_0b(value)
        clean_val = re.sub(r"\s+", " ", clean_val).strip(" .,;")[:220]
        if not clean_val or was_redacted or "[REDACTED" in clean_val:
            return (facts, False)
        norm_key = _normalize_fact_key(key, clean_val)
        norm_cat = _normalize_category(category)
        now = round(time.time(), 3)

        updated = False
        changed = False
        out: list[dict[str, Any]] = []
        for existing in facts:
            if existing.get("key") == norm_key:
                updated = True
                if existing.get("value") != clean_val or existing.get("category") != norm_cat:
                    changed = True
                    out.append(
                        PersonFact(
                            key=norm_key,
                            category=norm_cat,
                            value=clean_val,
                            confidence=confidence,
                            updated_at=now,
                        ).to_dict()
                    )
                else:
                    out.append(existing)
            else:
                out.append(existing)
        if not updated:
            changed = True
            out.insert(
                0,
                PersonFact(
                    key=norm_key,
                    category=norm_cat,
                    value=clean_val,
                    confidence=confidence,
                    updated_at=now,
                ).to_dict(),
            )
        out.sort(key=lambda f: float(f.get("updated_at") or 0.0), reverse=True)
        return (out[:MAX_STORED_FACTS], changed)

    def apply_explicit_fast_cues_0b(
        self,
        owner_id: str,
        companion_id: str,
        user_text: str,
    ) -> dict[str, Any]:
        """Instant 0 ms deterministic regex pass for unambiguous self-introductions & forget commands."""
        raw_text = str(user_text or "").strip()
        if not raw_text:
            prof = self.load_profile(owner_id, companion_id)
            return {**prof, "changed": False}

        scrubbed, _ = scrub_sensitive_secrets_0b(raw_text)
        _, pdir = self._person_dir(owner_id, companion_id)

        with self._lock:
            prof = self.load_profile(owner_id, companion_id)
            if _FORGET_ALL_RE.search(scrubbed):
                for sub_d in ("topics", "episodes"):
                    sd = pdir / sub_d
                    if sd.exists() and not sd.is_symlink():
                        shutil.rmtree(sd, ignore_errors=True)
                for fp in (self._fts_db_path_locked(pdir), pdir / "fts.sqlite", pdir / "INDEX.md"):
                    if fp.is_file():
                        try:
                            fp.unlink()
                        except OSError:
                            pass
                leg = self._legacy_person_dir(owner_id, companion_id)
                if leg is not None and leg.exists():
                    shutil.rmtree(leg, ignore_errors=True)
                prof["name"] = ""
                prof["asked_name_once"] = False
                prof["facts"] = []
                saved = self._save_profile_locked(pdir, prof)
                return {**saved, "changed": True}

            changed = False
            facts = list(prof.get("facts") or [])

            if _FORGET_NAME_RE.search(scrubbed):
                if prof.get("name"):
                    prof["name"] = ""
                    changed = True
                before_len = len(facts)
                facts = [f for f in facts if f.get("key") not in ("name", "preferred_name")]
                if len(facts) != before_len:
                    changed = True
            else:
                # 1. Explicit name ("My name is Santhosh", "Call me Alex", or short "Hi, I'm Maya")
                cand_name = ""
                m_call = _EXPLICIT_NAME_CALL_RE.search(scrubbed)
                if m_call:
                    cand_name = _format_clean_name(m_call.group(1))
                elif len(scrubbed) <= 64:
                    m_iam = _GREETING_IAM_NAME_RE.match(scrubbed)
                    if m_iam:
                        cand_name = _format_clean_name(m_iam.group(1))

                if cand_name and cand_name != prof.get("name"):
                    prof["name"] = cand_name
                    prof["asked_name_once"] = True
                    changed = True

            # 2. Explicit craft/role + location ("I'm a software engineer in Chennai")
            m_rc = _EXPLICIT_ROLE_CITY_RE.search(scrubbed)
            if m_rc:
                role_txt = m_rc.group(1).strip()
                city_txt = m_rc.group(2).strip()
                if role_txt.lower() not in _NON_ROLE_PHRASES and len(role_txt) >= 3:
                    facts, c1 = self._upsert_fact_list(
                        facts, key="role", category="craft_and_work", value=role_txt, confidence=0.95
                    )
                    changed = changed or c1
                if len(city_txt) >= 2 and city_txt.lower() not in _NON_NAME_WORDS:
                    facts, c2 = self._upsert_fact_list(
                        facts, key="home_location", category="life_and_places", value=city_txt, confidence=0.95
                    )
                    changed = changed or c2
            else:
                m_role = _EXPLICIT_ROLE_ONLY_RE.search(scrubbed)
                if m_role:
                    role_txt = m_role.group(1).strip()
                    first_w = role_txt.split()[0].lower() if role_txt.split() else ""
                    if first_w not in _NON_ROLE_PHRASES and role_txt.lower() not in _NON_ROLE_PHRASES and len(role_txt) >= 4:
                        facts, c_r = self._upsert_fact_list(
                            facts, key="role", category="craft_and_work", value=role_txt, confidence=0.92
                        )
                        changed = changed or c_r

                m_city = _EXPLICIT_CITY_RE.search(scrubbed)
                if m_city:
                    city_txt = m_city.group(1).strip()
                    if len(city_txt) >= 2 and city_txt.lower() not in _NON_NAME_WORDS:
                        facts, c_c = self._upsert_fact_list(
                            facts, key="home_location", category="life_and_places", value=city_txt, confidence=0.95
                        )
                        changed = changed or c_c

            if not changed:
                return {**prof, "changed": False}
            prof["facts"] = facts
            saved = self._save_profile_locked(pdir, prof)
            return {**saved, "changed": True}

    def _resolve_canonical_topic_slug_locked(self, topics_dir: Path, raw_slug: str) -> tuple[str, bool]:
        req_slug = _normalize_kebab_slug(raw_slug, fallback="general-notes")
        if not topics_dir.is_dir() or topics_dir.is_symlink():
            return req_slug, False
        exact_fp = topics_dir / f"{req_slug}.md"
        if exact_fp.is_file() and not exact_fp.is_symlink():
            return req_slug, True
        best_slug = req_slug
        best_jaccard = 0.0
        for fp in sorted(topics_dir.glob("*.md")):
            if not fp.is_file() or fp.is_symlink():
                continue
            ov = _jaccard_word_overlap(req_slug, fp.stem)
            if ov >= 0.5 and ov > best_jaccard:
                best_jaccard = ov
                best_slug = fp.stem
        return best_slug, (best_jaccard >= 0.5)

    def upsert_topic_file(
        self,
        owner_id: str,
        companion_id: str,
        *,
        slug: str,
        title: str,
        summary_line: str,
        add_bullets: Sequence[str],
        supersede_substrings: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Create or merge into `topics/<slug>.md` with Jaccard `< 0.5` dedupe, `## History` supersedes, FTS5 & `INDEX.md`."""
        _, pdir = self._person_dir(owner_id, companion_id)
        today_str = _today_utc_iso()

        clean_title, _ = scrub_secrets_and_gps_0b(str(title or "").strip())
        clean_summary, _ = scrub_secrets_and_gps_0b(str(summary_line or "").strip())
        clean_summary = re.sub(r"\s+", " ", clean_summary).strip()[:160]

        prepared_adds: list[str] = []
        for raw_b in add_bullets or ():
            b_scr, _ = scrub_secrets_and_gps_0b(str(raw_b or ""))
            b_scr = re.sub(r"^[-*•\s]+", "", b_scr.strip())
            b_scr = re.sub(r"\s+", " ", b_scr).strip()
            b_scr = _UPDATED_DATE_SUFFIX_RE.sub("", b_scr).strip()[:280]
            if b_scr:
                prepared_adds.append(b_scr)

        sup_subs = [
            str(s).strip().lower()
            for s in (supersede_substrings or ())
            if str(s or "").strip()
        ]

        with self._lock:
            topics_dir = pdir / "topics"
            topics_dir.mkdir(parents=True, exist_ok=True)
            final_slug, merged_existing = self._resolve_canonical_topic_slug_locked(topics_dir, slug or title)
            target_fp = (topics_dir / f"{final_slug}.md").resolve()
            if not target_fp.is_relative_to(topics_dir.resolve()):
                raise ValueError("Invalid topic file path")

            existing_md = ""
            if target_fp.is_file() and not target_fp.is_symlink():
                existing_md = target_fp.read_text(encoding="utf-8", errors="replace")
            else:
                existing_files = [
                    fp for fp in topics_dir.glob("*.md") if fp.is_file() and not fp.is_symlink()
                ]
                if len(existing_files) >= MAX_TOPIC_FILES:
                    existing_files.sort(key=lambda f: f.stat().st_mtime)
                    for evict_fp in existing_files[: len(existing_files) - MAX_TOPIC_FILES + 1]:
                        self._fts_delete_locked(pdir, f"topics/{evict_fp.name}")
                        try:
                            evict_fp.unlink()
                        except OSError:
                            pass

            parsed = _parse_topic_markdown(
                existing_md,
                clean_title or final_slug.replace("-", " ").title(),
            )
            eff_title = clean_title or parsed["title"] or final_slug.replace("-", " ").title()
            eff_summary = clean_summary or parsed["summary"] or (prepared_adds[0][:120] if prepared_adds else eff_title)

            kept_active: list[str] = []
            history_bullets: list[str] = list(parsed["history_bullets"])
            history_seen = {h.lower() for h in history_bullets}
            superseded_count = 0

            for old_b in parsed["active_bullets"]:
                old_core = _UPDATED_DATE_SUFFIX_RE.sub("", old_b).strip()
                if sup_subs and any(sub in old_core.lower() for sub in sup_subs):
                    hist_entry = f"[Superseded {today_str}] {old_core}"
                    if hist_entry.lower() not in history_seen:
                        history_bullets.insert(0, hist_entry)
                        history_seen.add(hist_entry.lower())
                    superseded_count += 1
                else:
                    kept_active.append(old_b)

            core_to_idx: dict[str, int] = {
                _UPDATED_DATE_SUFFIX_RE.sub("", b).strip().lower(): idx
                for idx, b in enumerate(kept_active)
            }
            for b_core in prepared_adds:
                stamped = f"{b_core} (Updated: {today_str})"
                norm_c = b_core.lower()
                if norm_c in core_to_idx:
                    kept_active[core_to_idx[norm_c]] = stamped
                else:
                    core_to_idx[norm_c] = len(kept_active)
                    kept_active.append(stamped)

            kept_active = kept_active[-36:]
            history_bullets = history_bullets[:16]

            md_lines = [
                f"# {eff_title}",
                f"> Summary: {eff_summary} (Updated: {today_str})",
                "",
                "## Active Notes",
            ]
            if kept_active:
                md_lines.extend(f"- {b}" for b in kept_active)
            else:
                md_lines.append(f"- {eff_summary} (Updated: {today_str})")
            if history_bullets:
                md_lines.extend(["", "## History"])
                md_lines.extend(f"- {h}" for h in history_bullets)
            final_md = "\n".join(md_lines).strip() + "\n"

            _atomic_write_text(target_fp, final_md)
            rel_path = f"topics/{final_slug}.md"
            self._fts_upsert_locked(pdir, rel_path, eff_title, final_md)
            idx_md = self._write_index_md_locked(pdir)
            self._notify_git_dirty(f"topic-{final_slug}")
            return {
                "ok": True,
                "slug": final_slug,
                "path": rel_path,
                "title": eff_title,
                "merged_existing": merged_existing,
                "active_count": len(kept_active),
                "superseded_count": superseded_count,
                "index_md": idx_md,
            }

    def record_episode_file(
        self,
        owner_id: str,
        companion_id: str,
        *,
        slug: str,
        title: str,
        markdown_body: str,
    ) -> dict[str, Any]:
        """Write concise 5-8 bullet `episodes/<YYYY-MM-DD>-<slug>.md`, enforce 60-file cap, update FTS5 & `INDEX.md`."""
        _, pdir = self._person_dir(owner_id, companion_id)
        today_str = _today_utc_iso()
        stripped_slug = re.sub(r"^\d{4}-\d{2}-\d{2}-+", "", str(slug or "").strip())
        clean_slug = _normalize_kebab_slug(stripped_slug or title, fallback="episode")
        ep_stem = f"{today_str}-{clean_slug}"[:76].rstrip("-")

        clean_title, _ = scrub_secrets_and_gps_0b(str(title or "").strip())
        eff_title = re.sub(r"\s+", " ", clean_title).strip()[:96] or clean_slug.replace("-", " ").title()
        clean_body, _ = scrub_secrets_and_gps_0b(str(markdown_body or "").strip())

        extracted_bullets: list[str] = []
        placeholder_phrases = (
            "no explicit standalone decisions recorded yet",
            "none referenced in compacted turns",
            "continue seamlessly from recent verbatim turns",
        )
        for raw_ln in clean_body.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            if ln.startswith(("- ", "* ")):
                b_txt = ln[2:].strip()
            else:
                b_txt = ln
            if not b_txt or any(p in b_txt.lower() for p in placeholder_phrases):
                continue
            if b_txt not in extracted_bullets:
                extracted_bullets.append(b_txt[:240])
            if len(extracted_bullets) >= 8:
                break

        ep_lines = [
            f"# {eff_title}",
            f"> Recorded: {today_str}",
            "",
        ]
        if extracted_bullets:
            ep_lines.extend(f"- {b}" for b in extracted_bullets[:8])
        elif clean_body:
            ep_lines.append(f"- {re.sub(r'\\s+', ' ', clean_body)[:240]}")
        else:
            ep_lines.append(f"- Session checkpoint recorded on {today_str}.")
        final_ep_md = "\n".join(ep_lines).strip() + "\n"

        with self._lock:
            eps_dir = pdir / "episodes"
            eps_dir.mkdir(parents=True, exist_ok=True)
            target_fp = (eps_dir / f"{ep_stem}.md").resolve()
            if not target_fp.is_relative_to(eps_dir.resolve()):
                raise ValueError("Invalid episode file path")
            _atomic_write_text(target_fp, final_ep_md)
            rel_path = f"episodes/{ep_stem}.md"
            self._fts_upsert_locked(pdir, rel_path, eff_title, final_ep_md)

            all_eps = [fp for fp in eps_dir.glob("*.md") if fp.is_file() and not fp.is_symlink()]
            if len(all_eps) > MAX_EPISODE_FILES:
                all_eps.sort(key=lambda f: (f.name, f.stat().st_mtime))
                for evict_fp in all_eps[: len(all_eps) - MAX_EPISODE_FILES]:
                    self._fts_delete_locked(pdir, f"episodes/{evict_fp.name}")
                    try:
                        evict_fp.unlink()
                    except OSError:
                        pass

            idx_md = self._write_index_md_locked(pdir)
            self._notify_git_dirty(f"episode-{ep_stem}")
            return {
                "ok": True,
                "slug": ep_stem,
                "path": rel_path,
                "title": eff_title,
                "bullet_count": len(extracted_bullets),
                "index_md": idx_md,
            }

    def list_context_files(self, owner_id: str, companion_id: str) -> list[dict[str, Any]]:
        """List metadata for `INDEX.md`, `memory.md`, `topics/*.md`, and `episodes/*.md`."""
        _, pdir = self._person_dir(owner_id, companion_id)
        with self._lock:
            return self._list_context_files_locked(pdir)

    def read_context_file_for_ui(
        self, owner_id: str, companion_id: str, rel_path: str
    ) -> dict[str, Any]:
        """Safely read a context file (`INDEX.md`, `memory.md`, `topics/*.md`, `episodes/*.md`, `SOCIAL_PLAYBOOK.md`, `relationships/*.md`) for Studio UI."""
        safe_cid, pdir = self._person_dir(owner_id, companion_id)
        norm_req = str(rel_path or "").strip().replace("\\", "/").lstrip("/")
        if norm_req == "SOCIAL_PLAYBOOK.md":
            pb_fp = self.social_ledger.playbook_path
            if not pb_fp.is_file() or pb_fp.is_symlink():
                return {"ok": False, "error": "Memory context file not found: SOCIAL_PLAYBOOK.md"}
            clean_pb, _ = scrub_secrets_and_gps_0b(pb_fp.read_text(encoding="utf-8", errors="replace"))
            return {
                "ok": True,
                "path": "SOCIAL_PLAYBOOK.md",
                "kind": "playbook",
                "title": "Social Playbook",
                "content": clean_pb,
                "updated_at": round(pb_fp.stat().st_mtime, 3),
            }
        if _SAFE_REL_MD_RE.fullmatch(norm_req) and ".." not in norm_req:
            rel_stem = norm_req.split("/", 1)[1][:-3]
            if rel_stem.lower().startswith("cmp_") and rel_stem != safe_cid:
                return {"ok": False, "error": "Invalid or disallowed memory file path."}
            rel_fp = (self.social_ledger.root_dir / norm_req).resolve()
            if (
                not rel_fp.is_relative_to(self.social_ledger.relationships_dir)
                or not rel_fp.is_file()
                or rel_fp.is_symlink()
            ):
                return {"ok": False, "error": f"Memory context file not found: {norm_req}"}
            clean_rel, _ = scrub_secrets_and_gps_0b(rel_fp.read_text(encoding="utf-8", errors="replace"))
            return {
                "ok": True,
                "path": norm_req,
                "kind": "relationship",
                "content": clean_rel,
                "updated_at": round(rel_fp.stat().st_mtime, 3),
            }
        with self._lock:
            resolved_pair = self._resolve_safe_memory_rel_path(pdir, rel_path)
            if resolved_pair is None:
                return {"ok": False, "error": "Invalid or disallowed memory file path."}
            norm_rel, target_fp = resolved_pair
            if not target_fp.is_file():
                if norm_rel == "INDEX.md":
                    content = self._render_index_md_locked(pdir)
                    return {"ok": True, "path": "INDEX.md", "kind": "index", "title": "Master Memory Index", "content": content}
                if norm_rel == "memory.md":
                    prof = self.load_profile(owner_id, companion_id)
                    content = self._render_markdown_summary(prof)
                    return {"ok": True, "path": "memory.md", "kind": "identity", "title": "Core Identity & Facts", "content": content}
                return {"ok": False, "error": f"Memory context file not found: {norm_rel}"}
            raw_txt = target_fp.read_text(encoding="utf-8", errors="replace")
            clean_txt, _ = scrub_secrets_and_gps_0b(raw_txt)
            kind = (
                "index"
                if norm_rel == "INDEX.md"
                else (
                    "identity"
                    if norm_rel == "memory.md"
                    else ("skill" if norm_rel.startswith("skills/") else ("topic" if norm_rel.startswith("topics/") else "episode"))
                )
            )
            return {
                "ok": True,
                "path": norm_rel,
                "kind": kind,
                "content": clean_txt,
                "updated_at": round(target_fp.stat().st_mtime, 3),
            }

    def recall_context(
        self,
        owner_id: str,
        companion_id: str,
        *,
        query: str = "",
        file_rel_path: str = "",
        max_tokens: int = 650,
    ) -> dict[str, Any]:
        """3-Tier `memory_recall` backend: read a specific Markdown file, run FTS5 BM25 search, or inspect `INDEX.md`."""
        _, pdir = self._person_dir(owner_id, companion_id)
        tok_cap = max(64, min(2400, int(max_tokens or 650)))
        req_file = str(file_rel_path or "").strip()
        req_query = str(query or "").strip()

        with self._lock:
            if req_file:
                resolved_pair = self._resolve_safe_memory_rel_path(pdir, req_file)
                if resolved_pair is None:
                    return {
                        "ok": False,
                        "mode": "file",
                        "error": "Invalid or disallowed memory file path (allowed: INDEX.md, memory.md, skills/<slug>/SKILL.md, topics/*.md, episodes/*.md).",
                    }
                norm_rel, target_fp = resolved_pair
                if not target_fp.is_file():
                    if norm_rel == "INDEX.md":
                        idx_txt = self._render_index_md_locked(pdir)
                        return {"ok": True, "mode": "file", "path": "INDEX.md", "content": _clip_text_to_tokens(idx_txt, tok_cap)}
                    if norm_rel == "memory.md":
                        prof = self.load_profile(owner_id, companion_id)
                        mem_txt = self._render_markdown_summary(prof)
                        return {"ok": True, "mode": "file", "path": "memory.md", "content": _clip_text_to_tokens(mem_txt, tok_cap)}
                    return {"ok": False, "mode": "file", "error": f"Memory file not found: {norm_rel}"}
                g_file = self._get_hot_graph_locked(pdir)
                nd_mem = g_file.nodes.get(norm_rel)
                if nd_mem is not None and nd_mem.body:
                    return {
                        "ok": True,
                        "mode": "file",
                        "engine": "hot_graph_ram",
                        "path": norm_rel,
                        "content": _clip_text_to_tokens(nd_mem.body, tok_cap),
                    }
                raw_txt = target_fp.read_text(encoding="utf-8", errors="replace")
                clean_txt, _ = scrub_secrets_and_gps_0b(raw_txt)
                return {
                    "ok": True,
                    "mode": "file",
                    "path": norm_rel,
                    "content": _clip_text_to_tokens(clean_txt, tok_cap),
                }

            ctx_items = self._list_context_files_locked(pdir)
            index_files = [str(it["path"]) for it in ctx_items if it.get("path")]

            if req_query:
                g = self._get_hot_graph_locked(pdir)
                raw_hits = g.search_rrf_and_graph(req_query, limit=4)
                hits: list[dict[str, Any]] = []
                for h in raw_hits:
                    sp_clean, _ = scrub_secrets_and_gps_0b(str(h.get("snippet") or ""))
                    t_clean, _ = scrub_secrets_and_gps_0b(str(h.get("title") or ""))
                    item_out: dict[str, Any] = {
                        "path": str(h.get("path") or ""),
                        "title": t_clean[:96],
                        "snippet": re.sub(r"\s+", " ", sp_clean).strip()[:220],
                    }
                    if h.get("supersedes"):
                        item_out["supersedes"] = list(h["supersedes"])
                    if h.get("relations"):
                        item_out["relations"] = list(h["relations"])
                    hits.append(item_out)

                return {
                    "ok": True,
                    "mode": "search",
                    "engine": "hot_graph_rrf",
                    "recall_ms": g.last_recall_ms,
                    "graph_nodes": len(g.nodes),
                    "query": req_query,
                    "hits": hits,
                    "index_files": index_files,
                }

            idx_md = (
                (pdir / "INDEX.md").read_text(encoding="utf-8", errors="replace")
                if ((pdir / "INDEX.md").is_file() and not (pdir / "INDEX.md").is_symlink())
                else self._render_index_md_locked(pdir)
            )
            clean_idx, _ = scrub_secrets_and_gps_0b(idx_md)
            topics_list = [str(it["path"]) for it in ctx_items if it.get("kind") == "topic"]
            episodes_list = [str(it["path"]) for it in ctx_items if it.get("kind") == "episode"]
            return {
                "ok": True,
                "mode": "index",
                "path": "INDEX.md",
                "content": _clip_text_to_tokens(clean_idx, tok_cap),
                "index_md": _clip_text_to_tokens(clean_idx, tok_cap),
                "topics": topics_list,
                "episodes": episodes_list,
                "index_files": index_files,
            }

    def selective_auto_hint_0b(
        self,
        owner_id: str,
        companion_id: str,
        *,
        goal_text: str,
        turn_intent: str = "",
    ) -> str:
        """Strict anti-noise `0B` pointer gate (`<= 90` tokens; `""` on unrelated tasks like `'write fizzbuzz'`)."""
        text = str(goal_text or "").strip()
        if not text:
            return ""
        _, pdir = self._person_dir(owner_id, companion_id)
        if not pdir.is_dir() or pdir.is_symlink():
            return ""

        has_continuity_cue = bool(_MEMORY_CONTINUITY_CUE_RE.search(text))
        goal_words = set(re.findall(r"[a-z0-9]{3,}", text.lower()))

        matched_topic_item: dict[str, Any] | None = None
        with self._lock:
            ctx_items = self._list_context_files_locked(pdir)
            topic_items = [it for it in ctx_items if it.get("kind") == "topic"]
            ep_items = [it for it in ctx_items if it.get("kind") == "episode"]
            if not topic_items and not ep_items:
                return ""

            for t_it in topic_items:
                slug = str(t_it.get("slug") or "")
                slug_words = [w for w in slug.split("-") if len(w) >= 3]
                distinctive = [
                    w for w in slug_words if len(w) >= 4 and w not in _GENERIC_SLUG_STOPWORDS
                ]
                if not distinctive:
                    continue
                if len(slug_words) == 1 and distinctive[0] in goal_words:
                    matched_topic_item = t_it
                    break
                if (
                    len(slug_words) >= 2
                    and any(w in goal_words for w in distinctive)
                    and sum(1 for w in slug_words if w in goal_words) >= 2
                ):
                    matched_topic_item = t_it
                    break

            if not has_continuity_cue and matched_topic_item is None:
                return ""

            best_path = ""
            best_snip = ""
            if matched_topic_item is not None:
                best_path = str(matched_topic_item.get("path") or "")
                best_snip = str(matched_topic_item.get("summary") or matched_topic_item.get("title") or "")
            else:
                srch = self.recall_context(owner_id, companion_id, query=text)
                hits = srch.get("hits") if isinstance(srch, dict) else []
                picked_hit = None
                if isinstance(hits, list):
                    for h in hits:
                        if isinstance(h, dict) and str(h.get("path") or "").startswith(("topics/", "episodes/")):
                            picked_hit = h
                            break
                if picked_hit is not None:
                    best_path = str(picked_hit.get("path") or "")
                    best_snip = str(picked_hit.get("snippet") or picked_hit.get("title") or "")
                elif topic_items:
                    best_path = str(topic_items[0].get("path") or "")
                    best_snip = str(topic_items[0].get("summary") or topic_items[0].get("title") or "")
                elif ep_items:
                    best_path = str(ep_items[0].get("path") or "")
                    best_snip = str(ep_items[0].get("summary") or ep_items[0].get("title") or "")

        if not best_path:
            return ""
        clean_snip, _ = scrub_secrets_and_gps_0b(re.sub(r"\s+", " ", best_snip).strip())
        prefix = f"[Relevant Long-Term Context in {best_path} — call memory_recall(file='{best_path}') for full details: "
        suffix = "]"
        rem_tokens = max(12, MAX_AUTO_HINT_TOKENS - _estimate_tokens_fast(prefix + suffix))
        max_snip_chars = max(32, int(rem_tokens * 3.4))
        if len(clean_snip) > max_snip_chars:
            clean_snip = clean_snip[: max_snip_chars - 1].rstrip() + "…"
        hint = f"{prefix}{clean_snip}{suffix}"
        if _estimate_tokens_fast(hint) > MAX_AUTO_HINT_TOKENS:
            hint = f"{prefix}{clean_snip[:72].rstrip()}…{suffix}"
        return hint

    def consolidate_turn_with_llm(
        self,
        owner_id: str,
        companion_id: str,
        *,
        user_text: str,
        assistant_text: str,
        extractor_fn: Callable[[str], str] | None = None,
    ) -> dict[str, Any]:
        """Async GPU 1 background consolidation after GPU 0 has already replied."""
        scrubbed_user, _ = scrub_secrets_and_gps_0b(user_text or "")
        scrubbed_asst, _ = scrub_secrets_and_gps_0b(assistant_text or "")

        # Run 0B fast cues first (handles immediate forget/name/role even if extractor_fn is None).
        fast_res = self.apply_explicit_fast_cues_0b(owner_id, companion_id, scrubbed_user)
        changed = bool(fast_res.get("changed"))

        _, pdir = self._person_dir(owner_id, companion_id)

        # If Clover asked for their name in this assistant turn, mark asked_name_once = True.
        if scrubbed_asst and _ASSISTANT_ASKED_NAME_RE.search(scrubbed_asst):
            with self._lock:
                cur = self.load_profile(owner_id, companion_id)
                if not cur.get("asked_name_once"):
                    cur["asked_name_once"] = True
                    fast_res = {**self._save_profile_locked(pdir, cur), "changed": True}
                    changed = True

        # Check whether user just answered a prior name prompt with a 1-2 word name (e.g. "Santhosh").
        norm_low = re.sub(r"[!.,?]+$", "", scrubbed_user.strip()).strip().lower()
        if not norm_low or norm_low in _TRIVIAL_SHORT_TURNS:
            prof = self.load_profile(owner_id, companion_id)
            return {**prof, "changed": changed}

        words = scrubbed_user.strip().split()
        cur_prof = self.load_profile(owner_id, companion_id)
        awaiting_name_reply = bool(cur_prof.get("asked_name_once") and not cur_prof.get("name"))

        if awaiting_name_reply and 1 <= len(words) <= 2 and re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,32}", scrubbed_user.strip()):
            cand = _format_clean_name(scrubbed_user.strip())
            if cand:
                with self._lock:
                    prof = self.load_profile(owner_id, companion_id)
                    prof["name"] = cand
                    saved = self._save_profile_locked(pdir, prof)
                    return {**saved, "changed": True}

        # Skip GPU 1 call for 1-word turns or purely impersonal technical turns with zero self-reference.
        if len(words) <= 1 or not _PERSONAL_SIGNAL_RE.search(scrubbed_user):
            prof = self.load_profile(owner_id, companion_id)
            return {**prof, "changed": changed}

        if extractor_fn is None:
            prof = self.load_profile(owner_id, companion_id)
            return {**prof, "changed": changed}

        existing_compact = [
            {"key": f.get("key"), "category": f.get("category"), "value": f.get("value")}
            for f in (cur_prof.get("facts") or [])[:MAX_STORED_FACTS]
        ]
        existing_topics = [
            it.get("slug")
            for it in (cur_prof.get("context_files") or [])
            if isinstance(it, dict) and it.get("kind") == "topic" and it.get("slug")
        ]
        prompt = (
            "You extract durable, person-shared companion memory facts and optional topic context notes from a conversation turn.\n"
            "Return STRICT JSON ONLY with this exact schema:\n"
            '{"name": "", "upserts": [{"key": "snake_case_key", "category": "identity|craft_and_work|projects_and_goals|preferences_and_style|life_and_places", "value": "concise durable fact"}], "forget_keys": [], "topic_update": null}\n'
            'When the turn establishes durable multi-bullet project/domain/personal context worth filing under `topics/<slug>.md`, set `"topic_update": {"slug": "kebab-case-slug", "title": "Clean Topic Title", "summary": "1-line summary", "add_bullets": ["durable bullet"], "supersede": ["optional old phrase replaced"]}` (otherwise `null`).\n\n'
            "Rules:\n"
            "- Extract ONLY durable facts directly stated by the USER about themselves or their ongoing projects: preferred name, "
            "craft/role/profession, ongoing projects/architecture/goals, communication/dietary/workflow preferences, or home city/places.\n"
            "- Reuse an existing topic slug when relevant instead of inventing near-duplicates.\n"
            "- NEVER extract temporary one-off queries (e.g. debugging an error, checking weather, asking trivia), "
            "assistant assumptions, or any secrets/passwords/API keys/card numbers/GPS coordinates.\n"
            "- If the user asks to forget a specific fact, put its key in `forget_keys`.\n"
            "- If the user shared NO new durable personal/project facts, return `{\"name\": \"\", \"upserts\": [], \"forget_keys\": [], \"topic_update\": null}`.\n\n"
            f"Current known name: {json.dumps(cur_prof.get('name') or '')}\n"
            f"Current known facts: {json.dumps(existing_compact, ensure_ascii=False)}\n"
            f"Existing topic slugs: {json.dumps(existing_topics, ensure_ascii=False)}\n"
            f"Assistant context (brief): {scrubbed_asst[:280]}\n"
            f"User message: {scrubbed_user[:1600]}\n"
        )

        try:
            raw_resp = extractor_fn(prompt)
        except Exception:
            prof = self.load_profile(owner_id, companion_id)
            return {**prof, "changed": changed}

        parsed = _extract_json_object(raw_resp)
        if not parsed:
            prof = self.load_profile(owner_id, companion_id)
            return {**prof, "changed": changed}

        topic_up_changed = False
        raw_topic_up = parsed.get("topic_update")
        if isinstance(raw_topic_up, dict):
            t_slug = str(raw_topic_up.get("slug") or "").strip()
            t_title = str(raw_topic_up.get("title") or "").strip()
            t_sum = str(raw_topic_up.get("summary") or "").strip()
            t_adds = raw_topic_up.get("add_bullets")
            t_sup = raw_topic_up.get("supersede")
            if (t_slug or t_title) and isinstance(t_adds, list) and any(str(x or "").strip() for x in t_adds):
                self.upsert_topic_file(
                    owner_id,
                    companion_id,
                    slug=t_slug or t_title,
                    title=t_title or t_slug.replace("-", " ").title(),
                    summary_line=t_sum,
                    add_bullets=[str(x) for x in t_adds[:8] if str(x or "").strip()],
                    supersede_substrings=[str(x) for x in (t_sup if isinstance(t_sup, list) else [])[:6] if str(x or "").strip()],
                )
                topic_up_changed = True

        with self._lock:
            prof = self.load_profile(owner_id, companion_id)
            facts = list(prof.get("facts") or [])
            llm_changed = False

            extracted_name = _format_clean_name(str(parsed.get("name") or ""))
            if extracted_name and extracted_name != prof.get("name"):
                prof["name"] = extracted_name
                prof["asked_name_once"] = True
                llm_changed = True

            forget_keys = parsed.get("forget_keys")
            if isinstance(forget_keys, list) and forget_keys:
                forget_set = {_normalize_fact_key(str(k)) for k in forget_keys if k}
                before_n = len(facts)
                facts = [f for f in facts if f.get("key") not in forget_set]
                if len(facts) != before_n:
                    llm_changed = True

            upserts = parsed.get("upserts")
            if isinstance(upserts, list):
                for item in upserts[:8]:
                    if not isinstance(item, dict):
                        continue
                    raw_val = str(item.get("value") or "").strip()
                    if not raw_val:
                        continue
                    facts, did_change = self._upsert_fact_list(
                        facts,
                        key=str(item.get("key") or ""),
                        category=str(item.get("category") or "preferences_and_style"),
                        value=raw_val,
                        confidence=round(min(1.0, max(0.3, float(item.get("confidence", 0.88)))), 2),
                    )
                    llm_changed = llm_changed or did_change

            if not llm_changed:
                return {**prof, "changed": bool(changed or topic_up_changed)}
            prof["facts"] = facts[:MAX_STORED_FACTS]
            saved = self._save_profile_locked(pdir, prof)
            return {**saved, "changed": True}

    def update_profile_from_ui(
        self,
        owner_id: str,
        companion_id: str,
        *,
        name: str | None = None,
        facts: list[dict[str, Any]] | None = None,
        delete_key: str = "",
        delete_context_file: str = "",
        reset_all: bool = False,
    ) -> dict[str, Any]:
        """Transparent UI viewer/editor/forget handler for `#memory-modal`."""
        safe_cid, pdir = self._person_dir(owner_id, companion_id)
        with self._lock:
            if reset_all:
                fts_fp = self._fts_db_path_locked(pdir)
                if fts_fp.is_file():
                    try:
                        fts_fp.unlink()
                    except OSError:
                        pass
                if self.git_repo_dir is not None and fts_fp.parent.is_dir():
                    shutil.rmtree(fts_fp.parent, ignore_errors=True)
                if pdir.exists():
                    shutil.rmtree(pdir, ignore_errors=True)
                leg = self._legacy_person_dir(owner_id, companion_id)
                if leg is not None and leg.exists():
                    shutil.rmtree(leg, ignore_errors=True)
                for ext_s in (".json", ".md"):
                    rel_c = self.social_ledger.relationships_dir / f"{safe_cid}{ext_s}"
                    if rel_c.is_file():
                        try:
                            rel_c.unlink()
                        except OSError:
                            pass
                self._notify_git_dirty(f"reset-{safe_cid}")
                empty_prof = {
                    "companion_id": safe_cid,
                    "name": "",
                    "asked_name_once": False,
                    "facts": [],
                    "updated_at": round(time.time(), 3),
                    "context_files": [],
                    "index_md": "",
                }
                return {**empty_prof, "changed": True}

            prof = self.load_profile(owner_id, companion_id)
            changed = False

            if delete_context_file:
                resolved_del = self._resolve_safe_memory_rel_path(pdir, delete_context_file)
                if resolved_del is not None and resolved_del[0].startswith(("topics/", "episodes/")):
                    norm_del, del_fp = resolved_del
                    if del_fp.is_file():
                        self._fts_delete_locked(pdir, norm_del)
                        try:
                            del_fp.unlink()
                            changed = True
                        except OSError:
                            pass

            if name is not None:
                raw_n = str(name).strip()
                if not raw_n:
                    if prof.get("name"):
                        prof["name"] = ""
                        changed = True
                else:
                    clean_n, was_redacted = scrub_secrets_and_gps_0b(raw_n)
                    clean_n = clean_n.strip()[:48]
                    if not was_redacted and "[REDACTED" not in clean_n and clean_n != prof.get("name"):
                        prof["name"] = clean_n
                        prof["asked_name_once"] = True
                        changed = True

            cur_facts = list(prof.get("facts") or [])
            if delete_key:
                target_k = str(delete_key).strip()
                norm_k = _normalize_fact_key(target_k)
                filtered = [
                    f for f in cur_facts if f.get("key") != target_k and f.get("key") != norm_k
                ]
                if len(filtered) != len(cur_facts):
                    cur_facts = filtered
                    changed = True

            if facts is not None:
                rebuilt: list[dict[str, Any]] = []
                now = round(time.time(), 3)
                for item in facts[:MAX_STORED_FACTS]:
                    if not isinstance(item, dict):
                        continue
                    val_clean, was_redacted = scrub_secrets_and_gps_0b(str(item.get("value") or "").strip())
                    if not val_clean or was_redacted or "[REDACTED" in val_clean:
                        continue
                    rebuilt.append(
                        PersonFact(
                            key=_normalize_fact_key(str(item.get("key") or ""), val_clean),
                            category=_normalize_category(str(item.get("category") or "")),
                            value=val_clean[:220],
                            confidence=round(min(1.0, max(0.1, float(item.get("confidence", 0.95)))), 2),
                            updated_at=float(item.get("updated_at") or now),
                        ).to_dict()
                    )
                rebuilt.sort(key=lambda f: float(f.get("updated_at") or 0.0), reverse=True)
                cur_facts = rebuilt[:MAX_STORED_FACTS]
                changed = True

            prof["facts"] = cur_facts
            saved = self._save_profile_locked(pdir, prof)
            return {**saved, "changed": changed}
