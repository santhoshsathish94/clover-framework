"""Token-counted conversation turn log (`turns.jsonl`) & 75% / 85% checkpoint compactor.

Maintains a durable, privacy-safe per-conversation log and progressive Markdown
checkpoints (`checkpoints/checkpoint_NNN.md` + `checkpoints/meta.json`) so Clover's
32K effective context window on GPU 0 stays sharp without ever silently dropping turns.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_EFFECTIVE_CTX_TOKENS: int = int(os.environ.get("CLOVER_EFFECTIVE_CTX_TOKENS") or "32768")
RESERVED_SYSTEM_AND_OUTPUT_TOKENS: int = 5600
BG_COMPACT_RATIO: float = 0.75
HARD_COMPACT_RATIO: float = 0.85
VERBATIM_TAIL_BUDGET_TOKENS: int = 6500

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_FENCED_MD_RE = re.compile(r"^\s*```(?:markdown|md)?\s*\n([\s\S]*?)\n```\s*$", re.IGNORECASE)
# Scrub accidental raw GPS coordinate key/value pairs and URL origin=<lat>,<lon> params from persisted turn logs.
_RAW_GPS_KV_RE = re.compile(
    r"""(?ix)
    (?:
        ["']?(?:lat|latitude)["']?\s*[:=]\s*[-+]?\d{1,2}\.\d{3,}
        \s*[,;&\s]+\s*
        ["']?(?:lon|lng|longitude)["']?\s*[:=]\s*[-+]?\d{1,3}\.\d{3,}
    )
    """
)
_RAW_GPS_ORIGIN_RE = re.compile(
    r"(?i)\borigin=[-+]?\d+\.\d+(?:%2C|,)\s*[-+]?\d+\.\d+"
)
_FILE_REF_RE = re.compile(
    r"(?:`([^`\n]+\.[A-Za-z0-9]{1,8})`|https?://[^\s)>\]\"']+|\b[\w./\\-]+\.(?:py|js|ts|tsx|html|css|json|md|yaml|yml|toml|sh|sql|png|jpg|webp|mp4|pdf)\b)"
)

_FORBIDDEN_TURN_META_KEYS = frozenset(
    {"lat", "lon", "lng", "latitude", "longitude", "gps", "coords", "coordinates", "client_context"}
)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (`0` for empty, `max(1, int(len(text)/3.6) + 4)` otherwise)."""
    if not text:
        return 0
    s = text if isinstance(text, str) else str(text)
    if not s:
        return 0
    return max(1, int(len(s) / 3.6) + 4)


def _sanitize_identifier(raw_id: str, fallback: str = "default") -> str:
    """Sanitize `owner_id` / `conversation_id` strictly to `^[A-Za-z0-9_-]{1,64}$`."""
    cand = str(raw_id or "").strip()
    if _SAFE_ID_RE.fullmatch(cand):
        return cand
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", cand).strip("._")[:64]
    if not cleaned or not _SAFE_ID_RE.fullmatch(cleaned):
        return fallback
    return cleaned


def _scrub_raw_gps_from_text(text: str) -> str:
    if not text:
        return ""
    s = _RAW_GPS_KV_RE.sub("[gps_redacted]", text)
    return _RAW_GPS_ORIGIN_RE.sub("origin=[gps_redacted]", s)


def _extract_turn_text(turn: dict[str, Any]) -> str:
    """Extract clean turn message text (never bloated `prompt_context`)."""
    raw = turn.get("text")
    if raw is None:
        raw = turn.get("content", "")
    return str(raw or "")


def _extract_tools_invoked(turn: dict[str, Any]) -> list[str]:
    tools_raw = turn.get("tools_invoked")
    if isinstance(tools_raw, (list, tuple)):
        out: list[str] = []
        for item in tools_raw:
            name = str(item or "").strip()
            if name and name not in out:
                out.append(name[:80])
        return out[:32]
    tl = turn.get("timeline_events")
    if isinstance(tl, (list, tuple)):
        out = []
        for ev in tl:
            if isinstance(ev, dict):
                tname = str(ev.get("tool") or "").strip()
                if tname and tname not in out:
                    out.append(tname[:80])
        return out[:32]
    return []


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


def _truncate_words(text: str, max_words: int = 450) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    # Preserve line structure while capping total word count.
    lines = text.splitlines()
    kept_lines: list[str] = []
    used = 0
    for ln in lines:
        w = len(ln.split())
        if used + w <= max_words:
            kept_lines.append(ln)
            used += w
        else:
            rem = max_words - used
            if rem > 0:
                kept_lines.append(" ".join(ln.split()[:rem]) + " …")
            break
    return "\n".join(kept_lines).strip()


def _clean_line_snippet(text: str, max_chars: int = 200) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    cleaned = _scrub_raw_gps_from_text(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def _build_deterministic_checkpoint_markdown(
    *,
    prior_md: str,
    slice_turns: Sequence[dict[str, Any]],
    start_turn: int,
    end_turn: int,
) -> str:
    """Deterministic extractive fallback checkpoint (`<= 450 words`) when GPU 1 is unavailable."""
    goals: list[str] = []
    decisions: list[str] = []
    artifacts: list[str] = []
    open_threads: list[str] = []

    if prior_md.strip():
        # Carry forward compact bullets from the previous checkpoint.
        current_sec = ""
        for raw_ln in prior_md.splitlines():
            ln = raw_ln.strip()
            low = ln.lower()
            if ln.startswith("## "):
                if "goal" in low or "intent" in low:
                    current_sec = "goals"
                elif "decision" in low or "fact" in low:
                    current_sec = "decisions"
                elif "file" in low or "artifact" in low or "link" in low:
                    current_sec = "artifacts"
                elif "open" in low or "next" in low:
                    current_sec = "open"
                else:
                    current_sec = ""
            elif ln.startswith("- ") and len(ln) > 3:
                bullet = _clean_line_snippet(ln[2:], 160)
                if current_sec == "goals" and len(goals) < 3:
                    goals.append(bullet)
                elif current_sec == "decisions" and len(decisions) < 4:
                    decisions.append(bullet)
                elif current_sec == "artifacts" and len(artifacts) < 6:
                    artifacts.append(bullet)

    user_snippets: list[str] = []
    assistant_snippets: list[str] = []
    seen_refs: set[str] = set()

    for idx, t in enumerate(slice_turns, start=start_turn):
        role = str(t.get("role") or "").lower()
        txt = _extract_turn_text(t)
        if not txt.strip():
            continue
        for m in _FILE_REF_RE.finditer(txt):
            ref = (m.group(1) or m.group(0) or "").strip("`.,;:()[]")
            if ref and ref not in seen_refs and len(seen_refs) < 10:
                seen_refs.add(ref)
                artifacts.append(ref)
        for tool_name in _extract_tools_invoked(t):
            tag = f"tool:{tool_name}"
            if tag not in seen_refs and len(seen_refs) < 12:
                seen_refs.add(tag)
        snip = _clean_line_snippet(txt, 170)
        if not snip:
            continue
        if role == "user":
            user_snippets.append(f"(T{idx}) {snip}")
        elif role == "assistant":
            assistant_snippets.append(f"(T{idx}) {snip}")

    if user_snippets:
        # Keep earliest and most recent user requests from this window.
        picked_u = user_snippets[:2] + (user_snippets[-2:] if len(user_snippets) > 2 else [])
        for u in dict.fromkeys(picked_u):
            if len(goals) < 5:
                goals.append(u)

    if assistant_snippets:
        picked_a = assistant_snippets[:2] + (assistant_snippets[-2:] if len(assistant_snippets) > 2 else [])
        for a in dict.fromkeys(picked_a):
            if len(decisions) < 5:
                decisions.append(a)

    if user_snippets:
        open_threads.append(f"Latest user context before tail: {user_snippets[-1]}")
    if assistant_snippets:
        open_threads.append(f"Latest assistant response before tail: {assistant_snippets[-1]}")

    def _fmt(items: list[str], empty_msg: str) -> str:
        deduped = list(dict.fromkeys(i for i in items if i))
        if not deduped:
            return f"- {empty_msg}"
        return "\n".join(f"- {item}" for item in deduped)

    md = (
        f"## Goals & User Intent\n"
        f"{_fmt(goals, f'Conversation turns {start_turn}..{end_turn} recorded.')}\n\n"
        f"## Key Decisions & Facts\n"
        f"{_fmt(decisions, 'No explicit standalone decisions recorded yet.')}\n\n"
        f"## Files / Artifacts / Links Produced\n"
        f"{_fmt(artifacts, 'None referenced in compacted turns.')}\n\n"
        f"## Open Threads & Next Steps\n"
        f"{_fmt(open_threads, 'Continue seamlessly from recent verbatim turns.')}"
    )
    return _truncate_words(md, max_words=450)


def _build_summarizer_prompt(
    *,
    prior_md: str,
    slice_turns: Sequence[dict[str, Any]],
    start_turn: int,
    end_turn: int,
) -> str:
    rendered_turns: list[str] = []
    budget_chars = 18000
    used_chars = 0
    for idx, t in enumerate(slice_turns, start=start_turn):
        role = str(t.get("role") or "user").upper()
        txt = _THINK_BLOCK_RE.sub("", _extract_turn_text(t)).strip()
        txt = _scrub_raw_gps_from_text(txt)
        if not txt:
            continue
        if len(txt) > 2400:
            txt = txt[:1600] + "\n...[truncated]...\n" + txt[-600:]
        tools = _extract_tools_invoked(t)
        tool_suffix = f" [tools: {', '.join(tools)}]" if tools else ""
        entry = f"[Turn {idx} - {role}{tool_suffix}]:\n{txt}"
        if used_chars + len(entry) > budget_chars and rendered_turns:
            rendered_turns.append(f"... [{end_turn - idx + 1} additional turn(s) condensed] ...")
            break
        rendered_turns.append(entry)
        used_chars += len(entry)

    prior_section = (
        f"Prior verified checkpoint summary:\n{prior_md.strip()}\n\n"
        if prior_md.strip()
        else "Prior verified checkpoint summary: (None — this is Checkpoint #1)\n\n"
    )
    transcript_block = "\n\n".join(rendered_turns) if rendered_turns else "(No non-empty turns)"
    return (
        "You are compacting an ongoing Clover conversation into a verified, high-signal Markdown checkpoint.\n"
        "Merge any durable facts from the prior checkpoint with the new conversation turns below.\n"
        "Output ONLY clean Markdown (<= 450 words total, no preamble, no code fences wrapping the whole document) "
        "using these EXACT four level-2 headings:\n"
        "## Goals & User Intent\n"
        "## Key Decisions & Facts\n"
        "## Files / Artifacts / Links Produced\n"
        "## Open Threads & Next Steps\n\n"
        "Rules:\n"
        "- Preserve exact filenames, paths, URLs, numbers, user constraints, and technical decisions.\n"
        "- Never invent facts or include raw GPS lat/lon coordinates or secrets.\n"
        "- Keep bullets crisp and factual (<= 450 words total).\n\n"
        f"{prior_section}"
        f"New turns to merge (Turns {start_turn}..{end_turn}):\n"
        f"{transcript_block}\n"
    )


def _normalize_summarizer_output(raw_out: str) -> str:
    if not raw_out:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", str(raw_out)).strip()
    m = _FENCED_MD_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()
    cleaned = _scrub_raw_gps_from_text(cleaned)
    if len(cleaned) < 24:
        return ""
    return _truncate_words(cleaned, max_words=450)


class ConversationCheckpointStore:
    """Thread-safe per-`(owner_id, conversation_id)` `turns.jsonl` & Markdown checkpoint manager."""

    def __init__(
        self,
        base_dir: Path | str | None = None,
        *,
        state_root: Path | str | None = None,
    ) -> None:
        if base_dir is not None:
            resolved = Path(base_dir).resolve()
        elif state_root is not None:
            resolved = (Path(state_root) / "conversations").resolve()
        else:
            resolved = (Path.cwd() / ".clover_state" / "conversations").resolve()
        self.base_dir: Path = resolved
        self._store_lock = threading.RLock()
        self._conv_locks: dict[tuple[str, str], threading.RLock] = {}

    def _get_lock_and_dir(self, owner_id: str, conversation_id: str) -> tuple[threading.RLock, Path]:
        safe_owner = _sanitize_identifier(owner_id, fallback="local")
        safe_conv = _sanitize_identifier(conversation_id, fallback="conv_default")
        conv_dir = (self.base_dir / safe_owner / safe_conv).resolve()
        if not conv_dir.is_relative_to(self.base_dir):
            raise ValueError("Resolved conversation path escaped base_dir")
        key = (safe_owner, safe_conv)
        with self._store_lock:
            lock = self._conv_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                self._conv_locks[key] = lock
        return lock, conv_dir

    def append_turns(
        self,
        owner_id: str,
        conversation_id: str,
        new_turns: Sequence[dict[str, Any]],
        total_turn_count_after: int,
    ) -> None:
        """Append sanitized turn records to `turns.jsonl` (never storing raw GPS `lat`/`lon`)."""
        if not new_turns:
            return
        lock, conv_dir = self._get_lock_and_dir(owner_id, conversation_id)
        now_ts = time.time()
        start_idx = max(0, int(total_turn_count_after) - len(new_turns))
        lines: list[str] = []
        for offset, raw_turn in enumerate(new_turns):
            if not isinstance(raw_turn, dict):
                continue
            # Ensure forbidden GPS metadata keys are never read or copied.
            role = str(raw_turn.get("role") or "user").strip().lower()
            if role not in ("user", "assistant", "system", "tool"):
                role = "user"
            turn_idx = raw_turn.get("turn_index")
            resolved_idx = int(turn_idx) if isinstance(turn_idx, int) and turn_idx > 0 else (start_idx + offset + 1)
            ts_val = raw_turn.get("ts")
            resolved_ts = float(ts_val) if isinstance(ts_val, (int, float)) else now_ts
            safe_text = _scrub_raw_gps_from_text(_extract_turn_text(raw_turn))
            tools = [
                t for t in _extract_tools_invoked(raw_turn) if t.lower() not in _FORBIDDEN_TURN_META_KEYS
            ]
            rec = {
                "turn_index": resolved_idx,
                "role": role,
                "text": safe_text,
                "ts": round(resolved_ts, 3),
                "tools_invoked": tools,
            }
            lines.append(json.dumps(rec, ensure_ascii=False))

        if not lines:
            return
        with lock:
            conv_dir.mkdir(parents=True, exist_ok=True)
            turns_path = conv_dir / "turns.jsonl"
            with turns_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")

    def _get_latest_checkpoint_meta(
        self, owner_id: str, conversation_id: str
    ) -> tuple[int, int, str, str]:
        """Return `(checkpoint_num, covered_turn_count, markdown_text, covered_turn_id)`."""
        lock, conv_dir = self._get_lock_and_dir(owner_id, conversation_id)
        with lock:
            ckpt_dir = conv_dir / "checkpoints"
            meta_path = ckpt_dir / "meta.json"
            if not meta_path.is_file():
                return (0, 0, "", "")
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                return (0, 0, "", "")
            ckpt_num = int(meta.get("latest_checkpoint_num") or 0)
            covered_count = max(0, int(meta.get("covered_turn_count") or 0))
            saved_turn_id = str(meta.get("covered_turn_id") or "")
            if ckpt_num <= 0:
                return (0, 0, "", "")
            ckpt_path = ckpt_dir / f"checkpoint_{ckpt_num:03d}.md"
            if not ckpt_path.is_file():
                return (0, 0, "", "")
            try:
                md_text = ckpt_path.read_text(encoding="utf-8").strip()
            except Exception:
                return (0, 0, "", "")
            if not md_text:
                return (0, 0, "", "")
            return (ckpt_num, covered_count, md_text, saved_turn_id)

    def get_latest_checkpoint(self, owner_id: str, conversation_id: str) -> tuple[int, int, str]:
        """Return `(checkpoint_num, covered_turn_count, markdown_text)` (`(0, 0, "")` if none)."""
        ckpt_num, covered_count, md_text, _ = self._get_latest_checkpoint_meta(owner_id, conversation_id)
        return (ckpt_num, covered_count, md_text)

    def _choose_verbatim_tail_count(
        self,
        turns: Sequence[dict[str, Any]],
        *,
        min_start_idx: int = 0,
        tail_budget_tokens: int = VERBATIM_TAIL_BUDGET_TOKENS,
        enforce_min_four: bool = True,
    ) -> int:
        """Select how many recent turns to retain verbatim at the end of `turns`."""
        total = len(turns)
        if total == 0:
            return 0
        avail = total - min_start_idx
        if avail <= 0:
            return min(total, 6)

        acc_tokens = 0
        budget_count = 0
        for idx in range(total - 1, min_start_idx - 1, -1):
            t_tok = estimate_tokens(_extract_turn_text(turns[idx]))
            if acc_tokens + t_tok <= tail_budget_tokens or budget_count == 0:
                acc_tokens += t_tok
                budget_count += 1
            else:
                break

        if enforce_min_four and total > 6:
            # Minimum 4 turns kept verbatim if len(turns) > 6 unless 4 turns alone exceed 18K tokens.
            last4_tokens = sum(estimate_tokens(_extract_turn_text(t)) for t in turns[-4:])
            if last4_tokens <= 18000:
                keep = max(4, budget_count)
            else:
                keep = max(2, budget_count)
        elif total > 2:
            keep = max(2, budget_count)
        else:
            keep = budget_count

        return min(total, keep)

    def assemble_conversation_context(
        self,
        owner_id: str,
        conversation_id: str,
        turns: Sequence[dict[str, Any]],
        *,
        effective_window_tokens: int = DEFAULT_EFFECTIVE_CTX_TOKENS,
    ) -> dict[str, Any]:
        """Assemble checkpoint-prefixed `history_msgs` and compute 75% / 85% compaction triggers."""
        eff_win = max(4096, int(effective_window_tokens or DEFAULT_EFFECTIVE_CTX_TOKENS))
        if not turns:
            used = RESERVED_SYSTEM_AND_OUTPUT_TOKENS
            ratio = used / eff_win
            return {
                "history_msgs": [],
                "used_tokens": used,
                "fill_ratio": round(ratio, 4),
                "checkpoint_num": 0,
                "covered_turn_count": 0,
                "needs_bg_compaction": False,
                "needs_hard_compaction": False,
            }

        ckpt_num, covered_count, ckpt_md, saved_turn_id = self._get_latest_checkpoint_meta(
            owner_id, conversation_id
        )
        if covered_count > len(turns) or (
            covered_count > 0
            and saved_turn_id
            and str((turns[covered_count - 1] if isinstance(turns[covered_count - 1], dict) else {}).get("turn_id") or "")
            != saved_turn_id
        ):
            self.delete_conversation_checkpoints(owner_id, conversation_id)
            ckpt_num, covered_count, ckpt_md = (0, 0, "")
        uncovered_turns = (
            list(turns[covered_count:]) if covered_count < len(turns) else list(turns[-6:])
        )
        effective_covered = covered_count if covered_count < len(turns) else max(0, len(turns) - len(uncovered_turns))

        raw_used_tokens = (
            RESERVED_SYSTEM_AND_OUTPUT_TOKENS
            + estimate_tokens(ckpt_md)
            + sum(estimate_tokens(_extract_turn_text(t)) for t in uncovered_turns)
        )
        raw_fill_ratio = raw_used_tokens / eff_win
        needs_bg = raw_fill_ratio >= BG_COMPACT_RATIO and len(uncovered_turns) >= 6
        needs_hard = raw_fill_ratio >= HARD_COMPACT_RATIO and len(uncovered_turns) >= 4

        history_msgs: list[dict[str, str]] = []

        # Safety clamp: if fill_ratio >= HARD_COMPACT_RATIO and older uncovered turns would overflow
        # before sync compaction completes, fold older uncovered turns into a deterministic digest
        # while keeping the recent VERBATIM_TAIL_BUDGET_TOKENS verbatim.
        active_ckpt_md = ckpt_md
        active_ckpt_label = (
            f"[Conversation Checkpoint #{ckpt_num} — verified summary of turns 1..{effective_covered}]:\n{ckpt_md}"
            if ckpt_md
            else ""
        )
        active_ack = f"Understood — I have the full context from Checkpoint #{ckpt_num}."
        tail_turns = uncovered_turns

        if raw_fill_ratio >= HARD_COMPACT_RATIO and len(uncovered_turns) > 1:
            keep_tail = self._choose_verbatim_tail_count(
                uncovered_turns,
                min_start_idx=0,
                tail_budget_tokens=VERBATIM_TAIL_BUDGET_TOKENS,
                enforce_min_four=False,
            )
            if keep_tail >= len(uncovered_turns) and len(uncovered_turns) > 2:
                keep_tail = max(1, len(uncovered_turns) // 2)
            overflow_slice = uncovered_turns[: len(uncovered_turns) - keep_tail]
            if overflow_slice:
                digest_end = effective_covered + len(overflow_slice)
                digest_md = _build_deterministic_checkpoint_markdown(
                    prior_md=ckpt_md,
                    slice_turns=overflow_slice,
                    start_turn=effective_covered + 1,
                    end_turn=digest_end,
                )
                active_ckpt_md = digest_md
                if ckpt_num > 0:
                    active_ckpt_label = (
                        f"[Conversation Checkpoint #{ckpt_num} + Overflow Digest — verified summary of turns 1..{digest_end}]:\n"
                        f"{digest_md}"
                    )
                    active_ack = f"Understood — I have the full context from Checkpoint #{ckpt_num} and turns 1..{digest_end}."
                else:
                    active_ckpt_label = (
                        f"[Conversation Checkpoint Digest — verified summary of turns 1..{digest_end}]:\n"
                        f"{digest_md}"
                    )
                    active_ack = f"Understood — I have the full context from turns 1..{digest_end}."
                tail_turns = uncovered_turns[len(overflow_slice) :]

        if active_ckpt_md and active_ckpt_label:
            history_msgs.append({"role": "user", "content": active_ckpt_label})
            history_msgs.append({"role": "assistant", "content": active_ack})

        max_single_turn_chars = max(4000, int((eff_win - RESERVED_SYSTEM_AND_OUTPUT_TOKENS) * 2.4))
        for t in tail_turns:
            if not isinstance(t, dict):
                continue
            role = str(t.get("role") or "").strip().lower()
            if role not in ("user", "assistant"):
                continue
            content = _extract_turn_text(t)
            if not content:
                continue
            if raw_fill_ratio >= HARD_COMPACT_RATIO and len(content) > max_single_turn_chars:
                half = max_single_turn_chars // 2
                content = content[:half] + "\n...[middle condensed for context safety]...\n" + content[-half:]
            history_msgs.append({"role": role, "content": content})

        return {
            "history_msgs": history_msgs,
            "used_tokens": raw_used_tokens,
            "fill_ratio": round(raw_fill_ratio, 4),
            "checkpoint_num": ckpt_num,
            "covered_turn_count": covered_count,
            "needs_bg_compaction": needs_bg,
            "needs_hard_compaction": needs_hard,
        }

    def compact_turns_into_checkpoint(
        self,
        owner_id: str,
        conversation_id: str,
        turns: Sequence[dict[str, Any]],
        *,
        summarizer_fn: Callable[[str], str] | None = None,
    ) -> dict[str, Any]:
        """Roll up older uncovered turns + prior checkpoint into `checkpoint_{next_num:03d}.md`."""
        total = len(turns)
        ckpt_num, covered_count, ckpt_md, saved_turn_id = self._get_latest_checkpoint_meta(
            owner_id, conversation_id
        )
        if covered_count > total or (
            covered_count > 0
            and saved_turn_id
            and str((turns[covered_count - 1] if isinstance(turns[covered_count - 1], dict) else {}).get("turn_id") or "")
            != saved_turn_id
        ):
            self.delete_conversation_checkpoints(owner_id, conversation_id)
            ckpt_num, covered_count, ckpt_md = (0, 0, "")

        lock, conv_dir = self._get_lock_and_dir(owner_id, conversation_id)

        if total == 0:
            return {
                "checkpoint_num": ckpt_num,
                "covered_turn_count": covered_count,
                "path": "",
                "summary": ckpt_md,
                "created": False,
            }

        keep_tail = self._choose_verbatim_tail_count(
            turns,
            min_start_idx=covered_count,
            tail_budget_tokens=VERBATIM_TAIL_BUDGET_TOKENS,
            enforce_min_four=True,
        )
        min_verbatim = 4 if total > 6 else (2 if total > 2 else 1)
        if total - keep_tail <= covered_count and total - min_verbatim > covered_count:
            keep_tail = min_verbatim

        new_covered = total - keep_tail
        # Keep user->assistant turn pairs together at the boundary when possible.
        if (
            new_covered > covered_count + 1
            and new_covered < total
            and str(turns[new_covered].get("role") or "").lower() == "assistant"
        ):
            new_covered -= 1

        if new_covered <= covered_count:
            existing_path = (
                conv_dir / "checkpoints" / f"checkpoint_{ckpt_num:03d}.md" if ckpt_num > 0 else Path("")
            )
            return {
                "checkpoint_num": ckpt_num,
                "covered_turn_count": covered_count,
                "path": str(existing_path) if ckpt_num > 0 else "",
                "summary": ckpt_md,
                "created": False,
            }

        slice_to_rollup = list(turns[covered_count:new_covered])
        start_turn = covered_count + 1
        end_turn = new_covered

        new_md = ""
        if summarizer_fn is not None:
            prompt = _build_summarizer_prompt(
                prior_md=ckpt_md,
                slice_turns=slice_to_rollup,
                start_turn=start_turn,
                end_turn=end_turn,
            )
            try:
                raw_summary = summarizer_fn(prompt)
                new_md = _normalize_summarizer_output(raw_summary)
            except Exception:
                new_md = ""

        if not new_md:
            new_md = _build_deterministic_checkpoint_markdown(
                prior_md=ckpt_md,
                slice_turns=slice_to_rollup,
                start_turn=start_turn,
                end_turn=end_turn,
            )

        with lock:
            # Re-check latest checkpoint number under lock so concurrent compactions stay monotonic.
            latest_num, latest_cov, _ = self.get_latest_checkpoint(owner_id, conversation_id)
            if latest_cov >= new_covered and latest_num > 0:
                ckpt_path = conv_dir / "checkpoints" / f"checkpoint_{latest_num:03d}.md"
                latest_md = ckpt_path.read_text(encoding="utf-8").strip() if ckpt_path.is_file() else new_md
                return {
                    "checkpoint_num": latest_num,
                    "covered_turn_count": latest_cov,
                    "path": str(ckpt_path),
                    "summary": latest_md,
                    "created": False,
                }
            next_num = max(ckpt_num, latest_num) + 1
            ckpt_dir = conv_dir / "checkpoints"
            ckpt_path = ckpt_dir / f"checkpoint_{next_num:03d}.md"
            meta_path = ckpt_dir / "meta.json"
            covered_tid = (
                str(turns[new_covered - 1].get("turn_id") or "")
                if (0 < new_covered <= len(turns) and isinstance(turns[new_covered - 1], dict))
                else ""
            )
            meta_payload = {
                "latest_checkpoint_num": next_num,
                "covered_turn_count": new_covered,
                "covered_turn_id": covered_tid,
                "updated_at": round(time.time(), 3),
                "token_estimate": estimate_tokens(new_md),
            }
            _atomic_write_text(ckpt_path, new_md + "\n")
            _atomic_write_text(meta_path, json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n")

        return {
            "checkpoint_num": next_num,
            "covered_turn_count": new_covered,
            "path": str(ckpt_path),
            "summary": new_md,
            "created": True,
        }

    def delete_conversation_checkpoints(self, owner_id: str, conversation_id: str) -> None:
        """Delete `turns.jsonl` and `checkpoints/` when a user deletes or resets a conversation."""
        lock, conv_dir = self._get_lock_and_dir(owner_id, conversation_id)
        safe_owner = _sanitize_identifier(owner_id, fallback="local")
        safe_conv = _sanitize_identifier(conversation_id, fallback="conv_default")
        with lock:
            if conv_dir.exists():
                shutil.rmtree(conv_dir, ignore_errors=True)
        with self._store_lock:
            self._conv_locks.pop((safe_owner, safe_conv), None)
