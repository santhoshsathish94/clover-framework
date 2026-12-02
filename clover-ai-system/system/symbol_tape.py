"""Piece 1.1 — Deterministic Exact Symbol Tape (`⟦lit:k⟧`) & 0B Verbatim Quote/Number Gate.

Guarantees that high-entropy literals (18-digit integers, hashes, UUIDs, file paths, URLs,
and UI/OCR bounding boxes) are extracted deterministically before neural passes, carried on an
out-of-band symbol tape, restored bit-for-bit in tool arguments/outputs, and checked against
hallucinated numbers or fabricated quotes.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url", re.compile(r"\b(?:https?|tsock|file|ws|wss)://[^\s<>\"')\]}]+")),
    ("win_path", re.compile(r"\b[A-Za-z]:\\(?:[^\\/:*?\"<>|\r\n]+\\)*[^\\/:*?\"<>|\r\n]+")),
    ("unix_path", re.compile(r"(?<![A-Za-z0-9_])/(?:mnt|tmp|var|etc|usr|home|opt|workspace|root|proc)/[^\s<>\"')\]}]+")),
    ("uuid", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    ("hex", re.compile(r"\b0x[0-9a-fA-F]{8,}\b|\b[0-9a-fA-F]{32,64}\b")),
    ("bigint", re.compile(r"(?<![A-Za-z0-9_.\-])\d{10,}(?![A-Za-z0-9_.])")),
)

_HANDLE_RE = re.compile(r"⟦(lit|box):(\d+)⟧")
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?(?![A-Za-z_])")
_QUOTE_RE = re.compile(r"\"([^\"\n]{12,})\"")


@dataclasses.dataclass(frozen=True)
class TapeEntry:
    handle: str
    kind: str
    value: str
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)


class ExactSymbolTape:
    """Out-of-band deterministic symbol tape (`0B` parameters)."""

    def __init__(self) -> None:
        self._entries: dict[str, TapeEntry] = {}
        self._reverse_lit: dict[str, str] = {}
        self._next_lit: int = 0
        self._next_box: int = 0

    @property
    def entries(self) -> dict[str, TapeEntry]:
        return dict(self._entries)

    def register_literal(self, value: str, kind: str = "literal", **meta: Any) -> str:
        if value in self._reverse_lit:
            return self._reverse_lit[value]
        handle = f"⟦lit:{self._next_lit}⟧"
        self._next_lit += 1
        entry = TapeEntry(handle=handle, kind=kind, value=value, meta=dict(meta))
        self._entries[handle] = entry
        self._reverse_lit[value] = handle
        return handle

    def register_box(self, x: int, y: int, w: int, h: int, label: str = "", **meta: Any) -> str:
        handle = f"⟦box:{self._next_box}⟧"
        self._next_box += 1
        val = f"{x},{y},{w},{h}"
        info = {"x": int(x), "y": int(y), "w": int(w), "h": int(h), "label": label, **meta}
        self._entries[handle] = TapeEntry(handle=handle, kind="box", value=val, meta=info)
        return handle

    def encode_text(self, text: str) -> str:
        """Scan `text` deterministically, store exact literals on the tape, and return handle-tagged text."""
        spans: list[tuple[int, int, str, str]] = []
        occupied = bytearray(len(text))

        for kind, pat in _PATTERNS:
            for m in pat.finditer(text):
                s, e = m.span()
                if e <= s or any(occupied[s:e]):
                    continue
                for idx in range(s, e):
                    occupied[idx] = 1
                spans.append((s, e, kind, m.group(0)))

        if not spans:
            return text

        spans.sort(key=lambda item: item[0])
        out: list[str] = []
        cursor = 0
        for s, e, kind, raw in spans:
            out.append(text[cursor:s])
            out.append(self.register_literal(raw, kind=kind))
            cursor = e
        out.append(text[cursor:])
        return "".join(out)

    def resolve_text(self, text: str, *, strict: bool = True) -> str:
        """Expand all `⟦lit:k⟧` / `⟦box:k⟧` handles back to their bit-exact original strings."""
        def _sub(m: re.Match[str]) -> str:
            full = m.group(0)
            entry = self._entries.get(full)
            if entry is None:
                if strict:
                    raise KeyError(f"Unknown symbol tape handle: {full}")
                return full
            return entry.value

        return _HANDLE_RE.sub(_sub, text)

    def resolve_value(self, obj: Any, *, strict: bool = True) -> Any:
        """Recursively expand handles inside JSON tool arguments (dicts, lists, strings)."""
        if isinstance(obj, str):
            return self.resolve_text(obj, strict=strict)
        if isinstance(obj, list):
            return [self.resolve_value(x, strict=strict) for x in obj]
        if isinstance(obj, dict):
            return {k: self.resolve_value(v, strict=strict) for k, v in obj.items()}
        return obj


def verify_verbatim_quotes_and_numbers(
    *,
    sources: list[str],
    tool_outputs: list[str],
    candidate_reply: str,
    min_digits_for_strict_check: int = 4,
) -> dict[str, Any]:
    """`0B` Verbatim Quote & Number Gate."""
    corpus_raw = "\n".join([*sources, *tool_outputs])
    corpus_norm = " ".join(corpus_raw.split())
    allowed_numbers: set[str] = set()
    for tok in _NUMBER_TOKEN_RE.findall(corpus_raw.replace(",", "")):
        allowed_numbers.add(tok)

    ungrounded_numbers: list[str] = []
    for tok in _NUMBER_TOKEN_RE.findall(candidate_reply.replace(",", "")):
        digits_only = tok.lstrip("-").replace(".", "")
        if len(digits_only) >= min_digits_for_strict_check and tok not in allowed_numbers:
            ungrounded_numbers.append(tok)

    ungrounded_quotes: list[str] = []
    for q in _QUOTE_RE.findall(candidate_reply):
        q_norm = " ".join(q.split())
        if q_norm not in corpus_norm:
            ungrounded_quotes.append(q)

    ok = not ungrounded_numbers and not ungrounded_quotes
    return {
        "verified": ok,
        "ungrounded_numbers": ungrounded_numbers,
        "ungrounded_quotes": ungrounded_quotes,
    }
