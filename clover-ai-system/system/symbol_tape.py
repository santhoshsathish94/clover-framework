"""Piece 1.1 — Deterministic Exact Symbol Tape (`⟦lit:k⟧`) & 0B Verbatim Quote/Number Gate.

Hardened Spine v2 invariants:
  1. Untrusted `⟦` / `⟧` glyphs in user, web, PDF, DOM, ASR, or external tool strings are
     escaped (`〖` / `〗`) via `escape_untrusted_handles` before minting handles, preventing
     forged-handle injection (`⟦lit:0⟧` -> secret path leak).
  2. Optional cryptographic per-task `nonce` (`ExactSymbolTape(scoped_nonce=True)` ->
     `⟦lit:<8hex>:0⟧`) isolates tasks and prevents unbounded cross-task tape growth.
  3. `win_path` stops at unquoted whitespace (while supporting `"C:\\Program Files\\..."` when
     quoted), and `bigint` precedes `hex` (with bare 32–64 char `hex` requiring `[a-fA-F]`).
  4. `verify_verbatim_quotes_and_numbers` operates on NFKC-normalized `Decimal` values and
     resolved raw strings (including curly/French/multiline quotes, units/doses/currencies,
     scientific notation, scale words, signed/ratio values, and range-safe `2024-2026` parsing).
"""
from __future__ import annotations

import dataclasses
from decimal import Decimal, InvalidOperation
import re
import secrets
from typing import Any
import unicodedata

HANDLE_OPEN = "⟦"
HANDLE_CLOSE = "⟧"
ESCAPED_OPEN = "〖"
ESCAPED_CLOSE = "〗"

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url", re.compile(r"\b(?:https?|tsock|file|ws|wss)://[^\s<>\"')\]}]+")),
    (
        "win_path",
        re.compile(
            r'(?<=")[A-Za-z]:\\(?:[^\\/:*?"<>|\r\n]+\\)*[^\\/:*?"<>|\r\n]+(?=")'
            r"|\b[A-Za-z]:\\(?:[^\\/:*?\"<>|\s]+\\)*[^\\/:*?\"<>|\s]*[^\s\\/:*?\"<>|.,;:!?)}\]]"
        ),
    ),
    (
        "unix_path",
        re.compile(
            r"(?<![A-Za-z0-9_])/(?:mnt|tmp|var|etc|usr|home|opt|workspace|root|proc)/[^\s<>\"')\]}]*[^\s<>\"')\]}.,;:!?]"
        ),
    ),
    (
        "uuid",
        re.compile(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
        ),
    ),
    ("bigint", re.compile(r"(?<![A-Za-z0-9_.\-])\d{10,}(?![A-Za-z0-9_.])")),
    (
        "hex",
        re.compile(
            r"\b0x[0-9a-fA-F]{8,}\b|\b(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{32,64}\b"
        ),
    ),
)

HANDLE_RE = re.compile(r"⟦(lit|box):(?:([a-z0-9]{4,16}):)?([a-z]+|\d+)⟧")
_ALPHA_NONCE_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def _int_to_base26_alpha(idx: int) -> str:
    """Encode 0->'a', 1->'b', ..., 25->'z', 26->'aa' so scoped handles contain ZERO digits."""
    if idx < 0:
        raise ValueError("idx must be >= 0")
    chars: list[str] = []
    n = idx
    while True:
        n, rem = divmod(n, 26)
        chars.append(_ALPHA_NONCE_ALPHABET[rem])
        if n == 0:
            break
        n -= 1
    return "".join(reversed(chars))

_SCALE_FACTORS: dict[str, Decimal] = {
    "thousand": Decimal("1000"),
    "million": Decimal("1000000"),
    "billion": Decimal("1000000000"),
    "trillion": Decimal("1000000000000"),
}

_UNIT_WORDS = (
    r"%|°[CFKcfk]|mg/dl|mmol/l|tok/s|dbfs|"
    r"(?:mg|mcg|ug|kg|g|lbs?|oz|ml|dl|l|mm|cm|km|m|ft|mi|khz|mhz|ghz|hz|"
    r"kib|mib|gib|kb|mb|gb|tb|bps|ms|us|ns|secs?|seconds?|mins?|minutes?|"
    r"hrs?|hours?|days?|weeks?|months?|years?|yrs?|"
    r"tablets?|pills?|doses?|drops?|capsules?|bpm|db|kw|mw|kv|ma|[x×])\b"
)

# Non-backtracking numeric claim scanner on NFKC-normalized text
_NUMERIC_CLAIM_RE = re.compile(
    r"(?P<prefix_mult>[×x]\s*(?=\d))?"
    r"(?:(?P<curr>[$€£₹¥])\s*)?"
    r"(?P<sign>(?<![A-Za-z0-9_.)\]])[+\-])?"
    r"(?<![\d.])"
    r"(?P<body>"
    r"\d{1,3}(?:,\d{3})++(?:\.\d++)?"
    r"|\d{1,3}(?:[ \u00a0\u202f]\d{3})++(?:\.\d++)?"
    r"|\d++,\d{1,2}(?=\s*(?:%|[$€£₹¥]|" + _UNIT_WORDS + r"))"
    r"|\d++(?:\.\d++)?"
    r")"
    r"(?P<exp>[eE][+\-]?\d++)?"
    r"(?!(?:\d|\.\d|,\d{3}(?!\d)))"
    r"(?:\s*(?P<scale>thousand|million|billion|trillion)\b)?"
    r"(?:\s*(?P<unit>" + _UNIT_WORDS + r"))?",
    re.IGNORECASE,
)

_RATIO_RE = re.compile(r"(?<![\w/.\-])(\d{1,6})\s*([:/])\s*(\d{1,6})(?![\w/.\-])")

_QUOTE_PAIR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r'"([^"]*)"', re.DOTALL),
    re.compile(r"“([^”]*)”", re.DOTALL),
    re.compile(r"«([^»]*)»", re.DOTALL),
    re.compile(r"(?<![A-Za-z0-9])‘([^’]*)’", re.DOTALL),
    re.compile(r"„([^“”]*)”", re.DOTALL),
    re.compile(r"「([^」]*)」", re.DOTALL),
)


def escape_untrusted_handles(text: str) -> str:
    """Neutralize any `⟦` / `⟧` glyphs arriving from untrusted user, web, doc, or tool text."""
    if HANDLE_OPEN not in text and HANDLE_CLOSE not in text:
        return text
    return text.replace(HANDLE_OPEN, ESCAPED_OPEN).replace(HANDLE_CLOSE, ESCAPED_CLOSE)


@dataclasses.dataclass(frozen=True)
class TapeEntry:
    handle: str
    kind: str
    value: str
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)


class ExactSymbolTape:
    """Out-of-band deterministic symbol tape (`0B` parameters)."""

    def __init__(self, *, scoped_nonce: bool = False, nonce: str = "") -> None:
        # Pure-alpha [a-z]{8} nonce (~41.6 bits entropy) avoids BPE digit-splitting in math prompts
        self._nonce: str = nonce or (
            "".join(secrets.choice(_ALPHA_NONCE_ALPHABET) for _ in range(8))
            if scoped_nonce
            else ""
        )
        self._entries: dict[str, TapeEntry] = {}
        self._reverse_lit: dict[str, str] = {}
        self._next_lit: int = 0
        self._next_box: int = 0

    @property
    def nonce(self) -> str:
        return self._nonce

    @property
    def entries(self) -> dict[str, TapeEntry]:
        return dict(self._entries)

    def _format_handle(self, slot_type: str, idx: int) -> str:
        if self._nonce:
            return f"⟦{slot_type}:{self._nonce}:{_int_to_base26_alpha(idx)}⟧"
        return f"⟦{slot_type}:{idx}⟧"

    def register_literal(self, value: str, kind: str = "literal", **meta: Any) -> str:
        clean_val = escape_untrusted_handles(value)
        if clean_val in self._reverse_lit:
            return self._reverse_lit[clean_val]
        handle = self._format_handle("lit", self._next_lit)
        self._next_lit += 1
        entry = TapeEntry(handle=handle, kind=kind, value=clean_val, meta=dict(meta))
        self._entries[handle] = entry
        self._reverse_lit[clean_val] = handle
        return handle

    def register_box(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        label: str = "",
        *,
        is_full_window: bool = False,
        **meta: Any,
    ) -> str:
        handle = self._format_handle("box", self._next_box)
        self._next_box += 1
        val = f"{int(x)},{int(y)},{int(w)},{int(h)}"
        info = {
            "x": int(x),
            "y": int(y),
            "w": int(w),
            "h": int(h),
            "label": escape_untrusted_handles(label),
            "is_full_window": bool(is_full_window),
            **meta,
        }
        self._entries[handle] = entry = TapeEntry(handle=handle, kind="box", value=val, meta=info)
        return entry.handle

    def encode_text(self, text: str, *, escape_existing_handles: bool = True) -> str:
        """Escape untrusted `⟦…⟧` glyphs, store exact literals on the tape, and return handle-tagged text."""
        safe_text = escape_untrusted_handles(text) if escape_existing_handles else text
        spans: list[tuple[int, int, str, str]] = []
        occupied = bytearray(len(safe_text))

        for kind, pat in _PATTERNS:
            for m in pat.finditer(safe_text):
                s, e = m.span()
                if e <= s or any(occupied[s:e]):
                    continue
                for idx in range(s, e):
                    occupied[idx] = 1
                spans.append((s, e, kind, m.group(0)))

        if not spans:
            return safe_text

        spans.sort(key=lambda item: item[0])
        out: list[str] = []
        cursor = 0
        for s, e, kind, raw in spans:
            out.append(safe_text[cursor:s])
            out.append(self.register_literal(raw, kind=kind))
            cursor = e
        out.append(safe_text[cursor:])
        return "".join(out)

    def resolve_text(self, text: str, *, strict: bool = True) -> str:
        """Expand all handles belonging to THIS tape back to their bit-exact original strings."""

        def _sub(m: re.Match[str]) -> str:
            full = m.group(0)
            entry = self._entries.get(full)
            if entry is None:
                if strict:
                    raise KeyError(f"Unknown or cross-task symbol tape handle: {full}")
                return full
            return entry.value

        return HANDLE_RE.sub(_sub, text)

    def resolve_value(self, obj: Any, *, strict: bool = True) -> Any:
        """Recursively expand handles inside JSON tool arguments (dicts, lists, strings)."""
        if isinstance(obj, str):
            return self.resolve_text(obj, strict=strict)
        if isinstance(obj, list):
            return [self.resolve_value(x, strict=strict) for x in obj]
        if isinstance(obj, dict):
            return {k: self.resolve_value(v, strict=strict) for k, v in obj.items()}
        return obj


def _normalize_nfkc(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text)
    # Normalize Unicode minus sign (U+2212) to ASCII hyphen-minus
    return norm.replace("\u2212", "-")


def _extract_numeric_mentions(
    text: str, *, min_digits_for_bare_int: int = 4
) -> list[tuple[Decimal, str, bool]]:
    """Return `(canonical_decimal, raw_mention, requires_grounding)` from `text`."""
    norm = _normalize_nfkc(text)
    mentions: list[tuple[Decimal, str, bool]] = []

    for m in _NUMERIC_CLAIM_RE.finditer(norm):
        raw_full = m.group(0).strip()
        body = m.group("body")
        sign = m.group("sign") or ""
        exp = m.group("exp") or ""
        curr = m.group("curr") or ""
        scale = (m.group("scale") or "").lower()
        unit = m.group("unit") or ""
        prefix_mult = m.group("prefix_mult") or ""

        # Convert body to standard Decimal syntax without globally stripping commas
        if "," in body and "." not in body and re.fullmatch(r"\d+,\d{1,2}", body):
            clean_body = body.replace(",", ".")
            has_decimal = True
        else:
            has_decimal = "." in body
            clean_body = re.sub(r"[, \u00a0\u202f]", "", body)

        digits_only = clean_body.replace(".", "")
        try:
            val = Decimal(f"{sign}{clean_body}{exp}").normalize()
        except InvalidOperation:
            continue

        if scale in _SCALE_FACTORS:
            val = (val * _SCALE_FACTORS[scale]).normalize()

        is_precision_claim = bool(
            len(digits_only) >= min_digits_for_bare_int
            or has_decimal
            or exp
            or curr
            or scale
            or unit
            or prefix_mult
            or sign in ("+", "-")
        )
        mentions.append((val, raw_full, is_precision_claim))

    return mentions


def _extract_ratios(text: str) -> set[tuple[int, int]]:
    norm = _normalize_nfkc(text)
    out: set[tuple[int, int]] = set()
    for m in _RATIO_RE.finditer(norm):
        out.add((int(m.group(1)), int(m.group(3))))
    return out


def verify_verbatim_quotes_and_numbers(
    *,
    sources: list[str],
    tool_outputs: list[str],
    candidate_reply: str,
    tape: ExactSymbolTape | None = None,
    min_digits_for_strict_check: int = 4,
    bigint_only_mode: bool = False,
) -> dict[str, Any]:
    """`0B` Verbatim Quote & NFKC `Decimal` Grounding Gate on resolved raw strings.

    When `bigint_only_mode=True` (conversational / reasoning turns with no attached source document
    or strict domain ledger rule), only large `>= 8`-digit integers (`bigint`s prone to neural digit
    hallucination) require deterministic `0B` tool grounding — allowing direct answers for small
    everyday numbers, prime lists, percentages, and algebra/word-problem steps!
    """
    resolved_sources = [
        tape.resolve_text(s, strict=False) if tape is not None else s for s in sources
    ]
    resolved_tools = [
        tape.resolve_text(t, strict=False) if tape is not None else t for t in tool_outputs
    ]
    resolved_reply = (
        tape.resolve_text(candidate_reply, strict=False) if tape is not None else candidate_reply
    )
    # Strip URL targets, bare http(s) URLs, {{maps:...}} place tokens, and [[followups:...]] chips
    # before numeric/quote scanning so grounded URLs (containing years/IDs/coords) never trigger false Gate B errors!
    reply_for_scan = re.sub(r"\]\(\s*https?://[^)\s]+\s*\)", "]", resolved_reply)
    reply_for_scan = re.sub(r"https?://[^\s)\]>\"']+", " ", reply_for_scan)
    reply_for_scan = re.sub(r"\{\{maps:[^}]+\}\}", " ", reply_for_scan, flags=re.IGNORECASE)
    reply_for_scan = re.sub(r"\[\[followups?:[^\]]+\]\]", " ", reply_for_scan, flags=re.IGNORECASE)
    reply_for_scan = re.sub(r"\[(\d{1,2})\]", " ", reply_for_scan)

    corpus_raw = "\n".join([*resolved_sources, *resolved_tools])
    corpus_norm = " ".join(_normalize_nfkc(corpus_raw).split())

    eff_min_digits = 8 if bigint_only_mode else min_digits_for_strict_check
    allowed_values: set[Decimal] = {
        val
        for val, _raw, _req in _extract_numeric_mentions(
            corpus_raw, min_digits_for_bare_int=min_digits_for_strict_check
        )
    }
    allowed_ratios = _extract_ratios(corpus_raw)

    ungrounded_numbers: list[str] = []
    if bigint_only_mode:
        for m_big in re.finditer(
            r"(?<![A-Za-z0-9_])(\d{8,}|\d{1,3}(?:,\d{3}){2,})(?![A-Za-z0-9_])",
            _normalize_nfkc(reply_for_scan),
        ):
            b_val = Decimal(m_big.group(1).replace(",", "")).normalize()
            if b_val not in allowed_values:
                ungrounded_numbers.append(m_big.group(1))
    else:
        for val, raw_mention, requires_check in _extract_numeric_mentions(
            reply_for_scan, min_digits_for_bare_int=eff_min_digits
        ):
            if requires_check and val not in allowed_values:
                ungrounded_numbers.append(raw_mention)

        for num, den in _extract_ratios(reply_for_scan):
            if (num, den) not in allowed_ratios and Decimal(num) not in allowed_values:
                ungrounded_numbers.append(f"{num}:{den}")

    ungrounded_quotes: list[str] = []
    if not bigint_only_mode:
        norm_reply = _normalize_nfkc(reply_for_scan)
        corpus_norm_lc = corpus_norm.lower()
        for q_pat in _QUOTE_PAIR_PATTERNS:
            for raw_q in q_pat.findall(norm_reply):
                q_clean = " ".join(raw_q.split()).strip(".,;:!? ")
                if len(q_clean) < 12:
                    continue
                if q_clean not in corpus_norm and q_clean.lower() not in corpus_norm_lc:
                    ungrounded_quotes.append(raw_q.strip())

    ok = not ungrounded_numbers and not ungrounded_quotes
    return {
        "verified": ok,
        "ungrounded_numbers": ungrounded_numbers,
        "ungrounded_quotes": ungrounded_quotes,
    }
