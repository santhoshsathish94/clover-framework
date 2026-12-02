"""Piece 1.4 — `0B` Top-K `mcp.json` Tool Router & Deterministic JSON-Schema Validator."""
from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Callable, Iterable

from .symbol_tape import ExactSymbolTape

_WORD_RE = re.compile(r"[a-z0-9_]+")
_TAPE_HANDLE_STRIP_RE = re.compile(r"⟦(?:lit|box):\d+⟧")

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in",
    "into", "is", "it", "of", "on", "or", "please", "that", "the",
    "this", "to", "use", "using", "what", "when", "where", "with",
})

_KIND_HINTS: dict[str, str] = {
    "bigint": "bigint integer math exact number",
    "url": "url http network link fetch",
    "win_path": "file path directory disk",
    "unix_path": "file path directory disk",
    "uuid": "uuid identifier record",
    "hex": "hex hash digest bytes",
    "box": "box ui screen coordinate ocr",
}


def _stem(word: str) -> str:
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ly"):
        return word[:-2]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 4 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _tokenize(text: str) -> list[str]:
    cleaned = _TAPE_HANDLE_STRIP_RE.sub(" ", text)
    raw = _WORD_RE.findall(cleaned.lower())
    out: list[str] = []
    for w in raw:
        for part in w.split("_"):
            if part and part not in _STOPWORDS and not part.isdigit():
                out.append(_stem(part))
    return out


def _char_trigrams(text: str) -> set[str]:
    cleaned = _TAPE_HANDLE_STRIP_RE.sub(" ", text)
    s = re.sub(r"[^a-z0-9 ]+", " ", cleaned.lower())
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) < 3:
        return {s} if s else set()
    return {s[i : i + 3] for i in range(len(s) - 2)}


@dataclasses.dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    tags: tuple[str, ...] = ()
    is_0b_component: bool = True
    handler: Callable[[dict[str, Any]], Any] | None = None


class TopKToolRouter:
    """Deterministic `0B` Top-K `mcp.json` router + JSON Schema argument validator."""

    def __init__(self, tools: Iterable[ToolSpec] = ()) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._doc_tokens: dict[str, list[str]] = {}
        self._doc_trigrams: dict[str, set[str]] = {}
        self._df: dict[str, int] = {}
        for t in tools:
            self.register(t)

    @property
    def registered_names(self) -> tuple[str, ...]:
        return tuple(self._tools.keys())

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._df.clear()
        for name, spec in self._tools.items():
            props = " ".join((spec.input_schema.get("properties") or {}).keys())
            blob = f"{spec.name} {' '.join(spec.tags)} {spec.description} {props}"
            toks = _tokenize(blob)
            self._doc_tokens[name] = toks
            self._doc_trigrams[name] = _char_trigrams(blob)
            for uniq in set(toks):
                self._df[uniq] = self._df.get(uniq, 0) + 1

    def select_top_k(
        self,
        query: str,
        *,
        k: int = 5,
        tape: ExactSymbolTape | None = None,
    ) -> list[ToolSpec]:
        """Return up to `k` highest-scoring tools for `query` (`0B` BM25 + trigram + tape-kind hints)."""
        if not self._tools or k <= 0:
            return []

        hint_parts = [query]
        if tape is not None:
            for h_key, entry in tape.entries.items():
                if h_key in query and entry.kind in _KIND_HINTS:
                    hint_parts.append(_KIND_HINTS[entry.kind])
        enriched_query = " ".join(hint_parts)

        q_toks = _tokenize(enriched_query)
        q_tris = _char_trigrams(enriched_query)
        n_docs = len(self._tools)
        avgdl = max(1.0, sum(len(v) for v in self._doc_tokens.values()) / n_docs)
        k1 = 1.5
        b = 0.75

        scored: list[tuple[float, int, str]] = []
        for name, spec in self._tools.items():
            dtoks = self._doc_tokens[name]
            dl = len(dtoks)
            tf_map: dict[str, int] = {}
            for tok in dtoks:
                tf_map[tok] = tf_map.get(tok, 0) + 1

            bm25 = 0.0
            for qt in q_toks:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                bm25 += idf * ((tf * (k1 + 1.0)) / denom)

            dtris = self._doc_trigrams[name]
            tri_jaccard = (len(q_tris & dtris) / len(q_tris | dtris)) if (q_tris and dtris) else 0.0
            score = bm25 + 1.5 * tri_jaccard + (0.02 if spec.is_0b_component else 0.0)
            if score > 0.025:
                scored.append((score, 1 if spec.is_0b_component else 0, name))

        scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
        return [self._tools[name] for _, _, name in scored[:k]]

    def prompt_token_savings(self, selected: list[ToolSpec]) -> dict[str, int | float]:
        """Measure exact schema character/token savings from Top-K pruning vs full tool catalog."""
        def _approx_tokens(specs: Iterable[ToolSpec]) -> int:
            chars = sum(len(s.name) + len(s.description) + len(str(s.input_schema)) for s in specs)
            return max(0, (chars + 3) // 4)

        full_toks = _approx_tokens(self._tools.values())
        sel_toks = _approx_tokens(selected)
        saved = max(0, full_toks - sel_toks)
        return {
            "total_registered_tools": len(self._tools),
            "exposed_tools": len(selected),
            "full_schema_est_tokens": full_toks,
            "exposed_schema_est_tokens": sel_toks,
            "tokens_saved": saved,
            "reduction_ratio": round(saved / full_toks, 4) if full_toks else 0.0,
        }

    def validate_and_invoke(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        *,
        tape: ExactSymbolTape | None = None,
    ) -> dict[str, Any]:
        """Expand Exact Symbol Tape handles, validate against JSON Schema (`0B`), and invoke handler."""
        if tool_name not in self._tools:
            return {"ok": False, "error": f"Unknown tool: {tool_name!r}"}

        spec = self._tools[tool_name]
        args = tape.resolve_value(raw_args, strict=True) if tape is not None else dict(raw_args)
        if not isinstance(args, dict):
            return {"ok": False, "error": "Tool arguments must be a JSON object"}

        schema_err = validate_json_schema_0b(args, spec.input_schema)
        if schema_err is not None:
            return {"ok": False, "error": schema_err}

        if spec.handler is None:
            return {"ok": True, "validated_args": args, "output": None}

        return {"ok": True, "validated_args": args, "output": spec.handler(args)}


_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def validate_json_schema_0b(instance: dict[str, Any], schema: dict[str, Any]) -> str | None:
    """Minimal, zero-dependency `0B` JSON Schema validator for `mcp.json` tool calls."""
    required = schema.get("required") or ()
    for req_key in required:
        if req_key not in instance:
            return f"Missing required argument: {req_key!r}"

    props = schema.get("properties") or {}
    if schema.get("additionalProperties") is False:
        extra = set(instance) - set(props)
        if extra:
            return f"Unexpected argument(s): {sorted(extra)}"

    for key, val in instance.items():
        if key not in props:
            continue
        pspec = props[key]
        expected_type = pspec.get("type")
        if expected_type in _TYPE_MAP:
            if expected_type in ("integer", "number") and isinstance(val, bool):
                return f"Argument {key!r} must be {expected_type}, got boolean"
            if not isinstance(val, _TYPE_MAP[expected_type]):
                return f"Argument {key!r} must be {expected_type}, got {type(val).__name__}"
        if "enum" in pspec and val not in pspec["enum"]:
            return f"Argument {key!r} value {val!r} not in allowed enum {pspec['enum']}"

    return None
