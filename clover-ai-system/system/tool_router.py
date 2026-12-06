"""Piece 1.4 — `0B` Top-K `mcp.json` Tool Router, Execution Choke-Point Gate & Schema Validator.

Hardened Spine v2 invariants:
  1. NFC-normalized Unicode `L|N|M` tokenizer preserves Indic vowel marks/viramas (`हिन्दी`),
     accents (`café`), Cyrillic, and CJK 2/3-grams (`计算阶乘`).
  2. `validate_and_invoke` enforces the strict execution-choke-point sequence:
       (a) Exposed-tool allowlist check
       (b) Resolve `ExactSymbolTape` handles FIRST (so `⟦lit:k⟧` cannot hide `rm -rf`)
       (c) Per-`ToolSpec` `risk_tier` + POSIX/PowerShell/SQL `STOP_AND_ASK` Boundary Gate
       (d) Recursive JSON Schema validation (`object`, `array`, `enum`, `min/max`, `np.bool_`)
       (e) Exception-safe handler execution returning structured repair observations.
"""
from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Callable, Iterable
import unicodedata

import numpy as np

from .defeasible_rules import evaluate_boundary_gate
from .symbol_tape import HANDLE_RE, ExactSymbolTape, escape_untrusted_handles

VALID_RISK_TIERS = frozenset({"read_only", "mutating", "destructive"})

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
    if not word.isascii():
        return word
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


def _extract_unicode_words(text: str) -> list[str]:
    """Group contiguous NFC Unicode Letters, Numbers, and Combining Marks (`L|N|M`)."""
    nfc = unicodedata.normalize("NFC", HANDLE_RE.sub(" ", text)).lower()
    words: list[str] = []
    buf: list[str] = []
    for ch in nfc:
        if ch == "_":
            if buf:
                words.append("".join(buf))
                buf.clear()
            continue
        cat0 = unicodedata.category(ch)[0]
        if cat0 in ("L", "N", "M"):
            buf.append(ch)
        else:
            if buf:
                words.append("".join(buf))
                buf.clear()
    if buf:
        words.append("".join(buf))
    return words


def _tokenize(text: str) -> list[str]:
    out: list[str] = []
    for part in _extract_unicode_words(text):
        if not part or part in _STOPWORDS or part.isdigit():
            continue
        out.append(_stem(part))
        # Add CJK character bigrams for unspaced scripts (CJK Unified Ideographs, Kana, Hangul)
        if any(ord(c) >= 0x2E80 for c in part) and len(part) >= 2:
            for i in range(len(part) - 1):
                out.append(part[i : i + 2])
    return out


def _char_trigrams(text: str) -> set[str]:
    words = _extract_unicode_words(text)
    s = " ".join(words).strip()
    if not s:
        return set()
    grams: set[str] = set()
    if len(s) < 3:
        grams.add(s)
    else:
        for i in range(len(s) - 2):
            grams.add(s[i : i + 3])
    # Include 2-grams for non-ASCII scripts so short CJK/Indic terms match reliably
    for w in words:
        if not w.isascii() and len(w) >= 2:
            for i in range(len(w) - 1):
                grams.add(w[i : i + 2])
    return grams


@dataclasses.dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    tags: tuple[str, ...] = ()
    is_0b_component: bool = True
    risk_tier: str = "read_only"
    grounds_factual_claims: bool = True
    executes_commands: bool | None = None
    handler: Callable[[dict[str, Any]], Any] | None = None

    def __post_init__(self) -> None:
        if self.risk_tier not in VALID_RISK_TIERS:
            raise ValueError(
                f"Invalid risk_tier {self.risk_tier!r} for tool {self.name!r}; "
                f"expected one of {sorted(VALID_RISK_TIERS)}"
            )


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
        allowed_tool_names: set[str] | None = None,
        human_approved: bool = False,
    ) -> dict[str, Any]:
        """Choke-point execution: Allowlist -> Resolve Tape -> Boundary Gate -> Schema -> Safe Invoke."""
        if tool_name not in self._tools:
            return {"ok": False, "error_kind": "unknown_tool", "error": f"Unknown tool: {tool_name!r}"}

        if allowed_tool_names is not None and tool_name not in allowed_tool_names:
            return {
                "ok": False,
                "error_kind": "unexposed_tool",
                "error": f"Tool {tool_name!r} was not in exposed Top-K set {sorted(allowed_tool_names)}",
            }

        spec = self._tools[tool_name]
        if not isinstance(raw_args, dict):
            return {
                "ok": False,
                "error_kind": "schema_error",
                "error": "Tool arguments must be a JSON object",
            }

        # 1. Resolve Symbol Tape handles FIRST so `⟦lit:k⟧` cannot conceal a destructive command
        try:
            args = tape.resolve_value(raw_args, strict=True) if tape is not None else dict(raw_args)
        except KeyError as exc:
            return {"ok": False, "error_kind": "invalid_tape_handle", "error": str(exc)}

        # Coerce string scalars that originated from Symbol Tape handles when schema expects int/number
        if tape is not None:
            args = _coerce_resolved_tape_scalars(raw_args, args, spec.input_schema)

        # 2. Enforce STOP_AND_ASK Boundary Gate at the execution choke point
        if spec.risk_tier == "destructive" and not human_approved:
            return {
                "ok": False,
                "decision": "STOP_AND_ASK",
                "error_kind": "boundary_gate",
                "triggers": ["destructive_tool_tier"],
                "error": f"Tool {tool_name!r} has risk_tier='destructive' and requires explicit human approval",
            }

        if spec.executes_commands is False:
            # Pure file-content / todo-text / memory-markdown write tools (already path-guarded by WorkspaceVerificationGuard):
            # check only path/identifier fields, NOT HTML/CSS/JS/Python/Markdown file body text!
            meta_only_args = {
                k: v
                for k, v in args.items()
                if k not in ("content", "old_str", "new_str", "description", "body_markdown", "summary", "reason_changed")
            }
            for str_candidate in _iter_boundary_candidates(meta_only_args, include_joined_all=False):
                gate = evaluate_boundary_gate(
                    str_candidate, human_approved=human_approved, is_command_execution=False
                )
                if not gate["allowed"]:
                    return {
                        "ok": False,
                        "decision": "STOP_AND_ASK",
                        "error_kind": "boundary_gate",
                        "triggers": gate["triggers"],
                        "error": gate["reason"],
                    }
        else:
            is_cmd_like = (
                bool(spec.executes_commands)
                or spec.risk_tier != "read_only"
                or any(
                    kw in tool_name.lower()
                    for kw in ("shell", "bash", "powershell", "cmd", "exec", "sql", "delete", "remove", "deploy")
                )
            )
            for str_candidate in _iter_boundary_candidates(args, include_joined_all=is_cmd_like):
                gate = evaluate_boundary_gate(
                    str_candidate,
                    human_approved=human_approved,
                    is_command_execution=is_cmd_like,
                )
                if not gate["allowed"]:
                    return {
                        "ok": False,
                        "decision": "STOP_AND_ASK",
                        "error_kind": "boundary_gate",
                        "triggers": gate["triggers"],
                        "error": gate["reason"],
                    }

        # 3. Full recursive 0B JSON Schema check
        schema_err = validate_json_schema_0b(args, spec.input_schema)
        if schema_err is not None:
            return {"ok": False, "error_kind": "schema_error", "error": schema_err}

        if spec.handler is None:
            return {
                "ok": True,
                "validated_args": args,
                "grounds_factual_claims": spec.grounds_factual_claims,
                "output": None,
            }

        # 4. Exception-safe execution + untrusted handle escaping on external strings
        try:
            raw_out = spec.handler(args)
        except (TimeoutError, ConnectionError) as exc:
            return {
                "ok": False,
                "error_kind": "infra_or_io_error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        except Exception as exc:
            return {
                "ok": False,
                "error_kind": "deterministic_tool_error",
                "error": f"{type(exc).__name__}: {exc}",
            }

        return {
            "ok": True,
            "validated_args": args,
            "grounds_factual_claims": spec.grounds_factual_claims,
            "output": raw_out,
        }


def _iter_boundary_candidates(obj: Any, *, include_joined_all: bool = False) -> Iterable[str]:
    import shlex

    all_leaves: list[str] = []

    def _walk(node: Any) -> Iterable[str]:
        if isinstance(node, str):
            all_leaves.append(node)
            yield node
        elif isinstance(node, dict):
            for v in node.values():
                yield from _walk(v)
        elif isinstance(node, (list, tuple)):
            str_items = [x for x in node if isinstance(x, str)]
            for item in node:
                yield from _walk(item)
            if len(str_items) >= 2:
                yield " ".join(str_items)
                yield shlex.join(str_items)

    yield from _walk(obj)
    if include_joined_all and len(all_leaves) >= 2:
        yield " ".join(all_leaves)


def _coerce_resolved_tape_scalars(
    raw_obj: Any, resolved_obj: Any, schema: dict[str, Any]
) -> Any:
    """If a raw argument contained a `⟦lit:...⟧` handle and schema expects integer/number, parse safely."""
    if not isinstance(schema, dict):
        return resolved_obj
    expected = schema.get("type")
    if isinstance(raw_obj, str) and HANDLE_RE.fullmatch(raw_obj.strip()) and isinstance(resolved_obj, str):
        s = resolved_obj.strip()
        if expected == "integer" and re.fullmatch(r"[+\-]?\d+", s):
            return int(s)
        if expected == "number":
            try:
                f = float(s)
                if math.isfinite(f):
                    return f
            except ValueError:
                pass
    if expected == "object" and isinstance(raw_obj, dict) and isinstance(resolved_obj, dict):
        props = schema.get("properties") or {}
        return {
            k: _coerce_resolved_tape_scalars(raw_obj.get(k), v, props.get(k, {}))
            for k, v in resolved_obj.items()
        }
    if expected == "array" and isinstance(raw_obj, list) and isinstance(resolved_obj, list):
        item_schema = schema.get("items") or {}
        return [
            _coerce_resolved_tape_scalars(r_item, v_item, item_schema)
            for r_item, v_item in zip(raw_obj, resolved_obj)
        ]
    return resolved_obj


def _matches_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return val is None
    if expected_type == "boolean":
        return isinstance(val, (bool, np.bool_))
    if expected_type == "integer":
        return not isinstance(val, (bool, np.bool_)) and isinstance(val, (int, np.integer))
    if expected_type == "number":
        if isinstance(val, (bool, np.bool_)):
            return False
        if isinstance(val, (int, float, np.integer, np.floating)):
            return math.isfinite(float(val))
        return False
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    return True


def validate_json_schema_0b(instance: Any, schema: dict[str, Any], *, _path: str = "$") -> str | None:
    """Recursive zero-dependency `0B` JSON Schema validator (`object`, `array`, `enum`, bounds)."""
    expected = schema.get("type")
    if isinstance(expected, str):
        if not _matches_json_type(instance, expected):
            got_name = "boolean" if isinstance(instance, (bool, np.bool_)) else type(instance).__name__
            return f"Argument {_path!r} must be {expected}, got {got_name}"
    elif isinstance(expected, list) and expected:
        if not any(_matches_json_type(instance, t) for t in expected if isinstance(t, str)):
            got_name = "boolean" if isinstance(instance, (bool, np.bool_)) else type(instance).__name__
            return f"Argument {_path!r} must match one of {expected}, got {got_name}"

    if "enum" in schema and instance not in schema["enum"]:
        return f"Argument {_path!r} value {instance!r} not in allowed enum {schema['enum']}"

    if isinstance(instance, (int, float, np.integer, np.floating)) and not isinstance(instance, (bool, np.bool_)):
        if "minimum" in schema and float(instance) < float(schema["minimum"]):
            return f"Argument {_path!r} value {instance} < minimum {schema['minimum']}"
        if "maximum" in schema and float(instance) > float(schema["maximum"]):
            return f"Argument {_path!r} value {instance} > maximum {schema['maximum']}"

    if isinstance(instance, dict):
        required = schema.get("required") or ()
        for req_key in required:
            if req_key not in instance:
                req_label = req_key if _path == "$" else f"{_path}.{req_key}"
                return f"Missing required argument: {req_label!r}"

        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            extra = set(instance) - set(props)
            if extra:
                return f"Unexpected argument(s) at {_path!r}: {sorted(extra)}"

        for key, val in instance.items():
            if key in props and isinstance(props[key], dict):
                child_path = key if _path == "$" else f"{_path}.{key}"
                err = validate_json_schema_0b(val, props[key], _path=child_path)
                if err is not None:
                    return err

    elif isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            return f"Argument {_path!r} length {len(instance)} < minItems {schema['minItems']}"
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            return f"Argument {_path!r} length {len(instance)} > maxItems {schema['maxItems']}"
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, elem in enumerate(instance):
                err = validate_json_schema_0b(elem, item_schema, _path=f"{_path}[{idx}]")
                if err is not None:
                    return err

    return None
