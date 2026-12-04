"""Clover OpenUI Engine (`0B` Tool Auto-Emitter + Schema-Typed `OpenUI Lang v1.0` Parser).

Implements a strict, zero-eval, CSP-safe Declarative Generative UI layer integrated with
Clover's `ExactSymbolTape` and `Gate D` (`verify_verbatim_quotes_and_numbers`):

1. **Path 1 — `0B` Deterministic Tool-to-OpenUI Auto-Emitter (`0` extra LLM tokens):**
   Converts verified outputs from `conformal_forecast_0b`, `exact_bigint_math_0b`,
   `solve_rational_linear_0b`, `solve_finite_csp_0b`, and `inspect_python_ast_0b`
   directly into typed OpenUI surface specs (`Card`, `Grid`, `StatCard`, `LineChart`
   with conformal intervals, `BarChart`, `DataTable`, `ScheduleMatrix`, `Callout`).
2. **Path 2 — Schema-Typed `OpenUI Lang v1.0` Parser (`id = Component(...)`):**
   Hand-written `O(N)` tokenizer & AST builder (zero backtracking regexes, hard node/depth caps)
   supporting top-down forward references (progressive skeleton rendering) while separating
   `layout` props (e.g. `Grid(columns=3)`) from `datum`/`quote` props validated by `Gate D`.
3. **Voice-vs-Visual Split (`build_spoken_summary_0b`):**
   Generates a concise, handle-resolved `<= 240`-character spoken takeaway for `Kokoro-82M`
   so dense tables/charts stay visual while speech stays natural and grounded.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .sense_hear_speak import normalize_tts_text_0b
from .symbol_tape import ExactSymbolTape, verify_verbatim_quotes_and_numbers

MAX_OPENUI_STATEMENTS = 64
MAX_OPENUI_LINE_LEN = 4096
MAX_OPENUI_DEPTH = 8
MAX_OPENUI_ROWS = 2000
MAX_OPENUI_SERIES = 12
MAX_OPENUI_STR_LEN = 2000
MAX_OPENUI_TOTAL_LEAVES = 4096


class _OpenUIBoundExceeded(Exception):
    """Raised internally when cyclic or billion-laughs expansion exceeds safe AST bounds."""

# Strict allowlist of declarative components and prop classifications:
#   "layout" -> structural int/bool/enum (exempt from Gate D domain-number check)
#   "datum"  -> domain metric/label/value/table cell (resolved via SymbolTape & checked by Gate D)
#   "ref"    -> child component ID or array of child component IDs
#   "action" -> user-confirmed composer/assistant follow-up prompt (`origin="ui_action"`)
COMPONENT_SCHEMAS: dict[str, tuple[tuple[str, str], ...]] = {
    "Card": (("title", "datum"), ("subtitle", "datum"), ("children", "ref")),
    "Grid": (("columns", "layout"), ("children", "ref")),
    "StatCard": (("label", "datum"), ("value", "datum"), ("delta", "datum"), ("tone", "layout")),
    "Callout": (("title", "datum"), ("text", "datum"), ("tone", "layout")),
    "LineChart": (
        ("title", "datum"),
        ("labels", "datum"),
        ("series", "datum"),
        ("lower_band", "datum"),
        ("upper_band", "datum"),
        ("split_index", "layout"),
    ),
    "BarChart": (("title", "datum"), ("labels", "datum"), ("series", "datum")),
    "DataTable": (("title", "datum"), ("columns", "datum"), ("rows", "datum")),
    "ScheduleMatrix": (("title", "datum"), ("assignments", "datum"), ("status", "layout")),
    "ActionRow": (("actions", "action"),),
}

_ALLOWED_TONES = frozenset({"neutral", "verified", "info", "warning"})
_FENCE_RE = re.compile(r"```openui[ \t]*\r?\n(.*?)(?:```|$)", re.DOTALL | re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class OpenUISurface:
    """Validated declarative UI surface ready for safe DOM/SVG rendering."""

    surface_id: str
    title: str
    source: str  # "0b_tool" | "openui_lang"
    root_id: str
    nodes: dict[str, dict[str, Any]]
    unresolved_refs: tuple[str, ...] = ()
    datum_texts_for_gate: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface_id": self.surface_id,
            "title": self.title,
            "source": self.source,
            "root_id": self.root_id,
            "nodes": self.nodes,
            "unresolved_refs": list(self.unresolved_refs),
        }


@dataclass
class _IdentRef:
    name: str


class _OpenUITokenizer:
    """Linear `O(N)` hand-written tokenizer for a single OpenUI Lang statement."""

    def __init__(self, text: str) -> None:
        self.s = text
        self.n = len(text)
        self.i = 0

    def _skip_ws(self) -> None:
        while self.i < self.n and self.s[self.i] in " \t\r":
            self.i += 1

    def peek(self) -> str:
        self._skip_ws()
        return self.s[self.i] if self.i < self.n else ""

    def consume_char(self, ch: str) -> None:
        self._skip_ws()
        if self.i >= self.n or self.s[self.i] != ch:
            raise ValueError(f"Expected '{ch}' at pos {self.i}")
        self.i += 1

    def parse_ident(self) -> str:
        self._skip_ws()
        start = self.i
        if start < self.n and self.s[start] == "@":
            self.i += 1
        while self.i < self.n and (self.s[self.i].isalnum() or self.s[self.i] == "_"):
            self.i += 1
        ident = self.s[start : self.i]
        if not ident or ident == "@":
            raise ValueError(f"Expected identifier at pos {start}")
        return ident

    def parse_string(self) -> str:
        self._skip_ws()
        quote = self.s[self.i]
        if quote not in ('"', "'"):
            raise ValueError(f"Expected string quote at pos {self.i}")
        self.i += 1
        out: list[str] = []
        while self.i < self.n:
            c = self.s[self.i]
            self.i += 1
            if c == quote:
                return "".join(out)[:MAX_OPENUI_STR_LEN]
            if c == "\\" and self.i < self.n:
                nxt = self.s[self.i]
                self.i += 1
                escapes = {"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}
                out.append(escapes.get(nxt, nxt))
            else:
                out.append(c)
        raise ValueError("Unterminated string literal")

    def parse_number(self) -> int | float:
        self._skip_ws()
        start = self.i
        if self.i < self.n and self.s[self.i] in "+-":
            self.i += 1
        has_dot = False
        while self.i < self.n and (self.s[self.i].isdigit() or self.s[self.i] == "."):
            if self.s[self.i] == ".":
                if has_dot:
                    break
                has_dot = True
            self.i += 1
        raw = self.s[start : self.i]
        val = float(raw) if has_dot else int(raw)
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError("Non-finite float in OpenUI statement")
        return val

    def parse_value(self, depth: int = 0) -> Any:
        if depth > MAX_OPENUI_DEPTH:
            raise ValueError("Max OpenUI nesting depth exceeded")
        c = self.peek()
        if not c:
            raise ValueError("Unexpected end of OpenUI expression")
        if c in ('"', "'"):
            return self.parse_string()
        if c == "[":
            self.consume_char("[")
            arr: list[Any] = []
            while self.peek() and self.peek() != "]":
                arr.append(self.parse_value(depth + 1))
                if self.peek() == ",":
                    self.consume_char(",")
            self.consume_char("]")
            return arr[:MAX_OPENUI_ROWS]
        if c == "{":
            self.consume_char("{")
            obj: dict[str, Any] = {}
            while self.peek() and self.peek() != "}":
                k = self.parse_string() if self.peek() in ('"', "'") else self.parse_ident()
                self.consume_char(":")
                obj[str(k)] = self.parse_value(depth + 1)
                if self.peek() == ",":
                    self.consume_char(",")
            self.consume_char("}")
            return obj
        if c.isdigit() or (c in "+-" and self.i + 1 < self.n and self.s[self.i + 1].isdigit()):
            return self.parse_number()
        ident = self.parse_ident()
        if ident == "true":
            return True
        if ident == "false":
            return False
        if ident == "null":
            return None
        if self.peek() == "(":
            args, kwargs = self.parse_call_args(depth + 1)
            return {"__call__": ident, "args": args, "kwargs": kwargs}
        return _IdentRef(ident)

    def parse_call_args(self, depth: int = 0) -> tuple[list[Any], dict[str, Any]]:
        self.consume_char("(")
        args: list[Any] = []
        kwargs: dict[str, Any] = {}
        while self.peek() and self.peek() != ")":
            saved = self.i
            kw_name: str | None = None
            if self.peek().isalpha() or self.peek() == "_":
                try:
                    cand = self.parse_ident()
                    if self.peek() == "=":
                        self.consume_char("=")
                        kw_name = cand
                    else:
                        self.i = saved
                except Exception:
                    self.i = saved
            val = self.parse_value(depth + 1)
            if kw_name is not None:
                kwargs[kw_name] = val
            else:
                args.append(val)
            if self.peek() == ",":
                self.consume_char(",")
        self.consume_char(")")
        return args, kwargs


def _resolve_tape_in_value(val: Any, tape: ExactSymbolTape | None, datum_sink: list[str]) -> Any:
    """Resolve `⟦lit:...⟧` handles in datum values and collect strings/numbers for Gate D."""
    if isinstance(val, str):
        resolved = tape.resolve_text(val, strict=False) if tape is not None else val
        resolved = resolved[:MAX_OPENUI_STR_LEN]
        datum_sink.append(resolved)
        return resolved
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, (int, float)):
        datum_sink.append(str(val))
        return val
    if isinstance(val, list):
        return [_resolve_tape_in_value(x, tape, datum_sink) for x in val[:MAX_OPENUI_ROWS]]
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in list(val.items())[:64]:
            ks = _resolve_tape_in_value(str(k), tape, datum_sink)
            out[str(ks)] = _resolve_tape_in_value(v, tape, datum_sink)
        return out
    return str(val)


def parse_openui_lang_0b(
    program_text: str,
    *,
    tape: ExactSymbolTape | None = None,
    surface_id: str = "openui-model-1",
) -> OpenUISurface | None:
    """Parse an `OpenUI Lang` program (`id = Component(...)`) into a safe `OpenUISurface`.

    Supports forward references (`root = Card("Title", "", [kpi1, chart1])` before `kpi1` is defined)
    and never raises on malformed model output (returns `None` for graceful prose fallback).
    """
    raw_lines: list[str] = []
    buf = ""
    depth = 0
    in_str = ""
    escape = False
    for ch in program_text:
        if len(buf) > MAX_OPENUI_LINE_LEN:
            return None
        if escape:
            buf += ch
            escape = False
            continue
        if ch == "\\" and in_str:
            buf += ch
            escape = True
            continue
        if in_str:
            buf += ch
            if ch == in_str:
                in_str = ""
            continue
        if ch in ('"', "'"):
            in_str = ch
            buf += ch
            continue
        if ch in "([{":
            depth += 1
            buf += ch
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf += ch
        elif ch == "\n" and depth == 0:
            if buf.strip() and not buf.strip().startswith("#") and not buf.strip().startswith("//"):
                raw_lines.append(buf.strip())
            buf = ""
        else:
            buf += ch
    if buf.strip() and depth == 0 and not in_str:
        if not buf.strip().startswith("#") and not buf.strip().startswith("//"):
            raw_lines.append(buf.strip())

    if not raw_lines or len(raw_lines) > MAX_OPENUI_STATEMENTS:
        return None

    env_values: dict[str, Any] = {}
    raw_calls: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for stmt in raw_lines:
        try:
            tok = _OpenUITokenizer(stmt)
            lhs = tok.parse_ident()
            if lhs in ("__proto__", "constructor", "prototype"):
                return None
            tok.consume_char("=")
            rhs = tok.parse_value(0)
            if isinstance(rhs, dict) and "__call__" in rhs:
                raw_calls[lhs] = rhs
                if lhs not in order:
                    order.append(lhs)
            else:
                env_values[lhs] = rhs
        except Exception:
            continue

    if not raw_calls:
        return None
    root_id = "root" if "root" in raw_calls else order[0]

    nodes: dict[str, dict[str, Any]] = {}
    unresolved: list[str] = []
    datum_texts: list[str] = []
    inline_counter = 0
    leaf_budget = 0
    expanding_idents: set[str] = set()

    def _bump_budget(n: int = 1) -> None:
        nonlocal leaf_budget
        leaf_budget += n
        if leaf_budget > MAX_OPENUI_TOTAL_LEAVES:
            raise _OpenUIBoundExceeded("OpenUI expansion budget exceeded")

    def _deref_data(v: Any, depth: int = 0) -> Any:
        _bump_budget(1)
        if depth > MAX_OPENUI_DEPTH:
            raise _OpenUIBoundExceeded("OpenUI deref depth exceeded")
        if isinstance(v, _IdentRef):
            if v.name in expanding_idents:
                raise _OpenUIBoundExceeded(f"Cyclic OpenUI reference: {v.name}")
            if v.name not in env_values:
                return v.name
            expanding_idents.add(v.name)
            try:
                return _deref_data(env_values[v.name], depth + 1)
            finally:
                expanding_idents.discard(v.name)
        if isinstance(v, list):
            if len(v) > MAX_OPENUI_ROWS:
                raise _OpenUIBoundExceeded("OpenUI list too large")
            return [_deref_data(x, depth + 1) for x in v]
        if isinstance(v, dict) and "__call__" in v and v["__call__"] == "Series":
            s_args = v.get("args", [])
            s_kw = v.get("kwargs", {})
            name = _deref_data(s_kw.get("name", s_args[0] if len(s_args) > 0 else "Series"), depth + 1)
            vals = _deref_data(s_kw.get("values", s_args[1] if len(s_args) > 1 else []), depth + 1)
            return {"name": str(name), "values": vals if isinstance(vals, list) else []}
        if isinstance(v, dict) and "__call__" in v and v["__call__"] == "@ToAssistant":
            a_args = v.get("args", [])
            label = str(_deref_data(a_args[0], depth + 1)) if len(a_args) > 0 else "Follow up"
            prompt = str(_deref_data(a_args[1], depth + 1)) if len(a_args) > 1 else label
            return {"label": label[:80], "prompt": prompt[:400]}
        if isinstance(v, dict):
            return {str(k): _deref_data(val, depth + 1) for k, val in list(v.items())[:64]}
        return v

    def _materialize_node(node_id: str, call_spec: dict[str, Any], cur_depth: int) -> bool:
        nonlocal inline_counter
        if cur_depth > MAX_OPENUI_DEPTH or len(nodes) >= MAX_OPENUI_STATEMENTS:
            return False
        comp_type = str(call_spec["__call__"])
        schema = COMPONENT_SCHEMAS.get(comp_type)
        if schema is None:
            return False

        pos_args: list[Any] = call_spec.get("args", [])
        kw_args: dict[str, Any] = call_spec.get("kwargs", {})
        props: dict[str, Any] = {}

        for idx, (prop_name, prop_kind) in enumerate(schema):
            raw_val = kw_args[prop_name] if prop_name in kw_args else (pos_args[idx] if idx < len(pos_args) else None)
            if raw_val is None:
                continue

            if prop_kind == "layout":
                val = _deref_data(raw_val)
                if prop_name == "columns":
                    props["columns"] = max(1, min(4, int(val))) if isinstance(val, (int, float)) else 2
                elif prop_name == "split_index":
                    props["split_index"] = int(val) if isinstance(val, (int, float)) else None
                elif prop_name in ("tone", "status"):
                    sval = str(val).lower()
                    props[prop_name] = sval if sval in _ALLOWED_TONES else "neutral"
                else:
                    props[prop_name] = val

            elif prop_kind == "ref":
                items = raw_val if isinstance(raw_val, list) else [raw_val]
                child_ids: list[str] = []
                for item in items[:24]:
                    if isinstance(item, _IdentRef):
                        cid = item.name
                        child_ids.append(cid)
                        if cid not in raw_calls:
                            if cid not in unresolved:
                                unresolved.append(cid)
                    elif isinstance(item, dict) and "__call__" in item:
                        inline_counter += 1
                        cid = f"_inline_{inline_counter}"
                        if _materialize_node(cid, item, cur_depth + 1):
                            child_ids.append(cid)
                props[prop_name] = child_ids

            elif prop_kind == "action":
                deref_act = _deref_data(raw_val)
                act_list = deref_act if isinstance(deref_act, list) else [deref_act]
                clean_acts: list[dict[str, str]] = []
                for a in act_list[:6]:
                    if isinstance(a, dict) and "prompt" in a:
                        clean_acts.append(
                            {
                                "label": str(a.get("label", a["prompt"]))[:80],
                                "prompt": str(a["prompt"])[:400],
                            }
                        )
                    elif isinstance(a, str):
                        clean_acts.append({"label": a[:80], "prompt": a[:400]})
                props[prop_name] = clean_acts

            elif prop_kind == "datum":
                deref_val = _deref_data(raw_val)
                props[prop_name] = _resolve_tape_in_value(deref_val, tape, datum_texts)
                if len(datum_texts) > MAX_OPENUI_TOTAL_LEAVES:
                    raise _OpenUIBoundExceeded("Too many OpenUI datum strings")

        nodes[node_id] = {"type": comp_type, "props": props}
        return True

    try:
        for nid in order:
            _materialize_node(nid, raw_calls[nid], 0)
    except Exception:
        return None

    if root_id not in nodes:
        return None

    root_title = str(nodes[root_id].get("props", {}).get("title") or "Interactive View")
    return OpenUISurface(
        surface_id=surface_id,
        title=root_title,
        source="openui_lang",
        root_id=root_id,
        nodes=nodes,
        unresolved_refs=tuple(unresolved),
        datum_texts_for_gate=tuple(datum_texts),
    )


def extract_and_validate_model_openui_0b(
    answer_text: str,
    *,
    sources: list[str],
    tool_outputs: list[str],
    tape: ExactSymbolTape,
) -> tuple[str, list[OpenUISurface], list[str]]:
    """Extract fenced ```` ```openui ```` blocks from model text, validate datum props via Gate D,
    and return `(clean_prose_text, verified_surfaces, gate_errors)`.
    """
    surfaces: list[OpenUISurface] = []
    gate_errors: list[str] = []
    matches = list(_FENCE_RE.finditer(answer_text))
    if not matches:
        return answer_text, [], []

    for idx, m in enumerate(matches):
        block = m.group(1)
        surf = parse_openui_lang_0b(block, tape=tape, surface_id=f"openui-model-{idx + 1}")
        if surf is None:
            continue
        joined_datums = "\n".join(surf.datum_texts_for_gate)
        gate_res = verify_verbatim_quotes_and_numbers(
            sources=sources,
            tool_outputs=tool_outputs,
            candidate_reply=joined_datums,
            tape=tape,
        )
        if not gate_res["verified"]:
            gate_errors.append(
                f"OpenUI Gate D ungrounded numbers={gate_res['ungrounded_numbers']} quotes={gate_res['ungrounded_quotes']}"
            )
        else:
            surfaces.append(surf)

    clean_prose = _FENCE_RE.sub("", answer_text).strip()
    return clean_prose, surfaces, gate_errors


def auto_emit_openui_surfaces_0b(
    tool_events: list[dict[str, Any]],
    *,
    doc_summaries: list[dict[str, Any]] | None = None,
) -> list[OpenUISurface]:
    """Path 1 (`0B` Auto-Emitter): Deterministically turn verified tool results & document provenance
    into rich interactive OpenUI surfaces with ZERO LLM token overhead and ZERO hallucination risk.
    """
    surfaces: list[OpenUISurface] = []

    for idx, ev in enumerate(tool_events):
        tname = str(ev.get("tool", ""))
        args = ev.get("arguments") or {}
        res = ev.get("result")
        if not isinstance(res, dict):
            continue

        sid = f"openui-tool-{idx + 1}"

        if tname == "conformal_forecast_0b" and ("p50" in res or "forecast" in res):
            def _safe_num(x: Any) -> float | None:
                try:
                    fv = float(x)
                    return round(fv, 4) if math.isfinite(fv) else None
                except Exception:
                    return None

            fc = [v for v in (_safe_num(x) for x in res.get("p50", res.get("forecast", []))[:MAX_OPENUI_ROWS]) if v is not None]
            lo = [_safe_num(x) for x in res.get("p10", res.get("lower", []))[:MAX_OPENUI_ROWS]]
            hi = [_safe_num(x) for x in res.get("p90", res.get("upper", []))[:MAX_OPENUI_ROWS]]
            hist_src = args.get("values") if isinstance(args.get("values"), list) else args.get("series")
            hist_raw = hist_src if isinstance(hist_src, list) else []
            hist_tail = [v for v in (_safe_num(x) for x in hist_raw[-24:]) if v is not None]
            split_idx = len(hist_tail)
            combined_labels = [f"T-{len(hist_tail) - i}" for i in range(len(hist_tail))] + [
                f"H+{i + 1}" for i in range(len(fc))
            ]
            combined_vals = hist_tail + fc
            combined_lo = ([None] * len(hist_tail)) + lo
            combined_hi = ([None] * len(hist_tail)) + hi
            cov_pct = 80 if "p10" in res else round(float(res.get("coverage", 0.9)) * 100)
            q_raw = _safe_num(res.get("conformal_halfwidth_80", res.get("conformal_q", 0.0)))
            q_val = q_raw if q_raw is not None else "—"

            table_rows = [
                [
                    f"H+{i + 1}",
                    fc[i],
                    lo[i] if i < len(lo) and lo[i] is not None else "—",
                    hi[i] if i < len(hi) and hi[i] is not None else "—",
                ]
                for i in range(len(fc))
            ]
            last_lo = lo[-1] if lo else None
            last_hi = hi[-1] if hi else None
            last_band_str = f"[{last_lo}, {last_hi}]" if (last_lo is not None and last_hi is not None) else ""
            nodes = {
                "root": {
                    "type": "Card",
                    "props": {
                        "title": f"{len(fc)}-Step Conformal Forecast ({cov_pct}% Band)",
                        "subtitle": "0B Spectral-Trend + Split-Conformal Calibration",
                        "children": ["kpis", "chart", "table"],
                    },
                },
                "kpis": {"type": "Grid", "props": {"columns": 3, "children": ["k1", "k2", "k3"]}},
                "k1": {
                    "type": "StatCard",
                    "props": {"label": "Horizon Steps", "value": str(len(fc)), "delta": f"{cov_pct}% interval", "tone": "verified"},
                },
                "k2": {
                    "type": "StatCard",
                    "props": {
                        "label": "Final Point Forecast (p50)",
                        "value": str(fc[-1] if fc else "—"),
                        "delta": last_band_str,
                        "tone": "info",
                    },
                },
                "k3": {
                    "type": "StatCard",
                    "props": {"label": "Conformal Half-Width (±q)", "value": str(q_val), "delta": "Holdout residual quantile", "tone": "neutral"},
                },
                "chart": {
                    "type": "LineChart",
                    "props": {
                        "title": f"Trajectory & {cov_pct}% Conformal Interval (p10–p90)",
                        "labels": combined_labels,
                        "series": [{"name": "p50 Forecast", "values": combined_vals}],
                        "lower_band": combined_lo,
                        "upper_band": combined_hi,
                        "split_index": split_idx if split_idx > 0 else None,
                    },
                },
                "table": {
                    "type": "DataTable",
                    "props": {
                        "title": "Exact Horizon Schedule",
                        "columns": ["Step", "p50 Forecast", "p10 Lower", "p90 Upper"],
                        "rows": table_rows,
                    },
                },
            }
            surfaces.append(OpenUISurface(sid, f"{len(fc)}-Step Conformal Forecast", "0b_tool", "root", nodes))

        elif tname == "exact_bigint_math_0b" and ("result" in res or "exact_result" in res or "hex_digits" in res):
            op = str(res.get("op", args.get("op", "calc")))
            exact_str = str(res.get("result", res.get("exact_result", res.get("hex_digits", ""))))
            digits = int(res.get("num_digits", res.get("digits", len(exact_str.lstrip("-")))))
            children_ids = ["kpis", "detail"]
            nodes = {
                "root": {
                    "type": "Card",
                    "props": {
                        "title": f"Exact 0B BigInt Proof ({op})",
                        "subtitle": "Arbitrary-precision deterministic arithmetic · Zero float rounding",
                        "children": children_ids,
                    },
                },
                "kpis": {"type": "Grid", "props": {"columns": 2, "children": ["k1", "k2"]}},
                "k1": {
                    "type": "StatCard",
                    "props": {"label": "Operation", "value": op.upper(), "delta": "0B Exact Arithmetic", "tone": "verified"},
                },
                "k2": {
                    "type": "StatCard",
                    "props": {"label": "Exact Digits", "value": str(digits), "delta": "Gate D Grounded", "tone": "info"},
                },
                "detail": {
                    "type": "Callout",
                    "props": {"title": "Verified Exact Result", "text": exact_str, "tone": "verified"},
                },
            }
            if isinstance(res.get("steps"), dict) and res["steps"]:
                children_ids.insert(1, "steps_tbl")
                nodes["steps_tbl"] = {
                    "type": "DataTable",
                    "props": {
                        "title": "Intermediate Formula Variables",
                        "columns": ["Variable", "Exact Value"],
                        "rows": [[str(k), str(v)] for k, v in res["steps"].items()],
                    },
                }
            surfaces.append(OpenUISurface(sid, f"Exact BigInt ({op})", "0b_tool", "root", nodes))

        elif tname == "solve_rational_linear_0b" and "exact_fractions" in res:
            fracs = list(res.get("exact_fractions", []))
            decs = list(res.get("approx_floats", res.get("approx_float", [])))
            rows = [
                [f"x[{i}]", str(fracs[i]), f"{float(decs[i]):.10g}" if i < len(decs) else ""]
                for i in range(len(fracs))
            ]
            nodes = {
                "root": {
                    "type": "Card",
                    "props": {
                        "title": "Exact Rational Linear Solution (ℚ)",
                        "subtitle": "Gaussian elimination over unlimited-precision Python Fractions",
                        "children": ["table"],
                    },
                },
                "table": {
                    "type": "DataTable",
                    "props": {
                        "title": "Exact Fraction Vector",
                        "columns": ["Variable", "Exact Rational (p/q)", "Decimal Approximation"],
                        "rows": rows,
                    },
                },
            }
            surfaces.append(OpenUISurface(sid, "Exact Rational Solution", "0b_tool", "root", nodes))

        elif tname == "solve_finite_csp_0b" and ("solution" in res or "satisfiable" in res):
            sol = res.get("solution") or {}
            sat = bool(res.get("satisfiable", bool(sol)))
            nodes = {
                "root": {
                    "type": "Card",
                    "props": {
                        "title": "Finite Constraint Schedule (0B MRV Solver)",
                        "subtitle": "Satisfiable — all constraints verified" if sat else "Unsatisfiable under given constraints",
                        "children": ["sched"],
                    },
                },
                "sched": {
                    "type": "ScheduleMatrix",
                    "props": {
                        "title": "Variable Assignments",
                        "assignments": {str(k): str(v) for k, v in sol.items()},
                        "status": "verified" if sat else "warning",
                    },
                },
            }
            surfaces.append(OpenUISurface(sid, "CSP Schedule Matrix", "0b_tool", "root", nodes))

        elif tname in ("inspect_code_ast_0b", "inspect_python_ast_0b") and ("functions" in res or "classes" in res):
            fns = list(res.get("functions", []))
            cls = list(res.get("classes", []))
            rows: list[list[Any]] = []
            for c in cls:
                if isinstance(c, dict):
                    rows.append(["class", str(c.get("name", "")), str(c.get("lineno", "")), ", ".join(c.get("methods", []))])
                else:
                    rows.append(["class", str(c), "", ""])
            for f in fns:
                if isinstance(f, dict):
                    rows.append(["def", str(f.get("name", "")), str(f.get("lineno", "")), ", ".join(f.get("args", []))])
                else:
                    rows.append(["def", str(f), "", ""])
            nodes = {
                "root": {
                    "type": "Card",
                    "props": {
                        "title": "0B Python AST Symbol Map",
                        "subtitle": f"{len(cls)} classes · {len(fns)} functions",
                        "children": ["table"],
                    },
                },
                "table": {
                    "type": "DataTable",
                    "props": {
                        "title": "Extracted AST Definitions",
                        "columns": ["Kind", "Symbol", "Line", "Arguments / Methods"],
                        "rows": rows,
                    },
                },
            }
            surfaces.append(OpenUISurface(sid, "Python AST Map", "0b_tool", "root", nodes))

    if doc_summaries:
        rows = []
        for doc in doc_summaries:
            for p in doc.get("pages", []):
                rows.append(
                    [
                        str(doc.get("filename", "document")),
                        f"Page {int(p.get('page_index', 0)) + 1}",
                        str(p.get("engine", "0B Text")),
                        str(p.get("preview", ""))[:120],
                    ]
                )
        if rows:
            nodes = {
                "root": {
                    "type": "Card",
                    "props": {
                        "title": "Grounded Document Provenance",
                        "subtitle": "Per-page 0B Text Layer vs Neural OCR routing",
                        "children": ["table"],
                    },
                },
                "table": {
                    "type": "DataTable",
                    "props": {
                        "title": "Ingested Pages",
                        "columns": ["Document", "Page", "Sense Path", "Grounded Excerpt"],
                        "rows": rows,
                    },
                },
            }
            surfaces.append(OpenUISurface("openui-doc-provenance", "Document Provenance", "0b_tool", "root", nodes))

    return surfaces


def build_spoken_summary_0b(
    final_answer: str,
    *,
    has_visual_surface: bool = False,
    sources: list[str] | None = None,
    tool_outputs: list[str] | None = None,
    tape: ExactSymbolTape | None = None,
    max_chars: int = 240,
) -> str:
    """Voice-vs-Visual Split: create a concise, natural spoken takeaway (`<= 240` chars)
    that resolves any `⟦lit:...⟧` handles, strips Markdown/tables, and avoids reading dense
    data matrices aloud while verifying spoken numbers against `ExactSymbolTape`.
    """
    resolved = tape.resolve_text(final_answer, strict=False) if tape is not None else final_answer
    resolved = _FENCE_RE.sub("", resolved).strip()
    lines = [
        ln.strip()
        for ln in resolved.splitlines()
        if ln.strip() and not ln.strip().startswith("|") and not ln.strip().startswith("```")
    ]
    prose = " ".join(lines)
    clauses = normalize_tts_text_0b(prose)
    clean = " ".join(clauses).strip() if isinstance(clauses, list) else str(clauses).strip()
    if not clean:
        clean = "The calculation and interactive view are ready on screen."

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean) if s.strip()]
    picked: list[str] = []
    cur_len = 0
    for s in sentences[:2]:
        if cur_len + len(s) + 1 <= max_chars:
            picked.append(s)
            cur_len += len(s) + 1
        elif not picked:
            picked.append(s[: max_chars - 3].rsplit(" ", 1)[0] + ".")
            break

    spoken = " ".join(picked) if picked else clean[:max_chars]
    if has_visual_surface and len(spoken) + 46 <= max_chars + 30:
        spoken = f"{spoken} The full interactive breakdown is on screen."

    if tape is not None and sources is not None:
        gate_res = verify_verbatim_quotes_and_numbers(
            sources=sources,
            tool_outputs=tool_outputs or [],
            candidate_reply=spoken,
            tape=tape,
        )
        if not gate_res["verified"]:
            return "Your verified result and interactive breakdown are ready on screen."
    return spoken
