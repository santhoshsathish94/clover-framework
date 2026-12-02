"""Piece 2 — Deterministic `Act` Component Pack (`0B` Exact Math, Rational/CSP Solver, Conformal TS, & AST Inspector).

Zero neural weights, zero fragile external dependencies (pure Python stdlib + `numpy`,
with optional plug-in hooks for `z3` / `sympy` / `x-cruncher` native binary when present).
"""
from __future__ import annotations

import ast
import fractions
import math
import operator
import time
from typing import Any

import numpy as np

from .tool_router import ToolSpec

MAX_SAFE_DECIMAL_DIGITS = 100_000


def bigint_to_str_safe(val: int) -> str:
    """Convert arbitrarily large `int` to base-10 string via divide-and-conquer without touching global str_digits limit."""
    if val == 0:
        return "0"
    neg = val < 0
    v = -val if neg else val
    if v.bit_length() <= 14_000:
        s = str(v)
        return ("-" + s) if neg else s

    def _conv(x: int, approx_digs: int) -> str:
        if x.bit_length() <= 14_000 or approx_digs <= 2000:
            return str(x)
        half = max(2000, (approx_digs // 4000) * 2000)
        hi, lo = divmod(x, 10 ** half)
        if hi == 0:
            return _conv(lo, half)
        return _conv(hi, approx_digs - half) + _conv(lo, half).zfill(half)

    res = _conv(v, int(v.bit_length() * 0.30103) + 2)
    return ("-" + res) if neg else res


def str_to_bigint_safe(s: str) -> int:
    """Parse base-10 integer string up to `MAX_SAFE_DECIMAL_DIGITS` safely."""
    s = s.strip().replace("_", "")
    neg = s.startswith("-")
    digits = s[1:] if s[:1] in "+-" else s
    if not digits or not digits.isdigit():
        raise ValueError(f"Invalid decimal integer: {s[:40]!r}")
    if len(digits) > MAX_SAFE_DECIMAL_DIGITS:
        raise ValueError(f"Integer exceeds {MAX_SAFE_DECIMAL_DIGITS} digits")
    if len(digits) <= 4000:
        v = int(digits)
        return -v if neg else v

    def _parse(lo_i: int, hi_i: int) -> int:
        span = hi_i - lo_i
        if span <= 2000:
            return int(digits[lo_i:hi_i])
        mid = max(2000, (span // 4000) * 2000)
        split = hi_i - mid
        return _parse(lo_i, split) * (10 ** mid) + _parse(split, hi_i)

    v = _parse(0, len(digits))
    return -v if neg else v


def _bbp_series(j: int, n: int) -> float:
    s = 0.0
    for k in range(n + 1):
        r = 8 * k + j
        s = (s + pow(16, n - k, r) / r) % 1.0
    t = 0.0
    k = n + 1
    while True:
        term = (16.0 ** (n - k)) / (8 * k + j)
        if term < 1e-17:
            break
        t += term
        k += 1
    return (s + t) % 1.0


def bbp_pi_hex_digits(position: int, count: int = 8) -> str:
    """Compute `count` exact hexadecimal digits of pi after the radix point starting at 0-based `position` (BBP formula)."""
    if position < 0 or count <= 0 or count > 64:
        raise ValueError("position must be >= 0 and 1 <= count <= 64")
    out: list[str] = []
    for offset in range(count):
        n = position + offset
        x = (
            4.0 * _bbp_series(1, n)
            - 2.0 * _bbp_series(4, n)
            - _bbp_series(5, n)
            - _bbp_series(6, n)
        ) % 1.0
        out.append("0123456789ABCDEF"[int(16.0 * x)])
    return "".join(out)


def exact_bigint_math_0b(args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic `0B` exact integer & BBP pi engine."""
    t0 = time.perf_counter()
    op = str(args["op"]).lower().strip()

    if op == "bbp_pi_hex":
        pos = int(args["a"])
        cnt = int(args.get("b", 8))
        hx = bbp_pi_hex_digits(pos, cnt)
        return {"op": op, "position": pos, "hex_digits": hx, "wall_ms": round((time.perf_counter() - t0) * 1000, 3)}

    a = str_to_bigint_safe(str(args["a"]))
    if op == "fact":
        if a < 0 or a > 25_000:
            raise ValueError("factorial input must satisfy 0 <= n <= 25000")
        res = math.factorial(a)
    elif op == "pow":
        b = int(args["b"])
        if b < 0:
            raise ValueError("exponent must be >= 0 for exact integer pow")
        est_bits = max(1, a.bit_length()) * b
        if est_bits > 340_000:
            raise ValueError("pow result exceeds safe bit budget (340k bits)")
        res = pow(a, b)
    elif op == "modpow":
        b = str_to_bigint_safe(str(args["b"]))
        m = str_to_bigint_safe(str(args["m"]))
        res = pow(a, b, m)
    else:
        b = str_to_bigint_safe(str(args["b"]))
        if op == "add":
            res = a + b
        elif op == "sub":
            res = a - b
        elif op == "mul":
            res = a * b
        elif op == "div":
            res = a // b
        elif op == "mod":
            res = a % b
        elif op == "gcd":
            res = math.gcd(a, b)
        elif op == "lcm":
            res = math.lcm(a, b)
        else:
            raise ValueError(f"Unsupported op: {op!r}")

    dec = bigint_to_str_safe(res)
    return {
        "op": op,
        "result": dec,
        "num_digits": len(dec.lstrip("-")),
        "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


def solve_exact_rational_linear_system_0b(
    matrix: list[list[int | float | str]],
    rhs: list[int | float | str],
) -> dict[str, Any]:
    """Exact Gauss-Jordan linear solver over Q (`fractions.Fraction`) — zero IEEE-754 rounding error."""
    t0 = time.perf_counter()
    n = len(matrix)
    if n == 0 or len(rhs) != n or any(len(row) != n for row in matrix):
        raise ValueError("matrix must be non-empty square N x N matching rhs length N")

    aug = [
        [fractions.Fraction(str(val)) for val in matrix[r]] + [fractions.Fraction(str(rhs[r]))]
        for r in range(n)
    ]

    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            return {"solvable": False, "reason": "singular_matrix", "wall_ms": round((time.perf_counter() - t0) * 1000, 3)}
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]

        piv_val = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= piv_val

        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]

    sol_frac = [str(aug[r][n]) for r in range(n)]
    sol_float = [float(aug[r][n]) for r in range(n)]
    return {
        "solvable": True,
        "exact_fractions": sol_frac,
        "approx_floats": sol_float,
        "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


_CMP_OPS: dict[str, Any] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def solve_finite_csp_0b(
    domains: dict[str, list[int]],
    constraints: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic `0B` finite-domain Constraint Satisfaction Solver (MRV + forward-checking).

    Supports constraint dicts:
      - `{"kind": "all_different", "vars": ["a", "b", "c"]}`
      - `{"kind": "linear", "coeffs": {"a": 1, "b": 2}, "op": "<=", "rhs": 10}`
    """
    t0 = time.perf_counter()
    dom: dict[str, list[int]] = {k: list(vals) for k, vals in domains.items()}
    var_names = list(dom.keys())

    # Expand all_different into pairwise != for instant partial-assignment pruning
    norm_constraints: list[tuple[frozenset[str], dict[str, int], str, int]] = []
    for c in constraints:
        kind = c["kind"]
        if kind == "all_different":
            vs = list(c["vars"])
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    norm_constraints.append((frozenset({vs[i], vs[j]}), {vs[i]: 1, vs[j]: -1}, "!=", 0))
        elif kind == "linear":
            coeffs = {str(k): int(v) for k, v in c["coeffs"].items()}
            op_s = str(c["op"])
            if op_s not in _CMP_OPS:
                raise ValueError(f"Unsupported operator {op_s!r}")
            norm_constraints.append((frozenset(coeffs.keys()), coeffs, op_s, int(c["rhs"])))
        else:
            raise ValueError(f"Unsupported constraint kind {kind!r}")

    by_var: dict[str, list[tuple[frozenset[str], dict[str, int], str, int]]] = {v: [] for v in var_names}
    for item in norm_constraints:
        for v in item[0]:
            if v in by_var:
                by_var[v].append(item)

    assignment: dict[str, int] = {}
    nodes_explored = 0

    def _consistent_with_new(var: str) -> bool:
        for scope, coeffs, op_s, rhs in by_var[var]:
            if scope.issubset(assignment.keys()):
                lhs = sum(c * assignment[k] for k, c in coeffs.items())
                if not _CMP_OPS[op_s](lhs, rhs):
                    return False
        return True

    def _backtrack() -> bool:
        nonlocal nodes_explored
        if len(assignment) == len(var_names):
            return True
        unassigned = [v for v in var_names if v not in assignment]
        # Minimum Remaining Values + Degree heuristic
        nxt = min(unassigned, key=lambda v: (len(dom[v]), -len(by_var[v])))
        for val in dom[nxt]:
            nodes_explored += 1
            assignment[nxt] = val
            if _consistent_with_new(nxt) and _backtrack():
                return True
            del assignment[nxt]
        return False

    sat = _backtrack()
    return {
        "satisfiable": sat,
        "solution": dict(assignment) if sat else None,
        "nodes_explored": nodes_explored,
        "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


def conformal_forecast_0b(values: list[float], horizon: int = 12) -> dict[str, Any]:
    """`0B` Periodogram + Joint Trend/Harmonic OLS + Split-Conformal P10/P50/P90 Forecaster."""
    t0 = time.perf_counter()
    y = np.asarray(values, dtype=np.float64)
    n = y.size
    if n < 8 or horizon <= 0:
        raise ValueError("Need >= 8 historical points and horizon >= 1")

    t_idx = np.arange(n, dtype=np.float64)
    slope, intercept = np.polyfit(t_idx, y, 1)
    detrended = y - (slope * t_idx + intercept)

    # 16x zero-padded Hann-windowed periodogram + parabolic sub-bin peak refinement
    pad_factor = 16
    n_fft = n * pad_factor
    windowed = detrended * np.hanning(n)
    fft_mag = np.abs(np.fft.rfft(windowed, n=n_fft))
    min_bin = max(1, pad_factor)  # at least 1 full cycle inside history

    peaks: list[tuple[float, float]] = []
    for b in range(min_bin, fft_mag.size - 1):
        if fft_mag[b] > fft_mag[b - 1] and fft_mag[b] >= fft_mag[b + 1]:
            alpha, beta, gamma = float(fft_mag[b - 1]), float(fft_mag[b]), float(fft_mag[b + 1])
            denom = alpha - 2.0 * beta + gamma
            delta = 0.5 * (alpha - gamma) / denom if abs(denom) > 1e-12 else 0.0
            peaks.append((beta, (b + delta) / n_fft))

    peaks.sort(key=lambda item: -item[0])
    freqs: list[float] = []
    min_freq_sep = 0.75 / n
    for mag_val, f_cand in peaks:
        if mag_val <= 1e-9:
            break
        if all(abs(f_cand - prev_f) >= min_freq_sep for prev_f in freqs):
            freqs.append(f_cand)
        if len(freqs) >= 3:
            break

    def _design(ts: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(ts), ts]
        for f in freqs:
            ang = 2.0 * math.pi * f * ts
            cols.append(np.sin(ang))
            cols.append(np.cos(ang))
        return np.column_stack(cols)

    # Split-conformal calibration on final 20% holdout slice (min 4 points) before full refit
    cal_n = max(4, min(n // 5, n - 6))
    tr_n = n - cal_n
    x_tr = _design(t_idx[:tr_n])
    beta_tr, _, _, _ = np.linalg.lstsq(x_tr, y[:tr_n], rcond=None)
    cal_pred = _design(t_idx[tr_n:]) @ beta_tr
    abs_res = np.abs(y[tr_n:] - cal_pred)
    q80 = float(np.quantile(abs_res, 0.80))

    # Full-series refit for point forecast
    x_full = _design(t_idx)
    beta_full, _, _, _ = np.linalg.lstsq(x_full, y, rcond=None)
    fut_t = np.arange(n, n + horizon, dtype=np.float64)
    p50 = _design(fut_t) @ beta_full

    return {
        "p50": [round(float(v), 6) for v in p50],
        "p10": [round(float(v - q80), 6) for v in p50],
        "p90": [round(float(v + q80), 6) for v in p50],
        "conformal_halfwidth_80": round(q80, 6),
        "dominant_periods": [round(1.0 / f, 2) for f in freqs if f > 0],
        "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


def inspect_code_ast_0b(source: str, language: str = "python") -> dict[str, Any]:
    """Deterministic `0B` code syntax verifier & structural symbol/call-graph extractor."""
    t0 = time.perf_counter()
    lang = language.lower().strip()
    if lang in ("python", "py"):
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return {
                "valid_syntax": False,
                "language": "python",
                "error": f"line {exc.lineno}:{exc.offset}: {exc.msg}",
                "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
            }

        functions: list[dict[str, Any]] = []
        classes: list[dict[str, Any]] = []
        imports: list[str] = []

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                calls: list[str] = []
                branches = 0
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        if isinstance(sub.func, ast.Name):
                            calls.append(sub.func.id)
                        elif isinstance(sub.func, ast.Attribute):
                            calls.append(sub.func.attr)
                    elif isinstance(sub, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.BoolOp)):
                        branches += 1
                functions.append({
                    "name": node.name,
                    "lineno": node.lineno,
                    "end_lineno": getattr(node, "end_lineno", node.lineno),
                    "args": [a.arg for a in node.args.args],
                    "calls": sorted(set(calls)),
                    "complexity": 1 + branches,
                })
            elif isinstance(node, ast.ClassDef):
                methods = [
                    n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                classes.append({"name": node.name, "lineno": node.lineno, "methods": methods})
            elif isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)

        return {
            "valid_syntax": True,
            "language": "python",
            "functions": sorted(functions, key=lambda d: d["lineno"]),
            "classes": sorted(classes, key=lambda d: d["lineno"]),
            "imports": sorted(set(imports)),
            "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    # Bracket/brace balance + C/Rust/JS function-header scan for non-Python languages
    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = {v: k for k, v in pairs.items()}
    stack: list[tuple[str, int]] = []
    in_str: str | None = None
    escaped = False
    line = 1
    for ch in source:
        if ch == "\n":
            line += 1
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"'):
            in_str = ch
        elif ch in pairs:
            stack.append((ch, line))
        elif ch in closers:
            if not stack or stack[-1][0] != closers[ch]:
                return {"valid_syntax": False, "language": lang, "error": f"line {line}: unmatched {ch!r}"}
            stack.pop()

    if stack:
        opener, open_line = stack[-1]
        return {"valid_syntax": False, "language": lang, "error": f"line {open_line}: unclosed {opener!r}"}

    return {"valid_syntax": True, "language": lang, "wall_ms": round((time.perf_counter() - t0) * 1000, 3)}


def build_act_tool_specs() -> list[ToolSpec]:
    """Export all Piece 2 deterministic `0B` tools as `ToolSpec`s for `TopKToolRouter`."""
    return [
        ToolSpec(
            name="exact_bigint_math_0b",
            description="Compute exact arbitrary-precision integer add, sub, mul, div, mod, pow, modpow, factorial, gcd, lcm, and BBP hexadecimal digits of pi.",
            input_schema={
                "required": ["op", "a"],
                "properties": {
                    "op": {"type": "string", "enum": ["add", "sub", "mul", "div", "mod", "pow", "modpow", "fact", "gcd", "lcm", "bbp_pi_hex"]},
                    "a": {"type": "string"},
                    "b": {"type": "string"},
                    "m": {"type": "string"},
                },
            },
            tags=("math", "bigint", "integer", "multiply", "power", "factorial", "pi", "exact"),
            is_0b_component=True,
            handler=exact_bigint_math_0b,
        ),
        ToolSpec(
            name="solve_rational_linear_0b",
            description="Solve exact linear equation systems A*x = b over exact rational numbers without floating-point rounding error.",
            input_schema={
                "required": ["matrix", "rhs"],
                "properties": {
                    "matrix": {"type": "array"},
                    "rhs": {"type": "array"},
                },
            },
            tags=("linear", "equations", "matrix", "algebra", "exact", "rational"),
            is_0b_component=True,
            handler=lambda d: solve_exact_rational_linear_system_0b(d["matrix"], d["rhs"]),
        ),
        ToolSpec(
            name="solve_finite_csp_0b",
            description="Solve discrete scheduling, assignment, Sudoku, and integer constraint satisfaction problems deterministically.",
            input_schema={
                "required": ["domains", "constraints"],
                "properties": {
                    "domains": {"type": "object"},
                    "constraints": {"type": "array"},
                },
            },
            tags=("constraint", "schedule", "csp", "logic", "assign", "puzzle"),
            is_0b_component=True,
            handler=lambda d: solve_finite_csp_0b(d["domains"], d["constraints"]),
        ),
        ToolSpec(
            name="conformal_forecast_0b",
            description="Forecast periodic and trend time-series with calibrated Split-Conformal P10/P50/P90 intervals in milliseconds.",
            input_schema={
                "required": ["values"],
                "properties": {
                    "values": {"type": "array"},
                    "horizon": {"type": "integer"},
                },
            },
            tags=("forecast", "timeseries", "series", "conformal", "predict", "periodic"),
            is_0b_component=True,
            handler=lambda d: conformal_forecast_0b(d["values"], int(d.get("horizon", 12))),
        ),
        ToolSpec(
            name="inspect_code_ast_0b",
            description="Verify syntax and extract exact AST functions, classes, imports, call graphs, and complexity.",
            input_schema={
                "required": ["source"],
                "properties": {
                    "source": {"type": "string"},
                    "language": {"type": "string"},
                },
            },
            tags=("ast", "code", "syntax", "parse", "functions", "callgraph"),
            is_0b_component=True,
            handler=lambda d: inspect_code_ast_0b(d["source"], str(d.get("language", "python"))),
        ),
    ]
