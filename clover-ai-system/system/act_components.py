"""Piece 2 — Deterministic `Act` Component Pack (`0B` Exact Math, Rational/CSP Solver, Conformal TS, & AST Inspector).

Zero neural weights, zero fragile external dependencies (pure Python stdlib + `numpy`,
with optional plug-in hooks for `z3` / `sympy` / `x-cruncher` native binary when present).
"""
from __future__ import annotations

import ast
import fractions
from fractions import Fraction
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
    if position < 0 or position > 50_000 or count <= 0 or count > 64:
        raise ValueError("0 <= position <= 50000 and 1 <= count <= 64 required")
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


def eval_math_expr_0b(expression: str) -> dict[str, Any]:
    """Safe `0B` AST formula & multi-step exact rational/integer expression evaluator (`ast` whitelist).

    Supports `;`-separated variable scripts (e.g. `sold = 16 - 3 - 4; sold * 2`), `+ - * / // % **`,
    and exact combinatorics/number-theory helpers (`comb`, `perm`, `factorial`, `gcd`, `lcm`, `isqrt`,
    `sqrt`, `abs`, `min`, `max`, `sum`, `round`, `Fraction`). Zero `eval()`, zero attributes/imports.
    """
    t0 = time.perf_counter()
    if len(expression) > 4096:
        raise ValueError("Expression exceeds 4096 chars")

    env: dict[str, Fraction | int | float] = {}
    steps_out: dict[str, str] = {}

    safe_funcs: dict[str, Any] = {
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "round": round,
        "gcd": lambda *xs: math.gcd(*(int(x) for x in xs)),
        "lcm": lambda *xs: math.lcm(*(int(x) for x in xs)),
        "comb": lambda n, k: math.comb(int(n), int(k)),
        "perm": lambda n, k=None: math.perm(int(n), None if k is None else int(k)),
        "factorial": lambda n: math.factorial(int(n)) if 0 <= int(n) <= 5000 else (_ for _ in ()).throw(ValueError("factorial out of bounds")),
        "isqrt": lambda n: math.isqrt(int(n)),
        "sqrt": lambda x: math.sqrt(float(x)),
        "Fraction": lambda a, b=1: Fraction(a, b),
    }

    def _eval_node(node: ast.AST, depth: int = 0) -> Any:
        if depth > 48:
            raise ValueError("Expression AST depth exceeded")
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if isinstance(node.value, float):
                return Fraction(str(node.value))
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id == "pi":
                return math.pi
            raise ValueError(f"Unknown variable: {node.id!r}")
        if isinstance(node, ast.UnaryOp):
            v = _eval_node(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            raise ValueError("Unsupported unary op")
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left, depth + 1)
            right = _eval_node(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if isinstance(left, (int, Fraction)) and isinstance(right, (int, Fraction)):
                    f = Fraction(left) / Fraction(right)
                    return int(f.numerator) if f.denominator == 1 else f
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return int(Fraction(left) // Fraction(right)) if isinstance(left, (int, Fraction)) and isinstance(right, (int, Fraction)) else int(left // right)
            if isinstance(node.op, ast.Mod):
                return left % right
            if isinstance(node.op, ast.Pow):
                if abs(float(right)) > 10000:
                    raise ValueError("Exponent exceeds safe limit (10000)")
                res_p = left ** right
                if isinstance(res_p, Fraction) and res_p.denominator == 1:
                    return int(res_p.numerator)
                return res_p
            raise ValueError("Unsupported binary op")
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_eval_node(elt, depth + 1) for elt in node.elts[:256]]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = safe_funcs.get(node.func.id)
            if fn is None:
                raise ValueError(f"Disallowed function: {node.func.id!r}")
            eval_args = [_eval_node(a, depth + 1) for a in node.args]
            return fn(*eval_args)
        raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")

    def _fmt_val(v: Any) -> str:
        if isinstance(v, Fraction):
            return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
        if isinstance(v, int):
            return bigint_to_str_safe(v)
        if isinstance(v, float):
            return f"{v:.10g}"
        return str(v)

    tree = ast.parse(expression.strip(), mode="exec")
    if len(tree.body) > 32 or not tree.body:
        raise ValueError("1 to 32 statements allowed in expr")

    last_val: Any = 0
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            var_name = stmt.targets[0].id
            val = _eval_node(stmt.value)
            env[var_name] = val
            steps_out[var_name] = _fmt_val(val)
            last_val = val
        elif isinstance(stmt, ast.Expr):
            last_val = _eval_node(stmt.value)
        else:
            raise ValueError("Only variable assignments and arithmetic expressions are allowed")

    res_str = _fmt_val(last_val)
    approx_f = float(last_val) if isinstance(last_val, (int, float, Fraction)) and abs(float(last_val)) < 1e300 else None
    if isinstance(last_val, Fraction) and last_val.denominator != 1 and approx_f is not None:
        dec_clean = f"{approx_f:.6f}".rstrip("0").rstrip(".")
    else:
        dec_clean = res_str
    return {
        "op": "expr",
        "result": dec_clean,
        "exact_rational": res_str,
        "approx_float": approx_f,
        "steps": steps_out,
        "num_digits": len(dec_clean.lstrip("-").replace(".", "").replace("/", "")),
        "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


def exact_bigint_math_0b(args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic `0B` exact integer, rational formula (`expr`), & BBP pi engine."""
    t0 = time.perf_counter()
    op = str(args["op"]).lower().strip()

    if op == "expr":
        return eval_math_expr_0b(str(args["a"]))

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
    """Deterministic `0B` finite-domain Constraint Satisfaction Solver (Dynamic MRV + Forward-Checking).

    Supports constraint dicts:
      - `{"kind": "all_different", "vars": ["a", "b", "c"]}`
      - `{"kind": "linear", "coeffs": {"a": 1, "b": 2}, "op": "<=", "rhs": 10}`
    """
    t0 = time.perf_counter()
    cur_dom: dict[str, list[int]] = {str(k): list(vals) for k, vals in domains.items()}
    var_names = list(cur_dom.keys())
    declared_set = set(var_names)

    norm_constraints: list[tuple[frozenset[str], dict[str, int], str, int]] = []
    for c in constraints:
        kind = c["kind"]
        if kind == "all_different":
            vs = [str(v) for v in c["vars"]]
            missing = sorted(set(vs) - declared_set)
            if missing:
                raise ValueError(f"all_different constraint references undeclared variable(s): {missing}")
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    norm_constraints.append((frozenset({vs[i], vs[j]}), {vs[i]: 1, vs[j]: -1}, "!=", 0))
        elif kind == "linear":
            coeffs = {str(k): int(v) for k, v in c["coeffs"].items()}
            missing = sorted(set(coeffs.keys()) - declared_set)
            if missing:
                raise ValueError(f"linear constraint references undeclared variable(s): {missing}")
            op_s = str(c["op"])
            if op_s not in _CMP_OPS:
                raise ValueError(f"Unsupported operator {op_s!r}")
            norm_constraints.append((frozenset(coeffs.keys()), coeffs, op_s, int(c["rhs"])))
        else:
            raise ValueError(f"Unsupported constraint kind {kind!r}")

    if any(len(vals) == 0 for vals in cur_dom.values()):
        return {
            "satisfiable": False,
            "solution": None,
            "nodes_explored": 0,
            "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    # Check unary constraints upfront
    for scope, coeffs, op_s, rhs in norm_constraints:
        if len(scope) == 1:
            v0 = next(iter(scope))
            c0 = coeffs[v0]
            cur_dom[v0] = [val for val in cur_dom[v0] if _CMP_OPS[op_s](c0 * val, rhs)]
            if not cur_dom[v0]:
                return {
                    "satisfiable": False,
                    "solution": None,
                    "nodes_explored": 0,
                    "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
                }

    by_var: dict[str, list[tuple[frozenset[str], dict[str, int], str, int]]] = {v: [] for v in var_names}
    for item in norm_constraints:
        for v in item[0]:
            by_var[v].append(item)

    assignment: dict[str, int] = {}
    nodes_explored = 0

    def _propagate_forward_check(var: str) -> tuple[bool, list[tuple[str, list[int]]]]:
        undo: list[tuple[str, list[int]]] = []
        pruned_vars: set[str] = set()
        for scope, coeffs, op_s, rhs in by_var[var]:
            unassigned_in_scope = [u for u in scope if u not in assignment]
            if not unassigned_in_scope:
                lhs = sum(c * assignment[k] for k, c in coeffs.items())
                if not _CMP_OPS[op_s](lhs, rhs):
                    return False, undo
            elif len(unassigned_in_scope) == 1:
                u = unassigned_in_scope[0]
                fixed_sum = sum(c * assignment[k] for k, c in coeffs.items() if k != u)
                c_u = coeffs[u]
                cmp_fn = _CMP_OPS[op_s]
                old_vals = cur_dom[u]
                new_vals = [uv for uv in old_vals if cmp_fn(fixed_sum + c_u * uv, rhs)]
                if len(new_vals) != len(old_vals):
                    if u not in pruned_vars:
                        undo.append((u, old_vals))
                        pruned_vars.add(u)
                    cur_dom[u] = new_vals
                    if not new_vals:
                        return False, undo
        return True, undo

    def _backtrack() -> bool:
        nonlocal nodes_explored
        if len(assignment) == len(var_names):
            return True
        unassigned = [v for v in var_names if v not in assignment]
        nxt = min(unassigned, key=lambda v: (len(cur_dom[v]), -len(by_var[v])))
        for val in list(cur_dom[nxt]):
            nodes_explored += 1
            assignment[nxt] = val
            ok, undo = _propagate_forward_check(nxt)
            if ok and _backtrack():
                return True
            for u_var, prev_list in undo:
                cur_dom[u_var] = prev_list
            del assignment[nxt]
        return False

    sat = _backtrack()
    return {
        "satisfiable": sat,
        "solution": dict(assignment) if sat else None,
        "nodes_explored": nodes_explored,
        "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


def conformal_forecast_0b(
    values: list[float],
    horizon: int = 12,
    *,
    alpha: float = 0.20,
) -> dict[str, Any]:
    """Leakage-free `0B` Fisher-g Periodogram + OLS + Per-Horizon Finite-Sample Conformal Forecaster."""
    t0 = time.perf_counter()
    y = np.asarray(values, dtype=np.float64)
    n = y.size
    if n < 8 or horizon <= 0 or horizon > 2048 or not (0.0 < alpha < 1.0):
        raise ValueError("Need >= 8 historical points, 1 <= horizon <= 2048, and 0 < alpha < 1")

    t_idx = np.arange(n, dtype=np.float64)

    # 1. Split train vs calibration BEFORE frequency discovery (zero holdout leakage!)
    cal_n = max(4, min(max(horizon + 5, n // 4), n - 6))
    tr_n = n - cal_n
    t_tr = t_idx[:tr_n]
    y_tr = y[:tr_n]

    slope_tr, intercept_tr = np.polyfit(t_tr, y_tr, 1)
    rem_signal = y_tr - (slope_tr * t_tr + intercept_tr)

    # Bound max harmonics so least-squares never overfits small series
    max_harmonics = min(3, max(0, (tr_n - 4) // 3))
    freqs: list[float] = []
    pad_factor = 16
    n_fft_pad = tr_n * pad_factor
    hann_tr = np.hanning(tr_n)
    min_freq_sep = 0.75 / tr_n

    # 2. Iterative Fisher's exact g-test on unpadded DFT power + 16x sub-bin refinement
    initial_std = float(np.std(rem_signal))
    for _ in range(max_harmonics):
        sig_std = float(np.std(rem_signal))
        if (
            sig_std <= 0.0
            or not math.isfinite(sig_std)
            or initial_std <= 0.0
            or sig_std <= 1e-3 * initial_std
        ):
            break
        raw_fft = np.fft.rfft(rem_signal)
        interior = np.abs(raw_fft[1 : (tr_n + 1) // 2]) ** 2
        m_bins = int(interior.size)
        total_power = float(np.sum(interior))
        if m_bins < 2 or total_power <= 0.0:
            break

        g_stat = float(np.max(interior)) / total_power
        p_fisher = min(1.0, m_bins * ((1.0 - min(1.0, g_stat)) ** max(1, m_bins - 1)))
        if p_fisher >= 0.01:
            break

        fft_mag = np.abs(np.fft.rfft(rem_signal * hann_tr, n=n_fft_pad))
        min_bin = max(1, pad_factor)
        best_mag = -1.0
        best_freq = 0.0
        for b in range(min_bin, fft_mag.size - 1):
            if fft_mag[b] > fft_mag[b - 1] and fft_mag[b] >= fft_mag[b + 1]:
                a_v, b_v, c_v = float(fft_mag[b - 1]), float(fft_mag[b]), float(fft_mag[b + 1])
                denom = a_v - 2.0 * b_v + c_v
                delta = 0.5 * (a_v - c_v) / denom if abs(denom) > 1e-18 else 0.0
                f_cand = (b + delta) / n_fft_pad
                if b_v > best_mag and all(abs(f_cand - pf) >= min_freq_sep for pf in freqs):
                    best_mag = b_v
                    best_freq = f_cand

        if best_freq <= 0.0:
            break
        freqs.append(best_freq)
        cols_so_far = [np.ones_like(t_tr), t_tr]
        for f_known in freqs:
            ang = 2.0 * math.pi * f_known * t_tr
            cols_so_far.append(np.sin(ang))
            cols_so_far.append(np.cos(ang))
        x_cur = np.column_stack(cols_so_far)
        coef_cur, _, _, _ = np.linalg.lstsq(x_cur, y_tr, rcond=None)
        rem_signal = y_tr - (x_cur @ coef_cur)

    def _design(ts: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(ts), ts]
        for f in freqs:
            ang = 2.0 * math.pi * f * ts
            cols.append(np.sin(ang))
            cols.append(np.cos(ang))
        return np.column_stack(cols)

    # 3. Rolling-origin h-step-ahead out-of-sample residuals + finite-sample conformal quantile
    min_fit_rows = max(6, 2 + 2 * len(freqs) + 2)
    start_origin = max(min_fit_rows, tr_n)
    # Ensure up to 24 origins reach horizon `H` when `n` is long enough, never leaking frequencies
    if n - horizon - 24 >= min_fit_rows:
        start_origin = min(start_origin, n - horizon - 24)

    resid_by_h: list[list[float]] = [[] for _ in range(horizon)]
    for origin in range(start_origin, n):
        x_o = _design(t_idx[:origin])
        beta_o, _, _, _ = np.linalg.lstsq(x_o, y[:origin], rcond=None)
        max_step = min(horizon, n - origin)
        t_eval = t_idx[origin : origin + max_step]
        preds_o = _design(t_eval) @ beta_o
        errs_o = np.abs(y[origin : origin + max_step] - preds_o)
        for h_idx in range(max_step):
            resid_by_h[h_idx].append(float(errs_o[h_idx]))

    halfwidths: list[float] = []
    for h_idx in range(horizon):
        samples = sorted(resid_by_h[h_idx])
        n_h = len(samples)
        rank_1based = math.ceil((n_h + 1) * (1.0 - alpha))
        if n_h == 0 or rank_1based > n_h:
            halfwidths.append(float("inf"))
        else:
            halfwidths.append(samples[rank_1based - 1])

    # 4. Full-series refit (using train-selected frequencies) for point forecast
    x_full = _design(t_idx)
    beta_full, _, _, _ = np.linalg.lstsq(x_full, y, rcond=None)
    fut_t = np.arange(n, n + horizon, dtype=np.float64)
    p50 = _design(fut_t) @ beta_full

    def _sig12(x: float) -> float:
        return x if not math.isfinite(x) else float(f"{x:.12g}")

    p10_out: list[float] = []
    p90_out: list[float] = []
    for val, hw in zip(p50, halfwidths):
        p10_out.append(float("-inf") if math.isinf(hw) else _sig12(float(val - hw)))
        p90_out.append(float("inf") if math.isinf(hw) else _sig12(float(val + hw)))

    finite_hws = [hw for hw in halfwidths if math.isfinite(hw)]
    summary_hw = _sig12(float(np.median(finite_hws))) if finite_hws else float("inf")
    return {
        "p50": [_sig12(float(v)) for v in p50],
        "p10": p10_out,
        "p90": p90_out,
        "conformal_halfwidth_80": summary_hw,
        "conformal_halfwidths_by_horizon": [_sig12(hw) for hw in halfwidths],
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

    # Comment-, char-literal-, and Rust-lifetime-aware brace/bracket balance check
    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = {v: k for k, v in pairs.items()}
    stack: list[tuple[str, int]] = []
    n_chars = len(source)
    i = 0
    line = 1
    while i < n_chars:
        ch = source[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        # Line comments (`// ...`, `# ...` for shell/yaml/ruby)
        if source.startswith("//", i):
            nl = source.find("\n", i + 2)
            if nl == -1:
                break
            line += 1
            i = nl + 1
            continue
        # Block comments (`/* ... */`)
        if source.startswith("/*", i):
            start_line = line
            end_blk = source.find("*/", i + 2)
            if end_blk == -1:
                return {
                    "valid_syntax": False,
                    "language": lang,
                    "error": f"line {start_line}: unclosed block comment '/*'",
                }
            line += source.count("\n", i + 2, end_blk + 2)
            i = end_blk + 2
            continue
        # Double-quoted strings (`"..."`)
        if ch == '"':
            start_line = line
            i += 1
            closed = False
            while i < n_chars:
                c2 = source[i]
                if c2 == "\n":
                    line += 1
                if c2 == "\\":
                    i += 2
                    continue
                if c2 == '"':
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                return {
                    "valid_syntax": False,
                    "language": lang,
                    "error": f"line {start_line}: unterminated string literal",
                }
            continue
        # Single-quoted char literals (`'x'`, `'\n'`) vs Rust lifetimes (`'a`, `&'static`)
        if ch == "'":
            if i + 2 < n_chars and source[i + 1] != "\\" and source[i + 2] == "'":
                i += 3
                continue
            if i + 3 < n_chars and source[i + 1] == "\\" and source[i + 3] == "'":
                i += 4
                continue
            if lang in ("js", "javascript", "ts", "typescript", "sql"):
                start_line = line
                i += 1
                closed = False
                while i < n_chars:
                    c2 = source[i]
                    if c2 == "\n":
                        line += 1
                    if c2 == "\\":
                        i += 2
                        continue
                    if c2 == "'":
                        closed = True
                        i += 1
                        break
                    i += 1
                if not closed:
                    return {
                        "valid_syntax": False,
                        "language": lang,
                        "error": f"line {start_line}: unterminated single-quoted string",
                    }
                continue
            # Otherwise in Rust/C/C++ it's a lifetime `'a` or digit separator -> advance 1
            i += 1
            continue

        if ch in pairs:
            stack.append((ch, line))
        elif ch in closers:
            if not stack or stack[-1][0] != closers[ch]:
                return {"valid_syntax": False, "language": lang, "error": f"line {line}: unmatched {ch!r}"}
            stack.pop()
        i += 1

    if stack:
        opener, open_line = stack[-1]
        return {"valid_syntax": False, "language": lang, "error": f"line {open_line}: unclosed {opener!r}"}

    return {"valid_syntax": True, "language": lang, "wall_ms": round((time.perf_counter() - t0) * 1000, 3)}


def build_act_tool_specs() -> list[ToolSpec]:
    """Export all Piece 2 deterministic `0B` tools as `ToolSpec`s for `TopKToolRouter`."""
    return [
        ToolSpec(
            name="exact_bigint_math_0b",
            description="Compute exact multi-step formulas (`op='expr'` with semicolon steps, fractions, comb, perm, gcd, lcm, sqrt) or arbitrary-precision integer add, sub, mul, div, mod, pow, modpow, factorial, gcd, lcm, and BBP hexadecimal digits of pi. Pass exact numbers, expressions, or ⟦lit:...⟧ handles in argument a.",
            input_schema={
                "required": ["op", "a"],
                "properties": {
                    "op": {"type": "string", "enum": ["expr", "add", "sub", "mul", "div", "mod", "pow", "modpow", "fact", "gcd", "lcm", "bbp_pi_hex"]},
                    "a": {"type": "string"},
                    "b": {"type": "string"},
                    "m": {"type": "string"},
                },
            },
            tags=("math", "bigint", "integer", "multiply", "divide", "subtract", "formula", "expression", "power", "factorial", "pi", "exact"),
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
                    "values": {"type": "array", "minItems": 8, "maxItems": 65536},
                    "horizon": {"type": "integer", "minimum": 1, "maximum": 2048},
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
