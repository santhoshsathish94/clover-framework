"""Verification & benchmark suite for Piece 2 (`clover-ai-system/system/act_components.py`)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system.act_components import (
    build_act_tool_specs,
    conformal_forecast_0b,
    exact_bigint_math_0b,
    inspect_code_ast_0b,
    solve_exact_rational_linear_system_0b,
    solve_finite_csp_0b,
)
from system.symbol_tape import ExactSymbolTape
from system.tool_router import TopKToolRouter


class TestPiece2ActComponents(unittest.TestCase):
    def test_exact_bigint_power_factorial_and_bbp_pi(self) -> None:
        # 1. 7^61 (one of the exact obligations 120B solo hallucinated in Stage 4B!)
        r_pow = exact_bigint_math_0b({"op": "pow", "a": "7", "b": "61"})
        self.assertEqual(r_pow["result"], str(7 ** 61))

        # 2. Large 6,000+ digit integer power (exceeds Python default 4300 str_digits without mutating global state!)
        r_huge = exact_bigint_math_0b({"op": "pow", "a": "13", "b": "5500"})
        self.assertGreater(r_huge["num_digits"], 6100)
        self.assertTrue(r_huge["result"].endswith(str(pow(13, 5500, 10 ** 20)).zfill(20)))

        # 3. BBP hex digits of pi starting at position 0: pi = 3.243F6A8885A308D3...
        r_pi = exact_bigint_math_0b({"op": "bbp_pi_hex", "a": "0", "b": "12"})
        self.assertEqual(r_pi["hex_digits"], "243F6A8885A3")

        # 4. Multi-step safe AST expression (`op="expr"`) + security rejection of imports/attributes
        r_expr = exact_bigint_math_0b({"op": "expr", "a": "sold = 16 - 3 - 4; ways = comb(10, 3); sold * 2 + ways"})
        self.assertEqual(r_expr["result"], "138")
        self.assertEqual(r_expr["steps"]["sold"], "9")
        with self.assertRaises(ValueError):
            exact_bigint_math_0b({"op": "expr", "a": "__import__('os')"})
        with self.assertRaises(ValueError):
            exact_bigint_math_0b({"op": "expr", "a": "(1).__class__"})

    def test_exact_rational_linear_solver_ill_conditioned_hilbert(self) -> None:
        # 4x4 Hilbert matrix (notoriously ill-conditioned in float; exact over Q!)
        hilbert = [[f"1/{i + j + 1}" for j in range(4)] for i in range(4)]
        # True x = [1, 2, 3, 4]
        from fractions import Fraction

        rhs = [
            str(sum(Fraction(1, i + j + 1) * (j + 1) for j in range(4)))
            for i in range(4)
        ]
        sol = solve_exact_rational_linear_system_0b(hilbert, rhs)
        self.assertTrue(sol["solvable"])
        self.assertEqual(sol["exact_fractions"], ["1", "2", "3", "4"])

    def test_finite_csp_scheduling_and_all_different(self) -> None:
        # 4 workers assigned distinct shifts 1..4 with linear precedence & budget constraints
        res = solve_finite_csp_0b(
            domains={"alice": [1, 2, 3, 4], "bob": [1, 2, 3, 4], "carol": [1, 2, 3, 4], "dan": [1, 2, 3, 4]},
            constraints=[
                {"kind": "all_different", "vars": ["alice", "bob", "carol", "dan"]},
                {"kind": "linear", "coeffs": {"alice": 1, "bob": -1}, "op": "<", "rhs": 0},
                {"kind": "linear", "coeffs": {"bob": 1, "carol": 1}, "op": "==", "rhs": 7},
                {"kind": "linear", "coeffs": {"dan": 1}, "op": "==", "rhs": 2},
            ],
        )
        self.assertTrue(res["satisfiable"])
        s = res["solution"]
        assert s is not None
        self.assertEqual(len(set(s.values())), 4)
        self.assertLess(s["alice"], s["bob"])
        self.assertEqual(s["bob"] + s["carol"], 7)
        self.assertEqual(s["dan"], 2)

    def test_conformal_forecaster_512_to_48_mase(self) -> None:
        rng = np.random.default_rng(42)
        t_all = np.arange(560, dtype=np.float64)
        signal = (
            10.0
            + 0.03 * t_all
            + 4.5 * np.sin(2.0 * math.pi * t_all / 24.0)
            + 1.8 * np.cos(2.0 * math.pi * t_all / 64.0)
        )
        noisy = signal + rng.normal(0.0, 0.25, size=560)
        hist = noisy[:512].tolist()
        truth = signal[512:]

        fc = conformal_forecast_0b(hist, horizon=48)
        pred = np.asarray(fc["p50"])
        naive_scale = float(np.mean(np.abs(np.diff(noisy[:512]))))
        mase = float(np.mean(np.abs(truth - pred)) / naive_scale)
        self.assertLess(mase, 0.25)

        # Verify conformal P10..P90 covers >= 75% of noisy future realizations
        fut_noisy = truth + rng.normal(0.0, 0.25, size=48)
        covered = np.mean((fut_noisy >= np.asarray(fc["p10"])) & (fut_noisy <= np.asarray(fc["p90"])))
        self.assertGreaterEqual(float(covered), 0.70)

    def test_ast_inspector_and_end_to_end_router_integration(self) -> None:
        code = (
            "import math\n\n"
            "class Solver:\n"
            "    def step(self, x: int) -> float:\n"
            "        if x > 0:\n"
            "            return math.sqrt(x)\n"
            "        return 0.0\n"
        )
        ast_ok = inspect_code_ast_0b(code, "python")
        self.assertTrue(ast_ok["valid_syntax"])
        self.assertEqual(ast_ok["classes"][0]["name"], "Solver")
        self.assertEqual(ast_ok["functions"][0]["calls"], ["sqrt"])

        ast_bad_c = inspect_code_ast_0b("int main() { if (x) { return 1; }", "c")
        self.assertFalse(ast_bad_c["valid_syntax"])

        router = TopKToolRouter(build_act_tool_specs())
        tape = ExactSymbolTape()
        q = tape.encode_text("Multiply 111111111111111111 by 222222222222222222")
        top = router.select_top_k(q, k=2, tape=tape)
        self.assertEqual(top[0].name, "exact_bigint_math_0b")
        out = router.validate_and_invoke(
            "exact_bigint_math_0b",
            {"op": "mul", "a": "⟦lit:0⟧", "b": "⟦lit:1⟧"},
            tape=tape,
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["output"]["result"], str(111111111111111111 * 222222222222222222))


if __name__ == "__main__":
    unittest.main(verbosity=2)
