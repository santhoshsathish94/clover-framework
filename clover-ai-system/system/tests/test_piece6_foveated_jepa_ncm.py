"""Verification & benchmark suite for Piece 6: 3-Signal Foveated JEPA, Tool-NCM & Clover-Seed."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

SYS_ROOT = Path(__file__).resolve().parents[2]
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))

from system.act_components import build_act_tool_specs
from system.canary_ratchet import CanaryCheck, SealedCanaryRatchet
from system.foveated_jepa_ncm import (
    CloverSeedDistiller,
    FoveatedJEPAFilter,
    PatchChunk,
    TrajectoryAttempt,
    benchmark_ncm_vs_bm25_0b,
)
from system.sense_hear_speak import build_hear_speak_tool_specs
from system.sense_see import build_see_tool_specs
from system.symbol_tape import ExactSymbolTape
from system.tool_router import ToolSpec


class TestPiece6FoveatedJepaNcm(unittest.TestCase):
    def test_3signal_foveated_jepa_preserves_static_query_targets_and_symbol_tape_anchors(self) -> None:
        rng = np.random.default_rng(42)
        dim = 16
        # True causal background dynamics: rotation/scaling matrix A
        true_a = 0.85 * np.eye(dim)
        prev_bg = rng.normal(size=(120, dim))
        next_bg = prev_bg @ true_a + 0.01 * rng.normal(size=(120, dim))

        jepa = FoveatedJEPAFilter(latent_dim=dim)
        fit_res = jepa.fit_temporal_predictor(prev_bg, next_bg)
        self.assertLess(fit_res["fitted_predictor_mse"], fit_res["identity_baseline_mse"])

        tape = ExactSymbolTape()
        tape.register_box(400, 300, 80, 32, label="Confirm Wire Button")

        query_vec = np.zeros(dim, dtype=np.float64)
        query_vec[0] = 1.0  # User asks about semantic direction 0

        chunks: list[PatchChunk] = []
        for idx in range(50):
            p_vec = rng.normal(size=dim) * 0.2
            p_vec[0] = -0.2
            n_vec = p_vec @ true_a  # Predictable background (surprise ~ 0)
            label = f"bg_tile_{idx}"
            bbox = (0, 0, 16, 16)

            if idx == 7:
                # Signal 1: Sudden modal popup (high temporal surprise, unrelated to query_vec[0])
                n_vec = p_vec @ true_a + np.array([0.0, 5.0] + [0.0] * (dim - 2))
            elif idx == 19:
                # Signal 2: Static target matching user query (`surprise == 0`! Pure 1-signal JEPA would drop this!)
                p_vec = query_vec.copy()
                n_vec = p_vec @ true_a
            elif idx == 33:
                # Signal 3: Overlaps `⟦box:0⟧` on ExactSymbolTape (`surprise == 0` AND orthogonal to query)
                bbox = (410, 305, 450, 325)

            chunks.append(
                PatchChunk(
                    index=idx,
                    embedding=n_vec,
                    prev_embedding=p_vec,
                    text_or_label=label,
                    bbox=bbox,
                )
            )

        res = jepa.select_foveated_chunks(
            chunks,
            query_vec,
            tape=tape,
            surprise_budget_ratio=0.06,
            query_budget_ratio=0.06,
        )
        self.assertIn(7, res["kept_by_surprise"])
        self.assertIn(19, res["kept_by_query"])
        self.assertIn(33, res["kept_by_tape"])
        self.assertIn(7, res["kept_indices"])
        self.assertIn(19, res["kept_indices"])
        self.assertIn(33, res["kept_indices"])
        self.assertGreater(res["dropped_ratio"], 0.80)

    def test_dual_channel_tool_ncm_vs_bm25_150_tool_paraphrase_benchmark(self) -> None:
        core_tools = [
            *build_act_tool_specs(),
            *build_see_tool_specs(),
            *build_hear_speak_tool_specs(),
        ]
        distractors = [
            ToolSpec(
                name=f"enterprise_connector_{i:03d}",
                description=f"Generic SaaS webhook connector {i} for CRM ticket synchronization.",
                input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
                tags=("crm", "saas", f"mod{i}"),
            )
            for i in range(140)
        ]
        catalog = [*core_tools, *distractors]
        self.assertEqual(len(catalog), 150)

        # Unknown tool labels MUST raise ValueError (never silently dropped!)
        with self.assertRaises(ValueError):
            benchmark_ncm_vs_bm25_0b(
                catalog,
                [("bad label test", "nonexistent_tool_0b")],
                [("eval query", "exact_bigint_math_0b")],
            )

        # Train NCM on domain paraphrases using exact registered tool names (`solve_rational_linear_0b`)
        train_pairs = [
            ("compute product of two 30-digit numbers without float rounding", "exact_bigint_math_0b"),
            ("huge exponentiation without losing low-order digits", "exact_bigint_math_0b"),
            ("raise 999999999999 to a large power with zero loss", "exact_bigint_math_0b"),
            ("find unknowns in coupled simultaneous equations", "solve_rational_linear_0b"),
            ("invert ill-conditioned Hilbert system with zero drift", "solve_rational_linear_0b"),
            ("balance stoichiometry coefficients without float error", "solve_rational_linear_0b"),
            ("assign shift workers so nobody double-books a room", "solve_finite_csp_0b"),
            ("timetable puzzle where every slot is mutually exclusive", "solve_finite_csp_0b"),
            ("roster nurses across night shifts under conflict rules", "solve_finite_csp_0b"),
            ("extrapolate next 48 hours of server traffic with bands", "conformal_forecast_0b"),
            ("project future demand curve with 90th percentile intervals", "conformal_forecast_0b"),
            ("predict seasonal load ahead with calibrated bounds", "conformal_forecast_0b"),
            ("pull text from scanned contract pages and spot broken fonts", "see_pdf_document_0b"),
            ("ingest multi-page filing and detect corrupt glyph maps", "see_pdf_document_0b"),
            ("check recording.wav for speaker decibels and silences", "hear_wav_telemetry_0b"),
            ("measure voice fundamental hertz and pauses in call.wav", "hear_wav_telemetry_0b"),
        ]

        # Disjoint held-out wording (honest 3-way evaluation: BM25 vs NCM vs RRF + paired McNemar)
        eval_pairs = [
            ("product of 991827364519283746 and 881726354418273645 with all digits", "exact_bigint_math_0b"),
            ("unknowns satisfying x + 2y = 9 and 3x - y = 4", "solve_rational_linear_0b"),
            ("roster doctors into non-overlapping clinic rooms", "solve_finite_csp_0b"),
            ("predict seasonal traffic 24 steps ahead with bounds", "conformal_forecast_0b"),
            ("read contract.pdf and flag garbled character encoding", "see_pdf_document_0b"),
            ("inspect interview.wav for silence ratio and decibel level", "hear_wav_telemetry_0b"),
        ]

        bench = benchmark_ncm_vs_bm25_0b(catalog, train_pairs, eval_pairs)
        self.assertGreater(bench["fit_stats"]["svd_rank"], 0)
        self.assertGreater(bench["fit_stats"]["shuffled_spike_ratio"], 1.15)
        self.assertIn("mcnemar_p_value", bench)
        self.assertIn("rrf_top1", bench)
        self.assertGreaterEqual(bench["rrf_top3"], 0.66)
        # Honest gate: with only 6 eval queries, exact McNemar p >= 0.05 so NCM must NOT falsely auto-promote!
        self.assertFalse(bench["promote_ncm_over_0b"])

    def test_clover_seed_distiller_rejects_unverified_traces_and_promotes_via_canary_ratchet(self) -> None:
        distiller = CloverSeedDistiller()

        # Unverified trace -> strictly blocked from polluting Clover-Seed training data!
        admitted_bad = distiller.ingest(
            TrajectoryAttempt(
                task_id="bad-001",
                goal="Compute 999999999999 * 888888888888",
                verified_outcome=False,
                chosen_step="I think it is 8.88e23",
            )
        )
        self.assertFalse(admitted_bad)

        # Verified Cycle-2 repair trace -> admitted as both SFT + DPO (chosen vs rejected Cycle-1 mental math)
        admitted_good = distiller.ingest(
            TrajectoryAttempt(
                task_id="good-001",
                goal="Compute 999999999999 * 888888888888",
                verified_outcome=True,
                chosen_step='{"tool": "exact_bigint_math_0b", "args": {"op": "mul", "a": "⟦lit:0⟧", "b": "⟦lit:1⟧"}}',
                rejected_cycle1_step="The product is approximately 888888888887111111000000.",
                tools_invoked=("exact_bigint_math_0b",),
            )
        )
        self.assertTrue(admitted_good)

        # Duplicate trace -> deduplicated automatically
        admitted_dup = distiller.ingest(
            TrajectoryAttempt(
                task_id="good-001-dup",
                goal="Compute 999999999999 * 888888888888",
                verified_outcome=True,
                chosen_step='{"tool": "exact_bigint_math_0b", "args": {"op": "mul", "a": "⟦lit:0⟧", "b": "⟦lit:1⟧"}}',
                tools_invoked=("exact_bigint_math_0b",),
            )
        )
        self.assertFalse(admitted_dup)

        ratchet = SealedCanaryRatchet(
            initial_state={"sft_count": 0, "dpo_count": 0, "sft_jsonl": "", "dpo_jsonl": ""},
            canaries=[
                CanaryCheck("no_approximate_guesses_in_sft", lambda st: "approximately" not in st["sft_jsonl"]),
            ],
        )
        export_res = distiller.export_jsonl_via_ratchet(ratchet)
        self.assertTrue(export_res["promoted"])
        self.assertEqual(export_res["sft_count"], 1)
        self.assertEqual(export_res["dpo_count"], 1)
        self.assertEqual(export_res["rejected_unverified_count"], 1)


if __name__ == "__main__":
    unittest.main()
