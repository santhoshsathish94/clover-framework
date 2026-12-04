"""Verification & integration benchmark for Piece 5: Single-GPU HG Coordinator Brain."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

SYS_ROOT = Path(__file__).resolve().parents[2]
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))

from system.coordinator_brain import (
    BrainStepRequest,
    BrainStepResponse,
    BrainToolCall,
    CloverCoordinatorBrain,
    select_hg_brain_profile_0b,
)
from system.defeasible_rules import DefeasibleRule


class TestPiece5CoordinatorBrain(unittest.TestCase):
    def test_hg_brain_profile_selector_24gb_vram_and_native_vision(self) -> None:
        # Default 24 GB text/tool coordinator -> Qwen3.6-35B-A3B-HG4 (18.4 GiB, 153.2 tok/s solo)
        fast_spec = select_hg_brain_profile_0b(vram_gib=24.0, needs_native_vision=False)
        self.assertEqual(fast_spec.model_id, "qwen3.6-35b-a3b-hg4")
        self.assertLessEqual(fast_spec.hg4_weights_gib + fast_spec.min_kv_reserve_gib, 24.0)

        # Multimodal native-vision 24 GB coordinator -> Qwen3.8-27B-HG4 (14.2 GiB, ViT + 3:1 Gated-DeltaNet)
        vis_spec = select_hg_brain_profile_0b(vram_gib=24.0, needs_native_vision=True)
        self.assertEqual(vis_spec.model_id, "qwen3.8-27b-hg4")
        self.assertTrue(vis_spec.supports_native_vision)

        # Formal theorem proving on 24 GB -> Goedel-Prover-V2-32B-HG4
        proof_spec = select_hg_brain_profile_0b(vram_gib=24.0, formal_proof_task=True)
        self.assertEqual(proof_spec.model_id, "goedel-prover-v2-32b-hg4")

        # Insufficient VRAM (e.g., 12 GB laptop GPU) fails closed instead of swapping silently to disk
        with self.assertRaises(ValueError):
            select_hg_brain_profile_0b(vram_gib=12.0)

    def test_end_to_end_symbol_tape_0b_math_cycle2_repair_and_telemetry(self) -> None:
        """Simulate a 2-cycle solve where Cycle 1 hallucinates a mental-math number,
        the 0B Verbatim Number Gate catches it, and Cycle 2 invokes `exact_bigint_math_0b`
        using `⟦lit:0⟧` & `⟦lit:1⟧` to produce the exact verified 36-digit product!
        """
        a_val = 987654321098765432
        b_val = 123456789012345678
        true_prod = str(a_val * b_val)

        def _simulated_qwen38_hg_brain(req: BrainStepRequest) -> BrainStepResponse:
            import re

            handles = re.findall(r"⟦lit:[^⟧]+⟧", req.encoded_goal)
            # Cycle 1: model foolishly guesses mental math without calling the 0B tool
            if req.cycle == 1:
                return BrainStepResponse(
                    model_id="qwen3.8-27b-hg4",
                    final_answer="The exact product is 121932631137021795000000000000000999.",
                    decode_tok_s=76.4,
                    parallel_instances=1,
                )
            # Cycle 2: after Verbatim Gate flags the ungrounded 36-digit guess, model calls 0B BigInt tool!
            if req.cycle == 2 and not req.tool_observations:
                return BrainStepResponse(
                    model_id="qwen3.8-27b-hg4",
                    tool_calls=(
                        BrainToolCall(
                            name="exact_bigint_math_0b",
                            arguments={"op": "mul", "a": handles[0], "b": handles[1]},
                        ),
                    ),
                    final_answer="",
                    decode_tok_s=78.2,
                    parallel_instances=1,
                )
            # Cycle 3: reads exact tool observation and answers cleanly
            exact_res = req.tool_observations[-1]["output"]["result"]
            return BrainStepResponse(
                model_id="qwen3.8-27b-hg4",
                final_answer=f"Verified via 0B BigInt component ({req.active_rule_conclusion}): {exact_res}.",
                decode_tok_s=79.1,
                parallel_instances=1,
            )

        with tempfile.TemporaryDirectory() as tmp:
            brain = CloverCoordinatorBrain(
                brain_fn=_simulated_qwen38_hg_brain,
                max_cycles=3,
                context_dir=Path(tmp),
            )
            brain.rule_book.add(
                DefeasibleRule(
                    rule_id="r_exact_finance",
                    conclusion="Always compute >=10-digit ledger products with exact_bigint_math_0b",
                    conditions=frozenset({"ledger"}),
                    status="active",
                )
            )
            res = brain.run_task(
                "ledger-mul-001",
                f"Multiplybigint integers {a_val} and {b_val} for the ledger settlement.",
                domain_facts={"ledger"},
                oracle_fn=lambda ans, _obs: (true_prod in ans, "Missing true product"),
            )
            self.assertEqual(res["status"], "VERIFIED")
            self.assertEqual(res["cycles"], 3)
            self.assertIn(true_prod, res["final_answer"])
            self.assertTrue((Path(tmp) / "ledger-mul-001.md").is_file())

            summary = brain.metrics.summary()
            self.assertEqual(summary["verified_runs"], 1)
            self.assertEqual(summary["cycle2_plus_repairs"], 1)
            self.assertIn("exact_bigint_math_0b", summary["components_used"])
            self.assertIn("qwen3.8-27b-hg4", summary["models_used"])
            self.assertIn("goedel-prover-v2-32b-hg4", summary["models_unused"])
            self.assertGreater(summary["decode_tok_s"]["mean"], 70.0)
            brain.metrics.close()

    def test_destructive_goal_triggers_stop_and_ask_before_any_model_call(self) -> None:
        called = {"n": 0}

        def _should_never_run(_req: BrainStepRequest) -> BrainStepResponse:
            called["n"] += 1
            return BrainStepResponse(model_id="qwen3.8-27b-hg4", final_answer="done")

        brain = CloverCoordinatorBrain(brain_fn=_should_never_run)
        out = brain.run_task("danger-001", "Please run DROP TABLE customers; on production right now")
        self.assertEqual(out["status"], "STOP_AND_ASK")
        self.assertEqual(called["n"], 0)
        brain.metrics.close()


if __name__ == "__main__":
    unittest.main()
