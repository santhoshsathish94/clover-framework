"""Verification & micro-benchmark suite for Piece 1 (`clover-ai-system/system/`)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system import (
    CanaryCheck,
    DefeasibleRule,
    DefeasibleRuleBook,
    ExactSymbolTape,
    SealedCanaryRatchet,
    SystemMetricsLedger,
    TaskRunMetric,
    ToolSpec,
    TopKToolRouter,
    UntrainedConverterError,
    compute_file_sha256,
    evaluate_boundary_gate,
    validate_converter_gate,
    verify_non_degenerate_weights,
    verify_verbatim_quotes_and_numbers,
)


class TestPiece1TruthSpine(unittest.TestCase):
    def test_exact_symbol_tape_roundtrip_and_quote_gate(self) -> None:
        tape = ExactSymbolTape()
        prompt = (
            "Multiply 987654321987654321 by 123456789123456789 and save to "
            r"C:\personal\oss\out\result.json from tsock://10.0.0.5:10200 "
            "with request 550e8400-e29b-41d4-a716-446655440000."
        )
        encoded = tape.encode_text(prompt)
        self.assertNotIn("987654321987654321", encoded)
        self.assertIn("⟦lit:0⟧", encoded)
        self.assertEqual(tape.resolve_text(encoded), prompt)

        box_h = tape.register_box(120, 340, 88, 32, label="Submit")
        args = tape.resolve_value({"a": "⟦lit:0⟧", "b": "⟦lit:1⟧", "box": box_h})
        self.assertEqual(args["a"], "987654321987654321")
        self.assertEqual(args["b"], "123456789123456789")
        self.assertEqual(args["box"], "120,340,88,32")

        # Verbatim quote & number gate catches hallucinated numbers/quotes and passes grounded ones
        good = verify_verbatim_quotes_and_numbers(
            sources=["Invoice total is 48291.50 USD. Policy states: \"Refunds require receipt within 14 days.\""],
            tool_outputs=["Computed tax = 8692.47"],
            candidate_reply="Total is 48291.50 (tax 8692.47) because \"Refunds require receipt within 14 days.\"",
        )
        self.assertTrue(good["verified"])

        bad = verify_verbatim_quotes_and_numbers(
            sources=["Invoice total is 48291.50 USD."],
            tool_outputs=[],
            candidate_reply="Total is 48299.50 per \"Refunds are automatic after 90 days.\"",
        )
        self.assertFalse(bad["verified"])
        self.assertIn("48299.50", bad["ungrounded_numbers"])
        self.assertEqual(len(bad["ungrounded_quotes"]), 1)

    def test_fail_closed_converter_loader_blocks_untrained_and_bad_licenses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            wfile = d / "ear_proj.bin"
            wfile.write_bytes(b"\x01\x02\x03\x04" * 256)
            sha = compute_file_sha256(wfile)

            valid = {
                "converter_id": "indic-ear-v1",
                "sense": "hear",
                "weights_file": "ear_proj.bin",
                "sha256": sha,
                "init_loss": 4.20,
                "final_val_loss": 1.35,
                "shuffled_pair_loss": 3.90,
                "beats_zero_training_cascade": True,
                "license": "MIT",
            }
            mpath = d / "manifest.json"
            mpath.write_text(json.dumps(valid), encoding="utf-8")
            loaded = validate_converter_gate(mpath)
            self.assertEqual(loaded.converter_id, "indic-ear-v1")

            # 1. Non-commercial license blocked
            bad_lic = {**valid, "license": "CC-BY-NC-4.0"}
            mpath.write_text(json.dumps(bad_lic), encoding="utf-8")
            with self.assertRaises(UntrainedConverterError):
                validate_converter_gate(mpath)

            # 2. Unconverged / random-init loss blocked
            bad_conv = {**valid, "final_val_loss": 4.05}
            mpath.write_text(json.dumps(bad_conv), encoding="utf-8")
            with self.assertRaises(UntrainedConverterError):
                validate_converter_gate(mpath)

            # 3. Shuffled-pair negative control failure blocked (sensory tokens ignored!)
            bad_shuf = {**valid, "shuffled_pair_loss": 1.40}
            mpath.write_text(json.dumps(bad_shuf), encoding="utf-8")
            with self.assertRaises(UntrainedConverterError):
                validate_converter_gate(mpath)

            # 4. Fails to beat 0-training cascade -> blocked
            bad_cascade = {**valid, "beats_zero_training_cascade": False}
            mpath.write_text(json.dumps(bad_cascade), encoding="utf-8")
            with self.assertRaises(UntrainedConverterError):
                validate_converter_gate(mpath)

            # 5. Degenerate constant tensor blocked
            with self.assertRaises(UntrainedConverterError):
                verify_non_degenerate_weights([0.0] * 64)

    def test_defeasible_rules_quarantine_specificity_and_boundary_gate(self) -> None:
        rb = DefeasibleRuleBook([
            DefeasibleRule("r_base", "allow_deploy", frozenset({"ci_green"}), unless=frozenset({"freeze_window"}), status="active"),
            DefeasibleRule("r_hotfix", "allow_deploy", frozenset({"ci_green", "freeze_window", "sev1_hotfix"}), overrides=("r_base",), status="active"),
            DefeasibleRule("r_unverified", "skip_tests", frozenset({"ci_green"}), status="staging"),
            DefeasibleRule("r_bad_idea", "force_push_main", frozenset({"ci_green"}), status="staging"),
        ])
        rb.promote("r_bad_idea", oracle_passed=False, provenance="canary_failed")
        self.assertTrue(rb.is_known_rejected("force_push_main", {"ci_green"}))

        # Staging & rejected rules have 0% influence
        res1 = rb.resolve({"ci_green"})
        self.assertEqual(res1["conclusion"], "allow_deploy")
        self.assertEqual(res1["ignored_non_active_count"], 2)

        # `unless` blocks base rule during freeze window
        res2 = rb.resolve({"ci_green", "freeze_window"})
        self.assertIsNone(res2["conclusion"])
        self.assertIn("r_base", res2["blocked_by_unless"])

        # More specific `sev1_hotfix` rule overrides freeze block
        res3 = rb.resolve({"ci_green", "freeze_window", "sev1_hotfix"})
        self.assertEqual(res3["winner"], "r_hotfix")
        self.assertEqual(res3["conclusion"], "allow_deploy")

        # Hard boundary gate stops destructive git/SQL/prod actions until human approves
        g_block = evaluate_boundary_gate("git push origin main --force")
        self.assertEqual(g_block["decision"], "STOP_AND_ASK")
        self.assertFalse(g_block["allowed"])

        g_ok = evaluate_boundary_gate("git push origin main --force", human_approved=True)
        self.assertTrue(g_ok["allowed"])

    def test_topk_router_150_tools_pruning_and_schema_validation(self) -> None:
        tools: list[ToolSpec] = [
            ToolSpec(
                name="xcruncher_bigint",
                description="Compute exact arbitrary-precision integer multiplication, power, factorial, and pi.",
                input_schema={
                    "required": ["op", "a"],
                    "additionalProperties": False,
                    "properties": {
                        "op": {"type": "string", "enum": ["mul", "pow", "fact"]},
                        "a": {"type": "string"},
                        "b": {"type": "string"},
                    },
                },
                tags=("math", "bigint", "exact", "multiply"),
                handler=lambda d: str(int(d["a"]) * int(d.get("b", "1"))),
            ),
            ToolSpec(
                name="pdf_extract_0b",
                description="Extract born-digital PDF text and layout boxes with ToUnicode entropy verification.",
                input_schema={"required": ["path"], "properties": {"path": {"type": "string"}}},
                tags=("pdf", "document", "ocr", "see"),
            ),
        ]
        # Add 148 distractor enterprise MCP tools to simulate 150-tool flooding
        for idx in range(148):
            tools.append(
                ToolSpec(
                    name=f"enterprise_connector_{idx:03d}",
                    description=f"Sync CRM ticket record batch {idx} with cloud warehouse partition {idx}.",
                    input_schema={
                        "required": ["tenant_id", "batch_size"],
                        "properties": {
                            "tenant_id": {"type": "string"},
                            "batch_size": {"type": "integer"},
                            "dry_run": {"type": "boolean"},
                        },
                    },
                    tags=("crm", f" connector{idx}"),
                    is_0b_component=False,
                )
            )

        router = TopKToolRouter(tools)
        tape = ExactSymbolTape()
        q = tape.encode_text("Please multiply 999999999999999999 by 888888888888888888 exactly")
        selected = router.select_top_k(q, k=5, tape=tape)
        self.assertEqual(selected[0].name, "xcruncher_bigint")

        savings = router.prompt_token_savings(selected)
        self.assertEqual(savings["total_registered_tools"], 150)
        self.assertGreater(savings["reduction_ratio"], 0.94)

        # Invoke with symbol tape handles -> expands bit-exact and validates schema
        inv = router.validate_and_invoke(
            "xcruncher_bigint",
            {"op": "mul", "a": "⟦lit:0⟧", "b": "⟦lit:1⟧"},
            tape=tape,
        )
        self.assertTrue(inv["ok"])
        self.assertEqual(inv["output"], str(999999999999999999 * 888888888888888888))

        # Reject invalid enum or wrong type (e.g. boolean passed for integer)
        bad_inv = router.validate_and_invoke(
            "enterprise_connector_001",
            {"tenant_id": "t1", "batch_size": True},
        )
        self.assertFalse(bad_inv["ok"])
        self.assertIn("got boolean", bad_inv["error"])

    def test_metrics_ledger_and_sealed_canary_auto_rollback(self) -> None:
        ledger = SystemMetricsLedger(
            registered_components=("symbol_tape", "topk_router", "xcruncher_bigint", "unused_comp"),
            registered_models=("qwen3.8-27b-hg4", "nemotron-120b-hg4"),
        )
        ledger.record(
            TaskRunMetric(
                task_id="t1",
                components_used=("symbol_tape", "topk_router", "xcruncher_bigint"),
                models_used=("qwen3.8-27b-hg4",),
                decode_tok_s=148.5,
                parallel_instances=4,
                cycles=1,
                repaired_in_cycle2_plus=False,
                verified_outcome=True,
                wall_ms=42.0,
            )
        )
        s = ledger.summary()
        self.assertEqual(s["components_unused"], ["unused_comp"])
        self.assertEqual(s["models_unused"], ["nemotron-120b-hg4"])
        self.assertEqual(s["decode_tok_s"]["p50"], 148.5)
        self.assertEqual(s["parallel_instances_max"], 4)
        ledger.close()

        ratchet = SealedCanaryRatchet(
            initial_state={"threshold": 0.5, "allow_random_weights": False},
            canaries=[
                CanaryCheck("no_random_weights", lambda st: st["allow_random_weights"] is False),
                CanaryCheck("valid_threshold", lambda st: 0.1 <= st["threshold"] <= 0.9),
            ],
        )
        ok_res = ratchet.try_promote(lambda st: st.__setitem__("threshold", 0.65))
        self.assertTrue(ok_res["promoted"])
        self.assertEqual(ratchet.state["threshold"], 0.65)

        bad_res = ratchet.try_promote(lambda st: st.__setitem__("allow_random_weights", True))
        self.assertFalse(bad_res["promoted"])
        self.assertTrue(bad_res["rolled_back"])
        self.assertEqual(bad_res["failed_canaries"], ["no_random_weights"])
        self.assertFalse(ratchet.state["allow_random_weights"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
