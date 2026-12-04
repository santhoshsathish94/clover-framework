"""Verification suite for Piece 8: Any-Host SSH Provisioner, Topology Planner & Web Studio Server."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

SYS_ROOT = Path(__file__).resolve().parents[2]
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))

from system.coordinator_brain import (
    BrainStepRequest,
    BrainStepResponse,
    BrainToolCall,
    CloverCoordinatorBrain,
)
from system.host_provisioner import (
    DiscoveredHardware,
    GPUDeviceInfo,
    SSHHostManager,
    parse_ssh_target_0b,
    plan_optimal_topology_0b,
)
from system.tool_router import ToolSpec
from system.web_studio_server import CloverStudioRuntime, create_web_studio_server


class TestPiece8HostProvisionerAndWeb(unittest.TestCase):
    def test_parse_ssh_target_blocks_option_and_command_injection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ssh_dir = Path(tmp)
            (ssh_dir / "id_ed25519").write_text("dummy", encoding="utf-8")
            (ssh_dir / "config").write_text("Host k3\n  HostName 203.0.113.9\n", encoding="utf-8")

            t1 = parse_ssh_target_0b(
                "ssh -p 11966 root@89.92.37.93 -L 8080:localhost:8080", ssh_dir=ssh_dir
            )
            self.assertEqual((t1.user, t1.host, t1.port), ("root", "89.92.37.93", 11966))

            t2 = parse_ssh_target_0b("k3", ssh_dir=ssh_dir)
            self.assertTrue(t2.uses_ssh_config_alias)
            self.assertIsNone(t2.port)
            mgr = SSHHostManager(ssh_dir=ssh_dir)
            self.assertNotIn("-p", mgr._build_ssh_argv_candidates(t2)[0])

            t3 = parse_ssh_target_0b("ubuntu@10.0.0.8:2222", key_name="id_ed25519", ssh_dir=ssh_dir)
            self.assertEqual((t3.user, t3.host, t3.port), ("ubuntu", "10.0.0.8", 2222))

            # Every OpenSSH injection vector MUST raise ValueError!
            for malicious in (
                'ssh -oProxyCommand="calc.exe" root@1.2.3.4',
                "ssh -o LocalCommand=evil root@1.2.3.4",
                "ssh -F /tmp/evil_cfg root@1.2.3.4",
                "ssh -J jump@evil root@1.2.3.4",
                "root@1.2.3.4; rm -rf /",
                "-oProxyCommand=evil@1.2.3.4",
                "root@-leadingdash.example",
                "ssh -i ../outside_key root@1.2.3.4",
            ):
                with self.assertRaises(ValueError, msg=f"Failed to block {malicious!r}"):
                    parse_ssh_target_0b(malicious, ssh_dir=ssh_dir)

    def test_hardware_adaptive_topology_planner_across_all_gpu_sizes(self) -> None:
        # 1. Weak CPU fails minimum
        weak = plan_optimal_topology_0b(
            DiscoveredHardware("tiny", "Linux x86_64", 2, 4.0, 3.0, 40.0, "none")
        )
        self.assertFalse(weak.meets_minimum)

        # 2. Strong CPU server (k3) passes
        cpu_ok = plan_optimal_topology_0b(
            DiscoveredHardware(
                "k3", "Linux x86_64", 32, 124.0, 106.0, 920.0, "none", (), 8790, ("clover-35b-a3b",)
            )
        )
        self.assertTrue(cpu_ok.meets_minimum)
        self.assertEqual(cpu_ok.brain_model, "clover-35b-a3b")

        # 3. 1x 16 GB GPU -> Qwen3.5-27B-HG4 (13.37 GiB)
        g16 = plan_optimal_topology_0b(
            DiscoveredHardware(
                "g16",
                "Linux x86_64",
                16,
                32.0,
                28.0,
                100.0,
                "nvidia",
                (GPUDeviceInfo(0, "RTX 4080", 16384, 15900),),
            )
        )
        self.assertEqual(g16.brain_model, "qwen3.5-27b-hg4")

        # 4. 2x 24 GB GPUs -> Full-Duplex Zero-Contention Sweet Spot
        g2x24 = plan_optimal_topology_0b(
            DiscoveredHardware(
                "g2",
                "Linux x86_64",
                32,
                64.0,
                58.0,
                200.0,
                "nvidia",
                (
                    GPUDeviceInfo(0, "RTX 4090", 24564, 24000),
                    GPUDeviceInfo(1, "RTX 4090", 24564, 24000),
                ),
            )
        )
        self.assertEqual(g2x24.tier_id, "duplex_2gpu_sweet_spot")
        self.assertEqual(len(g2x24.device_assignments), 2)

        # 5. 4x 24 GB GPUs & 8x 180 GB B200 GPUs
        g4 = plan_optimal_topology_0b(
            DiscoveredHardware(
                "g4",
                "Linux x86_64",
                64,
                128.0,
                120.0,
                400.0,
                "nvidia",
                tuple(GPUDeviceInfo(i, "RTX 4090", 24564, 24000) for i in range(4)),
            )
        )
        self.assertEqual(g4.tier_id, "constellation_4gpu")

        g8_b200 = plan_optimal_topology_0b(
            DiscoveredHardware(
                "b200-node",
                "Linux x86_64",
                128,
                1024.0,
                980.0,
                2000.0,
                "nvidia",
                tuple(GPUDeviceInfo(i, "NVIDIA B200", 184320, 183000) for i in range(8)),
            )
        )
        self.assertIn("Kimi-K3.1-Pro", str(g8_b200.device_assignments))

    def test_web_studio_csrf_origin_and_stateful_stop_and_ask_resume(self) -> None:
        runtime = CloverStudioRuntime()
        srv = create_web_studio_server(runtime, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            # 1. Missing CSRF token on POST -> 403
            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/solve",
                data=b'{"goal": "hello"}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 403)
            ctx.exception.close()

            # 2. Non-loopback Origin -> 403
            evil_origin = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/solve",
                data=b'{"goal": "hello"}',
                headers={
                    "Content-Type": "application/json",
                    "X-Clover-Token": runtime.csrf_token,
                    "Origin": "https://evil.example",
                },
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx2:
                urllib.request.urlopen(evil_origin, timeout=5)
            self.assertEqual(ctx2.exception.code, 403)
            ctx2.exception.close()

            # 3. Destructive prompt triggers STOP_AND_ASK with pause_id -> human Reject + one-time token guard!
            stop_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/solve",
                data=json.dumps({"goal": "DROP TABLE users;"}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Clover-Token": runtime.csrf_token,
                },
                method="POST",
            )
            with urllib.request.urlopen(stop_req, timeout=5) as resp:
                stop_data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(stop_data["result"]["status"], "STOP_AND_ASK")
            pause_id = stop_data["result"]["pause_id"]
            self.assertTrue(pause_id.startswith("pause_"))

            res_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/solve/resume",
                data=json.dumps({"pause_id": pause_id, "approved": False}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Clover-Token": runtime.csrf_token,
                },
                method="POST",
            )
            with urllib.request.urlopen(res_req, timeout=5) as resp2:
                res_data = json.loads(resp2.read().decode("utf-8"))
            self.assertEqual(res_data["result"]["status"], "REJECTED_BY_HUMAN")

            # Replaying the same pause_id MUST fail (400)!
            replay_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/solve/resume",
                data=json.dumps({"pause_id": pause_id, "approved": True}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Clover-Token": runtime.csrf_token,
                },
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx3:
                urllib.request.urlopen(replay_req, timeout=5)
            self.assertEqual(ctx3.exception.code, 400)
            ctx3.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.close()

    def test_choke_point_scoped_approval_no_duplicate_side_effects_and_multistep_bigint(self) -> None:
        call_log: list[str] = []

        def _multi_tool_model(req: BrainStepRequest) -> BrainStepResponse:
            if req.cycle == 1:
                return BrainStepResponse(
                    model_id="qwen3.8-27b-hg4",
                    tool_calls=(
                        BrainToolCall("write_note", {"path": "a.txt"}),
                        BrainToolCall("delete_note", {"path": "old.txt"}),
                    ),
                )
            # In Cycle 2 after old.txt deletion was approved, model tries a SECOND unseen delete!
            if req.cycle == 2 and len(req.tool_observations) == 2:
                return BrainStepResponse(
                    model_id="qwen3.8-27b-hg4",
                    tool_calls=(BrainToolCall("delete_note", {"path": "unapproved_secret.txt"}),),
                )
            return BrainStepResponse(model_id="qwen3.8-27b-hg4", final_answer="Done.")

        brain = CloverCoordinatorBrain(brain_fn=_multi_tool_model, max_cycles=3)
        brain.register_tool(
            ToolSpec(
                "write_note",
                "write file note",
                {"type": "object", "properties": {"path": {"type": "string"}}},
                tags=("write", "note"),
                risk_tier="mutating",
                handler=lambda a: call_log.append(f"write:{a['path']}") or "ok",
            )
        )
        brain.register_tool(
            ToolSpec(
                "delete_note",
                "delete file note",
                {"type": "object", "properties": {"path": {"type": "string"}}},
                tags=("delete", "note"),
                risk_tier="destructive",
                handler=lambda a: call_log.append(f"delete:{a['path']}") or "deleted",
            )
        )
        try:
            r1 = brain.run_task("scoped-1", "write note and delete old note")
            self.assertEqual(r1["status"], "STOP_AND_ASK")
            self.assertEqual(call_log, ["write:a.txt"])

            # Combining approved=True with steered_goal MUST raise ValueError!
            with self.assertRaises(ValueError):
                brain.resume_paused_task(r1["pause_id"], approved=True, steered_goal="rm -rf /")

            # Re-run pause to get fresh pause_id since invalid check didn't pop, or test resume directly:
            r2 = brain.resume_paused_task(r1["pause_id"], approved=True)
            # write:a.txt did NOT run a second time, delete:old.txt ran once, AND unseen delete:unapproved_secret.txt paused again!
            self.assertEqual(call_log, ["write:a.txt", "delete:old.txt"])
            self.assertEqual(r2["status"], "STOP_AND_ASK")
        finally:
            brain.metrics.close()

        # Multi-step BigInt: multiply two goal handles in Cycle 1, then square the product in Cycle 2!
        import re

        def _two_step_bigint(req: BrainStepRequest) -> BrainStepResponse:
            hs = re.findall(r"⟦lit:[^⟧]+⟧", req.encoded_goal)
            if req.cycle == 1:
                return BrainStepResponse(
                    model_id="qwen3.8-27b-hg4",
                    tool_calls=(
                        BrainToolCall("exact_bigint_math_0b", {"op": "mul", "a": hs[0], "b": hs[1]}),
                    ),
                )
            if req.cycle == 2 and len(req.tool_observations) == 1:
                prod = req.tool_observations[0]["output"]["result"]
                return BrainStepResponse(
                    model_id="qwen3.8-27b-hg4",
                    tool_calls=(
                        BrainToolCall("exact_bigint_math_0b", {"op": "mul", "a": prod, "b": prod}),
                    ),
                )
            sq = req.tool_observations[-1]["output"]["result"]
            return BrainStepResponse(model_id="qwen3.8-27b-hg4", final_answer=f"Square is {sq}.")

        b_math = CloverCoordinatorBrain(brain_fn=_two_step_bigint, max_cycles=3)
        try:
            out_m = b_math.run_task(
                "ms-big", "multiply bigint 12345678901 by 98765432101 then square the product"
            )
            expected_sq = str((12345678901 * 98765432101) ** 2)
            self.assertEqual(out_m["status"], "VERIFIED")
            self.assertIn(expected_sq, out_m["final_answer"])
        finally:
            b_math.metrics.close()

        # Verify batch cycle_errors BEFORE a paused destructive call are preserved across resume!
        def _batch_err_then_pause(req: BrainStepRequest) -> BrainStepResponse:
            if req.cycle == 1:
                return BrainStepResponse(
                    model_id="qwen3.8-27b-hg4",
                    tool_calls=(
                        BrainToolCall("nonexistent_tool", {}),
                        BrainToolCall("delete_note", {"path": "tmp.txt"}),
                    ),
                    final_answer="Premature Done.",
                )
            return BrainStepResponse(model_id="qwen3.8-27b-hg4", final_answer="Clean Retried Done.")

        b_err = CloverCoordinatorBrain(brain_fn=_batch_err_then_pause, max_cycles=3)
        b_err.register_tool(
            ToolSpec(
                "delete_note",
                "delete note",
                {"type": "object", "properties": {"path": {"type": "string"}}},
                tags=("delete", "note"),
                risk_tier="destructive",
                handler=lambda _a: "deleted",
            )
        )
        try:
            p1 = b_err.run_task("batch-err-1", "Please clean up temporary note in storage")
            self.assertEqual(p1["status"], "STOP_AND_ASK")
            self.assertEqual(p1["cycles"], 1)
            p2 = b_err.resume_paused_task(p1["pause_id"], approved=True)
            self.assertEqual(p2["status"], "VERIFIED")
            self.assertEqual(p2["final_answer"], "Clean Retried Done.")
            self.assertEqual(p2["cycles"], 2)
        finally:
            b_err.metrics.close()

        # Verify failed connect_ssh_host resets _active_brain_fn to local fallback (never stale port!)
        rt = CloverStudioRuntime()
        try:
            rt._active_brain_fn = lambda _r: BrainStepResponse("stale-remote", final_answer="stale")
            with self.assertRaises(Exception):
                rt.connect_ssh_host("ssh -oProxyCommand=bad root@1.2.3.4")
            s_out = rt.solve("hello")
            self.assertIn("No remote SSH GPU/CPU Brain connected yet", s_out["result"]["final_answer"])
        finally:
            rt.close()


if __name__ == "__main__":
    unittest.main()
