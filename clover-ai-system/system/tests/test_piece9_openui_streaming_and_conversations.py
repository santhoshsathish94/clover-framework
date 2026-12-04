"""Piece 9 Tests — OpenUI Engine, Streaming NDJSON Event Bus, CSP & Multi-Turn Conversation Memory."""

from __future__ import annotations

import base64
import io
import json
import unittest
import urllib.error
import urllib.request

from PIL import Image, ImageDraw

from system.coordinator_brain import BrainStepRequest, BrainStepResponse, BrainToolCall
from system.openui_engine import (
    auto_emit_openui_surfaces_0b,
    build_spoken_summary_0b,
    extract_and_validate_model_openui_0b,
    parse_openui_lang_0b,
)
from system.symbol_tape import ExactSymbolTape
from system.web_studio_server import CloverStudioRuntime, create_web_studio_server


def _make_sample_png_base64() -> str:
    img = Image.new("RGB", (320, 180), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 24, 180, 90], fill=(15, 118, 110))
    draw.rectangle([200, 50, 296, 140], fill=(29, 78, 216))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestPiece9OpenUIStreamingAndConversations(unittest.TestCase):
    def test_openui_lang_forward_refs_layout_exemption_and_gate_d_grounding(self) -> None:
        tape = ExactSymbolTape(scoped_nonce=True)
        encoded = tape.encode_text("Invoice #7420 has verified total 180000000000000 GBP")
        self.assertIn("⟦lit:", encoded)
        handle_tok = next(iter(tape.entries.keys()))

        # Forward reference: `root` references `kpis` and `tbl` BEFORE they are defined;
        # `Grid(columns=3)` has layout prop `3`, while `StatCard` uses the exact `⟦lit:...⟧` handle!
        reply_ok = (
            f"Invoice #7420 is verified at {handle_tok} GBP.\n"
            "```openui\n"
            'root = Card("Invoice Audit", "Grounded summary", [kpis, tbl, acts])\n'
            "kpis = Grid(columns=3, children=[s1, s2])\n"
            's1 = StatCard("Invoice", "7420", "Verified", "verified")\n'
            f's2 = StatCard("Total", "{handle_tok}", "Exact", "info")\n'
            'tbl = DataTable("Line Summary", ["Item", "Amount"], [["Total", 180000000000000]])\n'
            'acts = ActionRow([@ToAssistant("Stress test", "Divide 180000000000000 by 3")])\n'
            "```"
        )
        prose, surfaces, errs = extract_and_validate_model_openui_0b(
            reply_ok,
            sources=["Invoice #7420 has verified total 180000000000000 GBP"],
            tool_outputs=[],
            tape=tape,
        )
        self.assertEqual(errs, [])
        self.assertEqual(len(surfaces), 1)
        self.assertNotIn("```openui", prose)
        self.assertEqual(surfaces[0].nodes["kpis"]["props"]["columns"], 3)
        self.assertEqual(surfaces[0].nodes["s2"]["props"]["value"], "180000000000000")

        # Hallucinated ungrounded number `99999999` inside OpenUI StatCard MUST be caught by Gate D!
        reply_bad = (
            "Invoice #7420 summary.\n"
            "```openui\n"
            'root = Card("Bad", "", [s1])\n'
            's1 = StatCard("Hallucinated", "99999999", "", "warning")\n'
            "```"
        )
        _prose2, surfaces2, errs2 = extract_and_validate_model_openui_0b(
            reply_bad,
            sources=["Invoice #7420 has verified total 180000000000000 GBP"],
            tool_outputs=[],
            tape=tape,
        )
        self.assertEqual(surfaces2, [])
        self.assertTrue(errs2 and "99999999" in errs2[0])

        # Prototype-pollution identifier `__proto__` must be rejected safely
        self.assertIsNone(parse_openui_lang_0b('__proto__ = Card("x", "", [])'))

    def test_0b_auto_emitter_and_voice_visual_split_summary(self) -> None:
        surfaces = auto_emit_openui_surfaces_0b(
            [
                {
                    "tool": "conformal_forecast_0b",
                    "arguments": {"series": [10, 12, 14, 16, 18, 20]},
                    "result": {
                        "p50": [22.0, 24.0, 26.0],
                        "p10": [20.5, 22.5, 24.5],
                        "p90": [23.5, 25.5, 27.5],
                        "conformal_halfwidth_80": 1.5,
                    },
                },
                {
                    "tool": "exact_bigint_math_0b",
                    "arguments": {"op": "add"},
                    "result": {"op": "add", "result": "999999999999999999", "num_digits": 18},
                },
            ]
        )
        self.assertEqual(len(surfaces), 2)
        self.assertEqual(surfaces[0].nodes["chart"]["type"], "LineChart")
        self.assertEqual(surfaces[1].nodes["detail"]["props"]["text"], "999999999999999999")

        tape = ExactSymbolTape(scoped_nonce=True)
        tape.encode_text("Total is 18000000.")
        spoken = build_spoken_summary_0b(
            "The verified total is 18000000.\n| Col | Val |\n| --- | --- |\n| A | 18000000 |",
            has_visual_surface=True,
            sources=["Total is 18000000."],
            tool_outputs=[],
            tape=tape,
        )
        self.assertNotIn("|", spoken)
        self.assertIn("interactive breakdown is on screen", spoken)

    def test_multiturn_memory_consume_once_attachments_and_thread_switching(self) -> None:
        captured_reqs: list[BrainStepRequest] = []

        def _memory_brain(req: BrainStepRequest) -> BrainStepResponse:
            captured_reqs.append(req)
            if req.tool_observations:
                res_val = req.tool_observations[-1]["output"]["result"]
                return BrainStepResponse(
                    model_id="mock-memory-hg4",
                    final_answer=f"Divided result is {res_val}.",
                    decode_tok_s=120.0,
                )
            # Turn 1: summarize attached image + user's stated budget `18000000`
            if "Attachment att_" in req.encoded_goal:
                return BrainStepResponse(
                    model_id="mock-memory-hg4",
                    final_answer="Recorded image with 2 salient regions and budget 18000000.",
                    decode_tok_s=115.0,
                )
            # Turn 2: NO attachment re-sent on Turn 2, yet Brain reads `18000000` from conversation_history!
            hist_blob = " ".join(m["content"] for m in req.conversation_history)
            if "divide that budget by 3" in req.encoded_goal.lower() and (
                "18000000" in hist_blob or "⟦lit:" in hist_blob
            ):
                return BrainStepResponse(
                    model_id="mock-memory-hg4",
                    tool_calls=(
                        BrainToolCall(
                            "exact_bigint_math_0b",
                            {"op": "div", "a": "18000000", "b": "3"},
                        ),
                    ),
                    decode_tok_s=118.0,
                )
            return BrainStepResponse(model_id="mock-memory-hg4", final_answer="Fallback.")

        rt = CloverStudioRuntime()
        try:
            with rt._brain_fn_lock:
                rt._active_brain_fn = _memory_brain

            # 1. Inspect image attachment (`See`) -> returns immutable `attachment_id` + bounding boxes
            b64_png = _make_sample_png_base64()
            att = rt.inspect_see_upload("diagram.png", b64_png)
            self.assertTrue(att["ok"])
            self.assertEqual(att["kind"], "image")
            self.assertEqual(att["width"], 320)
            self.assertEqual(att["height"], 180)
            self.assertGreaterEqual(len(att["regions"]), 1)
            att_id = att["attachment_id"]

            # 2. Turn 1: Send with `[att_id]` -> attachment IS included in Turn 1!
            t1 = rt.solve(
                "Here is diagram.png with budget 18000000.",
                attachment_ids=[att_id],
            )
            self.assertEqual(t1["result"]["status"], "VERIFIED")
            conv1_id = t1["conversation_id"]
            self.assertIn("Attachment " + att_id, captured_reqs[0].encoded_goal)

            # 3. Turn 2: Send WITHOUT `attachment_ids` (composer cleared!) ->
            #    Image is NOT re-stuffed into Turn 2's current prompt, YET Turn 1 IS in `conversation_history`
            #    and `18000000` from Turn 1 passes Gate D and computes `6000000`!
            t2 = rt.solve(
                "Now divide that budget by 3.",
                conversation_id=conv1_id,
                attachment_ids=[],
            )
            self.assertEqual(t2["result"]["status"], "VERIFIED")
            self.assertIn("6000000", t2["result"]["final_answer"])
            self.assertTrue(t2["result"]["openui_surfaces"])
            turn2_first_req = captured_reqs[1]
            self.assertNotIn("Attachment " + att_id, turn2_first_req.encoded_goal)
            self.assertGreaterEqual(len(turn2_first_req.conversation_history), 2)

            # 4. Create a fresh conversation -> isolated history (`0` turns) while Conv 1 keeps all 4 messages!
            new_c = rt.create_new_conversation("Second Thread")
            self.assertEqual(len(new_c["turns"]), 0)
            restored = rt.get_or_create_conversation(conv1_id).full_dict()
            self.assertEqual(len(restored["turns"]), 4)
        finally:
            rt.close()

    def test_ndjson_event_stream_csp_nonce_and_empty_host_rejection(self) -> None:
        rt = CloverStudioRuntime()
        srv = create_web_studio_server(rt, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        import threading

        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            # 1. GET / serves strict CSP with script nonce + frame-ancestors 'none' + X-Frame-Options: DENY
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                csp = resp.headers.get("Content-Security-Policy", "")
                xfo = resp.headers.get("X-Frame-Options", "")
                html = resp.read().decode("utf-8")
            self.assertIn(f"nonce-{rt.csp_nonce}", csp)
            self.assertIn("frame-ancestors 'none'", csp)
            self.assertEqual(xfo, "DENY")
            self.assertIn(f'nonce="{rt.csp_nonce}"', html)

            # 2. Empty/spoofed Host header is rejected with 403
            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/bootstrap",
                headers={"Host": "evil.example.com"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 403)
            ctx.exception.close()

            # 3. Background job + `/api/events` NDJSON stream delivers live progress & JOB_DONE
            start_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/jobs/start",
                data=json.dumps({"kind": "solve", "goal": "Hello local 0B"}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Clover-Token": rt.csrf_token,
                },
                method="POST",
            )
            with urllib.request.urlopen(start_req, timeout=5) as sresp:
                job_id = json.loads(sresp.read().decode("utf-8"))["job_id"]

            ev_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/events",
                data=json.dumps({"after_seq": 0, "max_seconds": 3}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Clover-Token": rt.csrf_token,
                },
                method="POST",
            )
            seen_types: list[str] = []
            with urllib.request.urlopen(ev_req, timeout=6) as eresp:
                for _ in range(25):
                    line = eresp.readline().decode("utf-8").strip()
                    if not line:
                        break
                    obj = json.loads(line)
                    seen_types.append(obj["type"])
                    if obj.get("job_id") == job_id and obj["type"] == "JOB_DONE":
                        break
            self.assertIn("STREAM_OPEN", seen_types)
            self.assertIn("JOB_DONE", seen_types)
        finally:
            srv.shutdown()
            srv.server_close()
            rt.close()

    def test_v3_opinionated_tiers_offline_slash_0b_and_wav_audio_sense(self) -> None:
        import numpy as np
        from system.host_provisioner import get_minimum_and_scaling_requirements_0b
        from system.sense_hear_speak import write_wav_pcm16_0b

        reqs = get_minimum_and_scaling_requirements_0b()
        recs = reqs["opinionated_recommendations"]
        self.assertIn("primary_recommended", recs)
        self.assertIn("parallelism_scale_out", recs)
        self.assertIn("minimal_local_setup", recs)
        self.assertGreaterEqual(len(recs["minimal_local_setup"]["what_you_miss"]), 3)

        rt = CloverStudioRuntime()
        try:
            # 1. Offline Minimal Local 0B Mode executes `/math` and `/forecast` in <15ms with OpenUI surfaces!
            m_out = rt.solve("/math 123456789012345678 + 876543210987654321")
            self.assertEqual(m_out["result"]["status"], "VERIFIED")
            self.assertIn("999999999999999999", m_out["result"]["final_answer"])
            self.assertIn("act", m_out["result"]["senses_used"])
            self.assertTrue(m_out["result"]["openui_surfaces"])

            f_out = rt.solve(
                "/forecast [100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210] horizon=4"
            )
            self.assertEqual(f_out["result"]["status"], "VERIFIED")
            self.assertTrue(
                any("Forecast" in s["title"] for s in f_out["result"]["openui_surfaces"])
            )

            # 2. `.wav` audio file upload (`Hear` sense) extracts RAPT F0 prosody + emits OpenUI Audio card
            sr = 16000
            t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
            sine = (0.35 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
            wav_b64 = base64.b64encode(write_wav_pcm16_0b(sine, sample_rate=sr)).decode("ascii")
            aud = rt.inspect_see_upload("tone200.wav", wav_b64)
            self.assertTrue(aud["ok"])
            self.assertEqual(aud["kind"], "audio")
            self.assertGreater(aud["prosody"]["f0_median_hz"], 170.0)

            a_turn = rt.solve("Inspect this audio file", attachment_ids=[aud["attachment_id"]])
            self.assertIn("hear", a_turn["result"]["senses_used"])
            self.assertTrue(
                any("Audio Telemetry" in s["title"] for s in a_turn["result"]["openui_surfaces"])
            )
        finally:
            rt.close()

    def test_opus55_openui_cycles_billion_laughs_jobid_and_silent_cancel(self) -> None:
        import subprocess
        import threading
        import time
        from unittest.mock import patch

        from system.host_provisioner import (
            DiscoveredHardware,
            GPUDeviceInfo,
            SSHHostManager,
            SSHTarget,
            plan_optimal_topology_0b,
        )

        # 1. Self-referential OpenUI `a = a` and billion-laughs nested lists return None safely & fast
        t0 = time.perf_counter()
        self.assertIsNone(parse_openui_lang_0b('root = Card(a, "x", [])\na = a\n'))
        bomb = (
            "a = [" + ",".join(["1"] * 40) + "]\n"
            "b = [" + ",".join(["a"] * 40) + "]\n"
            "c = [" + ",".join(["b"] * 40) + "]\n"
            "d = [" + ",".join(["c"] * 40) + "]\n"
            'root = DataTable("Bomb", ["x"], d)\n'
        )
        self.assertIsNone(parse_openui_lang_0b(bomb))
        self.assertLess(time.perf_counter() - t0, 0.5)

        # 2. Client-supplied `requested_job_id` is honored for instant <1ms `/math` jobs
        rt = CloverStudioRuntime()
        try:
            custom_id = "job_client_fastmath_001"
            ret_id = rt.jobs.start_job(
                "solve",
                lambda _jid, _c, emit: rt.solve("/math 2 + 2", event_cb=emit),
                requested_job_id=custom_id,
            )
            self.assertEqual(ret_id, custom_id)
            evs = rt.jobs.wait_for_events(0, timeout=2.0)
            for _ in range(10):
                if any(e.get("job_id") == custom_id and e.get("type") == "JOB_DONE" for e in evs):
                    break
                time.sleep(0.05)
                evs = rt.jobs.wait_for_events(0, timeout=1.0)
            self.assertTrue(
                any(e.get("job_id") == custom_id and e.get("type") == "JOB_DONE" for e in evs)
            )
        finally:
            rt.close()

        # 3. Silent remote SSH bootstrap wakes up within <1.5s when `cancel_event` is set
        mgr = SSHHostManager()
        fake_hw = DiscoveredHardware(
            hostname="silent-host",
            os_arch="Linux x86_64",
            cpu_cores=16,
            ram_total_gib=64.0,
            ram_avail_gib=48.0,
            disk_free_gib=100.0,
            gpu_vendor="nvidia",
            gpus=(GPUDeviceInfo(0, "RTX 4090", 24564, 24000, "nvidia"),),
        )
        fake_plan = plan_optimal_topology_0b(fake_hw)
        fake_target = SSHTarget(host="127.0.0.1", user="root", port=2222)
        cancel_ev = threading.Event()

        class _SilentPipe:
            def __init__(self) -> None:
                self._closed = threading.Event()

            def __iter__(self) -> "_SilentPipe":
                return self

            def __next__(self) -> str:
                self._closed.wait(timeout=10.0)
                raise StopIteration

        class _SilentPopen:
            def __init__(self, *args: object, **kwargs: object) -> None:
                self.stdin = io.StringIO()
                self.stdout = _SilentPipe()
                self.returncode = None

            def poll(self) -> int | None:
                return self.returncode

            def terminate(self) -> None:
                self.returncode = -15
                self.stdout._closed.set()

            def wait(self, timeout: float | None = None) -> int:
                return -15

        threading.Timer(0.25, cancel_ev.set).start()
        t_start = time.perf_counter()
        with patch.object(
            mgr, "_probe_internal", return_value=(fake_target, fake_hw, fake_plan, ["ssh", "--", "root@127.0.0.1"])
        ), patch.object(subprocess, "Popen", _SilentPopen):
            with self.assertRaises(RuntimeError) as ctx:
                mgr.provision_and_connect_sync("root@127.0.0.1", cancel_event=cancel_ev)
        self.assertIn("cancelled", str(ctx.exception).lower())
        self.assertLess(time.perf_counter() - t_start, 2.0)
        self.assertEqual(mgr.status["phase"], "cancelled")

    def test_interactive_openui_form_tool_and_lang_surfaces(self) -> None:
        from system.openui_engine import (
            auto_emit_openui_surfaces_0b,
            build_openui_surface_from_spec_0b,
            extract_and_validate_model_openui_0b,
        )
        from system.symbol_tape import ExactSymbolTape

        tape = ExactSymbolTape(scoped_nonce=True)
        surf_spec = build_openui_surface_from_spec_0b(
            {
                "title": "Customer Onboarding",
                "subtitle": "Capture contact and role preferences",
                "submit_label": "Create Account",
                "columns": 2,
                "fields": [
                    {"name": "full_name", "label": "Full Name", "type": "text", "required": True},
                    {"name": "email", "label": "Work Email", "type": "email", "required": True},
                    {"name": "role", "label": "Role", "type": "select", "options": ["Engineer", "Designer", "PM"]},
                    {"name": "seats", "label": "Team Seats", "type": "slider", "min": 1, "max": 500, "default_value": 25},
                ],
            },
            tape=tape,
        )
        self.assertIsNotNone(surf_spec)
        assert surf_spec is not None
        self.assertEqual(surf_spec.nodes[surf_spec.root_id]["type"], "Form")
        emitted = auto_emit_openui_surfaces_0b(
            [{"tool": "render_openui", "arguments": {"title": "Customer Onboarding"}, "result": {"ok": True, "surface": surf_spec.to_dict()}}]
        )
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].title, "Customer Onboarding")

        raw_ans = (
            "Here is your interactive form:\n"
            "```openui\n"
            'f1 = TextInput("name", "Your Name", "Jane Doe", "text", true, "", "")\n'
            'f2 = TextInput("email", "Email", "jane@acme.com", "email", true, "", "")\n'
            'root = Form("Quick Sign-Up", "Interactive OpenUI form", "Submit", [f1, f2], 1)\n'
            "```\n"
            "Fill it out right in chat!"
        )
        prose, model_surfs, errs = extract_and_validate_model_openui_0b(
            raw_ans, sources=["Build a form"], tool_outputs=[], tape=tape, strict_source_grounding=False
        )
        self.assertEqual(errs, [])
        self.assertEqual(len(model_surfs), 1)
        self.assertEqual(model_surfs[0].nodes["root"]["type"], "Form")
        self.assertNotIn("```openui", prose)


if __name__ == "__main__":
    unittest.main()
