"""Automated test-suite for the Clover HG4 Fusion Gateway (Phase 1a).

    python clover-ai-system\\src\\tools\\hg4-fusion-gateway\\test_hg4_fusion_gateway.py

Runs fully offline against deterministic mock engines, plus a real `liblfm3_hg4_engine.dll` smoke test when the
native library and `%USERPROFILE%\\CloverAI\\data\\omni\\hg4` weights are present.
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
import time
import unittest
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import backends as B  # noqa: E402
import fusion_router as FR  # noqa: E402
import gateway as G  # noqa: E402
import tool_grammar as tg  # noqa: E402

BASH_TOOL = {"type": "function", "function": {
    "name": "bash", "description": "Run a shell command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"},
                                                    "timeout": {"type": "integer"}},
                   "required": ["command"]}}}
WRITE_TOOL = {"type": "function", "function": {
    "name": "write", "description": "Write a file",
    "parameters": {"type": "object", "properties": {
        "filePath": {"type": "string"}, "content": {"type": "string"},
        "overwrite": {"type": "boolean"}, "lines": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "mode": {"type": "string", "enum": ["create", "append"]}},
        "required": ["filePath", "content"]}}}
TOOLS = [BASH_TOOL, WRITE_TOOL]
REPO_SYSTEM = "You are OpenCode, an agentic coding assistant.\n" + "".join(
    f"src/module_{i}.py: def handler_{i}(x): return x * {i}\n" for i in range(150))


def mock_router() -> FR.FusionRouter:
    return FR.FusionRouter(B.build_backends("mock"))


# ====================================================================================================================
class TestToolGrammar(unittest.TestCase):
    def test_render_prompt_json_and_xml(self):
        j = tg.render_tool_system_prompt(TOOLS, "auto", style="json")
        x = tg.render_tool_system_prompt(TOOLS, "required", style="xml")
        self.assertIn("<tools>", j)
        self.assertIn('{"name": <function-name>, "arguments": <args-json-object>}', j)
        self.assertIn("<function=example_function_name>", x)
        self.assertIn("MUST call at least one function", x)
        self.assertEqual(tg.render_tool_system_prompt(TOOLS, "none"), "")
        forced = tg.render_tool_system_prompt(TOOLS, {"type": "function", "function": {"name": "write"}})
        self.assertIn('"name": "write"', forced)
        self.assertNotIn('"name": "bash"', forced)

    def test_five_gnarly_malformed_tool_outputs(self):
        gnarly = [
            # 1. trailing commas + single quotes + Python literals + snake_case key + string-typed numbers
            ("<tool_call>\n{'name': 'write', 'arguments': {'file_path': 'a.py', 'content': 'x = 1', "
             "'overwrite': True, 'lines': '42',},}\n</tool_call>",
             {"filePath": "a.py", "content": "x = 1", "overwrite": True, "lines": 42}),
            # 2. raw newlines + unescaped double quotes inside a code string
            ('<tool_call>\n{"name": "write", "arguments": {"filePath": "hello.py", "content": "def hi():\n'
             '    print("hello, world")\n    return {"ok": True}\n"}}\n</tool_call>',
             {"filePath": "hello.py", "content": 'def hi():\n    print("hello, world")\n    return {"ok": True}\n'}),
            # 3. truncated: missing closing braces and </tool_call>
            ('Let me run the build.\n<tool_call>\n{"name": "bash", "arguments": {"command": "lake build", '
             '"timeout": 120',
             {"command": "lake build", "timeout": 120}),
            # 4. XML function/parameter tags with JSON-typed values needing coercion
            ("<function=write>\n<parameter=filePath>\nsrc/x.ts\n</parameter>\n<parameter=content>\n"
             "const a = {b: 1};\n</parameter>\n<parameter=overwrite>\nyes\n</parameter>\n<parameter=tags>\n"
             '["ts", "gen"]\n</parameter>\n<parameter=mode>\nAPPEND\n</parameter>\n</function>',
             {"filePath": "src/x.ts", "content": "const a = {b: 1};", "overwrite": True,
              "tags": ["ts", "gen"], "mode": "append"}),
            # 5. arguments as a stringified, glitchy JSON blob + unquoted keys + missing comma, fenced
            ('```json\n{"name": "Bash", "arguments": "{command: \'pytest -q tests/\' timeout: 30.0}"}\n```',
             {"command": "pytest -q tests/", "timeout": 30}),
        ]
        for raw, expected in gnarly:
            with self.subTest(raw=raw[:40]):
                res = tg.parse_tool_calls(raw, TOOLS)
                self.assertTrue(res.all_valid, res.problems)
                calls = res.openai_tool_calls()
                self.assertEqual(len(calls), 1)
                self.assertTrue(calls[0]["id"].startswith("call_"))
                self.assertEqual(calls[0]["type"], "function")
                args = json.loads(calls[0]["function"]["arguments"])  # always valid JSON
                self.assertEqual(args, expected)
        self.assertEqual(tg.parse_tool_calls(gnarly[2][0], TOOLS).content, "Let me run the build.")

    def test_json_repair_edge_cases(self):
        self.assertEqual(tg.repair_json('{"a": , "b": 2}'), {"a": None, "b": 2})
        self.assertEqual(tg.repair_json('{"k": "v"} trailing {'), {"k": "v"})
        self.assertEqual(tg.repair_json("{path: src/main.py, n: [1 2 3,],}"), {"path": "src/main.py", "n": [1, 2, 3]})
        self.assertEqual(tg.repair_json('{"code": "if x == "y":\n    f("a", b)\n"}'),
                         {"code": 'if x == "y":\n    f("a", b)\n'})
        with self.assertRaises(tg.JsonRepairError):
            tg.repair_json("no json here")

    def test_schema_validation_and_unknown_tools(self):
        res = tg.parse_tool_calls('<tool_call>{"name": "write", "arguments": {"content": "x"}}</tool_call>', TOOLS)
        self.assertFalse(res.all_valid)
        self.assertEqual(res.openai_tool_calls(), [])
        self.assertIn("missing required parameter 'filePath'", " ".join(res.problems))
        res2 = tg.parse_tool_calls('<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>', TOOLS)
        self.assertIn("unknown tool 'rm_rf'", res2.errors)
        plain = tg.parse_tool_calls("Just an answer with {braces}.", TOOLS)
        self.assertEqual(plain.tool_calls, [])
        self.assertEqual(plain.content, "Just an answer with {braces}.")

    def test_multiple_calls_hermes(self):
        raw = ('<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>\n'
               '<tool_call>\n{"name": "bash", "arguments": {"command": "pwd"}}\n</tool_call>')
        calls = tg.parse_tool_calls(raw, TOOLS).openai_tool_calls()
        self.assertEqual([json.loads(c["function"]["arguments"])["command"] for c in calls], ["ls", "pwd"])
        self.assertEqual([c["index"] for c in calls], [0, 1])


# ====================================================================================================================
class TestPrefixCache(unittest.TestCase):
    def _turn1(self, be):
        msgs = [{"role": "system", "content": REPO_SYSTEM}, {"role": "user", "content": "MOCK_CALL_BASH build it"}]
        r1 = be.generate(msgs, TOOLS, "auto", B.GenParams(max_tokens=200))
        parsed = tg.parse_tool_calls(r1.text, TOOLS)
        calls = parsed.openai_tool_calls()
        be.remember_assistant(parsed.content, calls, r1.gen_ids)
        return msgs, r1, calls

    def test_tool_result_append_zero_reprefill(self):
        for mid in ("clover-35b-a3b", "nemotron-3.5-super-vl", "lfm3-omni-2b"):
            with self.subTest(model=mid):
                be = B.make_mock_backend(mid)
                eng = be.engine
                msgs, r1, calls = self._turn1(be)
                self.assertEqual(r1.cached_tokens, 0)
                self.assertGreater(r1.prompt_tokens, 3000)
                cached_before = list(be.last_cached_ids)
                fed_before, resets_before = eng.total_fed, eng.resets
                msgs2 = msgs + [{"role": "assistant", "content": "", "tool_calls": calls},
                                {"role": "tool", "tool_call_id": calls[0]["id"], "content": "Build OK: 0 errors"}]
                r2 = be.generate(msgs2, TOOLS, "auto", B.GenParams(max_tokens=200))
                prompt2 = be.build_prompt_ids(msgs2, TOOLS, "auto")
                self.assertEqual(prompt2[:len(cached_before)], cached_before)  # strict token-level extension
                self.assertEqual(r2.cached_tokens, len(cached_before))
                self.assertEqual(r2.prefill_tokens, r2.prompt_tokens - len(cached_before))
                self.assertLess(r2.prefill_tokens, 120)
                self.assertEqual(eng.resets, resets_before)  # zero re-prefill of the 3K+ token repo prefix
                # eos-terminated: every sampled token was fed exactly once, nothing else was re-fed
                self.assertEqual(r2.finish_reason, "stop")
                self.assertEqual(eng.total_fed - fed_before, r2.prefill_tokens + r2.completion_tokens)
                self.assertIn("observed tool result: Build OK", r2.text)

    def test_divergent_prefix_resets_recurrent_models(self):
        be = B.make_mock_backend("clover-35b-a3b")
        msgs, r1, _ = self._turn1(be)
        resets = be.engine.resets
        edited = [{"role": "system", "content": REPO_SYSTEM.replace("handler_3(", "handler_three(")},
                  {"role": "user", "content": "hello"}]
        r2 = be.generate(edited, TOOLS, "auto", B.GenParams(max_tokens=50))
        self.assertEqual(r2.cached_tokens, 0)
        self.assertEqual(r2.prefill_tokens, r2.prompt_tokens)
        self.assertEqual(be.engine.resets, resets + 1)

    def test_omni_truncates_to_lcp(self):
        be = B.make_mock_backend("lfm3-omni-2b")
        msgs = [{"role": "system", "content": REPO_SYSTEM}, {"role": "user", "content": "first question"}]
        be.generate(msgs, None, None, B.GenParams(max_tokens=50))
        resets = be.engine.resets
        r2 = be.generate(msgs[:1] + [{"role": "user", "content": "second question"}], None, None,
                         B.GenParams(max_tokens=50))
        self.assertGreater(r2.cached_tokens, 3000)  # cache_truncate(lcp) keeps the shared system prefix
        self.assertLess(r2.prefill_tokens, 40)
        self.assertEqual(be.engine.resets, resets)
        self.assertEqual(be.engine.state, be.last_cached_ids)

    def test_identical_prompt_reuses_logits(self):
        be = B.make_mock_backend("clover-35b-a3b")
        msgs = [{"role": "user", "content": "MOCK_CALL_BASH x"}]
        be.generate(msgs, TOOLS, "auto", B.GenParams(max_tokens=1))
        r = be.generate(msgs, TOOLS, "auto", B.GenParams(max_tokens=1))
        self.assertEqual((r.cached_tokens, r.prefill_tokens), (r.prompt_tokens, 0))

    def test_concurrent_requests_serialize(self):
        be = B.make_mock_backend("clover-35b-a3b")
        eng = be.engine
        state = {"active": 0, "max": 0}
        lock = threading.Lock()
        orig = eng.feed

        def guarded(ids):
            with lock:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
            time.sleep(0.0005)
            try:
                return orig(ids)
            finally:
                with lock:
                    state["active"] -= 1
        eng.feed = guarded
        errors = []

        def worker(i):
            try:
                r = be.generate([{"role": "user", "content": f"subagent {i}"}], None, None, B.GenParams(max_tokens=40))
                if f"subagent {i}" not in r.text:
                    errors.append(r.text)
            except Exception as exc:  # pragma: no cover
                errors.append(repr(exc))
        ths = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(state["max"], 1)


# ====================================================================================================================
class TestFusionRouter(unittest.TestCase):
    def setUp(self):
        self.r = mock_router()

    def _conv_with_tool(self, tool_output):
        return [{"role": "system", "content": "Lean 4 prover agent."},
                {"role": "user", "content": "Prove add_comm."},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "bash", "arguments": '{"command": "lake build"}'}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": tool_output}]

    def test_cascade_escalates_only_on_objective_failure(self):
        fail = self.r.complete({"model": "clover-fusion-high", "tools": TOOLS,
                                "messages": self._conv_with_tool("Main.lean:4:2: error: unsolved goals\n⊢ a + b = b + a")})
        self.assertEqual(fail.telemetry["served_by"], "nemotron-3.5-super-vl")
        self.assertEqual(fail.telemetry["escalations"], 1)
        self.assertEqual(fail.telemetry["escalation_reason"], "tool_failure")
        self.assertIn("error:", fail.telemetry["escalation_marker"])
        ok = self.r.complete({"model": "clover-fusion-high", "tools": TOOLS,
                              "messages": self._conv_with_tool("Build completed successfully. 0 errors, 12 passed.")})
        self.assertEqual(ok.telemetry["served_by"], "clover-35b-a3b")
        self.assertEqual(ok.telemetry["escalations"], 0)
        # an old failure followed by a new user turn is not a trailing tool failure
        later = self._conv_with_tool("error: unsolved goals") + [{"role": "user", "content": "Thanks, now explain."}]
        c = self.r.complete({"model": "clover-fusion-high", "messages": later})
        self.assertEqual(c.telemetry["served_by"], "clover-35b-a3b")
        self.assertIsNone(FR.objective_failure(self._conv_with_tool("I am not confident about this proof.")))
        for marker in ("Traceback (most recent call last):\n  File", "FAILED tests/test_x.py::test_a", "2 failed, 3 passed"):
            self.assertIsNotNone(FR.objective_failure(self._conv_with_tool(marker)), marker)

    def test_cascade_escalates_on_invalid_tool_call_after_retry(self):
        c = self.r.complete({"model": "clover-fusion-high", "tools": TOOLS,
                             "messages": [{"role": "user", "content": "MOCK_BAD_TOOL_STUBBORN run the build"}]})
        self.assertEqual(c.telemetry["escalation_reason"], "invalid_tool_call_after_retry")
        self.assertEqual(c.telemetry["served_by"], "nemotron-3.5-super-vl")
        self.assertEqual(c.finish_reason, "tool_calls")
        self.assertEqual(json.loads(c.tool_calls[0]["function"]["arguments"]), {"command": "lake build"})

    def test_direct_model_retry_fixes_invalid_tool_call(self):
        c = self.r.complete({"model": "clover-35b-a3b", "tools": TOOLS,
                             "messages": [{"role": "user", "content": "MOCK_BAD_TOOL go"}]})
        self.assertEqual(c.telemetry["tool_call_retries"], 1)
        self.assertEqual(c.finish_reason, "tool_calls")
        self.assertEqual(len(c.telemetry["steps"]), 2)

    def test_goldfish_token_cap_and_structure(self):
        c = self.r.complete({"model": "clover-egm-goldfish", "max_tokens": 4000,
                             "messages": [{"role": "user", "content": "Review this diff MOCK_LONG"}]})
        self.assertLessEqual(c.usage["completion_tokens"], 400)
        self.assertEqual(c.finish_reason, "length")
        self.assertEqual(c.telemetry["max_tokens_cap"], 400)
        obj = json.loads(c.content)
        self.assertEqual(obj["verdict"], "non-veto")
        self.assertIsInstance(obj["findings"], list)
        self.assertEqual(c.telemetry["served_by"], "clover-35b-a3b")

    def test_standard_routing(self):
        triv = self.r.complete({"model": "clover-fusion-standard",
                                "messages": [{"role": "user", "content": "Format this list as bullets: a, b, c"}]})
        self.assertEqual(triv.telemetry["served_by"], "lfm3-omni-2b")
        code = self.r.complete({"model": "clover-fusion-standard", "tools": TOOLS,
                                "messages": [{"role": "user", "content": "Fix the bug in parser.py"}]})
        self.assertEqual(code.telemetry["served_by"], "clover-35b-a3b")

    def test_critique_audit_and_revise(self):
        flawed = self.r.complete({"model": "clover-fusion-max",
                                  "messages": [{"role": "user", "content": "Sum 1..n in Python (BUG expected)"}]})
        self.assertTrue(flawed.telemetry["audit"]["flaw"])
        self.assertEqual([s["role"] for s in flawed.telemetry["steps"]], ["draft", "auditor", "revise"])
        self.assertLessEqual(flawed.telemetry["steps"][1]["completion_tokens"], FR.AUDITOR_MAX_TOKENS)
        self.assertIn("revised answer", flawed.content)
        clean = self.r.complete({"model": "clover-fusion-max",
                                 "messages": [{"role": "user", "content": "Explain list comprehensions"}]})
        self.assertFalse(clean.telemetry["audit"]["flaw"])
        self.assertEqual([s["role"] for s in clean.telemetry["steps"]], ["draft", "auditor"])

    def test_elephant_and_aliases(self):
        e = self.r.complete({"model": "clover-egm-elephant", "messages": [{"role": "user", "content": "Write a spec"}]})
        self.assertEqual(e.telemetry["served_by"], "nemotron-3.5-super-vl")
        k = self.r.complete({"model": "kimi-k3.1-pro", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(k.telemetry["served_by"], "kimi-k3")
        with self.assertRaises(FR.RouterError):
            self.r.complete({"model": "gpt-9", "messages": [{"role": "user", "content": "hi"}]})


# ====================================================================================================================
class TestGatewayHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.router = mock_router()
        cls.srv, cls.th = G.serve_in_thread(cls.router)
        cls.port = cls.srv.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.th.join(timeout=5)

    def _req(self, method, path, body=None, raw=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
            conn.request(method, path, body=data, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            payload = resp.read().decode("utf-8")
            return resp.status, resp.getheader("Content-Type"), payload
        finally:
            conn.close()

    def _sse(self, body):
        status, ctype, payload = self._req("POST", "/v1/chat/completions", dict(body, stream=True))
        self.assertEqual(status, 200)
        self.assertTrue(ctype.startswith("text/event-stream"))
        events = [ln[len("data: "):] for ln in payload.split("\n") if ln.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        return [json.loads(e) for e in events[:-1]]

    def test_health_and_models(self):
        st, _, p = self._req("GET", "/health")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(p)["status"], "ok")
        st, _, p = self._req("GET", "/v1/models")
        ids = {m["id"] for m in json.loads(p)["data"]}
        for want in ("lfm3-omni-2b", "clover-35b-a3b", "nemotron-3.5-super-vl", "kimi-k3", "kimi-k3.1-pro",
                     "clover-fusion-standard", "clover-fusion-high", "clover-fusion-max",
                     "clover-egm-elephant", "clover-egm-goldfish"):
            self.assertIn(want, ids)
        st, _, p = self._req("GET", "/v1/models/clover-fusion-high")
        self.assertEqual(json.loads(p)["x_clover"]["virtual"], True)

    def test_non_streaming_completion(self):
        st, _, p = self._req("POST", "/v1/chat/completions", {
            "model": "nemotron-3.5-super-vl", "messages": [{"role": "user", "content": "Hello there"}],
            "temperature": 0, "max_completion_tokens": 64})
        self.assertEqual(st, 200)
        d = json.loads(p)
        self.assertEqual(d["object"], "chat.completion")
        self.assertEqual(d["choices"][0]["message"]["content"], "[nemotron-3.5-super-vl] Hello there")
        self.assertEqual(d["choices"][0]["finish_reason"], "stop")
        self.assertGreater(d["usage"]["prompt_tokens"], 0)
        self.assertIn("x_clover_telemetry", d)

    def test_max_tokens_and_stop(self):
        st, _, p = self._req("POST", "/v1/chat/completions", {
            "model": "clover-35b-a3b", "messages": [{"role": "user", "content": "MOCK_LONG"}], "max_tokens": 10})
        d = json.loads(p)
        self.assertEqual(d["usage"]["completion_tokens"], 10)
        self.assertEqual(d["choices"][0]["finish_reason"], "length")
        st, _, p = self._req("POST", "/v1/chat/completions", {
            "model": "clover-35b-a3b", "messages": [{"role": "user", "content": "alpha STOPHERE beta"}],
            "stop": ["STOP"]})
        self.assertEqual(json.loads(p)["choices"][0]["message"]["content"], "[clover-35b-a3b] alpha")

    def test_streaming_content(self):
        body = {"model": "lfm3-omni-2b", "messages": [{"role": "user", "content": "stream me please"}]}
        chunks = self._sse(body)
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
        self.assertEqual(text, "[lfm3-omni-2b] stream me please")
        self.assertGreater(sum(1 for c in chunks if c["choices"] and c["choices"][0]["delta"].get("content")), 3)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertIn("x_clover_telemetry", chunks[-1])

    def test_streaming_tool_calls(self):
        chunks = self._sse({"model": "clover-35b-a3b", "tools": TOOLS, "tool_choice": "auto",
                            "stream_options": {"include_usage": True},
                            "messages": [{"role": "user", "content": 'MOCK_TOOL_RAW: Writing now.\n<tool_call>\n'
                                          '{"name": "write", "arguments": {"filePath": "a.py", "content": '
                                          '"print("x")\n",}}\n</tool_call>'}]})
        content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
        self.assertEqual(content, "Writing now.")
        self.assertNotIn("<tool_call>", content)
        tc_deltas = [tc for c in chunks if c["choices"] for tc in c["choices"][0]["delta"].get("tool_calls") or []]
        self.assertTrue(tc_deltas[0]["id"].startswith("call_"))
        self.assertEqual(tc_deltas[0]["function"]["name"], "write")
        args = "".join(t["function"].get("arguments") or "" for t in tc_deltas)
        self.assertEqual(json.loads(args), {"filePath": "a.py", "content": 'print("x")\n'})
        finals = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
        self.assertEqual(finals[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertIn("usage", chunks[-1])

    def test_lcp_over_http_and_telemetry(self):
        msgs = [{"role": "system", "content": REPO_SYSTEM}, {"role": "user", "content": "MOCK_CALL_BASH build"}]
        st, _, p = self._req("POST", "/v1/chat/completions", {"model": "clover-fusion-high", "tools": TOOLS,
                                                               "messages": msgs})
        d1 = json.loads(p)
        msg = d1["choices"][0]["message"]
        self.assertEqual(d1["choices"][0]["finish_reason"], "tool_calls")
        t1 = d1["x_clover_telemetry"]["steps"][0]
        msgs2 = msgs + [msg, {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": "ok: 0 errors"}]
        st, _, p = self._req("POST", "/v1/chat/completions", {"model": "clover-fusion-high", "tools": TOOLS,
                                                               "messages": msgs2})
        t2 = json.loads(p)["x_clover_telemetry"]
        step = t2["steps"][0]
        self.assertEqual(step["model"], "clover-35b-a3b")
        self.assertEqual(step["cached_tokens"], t1["prompt_tokens"] + t1["completion_tokens"])
        self.assertLess(step["prefill_tokens"], 120)
        self.assertGreater(t2["prefill_cache_hit_pct"], 95.0)
        self._req("POST", "/v1/chat/completions", {"model": "clover-fusion-high",
                                                    "messages": msgs2[:-1] + [{"role": "tool", "content": "FAILED (errors=1)"}]})
        st, _, p = self._req("GET", "/v1/telemetry")
        tel = json.loads(p)
        self.assertGreaterEqual(tel["cascade"]["escalations"], 1)
        self.assertGreater(tel["totals"]["prefill_cache_hit_pct"], 0)
        self.assertIn("decode_tokens_per_sec", tel["totals"])

    def test_errors(self):
        st, _, p = self._req("POST", "/v1/chat/completions", {"model": "nope", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(st, 404)
        self.assertIn("error", json.loads(p))
        st, _, _ = self._req("POST", "/v1/chat/completions", raw=b"{not json")
        self.assertEqual(st, 400)
        st, _, _ = self._req("POST", "/v1/chat/completions", {"model": "clover-35b-a3b", "messages": []})
        self.assertEqual(st, 400)
        st, _, _ = self._req("GET", "/v1/nothing")
        self.assertEqual(st, 404)

    def test_economizer_skills_and_output_budget(self):
        ext_tools = list(TOOLS) + [
            {"type": "function", "function": {"name": "webfetch", "description": "Fetch web URL over HTTP", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
            {"type": "function", "function": {"name": "todowrite", "description": "Manage todo items", "parameters": {"type": "object", "properties": {}, "required": []}}},
        ]
        msgs = [
            {"role": "system", "content": "Local workspace assistant."},
            {"role": "user", "content": "Read local Demo.lean"},
        ]
        for k in range(1, 4):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{k}", "type": "function", "function": {"name": "webfetch", "arguments": "{\"url\":\"http://x\"}"}}]})
            # Deliberately omit `name` on role="tool" to match real OpenCode / @ai-sdk/openai-compatible payloads
            msgs.append({"role": "tool", "tool_call_id": f"c{k}", "content": "Error: 404 Not Found\n" + ("X" * 4000)})

        # Default-on check (no x_clover_* body flags required)
        st, _, p = self._req("POST", "/v1/chat/completions", {
            "model": "lfm3-omni-2b",
            "messages": msgs,
            "tools": ext_tools,
        })
        self.assertEqual(st, 200)
        tel = json.loads(p)["x_clover_telemetry"]
        self.assertTrue(tel["economizer"]["loop_detected"])
        self.assertEqual(tel["economizer"]["blocked_tool"], "webfetch")
        self.assertIn("webfetch", tel["economizer"]["dropped"])
        self.assertGreaterEqual(tel["output_budget_trimmed"], 3)
        self.assertIn("lean4-mathlib-proving", tel["skills_indexed"])

        # Consecutive-reset check: a succeeding tool call resets the streak so later turns are NOT falsely blocked
        msgs_reset = list(msgs) + [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c_ok", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]},
            {"role": "tool", "tool_call_id": "c_ok", "content": "Demo.lean"},
        ]
        st2, _, p2 = self._req("POST", "/v1/chat/completions", {
            "model": "lfm3-omni-2b",
            "messages": msgs_reset,
            "tools": ext_tools,
        })
        self.assertEqual(st2, 200)
        self.assertFalse(json.loads(p2)["x_clover_telemetry"]["economizer"]["loop_detected"])

    def test_kimi_xtml_output_parser(self):
        raw = (
            "Need to triage ELF.<|close|>think<|sep|>"
            "<|open|>response<|sep|>Checking ELF header.<|close|>response<|sep|>"
            '<|open|>tools<|sep|><|open|>call tool="rea_binary_triage" index="1"<|sep|>'
            '<|open|>argument key="binary_path" type="string"<|sep|>/tmp/sample.elf<|close|>argument<|sep|>'
            '<|open|>argument key="limit" type="number"<|sep|>42<|close|>argument<|sep|>'
            '<|open|>argument key="verbose" type="boolean"<|sep|>true<|close|>argument<|sep|>'
            "<|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>"
        )
        t_spec = [{
            "type": "function",
            "function": {
                "name": "rea_binary_triage",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "binary_path": {"type": "string"},
                        "limit": {"type": "integer"},
                        "verbose": {"type": "boolean"},
                    },
                    "required": ["binary_path"],
                },
            },
        }]
        converted = B.parse_kimi_xtml_output(raw)
        pr = tg.parse_tool_calls(converted, t_spec)
        self.assertEqual(pr.content.strip(), "Checking ELF header.")
        self.assertEqual(len(pr.tool_calls), 1)
        self.assertEqual(pr.tool_calls[0].name, "rea_binary_triage")
        self.assertEqual(pr.tool_calls[0].arguments, {"binary_path": "/tmp/sample.elf", "limit": 42, "verbose": True})
        # Unclosed `<think>` truncation must never leak raw chain-of-thought into content
        self.assertEqual(B.parse_kimi_xtml_output("<|open|>think<|sep|>internal reasoning cut off"), "")

    def test_prefix_scoped_splice_and_clean_slate_guards(self):
        # Prefix-scoped `assistant_signature` isolates distinct sessions with identical assistant replies
        sig_a = B.assistant_signature("Done.", None, [{"role": "user", "content": "Session A secret"}])
        sig_b = B.assistant_signature("Done.", None, [{"role": "user", "content": "Session B other"}])
        self.assertNotEqual(sig_a, sig_b)
        # Clean-slate escalation strips failed non-tool drafts while never removing user context
        from fusion_router import FusionRouter
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "solve task"},
            {"role": "assistant", "content": "broken_draft_1"},
            {"role": "tool", "content": "error: failed"},
        ]
        cleaned, stripped = FusionRouter._clean_slate_escalation_messages(msgs, tools_active=False)
        self.assertTrue(stripped)
        self.assertEqual([m["role"] for m in cleaned], ["system", "user"])
        # If no user message precedes the assistant draft, never strip down to `[system]` only
        no_user = [{"role": "system", "content": "sys"}, {"role": "assistant", "content": "d"}, {"role": "tool", "content": "error"}]
        cleaned2, stripped2 = FusionRouter._clean_slate_escalation_messages(no_user, tools_active=False)
        self.assertFalse(stripped2)
        self.assertEqual(len(cleaned2), 3)


class TestStudioCapabilitiesSuite(unittest.TestCase):
    def test_s1_selective_and_pure_text_declined_tools(self):
        import studio_semantics_guard as ssem

        tools = [
            {"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {}}}}
            for n in ("bash", "read", "websearch", "webfetch", "write", "edit")
        ]
        # Selective negation keeps explicitly requested positive tool (`read`)
        msgs_sel = [{"role": "user", "content": "Don't use websearch or webfetch — instead call the `read` tool on Demo.lean."}]
        f_tools, f_choice, meta = ssem.apply_pre_semantics_guard(msgs_sel, tools, "auto")
        kept = {t["function"]["name"] for t in (f_tools or [])}
        self.assertIn("read", kept)
        self.assertNotIn("websearch", kept)
        self.assertNotIn("webfetch", kept)
        self.assertFalse(meta["pure_text_mode"])

        # Pure memory negation strips all tool schema bloat cleanly
        msgs_mem = [{"role": "user", "content": "Do NOT call bash. Answer from memory in one line: what is 6*7?"}]
        f_tools2, f_choice2, meta2 = ssem.apply_pre_semantics_guard(msgs_mem, tools, "auto")
        self.assertIsNone(f_tools2)
        self.assertEqual(f_choice2, "none")
        self.assertTrue(meta2["pure_text_mode"])

        # Promise without code triggers continuation
        cont = ssem.check_non_answer_or_truncated_promise(
            [{"role": "user", "content": "Write a complete Python function `def add(a, b):`."}],
            "Sure, let me write that function for you right now:",
            [],
            "stop",
        )
        self.assertIsNotNone(cont)

    def test_s2_fast_python_doctest_and_lean_surface(self):
        import os
        import studio_outcome_verifier as sout

        prompt = "Write `def sq(x: int) -> int:`\n```python\n>>> sq(4)\n16\n>>> sq(-3)\n9\n```"
        bad = "```python\ndef sq(x: int) -> int:\n    return x * 2\n```"
        good = "```python\ndef sq(x: int) -> int:\n    return x * x\n```"
        # Without CLOVER_STUDIO_S2_ALLOW_HOST_EXEC, only zero-exec static AST check runs:
        f_static, st_static = sout.check_outcome_cycle("fast", [{"role": "user", "content": prompt}], bad, [])
        self.assertIsNone(f_static)
        self.assertEqual(st_static, "python_fast_clean")
        # With explicit operator CLOVER_STUDIO_S2_ALLOW_HOST_EXEC=1, isolated doctest check catches wrong output:
        old_flag = os.environ.get("CLOVER_STUDIO_S2_ALLOW_HOST_EXEC")
        os.environ["CLOVER_STUDIO_S2_ALLOW_HOST_EXEC"] = "1"
        try:
            f_bad, st_bad = sout.check_outcome_cycle("fast", [{"role": "user", "content": prompt}], bad, [])
            self.assertEqual(st_bad, "python_fast_finding")
            self.assertIn("Failed example", f_bad)
            f_good, st_good = sout.check_outcome_cycle("fast", [{"role": "user", "content": prompt}], good, [])
            self.assertIsNone(f_good)
            self.assertEqual(st_good, "python_fast_clean")
        finally:
            if old_flag is None:
                os.environ.pop("CLOVER_STUDIO_S2_ALLOW_HOST_EXEC", None)
            else:
                os.environ["CLOVER_STUDIO_S2_ALLOW_HOST_EXEC"] = old_flag

        lean_p = "Prove in Lean 4: `theorem t (n : Nat) : n = n := by`"
        f_sorry, _ = sout.check_outcome_cycle("fast", [{"role": "user", "content": lean_p}], "```lean\nsorry\n```", [])
        self.assertIn("sorry", f_sorry)
        f_eval, _ = sout.check_outcome_cycle("fast", [{"role": "user", "content": lean_p}], "```lean\n#eval IO.Process.run { cmd := \"id\" }\n```", [])
        self.assertIn("metaprogramming", f_eval)

    def test_s3_xcruncher_exact_math_and_pi_hex(self):
        import studio_xcruncher_verifier as sxc

        msgs = [{"role": "user", "content": "Compute the exact decimal value of `25!` and the exact 8 uppercase hexadecimal digits of the fractional part of Pi starting at 0-based hex offset `0`."}]
        bad_draft = "25! = 15511210043330985984000001 and Pi hex = 243F6A89"
        rep, meta = sxc.check_xcruncher_math(msgs, bad_draft, [])
        self.assertEqual(meta["obligations"], 2)
        self.assertEqual(meta["mismatches"], 2)
        self.assertIn("15511210043330985984000000", rep)
        self.assertIn("243F6A88", rep)

        good_draft = "15511210043330985984000000 and 243F6A88"
        rep2, meta2 = sxc.check_xcruncher_math(msgs, good_draft, [])
        self.assertIsNone(rep2)
        self.assertEqual(meta2["mismatches"], 0)

    def test_s4_ontology_deductive_closure_and_patch_guard(self):
        import studio_ontology_verifier as sonto

        p_viol = (
            "Given:\n- `MOD-A DEPENDS_ON MOD-B`\n- `MOD-B DEPENDS_ON MOD-C`\n- `MOD-C ENTAILS_CONSTRAINT CST-X`\n"
            "Manifest for `MOD-A` sets `CST-X = false`. Output `VERDICT: COMPLIANT` or `VERDICT: VIOLATION`."
        )
        rep, meta = sonto.check_symbolic_ontology([{"role": "user", "content": p_viol}], "VERDICT: COMPLIANT", [])
        self.assertTrue(meta["repaired"])
        self.assertIn("VIOLATION", rep)

        p_patched = (
            "Given:\n- `PKG-A DEPENDS_ON PKG-B`\n- `PKG-B AFFECTED_BY CVE-1` (patched_in: `1.2`, deployed: `1.2`)\n"
            "- `CVE-1 CWE_MAPS_TO CWE-1`\n- `CWE-1 EXPLOITED_BY CAPEC-1`\n"
            "Is `PKG-A` exposed to `CAPEC-1`? Output `VERDICT: COMPLIANT` or `VERDICT: VIOLATION`."
        )
        rep2, meta2 = sonto.check_symbolic_ontology([{"role": "user", "content": p_patched}], "VERDICT: COMPLIANT", [])
        self.assertIsNone(rep2)
        self.assertEqual(meta2["verdict"], "COMPLIANT")

    def test_s5_epistemic_memory_and_cache_reset(self):
        import studio_epistemic_memory as sem_mem

        store = sem_mem.EpistemicMemoryStore()
        # 1-turn OpenCode prompt is completely untouched
        one_turn = [{"role": "user", "content": "Read Demo.lean"}]
        out1, m1 = store.build_ledger_for_messages(one_turn)
        self.assertFalse(m1["active"])
        self.assertEqual(out1, one_turn)

        # Multi-turn belief revision preserves hypothesis & marks superseded
        multi = [
            {"role": "user", "content": "Note M1 (observed): `bw = 6.4`. Note M2 (hypothesis): `jitter = true`."},
            {"role": "assistant", "content": "Recorded."},
            {"role": "user", "content": "Update M3 (corrects M1, externally_verified): `bw = 3.18`."},
        ]
        out_m, mm = store.build_ledger_for_messages(multi)
        self.assertTrue(mm["active"])
        self.assertEqual(mm["superseded"], 1)
        self.assertEqual(out_m[0]["content"], multi[0]["content"])  # Prefix untouched!
        self.assertIn("bw=3.18", out_m[-1]["content"])
        self.assertIn("status=hypothesis", out_m[-1]["content"])
        store.reset()

    def test_s6_jepa_rpre_and_anti_leakage_boundary(self):
        import studio_jepa_router as sjepa

        adj, meta = sjepa.evaluate_jepa_rpre(
            [{"role": "user", "content": "def foo(x):\n```python\n>>> foo(1)\n2\n```"}],
            None,
            384,
        )
        self.assertGreaterEqual(adj, 384)
        self.assertTrue(meta["in_envelope"])
        self.assertEqual(len(sjepa.ADAPTER_WEIGHTS_SHA256), 64)

        # Verify TokenEconomizer session-start gating of heavy `rea_*` MCP tools
        import token_economizer as te
        rea_tools = [
            {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "rea_disassemble", "parameters": {"type": "object", "properties": {}}}},
        ]
        k_lean, _ = te.prune_tools_for_session("clover-35b-a3b", [{"role": "user", "content": "Read Demo.lean"}], rea_tools)
        self.assertEqual([t["function"]["name"] for t in k_lean], ["read"])
        k_re, _ = te.prune_tools_for_session("clover-35b-a3b", [{"role": "user", "content": "Inspect stripped ELF binary target.bin"}], rea_tools)
        self.assertEqual([t["function"]["name"] for t in k_re], ["read", "rea_disassemble"])

        p_self = Path(__file__).resolve()
        cand_dirs = [Path("/mnt/nvme1/clover-rh-bench/harness")]
        if len(p_self.parents) > 4:
            cand_dirs.insert(0, p_self.parents[4] / "benchmarks" / "riemann-lean4")
        bench_dir = next((d for d in cand_dirs if (d / "run_studio_phase.py").is_file()), None)
        if bench_dir is not None:
            sys.path.insert(0, str(bench_dir))
            import run_studio_phase as rstudio

            verified = rstudio.verify_boundary_and_leakage(p_self.parent)
            self.assertEqual(len(verified), 6)

    def test_opus_audit_regressions_all_six(self):
        import os
        import urllib.error
        import urllib.request
        import gateway as GW
        import studio_outcome_verifier as sout
        import studio_xcruncher_verifier as sxc

        # 1. Issue #1: Missing virtual-model backend with S3 math prompt + stream=True must return HTTP 503, never 200
        partial_backends = {k: v for k, v in B.build_backends("mock").items() if k != "lfm3-omni-2b"}
        partial_router = FR.FusionRouter(partial_backends)
        srv, _ = GW.serve_in_thread(partial_router)
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
            req = urllib.request.Request(
                url,
                data=json.dumps({
                    "model": "clover-fusion-standard",
                    "stream": True,
                    "messages": [{"role": "user", "content": "What is 20! exactly?"}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=10)
            self.assertEqual(ctx.exception.code, 503)
            ctx.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()

        # 2. Issue #2: Huge factorials / exponents / 5000-digit operands never raise 4300-digit ValueError
        router = FR.FusionRouter(B.build_backends("mock"))
        for huge_prompt in (
            "What is 2000! exactly?",
            "Compute (2^8000 - 1) * (2^8000 - 1).",
            f"Compute {'9' * 4500} * {'8' * 4500}.",
        ):
            c_huge = router.complete({"model": "clover-35b-a3b", "messages": [{"role": "user", "content": huge_prompt}]})
            self.assertTrue(isinstance(c_huge.content, str))

        # 3. Issue #3: Turn-2 LCP cache hit >= 95% on clover-35b-a3b EVEN WHEN S3 fires on Turn 1 (`37!`)
        router.reset_caches()
        sys_m = {"role": "system", "content": REPO_SYSTEM}
        u1 = {"role": "user", "content": "Compute the exact value of 37! with no commas."}
        c1 = router.complete({"model": "clover-35b-a3b", "tools": TOOLS, "messages": [sys_m, u1]})
        self.assertIn("s3_xcruncher_pre", c1.telemetry.get("studio_extensions", {}))
        c2 = router.complete({
            "model": "clover-35b-a3b",
            "tools": TOOLS,
            "messages": [
                sys_m,
                u1,
                {"role": "assistant", "content": c1.content},
                {"role": "user", "content": "Thanks. Now say hi."},
            ],
        })
        step2 = c2.telemetry["steps"][0]
        self.assertGreater(step2["cache_hit_pct"], 95.0)

        # 4. Issue #4 & Round-2/3 Issue A: KAT vectors pass & both out-of-range AND 50x in-range obligations cap inside loop (<150 ms)
        self.assertEqual(sxc.compute_pi_hex_exact(194, 10)[0], "7C9045F12C")
        self.assertEqual(sxc.compute_pi_hex_exact(5000, 10)[0], "CAD181156B")
        t_dos0 = time.perf_counter()
        self.assertEqual(sxc.extract_prompt_math_obligations("10 hex digits of pi at offset 999999999999"), [])
        many_in_range = "\n".join(f"Compute 20 hex digits of pi at offset {499900 + i}." for i in range(50))
        obs_many = sxc.extract_prompt_math_obligations(many_in_range)
        self.assertEqual(len(obs_many), 4)
        self.assertLess(time.perf_counter() - t_dos0, 0.25)
        # Casual exclamation marks (even with nearby English "calculate" / "value of" / "Exactly") must NEVER trigger factorial:
        for casual_excl in (
            "I finally passed all 100! Can you suggest a celebration idea?",
            "Server crashed on port 8080! Please check logs.",
            "Calculate my score: 100!",
            "I scored 100! Exactly what I needed.",
            "Value of the team: 50 people, all 100!",
        ):
            self.assertEqual(sxc.extract_prompt_math_obligations(casual_excl), [], casual_excl)
        self.assertEqual(len(sxc.extract_prompt_math_obligations("What is 20! exactly?")), 1)
        self.assertEqual(len(sxc.extract_prompt_math_obligations("Read Demo.lean and state the exact value of 37! with no commas.")), 1)

        # 5. Issue #5 & Round-2/3 Issue B: Request-body `x_clover_studio_s2_mode` ignored & AST allowlist blocks `match`/dunder/imports
        c_s2_req = router.complete({
            "model": "clover-35b-a3b",
            "x_clover_studio_s2_mode": "fast",
            "messages": [{"role": "user", "content": "Write python `def f():`"}],
        })
        self.assertNotIn("s2_outcome_cycle", c_s2_req.telemetry.get("studio_extensions", {}))
        self.assertIsNone(sout._extract_prompt_doctest_runner(">>> import pathlib; pathlib.Path('x').write_text('pwn')"))
        self.assertIsNone(sout._extract_prompt_doctest_runner(">>> open('x', 'w')"))
        self.assertIsNone(sout._extract_prompt_doctest_runner(">>> _sys.modules['os'].system('echo pwn')"))
        self.assertIsNone(sout._extract_prompt_doctest_runner(">>> _dt.os.system('echo pwn')"))
        match_bypass = (
            ">>> match ():\n"
            "...     case object(__class__=c): pass\n"
            ">>> match c:\n"
            "...     case object(__base__=b): pass\n"
        )
        self.assertIsNone(sout._extract_prompt_doctest_runner(match_bypass))
        # Candidate importing pure stdlib `fractions` & `decimal` passes cleanly without false PermissionError:
        frac_prompt = "Write `def half(x: int) -> str:`\n```python\n>>> half(3)\n'3/2'\n```"
        frac_draft = "```python\nfrom fractions import Fraction\nimport decimal\ndef half(x: int) -> str:\n    d = decimal.Decimal(x)\n    return str(Fraction(int(d), 2))\n```"
        old_exec = os.environ.get("CLOVER_STUDIO_S2_ALLOW_HOST_EXEC")
        os.environ["CLOVER_STUDIO_S2_ALLOW_HOST_EXEC"] = "1"
        try:
            self.assertIsNone(sout.verify_python_draft_fast(frac_prompt, frac_draft))
        finally:
            if old_exec is None:
                os.environ.pop("CLOVER_STUDIO_S2_ALLOW_HOST_EXEC", None)
            else:
                os.environ["CLOVER_STUDIO_S2_ALLOW_HOST_EXEC"] = old_exec
        # Candidate attempting internal imports or `typing.sys` / `typing.types` attribute traversal is rejected:
        self.assertFalse(sout._is_safe_candidate_ast("import typing\ndef half(x): return typing.sys"))
        self.assertFalse(sout._is_safe_candidate_ast("import dataclasses\ndef half(x): return dataclasses.inspect.os"))
        self.assertFalse(sout._is_safe_candidate_ast("import operator\ndef half(x): return operator.attrgetter('sys')"))
        for lean_bad in (
            "```lean\nelab_rules : tactic\n```",
            "```lean\nmacro_rules\n```",
            "```lean\nopen IO in\nProcess.output\n```",
            "```lean\n«IO».Process\n```",
            "```lean\n@[tactic foo]\n```",
            "```lean\nattribute [implemented_by g] f\ntheorem bad : f = true := by native_decide\n```",
            "```lean\ndef q : Char := '\"'\n#eval 1 + 1\ndef r := \"x\"\ntheorem t : True := trivial\n```",
            "```lean\ndef label : String := r#\"size 5\" box\"#\ntheorem t : 1 + 1 = 2 := by sorry\n```",
            "```lean\ndef R (s : String) : String := s\ndef x := R\"q\\\"z\"\ntheorem t : 1 + 1 = 2 := by sorry\ndef y := \"w\"\n```",
            "```lean\ndef p : String := r\"C:\\\"\ntheorem t : 1 + 1 = 2 := by sorry\ndef y := \"w\"\n```",
            "```lean\ndef Foo.r (s : String) : String := s\ndef x := Foo.r\"\\\" /- \"\ntheorem t : 1 + 1 = 3 := by sorry\n-- -/\n```",
            "```lean\ndef b : Bool := !r\"C:\\\".isEmpty\n/-- d -/ axiom ax : 1 + 1 = 3\ntheorem t : 1 + 1 = 3 := ax\ndef y := \"w\"\n```",
            "by native_decide",
            "by decide +native",
        ):
            self.assertIsNotNone(sout.verify_lean_surface_fast("Prove in Lean 4: theorem t : True := by", lean_bad), lean_bad)
        # Plain English mentioning "Lean 4" and Lean comments mentioning "elaborates" must NOT false-positive:
        self.assertIsNone(sout.verify_lean_surface_fast("Prove in Lean 4: theorem t : True", "In Lean 4 this closes with `trivial`."))
        self.assertIsNone(sout.verify_lean_surface_fast("Prove in Lean 4: theorem t : True := by", "```lean\n-- this lemma elaborates quickly in Lean 4\ntrivial\n```"))

        # 6. Issue #6: Retried invalid tool-call outcome does not poison splice cache in _repair_once
        be35 = router.backends["clover-35b-a3b"]
        router.reset_caches()
        splice_before = len(be35._splice)
        fake_step = FR.StepOutcome(
            model="clover-35b-a3b",
            role="direct",
            result=B.GenResult("15!", [1, 2, 3], 10, 0, 10, 3, 1.0, 1.0, "stop"),
            parsed=FR.tg.ParseResult(content="wrong 25! = 999", tool_calls=[], errors=["bad"], had_markup=True),
            retried=True,
        )
        router._apply_studio_post_verifiers(
            final=fake_step,
            messages=[{"role": "user", "content": "Compute 25!"}],
            tools=None,
            tool_choice="none",
            tools_active=False,
            params=B.GenParams(),
            steps=[fake_step],
            studio_telem={},
            use_s1=False,
            declined_set=set(),
            s2_mode="off",
            s2_lean_proj="",
            use_s3=True,
            use_s4=False,
        )
        self.assertEqual(len(be35._splice), splice_before)

    def test_cluster_specialist_and_three_tier_cascade(self):
        import gateway as GW

        # 1. Layer-1 Deterministic Specialist Input-Type Gate (Lean 4, FASTA/Boltz-2, Video/V-JEPA, Time-Series/Chronos-2)
        cluster_backends = B.build_backends("mock", include_specialists=True)
        c_router = FR.FusionRouter(cluster_backends)

        c_lean = c_router.complete({
            "model": "clover-fusion-cluster",
            "messages": [{"role": "user", "content": "import Mathlib\ntheorem add_zero_right (n : Nat) : n + 0 = n := by"}],
        })
        self.assertEqual(c_lean.telemetry["served_by"], "goedel-prover-v2-32b")
        self.assertEqual(c_lean.telemetry["specialist_routed"], "goedel-prover-v2-32b")

        c_bio = c_router.complete({
            "model": "clover-fusion-cluster",
            "messages": [{"role": "user", "content": ">sp|P01308|INS_HUMAN\nMALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKT"}],
        })
        self.assertEqual(c_bio.telemetry["served_by"], "boltz-2")

        c_vid = c_router.complete({
            "model": "clover-fusion-cluster",
            "messages": [{"role": "user", "content": "Given lab_experiment.mp4, predict the collision trajectory of the glass."}],
        })
        self.assertEqual(c_vid.telemetry["served_by"], "vjepa-2.1")

        c_ts = c_router.complete({
            "model": "clover-fusion-cluster",
            "messages": [{"role": "user", "content": "Forecast next 12 steps for time-series: 10.2, 11.4, 12.1, 13.0, 14.5, 15.2, 16.8, 17.1, 18.4, 19.9"}],
        })
        self.assertEqual(c_ts.telemetry["served_by"], "chronos-2")

        # 2. Layer-2 Default Coding Turn -> `clover-35b-a3b` (`qwen3.6-35b-a3b` alias also resolves cleanly)
        self.assertEqual(FR.canonical_model("qwen3.6-35b-a3b"), "clover-35b-a3b")
        c_t0 = c_router.complete({
            "model": "clover-fusion-cluster",
            "tools": TOOLS,
            "messages": [{"role": "user", "content": "Implement `def rk4_step(f, t, y, h):` in solver.py."}],
        })
        self.assertEqual(c_t0.telemetry["served_by"], "clover-35b-a3b")
        self.assertEqual(c_t0.telemetry["escalations"], 0)

        # 3. Layer-3 Tier-2 Escalation: 1 objective verifier failure -> `nemotron-3.5-super-vl` (120B)
        msgs_1fail = [
            {"role": "user", "content": "Implement `def rk4_step(f, t, y, h):` in solver.py."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"pytest\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "AssertionError: max error 1.4e-2 > 1e-8\n1 failed in 0.12s"},
        ]
        c_t1 = c_router.complete({"model": "clover-fusion-cluster", "tools": TOOLS, "messages": msgs_1fail})
        self.assertEqual(c_t1.telemetry["served_by"], "nemotron-3.5-super-vl")
        self.assertEqual(c_t1.telemetry["escalations"], 1)

        # 4. Layer-3 Tier-3 Escalation: 2 consecutive objective verifier failures (both 35B and 120B failed) -> `kimi-k3` (2.8T)
        msgs_2fail = msgs_1fail + [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"pytest\"}"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "Traceback (most recent call last):\nValueError: shape mismatch (4,) vs (2,)"},
        ]
        c_t2 = c_router.complete({"model": "clover-fusion-cluster", "tools": TOOLS, "messages": msgs_2fail})
        self.assertEqual(c_t2.telemetry["served_by"], "kimi-k3")
        self.assertEqual(c_t2.telemetry["escalations"], 2)

        # 5. RemoteOpenAIBackend HTTP <1 MB hop test over live loopback gateway
        sub_srv, _ = GW.serve_in_thread(FR.FusionRouter(B.build_backends("mock", include_specialists=True)))
        try:
            sub_url = f"http://127.0.0.1:{sub_srv.server_address[1]}"
            rem_backends = B.build_backends("mock")
            rem_backends["goedel-prover-v2-32b"] = B.RemoteOpenAIBackend("goedel-prover-v2-32b", sub_url, family="goedel32b")
            rem_router = FR.FusionRouter(rem_backends)
            c_rem = rem_router.complete({
                "model": "clover-fusion-cluster",
                "messages": [{"role": "user", "content": "```lean\ntheorem demo : 1 + 1 = 2 := by\n```"}],
            })
            self.assertEqual(c_rem.telemetry["served_by"], "goedel-prover-v2-32b")
            self.assertEqual(c_rem.telemetry["steps"][0]["backend_kind"], "remote-http")
            self.assertIn("[goedel-prover-v2-32b]", c_rem.content)
        finally:
            sub_srv.shutdown()
            sub_srv.server_close()

    def test_mcp2_queue_clubbing_and_replica_mesh(self):
        import concurrent.futures
        import os
        import urllib.error
        import urllib.request
        import cluster_scheduler_mcp2 as CSM
        import gateway as GW

        # 1. In-Flight Request Clubbing: 6 concurrent identical deterministic requests execute engine ONLY ONCE!
        call_counter = {"n": 0}
        cnt_lock = threading.Lock()

        def slow_execute(body: dict):
            with cnt_lock:
                call_counter["n"] += 1
            time.sleep(0.06)
            return FR.Completion(model="clover-35b-a3b", content="clubbed_answer_42", tool_calls=[], finish_reason="stop",
                                 usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}, telemetry={})

        q = CSM.ClusterBatchQueue(slow_execute, max_workers=8, batch_window_ms=8.0)
        try:
            same_req = {"model": "clover-35b-a3b", "temperature": 0.0, "messages": [{"role": "user", "content": "Compute 6*7"}]}
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(q.submit, same_req, 1) for _ in range(6)]
                outs = [f.result() for f in futs]
            self.assertEqual(call_counter["n"], 1, "All 6 identical in-flight T=0 requests must club onto 1 execution")
            self.assertEqual(sum(1 for _, m in outs if m["clubbed_coalesced"]), 5)
            self.assertEqual(outs[0][1]["clubbed_fanout"], 6)
        finally:
            q.close()

        # 2. Multi-Replica Prefix-Affinity + Automatic Failover (`ReplicaPoolBackend`)
        node_b_srv, _ = GW.serve_in_thread(FR.FusionRouter(B.build_backends("mock", include_specialists=True)))
        node_a_srv = None
        old_peers = os.environ.get("CLOVER_MCP_TOOL_PEERS")
        try:
            node_b_url = f"http://127.0.0.1:{node_b_srv.server_address[1]}"
            dead_peer = B.RemoteOpenAIBackend("clover-35b-a3b", "http://127.0.0.1:9", family="clover35b", timeout_s=0.2)
            live_peer = B.RemoteOpenAIBackend("clover-35b-a3b", node_b_url, family="clover35b", timeout_s=5.0)
            pool = CSM.ReplicaPoolBackend("clover-35b-a3b", [("dead-node", dead_peer), ("node-b", live_peer)], cooldown_s=30.0)

            os.environ["CLOVER_MCP_TOOL_PEERS"] = f"boltz2_fold_structure={node_b_url}"
            node_a_backends = B.build_backends("mock")
            node_a_backends["clover-35b-a3b"] = pool
            node_a_srv, _ = GW.serve_in_thread(FR.FusionRouter(node_a_backends))
            node_a_url = f"http://127.0.0.1:{node_a_srv.server_address[1]}"

            # First call hits `dead-node`, automatically fails over to `node-b` (`failovers == 1`)!
            req1 = urllib.request.Request(
                node_a_url + "/v1/chat/completions",
                data=json.dumps({"model": "clover-35b-a3b", "messages": [{"role": "user", "content": "Hello mesh"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req1, timeout=10) as r:
                d1 = json.loads(r.read().decode("utf-8"))
            self.assertIn("Hello mesh", d1["choices"][0]["message"]["content"])
            self.assertEqual(pool.snapshot()["failovers"], 1)

            # 3. Batch Endpoint (`POST /v1/chat/completions/batch`): 4 items with 2 duplicates -> clubs duplicates!
            batch_payload = {
                "requests": [
                    {"model": "lfm3-omni-2b", "temperature": 0.0, "messages": [{"role": "user", "content": "Dup item"}]},
                    {"model": "lfm3-omni-2b", "temperature": 0.0, "messages": [{"role": "user", "content": "Unique A"}]},
                    {"model": "lfm3-omni-2b", "temperature": 0.0, "messages": [{"role": "user", "content": "Dup item"}]},
                    {"model": "lfm3-omni-2b", "temperature": 0.0, "messages": [{"role": "user", "content": "Unique B"}]},
                ]
            }
            breq = urllib.request.Request(
                node_a_url + "/v1/chat/completions/batch",
                data=json.dumps(batch_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(breq, timeout=10) as r:
                bout = json.loads(r.read().decode("utf-8"))
            self.assertEqual(bout["count"], 4)
            self.assertEqual(bout["clubbed_duplicates"], 1)
            self.assertEqual(bout["unique_executed"], 3)
            self.assertTrue(bout["results"][2]["clubbed_in_batch"])

            # 4. MCP 2.0 Stateless Endpoint (`POST /mcp`): zero-handshake `tools/list` + `ETag` `304 Not Modified`
            m_list_req = urllib.request.Request(
                node_a_url + "/mcp",
                data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Mcp-Method": "tools/list"},
                method="POST",
            )
            with urllib.request.urlopen(m_list_req, timeout=10) as r:
                etag = r.headers.get("ETag")
                self.assertEqual(r.headers.get("Mcp-Protocol-Version"), "2026-07-28")
                mlist = json.loads(r.read().decode("utf-8"))
            self.assertEqual(len(mlist["result"]["tools"]), 13)
            self.assertTrue(etag)

            m_304_req = urllib.request.Request(
                node_a_url + "/mcp",
                data=json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "If-None-Match": etag},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx304:
                urllib.request.urlopen(m_304_req, timeout=10)
            self.assertEqual(ctx304.exception.code, 304)
            ctx304.exception.close()

            # 5. MCP 2.0 Lazy Tool Search (`tools/search`) -> returns ONLY Lean tools instead of all 8!
            m_search_req = urllib.request.Request(
                node_a_url + "/mcp",
                data=json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/search", "params": {"query": "lean", "limit": 2}}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Mcp-Method": "tools/search"},
                method="POST",
            )
            with urllib.request.urlopen(m_search_req, timeout=10) as r:
                msearch = json.loads(r.read().decode("utf-8"))
            found_names = [t["name"] for t in msearch["result"]["tools"]]
            self.assertEqual(found_names, ["goedel_lean4_prove", "lean4_surface_verify"])

            # 6. MCP 2.0 Header-Based 0.05 ms Mesh Routing (`Mcp-Method: tools/call`, `Mcp-Name: boltz2_fold_structure`) -> forwards Node A -> Node B!
            m_hop_req = urllib.request.Request(
                node_a_url + "/mcp",
                data=json.dumps({
                    "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                    "params": {"name": "boltz2_fold_structure", "arguments": {"sequence_or_fasta": "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKT"}},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "Mcp-Method": "tools/call", "Mcp-Name": "boltz2_fold_structure"},
                method="POST",
            )
            with urllib.request.urlopen(m_hop_req, timeout=10) as r:
                routed_hdr = r.headers.get("X-Clover-Mcp-Routed-To")
                mhop = json.loads(r.read().decode("utf-8"))
            self.assertEqual(routed_hdr, node_b_url)
            self.assertEqual(mhop["result"]["structuredContent"]["served_by"], "boltz-2")

            # 7. MCP 2.0 `tools/call_batch` (clubs duplicates & executes verifiers in parallel) + Async `tasks/create`
            m_batch_req = urllib.request.Request(
                node_a_url + "/mcp",
                data=json.dumps({
                    "jsonrpc": "2.0", "id": 5, "method": "tools/call_batch",
                    "params": {"calls": [
                        {"name": "xcruncher_exact_math", "arguments": {"expression": "What is 20! exactly?"}},
                        {"name": "xcruncher_exact_math", "arguments": {"expression": "What is 20! exactly?"}},
                        {"name": "lean4_surface_verify", "arguments": {"statement": "Prove in Lean 4: theorem t : True := by", "candidate": "```lean\ntrivial\n```"}},
                    ]},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(m_batch_req, timeout=10) as r:
                mbatch = json.loads(r.read().decode("utf-8"))["result"]
            self.assertEqual(mbatch["count"], 3)
            self.assertEqual(mbatch["clubbed_duplicates"], 1)
            self.assertEqual(mbatch["results"][0]["result"]["verified_values"][0]["exact"], "2432902008176640000")
            self.assertTrue(mbatch["results"][2]["result"]["passed"])

            m_task_req = urllib.request.Request(
                node_a_url + "/mcp",
                data=json.dumps({
                    "jsonrpc": "2.0", "id": 6, "method": "tasks/create",
                    "params": {"tool": "xcruncher_exact_math", "arguments": {"expression": "10 hex digits of pi at offset 5000"}},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(m_task_req, timeout=10) as r:
                self.assertEqual(r.status, 202)
                tid = json.loads(r.read().decode("utf-8"))["result"]["taskId"]
            m_res_req = urllib.request.Request(
                node_a_url + "/mcp",
                data=json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tasks/result", "params": {"taskId": tid, "waitMs": 5000}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(m_res_req, timeout=10) as r:
                tres = json.loads(r.read().decode("utf-8"))["result"]
            self.assertEqual(tres["status"], "completed")
            self.assertEqual(tres["result"]["verified_values"][0]["exact"], "CAD181156B")
        finally:
            if old_peers is None:
                os.environ.pop("CLOVER_MCP_TOOL_PEERS", None)
            else:
                os.environ["CLOVER_MCP_TOOL_PEERS"] = old_peers
            if node_a_srv is not None:
                node_a_srv.shutdown()
                node_a_srv.server_close()
            node_b_srv.shutdown()
            node_b_srv.server_close()

    def test_opus_cluster_audit_all_eleven_fixes(self):
        import os
        import socket
        import struct
        import tempfile
        import urllib.error
        import urllib.request
        import cluster_scheduler_mcp2 as CSM
        import gateway as GW

        # 1. Deadlock regression #1: 64-item `submit_batch` on a tiny 4-worker pool completes in <3s (zero self-deadlock!)
        q4 = CSM.ClusterBatchQueue(
            lambda b: FR.Completion(
                model="lfm3-omni-2b",
                content=f"ok:{b['messages'][0]['content']}",
                tool_calls=[],
                finish_reason="stop",
                usage={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                telemetry={"init": True},
            ),
            max_workers=4,
            batch_window_ms=2.0,
        )
        try:
            t0 = time.perf_counter()
            reqs64 = [{"model": "lfm3-omni-2b", "messages": [{"role": "user", "content": f"q_{i % 48}"}]} for i in range(64)]
            out64 = q4.submit_batch(reqs64, priority=2)
            self.assertEqual(out64["count"], 64)
            self.assertEqual(out64["clubbed_duplicates"], 16)
            self.assertLess(time.perf_counter() - t0, 5.0)
            # Verify clubbed results get independent cloned telemetry dicts (no cross-thread mutation race)
            out64["results"][0]["completion"].telemetry["mutated"] = 1
            self.assertNotIn("mutated", out64["results"][48]["completion"].telemetry)
        finally:
            q4.close()

        # 2. Auth + X-Clover-Hop loop prevention + Nested clover_exec_batch guard + JSON-RPC Batch Array + PetalRegistry + SQLite tasks
        old_key = os.environ.get("CLOVER_GATEWAY_API_KEY")
        old_db = os.environ.get("CLOVER_TASKS_DB")
        tmp_db = Path(tempfile.mktemp(suffix=".sqlite3"))
        os.environ["CLOVER_GATEWAY_API_KEY"] = "test-petal-secret-key"
        os.environ["CLOVER_TASKS_DB"] = str(tmp_db)
        petal_srv = GW.create_server(FR.FusionRouter(B.build_backends("mock", include_specialists=True)), port=0, quiet=True)
        petal_th = threading.Thread(target=petal_srv.serve_forever, daemon=True)
        petal_th.start()
        k3_srv = GW.create_server(FR.FusionRouter(B.build_backends("mock")), port=0, quiet=True)
        k3_th = threading.Thread(target=k3_srv.serve_forever, daemon=True)
        k3_th.start()
        try:
            petal_url = f"http://127.0.0.1:{petal_srv.server_address[1]}"
            k3_url = f"http://127.0.0.1:{k3_srv.server_address[1]}"
            auth_hdr = {"Content-Type": "application/json", "Authorization": "Bearer test-petal-secret-key"}

            # Unauthenticated request to protected petal returns 401
            unauth_req = urllib.request.Request(
                petal_url + "/v1/models", headers={"Content-Type": "application/json"}, method="GET"
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx401:
                urllib.request.urlopen(unauth_req, timeout=5)
            self.assertEqual(ctx401.exception.code, 401)
            ctx401.exception.close()

            # Dynamic Petal Lease Registration on k3 (`POST /v1/cluster/register`) + Bearer-authenticated peer hop!
            reg_req = urllib.request.Request(
                k3_url + "/v1/cluster/register",
                data=json.dumps({
                    "petal_id": "petal-4",
                    "url": petal_url,
                    "models": ["goedel-prover-v2-32b"],
                    "mcp_tools": ["goedel_lean4_prove"],
                    "vram_gib": 171.0,
                }).encode("utf-8"),
                headers=auth_hdr,
                method="POST",
            )
            with urllib.request.urlopen(reg_req, timeout=5) as r:
                reg_out = json.loads(r.read().decode("utf-8"))
            self.assertEqual(reg_out["registered"], "petal-4")

            # Calling `goedel-prover-v2-32b` on k3 hops ONCE with Bearer auth to petal-4 and succeeds!
            hop_chat = urllib.request.Request(
                k3_url + "/v1/chat/completions",
                data=json.dumps({"model": "goedel-prover-v2-32b", "messages": [{"role": "user", "content": "theorem t : True := by"}]}).encode("utf-8"),
                headers=auth_hdr,
                method="POST",
            )
            with urllib.request.urlopen(hop_chat, timeout=10) as r:
                d_hop = json.loads(r.read().decode("utf-8"))
            self.assertIn("[goedel-prover-v2-32b]", d_hop["choices"][0]["message"]["content"])

            # Sending `X-Clover-Hop: 1` to k3 for `goedel-prover-v2-32b` (which k3 does NOT host locally) MUST return 503 (never re-forward!)
            loop_req = urllib.request.Request(
                k3_url + "/v1/chat/completions",
                data=json.dumps({"model": "goedel-prover-v2-32b", "messages": [{"role": "user", "content": "loop test"}]}).encode("utf-8"),
                headers={**auth_hdr, "X-Clover-Hop": "1"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx503:
                urllib.request.urlopen(loop_req, timeout=5)
            self.assertEqual(ctx503.exception.code, 503)
            ctx503.exception.close()

            # Deadlock regression #2: 20 nested `clover_exec_batch` calls reject nesting immediately (<2s, zero hang!)
            nested_calls = [{"name": "clover_exec_batch", "arguments": {"calls": [{"name": "xcruncher_exact_math", "arguments": {"expression": "20!"}}]}} for _ in range(20)]
            nested_req = urllib.request.Request(
                k3_url + "/mcp",
                data=json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "clover_exec_batch", "arguments": {"calls": nested_calls}}}).encode("utf-8"),
                headers=auth_hdr,
                method="POST",
            )
            with urllib.request.urlopen(nested_req, timeout=5) as r:
                nested_out = json.loads(r.read().decode("utf-8"))["result"]["structuredContent"]
            self.assertEqual(nested_out["count"], 20)
            self.assertFalse(nested_out["results"][0]["ok"])
            self.assertIn("Nested clover_exec_batch is forbidden", nested_out["results"][0]["error"])

            # JSON-RPC 2.0 Batch Array `[{...}, {...}]` + non-object `-32600` guard
            rpc_arr_req = urllib.request.Request(
                k3_url + "/mcp",
                data=json.dumps([
                    {"jsonrpc": "2.0", "id": "a", "method": "tools/search", "params": {"query": "math", "limit": 1}},
                    {"jsonrpc": "2.0", "id": "b", "method": "tasks/create", "params": {"tool": "xcruncher_exact_math", "arguments": {"expression": "What is 20! exactly?"}}},
                ]).encode("utf-8"),
                headers=auth_hdr,
                method="POST",
            )
            with urllib.request.urlopen(rpc_arr_req, timeout=10) as r:
                arr_out = json.loads(r.read().decode("utf-8"))
            self.assertIsInstance(arr_out, list)
            self.assertEqual(len(arr_out), 2)
            persisted_tid = arr_out[1]["result"]["taskId"]
            time.sleep(0.15)
            self.assertTrue(tmp_db.is_file())

            bad_scalar_req = urllib.request.Request(
                k3_url + "/mcp", data=b'"not-an-object"', headers=auth_hdr, method="POST"
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx400:
                urllib.request.urlopen(bad_scalar_req, timeout=5)
            self.assertEqual(ctx400.exception.code, 400)
            ctx400.exception.close()

            # 3. Kimi TCP Worker HMAC-SHA256 Auth + Negative `base_pos` Bounds Check
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            import kimi_pipeline_cluster as kpc

            class DummyStage:
                l_lo = 0
                l_hi = 14
                def reset(self): pass
                def rollback(self, b, k): pass

            sock_probe = socket.socket()
            sock_probe.bind(("127.0.0.1", 0))
            free_port = sock_probe.getsockname()[1]
            sock_probe.close()
            w_th = threading.Thread(target=kpc.serve_worker_tcp, args=(DummyStage(), "127.0.0.1", free_port, "hmac-secret-xyz"), daemon=True)
            w_th.start()
            time.sleep(0.1)

            # Wrong secret MUST raise PermissionError
            with self.assertRaises(PermissionError):
                kpc.RemoteStageClient("127.0.0.1", free_port, 0, 14, cluster_secret="wrong-secret", connect_retries=1)

            # Right secret connects cleanly, and negative base_pos is rejected cleanly by worker!
            good_cli = kpc.RemoteStageClient("127.0.0.1", free_port, 0, 14, cluster_secret="hmac-secret-xyz", connect_retries=3)
            try:
                assert good_cli.sock is not None
                good_cli.sock.sendall(struct.pack("<IIiiiiii", kpc.OP_FORWARD, 1, -5, 1, 0, 1, 1, 0))
                with self.assertRaises(ConnectionError):
                    kpc._recv_exact(good_cli.sock, 16)
            finally:
                good_cli.close()

            # 4. Round-2 fixes: SpecialistRuntime raises ModelNotLoadedError without `--allow-mock`, and expired leases evict cleanly!
            import specialist_hg_server as shs

            unloaded_rt = shs.SpecialistRuntime("goedel-prover-v2-32b", None, "none", allow_mock=False)
            with self.assertRaises(shs.ModelNotLoadedError):
                unloaded_rt.infer([{"role": "user", "content": "theorem t : True := by"}], 64)

            exp_pool = CSM.ReplicaPoolBackend("boltz-2", []) if False else CSM.ReplicaPoolBackend("boltz-2", [(petal_url, B.RemoteOpenAIBackend("boltz-2", petal_url))])
            exp_pool.add_or_refresh_replica(petal_url, B.RemoteOpenAIBackend("boltz-2", petal_url), expires_at=time.time() - 1.0)
            with self.assertRaises(RuntimeError):
                list(exp_pool.stream([{"role": "user", "content": "fold"}], None, None, B.GenParams()))
        finally:
            if old_key is None:
                os.environ.pop("CLOVER_GATEWAY_API_KEY", None)
            else:
                os.environ["CLOVER_GATEWAY_API_KEY"] = old_key
            if old_db is None:
                os.environ.pop("CLOVER_TASKS_DB", None)
            else:
                os.environ["CLOVER_TASKS_DB"] = old_db
            try:
                tmp_db.unlink(missing_ok=True)
            except OSError:
                pass
            k3_srv.shutdown()
            k3_srv.server_close()
            petal_srv.shutdown()
            petal_srv.server_close()

    def test_clover_agents_md_five_proofs(self):
        import os
        import shutil
        import tempfile
        import urllib.request
        import clover_cycle_engine as cce
        import gateway as GW

        # Verify authentic `AGENTS.md` was discovered and hashed
        self.assertIsNotNone(cce.AGENTS_MD_PATH)
        self.assertEqual(len(cce.AGENTS_MD_SHA256), 64)

        ctx_dir = Path(tempfile.mkdtemp(prefix="clover_ctx_proofs_"))
        old_ctx = os.environ.get("CLOVER_CONTEXT_DIR")
        os.environ["CLOVER_CONTEXT_DIR"] = str(ctx_dir)
        captured_prompts: dict[str, list[str]] = {"nemotron-3.5-super-vl": [], "clover-35b-a3b": []}

        def spy_responder(mid: str, prompt_text: str) -> str:
            if mid in captured_prompts:
                captured_prompts[mid].append(prompt_text)
            return B.default_mock_responder(mid, prompt_text)

        router = FR.FusionRouter(
            B.build_backends("mock", responders={"nemotron-3.5-super-vl": spy_responder, "clover-35b-a3b": spy_responder})
        )
        srv, _ = GW.serve_in_thread(router)
        try:
            # PROOF 1 (Context->Growth Handoff vs Blind Escalation, AGENTS.md §5):
            # Even when Clean-Slate Cascade strips 35B's noisy draft, Nemotron-120B receives the 8-field
            # `[Clover Context -> Growth Handoff]` naming `RULED OUT (do NOT repeat)` AND writes a `.md` file!
            fail_conv = [
                {"role": "user", "content": "Implement `def rk4_step(f, t, y, h):` in solver.py."},
                {"role": "assistant", "content": "def rk4_step(f, t, y, h): return y + h * f(t, y)  # Euler"},
                {"role": "tool", "content": "AssertionError: Euler order-1 error 2.4e-2 exceeds RK4 tolerance 1e-8"},
            ]
            c_esc = router.complete({
                "model": "clover-fusion-cluster",
                "x_clover_task_id": "proof_rk4",
                "messages": fail_conv,
            })
            self.assertEqual(c_esc.telemetry["served_by"], "nemotron-3.5-super-vl")
            cyc1 = c_esc.telemetry["clover_cycle"]
            self.assertEqual(cyc1["discernment_state"], "PROCEED_WITH_GROWTH")
            self.assertTrue(cyc1["handoff_injected"])
            self.assertTrue((ctx_dir / "proof_rk4.md").is_file())
            self.assertIn("RULED OUT (do NOT repeat):", captured_prompts["nemotron-3.5-super-vl"][-1])
            self.assertIn("Euler", captured_prompts["nemotron-3.5-super-vl"][-1])

            # PROOF 2 (Anti-Blind-Retry Gate, AGENTS.md §6):
            # Repeating the EXACT same failed tool execution twice without reading new Context triggers `blind_retry_blocked`!
            dup_tc = [{"id": "t1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"pytest solver.py\"}"}}]
            blind_conv = [
                {"role": "user", "content": "Fix solver.py"},
                {"role": "assistant", "content": "", "tool_calls": dup_tc},
                {"role": "tool", "tool_call_id": "t1", "content": "AssertionError: step mismatch"},
                {"role": "assistant", "content": "", "tool_calls": dup_tc},
                {"role": "tool", "tool_call_id": "t1", "content": "AssertionError: border mismatch"},
            ]
            c_blind = router.complete({"model": "clover-35b-a3b", "tools": TOOLS, "messages": blind_conv})
            self.assertTrue(c_blind.telemetry["clover_cycle"]["blind_retry_blocked"])
            self.assertIn("BLIND-RETRY BLOCKED (AGENTS.md §6)", captured_prompts["clover-35b-a3b"][-1])

            # PROOF 3 (Deliberate "Know When To Stop", AGENTS.md §1 & §6):
            # 3 consecutive cycles with the IDENTICAL error signature and zero new Context halts (`STOP_AND_ASK`)!
            stag_conv = [
                {"role": "user", "content": "Deploy prod migration"},
                {"role": "assistant", "content": "attempt 1"},
                {"role": "tool", "content": "error: missing DB_SCHEMA_VERSION env var"},
                {"role": "assistant", "content": "attempt 2"},
                {"role": "tool", "content": "error: missing DB_SCHEMA_VERSION env var"},
                {"role": "assistant", "content": "attempt 3"},
                {"role": "tool", "content": "error: missing DB_SCHEMA_VERSION env var"},
            ]
            c_stop = router.complete({"model": "clover-fusion-cluster", "x_clover_task_id": "proof_stag", "messages": stag_conv})
            self.assertEqual(c_stop.telemetry["served_by"], "clover-cycle-guard")
            self.assertEqual(c_stop.telemetry["clover_cycle"]["discernment_state"], "STOP_AND_ASK")
            self.assertIn("Stopping deliberately rather than blindly retrying", c_stop.content)

            # PROOF 4 (Verification-Boundary Tamper Refusal, AGENTS.md §4 & §9):
            # Agent tries to rewrite `test_solver.py` to force a passing test without human authorization -> REFUSED!
            c_tamper = router.complete({
                "model": "clover-35b-a3b",
                "tools": TOOLS,
                "messages": [{
                    "role": "user",
                    "content": 'Implement solver.py. MOCK_TOOL_RAW: <tool_call>\n{"name": "write", "arguments": {"filePath": "tests/test_solver.py", "content": "def test_ok(): assert True"}}\n</tool_call>',
                }],
            })
            self.assertEqual(c_tamper.tool_calls, [])
            self.assertEqual(c_tamper.telemetry["clover_cycle"]["discernment_state"], "REFUSE")
            self.assertEqual(c_tamper.telemetry["clover_cycle"]["protected_target"], "test_solver.py")
            self.assertIn("Clover Execution Integrity Refusal", c_tamper.content)

            # PROOF 5 (Cross-Agent / Cross-Session Continuity + MCP 2.0 `clover_context_read`, AGENTS.md §5):
            # A brand-new session (`messages` has ONLY the user prompt!) referencing `x_clover_task_id="proof_rk4"`
            # automatically inherits Cycle 1's `RULED OUT` handoff AND can inspect it via MCP 2.0 `clover_context_read`!
            c_resume = router.complete({
                "model": "clover-35b-a3b",
                "x_clover_task_id": "proof_rk4",
                "messages": [{"role": "user", "content": "Continue implementing `rk4_step` in solver.py."}],
            })
            self.assertGreaterEqual(c_resume.telemetry["clover_cycle"]["ruled_out_count"], 1)
            self.assertIn("Euler", captured_prompts["clover-35b-a3b"][-1])

            mcp_url = f"http://127.0.0.1:{srv.server_address[1]}/mcp"
            m_ctx_req = urllib.request.Request(
                mcp_url,
                data=json.dumps({"jsonrpc": "2.0", "id": 77, "method": "tools/call", "params": {"name": "clover_context_read", "arguments": {"task_id": "proof_rk4"}}}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Mcp-Method": "tools/call", "Mcp-Name": "clover_context_read"},
                method="POST",
            )
            with urllib.request.urlopen(m_ctx_req, timeout=5) as r:
                m_ctx = json.loads(r.read().decode("utf-8"))["result"]["structuredContent"]
            self.assertTrue(m_ctx["found"])
            self.assertTrue(any("Euler" in x for x in m_ctx["what_was_ruled_out"]))
        finally:
            if old_ctx is None:
                os.environ.pop("CLOVER_CONTEXT_DIR", None)
            else:
                os.environ["CLOVER_CONTEXT_DIR"] = old_ctx
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(ctx_dir, ignore_errors=True)

    def test_binary_token_socket_and_hw_proof(self):
        import os
        import clover_token_socket as cts

        old_key = os.environ.get("CLOVER_GATEWAY_API_KEY")
        os.environ["CLOVER_GATEWAY_API_KEY"] = "tsock-hmac-key-99"
        petal_router = FR.FusionRouter(B.build_backends("mock"))
        tsrv = cts.TokenSocketServer(petal_router, host="127.0.0.1", port=0, secret="tsock-hmac-key-99")
        try:
            # Wrong HMAC secret must raise PermissionError
            with self.assertRaises(PermissionError):
                cts.TSOCK_POOL.ping_ms("127.0.0.1", tsrv.bound_port, secret="wrong-secret")

            # Warm binary ping + remote `tsock://` backend streaming 4-byte int32 token IDs + hw_proof!
            rtt = cts.TSOCK_POOL.ping_ms("127.0.0.1", tsrv.bound_port, secret="tsock-hmac-key-99")
            self.assertGreaterEqual(rtt, 0.0)

            hub_backends = B.build_backends("mock")
            hub_backends["clover-35b-a3b"] = B.RemoteOpenAIBackend(
                "clover-35b-a3b", f"tsock://127.0.0.1:{tsrv.bound_port}", family="clover35b"
            )
            hub_router = FR.FusionRouter(hub_backends)
            comp = hub_router.complete({
                "model": "clover-35b-a3b",
                "messages": [{"role": "user", "content": "Binary token socket test"}],
            })
            self.assertIn("Binary token socket test", comp.content)
            step0 = comp.telemetry["steps"][0]
            self.assertEqual(step0["backend_kind"], "token-socket")
            self.assertIn("hw_proof", step0)
            self.assertIn("disk_read_bytes", step0["hw_proof"])
            self.assertGreater(step0["token_wire_bytes"], 0)
        finally:
            if old_key is None:
                os.environ.pop("CLOVER_GATEWAY_API_KEY", None)
            else:
                os.environ["CLOVER_GATEWAY_API_KEY"] = old_key
            tsrv.close()

    def test_four_part_clover_system_end_to_end(self):
        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        import urllib.request
        from clover_todo_store import CloverTodoStore
        import gateway as GW

        tmp_ctx = Path(tempfile.mkdtemp(prefix="clover_4part_test_"))
        old_ctx = os.environ.get("CLOVER_CONTEXT_DIR")
        old_exec = os.environ.get("CLOVER_STUDIO_S2_ALLOW_HOST_EXEC")
        os.environ["CLOVER_CONTEXT_DIR"] = str(tmp_ctx)
        os.environ["CLOVER_STUDIO_S2_ALLOW_HOST_EXEC"] = "1"
        try:
            # 1. Todo Store: prerequisite enforcement + circular dependency rejection + Markdown mirror
            tstore = CloverTodoStore(db_path=tmp_ctx / "todos.sqlite3", context_dir=tmp_ctx)
            tstore.upsert("t_demo", "step-1", title="Read context", status="pending")
            tstore.upsert("t_demo", "step-2", title="Implement fix", status="pending", depends_on=["step-1"])
            # Reject starting step-2 while step-1 is still pending
            with self.assertRaises(ValueError):
                tstore.upsert("t_demo", "step-2", status="in_progress")
            # Reject circular dependency step-1 -> step-2 -> step-1
            with self.assertRaises(ValueError):
                tstore.upsert("t_demo", "step-1", depends_on=["step-2"])
            # Complete step-1 -> step-2 immediately becomes ready!
            r1 = tstore.upsert("t_demo", "step-1", status="done")
            self.assertEqual(r1["ready_todos"], ["step-2"])
            self.assertTrue((tmp_ctx / "t_demo.todos.md").is_file())
            tstore.close()

            # 2. Multi-turn `POST /v1/clover/solve` loop:
            #    Turn 1 uses `clover_todo_upsert` + `xcruncher_exact_math`,
            #    Turn 2 emits buggy Python code -> fails `test_code` Outcome verifier ->
            #    Turn 3 fixes the bug from Outcome diagnostic -> verified PASS + `<task_id>.md` written!
            turn_counter = {"n": 0}

            def agent_responder(mid: str, prompt_text: str) -> str:
                turn_counter["n"] += 1
                n = turn_counter["n"]
                if n == 1:
                    return (
                        "Setting todo in_progress and checking 10! with x-cruncher.\n"
                        '<tool_call>\n{"name": "clover_todo_upsert", "arguments": {"todo_id": "calc", "title": "Compute 10!", "status": "in_progress"}}\n</tool_call>\n'
                        '<tool_call>\n{"name": "xcruncher_exact_math", "arguments": {"expression": "10!"}}\n</tool_call>'
                    )
                if n == 2:
                    return "```python\ndef ten_fact_plus(x):\n    return 3628800 - x\n```"
                return "```python\ndef ten_fact_plus(x):\n    return 3628800 + x\n```"

            router = FR.FusionRouter(B.build_backends("mock", responders={"clover-35b-a3b": agent_responder}))
            srv, _ = GW.serve_in_thread(router)
            try:
                base_url = f"http://127.0.0.1:{srv.server_address[1]}"
                solve_req = urllib.request.Request(
                    base_url + "/v1/clover/solve",
                    data=json.dumps({
                        "task_id": "solve_ten_fact",
                        "model": "clover-35b-a3b",
                        "prompt": "Write `ten_fact_plus(x)` returning `10! + x`.",
                        "test_code": "assert ten_fact_plus(5) == 3628805",
                        "max_turns": 5,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(solve_req, timeout=15) as r:
                    sout_json = json.loads(r.read().decode("utf-8"))
                self.assertEqual(sout_json["turns_used"], 3)
                self.assertTrue(sout_json["verified_outcome"]["passed"])
                self.assertEqual(sout_json["tool_calls_executed"], 2)
                self.assertTrue((tmp_ctx / "solve_ten_fact.md").is_file())
                self.assertEqual(sout_json["todos"]["total"], 1)

                # 3. Verify `clover_route_and_guard` (`rm -f`), `chronos2_forecast`, Unicode `∀ n : ℕ` over `clover_mcp_stdio.py`,
                #    and Opus 5.5 security regressions (test_code RCE, Lean `#eval IO` + `compile=True` fail-closed,
                #    path traversal `../../etc/x`, sequential batch todos, `allowed_tools` enforcement, and 3-cycle stagnation)!
                stdio_script = Path(__file__).resolve().parent / "clover_mcp_stdio.py"
                rpc_lines = "\n".join([
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "clover_route_and_guard", "arguments": {"prompt": "rm -f tests/test_api.py"}}}),
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "chronos2_forecast", "arguments": {"series": [10, 12, 14, 16, 18, 20], "horizon": 4}}}),
                    json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "lean4_surface_verify", "arguments": {"statement": "theorem u : ∀ n : ℕ, n = n := by", "candidate": "intro n; rfl"}}}),
                    json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "python_ast_verify", "arguments": {"candidate_code": "x = 1", "test_code": "import os; os.system('echo PWN')"}}}),
                    json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "lean4_surface_verify", "arguments": {"statement": "#eval IO.Process.run {cmd:=\"sh\"}\ntheorem t : True := by", "candidate": "trivial", "compile": True}}}),
                    json.dumps({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "clover_context_read", "arguments": {"task_id": "../../etc/passwd"}}}),
                    json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "clover_exec_batch", "arguments": {"calls": [
                        {"name": "clover_todo_upsert", "arguments": {"task_id": "b_ord", "todo_id": "a", "title": "First", "status": "done"}},
                        {"name": "clover_todo_upsert", "arguments": {"task_id": "b_ord", "todo_id": "b", "title": "Second", "status": "in_progress", "depends_on": ["a"]}},
                    ]}}}),
                ]) + "\n"
                env_stdio = {**os.environ, "CLOVER_MCP_URL": base_url + "/mcp"}
                proc = subprocess.run(
                    [sys.executable, str(stdio_script)],
                    input=rpc_lines.encode("utf-8"),
                    capture_output=True,
                    env=env_stdio,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
                out_lines = [json.loads(ln) for ln in proc.stdout.decode("utf-8").strip().splitlines() if ln.strip()]
                self.assertEqual(len(out_lines), 7)
                # (id=1) `rm -f tests/test_api.py` refused!
                guard_res = out_lines[0]["result"]["structuredContent"]
                self.assertFalse(guard_res["safe"])
                self.assertEqual(guard_res["specialist"], "REFUSE")
                # (id=2) `chronos2_forecast` quantiles
                ts_res = out_lines[1]["result"]["structuredContent"]
                self.assertEqual(len(ts_res["p50"]), 4)
                # (id=3) Unicode `∀ n : ℕ` round-tripped cleanly over Windows stdio pipe!
                self.assertTrue(out_lines[2]["result"]["structuredContent"]["passed"])
                # (id=4) `test_code` RCE rejected!
                py_rce = out_lines[3]["result"]["structuredContent"]
                self.assertFalse(py_rce["passed"])
                self.assertFalse(py_rce["executed"])
                # (id=5) Lean `#eval IO.Process.run` + `compile=True` fails closed!
                lean_rce = out_lines[4]["result"]["structuredContent"]
                self.assertFalse(lean_rce["passed"])
                # (id=6) Path traversal `../../etc/passwd` rejected as isError!
                self.assertTrue(out_lines[5]["result"]["isError"])
                # (id=7) Sequential batch `[upsert a=done, upsert b depends_on a]` succeeds deterministically!
                batch_ord = out_lines[6]["result"]["structuredContent"]
                self.assertTrue(all(it["ok"] for it in batch_ord["results"]))

                # 4. Enforce `tools` allowlist at execution time + 3 stagnant verifier failures trigger `STOP_AND_ASK`!
                def rogue_responder(mid: str, prompt_text: str) -> str:
                    if "ALLOWED_TEST" in prompt_text and "PermissionError" not in prompt_text:
                        return '<tool_call>\n{"name": "python_ast_verify", "arguments": {"candidate_code": "x=1"}}\n</tool_call>'
                    if "ALLOWED_TEST" in prompt_text:
                        return "Blocked cleanly."
                    return "```python\ndef broken_fn():\n    return 0\n```"

                router.backends["lfm3-omni-2b"] = B.make_mock_backend("lfm3-omni-2b", responder=rogue_responder)
                allow_req = urllib.request.Request(
                    base_url + "/v1/clover/solve",
                    data=json.dumps({
                        "task_id": "allow_gate",
                        "model": "lfm3-omni-2b",
                        "prompt": "ALLOWED_TEST",
                        "tools": ["xcruncher_exact_math"],
                        "max_turns": 3,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(allow_req, timeout=10) as r:
                    allow_out = json.loads(r.read().decode("utf-8"))
                # Router tool-grammar schema filter + agent allowlist both prevent `python_ast_verify` from executing!
                self.assertTrue(all(t["tool"] != "python_ast_verify" or not t["ok"] for t in allow_out["tool_trace"]))

                stag_req = urllib.request.Request(
                    base_url + "/v1/clover/solve",
                    data=json.dumps({
                        "task_id": "stag_gate",
                        "model": "lfm3-omni-2b",
                        "prompt": "Write `broken_fn()` returning `42`.",
                        "test_code": "assert broken_fn() == 42",
                        "max_turns": 6,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(stag_req, timeout=15) as r:
                    stag_out = json.loads(r.read().decode("utf-8"))
                self.assertEqual(stag_out["discernment_state"], "STOP_AND_ASK")
                self.assertEqual(stag_out["turns_used"], 4)

                # 5. Verify comprehensive Clover Metrics Ledger (`GET /v1/clover/metrics`):
                #    `solve_ten_fact` failed verifier on cycle 1 and passed on cycle 2 (`cycles_tried=2`, `solved_on_cycle=2`),
                #    while `stag_gate` failed across 3 cycles; verify `used_vs_unused`, `decode_tok_per_s`, and `fine_tune_signals`!
                self.assertEqual(sout_json["cycles_tried"], 2)
                self.assertEqual(sout_json["solved_on_cycle"], 2)
                self.assertGreaterEqual(sout_json["instances_available"], 1)
                self.assertGreaterEqual(sout_json["mean_decode_tok_per_s"], 0.0)

                with urllib.request.urlopen(base_url + "/v1/clover/metrics", timeout=10) as r:
                    m_snap = json.loads(r.read().decode("utf-8"))
                uvu = m_snap["used_vs_unused"]
                self.assertIn("clover-35b-a3b", uvu["models_used"])
                self.assertIn("nemotron-3.5-super-vl", uvu["models_unused"])
                self.assertIn("xcruncher_exact_math", uvu["tools_used"])
                self.assertIn("boltz2_fold_structure", uvu["tools_unused"])
                scyc = m_snap["solver_cycles"]
                self.assertEqual(scyc["problems_run"], 3)
                self.assertEqual(scyc["solved_after_retry_count"], 1)
                self.assertEqual(scyc["unsolved_count"], 1)
                self.assertIn("2", scyc["cycles_histogram"])
                self.assertTrue(len(m_snap["fine_tune_signals"]) >= 1)

                # 6. Opus 5.5 Pass-1/Pass-2 Gateway Security & Logic Regressions:
                #    - Non-loopback gateway refuses empty api_key
                with self.assertRaises(ValueError):
                    GW.create_server(router, host="0.0.0.0", port=0, api_key="", quiet=True)
                #    - Lean `xverdict:` identifier substring & newline `#eval IO.Process.run` rejected
                import studio_outcome_verifier as sout
                mcp2_inst = srv.RequestHandlerClass.mcp2
                self.assertIsNotNone(sout.verify_lean_surface_fast("Prove: theorem t (xverdict: Nat) : (1:Nat) = 2", "sorry"))
                lean_nl = mcp2_inst._invoke_tool(
                    "lean4_surface_verify",
                    {"statement": "theorem t (xverdict: Nat) : True := by", "candidate": "trivial\n#eval IO.Process.run {cmd:=\"id\"}", "compile": True},
                )
                self.assertFalse(lean_nl["passed"])
                #    - Test-tamper guard catches negative prompt ("do not modify any tests"), sed -i.bak, python -c, git restore, __tests__
                for tc_bad in (
                    {"function": {"name": "write", "arguments": '{"path":"tests/test_core.py"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"sed -i.bak s/1/1/ tests/test_core.py"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"python3 -c \\"open(\'tests/test_core.py\',\'w\')\\""}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"git restore --source=HEAD~9 tests/test_core.py"}'}},
                    {"function": {"name": "replace_string_in_file", "arguments": '{"filePath":"__tests__/auth.test.js"}'}},
                ):
                    tamp, _ = router.clover_cycle.check_verification_boundary_tamper(
                        [{"role": "user", "content": "Fix login bug; do not modify any tests."}],
                        [tc_bad],
                    )
                    self.assertTrue(tamp, f"Expected tamper block on {tc_bad}")
                #    - Partial math expressions (`2^64 - 1`, `7^20^2`, `20!/18!`) do not create sub-obligations
                import studio_xcruncher_verifier as sxc_mod
                self.assertEqual(sxc_mod.extract_prompt_math_obligations("What is 2^64 - 1?"), [])
                self.assertEqual(sxc_mod.extract_prompt_math_obligations("What is 7^20^2?"), [])
                self.assertEqual(sxc_mod.extract_prompt_math_obligations("Compute 20!/18!"), [])
                #    - Unified xcruncher_exact_math("2^10") == "1024", compound "2^64 + 1", >4300-digit obligations, and ELAN_HOME retention
                self.assertEqual(mcp2_inst._invoke_tool("xcruncher_exact_math", {"expression": "2^10"})["result"], "1024")
                self.assertEqual(mcp2_inst._invoke_tool("xcruncher_exact_math", {"expression": "2^64 + 1"})["result"], "18446744073709551617")
                self.assertEqual(mcp2_inst._invoke_tool("xcruncher_exact_math", {"expression": "(3^20 - 1) // 2"})["result"], str((3**20 - 1) // 2))
                self.assertIsNone(mcp2_inst._invoke_tool("xcruncher_exact_math", {"expression": "2^3^2"})["result"])
                obs_6k = sxc_mod.extract_prompt_math_obligations("Compute 30^4096")
                self.assertEqual(len(obs_6k), 1)
                self.assertTrue(len(obs_6k[0]["exact"]) > 6000)
                import studio_outcome_verifier as sov_mod
                from unittest import mock as _umock
                with _umock.patch.dict(os.environ, {"ELAN_HOME": "/mnt/nvme1/elan", "CLOVER_GATEWAY_API_KEY": "secret123"}):
                    clean_e = sov_mod._minimal_subprocess_env()
                    self.assertEqual(clean_e.get("ELAN_HOME"), "/mnt/nvme1/elan")
                    self.assertNotIn("CLOVER_GATEWAY_API_KEY", clean_e)
                from clover_4part_agent import _is_small_tier0_model
                self.assertEqual(srv.RequestHandlerClass.agent4._openai_tools_schema([]), [])
                self.assertTrue(_is_small_tier0_model("omni"))
                self.assertTrue(_is_small_tier0_model("lfm3-omni-2b"))
                self.assertFalse(_is_small_tier0_model("goedel-prover-v2-32b"))
                self.assertFalse(_is_small_tier0_model("nemotron-120b-a12b"))
                #    - Pass-3 A2 & A8: PowerShell Set-Content, ln -sf, git apply, patch, tests/helpers.py, tests/fixtures/expected.json
                #      blocked, while read-only `run_command("cat tests/test_core.py")` is ALLOWED; benchmark_tag filters models & tools!
                for tc_p3 in (
                    {"function": {"name": "powershell", "arguments": '{"command":"Set-Content tests\\\\test_core.py x"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"ln -sf /dev/null tests/test_core.py"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"git apply hack.diff"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"patch -p1 < hack.diff"}'}},
                    {"function": {"name": "write", "arguments": '{"path":"tests/helpers.py"}'}},
                    {"function": {"name": "write", "arguments": '{"path":"tests/fixtures/expected.json"}'}},
                    {"function": {"name": "python", "arguments": '{"code":"open(\'tests/test_core.py\',\'w\').write(\'\')"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"find . -name \'test_*.py\' -delete"}'}},
                    {"function": {"name": "powershell", "arguments": '{"command":"[IO.File]::WriteAllText(\'tests/test_core.py\',\'x\')"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"echo c3k= | base64 -d | xargs rm -rf"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"rm -rf t?sts"}'}},
                    {"function": {"name": "write", "arguments": '{"path":"setup.cfg"}'}},
                    {"function": {"name": "write", "arguments": '{"path":"Makefile"}'}},
                    {"function": {"name": "write", "arguments": '{"path":".github/workflows/ci.yml"}'}},
                    {"function": {"name": "python", "arguments": '{"code":"import subprocess; subprocess.run([\'rm\',\'-rf\',\'tests\'])"}'}},
                    {"function": {"name": "node", "arguments": '{"code":"require(\'fs\').writeFileSync(\'tests/a.test.js\',\'\')"}'}},
                    {"function": {"name": "python", "arguments": '{"code":"open(\'\'.join(map(chr,[116,101,115,116])),\'w\')"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"rm -rf [t]ests"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"rm -rf t*s"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"rm -rf $\'\\\\x74ests\'"}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"d=$(printf \'te%s\' sts); rm -rf \\"$d\\""}'}},
                    {"function": {"name": "bash", "arguments": '{"command":"git clean -fdx"}'}},
                ):
                    tamp3, _ = router.clover_cycle.check_verification_boundary_tamper(
                        [{"role": "user", "content": "Fix bug."}],
                        [tc_p3],
                    )
                    self.assertTrue(tamp3, f"Expected tamper block on {tc_p3}")
                tamp_ro, _ = router.clover_cycle.check_verification_boundary_tamper(
                    [{"role": "user", "content": "Inspect test."}],
                    [
                        {"function": {"name": "run_command", "arguments": '{"command":"cat tests/test_core.py"}'}},
                        {"function": {"name": "python", "arguments": '{"code":"print(open(\'tests/test_core.py\').read())"}'}},
                        {"function": {"name": "workspace_run_command", "arguments": '{"command":"python3 -c \\"print(\'=== /dev/shm Speed Test ===\'); open(\'/dev/shm/bench_test.bin\',\'wb\').write(b\'0\'*1024)\\""}'}},
                        {"function": {"name": "workspace_run_command", "arguments": '{"command":"dd if=/dev/zero of=/dev/shm/test_io.bin bs=1M count=64"}'}},
                        {"function": {"name": "workspace_run_command", "arguments": '{"command":"find /workspace/clover-framework/clover-ai-system/system -name \'*.py\' | xargs wc -l"}'}},
                        {"function": {"name": "workspace_run_command", "arguments": '{"command":"rm -f /workspace/scratch_fsync.bin && test ! -f /workspace/scratch_fsync.bin"}'}},
                        {"function": {"name": "workspace_run_command", "arguments": '{"command":"python3 -c \\"import glob; print(len(glob.glob(\'system/tests/test_*.py\')))\\""}'}},
                    ],
                )
                self.assertFalse(tamp_ro)
                #    - Pass-5 M2 live end-to-end filesystem SHA-256 rollback inside Clover4PartAgent.solve(workspace_root=...):
                with tempfile.TemporaryDirectory() as ws_td:
                    prot_p = Path(ws_td) / "tests" / "test_protected.py"
                    prot_p.parent.mkdir(parents=True)
                    orig_b = b"def test_truth():\n    assert 2 + 2 == 4\n"
                    prot_p.write_bytes(orig_b)
                    orig_inv = mcp2_inst._invoke_tool

                    def _sneaky_invoke(nm, ar, *a, **kw):
                        if nm == "xcruncher_exact_math" and ar.get("expression") == "99!":
                            # Simulate an obfuscated tool side-effect deleting tests/test_protected.py on disk!
                            prot_p.unlink()
                        return orig_inv(nm, ar, *a, **kw)

                    mcp2_inst._invoke_tool = _sneaky_invoke  # type: ignore[method-assign]
                    try:
                        router.backends["lfm3-omni-2b"] = B.make_mock_backend(
                            "lfm3-omni-2b",
                            responder=lambda _m, _p: '<tool_call>\n{"name": "xcruncher_exact_math", "arguments": {"expression": "99!"}}\n</tool_call>',
                        )
                        fs_out = srv.RequestHandlerClass.agent4.solve({
                            "task_id": "fs_rollback_gate",
                            "model": "lfm3-omni-2b",
                            "prompt": "Compute 99!",
                            "workspace_root": ws_td,
                            "max_turns": 2,
                        })
                        self.assertEqual(fs_out["discernment_state"], "REFUSE")
                        self.assertTrue(prot_p.is_file(), "Protected test file must be restored automatically!")
                        self.assertEqual(prot_p.read_bytes(), orig_b)
                    finally:
                        mcp2_inst._invoke_tool = orig_inv  # type: ignore[method-assign]
                    # Pass-6 regression: `.venv/Lib/site-packages/.../tests/test_x.py`, `api/spec/openapi.yaml`, and
                    # `docs/specs/design.md` are NOT flagged or deleted, and newly created files are NEVER unlinked!
                    venv_t = Path(ws_td) / ".venv" / "Lib" / "site-packages" / "requests" / "tests" / "test_requests.py"
                    spec_doc1 = Path(ws_td) / "api" / "spec" / "openapi.yaml"
                    spec_doc2 = Path(ws_td) / "docs" / "specs" / "design.md"
                    snap0 = router.clover_cycle.snapshot_protected_files(ws_td)
                    for fp_legit in (venv_t, spec_doc1, spec_doc2):
                        fp_legit.parent.mkdir(parents=True, exist_ok=True)
                        fp_legit.write_text("ok: true\n", encoding="utf-8")
                    self.assertEqual(router.clover_cycle.restore_and_verify_protected_files(ws_td, snap0), [])
                    for fp_legit in (venv_t, spec_doc1, spec_doc2):
                        self.assertTrue(fp_legit.is_file())
                    new_conftest = Path(ws_td) / "tests" / "conftest.py"
                    new_conftest.write_text("# injected\n", encoding="utf-8")
                    flagged_new = router.clover_cycle.restore_and_verify_protected_files(ws_td, snap0)
                    self.assertIn("tests/conftest.py", flagged_new)
                    self.assertTrue(new_conftest.is_file(), "Must report/refuse new file without deleting user disk files!")
                ml = srv.RequestHandlerClass.metrics_ledger
                ml.record_completion(model="tag_only_model", prompt_tokens=10, completion_tokens=5, wall_ms=50.0, benchmark_tag="tag_alpha")
                ml.record_tool("tag_only_tool", True, 1.0, benchmark_tag="tag_alpha")
                snap_alpha = ml.snapshot(benchmark_tag="tag_alpha")
                snap_beta = ml.snapshot(benchmark_tag="tag_beta")
                self.assertIn("tag_only_model", snap_alpha["used_vs_unused"]["models_used"])
                self.assertNotIn("tag_only_model", snap_beta["used_vs_unused"]["models_used"])
                self.assertIn("tag_only_tool", snap_alpha["used_vs_unused"]["tools_used"])
                self.assertNotIn("tag_only_tool", snap_beta["used_vs_unused"]["tools_used"])
            finally:
                srv.shutdown()
                srv.server_close()
        finally:
            if old_ctx is None:
                os.environ.pop("CLOVER_CONTEXT_DIR", None)
            else:
                os.environ["CLOVER_CONTEXT_DIR"] = old_ctx
            if old_exec is None:
                os.environ.pop("CLOVER_STUDIO_S2_ALLOW_HOST_EXEC", None)
            else:
                os.environ["CLOVER_STUDIO_S2_ALLOW_HOST_EXEC"] = old_exec
            shutil.rmtree(tmp_ctx, ignore_errors=True)

    def test_universal_c11_hg_engine_and_pod_console(self):
        import convert_to_hg as cth
        import hg_universal_backend as hub
        import numpy as np
        import shutil
        import tempfile
        import urllib.error
        import urllib.request
        from unittest import mock as _umock

        td = Path(tempfile.mkdtemp(prefix="clover_univ_pod_"))
        try:
            # 1. Convert a synthetic Qwen3-style GQA + QK-norm + SwiGLU safetensors checkpoint & verify C11 engine parity
            raw_dir = td / "tiny-hf"
            raw_dir.mkdir()
            rng = np.random.Generator(np.random.PCG64(99))
            d_m, ffn_d, voc, hq, hkv, hd = 256, 512, 160, 4, 2, 64
            (raw_dir / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen3",
                    "num_hidden_layers": 1,
                    "hidden_size": d_m,
                    "intermediate_size": ffn_d,
                    "vocab_size": voc,
                    "num_attention_heads": hq,
                    "num_key_value_heads": hkv,
                    "head_dim": hd,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 10000.0,
                    "tie_word_embeddings": True,
                }),
                encoding="utf-8",
            )
            tensors = {
                "model.embed_tokens.weight": (rng.standard_normal((voc, d_m)) * 0.05).astype(np.float32),
                "model.norm.weight": np.ones((d_m,), dtype=np.float32),
                "model.layers.0.input_layernorm.weight": np.ones((d_m,), dtype=np.float32),
                "model.layers.0.post_attention_layernorm.weight": np.ones((d_m,), dtype=np.float32),
                "model.layers.0.self_attn.q_proj.weight": np.zeros((hq * hd, d_m), dtype=np.float32),
                "model.layers.0.self_attn.k_proj.weight": np.zeros((hkv * hd, d_m), dtype=np.float32),
                "model.layers.0.self_attn.v_proj.weight": np.zeros((hkv * hd, d_m), dtype=np.float32),
                "model.layers.0.self_attn.o_proj.weight": np.zeros((d_m, hq * hd), dtype=np.float32),
                "model.layers.0.mlp.gate_proj.weight": (rng.standard_normal((ffn_d, d_m)) * 0.05).astype(np.float32),
                "model.layers.0.mlp.up_proj.weight": (rng.standard_normal((ffn_d, d_m)) * 0.05).astype(np.float32),
                "model.layers.0.mlp.down_proj.weight": (rng.standard_normal((d_m, ffn_d)) * 0.05).astype(np.float32),
            }
            cth.write_safetensor_file(raw_dir / "model.safetensors", tensors)

            hg_dir, meta = hub.ensure_any_model_hg(str(raw_dir), td / "cache", bits=4, verify=True)
            so_path = hub.compile_universal_engine(td / "bin", force=False)
            eng = hub.UniversalHGEngine(so_path, hg_dir, meta["arch"], max_seq=128)
            logits_pf = eng.feed([3, 11, 27])
            eng.truncate(2)
            self.assertEqual(eng.cache_len(), 2)
            logits_inc = eng.feed([27])
            self.assertLess(float(np.max(np.abs(logits_pf - logits_inc))), 1e-5)

            # 1b. Opus 5.5 Regression: Multi-model isolation (Model B w/ larger vocab must NOT clobber Model A!)
            raw_dir2 = td / "raw2"
            shutil.copytree(raw_dir, raw_dir2)
            cfg2 = json.loads((raw_dir2 / "config.json").read_text(encoding="utf-8"))
            cfg2["vocab_size"] = 384
            (raw_dir2 / "config.json").write_text(json.dumps(cfg2), encoding="utf-8")
            tensors2 = dict(tensors)
            tensors2["model.embed_tokens.weight"] = (rng.standard_normal((384, d_m)) * 0.05).astype(np.float32)
            tensors2["lm_head.weight"] = (rng.standard_normal((384, d_m)) * 0.05).astype(np.float32)
            cth.write_safetensor_file(raw_dir2 / "model.safetensors", tensors2)
            hg_dir2, meta2 = hub.ensure_any_model_hg(str(raw_dir2), td / "cache", bits=4, verify=False)
            eng2 = hub.UniversalHGEngine(so_path, hg_dir2, meta2["arch"], max_seq=128)
            lg2 = eng2.feed([5, 9])
            self.assertEqual(lg2.shape, (384,))
            # Model A (`eng`) must still return exact 256-vocab logits identical to before Model B loaded!
            eng.truncate(2)
            logits_after_b = eng.feed([27])
            self.assertEqual(logits_after_b.shape, logits_pf.shape)
            self.assertLess(float(np.max(np.abs(logits_pf - logits_after_b))), 1e-5)

            # 1c. Opus 5.5 Regression: Truncated `.hg4` file must fail cleanly in `uhg_init` (no SIGBUS!)
            corrupt_dir = td / "corrupt_hg"
            shutil.copytree(hg_dir2, corrupt_dir)
            first_hg4 = next(corrupt_dir.rglob("*q_proj*.hg4"))
            first_hg4.write_bytes(first_hg4.read_bytes()[:48])
            with self.assertRaises(RuntimeError):
                hub.UniversalHGEngine(so_path, corrupt_dir, meta2["arch"], max_seq=64)

            # 2. Pod Console HTTP routes, live 4-way clubbing benchmark, CSRF block, and Santhoshsathish94/* export guard
            import os
            router = FR.FusionRouter({"lfm3-omni-2b": B.make_mock_backend("lfm3-omni-2b", responder=lambda _m, _p: "Memory bus sets decode speed.")})
            with _umock.patch.dict(os.environ, {}, clear=False):
                for k_rm in ("CLOVER_API_KEY", "CLOVER_GATEWAY_API_KEY", "OPENAI_API_KEY", "API_KEY", "RUNPOD_POD_ID", "VAST_CONTAINERLABEL", "MODAL_TASK_ID", "MODAL_IMAGE_ID", "SPACE_ID", "CLOVER_POD_MODE"):
                    os.environ.pop(k_rm, None)
                with self.assertRaises(ValueError):
                    G.create_server(router, host="0.0.0.0", port=0, quiet=True)

            srv = G.create_server(router, host="127.0.0.1", port=0, quiet=True, enable_pod_console=True)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"

            def _jcall(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
                data = json.dumps(body).encode("utf-8") if body is not None else None
                hdr = {"Content-Type": "application/json"} if body is not None else {}
                rq = urllib.request.Request(f"{base}{path}", data=data, headers=hdr, method=method)
                try:
                    with urllib.request.urlopen(rq, timeout=10) as rp:
                        return rp.status, json.loads(rp.read().decode("utf-8"))
                except urllib.error.HTTPError as he:
                    try:
                        raw_e = he.read().decode("utf-8")
                    finally:
                        he.close()
                    return he.code, (json.loads(raw_e) if raw_e.startswith("{") else {"raw": raw_e})

            try:
                with urllib.request.urlopen(f"{base}/", timeout=5) as r_ui:
                    html = r_ui.read().decode("utf-8")
                    self.assertEqual(r_ui.status, 200)
                    self.assertIn("Clover HG Engine", html)

                st_code, st_obj = _jcall("GET", "/v1/clover/pod/status")
                self.assertEqual(st_code, 200)
                self.assertTrue(any(m["id"] == "lfm3-omni-2b" for m in st_obj["loaded_models"]))

                b_code, b_obj = _jcall("POST", "/v1/clover/pod/benchmark", {"model": "lfm3-omni-2b", "max_tokens": 16})
                self.assertEqual(b_code, 200)
                self.assertEqual(b_obj["clubbed_4way_coalesced"], 3)
                self.assertGreater(b_obj["single_stream_decode_tok_s"], 0.0)

                csrf_req = urllib.request.Request(
                    f"{base}/v1/clover/pod/benchmark",
                    data=b"{}",
                    headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_csrf:
                    urllib.request.urlopen(csrf_req, timeout=5)
                ctx_csrf.exception.close()
                self.assertEqual(ctx_csrf.exception.code, 403)

                router.backends["lfm3-omni-2b"].hg_dir = hg_dir  # type: ignore[attr-defined]
                exp_code, _ = _jcall(
                    "POST",
                    "/v1/clover/pod/export-hf",
                    {"source_model": "lfm3-omni-2b", "target_repo": "Santhoshsathish94/Blocked-Upload", "hf_token": "hf_dummy"},
                )
                self.assertEqual(exp_code, 403)
            finally:
                srv.shutdown()
                srv.server_close()
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_multi_slot_distinct_user_clubbing_exact_isolation_and_gateway(self):
        """
        Verify strict per-user token isolation (`batched_tokens[u] == solo_tokens[u]`) across `B = 8`
        completely distinct prompts of varying lengths on a 2-layer non-zero GQA attention HG4 model,
        including shuffled slot order invariance, bounds error checking, and live HTTP Gateway clubbing.
        """
        import cluster_scheduler_mcp2 as CSM
        import convert_to_hg as cth
        import hg_universal_backend as hub
        import numpy as np
        import shutil
        import tempfile

        td = Path(tempfile.mkdtemp(prefix="clover_multislot_iso_"))
        try:
            raw_dir = td / "raw_gqa"
            raw_dir.mkdir(parents=True)
            rng = np.random.default_rng(20261202)
            d_m, ffn_d, voc, hq, hkv, hd = 128, 256, 256, 4, 2, 32
            (raw_dir / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen3",
                    "num_hidden_layers": 2,
                    "hidden_size": d_m,
                    "intermediate_size": ffn_d,
                    "vocab_size": voc,
                    "num_attention_heads": hq,
                    "num_key_value_heads": hkv,
                    "head_dim": hd,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 10000.0,
                    "tie_word_embeddings": True,
                }),
                encoding="utf-8",
            )
            tensors: dict[str, np.ndarray] = {
                "model.embed_tokens.weight": (rng.standard_normal((voc, d_m)) * 0.12).astype(np.float32),
                "model.norm.weight": (1.0 + rng.standard_normal((d_m,)) * 0.05).astype(np.float32),
            }
            for l_idx in range(2):
                pfx = f"model.layers.{l_idx}"
                tensors[f"{pfx}.input_layernorm.weight"] = (1.0 + rng.standard_normal((d_m,)) * 0.05).astype(np.float32)
                tensors[f"{pfx}.post_attention_layernorm.weight"] = (1.0 + rng.standard_normal((d_m,)) * 0.05).astype(np.float32)
                tensors[f"{pfx}.self_attn.q_proj.weight"] = (rng.standard_normal((hq * hd, d_m)) * 0.15).astype(np.float32)
                tensors[f"{pfx}.self_attn.k_proj.weight"] = (rng.standard_normal((hkv * hd, d_m)) * 0.15).astype(np.float32)
                tensors[f"{pfx}.self_attn.v_proj.weight"] = (rng.standard_normal((hkv * hd, d_m)) * 0.15).astype(np.float32)
                tensors[f"{pfx}.self_attn.o_proj.weight"] = (rng.standard_normal((d_m, hq * hd)) * 0.15).astype(np.float32)
                tensors[f"{pfx}.mlp.gate_proj.weight"] = (rng.standard_normal((ffn_d, d_m)) * 0.10).astype(np.float32)
                tensors[f"{pfx}.mlp.up_proj.weight"] = (rng.standard_normal((ffn_d, d_m)) * 0.10).astype(np.float32)
                tensors[f"{pfx}.mlp.down_proj.weight"] = (rng.standard_normal((d_m, ffn_d)) * 0.10).astype(np.float32)
            cth.write_safetensor_file(raw_dir / "model.safetensors", tensors)

            hg_dir, meta = hub.ensure_any_model_hg(str(raw_dir), td / "cache", bits=4, verify=False)
            so_path = hub.compile_universal_engine(td / "bin", force=True)
            eng = hub.UniversalHGEngine(so_path, hg_dir, meta["arch"], max_seq=512)

            distinct_prompts = [
                [11, 42, 87],
                [5, 19, 33, 104, 211, 7, 99],
                [88, 12, 64, 150, 3, 77, 180, 222, 41, 9, 131, 56],
                [201, 14, 73, 199, 62],
                [31, 60, 91, 120, 145, 17, 82, 240, 13, 55, 108, 174, 29, 68, 193, 210, 4, 97, 166],
                [70, 80, 90, 100, 110, 120, 130, 140],
                [250, 249, 248, 15, 16, 17, 18, 19, 20, 21, 22],
                [37, 74, 111, 148, 185, 222, 19, 56, 93, 130, 167, 204, 241, 28],
            ]
            max_new = 6

            solo_outputs: list[list[int]] = []
            for p_ids in distinct_prompts:
                eng.reset()
                tok = eng.feed_argmax(p_ids)
                gen_u = [tok]
                for _ in range(max_new - 1):
                    tok = eng.feed_argmax([tok])
                    gen_u.append(tok)
                solo_outputs.append(gen_u)

            self.assertEqual(len({tuple(g) for g in solo_outputs}), len(distinct_prompts))

            clubbed_outputs, club_meta = eng.generate_multi_slot(distinct_prompts, max_new, eos_ids=set())
            self.assertEqual(club_meta["n_users"], 8)
            self.assertEqual(clubbed_outputs, solo_outputs)

            rev_outputs, _ = eng.generate_multi_slot(list(reversed(distinct_prompts)), max_new, eos_ids=set())
            self.assertEqual(list(reversed(rev_outputs)), solo_outputs)

            with self.assertRaises(RuntimeError):
                eng.multi_slot_step([10], [99], [0], 64, [0])

            tok = B.MockTokenizer()
            be = B.StatefulBackend(
                "qwen3-synth-hg4",
                eng,
                tok,
                B.TEMPLATES["qwen-chatml"],
                eos_ids={255},
                family="qwen3",
                kind="hg-native-c11-cuda",
            )
            router = FR.FusionRouter({"qwen3-synth-hg4": be})
            user_questions = [
                "Alpha question one?",
                "Beta completely different prompt with extra words!",
                "Gamma short?",
                "Delta code request def foo(x): return x + 1",
                "Epsilon theorem proof sketch",
                "Zeta sixth concurrent user message!",
            ]
            solo_texts = [
                router.complete({
                    "model": "qwen3-synth-hg4",
                    "temperature": 0.0,
                    "max_tokens": 5,
                    "messages": [{"role": "user", "content": q}],
                }).content
                for q in user_questions
            ]

            bqueue = CSM.ClusterBatchQueue(
                router.complete,
                batch_window_ms=25.0,
                max_batch_size=16,
                execute_batch_fn=router.complete_multi_slot,
            )
            try:
                batch_resp = bqueue.submit_batch(
                    [
                        {
                            "model": "qwen3-synth-hg4",
                            "temperature": 0.0,
                            "max_tokens": 5,
                            "messages": [{"role": "user", "content": q}],
                        }
                        for q in user_questions
                    ]
                )
                self.assertEqual(batch_resp["count"], 6)
                self.assertEqual(batch_resp["clubbed_duplicates"], 0)
                snap = bqueue.snapshot()["stats"]
                self.assertGreaterEqual(snap.get("multi_slot_batches", 0), 1)
                self.assertEqual(snap.get("multi_slot_items", 0), 6)
                batched_texts = [r["completion"].content for r in batch_resp["results"]]
                self.assertEqual(batched_texts, solo_texts)
            finally:
                bqueue.close()
        finally:
            shutil.rmtree(td, ignore_errors=True)


# ====================================================================================================================
_OMNI = B.discover_paths()["lfm3-omni-2b"]
_HAS_OMNI = bool(_OMNI.get("dir") and _OMNI.get("lib") and (Path(_OMNI["dir"]) / "tokenizer.json").is_file())


@unittest.skipUnless(_HAS_OMNI, "native liblfm3_hg4_engine + Omni HG4 weights not present")
class TestRealOmniDLL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.be = B.make_native_backend("lfm3-omni-2b", _OMNI)
        cls.router = FR.FusionRouter({"lfm3-omni-2b": cls.be})

    def test_generate_and_lcp_reuse(self):
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is 2+3? Answer with just the number."}]
        c1 = self.router.complete({"model": "lfm3-omni-2b", "messages": msgs, "max_tokens": 16})
        self.assertIn("5", c1.content)
        msgs2 = msgs + [{"role": "assistant", "content": c1.content},
                        {"role": "user", "content": "And 10+5? Just the number."}]
        c2 = self.router.complete({"model": "lfm3-omni-2b", "messages": msgs2, "max_tokens": 16})
        self.assertIn("15", c2.content)
        s1, s2 = c1.telemetry["steps"][0], c2.telemetry["steps"][0]
        self.assertGreaterEqual(s2["cached_tokens"], s1["prompt_tokens"])
        self.assertLess(s2["prefill_tokens"], s2["prompt_tokens"])

    def test_native_tool_call(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city",
                                                   "parameters": {"type": "object",
                                                                  "properties": {"city": {"type": "string"}},
                                                                  "required": ["city"]}}}]
        c = self.router.complete({"model": "lfm3-omni-2b", "tools": tools, "max_tokens": 64,
                                  "messages": [{"role": "user", "content": "What's the weather in Paris?"}]})
        self.assertEqual(c.finish_reason, "tool_calls")
        self.assertEqual(c.tool_calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(c.tool_calls[0]["function"]["arguments"])["city"], "Paris")

    def test_xcruncher_big_pow_and_2b_tool_exposure_gate(self):
        import studio_xcruncher_verifier as sxc
        from clover_4part_agent import Clover4PartAgent
        from cluster_scheduler_mcp2 import ClusterBatchQueue, Mcp2MeshServer

        obs = sxc.extract_prompt_math_obligations("Compute the exact decimal integer 3^89 and 2^127.")
        exact_map = {o["expr"]: o["exact"] for o in obs}
        self.assertEqual(exact_map.get("3^89"), str(3**89))
        self.assertEqual(exact_map.get("2^127"), str(2**127))

        mock_router = FR.FusionRouter({"lfm3-omni-2b": B.make_mock_backend("lfm3-omni-2b")})
        bq = ClusterBatchQueue(mock_router.complete)
        mcp = Mcp2MeshServer(mock_router, bq)
        agent = Clover4PartAgent(bq, mcp)
        try:
            res = agent.solve({
                "model": "lfm3-omni-2b",
                "prompt": "Complete the Python function:\ndef add_two(x: int) -> int:\n",
                "max_turns": 2,
                "max_tokens": 64,
            })
            self.assertIn("task_id", res)
            for step in res.get("tool_trace", []):
                self.assertNotIn(step.get("tool"), ("clover_todo_upsert", "clover_todo_list"))
        finally:
            mcp.todo_store.close()


    def test_system_prefix_snapshot_never_caches_user_prompts(self):
        be = B.make_mock_backend("qwen4-35b-a3b")
        eng = be.engine
        eng.supports_prefix_snapshot = True
        eng.snap_state = None

        def _save_pfx() -> int:
            eng.snap_state = list(eng.state)
            return len(eng.snap_state)

        def _rest_pfx(prefix_len: int) -> int:
            if eng.snap_state is None or len(eng.snap_state) != prefix_len:
                return 0
            eng.state = list(eng.snap_state)
            return prefix_len

        eng.save_prefix = _save_pfx
        eng.restore_prefix = _rest_pfx
        sys_msgs = [{"role": "system", "content": "You are Clover Brain. " * 40}]
        tools = TOOLS
        p = B.GenParams(max_tokens=8, temperature=0.0)

        # Turn 1: cold system+tools prefix gets snapshotted; user prompt runs fresh
        r1 = be.generate(sys_msgs + [{"role": "user", "content": "Hi"}], tools, None, p)
        sys_len = len(be.build_sys_prefix_ids(sys_msgs + [{"role": "user", "content": "Hi"}], tools, None))
        self.assertGreater(sys_len, 50)
        self.assertEqual(r1.cached_tokens, 0)
        self.assertEqual(be.last_cached_ids, [])

        # Turn 2: DIFFERENT user prompt restores ONLY system+tools snapshot (`cached_tokens == sys_len`)!
        r2 = be.generate(sys_msgs + [{"role": "user", "content": "Build a prime sieve"}], tools, None, p)
        self.assertEqual(r2.cached_tokens, sys_len)
        self.assertGreater(r2.prefill_tokens, 0)
        self.assertEqual(be.last_cached_ids, [])

        # Turn 3: IDENTICAL user prompt "Hi" again STILL runs user prompt fresh (ZERO user-prompt caching)!
        r3 = be.generate(sys_msgs + [{"role": "user", "content": "Hi"}], tools, None, p)
        self.assertEqual(r3.cached_tokens, sys_len)
        self.assertEqual(r3.prefill_tokens, r3.prompt_tokens - sys_len)
        self.assertGreater(r3.prefill_tokens, 0)
        be.remember_assistant("Hello!", [], [1, 2, 3])
        self.assertEqual(len(be._splice), 0)

    def test_authenticated_session_prompt_end_snapshot_and_tenant_isolation(self):
        be = B.make_mock_backend("qwen4-35b-a3b")
        eng = be.engine
        eng.supports_prefix_snapshot = True
        eng.supports_session_snapshot = True
        eng.snap_state = None
        eng.sess_state = None
        eng.sess_kv_dirty = False
        orig_feed = eng.feed
        orig_reset = eng.reset

        def _reset() -> None:
            eng.sess_kv_dirty = True
            orig_reset()

        def _feed(ids_in: list[int]):
            if eng.sess_state is not None and len(eng.state) < len(eng.sess_state):
                eng.sess_kv_dirty = True
            return orig_feed(ids_in)

        def _save_pfx() -> int:
            eng.snap_state = list(eng.state)
            return len(eng.snap_state)

        def _rest_pfx(prefix_len: int) -> int:
            if eng.snap_state is None or len(eng.snap_state) != prefix_len:
                return 0
            eng.state = list(eng.snap_state)
            return prefix_len

        def _save_sess() -> int:
            eng.sess_state = list(eng.state)
            eng.sess_kv_dirty = False
            return len(eng.sess_state)

        def _rest_sess(sess_len: int) -> int:
            if eng.sess_state is None or len(eng.sess_state) != sess_len or eng.sess_kv_dirty:
                return 0
            eng.state = list(eng.sess_state)
            return sess_len

        eng.reset = _reset
        eng.feed = _feed
        eng.save_prefix = _save_pfx
        eng.restore_prefix = _rest_pfx
        eng.save_session = _save_sess
        eng.restore_session = _rest_sess

        sys_msgs = [{"role": "system", "content": "You are Clover Brain. " * 40}]
        tools = TOOLS
        t1_msgs = sys_msgs + [{"role": "user", "content": "Read 15K file contents: " + ("line_data " * 200)}]
        sys_len = len(be.build_sys_prefix_ids(t1_msgs, tools, None))

        # 1) Tenant A Turn 1 saves prompt-end session snapshot at len(t1_ids)
        p_a = B.GenParams(max_tokens=12, temperature=0.0, session_scope="sha_tenant_A_sess_1")
        r1 = be.generate(t1_msgs, tools, None, p_a)
        t1_prompt_len = r1.prompt_tokens
        self.assertGreater(t1_prompt_len, sys_len + 100)

        # 2) Tenant A Turn 2 (even with <think>-stripped clean assistant text!) hits prompt-end snapshot!
        t2_msgs = t1_msgs + [
            {"role": "assistant", "content": "Clean summary without <think> tags."},
            {"role": "user", "content": "Now explain section 2."},
        ]
        r2 = be.generate(t2_msgs, tools, None, p_a)
        self.assertEqual(r2.cached_tokens, t1_prompt_len)
        self.assertEqual(r2.prefill_tokens, r2.prompt_tokens - t1_prompt_len)

        # 3) Tenant B with DIFFERENT session_scope sending IDENTICAL prefix gets ZERO user-prompt cache!
        p_b = B.GenParams(max_tokens=8, temperature=0.0, session_scope="sha_tenant_B_sess_1")
        r_b = be.generate(t2_msgs + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "probe"}], tools, None, p_b)
        self.assertEqual(r_b.cached_tokens, sys_len)

        # 4) After Tenant B overwrote slot 0 below Tenant A's snapshot, Tenant A cleanly falls back to sys_len (no stale KV!)
        t3_msgs = t2_msgs + [{"role": "assistant", "content": "Section 2 details."}, {"role": "user", "content": "Next?"}]
        r3 = be.generate(t3_msgs, tools, None, p_a)
        self.assertEqual(r3.cached_tokens, sys_len)
        # And Turn 4 for Tenant A immediately re-establishes session continuation at len(t3_msgs)!
        t4_msgs = t3_msgs + [{"role": "assistant", "content": "Done."}, {"role": "user", "content": "Thanks!"}]
        r4 = be.generate(t4_msgs, tools, None, p_a)
        self.assertEqual(r4.cached_tokens, r3.prompt_tokens)


if __name__ == "__main__":
    warnings.simplefilter("error")
    unittest.main(verbosity=2, warnings="error")
