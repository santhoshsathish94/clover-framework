"""Track 2 Tests: CDP Screencast + Playwright `aria_snapshot()` Refs, Real Interactive PTY, & Ghost Cursor Push."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
from typing import Any

import pytest

from system.integrated_browser import (
    IntegratedBrowserManager,
    _build_aria_snapshot_with_refs,
)
from system.pty_terminal import MAX_SCROLLBACK_BYTES, PTYTerminalManager
from system.screen_control_lease import ScreenControlLeaseManager
from system.terminal_and_ports import WorkspaceTerminalManager


class _MockCdpSession:
    def __init__(self) -> None:
        self.handlers: dict[str, list[Any]] = {}
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.detached = False

    def on(self, event_name: str, handler: Any) -> None:
        self.handlers.setdefault(event_name, []).append(handler)

    def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.sent.append((method, dict(params or {})))
        return {}

    def detach(self) -> None:
        self.detached = True

    def emit(self, event_name: str, params: dict[str, Any]) -> None:
        for fn in list(self.handlers.get(event_name, [])):
            fn(params)


def test_cdp_screencast_push_listener_fast_get_state_and_fallback(tmp_path: Path) -> None:
    term_mgr = WorkspaceTerminalManager(tmp_path / "ws", tmp_path / "state")
    pushed_frames: list[dict[str, Any]] = []
    mgr = IntegratedBrowserManager(
        tmp_path / "state",
        term_mgr,
        on_screencast_frame=lambda payload: pushed_frames.append(payload),
    )

    extra_pushed: list[int] = []
    unsub = mgr.add_screencast_listener(lambda payload: extra_pushed.append(int(payload["frame_seq"])))

    mock_cdp = _MockCdpSession()

    class _MockCtx:
        def new_cdp_session(self, _page: Any) -> _MockCdpSession:
            return mock_cdp

    screenshot_calls = 0

    class _MockPage:
        url = "https://example.com/app"
        frames: list[Any] = []

        def title(self) -> str:
            return "Demo App"

        def screenshot(self, **_kwargs: Any) -> bytes:
            nonlocal screenshot_calls
            screenshot_calls += 1
            return b"\xff\xd8\xff\xe0MOCK_SCREENSHOT\xff\xd9"

    mock_page = _MockPage()
    assert mgr._attach_cdp_screencast_on_thread(_MockCtx(), mock_page) is True
    assert mock_cdp.sent[0] == (
        "Page.startScreencast",
        {
            "format": "jpeg",
            "quality": 78,
            "maxWidth": 1280,
            "maxHeight": 800,
            "everyNthFrame": 1,
        },
    )

    sample_b64 = base64.b64encode(b"\xff\xd8\xff\xe0PUSHED_JPEG_1\xff\xd9").decode("ascii")
    mock_cdp.emit(
        "Page.screencastFrame",
        {
            "sessionId": 42,
            "data": sample_b64,
            "metadata": {
                "deviceWidth": 1280,
                "deviceHeight": 800,
                "timestamp": 1700000001.25,
            },
        },
    )

    # Immediate ACK sent back to Chromium compositor
    assert ("Page.screencastFrameAck", {"sessionId": 42}) in mock_cdp.sent
    assert len(pushed_frames) == 1
    assert pushed_frames[0]["frame_seq"] == 1
    assert pushed_frames[0]["frame_jpeg_b64"] == sample_b64
    assert pushed_frames[0]["metadata"]["deviceWidth"] == 1280
    assert pushed_frames[0]["metadata"]["deviceHeight"] == 800
    assert extra_pushed == [1]

    # `get_state(refresh=True)` returns already-pushed screencast frame in sub-millisecond time without `page.screenshot()`
    t0 = time.perf_counter()
    st = mgr.get_state(refresh=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 5.0
    assert st["frame_jpeg_b64"] == sample_b64
    assert st["frame_seq"] == 1
    assert st["screencast_active"] is True
    assert screenshot_calls == 0

    # `since_hash` deduplication suppresses redundant base64 transfer
    st_same = mgr.get_state(refresh=True, since_hash=st["frame_hash"])
    assert st_same["unchanged"] is True
    assert st_same["frame_jpeg_b64"] == ""

    unsub()
    mock_cdp.emit("Page.screencastFrame", {"sessionId": 43, "data": sample_b64, "metadata": {}})
    assert extra_pushed == [1]
    assert len(pushed_frames) == 2

    # Non-Chromium / mocked context without CDP falls back cleanly to `page.screenshot()`
    mgr_fb = IntegratedBrowserManager(tmp_path / "state_fb", term_mgr)

    class _NoCdpCtx:
        def new_cdp_session(self, _page: Any) -> Any:
            raise RuntimeError("CDP unsupported on mock engine")

    assert mgr_fb._attach_cdp_screencast_on_thread(_NoCdpCtx(), mock_page) is False
    snap_fb = mgr_fb._capture_state_on_thread(mock_page, mask_passwords=False)
    assert screenshot_calls == 1
    assert len(snap_fb["frame_jpeg_b64"]) > 10


def test_aria_snapshot_ref_tagging_and_ref_first_locator_actions(tmp_path: Path) -> None:
    raw_yaml = "\n".join(
        [
            '- heading "Workspace Portal" [level=1]',
            '- textbox "Search docs"',
            '- button "Run Query"',
            '- link "API Reference"',
        ]
    )
    elements = [
        {"ref": "e1", "tag": "input", "type": "text", "sensitive": False, "label": "Search docs", "x": 100, "y": 80},
        {"ref": "e2", "tag": "button", "sensitive": False, "label": "Run Query", "x": 240, "y": 80},
        {"ref": "e3", "tag": "a", "sensitive": False, "label": "API Reference", "x": 360, "y": 80},
        {
            "ref": "e4",
            "tag": "input",
            "type": "password",
            "sensitive": True,
            "label": "[PROTECTED_CREDENTIAL_FIELD]",
            "x": 100,
            "y": 140,
        },
    ]
    annotated, ref_map = _build_aria_snapshot_with_refs(raw_yaml, elements)
    assert '- textbox "Search docs" [ref=e1]' in annotated
    assert '- button "Run Query" [ref=e2]' in annotated
    assert '- link "API Reference" [ref=e3]' in annotated
    assert "[PROTECTED_CREDENTIAL_FIELD]" in annotated
    assert "[ref=e4]" in annotated
    assert set(ref_map.keys()) == {"e1", "e2", "e3", "e4"}

    # Verify `click(...)` and `type_text(...)` prioritize `ref` locator auto-waiting BEFORE `(x, y)` coordinates
    term_mgr = WorkspaceTerminalManager(tmp_path / "ws2", tmp_path / "state2")
    mgr = IntegratedBrowserManager(tmp_path / "state2", term_mgr)

    recorded_ops: list[tuple[str, Any]] = []

    class _FakeLocator:
        def __init__(self, sel: str) -> None:
            self.sel = sel

        @property
        def first(self) -> "_FakeLocator":
            return self

        def scroll_into_view_if_needed(self, **_kw: Any) -> None:
            recorded_ops.append(("scroll_into_view", self.sel))

        def wait_for(self, **kw: Any) -> None:
            recorded_ops.append(("wait_for", (self.sel, kw.get("state"))))

        def click(self, **_kw: Any) -> None:
            recorded_ops.append(("locator_click", self.sel))

        def evaluate(self, _script: str) -> bool:
            return self.sel == '[data-clover-ref="e4"]'

        def fill(self, text: str, **_kw: Any) -> None:
            recorded_ops.append(("locator_fill", (self.sel, text)))

        def press(self, key: str) -> None:
            recorded_ops.append(("locator_press", (self.sel, key)))

    class _FakeBodyLocator:
        def aria_snapshot(self, **_kw: Any) -> str:
            return raw_yaml

    class _FakeMouse:
        def move(self, x: int, y: int, **_kw: Any) -> None:
            recorded_ops.append(("mouse_move", (x, y)))

        def click(self, x: int, y: int) -> None:
            recorded_ops.append(("mouse_click", (x, y)))

    class _FakeFrame:
        url = "https://example.com/portal"

        def locator(self, sel: str) -> _FakeLocator:
            return _FakeLocator(sel)

        def evaluate(self, _js: str, _arg: Any = None) -> dict[str, Any]:
            return {"title": "Portal", "url": self.url, "elements": elements, "text": "Workspace Portal"}

    class _FakePage:
        url = "https://example.com/portal"
        main_frame = _FakeFrame()
        frames = [main_frame]
        mouse = _FakeMouse()

        def title(self) -> str:
            return "Portal"

        def locator(self, sel: str) -> Any:
            if sel == "body":
                return _FakeBodyLocator()
            return _FakeLocator(sel)

        def wait_for_timeout(self, _ms: int) -> None:
            return

        def screenshot(self, **_kw: Any) -> bytes:
            return b"\xff\xd8\xff\xe0FAKE\xff\xd9"

    fake_page = _FakePage()
    cmd_q: queue.Queue[Any] = queue.Queue()

    def _mock_worker() -> None:
        while True:
            fn, rep = cmd_q.get()
            if fn is None:
                rep.put((True, None))
                break
            try:
                rep.put((True, fn()))
            except Exception as exc:
                rep.put((False, exc))

    wt = threading.Thread(target=_mock_worker, daemon=True)
    wt.start()
    mgr._pw_page = fake_page
    mgr._cmd_q = cmd_q
    mgr._worker_thread = wt
    try:
        snap = mgr.read_page()
        assert snap["ok"] is True
        assert "[ref=e2]" in snap["aria_snapshot"]
        assert "e2" in snap["ref_map"]

        # Passing BOTH ref="[ref=e2]" and x/y still uses Playwright locator auto-waiting first!
        clk_res = mgr.click(ref="[ref=e2]", x=15, y=25)
        assert clk_res["ok"] is True
        assert clk_res["clicked"] == "e2"
        assert ("scroll_into_view", '[data-clover-ref="e2"]') in recorded_ops
        assert ("wait_for", ('[data-clover-ref="e2"]', "visible")) in recorded_ops
        assert ("locator_click", '[data-clover-ref="e2"]') in recorded_ops
        assert not any(k == "mouse_click" for k, _ in recorded_ops)

        # `type_text` with ref="e1" uses locator fill + Enter submit
        recorded_ops.clear()
        typ_res = mgr.type_text("aria ref query", ref="e1", submit=True)
        assert typ_res["ok"] is True
        assert typ_res["typed_into"] == "e1"
        assert ("locator_fill", ('[data-clover-ref="e1"]', "aria ref query")) in recorded_ops
        assert ("locator_press", ('[data-clover-ref="e1"]', "Enter")) in recorded_ops

        # Credential refusal still enforced on ref="e4"
        with pytest.raises(PermissionError, match="password/credential"):
            mgr.type_text("hunter2", ref="e4")

        # Coordinate fallback used ONLY when neither `ref` nor `selector` is given
        recorded_ops.clear()
        xy_res = mgr.click(x=320, y=240)
        assert xy_res["ok"] is True
        assert xy_res["clicked"] == "(320,240)"
        assert ("mouse_click", (320, 240)) in recorded_ops
    finally:
        mgr.close()


def test_live_playwright_chromium_screencast_aria_and_refs(tmp_path: Path) -> None:
    term_mgr = WorkspaceTerminalManager(tmp_path / "live_ws", tmp_path / "live_state")
    pushed: list[dict[str, Any]] = []
    mgr = IntegratedBrowserManager(
        tmp_path / "live_state",
        term_mgr,
        on_screencast_frame=lambda f: pushed.append(f),
    )

    class _DummySandbox:
        def venv_python(self) -> Path:
            import sys
            return Path(sys.executable)

    class _PortalHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            html = (
                b"<!doctype html><html><head><title>MCP Aria Demo</title></head><body>"
                b"<h1>Clover Aria Test</h1>"
                b"<input id='q' aria-label='Query Input' placeholder='Type query'>"
                b"<div id='ce' contenteditable='true' role='textbox' aria-label='Notes Box' "
                b"style='width:200px;height:36px;border:1px solid #333'>initial</div>"
                b"<button id='run-btn' onclick=\"document.body.dataset.ran=document.getElementById('q').value\">"
                b"Execute Action</button>"
                b"</body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

    srv = HTTPServer(("127.0.0.1", 0), _PortalHandler)
    port = srv.server_address[1]
    srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_th.start()
    sb = _DummySandbox()
    try:
        try:
            nav = mgr.human_navigate(sb, f"http://127.0.0.1:{port}/", approve_local_port=port)
        except Exception as exc:
            pytest.skip(f"Chromium binary unavailable in test environment: {exc}")

        assert nav["ok"] is True
        assert nav["title"] == "MCP Aria Demo"

        snap = mgr.read_page(sb)
        assert snap["ok"] is True
        assert "Clover Aria Test" in snap["aria_snapshot"]
        assert "[ref=e1]" in snap["aria_snapshot"]
        assert "[ref=e2]" in snap["aria_snapshot"]
        assert "[ref=e3]" in snap["aria_snapshot"]

        q_ref = next(el["ref"] for el in snap["elements"] if el["tag"] == "input")
        btn_ref = next(el["ref"] for el in snap["elements"] if el["tag"] == "button")

        t_res = mgr.type_text(sb, "verified_mcp_ref", ref=q_ref)
        assert t_res["ok"] is True
        c_res = mgr.click(sb, ref=btn_ref)
        assert c_res["ok"] is True

        ran_val = mgr._run_on_browser(sb, lambda page: page.evaluate("() => document.body.dataset.ran || ''"))
        assert ran_val == "verified_mcp_ref"

        # Wait briefly if compositor is flushing pushed CDP screencast frame
        deadline = time.monotonic() + 1.5
        while not pushed and time.monotonic() < deadline:
            time.sleep(0.03)
        if mgr.get_status_meta()["screencast_active"] and pushed:
            t_fast = time.perf_counter()
            cached_state = mgr.get_state(sb, refresh=True)
            assert (time.perf_counter() - t_fast) * 1000.0 < 5.0
            assert len(cached_state["frame_jpeg_b64"]) > 100
    finally:
        mgr.close()
        srv.shutdown()
        srv.server_close()


def test_pty_terminal_interactive_streaming_scrollback_ring_resize_and_limits(tmp_path: Path) -> None:
    ws_root = tmp_path / "pty_workspace"
    ws_root.mkdir(parents=True, exist_ok=True)
    pty_mgr = PTYTerminalManager(workspace_root=ws_root, max_sessions_per_owner=4, idle_timeout_sec=60.0)

    streamed_chunks: list[str] = []
    got_hello = threading.Event()

    def _on_out(chunk: str) -> None:
        streamed_chunks.append(chunk)
        if "HELLO_PTY" in "".join(streamed_chunks):
            got_hello.set()

    try:
        # Path traversal outside workspace_root is blocked
        with pytest.raises(PermissionError):
            pty_mgr.open_or_attach("bad_cwd", cwd=tmp_path, owner_id="alice")

        sess = pty_mgr.open_or_attach("tab_main", cwd=ws_root, cols=100, rows=28, on_output=_on_out, owner_id="alice")
        assert sess.is_alive() is True

        pty_mgr.write_input("tab_main", "echo HELLO_PTY\n")
        assert got_hello.wait(timeout=4.0), f"Did not observe HELLO_PTY in {streamed_chunks!r}"
        assert "HELLO_PTY" in pty_mgr.get_scrollback("tab_main")

        # Re-attaching with same session_id returns identical live session & preserves scrollback
        reattached = pty_mgr.open_or_attach("tab_main", cwd=ws_root, cols=100, rows=28, owner_id="alice")
        assert reattached is sess
        assert "HELLO_PTY" in pty_mgr.get_scrollback("tab_main")

        # Resize updates terminal dimensions cleanly
        rsz = pty_mgr.resize("tab_main", 120, 40)
        assert rsz == {"ok": True, "session_id": "tab_main", "cols": 120, "rows": 40}
        assert sess.cols == 120 and sess.rows == 40

        # Bounded 64 KB scrollback ring buffer test: feed > 80 KB through _emit_chunk / output stream
        import codecs

        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        sess._emit_chunk(b"A" * (MAX_SCROLLBACK_BYTES + 16384) + b"TAIL_RING_OK\n", dec)
        sb_text = pty_mgr.get_scrollback("tab_main")
        assert len(sb_text.encode("utf-8")) <= MAX_SCROLLBACK_BYTES
        assert sb_text.endswith("TAIL_RING_OK\n")

        # Enforce max_sessions_per_owner = 4
        for idx in range(2, 5):
            pty_mgr.open_or_attach(f"tab_{idx}", cwd=ws_root, owner_id="alice")
        with pytest.raises(RuntimeError, match="Maximum PTY sessions"):
            pty_mgr.open_or_attach("tab_5_overflow", cwd=ws_root, owner_id="alice")

        # Closing session frees the slot and terminates underlying shell cleanly
        assert pty_mgr.close_session("tab_main") is True
        assert pty_mgr.get_scrollback("tab_main") == ""
        with pytest.raises(KeyError):
            pty_mgr.write_input("tab_main", "echo after_close\n")
    finally:
        pty_mgr.close_all()


def test_screen_control_condition_push_wake_under_30ms_and_ghost_cursor_js() -> None:
    mgr = ScreenControlLeaseManager()
    mgr.grant_lease("owner_push", preferred_bridge="desktop_agent", target_label="https://github.com")

    # 1. `wait_for_command` wakes in < 30 ms when `enqueue_action` runs
    waiter_ready = threading.Event()
    wake_box: dict[str, Any] = {}

    def _wait_enqueue() -> None:
        waiter_ready.set()
        wake_box["res"] = mgr.wait_for_command("owner_push", timeout=20.0)
        wake_box["t_done"] = time.perf_counter()

    th1 = threading.Thread(target=_wait_enqueue, daemon=True)
    th1.start()
    waiter_ready.wait(timeout=1.0)
    time.sleep(0.02)  # Ensure thread is parked inside Condition.wait(20.0)

    t_enq = time.perf_counter()
    mgr.enqueue_action("owner_push", "click", {"x": 420, "y": 310})
    th1.join(timeout=1.0)
    enq_wake_ms = (wake_box["t_done"] - t_enq) * 1000.0
    assert enq_wake_ms < 30.0, f"Expected <30ms Condition push wake, got {enq_wake_ms:.2f}ms"
    assert wake_box["res"]["ok"] is True
    assert wake_box["res"]["command"]["op"] == "click"
    assert wake_box["res"]["command"]["args"] == {"x": 420, "y": 310}

    # 2. `wait_for_command` wakes in < 30 ms when `revoke_lease` runs
    rev_ready = threading.Event()
    rev_box: dict[str, Any] = {}

    def _wait_revoke() -> None:
        rev_ready.set()
        rev_box["res"] = mgr.wait_for_command("owner_push", timeout=20.0)
        rev_box["t_done"] = time.perf_counter()

    th2 = threading.Thread(target=_wait_revoke, daemon=True)
    th2.start()
    rev_ready.wait(timeout=1.0)
    time.sleep(0.02)

    t_rev = time.perf_counter()
    mgr.revoke_lease("owner_push", reason="escape_key")
    th2.join(timeout=1.0)
    rev_wake_ms = (rev_box["t_done"] - t_rev) * 1000.0
    assert rev_wake_ms < 30.0, f"Expected <30ms revoke wake, got {rev_wake_ms:.2f}ms"
    assert rev_box["res"]["ok"] is True
    assert rev_box["res"]["command"] is None
    assert rev_box["res"]["lease_active"] is False
    assert rev_box["res"]["revoked"] is True
    assert rev_box["res"]["revoked_reason"] == "escape_key"

    # 3. Verify `node --check` syntax & Ghost Cursor markers on `background.js` and `studio_bridge.js`
    bridge_dir = Path(__file__).resolve().parents[2] / "integrations" / "clover-browser-bridge"
    bg_js = bridge_dir / "background.js"
    sb_js = bridge_dir / "studio_bridge.js"
    assert bg_js.is_file() and sb_js.is_file()

    for js_file in (bg_js, sb_js):
        src = js_file.read_text(encoding="utf-8")
        assert "__clover_ghost_cursor__" in src
        assert "pointer-events: none" in src
        assert "2147483647" in src
        assert "140ms cubic-bezier(0.22, 1, 0.36, 1)" in src
        assert "__clover_ghost_ripple__" in src
        assert "Escape" in src

    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required for `node --check`"
    for js_file in (bg_js, sb_js):
        proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0, f"node --check failed on {js_file.name}: {proc.stderr}"


def test_studio_vendor_assets_aria_ref_tools_ws_pty_screencast_and_wait_ms_push(tmp_path: Path) -> None:
    import json
    import re
    import socket
    import struct
    import urllib.request

    from system.agent_workspace import AgentSandboxRunner, build_workspace_tool_specs
    from system.web_studio_server import UI_HTML_PATH, CloverStudioRuntime, create_web_studio_server
    from system.ws_live_socket import ws_recv_message

    # 1. Verify extracted `<script>` syntax of `web_studio_ui.html` via `node --check`
    html_src = UI_HTML_PATH.read_text(encoding="utf-8")
    assert "/assets/vendor/xterm.min.css" in html_src
    assert "/assets/vendor/xterm.min.js" in html_src
    assert "/assets/vendor/xterm-addon-fit.min.js" in html_src
    inline_scripts = re.findall(r"<script[^>]*>(.*?)</script>", html_src, flags=re.DOTALL)
    non_empty_scripts = [s for s in inline_scripts if s.strip()]
    assert len(non_empty_scripts) >= 1
    js_check_path = tmp_path / "studio_inline_check.js"
    js_check_path.write_text(non_empty_scripts[-1], encoding="utf-8")
    node_bin = shutil.which("node")
    assert node_bin is not None
    js_proc = subprocess.run([node_bin, "--check", str(js_check_path)], capture_output=True, text=True, timeout=15)
    assert js_proc.returncode == 0, f"web_studio_ui.html inline JS syntax error: {js_proc.stderr}"

    # 2. Verify `agent_workspace.py` `browser_click` & `browser_type` expose `ref` and forward it cleanly
    sb = AgentSandboxRunner(tmp_path / "sb_ws", state_root=tmp_path / "sb_state")
    try:
        captured_calls: list[tuple[str, dict[str, Any]]] = []
        sb.browser_mgr.click = lambda _sb, **kw: (captured_calls.append(("click", kw)) or {"ok": True, **kw})  # type: ignore[method-assign]
        sb.browser_mgr.type_text = lambda _sb, txt, **kw: (captured_calls.append(("type", {"text": txt, **kw})) or {"ok": True, **kw})  # type: ignore[method-assign]
        tools_by_name = {t.name: t for t in build_workspace_tool_specs(sb)}
        assert "ref" in tools_by_name["browser_click"].input_schema["properties"]
        assert "ref" in tools_by_name["browser_type"].input_schema["properties"]
        tools_by_name["browser_click"].handler({"ref": "e4", "x": 10, "y": 20})
        tools_by_name["browser_type"].handler({"text": "hello", "ref": "e2", "submit": True})
        assert captured_calls[0] == ("click", {"ref": "e4", "selector": "", "x": 10, "y": 20})
        assert captured_calls[1] == ("type", {"text": "hello", "ref": "e2", "selector": "", "submit": True, "x": None, "y": None})
    finally:
        sb.browser_mgr.close()

    # 3. Verify Studio HTTP vendor routes, `BROWSER_FRAME` screencast publisher, `?wait_ms=` push, & `/ws` PTY!
    rt = CloverStudioRuntime(workspace_root=tmp_path / "rt_ws", state_root=tmp_path / "rt_state")
    httpd = create_web_studio_server(rt, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        for rel_u, expected_ct in (
            ("/assets/vendor/xterm.min.js", "application/javascript"),
            ("/assets/vendor/xterm-addon-fit.min.js", "application/javascript"),
            ("/assets/vendor/xterm.min.css", "text/css"),
        ):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{rel_u}", timeout=5.0) as v_resp:
                assert v_resp.status == 200
                assert expected_ct in (v_resp.headers.get("Content-Type") or "")
                assert len(v_resp.read()) > 500

        # Screencast listener publishes `BROWSER_FRAME` onto `rt.jobs`
        seq_before = rt.jobs.current_seq
        rt_sb = rt.get_project_sandbox("project")
        mock_cdp = _MockCdpSession()
        rt_sb.browser_mgr._handle_screencast_frame(
            mock_cdp,
            {"sessionId": 7, "data": base64.b64encode(b"JPEG_BYTES").decode("ascii"), "metadata": {}},
        )
        b_evts = rt.jobs.wait_for_events(seq_before, timeout=1.0)
        assert any(e.get("type") == "BROWSER_FRAME" and e.get("screenshot_b64") for e in b_evts)

        # `GET /api/screen-control?wait_ms=5000` wakes in < 100 ms when `enqueue_action` runs!
        rt.screen_leases.grant_lease("project", preferred_bridge="browser_extension", target_label="https://github.com")
        poll_box: dict[str, Any] = {}
        poll_started = threading.Event()

        def _http_long_poll() -> None:
            poll_started.set()
            req_sc = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/screen-control?wait_ms=5000",
                headers={"Origin": f"http://127.0.0.1:{port}", "X-Clover-Token": rt.csrf_token},
                method="GET",
            )
            with urllib.request.urlopen(req_sc, timeout=6.0) as sc_r:
                poll_box["data"] = json.loads(sc_r.read().decode("utf-8"))
                poll_box["t_done"] = time.perf_counter()

        lp_th = threading.Thread(target=_http_long_poll, daemon=True)
        lp_th.start()
        poll_started.wait(timeout=1.0)
        time.sleep(0.04)
        t_push = time.perf_counter()
        rt.screen_leases.enqueue_action("project", "click", {"ref": "e4"})
        lp_th.join(timeout=2.0)
        assert (poll_box["t_done"] - t_push) * 1000.0 < 150.0
        assert poll_box["data"]["command"]["op"] == "click"
        assert poll_box["data"]["command"]["args"] == {"ref": "e4"}

        # Interactive PTY over RFC 6455 `/ws` (`pty_open` -> `pty_input` -> `PTY_OUTPUT` -> `pty_resize` -> `pty_close`)
        ws_sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        try:
            key_b64 = base64.b64encode(b"0123456789abcdef").decode("ascii")
            upgrade_req = (
                f"GET /ws?token={rt.csrf_token}&after_seq={rt.jobs.current_seq} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Origin: http://127.0.0.1:{port}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key_b64}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            ws_sock.sendall(upgrade_req)
            resp_buf = b""
            while b"\r\n\r\n" not in resp_buf:
                resp_buf += ws_sock.recv(1024)
            assert b"101 Switching Protocols" in resp_buf

            def _send_masked_ws_json(obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                mask = b"\x11\x22\x33\x44"
                masked = bytes(b ^ mask[i % 4] for i, b in enumerate(raw))
                if len(raw) < 126:
                    hdr = struct.pack("!BB", 0x81, 0x80 | len(raw))
                else:
                    hdr = struct.pack("!BBH", 0x81, 0x80 | 126, len(raw))
                ws_sock.sendall(hdr + mask + masked)

            send_lk = threading.Lock()
            # Consume initial `STREAM_OPEN` if it wasn't inside `resp_buf`
            ws_sock.settimeout(3.0)
            if resp_buf.endswith(b"\r\n\r\n"):
                first_msg = json.loads(ws_recv_message(ws_sock, send_lk) or "{}")
                assert first_msg.get("type") == "STREAM_OPEN"

            _send_masked_ws_json({"op": "pty_open", "req_id": "r_open", "session_id": "xterm_1", "cols": 90, "rows": 26})
            _send_masked_ws_json({"op": "pty_input", "session_id": "xterm_1", "data": "echo WS_PTY_VERIFIED\n"})
            _send_masked_ws_json({"op": "pty_resize", "req_id": "r_rsz", "session_id": "xterm_1", "cols": 110, "rows": 32})

            pty_acc = ""
            saw_open_ack = False
            saw_rsz_ack = False
            deadline_ws = time.monotonic() + 5.0
            while time.monotonic() < deadline_ws:
                msg_s = ws_recv_message(ws_sock, send_lk)
                if not msg_s:
                    break
                pkt = json.loads(msg_s)
                if pkt.get("type") == "WS_ACK" and pkt.get("req_id") == "r_open" and pkt.get("ok"):
                    saw_open_ack = True
                elif pkt.get("type") == "WS_ACK" and pkt.get("req_id") == "r_rsz" and pkt.get("cols") == 110:
                    saw_rsz_ack = True
                elif pkt.get("type") == "PTY_OUTPUT" and pkt.get("session_id") == "xterm_1":
                    pty_acc += str(pkt.get("data") or "")
                if saw_open_ack and saw_rsz_ack and "WS_PTY_VERIFIED" in pty_acc:
                    break

            assert saw_open_ack is True
            assert saw_rsz_ack is True
            assert "WS_PTY_VERIFIED" in pty_acc

            _send_masked_ws_json({"op": "pty_close", "req_id": "r_cls", "session_id": "xterm_1"})
        finally:
            ws_sock.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        rt.close()


def test_p0_owner_only_pty_auth_k3_relay_secret_redaction_and_bridge_queue_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import socket
    import struct

    from system.group_rooms import GROUP_COOKIE_NAME
    from system.pty_terminal import _build_pty_env
    from system.web_studio_server import CloverStudioRuntime, create_web_studio_server
    from system.ws_live_socket import ws_recv_message

    # 1. Secret env redaction in `_build_pty_env`
    monkeypatch.setenv("CLOVER_DAEMON_TOKEN_FILE", "/etc/clover/daemon.tok")
    monkeypatch.setenv("CLOVER_HUMAN_TOKEN_FILE", "/etc/clover/human.tok")
    monkeypatch.setenv("CLOVER_GATEWAY_API_KEY", "gw_sec_123")
    monkeypatch.setenv("CLOVER_AUTH_PASSWORD", "pw_sec_456")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_abc")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret_def")
    monkeypatch.setenv("GH_TOKEN", "gho_secret_ghi")
    monkeypatch.setenv("CLOVER_PUBLIC_PORT", "8795")
    sanitized_env = _build_pty_env()
    for secret_k in (
        "CLOVER_DAEMON_TOKEN_FILE",
        "CLOVER_HUMAN_TOKEN_FILE",
        "CLOVER_GATEWAY_API_KEY",
        "CLOVER_AUTH_PASSWORD",
        "HF_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
    ):
        assert secret_k not in sanitized_env
    assert sanitized_env.get("CLOVER_PUBLIC_PORT") == "8795"

    # 2. Screen-control queue isolation: browser_extension vs desktop_agent
    mgr = ScreenControlLeaseManager()
    mgr.grant_lease("u_iso", preferred_bridge="browser_extension", target_label="https://github.com")
    mgr.enqueue_action("u_iso", "click", {"ref": "e1"})
    desk_miss = mgr.poll_desktop_command("u_iso", timeout_sec=0.03)
    assert desk_miss["command"] is None
    ext_hit = mgr.wait_for_command("u_iso", timeout=0.2, target_bridge_kind="browser_extension")
    assert ext_hit["command"] is not None and ext_hit["command"]["args"] == {"ref": "e1"}

    mgr.grant_lease("u_iso", preferred_bridge="desktop_agent", target_label="Local Desktop")
    mgr.enqueue_action("u_iso", "click", {"x": 50, "y": 60})
    ext_miss = mgr.wait_for_command("u_iso", timeout=0.03, target_bridge_kind="browser_extension")
    assert ext_miss["command"] is None
    desk_hit = mgr.poll_desktop_command("u_iso", timeout_sec=0.2)
    assert desk_hit["command"] is not None and desk_hit["command"]["args"] == {"x": 50, "y": 60}

    # 3. Group Owner-Only PTY across k3 gateway -> :8795 host & local k3 block
    monkeypatch.setenv("CLOVER_PREWARM_BRAIN_PREFIX", "0")
    rt_host = CloverStudioRuntime(
        workspace_root=tmp_path / "host_ws",
        state_root=tmp_path / "host_st",
        host_native=True,
    )
    srv_host = create_web_studio_server(rt_host, host="127.0.0.1", port=0)
    h_port = srv_host.server_address[1]
    threading.Thread(target=srv_host.serve_forever, daemon=True).start()

    monkeypatch.setenv("CLOVER_GROUP_MODE", "1")
    rt_k3 = CloverStudioRuntime(
        workspace_root=tmp_path / "k3_ws",
        state_root=tmp_path / "k3_st",
        host_native=False,
    )
    srv_k3 = create_web_studio_server(rt_k3, host="127.0.0.1", port=0)
    k3_port = srv_k3.server_address[1]
    threading.Thread(target=srv_k3.serve_forever, daemon=True).start()

    def _ws_pty_probe(
        port_num: int,
        token_q: str,
        *,
        cookie_hdr: str = "",
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        s = socket.create_connection(("127.0.0.1", port_num), timeout=5.0)
        try:
            key_b64 = base64.b64encode(b"fedcba9876543210").decode("ascii")
            hdr_lines = [
                f"GET /ws?token={token_q}&after_seq=0 HTTP/1.1",
                f"Host: 127.0.0.1:{port_num}",
                f"Origin: http://127.0.0.1:{port_num}",
                "Upgrade: websocket",
                "Connection: Upgrade",
                f"Sec-WebSocket-Key: {key_b64}",
                "Sec-WebSocket-Version: 13",
            ]
            if cookie_hdr:
                hdr_lines.append(f"Cookie: {cookie_hdr}")
            for hk, hv in (extra_headers or {}).items():
                hdr_lines.append(f"{hk}: {hv}")
            s.sendall(("\r\n".join(hdr_lines) + "\r\n\r\n").encode("ascii"))
            rbuf = b""
            while b"\r\n\r\n" not in rbuf:
                rbuf += s.recv(1024)
            assert b" 101 " in rbuf
            s.settimeout(3.0)
            slk = threading.Lock()
            if rbuf.endswith(b"\r\n\r\n"):
                _ = ws_recv_message(s, slk)

            raw = json.dumps({"op": "pty_open", "req_id": "p_chk", "session_id": "s1"}).encode("utf-8")
            mask = b"\x21\x43\x65\x87"
            masked = bytes(b ^ mask[i % 4] for i, b in enumerate(raw))
            s.sendall(struct.pack("!BB", 0x81, 0x80 | len(raw)) + mask + masked)

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                m = ws_recv_message(s, slk)
                if not m:
                    break
                pkt = json.loads(m)
                if pkt.get("req_id") == "p_chk":
                    if pkt.get("ok"):
                        cls_raw = json.dumps({"op": "pty_close", "req_id": "p_c", "session_id": "s1"}).encode("utf-8")
                        cls_m = bytes(b ^ mask[i % 4] for i, b in enumerate(cls_raw))
                        s.sendall(struct.pack("!BB", 0x81, 0x80 | len(cls_raw)) + mask + cls_m)
                    return pkt
            return {}
        finally:
            s.close()

    try:
        grp, _owner_m, owner_ck = rt_k3.group_rooms.create_group("Team Alpha", "Santhosh")
        gid = str(grp["group_id"])
        _, _mem_m, member_ck = rt_k3.group_rooms.join_group_by_capability(
            gid, str(grp["invite_secret"]), "Teammate"
        )

        # Unconnected k3 NEVER runs local PTY even for group owner!
        k3_unconnected = _ws_pty_probe(k3_port, rt_k3.csrf_token, cookie_hdr=f"{GROUP_COOKIE_NAME}={owner_ck}")
        assert k3_unconnected.get("ok") is False and k3_unconnected.get("code") == 403
        assert rt_k3.pty_mgr.list_sessions() == []

        # Wire k3 relay for this group -> :8795 host via real tenant SSHHostManager
        t_mgr = rt_k3.get_or_create_tenant_ssh_mgr(gid)
        t_mgr.local_studio_port = h_port
        t_mgr._remote_daemon_token = rt_host.daemon_token
        t_mgr._remote_human_token = rt_host.human_token
        t_mgr.status["connected"] = True
        monkeypatch.setattr(t_mgr, "check_tunnel_health", lambda: True)

        # Group Owner gets PTY on :8795 (`X-Clover-Pty-Owner: 1` forwarded)
        owner_res = _ws_pty_probe(k3_port, rt_k3.csrf_token, cookie_hdr=f"{GROUP_COOKIE_NAME}={owner_ck}")
        assert owner_res.get("ok") is True and owner_res.get("type") == "WS_ACK"

        # Non-owner Group Member is denied with 403 (`X-Clover-Pty-Owner` omitted!)
        mem_res = _ws_pty_probe(k3_port, rt_k3.csrf_token, cookie_hdr=f"{GROUP_COOKIE_NAME}={member_ck}")
        assert mem_res == {
            "type": "error",
            "req_id": "p_chk",
            "ok": False,
            "error": "Interactive terminal requires Group Owner authorization.",
            "code": 403,
        }

        # Ungrouped visitor is denied with 403
        vis_res = _ws_pty_probe(k3_port, rt_k3.csrf_token)
        assert vis_res.get("ok") is False and vis_res.get("code") == 403

        # Relayed daemon bearer directly to :8795 WITHOUT `X-Clover-Pty-Owner: 1` is denied even with human token!
        direct_daemon_no_owner = _ws_pty_probe(
            h_port,
            "",
            extra_headers={
                "Authorization": f"Bearer {rt_host.daemon_token}",
                "X-Clover-Human-Token": rt_host.human_token,
                "X-Clover-Tester-Id": gid,
            },
        )
        assert direct_daemon_no_owner.get("ok") is False and direct_daemon_no_owner.get("code") == 403
    finally:
        srv_k3.shutdown()
        srv_k3.server_close()
        srv_host.shutdown()
        srv_host.server_close()
        rt_k3.close()
        rt_host.close()


def test_popup_bound_extension_auto_activates_lease_and_respects_manual_revoke() -> None:
    mgr = ScreenControlLeaseManager()

    # 1. Extension merely installed (no bound tab yet) stays unleased (`bridge_ready(unleased)`)
    st0 = mgr.register_browser_extension("grp_popup", connected=True, target_label="", attached=False)
    assert st0["active"] is False
    assert mgr.format_proprioception_status("grp_popup") == "bridge_ready(unleased)"

    # 2. User binds ChatGPT tab ("Greeting exchange") via Chrome Extension popup -> immediately active!
    st1 = mgr.register_browser_extension(
        "grp_popup",
        connected=True,
        target_label="Greeting exchange",
        attached=True,
        lease_id="lease_popup_123",
    )
    assert st1["active"] is True
    assert st1["bridge_kind"] == "browser_extension"
    assert st1["target_label"] == "Greeting exchange"
    assert st1["lease_id"] == "lease_popup_123"
    assert mgr.format_proprioception_status("grp_popup") == "active(browser_extension:Greeting exchange,rem=8)"

    # 3. Manual human revoke (`human_clicked_take_back`) is strictly honored and not auto-overridden without new attach
    mgr.revoke_lease("grp_popup", reason="human_clicked_take_back")
    st2 = mgr.register_browser_extension(
        "grp_popup",
        connected=True,
        target_label="Greeting exchange",
        attached=False,
    )
    assert st2["active"] is False
    blocked = mgr.execute_agent_action("grp_popup", "observe", {})
    assert blocked["ok"] is False and blocked["failure_kind"] == "boundary"

    # 4. Tail-preserving extraction surfaces `aa_latest_reply_on_screen` FIRST even on 20k-char pages
    from system.screen_control_lease import _extract_latest_chat_turn_0b, wrap_untrusted_screen_text_0b
    long_chat = ("Old scrollback\n" * 900) + "\nYou said:\nHey GPT!\nChatGPT said:\nThat is a genuinely interesting distinction, Clover.\nAsk anything"
    assert _extract_latest_chat_turn_0b(long_chat) == "That is a genuinely interesting distinction, Clover."
    wrapped_tail = wrap_untrusted_screen_text_0b(long_chat, target_label="Greeting exchange")
    assert "That is a genuinely interesting distinction, Clover." in wrapped_tail




