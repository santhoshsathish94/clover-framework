"""Piece 8.2 — Any-Machine 5-Sense Clover Web Studio Server (`web_studio_server.py`).

Serves the guided SSH Host Setup Wizard + complete 5-Sense Clover AI System Web UI on
`http://127.0.0.1:<port>` (any laptop, desktop, or browser), backed by:
  - Anti-CSRF session token (`X-Clover-Token`) + strict loopback Origin check + 25 MiB body cap
  - `SSHHostManager`: safe SSH hardware probe, adaptive multi-GPU/CPU topology planner, remote
    `clover_hg_serve.py` / `gateway.py` attach, and local-only `127.0.0.1` SSH tunnel
  - `CloverCoordinatorBrain`: 5-Gate runtime (`STOP_AND_ASK` with stateful `pause_id` resume,
    `DefeasibleRuleBook`, `ExactSymbolTape`, `TopKToolRouter`, NFKC Verbatim Gate, and
    `SystemMetricsLedger`).
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

from PIL import Image

from .canary_ratchet import SystemMetricsLedger
from .coordinator_brain import (
    BrainStepRequest,
    BrainStepResponse,
    BrainToolCall,
    CloverCoordinatorBrain,
    make_http_hg_brain_callable,
)
from .host_provisioner import (
    SSHHostManager,
    get_minimum_and_scaling_requirements_0b,
    list_local_ssh_keys,
)
from .sense_hear_speak import extract_neutral_prosody_telemetry_0b, read_wav_pcm_0b
from .sense_see import (
    VisionConverterAdapter,
    detect_visual_regions_0b,
    extract_pdf_with_mojibake_gate_0b,
    parse_html_interactive_tree_0b,
)

MAX_REQUEST_BYTES = 25 * 1024 * 1024
UI_HTML_PATH = Path(__file__).resolve().parent / "web_studio_ui.html"


def _local_0b_fallback_brain(req: BrainStepRequest) -> BrainStepResponse:
    """Deterministic local fallback when user chooses 'Local 0B Mode' before connecting a GPU host."""
    if req.tool_observations:
        last = req.tool_observations[-1]
        out_str = json.dumps(last["output"], ensure_ascii=False, default=str)
        return BrainStepResponse(
            model_id="local-0b-dispatcher",
            final_answer=f"Computed deterministically via {last['tool']}: {out_str}",
            decode_tok_s=0.0,
        )
    return BrainStepResponse(
        model_id="local-0b-dispatcher",
        final_answer=(
            "No remote SSH GPU/CPU Brain connected yet. Connect an SSH host via 'Host Setup' "
            "for full neural reasoning, OCR, and voice."
        ),
        decode_tok_s=0.0,
    )


class CloverStudioRuntime:
    """Holds thread-safe session state for `SSHHostManager` + `CloverCoordinatorBrain`."""

    def __init__(self, *, ssh_dir: Path | None = None, context_dir: Path | None = None) -> None:
        self.csrf_token: str = secrets.token_hex(16)
        self._brain_fn_lock = threading.Lock()
        self._active_brain_fn: Callable[[BrainStepRequest], BrainStepResponse] = _local_0b_fallback_brain
        self.ssh_mgr = SSHHostManager(ssh_dir=ssh_dir)
        self.metrics = SystemMetricsLedger()
        self.brain = CloverCoordinatorBrain(
            brain_fn=self._dispatch_brain_fn,
            metrics=self.metrics,
            max_cycles=3,
            context_dir=context_dir,
        )

    def _dispatch_brain_fn(self, req: BrainStepRequest) -> BrainStepResponse:
        with self._brain_fn_lock:
            fn = self._active_brain_fn
        return fn(req)

    def close(self) -> None:
        self.ssh_mgr.close()
        self.metrics.close()

    def connect_ssh_host(self, raw_ssh: str, *, key_name: str = "") -> dict[str, Any]:
        # Reset to local 0B fallback BEFORE tearing down any old SSH tunnel so freed ports never receive requests/keys
        with self._brain_fn_lock:
            self._active_brain_fn = _local_0b_fallback_brain
        res = self.ssh_mgr.provision_and_connect_sync(raw_ssh, key_name=key_name)
        snap = res["status"]
        endpoint = str(snap["local_tunnel_endpoint"])
        model_id = str(snap.get("selected_brain_model") or "clover-35b-a3b")
        api_key = self.ssh_mgr.remote_api_key
        new_fn = make_http_hg_brain_callable(
            endpoint,
            model_id=model_id,
            api_key=api_key,
            timeout_sec=120.0,
        )
        with self._brain_fn_lock:
            self._active_brain_fn = new_fn
        telemetry = self.metrics.summary()
        return {**res, "telemetry": telemetry}

    def solve(self, goal: str) -> dict[str, Any]:
        task_id = f"ui-{int(time.time() * 1000)}-{secrets.token_hex(3)}"
        result = self.brain.run_task(task_id, goal)
        telemetry = self.metrics.summary()
        return {"ok": True, "result": result, "telemetry": telemetry}

    def resume(self, pause_id: str, *, approved: bool, steered_goal: str = "") -> dict[str, Any]:
        result = self.brain.resume_paused_task(
            pause_id, approved=approved, steered_goal=steered_goal
        )
        telemetry = self.metrics.summary()
        return {"ok": True, "result": result, "telemetry": telemetry}

    def inspect_see_upload(self, filename: str, data_base64: str) -> dict[str, Any]:
        raw = base64.b64decode(data_base64, validate=True)
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError("Uploaded file exceeds 25 MiB limit")
        ext = Path(filename).suffix.lower()
        if ext in (".html", ".htm"):
            nodes = parse_html_interactive_tree_0b(raw.decode("utf-8", errors="replace"))
            summary_lines = [f"[{n['tag']}] {n['label']} bbox={n['bbox']}" for n in nodes[:50]]
            return {
                "ok": True,
                "engine_summary": "dom_0b",
                "extracted_text": "\n".join(summary_lines),
            }
        if ext == ".pdf" or raw[:4] == b"%PDF":
            pdf_res = extract_pdf_with_mojibake_gate_0b(raw)
            texts: list[str] = []
            engines: set[str] = set()
            for p in pdf_res["pages"]:
                if p["quality_status"] == "CLEAN_0B":
                    texts.append(p["text"])
                    engines.add("pypdf_0b")
                elif self.ssh_mgr.status.get("connected"):
                    ocr_out = self.ssh_mgr.invoke_remote_sense(
                        "see_ocr",
                        {"file_base64": data_base64, "page_index": p["page_index"]},
                    )
                    texts.append(str(ocr_out.get("text", "")))
                    engines.add(str(ocr_out.get("converter_id", "remote_ocr")))
                else:
                    texts.append(
                        f"[Page {p['page_index']} requires OCR ({p['quality_reason']}); connect an SSH host]"
                    )
                    engines.add("blocked_needs_ocr")
            return {
                "ok": True,
                "engine_summary": "+".join(sorted(engines)),
                "extracted_text": "\n\n".join(t for t in texts if t),
            }

        # Raster image (PNG/JPG/WebP): 0B region salience + remote OCR if connected
        import io

        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        reg = detect_visual_regions_0b(pil_img)
        if self.ssh_mgr.status.get("connected"):
            ocr_out = self.ssh_mgr.invoke_remote_sense(
                "see_ocr", {"file_base64": data_base64, "page_index": 0}
            )
            return {
                "ok": True,
                "engine_summary": f"0b_regions(skip={reg['skipped_patch_ratio']:.0%})+{ocr_out.get('converter_id')}",
                "extracted_text": str(ocr_out.get("text", "")),
            }
        return {
            "ok": True,
            "engine_summary": f"0b_regions_only(skip={reg['skipped_patch_ratio']:.0%})",
            "extracted_text": f"Detected {len(reg['regions'])} active visual region(s); connect SSH host for OCR.",
        }

    def inspect_hear_upload(self, wav_base64: str) -> dict[str, Any]:
        raw = base64.b64decode(wav_base64, validate=True)
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError("WAV upload exceeds 25 MiB limit")
        pcm, sr = read_wav_pcm_0b(raw)
        prosody = extract_neutral_prosody_telemetry_0b(pcm, sr)
        if self.ssh_mgr.status.get("connected"):
            rem = self.ssh_mgr.invoke_remote_sense("hear", {"wav_base64": wav_base64})
            return {
                "ok": True,
                "transcript": rem.get("transcript", ""),
                "converter_id": rem.get("converter_id", ""),
                "prosody": prosody,
            }
        return {
            "ok": True,
            "transcript": "",
            "converter_id": "0b_prosody_only",
            "prosody": prosody,
        }

    def synthesize_speak(self, text: str) -> dict[str, Any]:
        if not self.ssh_mgr.status.get("connected"):
            raise RuntimeError("Connect an SSH host first to synthesize Kokoro-82M voice audio.")
        return self.ssh_mgr.invoke_remote_sense("speak", {"text": text})


def _is_loopback_origin(origin_or_host: str) -> bool:
    if not origin_or_host:
        return True
    parsed = urlparse(origin_or_host if "://" in origin_or_host else f"http://{origin_or_host}")
    hostname = (parsed.hostname or "").lower()
    return hostname in ("127.0.0.1", "localhost", "::1")


def create_web_studio_server(
    runtime: CloverStudioRuntime,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    ui_template = UI_HTML_PATH.read_text(encoding="utf-8")
    rendered_html = ui_template.replace("__CLOVER_CSRF_TOKEN__", runtime.csrf_token).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def _verify_local_security(self, *, require_csrf: bool) -> bool:
            if not _is_loopback_origin(self.headers.get("Origin", "")) or not _is_loopback_origin(
                self.headers.get("Host", "")
            ):
                self._send_json(403, {"ok": False, "error": "Loopback Origin/Host required"})
                return False
            if require_csrf:
                tok = self.headers.get("X-Clover-Token", "")
                if not tok or not secrets.compare_digest(tok, runtime.csrf_token):
                    self._send_json(403, {"ok": False, "error": "Invalid or missing X-Clover-Token"})
                    return False
            return True

        def _read_json_body(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                return None
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send_json(413, {"ok": False, "error": "Payload exceeds 25 MiB limit"})
                return None
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("JSON root must be an object")
                return obj
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return None

        def do_GET(self) -> None:
            if not self._verify_local_security(require_csrf=False):
                return
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(rendered_html)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(rendered_html)
                return
            if path == "/api/bootstrap":
                telemetry = runtime.metrics.summary()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "requirements": get_minimum_and_scaling_requirements_0b(),
                        "ssh_keys": list_local_ssh_keys(runtime.ssh_mgr._ssh_dir),
                        "host_status": runtime.ssh_mgr.get_status_snapshot(),
                        "telemetry": telemetry,
                    },
                )
                return
            if path == "/api/host/status":
                self._send_json(200, {"ok": True, **runtime.ssh_mgr.get_status_snapshot()})
                return
            self._send_json(404, {"ok": False, "error": f"Not found: {path}"})

        def do_POST(self) -> None:
            if not self._verify_local_security(require_csrf=True):
                return
            body = self._read_json_body()
            if body is None:
                return
            path = urlparse(self.path).path
            try:
                if path == "/api/host/probe":
                    out = runtime.ssh_mgr.probe_host(
                        str(body.get("ssh", "")), key_name=str(body.get("key_name", ""))
                    )
                    self._send_json(200, {"ok": True, **out})
                elif path == "/api/host/connect":
                    out = runtime.connect_ssh_host(
                        str(body.get("ssh", "")), key_name=str(body.get("key_name", ""))
                    )
                    self._send_json(200, {"ok": True, **out})
                elif path == "/api/solve":
                    out = runtime.solve(str(body.get("goal", "")))
                    self._send_json(200, out)
                elif path == "/api/solve/resume":
                    out = runtime.resume(
                        str(body.get("pause_id", "")),
                        approved=bool(body.get("approved", False)),
                        steered_goal=str(body.get("steered_goal", "")),
                    )
                    self._send_json(200, out)
                elif path == "/api/sense/see":
                    out = runtime.inspect_see_upload(
                        str(body.get("filename", "upload.bin")),
                        str(body.get("data_base64", "")),
                    )
                    self._send_json(200, out)
                elif path == "/api/sense/hear":
                    out = runtime.inspect_hear_upload(str(body.get("wav_base64", "")))
                    self._send_json(200, out)
                elif path == "/api/sense/speak":
                    out = runtime.synthesize_speak(str(body.get("text", "")))
                    self._send_json(200, out)
                else:
                    self._send_json(404, {"ok": False, "error": f"Not found: {path}"})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return ThreadingHTTPServer((host, port), _Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch the 5-Sense Clover AI System Web UI.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    runtime = CloverStudioRuntime()
    srv = create_web_studio_server(runtime, host=args.host, port=args.port)
    print(f"Clover AI System Web UI listening on http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        runtime.close()


if __name__ == "__main__":
    main()
