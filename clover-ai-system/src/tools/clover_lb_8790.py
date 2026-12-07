#!/usr/bin/env python3
"""Sticky-Session Prefix-Affinity Load Balancer (`clover_lb_8790.py`) for Multi-GPU Clover HG4 Workers.

Routes `/v1/chat/completions` (streaming & non-streaming) across worker ports (e.g. `:8791`, `:8792`)
with deterministic sticky prefix hashing + least-inflight failover while preserving 100% of
`x_clover_l0_packets`, `x_clover_l39_f16_b64`, `reasoning_effort`, and `Authorization` headers.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any


class StickyWorkerPool:
    def __init__(self, worker_ports: list[int]) -> None:
        self.workers = [int(p) for p in worker_ports if int(p) > 0]
        self._lock = threading.Lock()
        self._inflight = {p: 0 for p in self.workers}
        self._rr = 0

    def acquire(self, sticky_key: str = "") -> int:
        with self._lock:
            if not self.workers:
                return 8791
            if sticky_key:
                idx = int(hashlib.sha256(sticky_key.encode("utf-8")).hexdigest()[:8], 16) % len(self.workers)
                cand = self.workers[idx]
                if self._inflight[cand] == 0:
                    self._inflight[cand] += 1
                    return cand
            # Pick least-inflight worker (round-robin tie-break) for true 2x parallel cluster throughput!
            best_p = self.workers[self._rr % len(self.workers)]
            best_load = self._inflight[best_p]
            for k in range(len(self.workers)):
                p = self.workers[(self._rr + k) % len(self.workers)]
                if self._inflight[p] < best_load:
                    best_p = p
                    best_load = self._inflight[p]
            self._rr = (self._rr + 1) % len(self.workers)
            self._inflight[best_p] += 1
            return best_p

    def release(self, port: int) -> None:
        with self._lock:
            if port in self._inflight and self._inflight[port] > 0:
                self._inflight[port] -= 1


def _extract_sticky_key(raw_body: bytes) -> str:
    if not raw_body:
        return ""
    try:
        obj = json.loads(raw_body.decode("utf-8"))
        if not isinstance(obj, dict):
            return ""
        if obj.get("x_clover_session_id"):
            return str(obj["x_clover_session_id"])
        msgs = obj.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 2:
            m1 = msgs[1] if isinstance(msgs[1], dict) else msgs[0]
            return json.dumps(m1.get("content", ""), ensure_ascii=False)[:256]
    except Exception:
        pass
    return ""


def make_lb_handler(pool: StickyWorkerPool):
    class _LBHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _proxy(self, method: str) -> None:
            cl = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(cl) if cl > 0 else b""
            if self.path.split("?", 1)[0] == "/v1/internal/reload_conscience_lora":
                fwd_hdrs = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in ("host", "connection", "transfer-encoding")
                }
                fwd_hdrs["Connection"] = "close"
                worker_results: dict[str, Any] = {}
                for wp in pool.workers:
                    c_w: http.client.HTTPConnection | None = None
                    try:
                        c_w = http.client.HTTPConnection("127.0.0.1", wp, timeout=30.0)
                        c_w.request(method, self.path, body=body if body else None, headers=fwd_hdrs)
                        r_w = c_w.getresponse()
                        worker_results[str(wp)] = json.loads(r_w.read().decode("utf-8"))
                    except Exception as exc_w:
                        worker_results[str(wp)] = {"ok": False, "error": str(exc_w)}
                    finally:
                        if c_w is not None:
                            try:
                                c_w.close()
                            except Exception:
                                pass
                out_b = json.dumps({
                    "ok": any(bool(v.get("ok")) for v in worker_results.values()),
                    "workers": worker_results,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out_b)))
                self.end_headers()
                self.wfile.write(out_b)
                return
            sticky = (self.headers.get("X-Clover-Session") or "").strip() or _extract_sticky_key(body)
            primary_port = pool.acquire(sticky)
            candidate_ports = [primary_port] + [p for p in pool.workers if p != primary_port]
            last_exc: Exception | None = None
            for idx_p, target_port in enumerate(candidate_ports):
                if idx_p > 0:
                    pool.acquire(str(target_port))
                conn: http.client.HTTPConnection | None = None
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", target_port, timeout=360.0)
                    fwd_hdrs = {
                        k: v
                        for k, v in self.headers.items()
                        if k.lower() not in ("host", "connection", "transfer-encoding")
                    }
                    fwd_hdrs["Connection"] = "close"
                    conn.request(method, self.path, body=body if body else None, headers=fwd_hdrs)
                    resp = conn.getresponse()
                    if resp.status >= 500 and idx_p + 1 < len(candidate_ports):
                        resp.read()
                        last_exc = RuntimeError(f"HTTP {resp.status} from :{target_port}")
                        continue
                    ctype = str(resp.getheader("Content-Type") or "")
                    if "text/event-stream" in ctype.lower():
                        self.send_response(resp.status)
                        for hk, hv in resp.getheaders():
                            if hk.lower() in ("connection", "transfer-encoding", "content-length"):
                                continue
                            self.send_header(hk, hv)
                        self.send_header("X-Clover-Worker-Port", str(target_port))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True
                        while True:
                            chunk = resp.fp.readline()
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    else:
                        resp_body = resp.read()
                        self.send_response(resp.status)
                        for hk, hv in resp.getheaders():
                            if hk.lower() in ("connection", "transfer-encoding", "content-length"):
                                continue
                            self.send_header(hk, hv)
                        self.send_header("X-Clover-Worker-Port", str(target_port))
                        self.send_header("Content-Length", str(len(resp_body)))
                        self.end_headers()
                        if resp_body:
                            self.wfile.write(resp_body)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                finally:
                    pool.release(target_port)
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
            if last_exc is not None:
                err_b = json.dumps({"error": {"message": f"LB upstream error: {last_exc}"}}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_b)))
                self.end_headers()
                self.wfile.write(err_b)

        def do_GET(self) -> None:  # noqa: N802
            self._proxy("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._proxy("POST")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._proxy("OPTIONS")

    return _LBHandler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--workers", default="8791,8792")
    args = ap.parse_args()
    w_ports = [int(x.strip()) for x in str(args.workers).split(",") if x.strip()]
    pool = StickyWorkerPool(w_ports)
    srv = ThreadingHTTPServer((args.host, int(args.port)), make_lb_handler(pool))
    print(f"[clover-lb] Listening on {args.host}:{args.port} -> workers {w_ports}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
