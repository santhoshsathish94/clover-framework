#!/usr/bin/env python3
"""Sticky-Session Prefix-Affinity Load Balancer (`clover_lb_8790.py`) for Multi-GPU Clover HG4 Workers.

Routes `/v1/chat/completions` (streaming & non-streaming) across worker ports (e.g. `:8791`, `:8792`)
with deterministic sticky prefix hashing + least-inflight failover while preserving 100% of
`x_clover_l0_packets`, `x_clover_l39_f16_b64`, `reasoning_effort`, and `Authorization` headers.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any


class StickyWorkerPool:
    def __init__(self, worker_ports: list[int]) -> None:
        self.workers = [int(p) for p in worker_ports if int(p) > 0]
        self._lock = threading.Lock()
        self._inflight = {p: 0 for p in self.workers}
        self._quarantined: dict[int, str] = {}
        self._rr = 0
        self.total_requests = 0
        self.p0_requests = 0
        self.bg_requests = 0
        self.clubbed_hits = 0
        self.batched_requests = 0

    def healthy_workers(self) -> list[int]:
        with self._lock:
            hw = [p for p in self.workers if p not in self._quarantined]
            return hw if hw else list(self.workers)

    def set_quarantine(self, port: int, quarantined: bool, reason: str = "") -> dict[str, Any]:
        with self._lock:
            if port in self._inflight:
                if quarantined:
                    self._quarantined[port] = reason or "quarantined"
                else:
                    self._quarantined.pop(port, None)
        return self.status_snapshot()

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            active_w = [p for p in self.workers if p not in self._quarantined]
            inf = {p: self._inflight[p] for p in active_w}
            busy = sum(1 for v in inf.values() if v > 0)
            tot_inf = sum(inf.values())
            return {
                "ok": True,
                "workers_total": len(active_w),
                "workers_configured": len(self.workers),
                "quarantined_ports": {str(k): v for k, v in self._quarantined.items()},
                "workers_busy": busy,
                "total_inflight": tot_inf,
                "inflight_by_port": {str(k): v for k, v in self._inflight.items()},
                "total_requests": self.total_requests,
                "p0_requests": self.p0_requests,
                "bg_requests": self.bg_requests,
                "clubbed_hits": self.clubbed_hits,
                "batched_requests": self.batched_requests,
                "state": "busy" if busy > 0 else "ready",
            }

    def acquire(self, sticky_key: str = "", priority: str = "p0") -> int:
        with self._lock:
            active = [p for p in self.workers if p not in self._quarantined] or list(self.workers)
            if not active:
                return 8791
            is_bg = (priority or "").strip().lower() in ("background", "bg", "low")
            if is_bg:
                self.bg_requests += 1
                # Background jobs (REM, Curiosity, Subagents) prefer GPUs 1..N so GPU 0 stays 0ms-free for Human P0!
                bg_pool = active[1:] if len(active) >= 2 else active
                best_p = min(bg_pool, key=lambda p: self._inflight[p])
                self._inflight[best_p] += 1
                self.total_requests += 1
                return best_p

            self.p0_requests += 1
            # Preserve sticky session affinity on idle workers first (KV prefix reuse!),
            # otherwise prefer GPU 0 (active[0]) immediately whenever idle!
            if sticky_key:
                idx = int(hashlib.sha256(sticky_key.encode("utf-8")).hexdigest()[:8], 16) % len(active)
                cand = active[idx]
                if self._inflight[cand] == 0:
                    self._inflight[cand] += 1
                    self.total_requests += 1
                    return cand
            p0_home = active[0]
            if self._inflight[p0_home] == 0:
                self._inflight[p0_home] += 1
                self.total_requests += 1
                return p0_home
            best_p = active[self._rr % len(active)]
            best_load = self._inflight[best_p]
            for k in range(len(active)):
                p = active[(self._rr + k) % len(active)]
                if self._inflight[p] < best_load:
                    best_p = p
                    best_load = self._inflight[p]
            self._rr = (self._rr + 1) % len(active)
            self._inflight[best_p] += 1
            self.total_requests += 1
            return best_p

    def acquire_specific(self, port: int) -> bool:
        """Reserve an exact target port for failover; returns False if quarantined/unknown."""
        with self._lock:
            if port not in self._inflight or port in self._quarantined:
                return False
            self._inflight[port] += 1
            return True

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


def make_lb_handler(pool: StickyWorkerPool, api_key: str = ""):
    class _LBHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _proxy(self, method: str) -> None:
            clean_p = self.path.split("?", 1)[0]
            if method == "GET" and clean_p == "/v1/lb/status":
                st_b = json.dumps(pool.status_snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(st_b)))
                self.end_headers()
                self.wfile.write(st_b)
                return

            cl = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(cl) if cl > 0 else b""

            if method == "POST" and clean_p == "/v1/lb/quarantine":
                if self.client_address[0] not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
                    self.send_response(403)
                    self.end_headers()
                    return
                ctype_q = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ctype_q != "application/json":
                    self.send_response(415)
                    self.end_headers()
                    return
                if api_key:
                    auth_q = (self.headers.get("Authorization") or "").strip()
                    if not hmac.compare_digest(auth_q, f"Bearer {api_key}"):
                        self.send_response(401)
                        self.end_headers()
                        return
                try:
                    q_obj = json.loads(body.decode("utf-8")) if body else {}
                    q_port = int(q_obj["port"])
                except Exception:
                    self.send_response(400)
                    self.end_headers()
                    return
                snap = pool.set_quarantine(
                    q_port,
                    bool(q_obj.get("quarantined", True)),
                    str(q_obj.get("reason") or ""),
                )
                qb = json.dumps(snap).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(qb)))
                self.end_headers()
                self.wfile.write(qb)
                return

            # 4-GPU Request Clubbing + Parallel Multi-Slot Batch Fanout (`/v1/chat/completions/batch`)
            if method == "POST" and clean_p in ("/v1/chat/completions/batch", "/chat/completions/batch"):
                t_b0 = time.perf_counter()
                try:
                    req_obj = json.loads(body.decode("utf-8")) if body else {}
                    raw_reqs = req_obj.get("requests") if isinstance(req_obj, dict) else req_obj
                    if not isinstance(raw_reqs, list) or not raw_reqs:
                        raise ValueError("Expected non-empty 'requests' list")
                except Exception as exc_b:
                    eb = json.dumps({"error": {"message": f"Invalid batch body: {exc_b}"}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(eb)))
                    self.end_headers()
                    self.wfile.write(eb)
                    return

                fwd_hdrs = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in ("host", "connection", "transfer-encoding", "content-length")
                }
                fwd_hdrs["Connection"] = "close"
                fwd_hdrs["Content-Type"] = "application/json"

                # Step 1: Deterministic Request Clubbing (coalesce identical T=0 prompts so duplicate queries run ONCE!)
                unique_reqs: list[dict[str, Any]] = []
                club_map: dict[str, int] = {}
                orig_to_unique: list[int] = []
                clubbed_saved = 0
                for r_item in raw_reqs:
                    temp_v = r_item.get("temperature")
                    is_det = (temp_v is None or float(temp_v) == 0.0) and not r_item.get("stream")
                    if is_det:
                        ck = hashlib.sha256(json.dumps(r_item, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
                        if ck in club_map:
                            orig_to_unique.append(club_map[ck])
                            clubbed_saved += 1
                            continue
                        club_map[ck] = len(unique_reqs)
                    orig_to_unique.append(len(unique_reqs))
                    unique_reqs.append(r_item)

                # Step 2: Shard unique requests across healthy GPU workers (preferring GPUs 1..N when priority=background)!
                active_w = pool.healthy_workers()
                req_prio = (self.headers.get("X-Clover-Priority") or "").strip().lower()
                if req_prio in ("background", "bg", "low") and len(active_w) >= 2:
                    active_w = active_w[1:]
                n_w = max(1, len(active_w))
                shards: dict[int, list[tuple[int, dict[str, Any]]]] = {wp: [] for wp in active_w}
                for u_idx, u_req in enumerate(unique_reqs):
                    wp = active_w[u_idx % n_w]
                    shards[wp].append((u_idx, u_req))

                unique_results: list[Any] = [None] * len(unique_reqs)
                workers_used: list[int] = []
                with pool._lock:
                    pool.clubbed_hits += clubbed_saved
                    pool.batched_requests += len(raw_reqs)

                def _run_worker_shard(wp: int, items: list[tuple[int, dict[str, Any]]]) -> None:
                    if not items:
                        return
                    with pool._lock:
                        pool._inflight[wp] = pool._inflight.get(wp, 0) + len(items)
                    try:
                        sub_payload = json.dumps({"requests": [it[1] for it in items]}).encode("utf-8")
                        c_s = http.client.HTTPConnection("127.0.0.1", wp, timeout=360.0)
                        try:
                            c_s.request("POST", "/v1/chat/completions/batch", body=sub_payload, headers=fwd_hdrs)
                            r_s = c_s.getresponse()
                            parsed_s = json.loads(r_s.read().decode("utf-8"))
                            res_list = parsed_s.get("responses") or parsed_s.get("results") or []
                            if isinstance(res_list, list) and len(res_list) == len(items):
                                for (u_i, _), r_val in zip(items, res_list):
                                    unique_results[u_i] = r_val
                                return
                        finally:
                            c_s.close()
                        # Fallback to individual completion on that GPU worker if `/batch` returned unexpected shape
                        for u_i, single_r in items:
                            c1 = http.client.HTTPConnection("127.0.0.1", wp, timeout=360.0)
                            try:
                                c1.request("POST", "/v1/chat/completions", body=json.dumps(single_r).encode("utf-8"), headers=fwd_hdrs)
                                unique_results[u_i] = json.loads(c1.getresponse().read().decode("utf-8"))
                            finally:
                                c1.close()
                    finally:
                        with pool._lock:
                            pool._inflight[wp] = max(0, pool._inflight.get(wp, 0) - len(items))

                active_shards = [(wp, items) for wp, items in shards.items() if items]
                workers_used = [wp for wp, _ in active_shards]
                with ThreadPoolExecutor(max_workers=max(1, len(active_shards))) as ex:
                    futs = [ex.submit(_run_worker_shard, wp, items) for wp, items in active_shards]
                    for f in futs:
                        f.result()

                expanded = [unique_results[u_i] for u_i in orig_to_unique]
                out_batch = json.dumps(
                    {
                        "object": "chat.completion.batch",
                        "total_requests": len(raw_reqs),
                        "unique_executed": len(unique_reqs),
                        "clubbed_coalesced": clubbed_saved,
                        "gpu_workers_used": workers_used,
                        "wall_ms": round((time.perf_counter() - t_b0) * 1000.0, 2),
                        "responses": expanded,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out_batch)))
                self.end_headers()
                self.wfile.write(out_batch)
                return

            if clean_p == "/v1/internal/reload_conscience_lora":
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
            raw_sticky = (self.headers.get("X-Clover-Session") or "").strip() or _extract_sticky_key(body)
            owner_hdr = (self.headers.get("X-Clover-Owner") or "").strip()[:128]
            sticky = f"{owner_hdr}:{raw_sticky}" if (raw_sticky and owner_hdr) else raw_sticky
            prio = (self.headers.get("X-Clover-Priority") or "p0").strip().lower()
            primary_port = pool.acquire(sticky, priority=prio)
            candidate_ports = [primary_port] + [p for p in pool.healthy_workers() if p != primary_port]
            last_exc: Exception | None = None
            for idx_p, target_port in enumerate(candidate_ports):
                if idx_p > 0:
                    if not pool.acquire_specific(target_port):
                        continue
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
    ap.add_argument("--api-key-file", default="/root/.clover/gateway_key")
    args = ap.parse_args()
    w_ports = [int(x.strip()) for x in str(args.workers).split(",") if x.strip()]
    gw_key = (
        Path(args.api_key_file).read_text(encoding="utf-8").strip()
        if args.api_key_file and Path(args.api_key_file).is_file()
        else ""
    )
    pool = StickyWorkerPool(w_ports)
    srv = ThreadingHTTPServer((args.host, int(args.port)), make_lb_handler(pool, api_key=gw_key))
    print(f"[clover-lb] Listening on {args.host}:{args.port} -> workers {w_ports}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
