#!/usr/bin/env python3
"""
Ultra-Fast Zero-Framework OpenAI-Compatible GPU Server (`gpu_8080_server.py`)
for `Qwen4-35B-A3B-HG4` on `1 x RTX 3090` (`localhost:8080/v1/chat/completions`).

Includes full CORS + `Access-Control-Allow-Private-Network: true` headers so
participants on `https://cloverframework.com/demos/` can connect their local
`http://127.0.0.1:8080/v1` tunnel directly from the browser!
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import tiktoken

MODEL_DIR = Path(os.environ.get("CLOVER_QWEN4_DIR", "/dev/shm/qwen4-35b"))
ENGINE_SO = Path(os.environ.get("CLOVER_QWEN4_SO", "/workspace/clover_gpu/libqwen4_35b_hg4_engine.so"))
os.environ.setdefault("CLOVER_HG_ACCEL_LIB", "/workspace/clover_gpu/libhg_cuda_accel.so")


def load_qwen4_tiktoken(mdir: Path):
    mergeable: dict[bytes, int] = {}
    for line in (mdir / "tiktoken.model").read_bytes().splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            mergeable[base64.b64decode(parts[0])] = int(parts[1])
    tcfg = json.loads((mdir / "tokenizer_config.json").read_text(encoding="utf-8"))
    special: dict[str, int] = {}
    for tid_s, info in (tcfg.get("added_tokens_decoder") or {}).items():
        special[info["content"]] = int(tid_s)
    pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    enc = tiktoken.Encoding(
        name="qwen4_hg4",
        pat_str=pat,
        mergeable_ranks=mergeable,
        special_tokens=special,
    )
    return enc, special


class Qwen4GpuServer:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.enc, self.special = load_qwen4_tiktoken(MODEL_DIR)
        self.im_start = self.special["<|im_start|>"]
        self.im_end = self.special["<|im_end|>"]
        self.nl = self.enc.encode("\n")
        self.eos_ids = {self.im_end, 248044, 248046}

        self.lib = ctypes.CDLL(str(ENGINE_SO))
        L = self.lib
        L.qwen4_hg4_init.argtypes = [ctypes.c_char_p]
        L.qwen4_hg4_init.restype = ctypes.c_int
        L.qwen4_hg4_is_gpu_resident.argtypes = []
        L.qwen4_hg4_is_gpu_resident.restype = ctypes.c_int
        L.qwen4_hg4_cache_reset.argtypes = []
        L.qwen4_hg4_save_prefix.argtypes = []
        L.qwen4_hg4_save_prefix.restype = ctypes.c_int
        L.qwen4_hg4_restore_prefix.argtypes = [ctypes.c_int]
        L.qwen4_hg4_restore_prefix.restype = ctypes.c_int
        L.qwen4_hg4_cache_feed_argmax.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)
        ]
        L.qwen4_hg4_cache_feed_argmax.restype = ctypes.c_int

        L.qwen4_hg4_has_mtp.argtypes = []
        L.qwen4_hg4_has_mtp.restype = ctypes.c_int
        L.qwen4_hg4_decode_step_mtp.argtypes = [
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
        ]
        L.qwen4_hg4_decode_step_mtp.restype = ctypes.c_int
        L.qwen4_hg4_rollback_mtp_bonus.argtypes = []
        L.qwen4_hg4_rollback_mtp_bonus.restype = ctypes.c_int

        t0 = time.perf_counter()
        rc = L.qwen4_hg4_init(str(MODEL_DIR).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"qwen4_hg4_init failed: rc={rc}")
        self.gpu_resident = bool(L.qwen4_hg4_is_gpu_resident())
        self.has_mtp = bool(L.qwen4_hg4_has_mtp())
        print(f"[Qwen4-3090] Ready in {time.perf_counter()-t0:.2f}s | GPU_RESIDENT={self.gpu_resident} | MTP={self.has_mtp}", flush=True)
        self.sys_hash: str | None = None
        self.sys_len: int = 0

    def _msg_ids(self, role: str, text: str) -> list[int]:
        return [self.im_start] + self.enc.encode(f"{role}\n{text}", allowed_special="all") + [self.im_end] + self.nl

    def complete_iter(self, messages: list[dict], max_tokens: int = 32, think_budget: int = 0):
        with self.lock:
            t0 = time.perf_counter_ns()
            start_i = 0
            prefix_hit = False
            pr_ms = 0.0
            if messages and messages[0].get("role") == "system":
                stxt = str(messages[0].get("content") or "")
                sh = hashlib.sha256(stxt.encode("utf-8")).hexdigest()[:20]
                if self.sys_hash == sh and self.sys_len > 0:
                    tpr0 = time.perf_counter_ns()
                    if self.lib.qwen4_hg4_restore_prefix(self.sys_len) == self.sys_len:
                        pr_ms = (time.perf_counter_ns() - tpr0) / 1e6
                        start_i = 1
                        prefix_hit = True
                if start_i == 0:
                    self.lib.qwen4_hg4_cache_reset()
                    sids = self._msg_ids("system", stxt)
                    dummy = ctypes.c_int(0)
                    self.lib.qwen4_hg4_cache_feed_argmax((ctypes.c_int * len(sids))(*sids), len(sids), ctypes.byref(dummy))
                    snap = self.lib.qwen4_hg4_save_prefix()
                    if snap > 0:
                        self.sys_hash = sh
                        self.sys_len = snap
                    start_i = 1
            else:
                self.lib.qwen4_hg4_cache_reset()

            delta: list[int] = []
            for m in messages[start_i:]:
                delta.extend(self._msg_ids(str(m.get("role") or "user"), str(m.get("content") or "")))
            if think_budget <= 0:
                delta.extend([self.im_start] + self.enc.encode("assistant\n<think>\n\n</think>\n", allowed_special="all"))
            else:
                delta.extend([self.im_start] + self.enc.encode("assistant\n<think>\n", allowed_special="all"))

            t_pf0 = time.perf_counter_ns()
            best = ctypes.c_int(0)
            rc = self.lib.qwen4_hg4_cache_feed_argmax((ctypes.c_int * len(delta))(*delta), len(delta), ctypes.byref(best))
            if rc < 0:
                raise RuntimeError(f"prefill failed: {rc}")
            pf_ms = (time.perf_counter_ns() - t_pf0) / 1e6
            yield {"event": "stage", "prefix_hit": prefix_hit, "prefix_restore_ms": round(pr_ms, 3), "delta_tokens": len(delta), "prefill_ms": round(pf_ms, 2)}

            t_dc0 = time.perf_counter_ns()
            gen: list[int] = []
            cur = int(best.value)
            think_end_id = self.special.get("</think>", 248069)
            closed_think = (think_budget <= 0)
            close_seq = self.enc.encode("\n</think>\n", allowed_special="all")
            first_token_ms: float | None = None
            first_action_ms: float | None = None
            emitted_text = ""

            if think_budget > 0:
                yield {"event": "token", "text": "<think>\n", "t_ms": round((time.perf_counter_ns() - t0) / 1e6, 2)}

            def emit_new(tok_slice: list[int]):
                nonlocal first_token_ms, first_action_ms, emitted_text
                now_ms = (time.perf_counter_ns() - t0) / 1e6
                if first_token_ms is None:
                    first_token_ms = now_ms
                piece = self.enc.decode(tok_slice).replace("<|im_end|>", "").replace("<|endoftext|>", "")
                emitted_text += piece
                if closed_think and first_action_ms is None:
                    after = emitted_text.split("</think>")[-1]
                    if "\n" in after.lstrip():
                        first_action_ms = now_ms
                return {"event": "token", "text": piece, "t_ms": round(now_ms, 2)}

            limit = (think_budget + max_tokens) if think_budget > 0 else max_tokens
            while len(gen) < limit:
                if cur in self.eos_ids:
                    break
                gen.append(cur)
                if cur == think_end_id:
                    closed_think = True
                yield emit_new([cur])

                if not closed_think and len(gen) >= think_budget:
                    if self.has_mtp:
                        self.lib.qwen4_hg4_rollback_mtp_bonus()
                    nxt = ctypes.c_int(0)
                    feed_seq = [cur] + close_seq
                    self.lib.qwen4_hg4_cache_feed_argmax((ctypes.c_int * len(feed_seq))(*feed_seq), len(feed_seq), ctypes.byref(nxt))
                    gen.extend(close_seq)
                    closed_think = True
                    yield emit_new(close_seq)
                    cur = int(nxt.value)
                    continue
                if len(gen) >= limit:
                    break
                if self.has_mtp and (limit - len(gen)) >= 2:
                    t0_o = ctypes.c_int(0); t1_o = ctypes.c_int(-1); n_acc = ctypes.c_int(0)
                    rc = self.lib.qwen4_hg4_decode_step_mtp(cur, ctypes.c_float(0.0), ctypes.c_float(1.0), ctypes.c_uint64(0), ctypes.byref(t0_o), ctypes.byref(t1_o), ctypes.byref(n_acc))
                    if rc < 0:
                        break
                    if n_acc.value == 2:
                        if t0_o.value in self.eos_ids:
                            self.lib.qwen4_hg4_rollback_mtp_bonus()
                            break
                        if t0_o.value == think_end_id:
                            closed_think = True
                        gen.append(t0_o.value)
                        yield emit_new([t0_o.value])
                        if len(gen) >= limit:
                            self.lib.qwen4_hg4_rollback_mtp_bonus()
                            break
                        cur = int(t1_o.value)
                    else:
                        cur = int(t0_o.value)
                else:
                    nxt = ctypes.c_int(0)
                    rc = self.lib.qwen4_hg4_cache_feed_argmax((ctypes.c_int * 1)(cur), 1, ctypes.byref(nxt))
                    if rc < 0:
                        break
                    cur = int(nxt.value)

            dc_ms = (time.perf_counter_ns() - t_dc0) / 1e6
            tot_ms = (time.perf_counter_ns() - t0) / 1e6
            if first_action_ms is None:
                first_action_ms = tot_ms
            txt = self.enc.decode(gen).replace("<|im_end|>", "").replace("<|endoftext|>", "")
            if think_budget > 0:
                txt = "<think>\n" + txt
            tok_s = round(max(1, len(gen) - 1) / (dc_ms / 1000.0), 1) if dc_ms > 0.2 else 0.0
            meta = {
                "gpu_resident": self.gpu_resident,
                "mtp": self.has_mtp,
                "prefix_hit": prefix_hit,
                "prefix_restore_ms": round(pr_ms, 3),
                "delta_tokens": len(delta),
                "prefill_ms": round(pf_ms, 2),
                "first_token_ms": round(first_token_ms or pf_ms, 2),
                "first_action_ms": round(first_action_ms, 2),
                "decode_ms": round(dc_ms, 2),
                "total_ms": round(tot_ms, 2),
                "gen_tokens": len(gen),
                "decode_tok_s": tok_s,
            }
            print(f"[Qwen4-3090 Step] {meta} | out={txt[-80:].replace(chr(10), ' ; ')!r}", flush=True)
            yield {"event": "done", "text": txt, "meta": meta}

    def complete(self, messages: list[dict], max_tokens: int = 32, think_budget: int = 0) -> tuple[str, dict]:
        txt = ""
        meta = {}
        for ev in self.complete_iter(messages, max_tokens=max_tokens, think_budget=think_budget):
            if ev["event"] == "done":
                txt = ev["text"]
                meta = ev["meta"]
        return txt, meta


SRV: Qwen4GpuServer | None = None


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/health") or self.path.startswith("/v1/models"):
            self._json(200, {
                "ok": True,
                "gpu_resident": SRV.gpu_resident if SRV else False,
                "object": "list",
                "data": [{"id": "qwen4-35b-a3b-hg4-3090", "object": "model"}],
            })
            return
        self._json(404, {"error": "not_found"})

    def do_POST(self):
        ln = int(self.headers.get("Content-Length") or "0")
        body = json.loads((self.rfile.read(ln).decode("utf-8") if ln > 0 else "{}") or "{}")
        if self.path.endswith("/chat/completions"):
            msgs = body.get("messages") or []
            max_t = min(int(body.get("max_tokens") or 32), 256)
            tb = int(body["think_budget"]) if "think_budget" in body else int(os.environ.get("CLOVER_THINK_BUDGET", "0"))
            if body.get("stream"):
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                cid = f"cmpl-{int(time.time()*1000)}"
                mdl = body.get("model") or "qwen4-35b-a3b-hg4-3090"
                for ev in SRV.complete_iter(msgs, max_tokens=max_t, think_budget=tb):
                    if ev["event"] == "stage":
                        pkt = {"id": cid, "object": "chat.completion.chunk", "model": mdl, "choices": [{"index": 0, "delta": {}}], "clover_stage": ev}
                    elif ev["event"] == "token":
                        pkt = {"id": cid, "object": "chat.completion.chunk", "model": mdl, "choices": [{"index": 0, "delta": {"content": ev["text"]}}], "t_ms": ev["t_ms"]}
                    else:
                        pkt = {"id": cid, "object": "chat.completion.chunk", "model": mdl, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "clover_metrics": ev["meta"]}
                    self.wfile.write(f"data: {json.dumps(pkt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            txt, meta = SRV.complete(msgs, max_tokens=max_t, think_budget=tb)
            self._json(200, {
                "id": f"cmpl-{int(time.time()*1000)}",
                "object": "chat.completion",
                "model": body.get("model") or "qwen4-35b-a3b-hg4-3090",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}],
                "clover_metrics": meta,
            })
            return
        self._json(404, {"error": "not_found"})


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        MODEL_DIR = Path(sys.argv[1])
    SRV = Qwen4GpuServer()
    port = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ.get("PORT", "8081"))
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"[Qwen4-3090] Serving http://127.0.0.1:{port}/v1/chat/completions", flush=True)
    httpd.serve_forever()
