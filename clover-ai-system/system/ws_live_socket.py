"""RFC 6455 Full-Duplex Live WebSocket Transport (`ws_live_socket.py`).

Eliminates per-turn HTTP request/response overhead and long-poll reconnect delays between
the Browser Web UI, `k3` / Laptop SSH Relay, and the GPU Host Studio (`:8795`):
  - `TCP_NODELAY = 1` on both client and upstream sockets (zero Nagle buffering).
  - C-speed `int.from_bytes` XOR unmasking for client frames.
  - Zero-copy raw TCP socket splice across SSH tunnels when Relay Mode is active.
  - Direct in-memory `JobRegistry` event push + command dispatch (`solve`, `resume`, `cancel`, `ping`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def compute_ws_accept(sec_websocket_key: str) -> str:
    digest = hashlib.sha1((sec_websocket_key.strip() + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def set_tcp_nodelay(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("WebSocket closed")
        buf.extend(chunk)
    return bytes(buf)


def _fast_unmask(masked: bytes, mask_key: bytes) -> bytes:
    if not masked:
        return b""
    n = len(masked)
    reps = (n + 3) // 4
    mask_full = (mask_key * reps)[:n]
    return (int.from_bytes(masked, "big") ^ int.from_bytes(mask_full, "big")).to_bytes(n, "big")


def ws_send_frame(sock: socket.socket, send_lock: threading.Lock, opcode: int, payload: bytes) -> None:
    length = len(payload)
    first_byte = 0x80 | (opcode & 0x0F)
    if length < 126:
        header = struct.pack("!BB", first_byte, length)
    elif length < 65536:
        header = struct.pack("!BBH", first_byte, 126, length)
    else:
        header = struct.pack("!BBQ", first_byte, 127, length)
    with send_lock:
        sock.sendall(header + payload)


def ws_send_json(sock: socket.socket, send_lock: threading.Lock, obj: dict[str, Any], dumps_fn: Callable[[Any], str]) -> None:
    ws_send_frame(sock, send_lock, 0x1, dumps_fn(obj).encode("utf-8"))


def ws_recv_message(sock: socket.socket, send_lock: threading.Lock, *, max_bytes: int = 8 * 1024 * 1024) -> str | None:
    """Read one complete RFC 6455 text message (handling fragmentation & Ping/Pong). Returns `None` on Close/EOF."""
    fragments: list[bytes] = []
    msg_opcode = 0
    total_len = 0

    while True:
        hdr = _recv_exact(sock, 2)
        fin = bool(hdr[0] & 0x80)
        opcode = hdr[0] & 0x0F
        masked = bool(hdr[1] & 0x80)
        length = hdr[1] & 0x7F

        if length == 126:
            length = struct.unpack("!H", _recv_exact(sock, 2))[0]
        elif length == 127:
            length = struct.unpack("!Q", _recv_exact(sock, 8))[0]

        if total_len + length > max_bytes:
            raise ValueError("WebSocket message exceeds maximum size limit")

        mask_key = _recv_exact(sock, 4) if masked else b""
        raw_payload = _recv_exact(sock, length) if length > 0 else b""
        payload = _fast_unmask(raw_payload, mask_key) if masked else raw_payload

        if opcode == 0x8:  # CLOSE
            try:
                ws_send_frame(sock, send_lock, 0x8, b"")
            except OSError:
                pass
            return None
        if opcode == 0x9:  # PING -> PONG
            ws_send_frame(sock, send_lock, 0xA, payload[:125])
            continue
        if opcode == 0xA:  # PONG
            continue

        if opcode in (0x1, 0x2):
            msg_opcode = opcode
            fragments = [payload]
            total_len = len(payload)
        elif opcode == 0x0:
            fragments.append(payload)
            total_len += len(payload)
        else:
            continue

        if fin:
            joined = b"".join(fragments)
            return joined.decode("utf-8", errors="replace") if msg_opcode == 0x1 else ""


def serve_host_websocket_session(
    client_sock: socket.socket,
    sec_key: str,
    runtime: Any,
    *,
    has_human_auth: bool,
    after_seq: int,
    dumps_fn: Callable[[Any], str],
    local_pr_hook: Callable[[dict[str, Any]], None] | None = None,
    tester_id: str = "project",
    tester_cvar: Any = None,
    companion_id: str = "",
    companion_cvar: Any = None,
    is_hosted_unlocked: bool | None = None,
    hosted_unlocked_cvar: Any = None,
    session_valid_fn: Callable[[], bool] | None = None,
) -> None:
    """Upgrade `client_sock` to RFC 6455 WebSocket and run full-duplex event push + command dispatch."""
    eff_hosted_unlocked = (
        (bool(getattr(runtime, "host_native", False)) or not bool(getattr(runtime, "_gated_public_mode", False)))
        if is_hosted_unlocked is None
        else bool(is_hosted_unlocked)
    )
    if tester_cvar is not None:
        tester_cvar.set(tester_id)
    if companion_cvar is not None:
        companion_cvar.set(companion_id)
    if hosted_unlocked_cvar is not None:
        hosted_unlocked_cvar.set(eff_hosted_unlocked)
    set_tcp_nodelay(client_sock)
    client_sock.settimeout(None)
    accept_val = compute_ws_accept(sec_key)
    handshake = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept_val}\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "\r\n"
    ).encode("ascii")
    client_sock.sendall(handshake)

    send_lock = threading.Lock()
    stop_ev = threading.Event()
    latest_now = runtime.jobs.current_seq
    oldest_now = getattr(runtime.jobs, "oldest_seq", 0)
    start_seq = min(max(0, after_seq), latest_now)

    ws_send_json(
        client_sock,
        send_lock,
        {
            "type": "STREAM_OPEN",
            "transport": "websocket",
            "after_seq": start_seq,
            "oldest_seq": oldest_now,
            "latest_seq": latest_now,
        },
        dumps_fn,
    )

    def _event_pusher() -> None:
        if tester_cvar is not None:
            tester_cvar.set(tester_id)
        if companion_cvar is not None:
            companion_cvar.set(companion_id)
        if hosted_unlocked_cvar is not None:
            hosted_unlocked_cvar.set(eff_hosted_unlocked)
        cur_seq = start_seq
        try:
            while not stop_ev.is_set():
                batch = runtime.jobs.wait_for_events(cur_seq, timeout=15.0, owner_id=tester_id)
                if stop_ev.is_set():
                    break
                if session_valid_fn is not None and not session_valid_fn():
                    ws_send_frame(client_sock, send_lock, 0x8, b"")
                    stop_ev.set()
                    break
                if batch:
                    for ev in batch:
                        cur_seq = max(cur_seq, int(ev["seq"]))
                        wire_ev = {k: v for k, v in ev.items() if k != "_owner_id"}
                        if local_pr_hook is not None and wire_ev.get("type") == "JOB_DONE":
                            inner_res = (wire_ev.get("result") or {}).get("result")
                            if isinstance(inner_res, dict) and inner_res.get("deferred_local_publish"):
                                local_pr_hook(inner_res)
                        ws_send_json(client_sock, send_lock, wire_ev, dumps_fn)
                else:
                    if (
                        not runtime.host_native
                        and runtime.active_relay_config is not None
                        and not runtime.jobs.has_running_local_connect()
                        and not (hasattr(runtime.jobs, "has_running_jobs") and runtime.jobs.has_running_jobs(tester_id))
                    ):
                        # Trigger clean reconnect only when idle so active video/research jobs never drop mid-flight!
                        ws_send_frame(client_sock, send_lock, 0x8, b"")
                        stop_ev.set()
                        break
                    ws_send_json(
                        client_sock,
                        send_lock,
                        {"type": "HEARTBEAT", "seq": cur_seq, "ts": round(time.time(), 3)},
                        dumps_fn,
                    )
        except OSError:
            stop_ev.set()

    pusher = threading.Thread(target=_event_pusher, name="clover-ws-pusher", daemon=True)
    pusher.start()

    try:
        while not stop_ev.is_set():
            raw_txt = ws_recv_message(client_sock, send_lock)
            if raw_txt is None:
                break
            if not raw_txt:
                continue
            try:
                cmd = json.loads(raw_txt)
            except Exception:
                continue
            if not isinstance(cmd, dict):
                continue
            op = str(cmd.get("op") or cmd.get("kind") or "")
            req_id = str(cmd.get("req_id") or "")

            if session_valid_fn is not None and not session_valid_fn():
                ws_send_json(
                    client_sock,
                    send_lock,
                    {"type": "error", "req_id": req_id, "ok": False, "error": "Group membership has been revoked.", "code": 401},
                    dumps_fn,
                )
                ws_send_frame(client_sock, send_lock, 0x8, b"")
                stop_ev.set()
                break

            if op == "ping":
                ws_send_json(client_sock, send_lock, {"type": "PONG", "req_id": req_id, "ts": round(time.time(), 3)}, dumps_fn)
            elif op == "client_context":
                cid_ctx = str(cmd.get("conversation_id", ""))
                raw_ctx = cmd.get("client_context") if isinstance(cmd.get("client_context"), dict) else cmd
                res_ctx: dict[str, Any] = {}
                if hasattr(runtime, "update_client_context"):
                    try:
                        res_ctx = runtime.update_client_context(cid_ctx, raw_ctx)
                    except Exception as exc:
                        ws_send_json(
                            client_sock,
                            send_lock,
                            {"type": "WS_ACK", "req_id": req_id, "ok": False, "error": str(exc)[:200]},
                            dumps_fn,
                        )
                        continue
                ws_send_json(
                    client_sock,
                    send_lock,
                    {
                        "type": "WS_ACK",
                        "req_id": req_id,
                        "ok": True,
                        "conversation_id": res_ctx.get("conversation_id", cid_ctx),
                        "enabled": bool(res_ctx.get("enabled", False)),
                        "label": str(res_ctx.get("label", "")),
                        "short_label": str(res_ctx.get("short_label", "")),
                    },
                    dumps_fn,
                )
            elif op == "solve":
                goal_s = str(cmd.get("goal", ""))
                cid_s = str(cmd.get("conversation_id", ""))
                aids = list(cmd.get("attachment_ids") or [])
                orig = str(cmd.get("origin", "user"))
                exec_m = str(cmd.get("execution_mode", "ask"))
                if exec_m == "auto" and not has_human_auth:
                    exec_m = "ask"
                req_jid = str(cmd.get("job_id", ""))
                c_ctx_s = cmd.get("client_context") if isinstance(cmd.get("client_context"), dict) else None
                jid = runtime.jobs.start_job(
                    "solve",
                    lambda _jid, _cancel, emit, _g=goal_s, _c=cid_s, _a=aids, _o=orig, _e=exec_m, _ctx=c_ctx_s: runtime.solve(
                        _g,
                        conversation_id=_c,
                        attachment_ids=_a,
                        origin=_o,
                        execution_mode=_e,
                        client_context=_ctx,
                        cancel_event=_cancel,
                        event_cb=emit,
                    ),
                    requested_job_id=req_jid,
                )
                ws_send_json(client_sock, send_lock, {"type": "WS_ACK", "req_id": req_id, "ok": True, "job_id": jid}, dumps_fn)
            elif op == "resume":
                if not has_human_auth:
                    ws_send_json(client_sock, send_lock, {"type": "WS_ACK", "req_id": req_id, "ok": False, "error": "Human auth required"}, dumps_fn)
                    continue
                pid = str(cmd.get("pause_id", ""))
                appr = bool(cmd.get("approved", False))
                steer = str(cmd.get("steered_goal", ""))
                cid_r = str(cmd.get("conversation_id", ""))
                req_jid = str(cmd.get("job_id", ""))
                jid = runtime.jobs.start_job(
                    "resume",
                    lambda _jid, _cancel, emit, _p=pid, _ap=appr, _st=steer, _cr=cid_r: runtime.resume(
                        _p,
                        approved=_ap,
                        steered_goal=_st,
                        conversation_id=_cr,
                        cancel_event=_cancel,
                        event_cb=emit,
                    ),
                    requested_job_id=req_jid,
                )
                ws_send_json(client_sock, send_lock, {"type": "WS_ACK", "req_id": req_id, "ok": True, "job_id": jid}, dumps_fn)
            elif op == "cancel":
                ok_c = runtime.jobs.cancel_job(str(cmd.get("job_id", "")))
                ws_send_json(client_sock, send_lock, {"type": "WS_ACK", "req_id": req_id, "ok": ok_c}, dumps_fn)
            elif op == "live_frame":
                cid_f = str(cmd.get("conversation_id", ""))
                src_f = str(cmd.get("source", "webcam"))
                jpg_f = str(cmd.get("jpeg_b64", ""))
                facing_mode = str(cmd.get("facing_mode", ""))
                if jpg_f and hasattr(runtime, "ingest_live_visual_frame_async"):
                    try:
                        runtime.ingest_live_visual_frame_async(cid_f, src_f, jpg_f, facing_mode=facing_mode)
                    except PermissionError as exc:
                        ws_send_json(
                            client_sock,
                            send_lock,
                            {"type": "error", "req_id": req_id, "ok": False, "error": str(exc), "code": 409},
                            dumps_fn,
                        )
            elif op == "live_audio_chunk":
                cid_a = str(cmd.get("conversation_id", ""))
                pcm_b64 = str(cmd.get("pcm16_b64", ""))
                sr_a = int(cmd.get("sample_rate", 16000) or 16000)
                if pcm_b64 and hasattr(runtime, "append_live_audio_chunk_async"):
                    try:
                        runtime.append_live_audio_chunk_async(cid_a, pcm_b64, sr_a)
                    except PermissionError as exc:
                        ws_send_json(
                            client_sock,
                            send_lock,
                            {"type": "error", "req_id": req_id, "ok": False, "error": str(exc), "code": 409},
                            dumps_fn,
                        )
            elif op == "live_audio_reset":
                cid_r2 = str(cmd.get("conversation_id", ""))
                if hasattr(runtime, "reset_live_audio_buffer"):
                    runtime.reset_live_audio_buffer(cid_r2)
            elif op == "live_audio_commit":
                cid_c = str(cmd.get("conversation_id", ""))
                fb_txt = str(cmd.get("fallback_transcript", ""))
                exec_mc = str(cmd.get("execution_mode", "auto"))
                if exec_mc == "auto" and not has_human_auth:
                    exec_mc = "ask"
                req_jid = str(cmd.get("job_id", ""))
                lf_b64 = str(cmd.get("live_frame_b64", ""))
                lf_src = str(cmd.get("live_frame_source", "webcam"))
                facing_mode = str(cmd.get("facing_mode", ""))
                full_pcm_b64 = str(cmd.get("pcm16_b64", ""))
                commit_sr = int(cmd.get("sample_rate", 16000) or 16000)
                hear_mode = str(cmd.get("hear_mode", "my_voice") or "my_voice")
                c_ctx_c = cmd.get("client_context") if isinstance(cmd.get("client_context"), dict) else None
                if hasattr(runtime, "commit_live_audio_job"):
                    try:
                        jid = runtime.commit_live_audio_job(
                            cid_c,
                            fallback_transcript=fb_txt,
                            execution_mode=exec_mc,
                            requested_job_id=req_jid,
                            live_frame_b64=lf_b64,
                            live_frame_source=lf_src,
                            facing_mode=facing_mode,
                            pcm16_b64=full_pcm_b64,
                            sample_rate=commit_sr,
                            client_context=c_ctx_c,
                            hear_mode=hear_mode,
                        )
                    except PermissionError as exc:
                        ws_send_json(
                            client_sock,
                            send_lock,
                            {"type": "error", "req_id": req_id, "ok": False, "error": str(exc), "code": 409},
                            dumps_fn,
                        )
                        continue
                    ws_send_json(client_sock, send_lock, {"type": "WS_ACK", "req_id": req_id, "ok": True, "job_id": jid}, dumps_fn)
    except (EOFError, OSError, ValueError):
        pass
    finally:
        stop_ev.set()
        try:
            client_sock.close()
        except OSError:
            pass


def splice_websocket_to_upstream(
    client_sock: socket.socket,
    sec_key: str,
    path_and_query: str,
    relay_cfg: tuple[str, str, str],
    *,
    include_human_token: bool,
    tester_id: str = "project",
    companion_id: str = "",
    session_valid_fn: Callable[[], bool] | None = None,
) -> None:
    """Zero-copy raw TCP WebSocket splice across SSH tunnel (`Browser <-> Relay <-> SSH <-> Host :8795/ws`)."""
    upstream_base, d_tok, h_tok = relay_cfg
    u_parsed = urlparse(upstream_base)
    u_host = u_parsed.hostname or "127.0.0.1"
    u_port = u_parsed.port or 8795

    up_sock = socket.create_connection((u_host, u_port), timeout=10.0)
    set_tcp_nodelay(up_sock)
    set_tcp_nodelay(client_sock)

    lines = [
        f"GET {path_and_query} HTTP/1.1",
        f"Host: {u_host}:{u_port}",
        f"Origin: http://{u_host}:{u_port}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {sec_key}",
        "Sec-WebSocket-Version: 13",
    ]
    if d_tok:
        lines.append(f"Authorization: Bearer {d_tok}")
    if tester_id:
        lines.append(f"X-Clover-Tester-Id: {tester_id}")
    if companion_id:
        lines.append(f"X-Clover-Companion-Id: {companion_id}")
    if include_human_token and h_tok:
        lines.append(f"X-Clover-Human-Token: {h_tok}")
    up_sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))

    # Read upstream HTTP 101 response header + any early WebSocket frames that arrived in the same packet!
    hdr_buf = bytearray()
    while b"\r\n\r\n" not in hdr_buf:
        chunk = up_sock.recv(4096)
        if not chunk:
            up_sock.close()
            raise ConnectionError("Upstream WebSocket closed before handshake")
        hdr_buf.extend(chunk)
        if len(hdr_buf) > 16384:
            up_sock.close()
            raise ConnectionError("Oversized upstream WebSocket handshake")

    sep_idx = hdr_buf.index(b"\r\n\r\n") + 4
    status_line = bytes(hdr_buf[:sep_idx]).split(b"\r\n", 1)[0]
    if b" 101 " not in status_line:
        up_sock.close()
        raise ConnectionError(f"Upstream rejected WebSocket upgrade: {status_line.decode('latin1', 'replace')}")

    up_sock.settimeout(None)
    client_sock.settimeout(None)
    # Forward the 101 response + any piggybacked initial STREAM_OPEN frame straight to the browser!
    client_sock.sendall(bytes(hdr_buf))

    done = threading.Event()

    def _pipe(src: socket.socket, dst: socket.socket, *, enforce_session: bool = False) -> None:
        try:
            while not done.is_set():
                data = src.recv(65536)
                if not data:
                    break
                if enforce_session and session_valid_fn is not None and not session_valid_fn():
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            done.set()
            for s in (src, dst):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    t_up_to_cli = threading.Thread(
        target=_pipe,
        args=(up_sock, client_sock),
        kwargs={"enforce_session": True},
        name="clover-ws-splice-down",
        daemon=True,
    )
    t_up_to_cli.start()
    _pipe(client_sock, up_sock, enforce_session=True)
    t_up_to_cli.join(timeout=2.0)
    for s in (up_sock, client_sock):
        try:
            s.close()
        except OSError:
            pass
