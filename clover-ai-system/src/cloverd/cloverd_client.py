"""Pure-stdlib Python `CLTS` v1 Binary Token-Socket Client & Loopback Reference Server (`cloverd_client.py`).

Speaks the exact zero-JSON binary wire protocol defined in `src/cloverd/cloverd.h`:
  - `16-byte` frame header (`<4sBBHII`): `magic=b"CLTS"`, `version=1`, `opcode`, `flags`, `req_id`, `payload_len`
  - `OP_PING (1)`           -> `16-byte` `CloverdPong` (`<IIQ`)
  - `OP_PREFILL_GEN (2)`    -> streams `4 B/tok` `<i` token IDs + `<i` sentinel + `32-byte` `CloverdTelemetry`
  - `OP_EMBED_SOFT (3)`     -> mixed discrete token IDs + continuous FP32 soft embeddings + `4 B/tok` stream
  - `OP_BODY_TELEMETRY (4)` -> `48-byte` `CloverdBodyTelemetry` (`<IIIIIIIIfffI`)
  - `OP_STOP (5)`           -> cancels an active generation request immediately via lock-free ring flag
"""
from __future__ import annotations

import dataclasses
import http.client
import json
import os
import socket
import struct
import threading
import time
from collections.abc import Iterator, Sequence
from typing import Any

CLOVERD_MAGIC = b"CLTS"
CLOVERD_PROTO_VERSION = 1
CLOVERD_PINNED_RING_BYTES = 65536
CLOVERD_RING_TOKEN_CAP = 8192
CLOVERD_VOCAB_QWEN4 = 248320
CLOVERD_EMBED_DIM_QWEN4 = 2048

CLOVERD_DEFAULT_TSOCK_PORT = 8789
CLOVERD_DEFAULT_HTTP_PORT = 8791
CLOVERD_MAX_PAYLOAD_BYTES = 64 * 1024 * 1024

# Opcodes (`enum cloverd_opcode_e`)
OP_PING = 0x01
OP_PREFILL_GEN = 0x02
OP_EMBED_SOFT = 0x03
OP_BODY_TELEMETRY = 0x04
OP_STOP = 0x05
OP_ERROR = 0xFF

# Frame flags (`enum cloverd_frame_flags_e`)
CLOVERD_FLAG_NONE = 0x0000
CLOVERD_FLAG_STREAM = 0x0001
CLOVERD_FLAG_MOCK = 0x0002
CLOVERD_FLAG_ERROR = 0x8000

# Stream sentinels (`enum cloverd_stream_sentinel_e`)
CLOVERD_STREAM_END = -1
CLOVERD_STREAM_STOPPED = -2
CLOVERD_STREAM_ERROR = -3

# Telemetry status bitflags (`enum cloverd_telemetry_flags_e`)
CLOVERD_TELEM_OK = 0x00
CLOVERD_TELEM_STOPPED = 0x01
CLOVERD_TELEM_GPU_RESIDENT = 0x02
CLOVERD_TELEM_CUDA_PINNED = 0x04
CLOVERD_TELEM_MLOCKED_RING = 0x08
CLOVERD_TELEM_MOCK_ENGINE = 0x10

# Exact binary struct codecs matching `cloverd.h` `_Static_assert`s
HDR_STRUCT = struct.Struct("<4sBBHII")             # 16 bytes
PONG_STRUCT = struct.Struct("<IIQ")                # 16 bytes
GEN_REQ_STRUCT = struct.Struct("<IIiffI")          # 24 bytes
SOFT_REQ_STRUCT = struct.Struct("<IIIiff")         # 24 bytes
TOK_STRUCT = struct.Struct("<i")                   # 4 bytes
U32_STRUCT = struct.Struct("<I")                   # 4 bytes
TELEMETRY_STRUCT = struct.Struct("<IIfffIII")      # 32 bytes
BODY_TELEM_STRUCT = struct.Struct("<IIIIIIIIfffI") # 48 bytes


class CloverdError(RuntimeError):
    """Protocol or server error returned by `cloverd`."""


@dataclasses.dataclass(frozen=True)
class CloverdPong:
    engine_ready: bool
    pinned_ring_mode: int
    uptime_ms: int
    rtt_ms: float


@dataclasses.dataclass(frozen=True)
class CloverdTelemetry:
    prefill_tok: int
    decode_tok: int
    prefill_ms: float
    decode_ms: float
    decode_tok_s: float
    vram_used_mib: int
    ram_free_mib: int
    status_flags: int = 0
    sentinel: int = CLOVERD_STREAM_END
    wire_rx_bytes: int = 0

    @property
    def stopped(self) -> bool:
        return bool(self.status_flags & CLOVERD_TELEM_STOPPED) or self.sentinel == CLOVERD_STREAM_STOPPED

    @property
    def gpu_resident(self) -> bool:
        return bool(self.status_flags & CLOVERD_TELEM_GPU_RESIDENT)

    @property
    def token_frame_bytes_each(self) -> int:
        return 4


@dataclasses.dataclass(frozen=True)
class CloverdBodyTelemetry:
    vram_used_mib: int
    vram_total_mib: int
    ram_free_mib: int
    ram_total_mib: int
    rss_mib: int
    active_requests: int
    pinned_ring_mode: int
    gpu_resident: bool
    decode_tok_s: float
    prefill_tok_s: float
    cpu_load_pct: float
    total_decode_tok: int


def parse_tsock_Endpoint(endpoint: str | tuple[str, int]) -> tuple[str, int]:
    """Parse `'tsock://127.0.0.1:8789'`, `'127.0.0.1:8789'`, or `(host, port)`."""
    if isinstance(endpoint, tuple):
        return str(endpoint[0]), int(endpoint[1])
    raw = str(endpoint).strip()
    if raw.startswith("tsock://"):
        raw = raw[len("tsock://") :]
    if "/" in raw:
        raw = raw.split("/", 1)[0]
    if ":" in raw:
        host, port_s = raw.rsplit(":", 1)
        return (host or "127.0.0.1"), int(port_s)
    return (raw or "127.0.0.1"), CLOVERD_DEFAULT_TSOCK_PORT


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if r == 0:
            raise ConnectionError("cloverd socket closed by peer")
        got += r
    return bytes(buf)


def _pack_header(opcode: int, req_id: int, payload_len: int, flags: int = 0) -> bytes:
    return HDR_STRUCT.pack(
        CLOVERD_MAGIC,
        CLOVERD_PROTO_VERSION,
        opcode & 0xFF,
        flags & 0xFFFF,
        req_id & 0xFFFFFFFF,
        payload_len & 0xFFFFFFFF,
    )


def _recv_header(sock: socket.socket) -> tuple[int, int, int, int]:
    raw = _recv_exact(sock, HDR_STRUCT.size)
    magic, version, opcode, flags, req_id, payload_len = HDR_STRUCT.unpack(raw)
    if magic != CLOVERD_MAGIC or version != CLOVERD_PROTO_VERSION:
        raise CloverdError(f"Invalid CLTS header magic={magic!r} version={version}")
    if payload_len > CLOVERD_MAX_PAYLOAD_BYTES:
        raise CloverdError(f"Payload length {payload_len} exceeds safety limit")
    return opcode, flags, req_id, payload_len


class CloverdTokenStream(Iterator[int]):
    """Live `4 B/tok` token-ID iterator backed by a `CLTS` socket stream + trailing `CloverdTelemetry`."""

    def __init__(self, sock: socket.socket, req_id: int, release_cb: Any) -> None:
        self._sock = sock
        self.req_id = req_id
        self._release_cb = release_cb
        self._done = False
        self._rx_bytes = HDR_STRUCT.size
        self.telemetry: CloverdTelemetry | None = None

    def __iter__(self) -> CloverdTokenStream:
        return self

    def __next__(self) -> int:
        if self._done:
            raise StopIteration
        try:
            raw4 = _recv_exact(self._sock, 4)
            self._rx_bytes += 4
            (tok_or_sentinel,) = TOK_STRUCT.unpack(raw4)
            if tok_or_sentinel < 0:
                raw_tr = _recv_exact(self._sock, TELEMETRY_STRUCT.size)
                self._rx_bytes += TELEMETRY_STRUCT.size
                (
                    pf_tok,
                    dec_tok,
                    pf_ms,
                    dec_ms,
                    dec_tps,
                    vram_mib,
                    ram_free_mib,
                    sflags,
                ) = TELEMETRY_STRUCT.unpack(raw_tr)
                self.telemetry = CloverdTelemetry(
                    prefill_tok=pf_tok,
                    decode_tok=dec_tok,
                    prefill_ms=pf_ms,
                    decode_ms=dec_ms,
                    decode_tok_s=dec_tps,
                    vram_used_mib=vram_mib,
                    ram_free_mib=ram_free_mib,
                    status_flags=sflags,
                    sentinel=tok_or_sentinel,
                    wire_rx_bytes=self._rx_bytes,
                )
                self._done = True
                self._release_cb(ok=True)
                if tok_or_sentinel == CLOVERD_STREAM_ERROR:
                    raise CloverdError("cloverd engine reported CLOVERD_STREAM_ERROR")
                raise StopIteration
            return tok_or_sentinel
        except StopIteration:
            raise
        except Exception:
            self._done = True
            self._release_cb(ok=False)
            raise

    def close(self) -> None:
        if not self._done:
            self._done = True
            self._release_cb(ok=False)


class CloverdClient:
    """Persistent `TCP_NODELAY` binary `CLTS` v1 client for `cloverd`."""

    def __init__(
        self,
        endpoint: str | tuple[str, int] = ("127.0.0.1", CLOVERD_DEFAULT_TSOCK_PORT),
        http_port: int = CLOVERD_DEFAULT_HTTP_PORT,
        timeout_s: float = 30.0,
    ) -> None:
        self.host, self.tsock_port = parse_tsock_Endpoint(endpoint)
        self.http_port = int(http_port)
        self.timeout_s = float(timeout_s)
        self._sock: socket.socket | None = None
        self._mu = threading.Lock()
        self._req_seq = 0

    def __enter__(self) -> CloverdClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _next_req_id(self) -> int:
        self._req_seq = ((self._req_seq + 1) & 0x7FFFFFFF) or 1
        return self._req_seq

    def _ensure_sock(self) -> socket.socket:
        if self._sock is not None:
            return self._sock
        s = socket.create_connection((self.host, self.tsock_port), timeout=self.timeout_s)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        self._sock = s
        return s

    def _drop_sock(self) -> None:
        s = self._sock
        self._sock = None
        if s is not None:
            try:
                s.close()
            except OSError:
                pass

    def close(self) -> None:
        with self._mu:
            self._drop_sock()

    def _read_reply_checked(self, sock: socket.socket, expected_op: int, expected_req_id: int) -> tuple[int, bytes]:
        opcode, flags, r_id, plen = _recv_header(sock)
        body = _recv_exact(sock, plen) if plen > 0 else b""
        if opcode == OP_ERROR or (flags & CLOVERD_FLAG_ERROR):
            msg = body.decode("utf-8", errors="replace") if body else "unknown cloverd error"
            raise CloverdError(msg)
        if opcode != expected_op or r_id != expected_req_id:
            raise CloverdError(
                f"Mismatched CLTS reply (got op={opcode} req={r_id}, expected op={expected_op} req={expected_req_id})"
            )
        return flags, body

    def ping(self) -> CloverdPong:
        with self._mu:
            req_id = self._next_req_id()
            try:
                s = self._ensure_sock()
                t0 = time.perf_counter()
                s.sendall(_pack_header(OP_PING, req_id, 0))
                _, body = self._read_reply_checked(s, OP_PING, req_id)
                rtt_ms = (time.perf_counter() - t0) * 1000.0
                if len(body) != PONG_STRUCT.size:
                    raise CloverdError(f"Invalid OP_PING payload length {len(body)}")
                ready, ring_mode, up_ms = PONG_STRUCT.unpack(body)
                return CloverdPong(
                    engine_ready=bool(ready),
                    pinned_ring_mode=int(ring_mode),
                    uptime_ms=int(up_ms),
                    rtt_ms=round(rtt_ms, 3),
                )
            except Exception:
                self._drop_sock()
                raise

    def stream_tokens(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 32,
        eos_token_id: int = -1,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        req_id: int | None = None,
    ) -> CloverdTokenStream:
        if not prompt_ids:
            raise ValueError("prompt_ids must contain at least 1 token ID")
        self._mu.acquire()
        released = False

        def _release(ok: bool) -> None:
            nonlocal released
            if released:
                return
            released = True
            if not ok:
                self._drop_sock()
            self._mu.release()

        try:
            rid = int(req_id) if req_id is not None else self._next_req_id()
            n_p = len(prompt_ids)
            req_body = GEN_REQ_STRUCT.pack(
                n_p, int(max_new_tokens), int(eos_token_id), float(temperature), float(top_p), int(seed) & 0xFFFFFFFF
            ) + struct.pack(f"<{n_p}i", *prompt_ids)
            s = self._ensure_sock()
            s.sendall(_pack_header(OP_PREFILL_GEN, rid, len(req_body)) + req_body)
            flags, _ = self._read_reply_checked(s, OP_PREFILL_GEN, rid)
            if not (flags & CLOVERD_FLAG_STREAM):
                raise CloverdError("Expected CLOVERD_FLAG_STREAM on OP_PREFILL_GEN response")
            return CloverdTokenStream(s, rid, _release)
        except Exception:
            _release(ok=False)
            raise

    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 32,
        eos_token_id: int = -1,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        req_id: int | None = None,
    ) -> tuple[list[int], CloverdTelemetry]:
        stream = self.stream_tokens(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            req_id=req_id,
        )
        try:
            tokens = list(stream)
        finally:
            stream.close()
        assert stream.telemetry is not None
        return tokens, stream.telemetry

    def embed_soft(
        self,
        token_ids: Sequence[int],
        is_soft: Sequence[int | bool],
        soft_embeds: Sequence[Sequence[float]],
        embed_dim: int = CLOVERD_EMBED_DIM_QWEN4,
        max_new_tokens: int = 8,
        eos_token_id: int = -1,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> tuple[list[int], CloverdTelemetry]:
        if len(token_ids) == 0 or len(token_ids) != len(is_soft):
            raise ValueError("token_ids and is_soft must be non-empty and equal length")
        n_tok = len(token_ids)
        soft_flags = [1 if b else 0 for b in is_soft]
        n_soft = sum(soft_flags)
        if len(soft_embeds) != n_soft:
            raise ValueError(f"Expected {n_soft} soft embedding rows, got {len(soft_embeds)}")

        pad_len = ((n_tok + 3) & ~3) - n_tok
        mask_bytes = bytes(soft_flags) + (b"\x00" * pad_len)

        flat_floats: list[float] = []
        for row in soft_embeds:
            if len(row) != embed_dim:
                raise ValueError(f"Soft embedding row length {len(row)} != embed_dim {embed_dim}")
            flat_floats.extend(float(v) for v in row)

        req_hdr = SOFT_REQ_STRUCT.pack(
            n_tok, int(embed_dim), int(max_new_tokens), int(eos_token_id), float(temperature), float(top_p)
        )
        ids_bytes = struct.pack(f"<{n_tok}i", *token_ids)
        soft_bytes = struct.pack(f"<{len(flat_floats)}f", *flat_floats) if flat_floats else b""
        payload = req_hdr + ids_bytes + mask_bytes + soft_bytes

        self._mu.acquire()
        released = False

        def _release(ok: bool) -> None:
            nonlocal released
            if released:
                return
            released = True
            if not ok:
                self._drop_sock()
            self._mu.release()

        try:
            rid = self._next_req_id()
            s = self._ensure_sock()
            s.sendall(_pack_header(OP_EMBED_SOFT, rid, len(payload)) + payload)
            flags, _ = self._read_reply_checked(s, OP_EMBED_SOFT, rid)
            if not (flags & CLOVERD_FLAG_STREAM):
                raise CloverdError("Expected CLOVERD_FLAG_STREAM on OP_EMBED_SOFT response")
            stream = CloverdTokenStream(s, rid, _release)
        except Exception:
            _release(ok=False)
            raise

        try:
            tokens = list(stream)
        finally:
            stream.close()
        assert stream.telemetry is not None
        return tokens, stream.telemetry

    def body_telemetry(self) -> CloverdBodyTelemetry:
        with self._mu:
            rid = self._next_req_id()
            try:
                s = self._ensure_sock()
                s.sendall(_pack_header(OP_BODY_TELEMETRY, rid, 0))
                _, body = self._read_reply_checked(s, OP_BODY_TELEMETRY, rid)
                if len(body) != BODY_TELEM_STRUCT.size:
                    raise CloverdError(f"Invalid OP_BODY_TELEMETRY size {len(body)}")
                vals = BODY_TELEM_STRUCT.unpack(body)
                return CloverdBodyTelemetry(
                    vram_used_mib=vals[0],
                    vram_total_mib=vals[1],
                    ram_free_mib=vals[2],
                    ram_total_mib=vals[3],
                    rss_mib=vals[4],
                    active_requests=vals[5],
                    pinned_ring_mode=vals[6],
                    gpu_resident=bool(vals[7]),
                    decode_tok_s=vals[8],
                    prefill_tok_s=vals[9],
                    cpu_load_pct=vals[10],
                    total_decode_tok=vals[11],
                )
            except Exception:
                self._drop_sock()
                raise

    def stop(self, target_req_id: int = 0) -> int:
        """Send `OP_STOP` (`target_req_id=0` cancels any active request)."""
        with self._mu:
            try:
                s = self._ensure_sock()
                s.sendall(_pack_header(OP_STOP, int(target_req_id), 0))
                _, body = self._read_reply_checked(s, OP_STOP, int(target_req_id))
                (stopped_n,) = U32_STRUCT.unpack(body)
                return int(stopped_n)
            except Exception:
                self._drop_sock()
                raise

    def _http_get_json(self, path: str) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection(self.host, self.http_port, timeout=self.timeout_s)
        try:
            conn.request("GET", path, headers={"Connection": "close"})
            resp = conn.getresponse()
            raw = resp.read()
            status = resp.status
        finally:
            conn.close()
        return status, json.loads(raw.decode("utf-8"))

    def health(self) -> dict[str, Any]:
        status, data = self._http_get_json("/health")
        if status != 200:
            raise CloverdError(f"HTTP /health returned status {status}: {data}")
        return data

    def metrics(self) -> dict[str, Any]:
        status, data = self._http_get_json("/metrics")
        if status != 200:
            raise CloverdError(f"HTTP /metrics returned status {status}: {data}")
        return data

    def models(self) -> dict[str, Any]:
        status, data = self._http_get_json("/v1/models")
        if status != 200:
            raise CloverdError(f"HTTP /v1/models returned status {status}: {data}")
        return data


# ============================================================================================================
# Wire-Identical Pure-Python Loopback Server (Used on Windows / Non-GCC Hosts to Validate `CLTS` v1 End-to-End)
# ============================================================================================================

def _host_ram_free_mib() -> tuple[int, int]:
    if os.name == "nt":
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return int(ms.ullAvailPhys >> 20), int(ms.ullTotalPhys >> 20)
        return 1024, 8192
    try:
        tot_kb = 0
        avail_kb = 0
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    tot_kb = int(ln.split()[1])
                elif ln.startswith("MemAvailable:"):
                    avail_kb = int(ln.split()[1])
        return max(1, avail_kb >> 10), max(1, tot_kb >> 10)
    except OSError:
        return 1024, 8192


class CloverdReferenceServer:
    """Bit-exact `CLTS` v1 + HTTP `/health` `/metrics` `/v1/models` loopback reference daemon."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        tsock_port: int = 0,
        http_port: int = 0,
        mock_step_us: int = 0,
        model_id: str = "qwen4-35b-a3b-hg4",
    ) -> None:
        self.host = host
        self.mock_step_us = int(mock_step_us)
        self.model_id = model_id
        self._start_t = time.perf_counter()
        self._closed = False
        self._ring_buf = bytearray(CLOVERD_PINNED_RING_BYTES)

        self._engine_mu = threading.Lock()
        self._stats_mu = threading.Lock()
        self._active_req_id = 0
        self._stop_flag = False
        self._active_requests = 0
        self._total_requests = 0
        self._total_prefill_tok = 0
        self._total_decode_tok = 0
        self._last_decode_tps = 0.0
        self._ema_decode_tps = 0.0
        self._last_prefill_tps = 0.0

        self._client_socks: set[socket.socket] = set()
        self._threads: list[threading.Thread] = []

        self._tsock_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._tsock_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._tsock_srv.bind((host, tsock_port))
        self._tsock_srv.listen(32)
        self.bound_tsock_port = int(self._tsock_srv.getsockname()[1])

        self._http_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._http_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._http_srv.bind((host, http_port))
        self._http_srv.listen(32)
        self.bound_http_port = int(self._http_srv.getsockname()[1])

        t1 = threading.Thread(target=self._accept_tsock, daemon=True)
        t2 = threading.Thread(target=self._accept_http, daemon=True)
        t1.start()
        t2.start()
        self._threads.extend([t1, t2])

    def close(self) -> None:
        self._closed = True
        for srv in (self._tsock_srv, self._http_srv):
            try:
                srv.close()
            except OSError:
                pass
        with self._stats_mu:
            socks = list(self._client_socks)
            self._client_socks.clear()
        for cs in socks:
            try:
                cs.close()
            except OSError:
                pass
        for t in self._threads:
            t.join(timeout=1.0)

    def __enter__(self) -> CloverdReferenceServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _accept_tsock(self) -> None:
        while not self._closed:
            try:
                conn, _ = self._tsock_srv.accept()
            except OSError:
                break
            with self._stats_mu:
                self._client_socks.add(conn)
            th = threading.Thread(target=self._serve_tsock_conn, args=(conn,), daemon=True)
            th.start()

    def _accept_http(self) -> None:
        while not self._closed:
            try:
                conn, _ = self._http_srv.accept()
            except OSError:
                break
            with self._stats_mu:
                self._client_socks.add(conn)
            th = threading.Thread(target=self._serve_http_conn, args=(conn,), daemon=True)
            th.start()

    @staticmethod
    def _mock_step_tok(ctx_hash: int, step_idx: int, temperature: float, seed: int) -> int:
        z = (ctx_hash + 0x9E3779B97F4A7C15 + step_idx * 0xD6E8FEB86659FD93) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        mix = ((z ^ (z >> 32)) + step_idx * 131) & 0xFFFFFFFF
        if temperature > 1e-5 and seed != 0:
            mix ^= ((seed * 2654435761 + step_idx) & 0xFFFFFFFF)
        return 100 + (mix % (CLOVERD_VOCAB_QWEN4 - 500))

    def _run_stream(
        self,
        conn: socket.socket,
        opcode: int,
        req_id: int,
        prompt_ids: Sequence[int],
        soft_first_words: dict[int, int],
        max_new_tokens: int,
        eos_token_id: int,
        temperature: float,
        seed: int,
    ) -> None:
        conn.sendall(_pack_header(opcode, req_id, 0, CLOVERD_FLAG_STREAM | CLOVERD_FLAG_MOCK))
        with self._stats_mu:
            self._active_requests += 1
            self._total_requests += 1

        with self._engine_mu:
            self._active_req_id = req_id
            self._stop_flag = False

            t_pf0 = time.perf_counter()
            h = 0xCBF29CE484222325
            for idx, pid in enumerate(prompt_ids):
                v = pid & 0xFFFFFFFF
                if idx in soft_first_words:
                    sw = soft_first_words[idx]
                    v = ((v ^ (sw + 0x9E3779B97F4A7C15)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                    v ^= v >> 29
                h ^= v
                h = ((h ^ (h >> 30)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
            cur_tok = self._mock_step_tok(h, 0, temperature, seed)
            prefill_ms = max((time.perf_counter() - t_pf0) * 1000.0, 1e-4)

            t_dec0 = time.perf_counter()
            gen_count = 0
            stopped = False

            for step in range(max_new_tokens):
                if self._stop_flag:
                    stopped = True
                    break
                # Write into the 64 KiB SPSC ring region slot before flushing 4B wire frame
                slot_off = 32768 + ((step & (CLOVERD_RING_TOKEN_CAP - 1)) * 4)
                TOK_STRUCT.pack_into(self._ring_buf, slot_off, cur_tok)
                (wire_tok,) = TOK_STRUCT.unpack_from(self._ring_buf, slot_off)

                conn.sendall(TOK_STRUCT.pack(wire_tok))
                gen_count += 1
                if eos_token_id >= 0 and wire_tok == eos_token_id:
                    break
                if step + 1 >= max_new_tokens:
                    break
                if self.mock_step_us > 0:
                    time.sleep(self.mock_step_us / 1_000_000.0)
                h = ((h ^ (wire_tok & 0xFFFFFFFF)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
                cur_tok = self._mock_step_tok(h, step + 1, temperature, seed)

            decode_ms = max((time.perf_counter() - t_dec0) * 1000.0, 1e-4)
            self._active_req_id = 0

        decode_tps = (gen_count * 1000.0 / decode_ms) if gen_count > 0 else 0.0
        prefill_tps = (len(prompt_ids) * 1000.0 / prefill_ms) if prompt_ids else 0.0
        ram_free_mib, _ = _host_ram_free_mib()
        tflags = CLOVERD_TELEM_MOCK_ENGINE | (CLOVERD_TELEM_STOPPED if stopped else 0)

        with self._stats_mu:
            self._active_requests = max(0, self._active_requests - 1)
            self._total_prefill_tok += len(prompt_ids)
            self._total_decode_tok += gen_count
            if gen_count > 0:
                self._last_decode_tps = decode_tps
                self._ema_decode_tps = (
                    decode_tps if self._ema_decode_tps <= 0.0 else (0.7 * self._ema_decode_tps + 0.3 * decode_tps)
                )
            self._last_prefill_tps = prefill_tps

        sentinel = CLOVERD_STREAM_STOPPED if stopped else CLOVERD_STREAM_END
        trailer = TELEMETRY_STRUCT.pack(
            len(prompt_ids),
            gen_count,
            float(prefill_ms),
            float(decode_ms),
            float(decode_tps),
            0,
            ram_free_mib,
            tflags,
        )
        conn.sendall(TOK_STRUCT.pack(sentinel) + trailer)

    def _serve_tsock_conn(self, conn: socket.socket) -> None:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while not self._closed:
                raw_hdr = _recv_exact(conn, HDR_STRUCT.size)
                magic, version, opcode, _, req_id, plen = HDR_STRUCT.unpack(raw_hdr)
                if magic != CLOVERD_MAGIC or version != CLOVERD_PROTO_VERSION:
                    msg = b"invalid CLTS magic or protocol version"
                    conn.sendall(_pack_header(OP_ERROR, req_id, len(msg), CLOVERD_FLAG_ERROR) + msg)
                    break
                if plen > CLOVERD_MAX_PAYLOAD_BYTES:
                    msg = b"payload_len exceeds CLOVERD_MAX_PAYLOAD_BYTES"
                    conn.sendall(_pack_header(OP_ERROR, req_id, len(msg), CLOVERD_FLAG_ERROR) + msg)
                    break
                payload = _recv_exact(conn, plen) if plen > 0 else b""

                if opcode == OP_PING:
                    up_ms = int((time.perf_counter() - self._start_t) * 1000.0)
                    pong = PONG_STRUCT.pack(1, 0, up_ms)
                    conn.sendall(_pack_header(OP_PING, req_id, len(pong)) + pong)
                elif opcode == OP_PREFILL_GEN:
                    if len(payload) < GEN_REQ_STRUCT.size:
                        msg = b"short OP_PREFILL_GEN header"
                        conn.sendall(_pack_header(OP_ERROR, req_id, len(msg), CLOVERD_FLAG_ERROR) + msg)
                        break
                    n_p, max_new, eos_id, temp, _top_p, seed = GEN_REQ_STRUCT.unpack_from(payload, 0)
                    need = GEN_REQ_STRUCT.size + n_p * 4
                    if n_p == 0 or len(payload) != need:
                        msg = b"OP_PREFILL_GEN token buffer size mismatch"
                        conn.sendall(_pack_header(OP_ERROR, req_id, len(msg), CLOVERD_FLAG_ERROR) + msg)
                        break
                    pids = struct.unpack_from(f"<{n_p}i", payload, GEN_REQ_STRUCT.size)
                    self._run_stream(conn, OP_PREFILL_GEN, req_id, pids, {}, max_new, eos_id, temp, seed)
                elif opcode == OP_EMBED_SOFT:
                    if len(payload) < SOFT_REQ_STRUCT.size:
                        msg = b"short OP_EMBED_SOFT header"
                        conn.sendall(_pack_header(OP_ERROR, req_id, len(msg), CLOVERD_FLAG_ERROR) + msg)
                        break
                    n_t, edim, max_new, eos_id, temp, _top_p = SOFT_REQ_STRUCT.unpack_from(payload, 0)
                    ids_b = n_t * 4
                    mask_b = (n_t + 3) & ~3
                    if n_t == 0 or edim == 0 or len(payload) < SOFT_REQ_STRUCT.size + ids_b + mask_b:
                        msg = b"invalid OP_EMBED_SOFT dimensions"
                        conn.sendall(_pack_header(OP_ERROR, req_id, len(msg), CLOVERD_FLAG_ERROR) + msg)
                        break
                    pids = struct.unpack_from(f"<{n_t}i", payload, SOFT_REQ_STRUCT.size)
                    mask_off = SOFT_REQ_STRUCT.size + ids_b
                    is_soft = payload[mask_off : mask_off + n_t]
                    n_soft = sum(1 for b in is_soft if b)
                    soft_off = mask_off + mask_b
                    if len(payload) != soft_off + n_soft * edim * 4:
                        msg = b"OP_EMBED_SOFT soft tensor byte length mismatch"
                        conn.sendall(_pack_header(OP_ERROR, req_id, len(msg), CLOVERD_FLAG_ERROR) + msg)
                        break
                    soft_words: dict[int, int] = {}
                    s_cur = 0
                    for idx, flag in enumerate(is_soft):
                        if flag:
                            (w0,) = U32_STRUCT.unpack_from(payload, soft_off + s_cur * edim * 4)
                            soft_words[idx] = w0
                            s_cur += 1
                    self._run_stream(conn, OP_EMBED_SOFT, req_id, pids, soft_words, max_new, eos_id, temp, 0)
                elif opcode == OP_BODY_TELEMETRY:
                    ram_free_mib, ram_tot_mib = _host_ram_free_mib()
                    with self._stats_mu:
                        act = self._active_requests
                        dtps = self._last_decode_tps
                        ptps = self._last_prefill_tps
                        tdec = self._total_decode_tok & 0xFFFFFFFF
                    bt = BODY_TELEM_STRUCT.pack(
                        0, 0, ram_free_mib, ram_tot_mib, 32, act, 0, 0, float(dtps), float(ptps), 1.0, tdec
                    )
                    conn.sendall(_pack_header(OP_BODY_TELEMETRY, req_id, len(bt)) + bt)
                elif opcode == OP_STOP:
                    stopped_n = 0
                    if self._active_req_id != 0 and (req_id == 0 or req_id == self._active_req_id):
                        self._stop_flag = True
                        stopped_n = 1
                    conn.sendall(_pack_header(OP_STOP, req_id, 4) + U32_STRUCT.pack(stopped_n))
                else:
                    msg = b"unknown CLTS opcode"
                    conn.sendall(_pack_header(OP_ERROR, req_id, len(msg), CLOVERD_FLAG_ERROR) + msg)
                    break
        except (ConnectionError, OSError):
            pass
        finally:
            with self._stats_mu:
                self._client_socks.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _serve_http_conn(self, conn: socket.socket) -> None:
        try:
            buf = b""
            while len(buf) < 4096:
                chunk = conn.recv(4096 - len(buf))
                if not chunk:
                    break
                buf += chunk
                if b"\r\n\r\n" in buf or b"\n\n" in buf:
                    break
            first_line = buf.splitlines()[0].decode("utf-8", errors="replace") if buf else ""
            parts = first_line.split()
            method = parts[0] if len(parts) >= 1 else ""
            path = parts[1].split("?", 1)[0] if len(parts) >= 2 else ""

            ram_free_mib, ram_tot_mib = _host_ram_free_mib()
            uptime_s = round(time.perf_counter() - self._start_t, 3)
            with self._stats_mu:
                act = self._active_requests
                treq = self._total_requests
                tpf = self._total_prefill_tok
                tdec = self._total_decode_tok
                dtps = round(self._last_decode_tps, 2)
                etps = round(self._ema_decode_tps, 2)
                ptps = round(self._last_prefill_tps, 2)

            status_code = 200
            status_text = "OK"
            if method not in ("GET", "HEAD"):
                status_code, status_text = 405, "Method Not Allowed"
                payload_obj: dict[str, Any] = {"error": "method_not_allowed"}
            elif path == "/health":
                payload_obj = {
                    "status": "ok",
                    "daemon": "cloverd",
                    "protocol": "CLTS/1",
                    "engine_mode": "mock",
                    "engine_ready": True,
                    "gpu_resident": False,
                    "model_id": self.model_id,
                    "tsock_port": self.bound_tsock_port,
                    "http_port": self.bound_http_port,
                    "active_requests": act,
                    "pinned_ring": {
                        "bytes": CLOVERD_PINNED_RING_BYTES,
                        "mode": "aligned_fallback",
                        "cuda_mapped": False,
                    },
                    "uptime_s": uptime_s,
                }
            elif path == "/metrics":
                payload_obj = {
                    "decode_tok_s": dtps,
                    "ema_decode_tok_s": etps,
                    "prefill_tok_s": ptps,
                    "active_requests": act,
                    "total_requests": treq,
                    "total_prefill_tok": tpf,
                    "total_decode_tok": tdec,
                    "pinned_ring": {
                        "bytes": CLOVERD_PINNED_RING_BYTES,
                        "token_capacity": CLOVERD_RING_TOKEN_CAP,
                        "mode": "aligned_fallback",
                        "mode_code": 0,
                        "cuda_mapped": False,
                    },
                    "vram_used_mib": 0,
                    "vram_total_mib": 0,
                    "ram_free_mib": ram_free_mib,
                    "ram_total_mib": ram_tot_mib,
                    "rss_mib": 32,
                    "cpu_load_pct": 1.0,
                    "uptime_s": uptime_s,
                }
            elif path == "/v1/models":
                payload_obj = {
                    "object": "list",
                    "data": [
                        {
                            "id": self.model_id,
                            "object": "model",
                            "owned_by": "cloverd",
                            "vocab_size": CLOVERD_VOCAB_QWEN4,
                            "transport": f"tsock://{self.host}:{self.bound_tsock_port}",
                        }
                    ],
                }
            else:
                status_code, status_text = 404, "Not Found"
                payload_obj = {"error": "not_found"}

            body = json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")
            hdr = (
                f"HTTP/1.1 {status_code} {status_text}\r\n"
                "Content-Type: application/json; charset=utf-8\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Cache-Control: no-store\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            conn.sendall(hdr + (b"" if method == "HEAD" else body))
        except OSError:
            pass
        finally:
            with self._stats_mu:
                self._client_socks.discard(conn)
            try:
                conn.close()
            except OSError:
                pass
