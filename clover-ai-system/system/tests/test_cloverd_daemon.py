"""Comprehensive `pytest -W error` suite for Track A (`src/cloverd/`).

Verifies:
  1. C11 / PTX / AVX-unpack header contracts (`cloverd.h`, `cloverd_ring.h`, `cloverd_avx_unpack.h`,
     `cloverd_ptx_kernels.cu`, `cloverd.c`, `Makefile`, `build_cloverd.sh`).
  2. Live compilation & execution of `cloverd --mock-engine` whenever `gcc` is installed, PLUS
     full binary `CLTS` v1 wire-protocol loopback verification on all platforms (including Windows
     without `gcc`):
       - `OP_PING` RTT & engine readiness
       - `OP_PREFILL_GEN` live `4 B/tok` (`int32`) streaming + EOS early stop + deterministic replay
       - `32-byte` structured telemetry trailer (`prefill_tok`, `decode_tok`, `prefill_ms`,
         `decode_ms`, `decode_tok_s`, `vram_used_mib`, `ram_free_mib`)
       - `OP_EMBED_SOFT` mixed discrete token IDs + continuous FP32 soft embeddings
       - `OP_BODY_TELEMETRY` live node telemetry snapshot
       - `OP_STOP` mid-stream lock-free cancellation
       - Malformed `CLTS` magic/payload rejection (`OP_ERROR`)
       - HTTP `/health`, `/metrics`, and `/v1/models` endpoints
       - `src/tools/clover_token_socket.py` bridge compatibility
"""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cloverd.cloverd_client import (  # noqa: E402
    BODY_TELEM_STRUCT,
    CLOVERD_FLAG_ERROR,
    CLOVERD_MAGIC,
    CLOVERD_PINNED_RING_BYTES,
    CLOVERD_PROTO_VERSION,
    GEN_REQ_STRUCT,
    HDR_STRUCT,
    OP_ERROR,
    OP_PING,
    PONG_STRUCT,
    SOFT_REQ_STRUCT,
    TELEMETRY_STRUCT,
    TOK_STRUCT,
    CloverdClient,
    CloverdError,
    CloverdReferenceServer,
    parse_tsock_Endpoint,
)
from src.tools import clover_token_socket as cts_bridge  # noqa: E402

CLOVERD_DIR = ROOT / "src" / "cloverd"


def _find_working_gcc() -> str | None:
    """Return path to a working `gcc` compiler if present on PATH."""
    gcc = shutil.which("gcc")
    if not gcc:
        return None
    try:
        proc = subprocess.run(
            [gcc, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5.0,
            check=False,
        )
        return gcc if proc.returncode == 0 else None
    except OSError:
        return None


@contextlib.contextmanager
def _running_daemon(mock_step_us: int = 0) -> Iterator[tuple[str, int, int, str]]:
    """Yield `(host, tsock_port, http_port, backend_kind)` using compiled C `cloverd` if `gcc` is present,
    falling back cleanly to `CloverdReferenceServer` on Windows hosts without `gcc`."""
    gcc = _find_working_gcc()
    if gcc is not None:
        build_dir = CLOVERD_DIR / ".build_pytest"
        build_dir.mkdir(parents=True, exist_ok=True)
        exe_name = "cloverd_test.exe" if os.name == "nt" else "cloverd_test"
        exe_path = build_dir / exe_name
        port_file = build_dir / f"ports_{os.getpid()}_{threading.get_ident()}.txt"
        if port_file.exists():
            port_file.unlink()

        cmd = [gcc, "-std=c11", "-O2", "-Wall", "-Wextra", str(CLOVERD_DIR / "cloverd.c"), "-o", str(exe_path)]
        if os.name == "nt":
            cmd.append("-lws2_32")
        else:
            cmd.extend(["-pthread", "-ldl", "-lm"])
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30.0)

        proc = subprocess.Popen(
            [
                str(exe_path),
                "--host",
                "127.0.0.1",
                "--tsock-port",
                "0",
                "--http-port",
                "0",
                "--mock-engine",
                "--mock-step-us",
                str(mock_step_us),
                "--port-file",
                str(port_file),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 5.0
            ports_txt = ""
            while time.monotonic() < deadline:
                if port_file.exists():
                    ports_txt = port_file.read_text(encoding="utf-8").strip()
                    if len(ports_txt.split()) == 2:
                        break
                time.sleep(0.02)
            assert len(ports_txt.split()) == 2, "cloverd binary failed to publish bound ports"
            tsock_p, http_p = (int(x) for x in ports_txt.split())
            yield ("127.0.0.1", tsock_p, http_p, "c_binary")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
            for p in (port_file, exe_path):
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()
            with contextlib.suppress(OSError):
                build_dir.rmdir()
    else:
        with CloverdReferenceServer(
            host="127.0.0.1", tsock_port=0, http_port=0, mock_step_us=mock_step_us
        ) as srv:
            yield ("127.0.0.1", srv.bound_tsock_port, srv.bound_http_port, "python_ref")


def test_c_headers_ptx_avx_and_build_scripts_contracts() -> None:
    """Verify exact C ABI struct sizes, 64 KiB pinned ring constants, inline PTX ops, and AVX2 LUT unpack."""
    for rel in (
        "cloverd.h",
        "cloverd_ring.h",
        "cloverd_avx_unpack.h",
        "cloverd_ptx_kernels.cu",
        "cloverd.c",
        "Makefile",
        "build_cloverd.sh",
        "cloverd_client.py",
    ):
        assert (CLOVERD_DIR / rel).is_file(), f"Missing required Track A file: {rel}"

    hdr_text = (CLOVERD_DIR / "cloverd.h").read_text(encoding="utf-8")
    ring_text = (CLOVERD_DIR / "cloverd_ring.h").read_text(encoding="utf-8")
    ptx_text = (CLOVERD_DIR / "cloverd_ptx_kernels.cu").read_text(encoding="utf-8")
    avx_text = (CLOVERD_DIR / "cloverd_avx_unpack.h").read_text(encoding="utf-8")

    # Verify C11 _Static_assert byte sizes match Python struct codecs byte-for-byte
    static_sizes = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"_Static_assert\(sizeof\((\w+)\)\s*==\s*(\d+)", hdr_text)
    }
    assert static_sizes == {
        "cloverd_hdr_t": HDR_STRUCT.size,
        "cloverd_pong_t": PONG_STRUCT.size,
        "cloverd_gen_req_t": GEN_REQ_STRUCT.size,
        "cloverd_soft_req_t": SOFT_REQ_STRUCT.size,
        "cloverd_telemetry_t": TELEMETRY_STRUCT.size,
        "cloverd_body_telemetry_t": BODY_TELEM_STRUCT.size,
    }

    for sym in (
        "OP_PING",
        "OP_PREFILL_GEN",
        "OP_EMBED_SOFT",
        "OP_BODY_TELEMETRY",
        "OP_STOP",
        "prefill_tok",
        "decode_tok",
        "prefill_ms",
        "decode_ms",
        "decode_tok_s",
        "vram_used_mib",
        "ram_free_mib",
    ):
        assert sym in hdr_text, f"Missing symbol {sym} in cloverd.h"

    assert "#define CLOVERD_PINNED_RING_BYTES 65536u" in ring_text
    assert "cudaHostAllocMapped" in ring_text
    assert "posix_memalign" in ring_text
    assert "_aligned_malloc" in ring_text

    # Verify required inline PTX & zero-copy GPU sampling invariants (never D2H-copying 248,320 logits!)
    assert "cp.async.cg.shared.global" in ptx_text
    assert "ldmatrix.sync.aligned" in ptx_text
    assert "__shfl_xor_sync" in ptx_text
    assert "__threadfence_system()" in ptx_text
    assert "cudaHostAllocMapped" in ptx_text
    assert "cudaMemcpyDeviceToHost" not in ptx_text

    # Verify CPU AVX2 / AVX-512 nibble LUT unpack + FMA + scalar fallback
    assert "_mm256_shuffle_epi8" in avx_text
    assert "_mm256_fmadd_ps" in avx_text
    assert "_mm512_shuffle_epi8" in avx_text
    assert "cloverd_hg4_dot128_scalar" in avx_text

    # Verify LF line endings in Linux build scripts so Vast.ai bash/make run cleanly
    sh_raw = (CLOVERD_DIR / "build_cloverd.sh").read_bytes()
    mk_raw = (CLOVERD_DIR / "Makefile").read_bytes()
    assert b"\r\n" not in sh_raw, "build_cloverd.sh must use LF line endings"
    assert b"\r\n" not in mk_raw, "Makefile must use LF line endings"


def test_ping_prefill_gen_4byte_streaming_and_health() -> None:
    """Verify OP_PING, OP_PREFILL_GEN 4B/tok binary streaming, telemetry trailer, /health, /metrics, /v1/models."""
    with _running_daemon(mock_step_us=0) as (host, tsock_port, http_port, _kind):
        endpoint = f"tsock://{host}:{tsock_port}"
        assert parse_tsock_Endpoint(endpoint) == (host, tsock_port)

        with cts_bridge.connect_cloverd(endpoint, http_port=http_port) as cli:
            pong = cli.ping()
            assert pong.engine_ready is True
            assert pong.uptime_ms >= 0
            assert pong.rtt_ms >= 0.0

            # Stream 12 tokens and verify incremental token-by-token arrival + exact 4B/tok framing
            prompt = [151644, 872, 198, 9906, 1917, 151645]
            streamed: list[int] = []
            stream = cli.stream_tokens(prompt_ids=prompt, max_new_tokens=12, temperature=0.0)
            try:
                for tok_id in stream:
                    assert 0 <= tok_id < 248320
                    streamed.append(tok_id)
            finally:
                stream.close()

            assert len(streamed) == 12
            telem = stream.telemetry
            assert telem is not None
            assert telem.prefill_tok == len(prompt)
            assert telem.decode_tok == 12
            assert telem.prefill_ms > 0.0
            assert telem.decode_ms > 0.0
            assert telem.decode_tok_s > 0.0
            assert telem.vram_used_mib >= 0
            assert telem.ram_free_mib > 0
            assert telem.stopped is False
            assert telem.token_frame_bytes_each == 4
            # Exact wire byte count: 16B header + 12 * 4B tokens + 4B sentinel + 32B telemetry trailer = 100 bytes!
            assert telem.wire_rx_bytes == (16 + 12 * 4 + 4 + 32)

            # Verify deterministic greedy replay on persistent socket reuse + EOS early termination
            replay_tokens, replay_telem = cli.generate(prompt_ids=prompt, max_new_tokens=12, temperature=0.0)
            assert replay_tokens == streamed
            assert replay_telem.decode_tok == 12

            eos_stop_tok = streamed[4]
            early_tokens, early_telem = cli.generate(
                prompt_ids=prompt, max_new_tokens=12, eos_token_id=eos_stop_tok, temperature=0.0
            )
            assert early_tokens == streamed[:5]
            assert early_telem.decode_tok == 5

            # Verify OP_BODY_TELEMETRY over binary socket
            body_t = cli.body_telemetry()
            assert body_t.decode_tok_s > 0.0
            assert body_t.ram_free_mib > 0
            assert body_t.total_decode_tok >= 29

            # Verify HTTP /health, /metrics, and /v1/models
            health = cli.health()
            assert health["status"] == "ok"
            assert health["daemon"] == "cloverd"
            assert health["protocol"] == "CLTS/1"
            assert health["engine_ready"] is True
            assert health["pinned_ring"]["bytes"] == CLOVERD_PINNED_RING_BYTES

            metrics = cli.metrics()
            assert metrics["decode_tok_s"] > 0.0
            assert metrics["total_decode_tok"] >= 29
            assert metrics["pinned_ring"]["bytes"] == CLOVERD_PINNED_RING_BYTES

            models = cli.models()
            assert models["object"] == "list"
            assert models["data"][0]["id"] == "qwen4-35b-a3b-hg4"


def test_embed_soft_stop_cancellation_and_protocol_errors() -> None:
    """Verify OP_EMBED_SOFT continuous vectors, mid-stream OP_STOP cancellation, and bad-header rejection."""
    with _running_daemon(mock_step_us=4000) as (host, tsock_port, http_port, _kind):
        with CloverdClient((host, tsock_port), http_port=http_port) as cli:
            # 1. Mixed discrete + soft embeddings: changing soft vector values must alter generated tokens
            soft_vec_a = [0.25] * 64
            soft_vec_b = [-0.75] * 64
            toks_a, tel_a = cli.embed_soft(
                token_ids=[101, 0, 102],
                is_soft=[0, 1, 0],
                soft_embeds=[soft_vec_a],
                embed_dim=64,
                max_new_tokens=4,
            )
            toks_b, tel_b = cli.embed_soft(
                token_ids=[101, 0, 102],
                is_soft=[0, 1, 0],
                soft_embeds=[soft_vec_b],
                embed_dim=64,
                max_new_tokens=4,
            )
            assert len(toks_a) == 4 and tel_a.prefill_tok == 3
            assert len(toks_b) == 4 and tel_b.prefill_tok == 3
            assert toks_a != toks_b

            # 2. Mid-stream OP_STOP cancellation from a second concurrent client connection
            received_before_stop: list[int] = []

            def _cancel_after_first_tokens() -> None:
                with CloverdClient((host, tsock_port), http_port=http_port) as stopper:
                    deadline = time.monotonic() + 3.0
                    while len(received_before_stop) < 3 and time.monotonic() < deadline:
                        time.sleep(0.005)
                    stopper.stop(target_req_id=9991)

            stopper_thread = threading.Thread(target=_cancel_after_first_tokens, daemon=True)
            stopper_thread.start()
            stream = cli.stream_tokens(prompt_ids=[1, 2, 3, 4], max_new_tokens=200, req_id=9991)
            try:
                for tok in stream:
                    received_before_stop.append(tok)
            finally:
                stream.close()
                stopper_thread.join(timeout=2.0)

            assert 3 <= len(received_before_stop) < 200
            assert stream.telemetry is not None
            assert stream.telemetry.stopped is True
            assert stream.telemetry.decode_tok == len(received_before_stop)

        # 3. Malformed magic header returns clean OP_ERROR frame without crashing daemon
        with socket.create_connection((host, tsock_port), timeout=5.0) as bad_sock:
            bad_hdr = HDR_STRUCT.pack(b"BAD!", CLOVERD_PROTO_VERSION, OP_PING, 0, 77, 0)
            bad_sock.sendall(bad_hdr)
            raw_reply = bad_sock.recv(HDR_STRUCT.size)
            magic, ver, op, flags, rid, plen = HDR_STRUCT.unpack(raw_reply)
            err_msg = bad_sock.recv(plen) if plen > 0 else b""
            assert magic == CLOVERD_MAGIC and ver == CLOVERD_PROTO_VERSION
            assert op == OP_ERROR and bool(flags & CLOVERD_FLAG_ERROR)
            assert rid == 77
            assert b"magic" in err_msg

        # Daemon remains completely healthy after rejecting malformed peer
        with CloverdClient((host, tsock_port), http_port=http_port) as cli2:
            assert cli2.ping().engine_ready is True
            with pytest.raises(CloverdError):
                # Unknown opcode triggers CloverdError cleanly via client check
                s = cli2._ensure_sock()
                s.sendall(struct.pack("<4sBBHII", CLOVERD_MAGIC, CLOVERD_PROTO_VERSION, 0xFE, 0, 88, 0))
                cli2._read_reply_checked(s, 0xFE, 88)


def test_concurrent_clients_seeded_sampling_and_tools_bridge() -> None:
    """Verify multi-thread concurrency, seeded sampling, prefill-only OP_EMBED_SOFT, HTTP 404, and tools bridge."""
    assert hasattr(cts_bridge, "TokenSocketServer")
    assert hasattr(cts_bridge, "StepHardwareMeter")
    assert cts_bridge.TSOCK_MAGIC == 0xC107

    with _running_daemon(mock_step_us=0) as (host, tsock_port, http_port, _kind):
        with CloverdClient((host, tsock_port), http_port=http_port) as cli:
            # Prefill-only OP_EMBED_SOFT (max_new_tokens=0) returns 0 tokens + valid trailer
            z_toks, z_tel = cli.embed_soft(
                token_ids=[10, 20],
                is_soft=[1, 0],
                soft_embeds=[[0.5] * 32],
                embed_dim=32,
                max_new_tokens=0,
            )
            assert z_toks == []
            assert z_tel.prefill_tok == 2
            assert z_tel.decode_tok == 0
            assert z_tel.wire_rx_bytes == (16 + 0 + 4 + 32)

            # Seeded temperature sampling produces distinct deterministic streams per seed
            s1, _ = cli.generate([11, 22, 33], max_new_tokens=6, temperature=0.8, top_p=0.9, seed=1001)
            s2, _ = cli.generate([11, 22, 33], max_new_tokens=6, temperature=0.8, top_p=0.9, seed=2002)
            s1_rep, _ = cli.generate([11, 22, 33], max_new_tokens=6, temperature=0.8, top_p=0.9, seed=1001)
            assert s1 == s1_rep
            assert s1 != s2

            # HTTP 404 on unknown endpoint
            st404, body404 = cli._http_get_json("/nonexistent")
            assert st404 == 404
            assert body404["error"] == "not_found"

        # 4 concurrent client workers mixing OP_PING, OP_PREFILL_GEN, and /health
        errors: list[BaseException] = []

        def _worker(worker_idx: int) -> None:
            try:
                with CloverdClient((host, tsock_port), http_port=http_port) as wcli:
                    assert wcli.ping().engine_ready is True
                    toks, tel = wcli.generate([500 + worker_idx, 600], max_new_tokens=5)
                    assert len(toks) == 5 and tel.decode_tok == 5
                    assert wcli.health()["status"] == "ok"
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        workers = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=5.0)
        assert errors == []

