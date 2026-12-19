#!/usr/bin/env python3
r"""
Clover 2-Laptop LAN / Wi-Fi Pipeline Runner for Qwen4-35B-A3B-HG4-16R-OP
========================================================================
Splits the 40-layer Qwen4-35B-A3B-HG4 model cleanly across two 16 GB laptops:
  - Laptop A (`--role A`, Layers 0..19):  embed_tokens + Layer-1 PLE + Layers 0..19 (~8.85 GiB active weights)
    -> sends ONLY `16 KB/token` (`4 x 2048` BF16 Hyper-Connection stream) over TCP (`TCP_NODELAY`)
  - Laptop B (`--role B`, Layers 20..39): Layers 20..39 + final_hc + lm_head (~9.10 GiB active weights, 0 B PLE!)
    -> sends back ONLY `4 B/token` (`int32` next token ID) over TCP (`tsock://` discipline)

Usage when both laptops are on the same LAN or Wi-Fi:
  1. On Laptop B (16 GB):
     python run_2laptop_node.py --role B --weights C:\path\to\qwen4-35b --listen 0.0.0.0:9440
  2. On Laptop A (16 GB):
     python run_2laptop_node.py --role A --weights C:\path\to\qwen4-35b --peer <LAPTOP_B_IP>:9440 --prompt "Explain..."
"""
import argparse
import base64
import ctypes
import json
import os
import socket
import struct
import sys
import time
import numpy as np


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if r == 0:
            raise EOFError("Peer closed connection")
        got += r
    return bytes(buf)


def load_engine(dll_path: str):
    if sys.platform == "win32" and os.path.isdir(r"C:\msys64\mingw64\bin"):
        os.add_dll_directory(r"C:\msys64\mingw64\bin")
    lib = ctypes.CDLL(dll_path)
    lib.qwen4_hg4_init_range.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.qwen4_hg4_init_range.restype = ctypes.c_int
    lib.qwen4_hg4_isa_name.restype = ctypes.c_char_p
    lib.qwen4_hg4_set_isa_tier.argtypes = [ctypes.c_int]
    lib.qwen4_hg4_cache_reset.argtypes = []
    lib.qwen4_hg4_step_stage.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)
    ]
    lib.qwen4_hg4_step_stage.restype = ctypes.c_int
    return lib


def run_role_b(args, lib):
    rc = lib.qwen4_hg4_init_range(args.weights.encode("utf-8"), args.split_layer, args.total_layers)
    if rc != 0:
        raise RuntimeError(f"Laptop B init_range({args.split_layer}, {args.total_layers}) failed: rc={rc}")
    if args.isa_tier >= 0:
        lib.qwen4_hg4_set_isa_tier(args.isa_tier)
    host, port = args.listen.split(":")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, int(port)))
    srv.listen(1)
    print(f"[Laptop B] Ready Layers [{args.split_layer}..{args.total_layers}) | ISA={lib.qwen4_hg4_isa_name().decode()} | Listening on {args.listen}", flush=True)

    conn, addr = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print(f"[Laptop B] Connected to Laptop A at {addr}", flush=True)
    try:
        while True:
            hdr = conn.recv(8)
            if not hdr:
                break
            cmd, n_tok = struct.unpack("<ii", hdr)
            if cmd == 0:  # RESET
                lib.qwen4_hg4_cache_reset()
                conn.sendall(struct.pack("<i", 0))
            elif cmd == 1:  # STEP `n_tok` (`n_tok * 16384` bytes BF16 in -> `4` bytes int32 next_tok out!)
                raw = recv_exact(conn, n_tok * 8192 * 2)
                xhc = np.frombuffer(raw, dtype=np.uint16)
                best_tok = ctypes.c_int(0)
                rc = lib.qwen4_hg4_step_stage(
                    None, n_tok,
                    xhc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    None, ctypes.byref(best_tok), None
                )
                if rc < 0:
                    raise RuntimeError(f"step_stage B failed: {rc}")
                conn.sendall(struct.pack("<i", best_tok.value))
            elif cmd == 9:  # SHUTDOWN
                break
    finally:
        conn.close()
        srv.close()


def run_role_a(args, lib):
    rc = lib.qwen4_hg4_init_range(args.weights.encode("utf-8"), 0, args.split_layer)
    if rc != 0:
        raise RuntimeError(f"Laptop A init_range(0, {args.split_layer}) failed: rc={rc}")
    if args.isa_tier >= 0:
        lib.qwen4_hg4_set_isa_tier(args.isa_tier)
    host, port = args.peer.split(":")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    for _ in range(50):
        try:
            sock.connect((host, int(port)))
            break
        except OSError:
            time.sleep(0.1)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print(f"[Laptop A] Ready Layers [0..{args.split_layer}) | ISA={lib.qwen4_hg4_isa_name().decode()} | Connected to {args.peer}", flush=True)

    prompt_ids = [int(x) for x in args.token_ids.split(",")]
    n_p = len(prompt_ids)
    c_ids = (ctypes.c_int * n_p)(*prompt_ids)
    xhc_p = np.zeros(n_p * 8192, dtype=np.uint16)
    xhc_1 = np.zeros(8192, dtype=np.uint16)

    # Reset both stages
    lib.qwen4_hg4_cache_reset()
    sock.sendall(struct.pack("<ii", 0, 0))
    recv_exact(sock, 4)

    # Prefill across Laptop A -> 16KB*n_p wire -> Laptop B
    t_pref0 = time.perf_counter()
    lib.qwen4_hg4_step_stage(c_ids, n_p, None, xhc_p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), None, None)
    sock.sendall(struct.pack("<ii", 1, n_p) + xhc_p.tobytes())
    (best_tok,) = struct.unpack("<i", recv_exact(sock, 4))
    pref_ms = (time.perf_counter() - t_pref0) * 1000.0

    # Decode `max_new` tokens across Laptop A -> 16 KB TCP packet -> Laptop B -> 4 B token ID!
    gen_ids = [best_tok]
    wire_bytes = 0
    t_dec0 = time.perf_counter()
    for _ in range(args.max_new - 1):
        t_in = (ctypes.c_int * 1)(best_tok)
        lib.qwen4_hg4_step_stage(t_in, 1, None, xhc_1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), None, None)
        pkt = struct.pack("<ii", 1, 1) + xhc_1.tobytes()
        sock.sendall(pkt)
        (best_tok,) = struct.unpack("<i", recv_exact(sock, 4))
        wire_bytes += len(pkt) + 4
        gen_ids.append(best_tok)
    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
    steps = max(1, args.max_new - 1)
    print(f"[2-Laptop Pipeline] Prefill {n_p}t={pref_ms:.1f} ms ({n_p/(pref_ms/1000):.2f} tok/s) | "
          f"Decode {steps}t={dec_ms:.1f} ms ({steps/(dec_ms/1000):.2f} tok/s, {dec_ms/steps:.2f} ms/tok) | "
          f"Wire={wire_bytes/steps:.0f} B/tok | Tokens={gen_ids[:8]}", flush=True)
    sock.sendall(struct.pack("<ii", 9, 0))
    sock.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["A", "B"], required=True)
    ap.add_argument("--dll", default=os.path.join(os.path.dirname(__file__), "qwen4_35b_hg4_engine.dll"))
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split-layer", type=int, default=20)
    ap.add_argument("--total-layers", type=int, default=40)
    ap.add_argument("--isa-tier", type=int, default=-1)
    ap.add_argument("--listen", default="0.0.0.0:9440")
    ap.add_argument("--peer", default="127.0.0.1:9440")
    ap.add_argument("--token-ids", default="151644,872,198,785,1196,5646,264,1378,12,33975,16141,315")
    ap.add_argument("--max-new", type=int, default=12)
    args = ap.parse_args()
    os.environ.setdefault("CLOVER_CUDA_GPUS", "cpu")
    os.environ.setdefault("CLOVER_TIER_MODE", "laptop16g")
    os.environ.setdefault("CLOVER_DYN_SCHED", "1")
    lib = load_engine(args.dll)
    if args.role == "B":
        run_role_b(args, lib)
    else:
        run_role_a(args, lib)
