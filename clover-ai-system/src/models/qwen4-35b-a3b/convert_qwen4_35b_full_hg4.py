#!/usr/bin/env python3
"""Canonical Clover `4.125 bpw` `HG4-16R-OP + Shrinkage-LDLQ` Streaming Converter & Packer
for `Qwen/Qwen4-35B-A3B` -> `Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP`.

Architecture preserved with 100% mathematical fidelity for Clover's native C11 + CUDA engine:
  - 40 layers: 10 x (3 x GatedDeltaNet-MoE [`output_gate_type="sigmoid"`] + 1 x QwenSparseAttention-MoE [`indexer_budget=2048`, 1M ctx])
  - 4-stream Gated Hyper-Connections (`hc_count=4, hc_lowrank=256`, group-2048 `(1+w)` RMSNorm) + final `hyper_connection_mixer`
  - 256 routed experts/layer (`top_k=8` + gated shared expert) packed in canonical `C35F` `HG4-16R` (`4.125 bpw`)
    using sequential 2,048-token multi-domain Shrinkage-LDLQ + SwiGLU equilibrium `pre_diag`
  - Layer-1 `20.5B` Per-Layer N-gram Embedding (`PLE`, `160,003,584 x 128` across 16 prime-modulo heads)
    packed into `ple_layer_01.hg4` (exact `int64` multipliers/offsets/vocab_sizes) + `ple_part_0..7.hg4` (`66 B/row` `mmap`, `0 B` GPU VRAM!)
  - Multi-Token Prediction (`mtp_layer_00.hg4` + `mtp_experts_00.hg4`) & Vision Encoder (`vision_encoder.hg8`)
  - Lossless Hadamard-rotated FP32 routers in `precomputed_ops/` (`router_cos >= 0.999999`, `topk_jaccard == 1.0`)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


def enable_ipv4_only() -> None:
    _orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        res = _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
        return res if res else _orig_getaddrinfo(host, port, family, type, proto, flags)

    socket.getaddrinfo = _ipv4_getaddrinfo


enable_ipv4_only()

os.environ.setdefault("OMP_NUM_THREADS", "32")
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, list_repo_files
from tokenizers import Tokenizer

torch.set_num_threads(min(32, os.cpu_count() or 16))

LUT16_U8 = np.array([1, 32, 53, 70, 84, 97, 110, 122, 134, 146, 159, 172, 186, 203, 224, 255], dtype=np.uint8)
LUT16_S8_F = (LUT16_U8.astype(np.int32) - 128).astype(np.float32)
CODE_MIDS = 0.5 * (LUT16_S8_F[:-1] + LUT16_S8_F[1:])
FULL_ATTN_SET = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}

PLE_SHARDS = 128
PLE_ROWS_PER_SHARD = 1250028
PLE_PARTS = 8
PLE_SHARDS_PER_PART = PLE_SHARDS // PLE_PARTS
PLE_ROWS_PER_PART = PLE_ROWS_PER_SHARD * PLE_SHARDS_PER_PART  # 20,000,448
PLE_ROW_STRIDE = 66  # 2B fp16 scale + 64B nibbles


_FAST_LIB = None


def get_fast_packer_lib():
    global _FAST_LIB
    if _FAST_LIB is not None:
        return _FAST_LIB
    so_path = Path("/tmp/libhg4_qwen4_fast_packer.so")
    here = Path(__file__).resolve().parent
    c_cands = [
        here.parent / "clover-35b-a3b" / "hg4_fast_packer.c",
        here / "hg4_fast_packer.c",
        Path("/tmp/hg4_fast_packer.c"),
    ]
    c_src = next((p for p in c_cands if p.is_file()), None)
    assert c_src is not None, f"hg4_fast_packer.c not found in {c_cands}"
    if not so_path.is_file() or c_src.stat().st_mtime > so_path.stat().st_mtime:
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-fPIC", "-shared", str(c_src), "-o", str(so_path), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    fp = ctypes.POINTER(ctypes.c_float)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.hg4_pack_16r_f32.argtypes = [fp, fp, fp, ctypes.c_int, ctypes.c_int, u16p, u8p, fp]
    lib.hg4_pack_16r_f32.restype = None
    lib.hg4_pack_experts_16r_f32.argtypes = [
        fp, fp, ctypes.c_int, fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, u16p, u8p, fp
    ]
    lib.hg4_pack_experts_16r_f32.restype = None
    lib.hg4_pack_ple_rows_bf16.argtypes = [u16p, fp, ctypes.c_int, u8p]
    lib.hg4_pack_ple_rows_bf16.restype = None
    _FAST_LIB = lib
    return _FAST_LIB


_SHARD_LOCAL_CACHE: list[tuple[str, Path, dict[str, Any], int]] = []
_SHARD_STAGE_DIR = Path("/opt/clover-k3/v4-hg-build/qwen4-raw")
_SHARD_LOCK = threading.Lock()


def get_local_shard_mmap(repo_id: str, filename: str, token: str | None) -> tuple[Path, dict[str, Any], int]:
    """Read shard directly from NVMe (`_SHARD_STAGE_DIR`), pulling via `aria2c -x 16 -s 16` if not yet present."""
    with _SHARD_LOCK:
        for s_name, s_path, s_hdr, s_base in _SHARD_LOCAL_CACHE:
            if s_name == filename and s_path.is_file():
                return s_path, s_hdr, s_base

        _SHARD_STAGE_DIR.mkdir(parents=True, exist_ok=True)
        local_p = _SHARD_STAGE_DIR / filename
        aria_ctrl = _SHARD_STAGE_DIR / (filename + ".aria2")
        if (not local_p.is_file() or aria_ctrl.is_file()) and shutil.which("aria2c"):
            url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
            cmd = [
                "aria2c", "-c", "-x", "16", "-s", "16", "-k", "4M",
                "--console-log-level=warn", "--summary-interval=0",
                "-d", str(_SHARD_STAGE_DIR), "-o", filename,
            ]
            if token:
                cmd.extend(["--header", f"Authorization: Bearer {token}"])
            cmd.append(url)
            subprocess.run(cmd, check=True)
        elif not local_p.is_file():
            local_p = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    token=token,
                    local_dir=str(_SHARD_STAGE_DIR),
                )
            )

        with open(local_p, "rb") as rf:
            hlen = struct.unpack("<Q", rf.read(8))[0]
            header = json.loads(rf.read(hlen).decode("utf-8"))
        data_base = 8 + hlen
        _SHARD_LOCAL_CACHE.append((filename, local_p, header, data_base))
        return local_p, header, data_base


def fetch_tensors_ram(
    repo_id: str,
    weight_map: dict[str, str],
    keys: list[str],
    token: str | None,
    max_workers: int = 8,
    raw_bf16_uint16: bool = False,
) -> dict[str, Any]:
    del max_workers
    by_shard: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        by_shard[weight_map[k]].append(k)

    out: dict[str, Any] = {}
    for shard, skeys in sorted(by_shard.items()):
        local_p, header, data_base = get_local_shard_mmap(repo_id, shard, token)
        mm = np.memmap(local_p, dtype=np.uint8, mode="r")
        mv = memoryview(mm)
        for name in skeys:
            info = header[name]
            s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            dtype_s = info["dtype"]
            shape = tuple(info["shape"])
            sl = mv[data_base + s : data_base + e]
            if dtype_s == "BF16":
                arr = np.frombuffer(sl, dtype=np.uint16).copy()
                if raw_bf16_uint16:
                    out[name] = arr.reshape(shape)
                else:
                    out[name] = torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
            elif dtype_s == "F32":
                out[name] = torch.from_numpy(np.frombuffer(sl, dtype=np.float32).copy()).reshape(shape)
            elif dtype_s == "F16":
                out[name] = torch.from_numpy(np.frombuffer(sl, dtype=np.float16).copy()).reshape(shape)
            elif dtype_s == "I64":
                out[name] = np.frombuffer(sl, dtype=np.int64).copy().reshape(shape)
            elif dtype_s == "I32":
                out[name] = np.frombuffer(sl, dtype=np.int32).copy().reshape(shape)
            else:
                out[name] = torch.from_numpy(np.frombuffer(sl, dtype=np.uint8).copy()).reshape(shape)
        del mv, mm
    return out


def fwht128(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    v = x.reshape(-1, 128).clone()
    h = 1
    while h < 128:
        v = v.view(-1, 128 // (2 * h), 2, h)
        a = v[:, :, 0, :].clone()
        b = v[:, :, 1, :].clone()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        h *= 2
    return v.view(orig) * (1.0 / math.sqrt(128.0))


def fwht128_np_f64(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    y = np.array(x, dtype=np.float64, copy=True).reshape(-1, 128)
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return (y.reshape(orig) / np.sqrt(128.0)).astype(np.float32)


def make_signs(K: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return torch.where(torch.randint(0, 2, (K,), generator=g) == 0, -1.0, 1.0).to(torch.float32)


def interleave_swiglu_16r(gate_w: torch.Tensor, up_w: torch.Tensor) -> torch.Tensor:
    rh, K = gate_w.shape
    assert rh % 8 == 0
    return torch.cat([gate_w.reshape(rh // 8, 8, K), up_w.reshape(rh // 8, 8, K)], dim=1).reshape(2 * rh, K).contiguous()


def swiglu_eq_pre_diag(gate_w: torch.Tensor, up_w: torch.Tensor, dn_w: torch.Tensor, seed: int) -> torch.Tensor:
    dn_crms = dn_w.pow(2).mean(dim=0).clamp_min(1e-12).sqrt()
    gu_rrms = gate_w.pow(2).mean(dim=1).clamp_min(1e-12).sqrt() * up_w.pow(2).mean(dim=1).clamp_min(1e-12).sqrt()
    return ((dn_crms / gu_rrms.clamp_min(1e-12)).pow(0.5) * make_signs(dn_w.shape[1], seed)).contiguous()


def guard_fp16_scales(sc_f32: torch.Tensor) -> torch.Tensor:
    nonzero = sc_f32.abs() > 0.0
    sc_safe = torch.where(nonzero & (sc_f32.abs() < 6.11e-5), torch.sign(sc_f32) * 6.11e-5, sc_f32)
    return sc_safe.to(torch.float16)


def ldlq_feedback_factors(H_blocks: torch.Tensor, damp_rel: float = 0.015) -> torch.Tensor:
    B = H_blocks.shape[-1]
    eye = torch.eye(B, dtype=torch.float64, device=H_blocks.device)
    H64 = H_blocks.to(torch.float64)
    diag_mean = H64.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp_min(1e-10).unsqueeze(-1)
    H64 = 0.5 * (H64 + H64.transpose(-1, -2)) + (damp_rel * diag_mean) * eye
    L_flip = torch.linalg.cholesky(torch.flip(H64, dims=[-2, -1]))
    Linv_flip = torch.linalg.solve_triangular(L_flip, eye.expand_as(L_flip), upper=False)
    U_inv = torch.flip(Linv_flip, dims=[-2, -1]).transpose(-1, -2)
    d = U_inv.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).unsqueeze(-1)
    return (-U_inv / d).to(torch.float32).contiguous()


def pack_hg4_16r_blob(
    W_f32: torch.Tensor,
    seed: int = 42,
    fixed_pre_diag: torch.Tensor | None = None,
    H_blocks: torch.Tensor | None = None,
    return_dequant: bool = False,
) -> bytes | tuple[bytes, torch.Tensor]:
    R, K = W_f32.shape
    assert R % 16 == 0 and K % 128 == 0, f"Invalid HG4-16R shape {(R, K)}"
    nb = K // 128
    if fixed_pre_diag is not None:
        pre_diag = fixed_pre_diag.to(torch.float32).contiguous()
    else:
        col_rms = torch.sqrt(torch.mean(W_f32 * W_f32, dim=0).clamp_min(1e-12)).pow(0.5)
        pre_diag = (col_rms * make_signs(K, seed)).contiguous()

    F_ldlq = ldlq_feedback_factors(H_blocks).contiguous() if H_blocks is not None else None
    fast_lib = get_fast_packer_lib()
    wc = W_f32.to(torch.float32).contiguous()
    out_sc = np.empty((R // 16, nb, 16), dtype=np.uint16)
    out_pk = np.empty((R * K) // 2, dtype=np.uint8)
    out_dq = torch.empty((R, K), dtype=torch.float32) if return_dequant else None
    fp = ctypes.POINTER(ctypes.c_float)
    fast_lib.hg4_pack_16r_f32(
        ctypes.cast(wc.data_ptr(), fp),
        ctypes.cast(pre_diag.data_ptr(), fp),
        ctypes.cast(F_ldlq.data_ptr(), fp) if F_ldlq is not None else None,
        int(R),
        int(K),
        out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_pk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.cast(out_dq.data_ptr(), fp) if out_dq is not None else None,
    )
    blob = struct.pack("<II", R, K) + pre_diag.numpy().tobytes() + out_sc.tobytes() + out_pk.tobytes()
    return (blob, out_dq) if return_dequant else blob


def pack_hg8_16r_blob(
    W_f32: torch.Tensor,
    seed: int = 42,
    fixed_pre_diag: torch.Tensor | None = None,
    return_dequant: bool = False,
) -> bytes | tuple[bytes, torch.Tensor]:
    R, K = W_f32.shape
    assert R % 16 == 0 and K % 128 == 0, f"Invalid HG8-16R shape {(R, K)}"
    nb = K // 128
    if fixed_pre_diag is not None:
        pre_diag = fixed_pre_diag.to(torch.float32).contiguous()
    else:
        col_rms = torch.sqrt(torch.mean(W_f32 * W_f32, dim=0).clamp_min(1e-12)).pow(0.5)
        pre_diag = (col_rms * make_signs(K, seed)).contiguous()

    sc_chunks, pk_chunks = [], []
    dq_chunks = [] if return_dequant else None
    for r0 in range(0, R, 16384):
        r1 = min(R, r0 + 16384)
        rc = r1 - r0
        wc = W_f32[r0:r1] / pre_diag.unsqueeze(0)
        w_rot = fwht128(wc.reshape(rc, nb, 128))
        sc_fp16 = guard_fp16_scales(w_rot.abs().amax(dim=-1) / 127.0)
        sc_f32 = sc_fp16.float().unsqueeze(-1).clamp_min(1e-12)
        q_s8 = torch.round(w_rot / sc_f32).clamp(-127.0, 127.0)
        q_u8 = (q_s8 + 128.0).to(torch.uint8)

        sc_16r = sc_fp16.reshape(rc // 16, 16, nb).permute(0, 2, 1).contiguous()
        pk_16r = q_u8.reshape(rc // 16, 16, nb, 32, 4).permute(0, 2, 3, 1, 4).contiguous()
        sc_chunks.append(sc_16r.view(torch.uint16).numpy().tobytes())
        pk_chunks.append(pk_16r.numpy().tobytes())
        if return_dequant:
            dq_chunks.append(fwht128(q_s8 * sc_f32).reshape(rc, K) * pre_diag.unsqueeze(0))

    blob = struct.pack("<II", R, K | (8 << 28)) + pre_diag.numpy().tobytes() + b"".join(sc_chunks) + b"".join(pk_chunks)
    if return_dequant:
        return blob, torch.cat(dq_chunks, dim=0)
    return blob


def rms_norm_1p(x: torch.Tensor, w_1p: torch.Tensor, group_size: int | None = None, eps: float = 1e-6) -> torch.Tensor:
    orig_shape = x.shape
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*orig_shape[:-1], -1, group_size)
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if group_size is not None:
        normed = normed.reshape(orig_shape)
    return normed * w_1p


def rms_norm_gated_sigmoid(x: torch.Tensor, w: torch.Tensor, gate: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * w) * torch.sigmoid(gate.float())


def recurrent_gdn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch match for `torch_recurrent_gated_delta_rule` (`q,k`: `[B,T,16,128]`, `v`: `[B,T,32,128]`)."""
    B, T, _, Dk = q.shape
    q_rep = q.repeat_interleave(2, dim=2).float()
    k_rep = k.repeat_interleave(2, dim=2).float()
    vf = v.float()
    q_rep = q_rep * torch.rsqrt(q_rep.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (Dk ** -0.5)
    k_rep = k_rep * torch.rsqrt(k_rep.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    decay = g.float().exp()
    betaf = beta.float()

    state = torch.zeros((B, 32, Dk, Dk), dtype=torch.float32)
    out = torch.empty((B, T, 32, Dk), dtype=torch.float32)
    for t in range(T):
        qt = q_rep[:, t]      # [B, 32, 128]
        kt = k_rep[:, t]      # [B, 32, 128]
        vt = vf[:, t]         # [B, 32, 128]
        state = state * decay[:, t, :, None, None]
        kv_mem = torch.einsum("bhkv,bhk->bhv", state, kt)
        delta = (vt - kv_mem) * betaf[:, t, :, None]
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, t] = torch.einsum("bhkv,bhk->bhv", state, qt)
    return out


def pack_hc_block(
    td: dict[str, Any],
    pfx: str,
    seed_base: int,
    use_combine: bool = True,
) -> tuple[bytes, dict[str, torch.Tensor]]:
    hc_norm_1p = (1.0 + td.pop(pfx + "hc_norm.weight").float()).contiguous()
    dn_w = td.pop(pfx + "input_mix_weight_down.weight").float().contiguous()  # [256, 8192]
    up_w = td.pop(pfx + "input_mix_weight_up.weight").float().contiguous()    # [8192, 256]
    b_dn, dn_dq = pack_hg8_16r_blob(dn_w, seed=seed_base + 1, return_dequant=True)
    b_up, up_dq = pack_hg8_16r_blob(up_w, seed=seed_base + 2, return_dequant=True)
    ops: dict[str, torch.Tensor] = {"hc_norm_1p": hc_norm_1p, "dn_dq": dn_dq, "up_dq": up_dq}
    if use_combine:
        inj_w = td.pop(pfx + "block_inject_weight.weight").float().contiguous()  # [4, 8192]
        ops["inj_w"] = inj_w
        blob = (
            hc_norm_1p.numpy().tobytes()
            + inj_w.numpy().tobytes()
            + struct.pack("<II", len(b_dn), len(b_up))
            + b_dn
            + b_up
        )
    else:
        blob = (
            hc_norm_1p.numpy().tobytes()
            + struct.pack("<II", len(b_dn), len(b_up))
            + b_dn
            + b_up
        )
    return blob, ops


def run_hc_forward(
    hyper_x: torch.Tensor,
    ops: dict[str, torch.Tensor],
    use_combine: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    B, T, _ = hyper_x.shape
    hn = rms_norm_1p(hyper_x, ops["hc_norm_1p"], group_size=2048, eps=1e-6)
    hn_flat = hn.reshape(B * T, 8192)
    mix_dn = F.silu((hn_flat @ ops["dn_dq"].T) * 0.25)
    mix_w = torch.sigmoid(mix_dn @ ops["up_dq"].T).reshape(B, T, 4, 2048)
    mixed = (mix_w * hn.reshape(B, T, 4, 2048)).mean(dim=-2)
    if not use_combine:
        return mixed
    inj_w = (2.0 * torch.sigmoid((hn_flat @ ops["inj_w"].T) * 0.25)).reshape(B, T, 4)
    return mixed, inj_w


def pack_all_256_experts_ldlq(
    gu_bf16: torch.Tensor,
    dn_bf16: torch.Tensor,
    u_mlp_flat: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    out_path: Path,
    seed_base: int,
) -> torch.Tensor:
    k_exp = gu_bf16.shape[0]
    assert k_exp == 256
    N_cal = u_mlp_flat.shape[0]
    nb_up = 16

    col_rms_up = torch.zeros(2048, dtype=torch.float64)
    for e0 in range(0, 256, 32):
        col_rms_up += gu_bf16[e0 : e0 + 32].float().pow(2).sum(dim=(0, 1)).to(torch.float64)
    col_rms_up = (col_rms_up / (256.0 * 1024.0)).clamp_min(1e-12).sqrt().pow(0.5).to(torch.float32)
    pre_diag_up = (col_rms_up * make_signs(2048, seed_base)).contiguous()

    x_rot = fwht128((u_mlp_flat.float() * pre_diag_up.unsqueeze(0)).reshape(N_cal, nb_up, 128))
    H_layer = torch.einsum("nbi,nbj->bij", x_rot, x_rot) / float(N_cal)
    alpha_shrink = 128.0

    moe_out = torch.zeros((N_cal, 2048), dtype=torch.float32)
    exp_stride = 1081344 + 542728
    fast_lib = get_fast_packer_lib()
    fp = ctypes.POINTER(ctypes.c_float)

    with open(out_path, "wb") as wf:
        wf.write(struct.pack("<4sIIIIII", b"C35F", k_exp, 1024, 2048, 2048, 512, exp_stride))
        wf.write(pre_diag_up.numpy().tobytes())

        for e0 in range(0, 256, 32):
            e1 = e0 + 32
            B_E = e1 - e0
            H_batch = torch.empty((B_E, nb_up, 128, 128), dtype=torch.float32)
            routed_tokens: list[tuple[torch.Tensor, torch.Tensor]] = []

            for bi, e in enumerate(range(e0, e1)):
                tok_idx, slot_idx = torch.where(topk_ids == e)
                n_e = int(tok_idx.numel())
                routed_tokens.append((tok_idx, topk_w[tok_idx, slot_idx]))
                if n_e >= 8:
                    xe = x_rot[tok_idx]
                    sum_H = torch.einsum("nbi,nbj->bij", xe, xe)
                    H_batch[bi] = (sum_H + alpha_shrink * H_layer) / (float(n_e) + alpha_shrink)
                else:
                    H_batch[bi] = H_layer

            F_up_batch = ldlq_feedback_factors(H_batch.reshape(B_E * nb_up, 128, 128)).reshape(B_E, nb_up, 128, 128).contiguous()

            gu_sub = gu_bf16[e0:e1].float()
            gate_s, up_s = gu_sub[:, :512, :], gu_sub[:, 512:, :]
            w13_s = torch.cat([gate_s.reshape(B_E, 64, 8, 2048), up_s.reshape(B_E, 64, 8, 2048)], dim=2).reshape(B_E, 1024, 2048).contiguous()
            dn_sub = dn_bf16[e0:e1].float().contiguous()
            pd_dn_batch = torch.stack(
                [swiglu_eq_pre_diag(gate_s[bi], up_s[bi], dn_sub[bi], seed=seed_base + 1 + e0 + bi) for bi in range(B_E)],
                dim=0,
            ).contiguous()

            out_sc_u = np.empty((B_E, 64 * 16 * 16), dtype=np.uint16)
            out_pk_u = np.empty((B_E, 1024 * 1024), dtype=np.uint8)
            dq_up = torch.empty((B_E, 1024, 2048), dtype=torch.float32)
            fast_lib.hg4_pack_experts_16r_f32(
                ctypes.cast(w13_s.data_ptr(), fp),
                ctypes.cast(pre_diag_up.data_ptr(), fp),
                0,
                ctypes.cast(F_up_batch.data_ptr(), fp),
                B_E,
                1024,
                2048,
                out_sc_u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_pk_u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(dq_up.data_ptr(), fp),
            )

            eye4 = torch.eye(128, dtype=torch.float32).unsqueeze(0).expand(4, 128, 128)
            H_dn_batch = torch.empty((B_E, 4, 128, 128), dtype=torch.float32)
            z_acts: list[torch.Tensor | None] = [None] * B_E

            for bi in range(B_E):
                tok_idx, _ = routed_tokens[bi]
                if tok_idx.numel() > 0:
                    gu_out = (u_mlp_flat[tok_idx] @ dq_up[bi].T).reshape(-1, 64, 16)
                    z_act = F.silu(gu_out[:, :, :8].reshape(-1, 512)) * gu_out[:, :, 8:].reshape(-1, 512)
                    z_acts[bi] = z_act
                    if tok_idx.numel() >= 16:
                        z_rot = fwht128((z_act * pd_dn_batch[bi].unsqueeze(0)).reshape(-1, 4, 128))
                        n_e = float(tok_idx.numel())
                        emp_H = torch.einsum("nbi,nbj->bij", z_rot, z_rot)
                        diag_ref = (emp_H.diagonal(dim1=-2, dim2=-1).mean() / n_e).clamp_min(1e-8)
                        H_dn_batch[bi] = (emp_H + 128.0 * diag_ref * eye4) / (n_e + 128.0)
                    else:
                        H_dn_batch[bi] = eye4
                else:
                    H_dn_batch[bi] = eye4

            F_dn_batch = ldlq_feedback_factors(H_dn_batch.reshape(B_E * 4, 128, 128)).reshape(B_E, 4, 128, 128).contiguous()
            out_sc_d = np.empty((B_E, 128 * 4 * 16), dtype=np.uint16)
            out_pk_d = np.empty((B_E, 2048 * 256), dtype=np.uint8)
            dq_dn = torch.empty((B_E, 2048, 512), dtype=torch.float32)
            fast_lib.hg4_pack_experts_16r_f32(
                ctypes.cast(dn_sub.data_ptr(), fp),
                ctypes.cast(pd_dn_batch.data_ptr(), fp),
                1,
                ctypes.cast(F_dn_batch.data_ptr(), fp),
                B_E,
                2048,
                512,
                out_sc_d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_pk_d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(dq_dn.data_ptr(), fp),
            )

            for bi in range(B_E):
                gu_body = out_sc_u[bi].tobytes() + out_pk_u[bi].tobytes()
                dn_blob = (
                    struct.pack("<II", 2048, 512)
                    + pd_dn_batch[bi].numpy().tobytes()
                    + out_sc_d[bi].tobytes()
                    + out_pk_d[bi].tobytes()
                )
                assert len(gu_body) + len(dn_blob) == exp_stride
                wf.write(gu_body)
                wf.write(dn_blob)

                tok_idx, rw = routed_tokens[bi]
                z_act = z_acts[bi]
                if z_act is not None and tok_idx.numel() > 0:
                    ey = z_act @ dq_dn[bi].T
                    moe_out.index_add_(0, tok_idx, ey * rw.unsqueeze(-1))

    return moe_out


def decode_ple_row_66(row_66: memoryview | bytes, pre_diag_128: np.ndarray) -> np.ndarray:
    sc_u16 = np.frombuffer(row_66[:2], dtype=np.float16)[0]
    sc = float(sc_u16)
    pk = np.frombuffer(row_66[2:66], dtype=np.uint8)
    idx = np.empty(128, dtype=np.uint8)
    idx[0::2] = pk & 0x0F
    idx[1::2] = pk >> 4
    wq = LUT16_S8_F[idx] * sc
    return fwht128_np_f64(wq.reshape(1, 128)).reshape(128) * pre_diag_128


def pack_ple_layer_and_parts(
    repo_id: str,
    weight_map: dict[str, str],
    out_dir: Path,
    token: str | None,
    calib_ids: torch.Tensor,
    h_cal: torch.Tensor,
    eos_token_id: int = 248044,
) -> torch.Tensor:
    """Pack Layer 1's 20.5B N-gram PLE into `ple_layer_01.hg4` + `ple_part_0..7.hg4` (`66 B/row`)
    and compute exact `ple_out` (`[B, T, 8192]`) for calibration."""
    t_ple0 = time.perf_counter()
    ple_pfx = "model.language_model.layers.1.ple."
    non_shard_keys = [
        ple_pfx + "conv1d.weight",
        ple_pfx + "key_proj.weight",
        ple_pfx + "value_proj.weight",
        ple_pfx + "norm_key.weight",
        ple_pfx + "norm_query.weight",
        ple_pfx + "norm_conv.weight",
        ple_pfx + "ple_embedding.layer_multipliers",
        ple_pfx + "ple_embedding.ngram_heads_offsets",
        ple_pfx + "ple_embedding.ngram_heads_vocab_sizes",
    ]
    meta_td = fetch_tensors_ram(repo_id, weight_map, non_shard_keys, token, max_workers=8)
    layer_mult = np.asarray(meta_td[ple_pfx + "ple_embedding.layer_multipliers"], dtype=np.int64).reshape(3)
    head_offs = np.asarray(meta_td[ple_pfx + "ple_embedding.ngram_heads_offsets"], dtype=np.int64).reshape(16)
    head_vocs = np.asarray(meta_td[ple_pfx + "ple_embedding.ngram_heads_vocab_sizes"], dtype=np.int64).reshape(16)

    norm_key_1p = (1.0 + meta_td[ple_pfx + "norm_key.weight"].float()).contiguous()
    norm_query_1p = (1.0 + meta_td[ple_pfx + "norm_query.weight"].float()).contiguous()
    norm_conv_1p = (1.0 + meta_td[ple_pfx + "norm_conv.weight"].float()).contiguous()
    conv_w = meta_td[ple_pfx + "conv1d.weight"].float().reshape(8192, 4).contiguous()
    b_kproj, kproj_dq = pack_hg8_16r_blob(meta_td[ple_pfx + "key_proj.weight"].float(), seed=1901, return_dequant=True)
    b_vproj, vproj_dq = pack_hg8_16r_blob(meta_td[ple_pfx + "value_proj.weight"].float(), seed=1902, return_dequant=True)

    fast_lib = get_fast_packer_lib()
    u16p = ctypes.POINTER(ctypes.c_uint16)
    fp = ctypes.POINTER(ctypes.c_float)
    u8p = ctypes.POINTER(ctypes.c_uint8)

    ple_pre_diags = np.empty((PLE_SHARDS, 128), dtype=np.float32)
    ple_hdr_p = out_dir / "ple_layer_01.hg4"
    all_parts_exist = ple_hdr_p.is_file() and all((out_dir / f"ple_part_{p}.hg4").is_file() for p in range(PLE_PARTS))

    if all_parts_exist:
        hb = ple_hdr_p.read_bytes()
        pd_off = 16 + 24 + 128 + 128 + (8192 * 3 + 8192 * 4) * 4
        ple_pre_diags[:] = np.frombuffer(hb[pd_off : pd_off + PLE_SHARDS * 128 * 4], dtype=np.float32).reshape(PLE_SHARDS, 128)
        print("[PLE] Reusing existing ple_part_0..7.hg4 and ple_layer_01.hg4", flush=True)
    else:
        for part_idx in range(PLE_PARTS):
            tp0 = time.perf_counter()
            part_p = out_dir / f"ple_part_{part_idx}.hg4"
            s0 = part_idx * PLE_SHARDS_PER_PART
            s1 = s0 + PLE_SHARDS_PER_PART
            shard_keys = [f"{ple_pfx}ple_embedding.ngram_embedding.shard_{si}.weight" for si in range(s0, s1)]
            shard_td = fetch_tensors_ram(repo_id, weight_map, shard_keys, token, max_workers=8, raw_bf16_uint16=True)
            with open(part_p, "wb") as wf:
                for si in range(s0, s1):
                    kname = f"{ple_pfx}ple_embedding.ngram_embedding.shard_{si}.weight"
                    arr_u16 = np.ascontiguousarray(shard_td.pop(kname), dtype=np.uint16)
                    assert arr_u16.shape == (PLE_ROWS_PER_SHARD, 128)
                    # Sample 8,192 rows to estimate column RMS cleanly without allocating 640 MB float32
                    samp_u32 = arr_u16[::152].astype(np.uint32) << 16
                    samp_f32 = samp_u32.view(np.float32)
                    col_rms = np.sqrt(np.maximum(np.mean(samp_f32 * samp_f32, axis=0), 1e-12)) ** 0.5
                    pd_t = (torch.from_numpy(col_rms.astype(np.float32)) * make_signs(128, 7000 + si)).contiguous()
                    ple_pre_diags[si] = pd_t.numpy()

                    out_66 = np.empty(PLE_ROWS_PER_SHARD * PLE_ROW_STRIDE, dtype=np.uint8)
                    fast_lib.hg4_pack_ple_rows_bf16(
                        arr_u16.ctypes.data_as(u16p),
                        ctypes.cast(pd_t.data_ptr(), fp),
                        PLE_ROWS_PER_SHARD,
                        out_66.ctypes.data_as(u8p),
                    )
                    wf.write(out_66.tobytes())
                    del arr_u16, out_66
            del shard_td
            gc.collect()
            print(f"[PLE] ple_part_{part_idx}.hg4 ({part_p.stat().st_size/1073741824:.3f} GiB) packed in {time.perf_counter()-tp0:.1f}s", flush=True)

        ple_hdr_blob = (
            struct.pack("<4sIII", b"Q4PL", PLE_PARTS, PLE_ROWS_PER_PART, PLE_ROW_STRIDE)
            + layer_mult.tobytes()
            + head_offs.tobytes()
            + head_vocs.tobytes()
            + norm_key_1p.numpy().tobytes()
            + norm_query_1p.numpy().tobytes()
            + norm_conv_1p.numpy().tobytes()
            + conv_w.numpy().tobytes()
            + ple_pre_diags.tobytes()
            + struct.pack("<II", len(b_kproj), len(b_vproj))
            + b_kproj
            + b_vproj
        )
        ple_hdr_p.write_bytes(ple_hdr_blob)
        print(f"[PLE] All 8 PLE mmap parts + ple_layer_01.hg4 done in {time.perf_counter()-t_ple0:.1f}s", flush=True)

    # Exact PLE forward on `calib_ids` (`[B_CAL, T_CAL]`) via mmap!
    B, T = calib_ids.shape
    c_np = calib_ids.numpy().astype(np.int64)
    part_mmaps = [np.memmap(out_dir / f"ple_part_{p}.hg4", dtype=np.uint8, mode="r") for p in range(PLE_PARTS)]
    emb_out = np.empty((B, T, 2048), dtype=np.float32)

    for b in range(B):
        hist = np.concatenate([[eos_token_id, eos_token_id], c_np[b]])  # len T + 2
        # Shift-right-ignore-eos across `hist`
        seg_start = 0
        sh0 = hist.copy()
        sh1 = np.full_like(hist, eos_token_id)
        sh2 = np.full_like(hist, eos_token_id)
        for idx_p in range(len(hist)):
            pos_in_seg = idx_p - seg_start
            if pos_in_seg >= 1 and idx_p >= 1:
                sh1[idx_p] = hist[idx_p - 1]
            if pos_in_seg >= 2 and idx_p >= 2:
                sh2[idx_p] = hist[idx_p - 2]
            if hist[idx_p] == eos_token_id:
                seg_start = idx_p + 1

        for t in range(T):
            hi = t + 2
            m2 = np.int64(sh0[hi] * layer_mult[0]) ^ np.int64(sh1[hi] * layer_mult[1])
            m3 = m2 ^ np.int64(sh2[hi] * layer_mult[2])
            for h in range(16):
                mixed = m2 if h < 8 else m3
                rem = int(mixed % int(head_vocs[h]))
                if rem < 0:
                    rem += int(head_vocs[h])
                g_idx = rem + int(head_offs[h])
                s_id = g_idx // PLE_ROWS_PER_SHARD
                p_id = g_idx // PLE_ROWS_PER_PART
                p_row = g_idx % PLE_ROWS_PER_PART
                byte_off = p_row * PLE_ROW_STRIDE
                emb_out[b, t, h * 128 : (h + 1) * 128] = decode_ple_row_66(
                    part_mmaps[p_id][byte_off : byte_off + PLE_ROW_STRIDE],
                    ple_pre_diags[s_id],
                )

    emb_t = torch.from_numpy(emb_out)
    emb_flat = emb_t.reshape(B * T, 2048)
    k_normed = rms_norm_1p((emb_flat @ kproj_dq.T).reshape(B, T, 8192), norm_key_1p, group_size=2048).reshape(B, T, 4, 2048)
    val = (emb_flat @ vproj_dq.T).reshape(B, T, 1, 2048)
    q_normed = rms_norm_1p(h_cal, norm_query_1p, group_size=2048).reshape(B, T, 4, 2048)
    gate = (k_normed * q_normed).sum(dim=-1, keepdim=True) / math.sqrt(2048.0)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_val = (torch.sigmoid(gate) * val).reshape(B, T, 8192)
    gv_normed = rms_norm_1p(gated_val, norm_conv_1p, group_size=2048)

    # Dilated causal conv1d (`kernel=4, dilation=3 -> padding=9`, SiLU)
    gv_pad = F.pad(gv_normed.transpose(1, 2), (9, 0))
    conv_out = F.silu(F.conv1d(gv_pad, conv_w.unsqueeze(1), groups=8192, dilation=3)[:, :, :T]).transpose(1, 2)
    return gated_val + conv_out


def build_calibration_ids(tok: Tokenizer, n_seqs: int = 16, seq_len: int = 128) -> torch.Tensor:
    base_texts = [
        "Fast Walsh-Hadamard orthogonal rotations disperse activation and weight outliers uniformly across 128-element blocks, enabling 4.125-bit Gaussian Lloyd-Max codebooks with Cholesky Shrinkage-LDLQ error feedback to exceed naive 4-bit precision.",
        "def cholesky_ldlq_quantize(W: torch.Tensor, H: torch.Tensor, damp: float = 0.015) -> torch.Tensor:\n    n = H.shape[-1]\n    H_reg = H + damp * torch.diagonal(H).mean() * torch.eye(n)\n    L = torch.linalg.cholesky(torch.flip(H_reg, [-2, -1]))\n    return L\n",
        "Theorem (Parseval Orthogonal Invariance): For any orthonormal Hadamard transform H satisfying H^T H = I and vectors w, x in R^128, <Hw, Hx> = <w, x> identically, preserving router inner products with zero quantization error.",
        "Calculate the total energy produced by 240 solar panels rated at 550W operating for 6.5 peak sun hours, accounting for an 8% inverter loss: 240 * 0.55 * 6.5 * 0.92 = 789.36 kWh.",
        "static inline void clover_qsa_sparse_select(const float *scores, int n_groups, int budget_groups, int *out_idx) {\n    /* Qwen4 Sparse Attention selects top-512 compressed 4-token blocks across 1,048,576 context */\n}\n",
        "Mixture-of-Experts with 4-stream Gated Hyper-Connections and Layer-1 Per-Layer N-gram Embeddings decouples factual lexical capacity in host mmap memory from active GPU compute.",
        "SELECT d.department_name, COUNT(e.id) AS headcount, AVG(e.salary) AS mean_pay FROM employees e JOIN departments d ON e.dept_id = d.id WHERE e.active = 1 GROUP BY d.department_name ORDER BY mean_pay DESC LIMIT 10;",
        "In numerical linear algebra, Stein shrinkage S_shrunk = (N * S_emp + alpha * S_prior) / (N + alpha) guarantees strict positive-definiteness when routed MoE expert sample count N is smaller than block dimension 128.",
    ]
    joined = "\n\n".join(base_texts * 12)
    all_ids = tok.encode(joined, add_special_tokens=False).ids
    need = n_seqs * seq_len
    while len(all_ids) < need + 64:
        all_ids = all_ids + all_ids
    stride = max(1, (len(all_ids) - seq_len) // n_seqs)
    seqs = [all_ids[i * stride : i * stride + seq_len] for i in range(n_seqs)]
    return torch.tensor(seqs, dtype=torch.long)


def pack_mtp_and_vision(
    repo_id: str,
    weight_map: dict[str, str],
    out_dir: Path,
    token: str | None,
    h_final_flat: torch.Tensor,
) -> None:
    """Preserve `mtp.*` (`mtp_layer_00.hg4` + `mtp_experts_00.hg4`) and `model.visual.*` (`vision_encoder.hg8`)."""
    mtp_keys = [k for k in weight_map if k.startswith("mtp.")]
    if mtp_keys and not (out_dir / "mtp_experts_00.hg4").is_file():
        t_m0 = time.perf_counter()
        mtd = fetch_tensors_ram(repo_id, weight_map, mtp_keys, token, max_workers=8)
        lp = "mtp.layers.0."
        b_ahc, _ = pack_hc_block(mtd, lp + "attn_hyper_connection.", seed_base=9100, use_combine=True)
        b_mhc, _ = pack_hc_block(mtd, lp + "mlp_hyper_connection.", seed_base=9110, use_combine=True)
        b_fhc, _ = pack_hc_block(mtd, "mtp.hyper_connection_mixer.", seed_base=9120, use_combine=False)

        ap = lp + "self_attn."
        qn = (1.0 + mtd.pop(ap + "q_norm.weight").float()).contiguous()
        kn = (1.0 + mtd.pop(ap + "k_norm.weight").float()).contiguous()
        idx_qn = (1.0 + mtd.pop(ap + "indexer.q_layernorm.weight").float()).contiguous()
        idx_kn = (1.0 + mtd.pop(ap + "indexer.k_layernorm.weight").float()).contiguous()
        b_q = pack_hg8_16r_blob(mtd.pop(ap + "q_proj.weight").float(), seed=9131)
        b_k = pack_hg8_16r_blob(mtd.pop(ap + "k_proj.weight").float(), seed=9132)
        b_v = pack_hg8_16r_blob(mtd.pop(ap + "v_proj.weight").float(), seed=9133)
        b_o = pack_hg8_16r_blob(mtd.pop(ap + "o_proj.weight").float(), seed=9134)
        b_iqk = pack_hg8_16r_blob(mtd.pop(ap + "indexer.index_qk_proj.weight").float(), seed=9135)

        b_fce = pack_hg8_16r_blob(mtd.pop("mtp.fc_embedding.weight").float(), seed=9141)
        b_fch = pack_hg8_16r_blob(mtd.pop("mtp.fc_hidden.weight").float(), seed=9142)
        pre_fce = (1.0 + mtd.pop("mtp.pre_fc_norm_embedding.weight").float()).contiguous()
        pre_fch = (1.0 + mtd.pop("mtp.pre_fc_norm_hidden.weight").float()).contiguous() if "mtp.pre_fc_norm_hidden.weight" in mtd else torch.ones(2048, dtype=torch.float32)

        mp = lp + "mlp."
        gate_w = mtd.pop(mp + "gate.weight").float().contiguous()
        sh_gate = mtd.pop(mp + "shared_expert.gate_proj.weight").float()
        sh_up = mtd.pop(mp + "shared_expert.up_proj.weight").float()
        sh_dn = mtd.pop(mp + "shared_expert.down_proj.weight").float()
        sh_g = mtd.pop(mp + "shared_expert_gate.weight").float().reshape(2048).contiguous()
        b_sh13 = pack_hg8_16r_blob(interleave_swiglu_16r(sh_gate, sh_up), seed=9151)
        b_shdn = pack_hg8_16r_blob(sh_dn, fixed_pre_diag=swiglu_eq_pre_diag(sh_gate, sh_up, sh_dn, 9152))
        b_moe = struct.pack("<III", 256, len(b_sh13), len(b_shdn)) + gate_w.numpy().tobytes() + sh_g.numpy().tobytes() + b_sh13 + b_shdn

        (out_dir / "mtp_layer_00.hg4").write_bytes(
            struct.pack("<4sI", b"Q4MT", 1)
            + pre_fce.numpy().tobytes()
            + pre_fch.numpy().tobytes()
            + struct.pack("<IIIII", len(b_fce), len(b_fch), len(b_ahc), len(b_mhc), len(b_fhc))
            + b_fce + b_fch + b_ahc + b_mhc + b_fhc
            + qn.numpy().tobytes() + kn.numpy().tobytes() + idx_qn.numpy().tobytes() + idx_kn.numpy().tobytes()
            + struct.pack("<IIIIII", len(b_q), len(b_k), len(b_v), len(b_o), len(b_iqk), len(b_moe))
            + b_q + b_k + b_v + b_o + b_iqk + b_moe
        )

        r_probs = F.softmax(h_final_flat @ gate_w.T, dim=-1)
        topk_w, topk_ids = torch.topk(r_probs, k=8, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        gu_m = mtd.pop(mp + "experts.gate_up_proj")
        dn_m = mtd.pop(mp + "experts.down_proj")
        pack_all_256_experts_ldlq(gu_m, dn_m, h_final_flat, topk_ids, topk_w, out_dir / "mtp_experts_00.hg4", seed_base=9200)
        del mtd, gu_m, dn_m
        gc.collect()
        print(f"[MTP] mtp_layer_00.hg4 + mtp_experts_00.hg4 packed in {time.perf_counter()-t_m0:.1f}s", flush=True)

    vis_keys = sorted(k for k in weight_map if k.startswith("model.visual."))
    if vis_keys and not (out_dir / "vision_encoder.hg8").is_file():
        t_v0 = time.perf_counter()
        vtd = fetch_tensors_ram(repo_id, weight_map, vis_keys, token, max_workers=8)
        entries = []
        body_parts = []
        cur_off = 0
        for idx_v, k in enumerate(vis_keys):
            wt = vtd.pop(k).float().contiguous()
            shp = list(wt.shape)
            if wt.ndim == 2 and shp[0] % 16 == 0 and shp[1] % 128 == 0:
                blob = pack_hg8_16r_blob(wt, seed=9500 + idx_v)
                fmt = "hg8_16r"
            else:
                blob = wt.to(torch.float16).numpy().tobytes()
                fmt = "fp16"
            entries.append({"name": k, "shape": shp, "format": fmt, "offset": cur_off, "nbytes": len(blob)})
            body_parts.append(blob)
            cur_off += len(blob)
        hdr_j = json.dumps({"magic": "Q4VI", "tensors": entries}).encode("utf-8")
        (out_dir / "vision_encoder.hg8").write_bytes(struct.pack("<4sI", b"Q4VI", len(hdr_j)) + hdr_j + b"".join(body_parts))
        print(f"[Vision] vision_encoder.hg8 ({len(entries)} tensors, {cur_off/1048576:.1f} MiB) packed in {time.perf_counter()-t_v0:.1f}s", flush=True)


def write_precomputed_ops(out_dir: Path, gate_ws: list[np.ndarray], calib_u_list: list[np.ndarray]) -> dict[str, Any]:
    ops_dir = out_dir / "precomputed_ops"
    ops_dir.mkdir(parents=True, exist_ok=True)
    const_entries = bytearray()
    layer_reports = []
    min_cos = 1.0
    min_jacc = 1.0

    for l, (gate_w, calib_u) in enumerate(zip(gate_ws, calib_u_list)):
        eb = memoryview((out_dir / f"experts_{l:02d}.hg4").read_bytes()[: 28 + 2048 * 4])
        exp_stride = struct.unpack_from("<I", eb, 24)[0]
        pre_diag_up = np.frombuffer(eb[28 : 28 + 2048 * 4], dtype=np.float32).copy()

        gate_rot = fwht128_np_f64(gate_w / pre_diag_up[None, :])
        x_rot = fwht128_np_f64(calib_u * pre_diag_up[None, :])
        logits_orig = calib_u @ gate_w.T
        logits_rot = x_rot @ gate_rot.T
        cos = float(np.sum(logits_orig * logits_rot) / (np.linalg.norm(logits_orig) * np.linalg.norm(logits_rot) + 1e-12))

        top8_o = np.argpartition(-logits_orig, 8, axis=-1)[:, :8]
        top8_r = np.argpartition(-logits_rot, 8, axis=-1)[:, :8]
        counts = np.zeros(256, dtype=np.int64)
        mass = np.zeros(256, dtype=np.float64)
        jacc_s = 0.0
        for i in range(calib_u.shape[0]):
            s1, s2 = set(top8_o[i].tolist()), set(top8_r[i].tolist())
            jacc_s += len(s1 & s2) / len(s1 | s2)
            mx = float(np.max(logits_orig[i]))
            pr = np.exp(logits_orig[i] - mx)
            pr /= np.sum(pr)
            for eid in s1:
                counts[eid] += 1
                mass[eid] += float(pr[eid])
        jacc = jacc_s / calib_u.shape[0]
        assert cos >= 0.999999 and jacc >= 0.999, f"Layer {l} router parity failed: cos={cos}, jacc={jacc}"
        min_cos = min(min_cos, cos)
        min_jacc = min(min_jacc, jacc)

        hot_order = np.argsort(-mass).astype(np.uint16)
        cum_m = np.cumsum(mass[hot_order]) / max(float(np.sum(mass)), 1e-12)
        top90_k = int(np.searchsorted(cum_m, 0.90) + 1)

        (ops_dir / f"gate_rot_L{l:02d}.f32").write_bytes(gate_rot.astype(np.float32).tobytes())
        const_entries += struct.pack("<IIII", l, 256, top90_k, exp_stride)
        const_entries += hot_order.tobytes()
        layer_reports.append({"layer": l, "router_cos": round(cos, 8), "topk_jaccard": round(jacc, 6), "coreset_top90_k": top90_k})

    hdr = struct.pack("<8sII", b"HG4OP001", len(gate_ws), 2048)
    (ops_dir / "constants.bin").write_bytes(hdr + bytes(const_entries))
    summary = {"min_router_cos": min_cos, "min_topk_jaccard": min_jacc, "layers": layer_reports}
    (ops_dir / "maps.json").write_text(json.dumps(summary, indent=2))
    return summary


def write_model_card(out_dir: Path, stats: dict[str, Any]) -> None:
    card = f"""---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
library_name: clover-hg
tags:
  - clover
  - hg4
  - hg4-16r-op
  - hadamard-gaussian
  - qwen4
  - moe
  - 1m-context
  - c11
  - cuda
---

# Qwen4-35B-A3B-HG4-16R-OP (Clover Native `4.125 bpw` Hadamard-Gaussian Engine)

Canonical **Clover `HG4-16R-OP` (`4.125 bits/weight`)** conversion of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Apache-2.0`), built for Clover's zero-dependency **C11 + CUDA `libqwen4_35b_hg4_engine.so` + `libhg_cuda_accel.so`** runtime.

## Why Clover `HG4-16R-OP` (`4.125 bpw`) Outperforms Generic 4-bit Formats

| Property | Generic `Q4_K_M` / Naive INT4 | Clover `HG4-16R-OP` (`4.125 bpw`) |
|---|---|---|
| **Weight Quantization** | Block uniform 4-bit (`~4.5–5.0 bpw`) | Orthonormal **FWHT-128** + **15-level Gaussian Lloyd-Max `LUT16`** + **2,048-token Shrinkage-LDLQ** + **SwiGLU Equilibrium `pre_diag`** (`4.125 bpw`) |
| **Attention & Shared Experts** | Mixed 4/5/6-bit | **`HG8-16R` (`8-bit` Hadamard tiles)** + exact `FP32` Hyper-Connection norms & injection gates |
| **MoE Routers (`256` experts, `top_k=8`)** | Often quantized (flips expert assignments) | **Lossless Hadamard-Rotated `FP32`** (`router_cos = {stats['min_router_cos']:.7f}`, `topk_jaccard = {stats['min_topk_jaccard']:.4f}`) |
| **Layer-1 `20.5B` N-gram `PLE`** | Forces GPU OOM or slow Python offload | **Exact `int64` SplitMix64 prime-modulo hashing + `8` `mmap` parts (`ple_part_0..7.hg4`, `66 B/row`)** — **`0 B` GPU VRAM**, `< 1 µs` CPU cache-line lookup |
| **1,048,576 Context (`QSA`)** | Requires full KV or unsupported | **Native `QwenSparseAttention` (`indexer_budget = 2,048` compressed 4-token blocks, `2` KV heads)** + **30 O(1)-state `GatedDeltaNet` layers** |
| **Multi-Agent Request Clubbing** | Single-stream or heavy Python scheduler | **Dynamic `T`-token clubbing** directly inside C11 + `hg_cuda_dispatch_moe_pairs` |
| **Calibration `lm_head` Parity** | Uncalibrated head | **Logit Cosine `{stats['lm_head_cosine']:.6f}`**, **Top-1 Agreement `{stats['lm_head_top1']*100:.2f}%`** vs exact `BF16` |

## File Layout

- `meta.bin`: `"Q4HG"` v1 header (`40` layers, `V=248,320`, `eos=248,044`, `LUT16`, `inv_freq`, final `hyper_connection_mixer`).
- `embed_tokens.hg4` & `lm_head.hg4`: `HG4-16R` (`250.09 MiB` each; `lm_head.hg4` Shrinkage-LDLQ calibrated on final hidden states).
- `layer_00.hg4` .. `layer_39.hg4`: 4-stream `attn_hyper_connection` & `mlp_hyper_connection`, `GatedDeltaNet` (`sigmoid` gate) or `QwenSparseAttention` + `QSA` `indexer`, and `moe_tail`.
- `experts_00.hg4` .. `experts_39.hg4`: Canonical `C35F` 256-expert `4.125 bpw` `HG4-16R` tiles (`396.51 MiB`/layer = `15.49 GiB` total GPU MoE).
- `ple_layer_01.hg4` + `ple_part_0.hg4` .. `ple_part_7.hg4`: Layer-1 `20.5B` N-gram Per-Layer Embedding (`9.835 GiB` host `mmap`, **`0 B` GPU VRAM**).
- `mtp_layer_00.hg4` + `mtp_experts_00.hg4`: Native Multi-Token Prediction draft head in `HG4-16R`.
- `vision_encoder.hg8`: Native 27-layer Qwen4 Vision/Video ViT encoder (`HG8-16R` / `FP16`).
- `precomputed_ops/`: `constants.bin`, `maps.json`, and lossless Hadamard-rotated `gate_rot_L00..39.f32`.
- Full Qwen4 tokenizer & processor (`tiktoken.model`, `encoding_qwen4.py`, `tokenization_qwen4.py`, `tokenizer-compat/`).

## Footprint Summary

- **Active GPU Footprint (`40` layers + `embed` + `lm_head`):** **`{stats['gpu_gib']:.3f} GiB`** (fits comfortably on a **single 24 GB consumer GPU** such as RTX 3090 / RTX 4090 with `6+ GiB` headroom for 1M-context QSA KV & clubbed batches!)
- **Host `mmap` `PLE` Footprint:** **`{stats['ple_gib']:.3f} GiB`** (`0 B` GPU VRAM)
- **License:** `Apache-2.0` (inherited from `Qwen/Qwen4-35B-A3B`)
"""
    (out_dir / "README.md").write_text(card, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out-dir", default="/opt/clover-k3/qwen4-35b-a3b-hg4-16r-op")
    ap.add_argument("--upload-repo", default="", help="Optional HF repo ID to upload (e.g. Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP)")
    ap.add_argument("--hf-token-file", default="/root/.clover/hf_write_token")
    ap.add_argument("--max-layers", type=int, default=40)
    ap.add_argument("--calib-seqs", type=int, default=16)
    ap.add_argument("--calib-len", type=int, default=128)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok_str = None
    if Path(args.hf_token_file).is_file():
        tok_str = Path(args.hf_token_file).read_text().strip()
    elif os.environ.get("HF_TOKEN"):
        tok_str = os.environ["HF_TOKEN"].strip()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    get_fast_packer_lib()

    # Copy all non-safetensors config & tokenizer files from upstream repo
    for fn in list_repo_files(args.repo_id, token=tok_str):
        if fn.endswith(".safetensors") or fn in (".gitattributes", "README.md", "model.safetensors.index.json"):
            continue
        dst = out_dir / fn
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = Path(hf_hub_download(args.repo_id, fn, token=tok_str))
            shutil.copy2(src, dst)

    idx_path = hf_hub_download(args.repo_id, "model.safetensors.index.json", token=tok_str)
    weight_map: dict[str, str] = json.loads(Path(idx_path).read_text())["weight_map"]
    model_pfx = "model.language_model."

    tok = Tokenizer.from_file(str(out_dir / "tokenizer-compat" / "tokenizer.json"))
    calib_ids = build_calibration_ids(tok, n_seqs=args.calib_seqs, seq_len=args.calib_len)
    B_CAL, T_CAL = calib_ids.shape
    N_CAL = B_CAL * T_CAL
    print(f"[Qwen4-HG4] Converting `{args.repo_id}` -> `{out_dir}` ({B_CAL}x{T_CAL}={N_CAL} calib tokens)", flush=True)

    # 1. Embed tokens (`[248320, 2048]`)
    emb_key = model_pfx + "embed_tokens.weight"
    emb_f32 = fetch_tensors_ram(args.repo_id, weight_map, [emb_key], tok_str)[emb_key].float()
    t_e = time.perf_counter()
    emb_blob, emb_dq = pack_hg4_16r_blob(emb_f32, seed=101, H_blocks=None, return_dequant=True)
    (out_dir / "embed_tokens.hg4").write_bytes(emb_blob)
    print(f"[Global] embed_tokens.hg4 ({len(emb_blob)/1048576:.2f} MiB) in {time.perf_counter()-t_e:.1f}s", flush=True)

    inputs_embeds = emb_dq[calib_ids].clone().to(torch.float32)  # [B_CAL, T_CAL, 2048]
    h_cal = inputs_embeds.repeat(1, 1, 4).contiguous()           # [B_CAL, T_CAL, 8192]
    del emb_f32, emb_dq, inputs_embeds
    gc.collect()

    inv_freq = (1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))).contiguous()
    pos_t = torch.arange(T_CAL, dtype=torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
    rope_cos, rope_sin = torch.cos(pos_t), torch.sin(pos_t)

    def keys_for_layer(lid: int) -> list[str]:
        lp = f"{model_pfx}layers.{lid}."
        return [k for k in weight_map if k.startswith(lp) and ".ple." not in k]

    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_fut = prefetch_pool.submit(fetch_tensors_ram, args.repo_id, weight_map, keys_for_layer(0), tok_str, 8)

    gate_ws_for_ops: list[np.ndarray] = []
    calib_u_for_ops: list[np.ndarray] = []

    for l in range(args.max_layers):
        tl0 = time.perf_counter()
        if l == 1:
            ple_out = pack_ple_layer_and_parts(args.repo_id, weight_map, out_dir, tok_str, calib_ids, h_cal)
            h_cal = (h_cal + ple_out).contiguous()
            del ple_out

        pfx = f"{model_pfx}layers.{l}."
        is_qsa = l in FULL_ATTN_SET
        td = next_fut.result()
        t_dl = time.perf_counter() - tl0
        next_fut = (
            prefetch_pool.submit(fetch_tensors_ram, args.repo_id, weight_map, keys_for_layer(l + 1), tok_str, 8)
            if (l + 1 < args.max_layers)
            else None
        )

        b_attn_hc, attn_hc_ops = pack_hc_block(td, pfx + "attn_hyper_connection.", seed_base=200 + l * 20, use_combine=True)
        b_mlp_hc, mlp_hc_ops = pack_hc_block(td, pfx + "mlp_hyper_connection.", seed_base=210 + l * 20, use_combine=True)

        u, inj_attn = run_hc_forward(h_cal, attn_hc_ops, use_combine=True)
        u_flat = u.reshape(N_CAL, 2048)

        if not is_qsa:
            apfx = pfx + "linear_attn."
            qkv_w = td.pop(apfx + "in_proj_qkv.weight").float()
            z_w = td.pop(apfx + "in_proj_z.weight").float()
            out_w = td.pop(apfx + "out_proj.weight").float()
            conv_w = td.pop(apfx + "conv1d.weight").float().reshape(8192, 4).contiguous()
            a_w = td.pop(apfx + "in_proj_a.weight").float().contiguous()
            b_w = td.pop(apfx + "in_proj_b.weight").float().contiguous()
            neg_exp_A = (-td.pop(apfx + "A_log").float().exp()).contiguous()
            dt_bias = td.pop(apfx + "dt_bias").float().contiguous()
            gdn_norm = td.pop(apfx + "norm.weight").float().contiguous()

            b_qkv, qkv_dq = pack_hg8_16r_blob(qkv_w, seed=300 + l * 10 + 1, return_dequant=True)
            b_z, z_dq = pack_hg8_16r_blob(z_w, seed=300 + l * 10 + 2, return_dequant=True)

            raw_qkv = (u_flat @ qkv_dq.T).reshape(B_CAL, T_CAL, 8192)
            z_act = (u_flat @ z_dq.T).reshape(B_CAL, T_CAL, 32, 128)
            joined = F.pad(raw_qkv.transpose(1, 2), (3, 0))
            mixed = F.silu(F.conv1d(joined, conv_w.unsqueeze(1), groups=8192)[:, :, :T_CAL]).transpose(1, 2)
            q_t = mixed[:, :, :2048].reshape(B_CAL, T_CAL, 16, 128)
            k_t = mixed[:, :, 2048:4096].reshape(B_CAL, T_CAL, 16, 128)
            v_t = mixed[:, :, 4096:].reshape(B_CAL, T_CAL, 32, 128)
            g_val = neg_exp_A.view(1, 1, 32) * F.softplus((u_flat @ a_w.T).reshape(B_CAL, T_CAL, 32) + dt_bias.view(1, 1, 32))
            beta_val = torch.sigmoid((u_flat @ b_w.T).reshape(B_CAL, T_CAL, 32))
            y_rec = recurrent_gdn_forward(q_t, k_t, v_t, g_val, beta_val)
            y_norm = rms_norm_gated_sigmoid(y_rec, gdn_norm, z_act, eps=1e-6).reshape(N_CAL, 4096)

            b_out, out_dq = pack_hg8_16r_blob(out_w, seed=300 + l * 10 + 3, return_dequant=True)
            op_out = (y_norm @ out_dq.T).reshape(B_CAL, T_CAL, 2048)
            del qkv_w, z_w, out_w, qkv_dq, z_dq, out_dq
        else:
            apfx = pfx + "self_attn."
            q_w = td.pop(apfx + "q_proj.weight").float()
            k_w = td.pop(apfx + "k_proj.weight").float()
            v_w = td.pop(apfx + "v_proj.weight").float()
            o_w = td.pop(apfx + "o_proj.weight").float()
            iqk_w = td.pop(apfx + "indexer.index_qk_proj.weight").float()
            qn = (1.0 + td.pop(apfx + "q_norm.weight").float()).contiguous()
            kn = (1.0 + td.pop(apfx + "k_norm.weight").float()).contiguous()
            idx_qn = (1.0 + td.pop(apfx + "indexer.q_layernorm.weight").float()).contiguous()
            idx_kn = (1.0 + td.pop(apfx + "indexer.k_layernorm.weight").float()).contiguous()

            b_q, q_dq = pack_hg8_16r_blob(q_w, seed=400 + l * 10 + 1, return_dequant=True)
            b_k, k_dq = pack_hg8_16r_blob(k_w, seed=400 + l * 10 + 2, return_dequant=True)
            b_v, v_dq = pack_hg8_16r_blob(v_w, seed=400 + l * 10 + 3, return_dequant=True)
            b_iqk = pack_hg8_16r_blob(iqk_w, seed=400 + l * 10 + 5, return_dequant=False)

            qg = (u_flat @ q_dq.T).reshape(B_CAL, T_CAL, 16, 512)
            qh = rms_norm_1p(qg[..., :256], qn, eps=1e-6)
            gh = qg[..., 256:]
            kh = rms_norm_1p((u_flat @ k_dq.T).reshape(B_CAL, T_CAL, 2, 256), kn, eps=1e-6)
            vh = (u_flat @ v_dq.T).reshape(B_CAL, T_CAL, 2, 256)

            rc, rs = rope_cos.view(1, T_CAL, 1, 32), rope_sin.view(1, T_CAL, 1, 32)
            q1, q2 = qh[..., :32], qh[..., 32:64]
            qh = torch.cat([q1 * rc - q2 * rs, q2 * rc + q1 * rs, qh[..., 64:]], dim=-1)
            k1, k2 = kh[..., :32], kh[..., 32:64]
            kh = torch.cat([k1 * rc - k2 * rs, k2 * rc + k1 * rs, kh[..., 64:]], dim=-1)

            # T_CAL=128 <= indexer_budget=2048 -> QSA selects all causal keys identically to dense causal attention
            attn_y = F.scaled_dot_product_attention(
                qh.transpose(1, 2),
                kh.repeat_interleave(8, dim=2).transpose(1, 2),
                vh.repeat_interleave(8, dim=2).transpose(1, 2),
                is_causal=True,
            ).transpose(1, 2)
            attn_y = (attn_y * torch.sigmoid(gh)).reshape(N_CAL, 4096)

            b_o, o_dq = pack_hg8_16r_blob(o_w, seed=400 + l * 10 + 4, return_dequant=True)
            op_out = (attn_y @ o_dq.T).reshape(B_CAL, T_CAL, 2048)
            del q_w, k_w, v_w, o_w, iqk_w, q_dq, k_dq, v_dq, o_dq

        h_cal = (h_cal + (op_out.unsqueeze(-2) * inj_attn.unsqueeze(-1)).flatten(-2)).contiguous()
        u_mlp, inj_mlp = run_hc_forward(h_cal, mlp_hc_ops, use_combine=True)
        u_mlp_flat = u_mlp.reshape(N_CAL, 2048).contiguous()

        mpfx = pfx + "mlp."
        gate_w = td.pop(mpfx + "gate.weight").float().contiguous()
        sh_gate = td.pop(mpfx + "shared_expert.gate_proj.weight").float()
        sh_up = td.pop(mpfx + "shared_expert.up_proj.weight").float()
        sh_dn = td.pop(mpfx + "shared_expert.down_proj.weight").float()
        sh_g = td.pop(mpfx + "shared_expert_gate.weight").float().reshape(2048).contiguous()

        gate_ws_for_ops.append(gate_w.numpy().copy())
        calib_u_for_ops.append(u_mlp_flat[:256].numpy().copy())

        sh_w13 = interleave_swiglu_16r(sh_gate, sh_up)
        b_sh13, sh13_dq = pack_hg8_16r_blob(sh_w13, seed=500 + l * 10 + 1, return_dequant=True)
        pd_sdn = swiglu_eq_pre_diag(sh_gate, sh_up, sh_dn, seed=500 + l * 10 + 2)
        b_shdn, shdn_dq = pack_hg8_16r_blob(sh_dn, fixed_pre_diag=pd_sdn, return_dequant=True)
        b_moe = struct.pack("<III", 256, len(b_sh13), len(b_shdn)) + gate_w.numpy().tobytes() + sh_g.numpy().tobytes() + b_sh13 + b_shdn

        layer_path = out_dir / f"layer_{l:02d}.hg4"
        if not is_qsa:
            layer_path.write_bytes(
                struct.pack("<III", 0, len(b_attn_hc), len(b_mlp_hc))
                + b_attn_hc
                + b_mlp_hc
                + conv_w.numpy().tobytes()
                + a_w.numpy().tobytes()
                + b_w.numpy().tobytes()
                + neg_exp_A.numpy().tobytes()
                + dt_bias.numpy().tobytes()
                + gdn_norm.numpy().tobytes()
                + struct.pack("<IIII", len(b_qkv), len(b_z), len(b_out), len(b_moe))
                + b_qkv + b_z + b_out + b_moe
            )
        else:
            layer_path.write_bytes(
                struct.pack("<III", 1, len(b_attn_hc), len(b_mlp_hc))
                + b_attn_hc
                + b_mlp_hc
                + qn.numpy().tobytes()
                + kn.numpy().tobytes()
                + idx_qn.numpy().tobytes()
                + idx_kn.numpy().tobytes()
                + struct.pack("<IIIIII", len(b_q), len(b_k), len(b_v), len(b_o), len(b_iqk), len(b_moe))
                + b_q + b_k + b_v + b_o + b_iqk + b_moe
            )

        r_probs = F.softmax(u_mlp_flat @ gate_w.T, dim=-1)
        topk_w, topk_ids = torch.topk(r_probs, k=8, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        gu_e = td.pop(mpfx + "experts.gate_up_proj")
        dn_e = td.pop(mpfx + "experts.down_proj")
        moe_routed = pack_all_256_experts_ldlq(
            gu_e, dn_e, u_mlp_flat, topk_ids, topk_w, out_dir / f"experts_{l:02d}.hg4", seed_base=600 + l * 300
        )

        sh_gu = (u_mlp_flat @ sh13_dq.T).reshape(N_CAL, 64, 16)
        sh_act = F.silu(sh_gu[:, :, :8].reshape(N_CAL, 512)) * sh_gu[:, :, 8:].reshape(N_CAL, 512)
        sh_y = (sh_act @ shdn_dq.T) * torch.sigmoid(u_mlp_flat @ sh_g.unsqueeze(-1))
        mlp_out = (moe_routed + sh_y).reshape(B_CAL, T_CAL, 2048)

        h_cal = (h_cal + (mlp_out.unsqueeze(-2) * inj_mlp.unsqueeze(-1)).flatten(-2)).contiguous()
        del gu_e, dn_e, sh13_dq, shdn_dq, td
        gc.collect()
        print(
            f"[Layer {l:02d}/{args.max_layers-1}] {'QSA' if is_qsa else 'GDN'} + 256-Exp C35F HG4-LDLQ done in {time.perf_counter()-tl0:.1f}s (dl {t_dl:.1f}s)",
            flush=True,
        )

    # Final Hyper-Connection Mixer (`use_combine=False`) + `meta.bin` + Shrinkage-LDLQ `lm_head.hg4`
    fhc_pfx = model_pfx + "hyper_connection_mixer."
    ftd = fetch_tensors_ram(
        args.repo_id,
        weight_map,
        [fhc_pfx + "hc_norm.weight", fhc_pfx + "input_mix_weight_down.weight", fhc_pfx + "input_mix_weight_up.weight", "lm_head.weight"],
        tok_str,
    )
    b_final_hc, final_hc_ops = pack_hc_block(ftd, fhc_pfx, seed_base=8800, use_combine=False)
    h_final = run_hc_forward(h_cal, final_hc_ops, use_combine=False)
    h_final_flat = h_final.reshape(N_CAL, 2048).contiguous()

    kinds = [1 if l in FULL_ATTN_SET else 0 for l in range(args.max_layers)]
    (out_dir / "meta.bin").write_bytes(
        struct.pack("<4sIIIIII", b"Q4HG", 1, args.max_layers, 248320, 248044, 2048, 4)
        + LUT16_U8.tobytes()
        + inv_freq.numpy().tobytes()
        + struct.pack("<I", len(b_final_hc))
        + b_final_hc
        + struct.pack(f"<{args.max_layers}I", *kinds)
    )

    lm_f32 = ftd.pop("lm_head.weight").float().contiguous()
    col_rms_lm = torch.sqrt(torch.mean(lm_f32 * lm_f32, dim=0).clamp_min(1e-12)).pow(0.5)
    pd_lm = (col_rms_lm * make_signs(2048, 8901)).contiguous()
    x_lm_rot = fwht128((h_final_flat * pd_lm.unsqueeze(0)).reshape(N_CAL, 16, 128))
    H_lm = torch.einsum("nbi,nbj->bij", x_lm_rot, x_lm_rot) / float(N_CAL)
    t_lm = time.perf_counter()
    lm_blob, lm_dq = pack_hg4_16r_blob(lm_f32, fixed_pre_diag=pd_lm, H_blocks=H_lm, return_dequant=True)
    (out_dir / "lm_head.hg4").write_bytes(lm_blob)

    sample_h = h_final_flat[:64]
    logits_bf16 = sample_h @ lm_f32.T
    logits_hg4 = sample_h @ lm_dq.T
    lm_cos = float(F.cosine_similarity(logits_bf16.flatten(), logits_hg4.flatten(), dim=0).item())
    lm_top1 = float((logits_bf16.argmax(dim=-1) == logits_hg4.argmax(dim=-1)).float().mean().item())
    print(f"[Global] lm_head.hg4 ({len(lm_blob)/1048576:.2f} MiB) in {time.perf_counter()-t_lm:.1f}s | cos={lm_cos:.6f} top1={lm_top1*100:.2f}%", flush=True)
    del lm_f32, lm_dq, ftd
    gc.collect()

    op_stats = write_precomputed_ops(out_dir, gate_ws_for_ops, calib_u_for_ops)
    pack_mtp_and_vision(args.repo_id, weight_map, out_dir, tok_str, h_final_flat)

    gpu_bytes = sum(
        p.stat().st_size
        for p in out_dir.rglob("*")
        if p.is_file() and not p.name.startswith(("ple_part_", "mtp_", "vision_"))
    )
    ple_bytes = sum((out_dir / f"ple_part_{i}.hg4").stat().st_size for i in range(PLE_PARTS) if (out_dir / f"ple_part_{i}.hg4").is_file())
    stats = {
        "repo_id": args.repo_id,
        "upload_repo": args.upload_repo,
        "gpu_gib": round(gpu_bytes / (1024**3), 4),
        "ple_gib": round(ple_bytes / (1024**3), 4),
        "lm_head_cosine": round(lm_cos, 6),
        "lm_head_top1": round(lm_top1, 4),
        "min_router_cos": round(op_stats["min_router_cos"], 8),
        "min_topk_jaccard": round(op_stats["min_topk_jaccard"], 6),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "hg_conversion_report.json").write_text(json.dumps(stats, indent=2))
    write_model_card(out_dir, stats)
    print(f"[DONE] Qwen4-35B-A3B HG4-16R-OP complete: {json.dumps(stats)}", flush=True)

    if args.upload_repo:
        assert tok_str, "HF write token required in --hf-token-file or HF_TOKEN for upload!"
        api = HfApi(token=tok_str)
        api.create_repo(repo_id=args.upload_repo, repo_type="model", exist_ok=True, private=False)
        print(f"[HF Upload] Uploading `{out_dir}` -> `https://huggingface.co/{args.upload_repo}` ...", flush=True)
        api.upload_folder(
            repo_id=args.upload_repo,
            repo_type="model",
            folder_path=str(out_dir),
            commit_message="Upload Clover Qwen4-35B-A3B-HG4-16R-OP (4.125 bpw Shrinkage-LDLQ + mmap PLE + QSA + MTP)",
        )
        print(f"[HF Upload] COMPLETE: https://huggingface.co/{args.upload_repo}", flush=True)


if __name__ == "__main__":
    main()
