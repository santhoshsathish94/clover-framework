#!/usr/bin/env python3
"""
VibeThinker-3B vs Qwen2.5-Coder-3B Weight & Geometry Tomography (Pure NumPy)
Follows Clover v7.0 Golden Rule (Look Before You Name) + reviewer-audited nulls.

Usage:
  python3 tomography_vt3b.py --mode selftest
  python3 tomography_vt3b.py --mode n1   --vt /root/vibethinker-lab/vt3b --base /root/vibethinker-lab/base3b --out /root/vibethinker-lab/n1.json
  python3 tomography_vt3b.py --mode full --vt /root/vibethinker-lab/vt3b --base /root/vibethinker-lab/base3b --out /root/vibethinker-lab/full.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. BF16 Helpers & Safe Pure-Python Safetensors Reader
# ---------------------------------------------------------------------------

def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Exact BF16 uint16 -> FP32 (cast to uint32 BEFORE shifting!)."""
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16_rne(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsw = (bits >> 16) & 1
    rounding_bias = 0x7FFF + lsw
    # Preserve NaNs? Input matrices are asserted finite.
    return ((bits + rounding_bias) >> 16).astype(np.uint16)


def bf16_ordinal(u16: np.ndarray) -> np.ndarray:
    """Monotonic signed int32 ordinal for finite BF16 values (1 step = 1 ULP)."""
    u = u16.astype(np.int32)
    return np.where((u & 0x8000) != 0, 0x10000 - u, u + 0x8000)


class SafetensorStore:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(idx_path, "r", encoding="utf-8") as f:
            self.index = json.load(f)
        self.weight_map: Dict[str, str] = self.index["weight_map"]
        self._headers: Dict[str, Tuple[int, dict, int]] = {}
        self._mmaps: Dict[str, np.memmap] = {}

        for shard in sorted(set(self.weight_map.values())):
            path = os.path.join(model_dir, shard)
            fsize = os.path.getsize(path)
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                if 8 + hlen > fsize:
                    raise ValueError(f"Corrupt safetensors header in {path}")
                header = json.loads(f.read(hlen).decode("utf-8"))
            self._headers[shard] = (8 + hlen, header, fsize)
            self._mmaps[shard] = np.memmap(path, dtype=np.uint8, mode="r")

    def keys(self) -> List[str]:
        return sorted(self.weight_map.keys())

    def get_meta(self, name: str) -> Tuple[str, List[int], str, int, int]:
        shard = self.weight_map[name]
        data_base, header, fsize = self._headers[shard]
        entry = header[name]
        start, end = entry["data_offsets"]
        dtype = entry["dtype"]
        shape = entry["shape"]
        if dtype == "BF16":
            if (start % 2) != 0 or (end % 2) != 0:
                raise ValueError(f"Unaligned BF16 offset for {name}: {start}..{end}")
            expected = int(np.prod(shape)) * 2
            if end - start != expected:
                raise ValueError(f"Size mismatch for {name}: {end - start} vs {expected}")
        if data_base + end > fsize:
            raise ValueError(f"Offset past EOF for {name}: {data_base + end} > {fsize}")
        return shard, shape, dtype, data_base + start, data_base + end

    def get_bf16_u16(self, name: str) -> np.ndarray:
        shard, shape, dtype, abs_start, abs_end = self.get_meta(name)
        if dtype != "BF16":
            raise ValueError(f"Expected BF16 for {name}, got {dtype}")
        raw = self._mmaps[shard][abs_start:abs_end]
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape)


# ---------------------------------------------------------------------------
# 2. Spectral & Subspace Math (float64 Gram + eigh — exact & fast)
# ---------------------------------------------------------------------------

def gram_eigh_f64(A: np.ndarray, top_k_vecs: int = 64, chunk_rows: int = 16384):
    """
    Exact float64 Gram eigendecomposition on the smaller side of 2D matrix A.
    Returns (s, r_eff, U_top, V_top) where:
      - s: descending singular values (length min(m, n))
      - U_top: [m, k] or None if top_k_vecs == 0
      - V_top: [n, k] or None if top_k_vecs == 0
    """
    m, n = A.shape
    r = min(m, n)
    if m >= n:
        # Form G = A^T A in float64 (chunked to keep peak RAM tiny even on 151936x2048!)
        G = np.zeros((n, n), dtype=np.float64)
        for i in range(0, m, chunk_rows):
            blk = np.asarray(A[i : i + chunk_rows], dtype=np.float64)
            G += blk.T @ blk
        if top_k_vecs <= 0:
            evals = np.linalg.eigvalsh(G)
            evals = np.maximum(evals[::-1], 0.0)
            return np.sqrt(evals), None, None
        evals, evecs = np.linalg.eigh(G)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        s = np.sqrt(evals)
        V = evecs[:, order]
        k = min(top_k_vecs, r)
        V_k = V[:, :k]
        s_k = s[:k]
        s0 = float(s[0]) if r > 0 else 0.0
        U_k = np.zeros((m, k), dtype=np.float64)
        if s0 > 0.0:
            valid = s_k > (1e-6 * s0)
            if np.any(valid):
                Vk_v = V_k[:, valid]
                for i in range(0, m, chunk_rows):
                    blk = np.asarray(A[i : i + chunk_rows], dtype=np.float64)
                    U_k[i : i + chunk_rows, valid] = blk @ Vk_v
                U_k[:, valid] /= s_k[valid][None, :]
        return s, U_k, V_k
    else:
        # Form G = A A^T in float64 (e.g. k_proj / v_proj: 256x256!)
        G = np.zeros((m, m), dtype=np.float64)
        for j in range(0, n, chunk_rows):
            blk = np.asarray(A[:, j : j + chunk_rows], dtype=np.float64)
            G += blk @ blk.T
        if top_k_vecs <= 0:
            evals = np.linalg.eigvalsh(G)
            evals = np.maximum(evals[::-1], 0.0)
            return np.sqrt(evals), None, None
        evals, evecs = np.linalg.eigh(G)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        s = np.sqrt(evals)
        U = evecs[:, order]
        k = min(top_k_vecs, r)
        U_k = U[:, :k]
        s_k = s[:k]
        s0 = float(s[0]) if r > 0 else 0.0
        V_k = np.zeros((n, k), dtype=np.float64)
        if s0 > 0.0:
            valid = s_k > (1e-6 * s0)
            if np.any(valid):
                Uk_v = U_k[:, valid]
                for j in range(0, n, chunk_rows):
                    blk = np.asarray(A[:, j : j + chunk_rows], dtype=np.float64)
                    V_k[j : j + chunk_rows, valid] = blk.T @ Uk_v
                V_k[:, valid] /= s_k[valid][None, :]
        return s, U_k, V_k


def spectrum_metrics(s: np.ndarray) -> dict:
    r = len(s)
    e = s * s
    tot = float(np.sum(e))
    if tot <= 0.0 or r == 0:
        return {
            "r": r, "s1": 0.0, "fro": 0.0, "erank": 0.0, "erank_norm": 0.0,
            "stable_rank": 0.0, "stable_rank_norm": 0.0,
            "rank_50": 0, "rank_50_norm": 0.0, "rank_90": 0, "rank_90_norm": 0.0,
            "rank_99": 0, "rank_99_norm": 0.0,
            "top1_energy": 0.0, "top16_energy": 0.0, "top64_energy": 0.0,
        }
    p = e / tot
    nz = p > 0.0
    H = -float(np.sum(p[nz] * np.log(p[nz])))
    erank = math.exp(H)
    s1 = float(s[0])
    stable = tot / (s1 * s1 + 1e-30)
    cum = np.cumsum(p)
    r50 = int(np.searchsorted(cum, 0.50) + 1)
    r90 = int(np.searchsorted(cum, 0.90) + 1)
    r99 = int(np.searchsorted(cum, 0.99) + 1)
    return {
        "r": r,
        "s1": s1,
        "fro": math.sqrt(tot),
        "erank": erank,
        "erank_norm": erank / r,
        "stable_rank": stable,
        "stable_rank_norm": stable / r,
        "rank_50": r50,
        "rank_50_norm": r50 / r,
        "rank_90": r90,
        "rank_90_norm": r90 / r,
        "rank_99": r99,
        "rank_99_norm": r99 / r,
        "top1_energy": float(p[0]),
        "top16_energy": float(np.sum(p[:16])),
        "top64_energy": float(np.sum(p[:64])),
    }


def subspace_overlap(A_k: np.ndarray, B_k: np.ndarray) -> float:
    """Normalized principal-angle overlap ||A_k^T B_k||_F^2 / k in [0, 1]. Random baseline = k / d."""
    k = A_k.shape[1]
    if k == 0:
        return 0.0
    M = A_k.T @ B_k
    return float(np.sum(M * M)) / k


def outlier_stats(X: np.ndarray) -> dict:
    xf = np.asarray(X, dtype=np.float64).ravel()
    n = xf.size
    mu = float(np.mean(xf))
    c = xf - mu
    var = float(np.mean(c * c))
    sd = math.sqrt(var)
    if sd <= 1e-30:
        return {"mean": mu, "std": sd, "max_abs": 0.0, "max_over_std": 0.0, "excess_kurtosis": 0.0, "top_0p1pct_energy": 0.0}
    m4 = float(np.mean((c / sd) ** 4))
    abs_x = np.abs(xf)
    mx = float(np.max(abs_x))
    e_tot = float(np.sum(xf * xf)) + 1e-30
    k = max(1, int(math.ceil(n * 0.001)))
    thresh = np.partition(abs_x, n - k)[n - k]
    top_e = float(np.sum((abs_x[abs_x >= thresh]) ** 2)) / e_tot
    return {
        "mean": mu,
        "std": sd,
        "max_abs": mx,
        "max_over_std": mx / sd,
        "excess_kurtosis": m4 - 3.0,
        "top_0p1pct_energy": top_e,
    }


def ulp_histogram(u_base: np.ndarray, u_vt: np.ndarray, dw_f32: np.ndarray) -> dict:
    ord_b = bf16_ordinal(u_base)
    ord_v = bf16_ordinal(u_vt)
    step = np.abs(ord_v - ord_b)
    e = np.asarray(dw_f32, dtype=np.float64) ** 2
    tot_e = float(np.sum(e)) + 1e-30
    n = float(step.size)
    return {
        "frac_exact_eq": float(np.sum(step == 0)) / n,
        "frac_ulp_1": float(np.sum(step == 1)) / n,
        "frac_ulp_2": float(np.sum(step == 2)) / n,
        "frac_ulp_3_4": float(np.sum((step >= 3) & (step <= 4))) / n,
        "frac_ulp_ge5": float(np.sum(step >= 5)) / n,
        "energy_ulp_1": float(np.sum(e[step == 1])) / tot_e,
        "energy_ulp_2": float(np.sum(e[step == 2])) / tot_e,
        "energy_ulp_3_4": float(np.sum(e[(step >= 3) & (step <= 4)])) / tot_e,
        "energy_ulp_ge5": float(np.sum(e[step >= 5])) / tot_e,
        "max_ulp": int(np.max(step)),
    }


def analyze_matrix_pair(
    name: str,
    u_base: np.ndarray,
    u_vt: np.ndarray,
    rng: np.random.Generator,
    do_spectral: bool = True,
    do_nulls: bool = True,
    gamma_base: np.ndarray | None = None,
    gamma_vt: np.ndarray | None = None,
) -> dict:
    wb = bf16_u16_to_f32(u_base)
    wv = bf16_u16_to_f32(u_vt)
    if not (np.isfinite(wb).all() and np.isfinite(wv).all()):
        raise ValueError(f"Non-finite values in {name}")

    wb64 = wb.astype(np.float64)
    wv64 = wv.astype(np.float64)
    dw64 = wv64 - wb64
    dw32 = dw64.astype(np.float32)

    fro_b2 = float(np.sum(wb64 * wb64))
    fro_v2 = float(np.sum(wv64 * wv64))
    fro_d2 = float(np.sum(dw64 * dw64))
    dot_bv = float(np.sum(wb64 * wv64))
    fro_b = math.sqrt(fro_b2)
    fro_v = math.sqrt(fro_v2)
    fro_d = math.sqrt(fro_d2)
    cos_bv = dot_bv / (fro_b * fro_v + 1e-30)
    # Accurate 1 - cos via ||unit_v - unit_b||^2 / 2
    one_minus_cos = 0.0
    if fro_b > 0 and fro_v > 0:
        one_minus_cos = 0.5 * float(np.sum((wv64 / fro_v - wb64 / fro_b) ** 2))

    # Global weight-decay projection: W_vt = alpha* W_base + dW_perp
    alpha_star = dot_bv / (fro_b2 + 1e-30)
    dw_perp = wv64 - alpha_star * wb64
    fro_dp = math.sqrt(float(np.sum(dw_perp * dw_perp)))
    orth_err = abs(float(np.sum(dw_perp * wb64))) / (fro_dp * fro_b + 1e-30)

    # Magnitude-mask correlation |dW| vs |W_base|
    ab = np.abs(wb64).ravel()
    ad = np.abs(dw64).ravel()
    if np.std(ab) > 0 and np.std(ad) > 0:
        corr_abs = float(np.corrcoef(ab, ad)[0, 1])
    else:
        corr_abs = 0.0

    rec = {
        "name": name,
        "shape": list(u_base.shape),
        "fro_base": fro_b,
        "fro_vt": fro_v,
        "fro_dw": fro_d,
        "rel_dw": fro_d / (fro_b + 1e-30),
        "alpha_star": alpha_star,
        "scale_minus_1": alpha_star - 1.0,
        "fro_dw_perp": fro_dp,
        "rel_dw_perp": fro_dp / (fro_b + 1e-30),
        "orth_check": orth_err,
        "cos_bv": cos_bv,
        "one_minus_cos": one_minus_cos,
        "max_abs_dw": float(np.max(ad)),
        "corr_abs_dw_wbase": corr_abs,
        "ulp": ulp_histogram(u_base, u_vt, dw32),
        "outliers_base": outlier_stats(wb64),
        "outliers_vt": outlier_stats(wv64),
        "outliers_dw": outlier_stats(dw64),
    }

    # RMSNorm effective weight change Δ(W * gamma[None, :])
    if gamma_base is not None and gamma_vt is not None and wb64.ndim == 2 and wb64.shape[1] == gamma_base.size:
        eb = wb64 * gamma_base[None, :]
        ev = wv64 * gamma_vt[None, :]
        ed = ev - eb
        eb_n = math.sqrt(float(np.sum(eb * eb)))
        ed_n = math.sqrt(float(np.sum(ed * ed)))
        rec["eff_rel_dw_with_rmsnorm"] = ed_n / (eb_n + 1e-30)

    if not do_spectral or wb64.ndim != 2:
        return rec

    m, n = wb64.shape
    sb, Ub, Vb = gram_eigh_f64(wb64, top_k_vecs=64)
    sv, Uv, Vv = gram_eigh_f64(wv64, top_k_vecs=64)
    sd, Ud, Vd = gram_eigh_f64(dw64, top_k_vecs=64)
    sdp, Udp, Vdp = gram_eigh_f64(dw_perp, top_k_vecs=64)

    rec["spec_base"] = spectrum_metrics(sb)
    rec["spec_vt"] = spectrum_metrics(sv)
    rec["spec_dw"] = spectrum_metrics(sd)
    rec["spec_dw_perp"] = spectrum_metrics(sdp)

    # Top-1 alignment + subspace overlap (normalized by Grassmann random baseline k/d)
    rec["align_vt_base"] = {
        "u1_abs_cos": abs(float(np.dot(Uv[:, 0], Ub[:, 0]))),
        "v1_abs_cos": abs(float(np.dot(Vv[:, 0], Vb[:, 0]))),
        "U16": subspace_overlap(Uv[:, :16], Ub[:, :16]),
        "V16": subspace_overlap(Vv[:, :16], Vb[:, :16]),
        "U64": subspace_overlap(Uv[:, :64], Ub[:, :64]),
        "V64": subspace_overlap(Vv[:, :64], Vb[:, :64]),
    }
    rec["align_dwp_base"] = {
        "baseline_U16": 16.0 / m,
        "baseline_V16": 16.0 / n,
        "baseline_U64": 64.0 / m,
        "baseline_V64": 64.0 / n,
        "U16": subspace_overlap(Udp[:, :16], Ub[:, :16]),
        "V16": subspace_overlap(Vdp[:, :16], Vb[:, :16]),
        "U64": subspace_overlap(Udp[:, :64], Ub[:, :64]),
        "V64": subspace_overlap(Vdp[:, :64], Vb[:, :64]),
        "U16_ratio": subspace_overlap(Udp[:, :16], Ub[:, :16]) / (16.0 / m),
        "V16_ratio": subspace_overlap(Vdp[:, :16], Vb[:, :16]) / (16.0 / n),
        "U64_ratio": subspace_overlap(Udp[:, :64], Ub[:, :64]) / (64.0 / m),
        "V64_ratio": subspace_overlap(Vdp[:, :64], Vb[:, :64]) / (64.0 / n),
    }

    # Signed Rayleigh diagonal: u_i_base^T dW_perp v_i_base (separates amplify / suppress / rotate)
    k_ray = min(64, Ub.shape[1], Vb.shape[1])
    proj = dw_perp @ Vb[:, :k_ray]
    ray = np.sum(Ub[:, :k_ray] * proj, axis=0)
    # Normalize by base singular values for fractional amplification/suppression
    ray_rel = ray / (sb[:k_ray] + 1e-30)
    rec["rayleigh_dwp_on_base"] = {
        "top16_mean_rel": float(np.mean(ray_rel[:16])),
        "top16_pos_count": int(np.sum(ray_rel[:16] > 0)),
        "top64_mean_rel": float(np.mean(ray_rel[:64])),
        "top64_pos_count": int(np.sum(ray_rel[:64] > 0)),
        "top16_abs_mean_rel": float(np.mean(np.abs(ray_rel[:16]))),
        "ray_top8_rel": [float(x) for x in ray_rel[:8]],
    }

    if do_nulls:
        # Null 1: Rademacher sign-flip (keeps exact sparsity mask, exact row/col norms, exact |dW_ij|)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=dw_perp.shape)
        s_rad, _, _ = gram_eigh_f64(dw_perp * signs, top_k_vecs=0)
        rec["null_rademacher"] = spectrum_metrics(s_rad)

        # Null 2: Element-shuffled dW_perp
        flat = dw_perp.ravel().copy()
        rng.shuffle(flat)
        s_shuf, _, _ = gram_eigh_f64(flat.reshape(dw_perp.shape), top_k_vecs=0)
        rec["null_shuf"] = spectrum_metrics(s_shuf)

        # Null 3: BF16-quantized matched-noise null: bf16(f32(W_base) + G) - W_base
        # Pick Gaussian std to match target fro_d post-quantization? Use exact entrywise std=fro_d/sqrt(mn)
        sigma = fro_d / math.sqrt(dw_perp.size)
        g = rng.normal(0.0, sigma, size=wb.shape).astype(np.float32)
        u_noisy = f32_to_bf16_u16_rne(wb + g)
        dw_bf16_null = bf16_u16_to_f32(u_noisy).astype(np.float64) - wb64
        s_bf16, _, _ = gram_eigh_f64(dw_bf16_null, top_k_vecs=0)
        rec["null_bf16_gauss"] = spectrum_metrics(s_bf16)
        rec["null_bf16_gauss"]["fro_ratio_to_dw"] = float(math.sqrt(np.sum(dw_bf16_null ** 2)) / (fro_d + 1e-30))

        # Key coherence ratios (<1 means more concentrated/low-rank than null!)
        rec["coherence_vs_rademacher"] = {
            "erank_ratio": rec["spec_dw_perp"]["erank"] / (rec["null_rademacher"]["erank"] + 1e-30),
            "stable_rank_ratio": rec["spec_dw_perp"]["stable_rank"] / (rec["null_rademacher"]["stable_rank"] + 1e-30),
            "top16_ratio": rec["spec_dw_perp"]["top16_energy"] / (rec["null_rademacher"]["top16_energy"] + 1e-30),
            "top64_ratio": rec["spec_dw_perp"]["top64_energy"] / (rec["null_rademacher"]["top64_energy"] + 1e-30),
        }

    return rec


# ---------------------------------------------------------------------------
# 3. Head-Wise, RoPE-Band, SwiGLU Gauge-Invariant Analyses
# ---------------------------------------------------------------------------

def head_and_rope_profile(layer_idx: int, base: SafetensorStore, vt: SafetensorStore) -> dict:
    pfx = f"model.layers.{layer_idx}."
    out = {}
    # Q: 16 heads x 128 = 2048 rows; K/V: 2 heads x 128 = 256 rows; O: 16 heads x 128 = 2048 cols
    for proj, n_heads, axis in [
        ("self_attn.q_proj.weight", 16, 0),
        ("self_attn.k_proj.weight", 2, 0),
        ("self_attn.v_proj.weight", 2, 0),
        ("self_attn.o_proj.weight", 16, 1),
    ]:
        wb = bf16_u16_to_f32(base.get_bf16_u16(pfx + proj)).astype(np.float64)
        wv = bf16_u16_to_f32(vt.get_bf16_u16(pfx + proj)).astype(np.float64)
        dw = wv - wb
        hd = 128
        rels = []
        for h in range(n_heads):
            sl = slice(h * hd, (h + 1) * hd)
            if axis == 0:
                nb = math.sqrt(float(np.sum(wb[sl, :] ** 2)))
                nd = math.sqrt(float(np.sum(dw[sl, :] ** 2)))
            else:
                nb = math.sqrt(float(np.sum(wb[:, sl] ** 2)))
                nd = math.sqrt(float(np.sum(dw[:, sl] ** 2)))
            rels.append(nd / (nb + 1e-30))
        out[proj.split(".")[1] + "_head_rel_dw"] = rels

        # RoPE frequency-band profile for Q/K (pairs (j, j+64) inside each 128-dim head; j=0 highest freq, j=63 lowest freq)
        if proj in ("self_attn.q_proj.weight", "self_attn.k_proj.weight"):
            wb_h = wb.reshape(n_heads, 128, -1)
            dw_h = dw.reshape(n_heads, 128, -1)
            band_rel = []
            for j in range(64):
                pair_b = wb_h[:, [j, j + 64], :]
                pair_d = dw_h[:, [j, j + 64], :]
                nb = math.sqrt(float(np.sum(pair_b * pair_b)))
                nd = math.sqrt(float(np.sum(pair_d * pair_d)))
                band_rel.append(nd / (nb + 1e-30))
            out[proj.split(".")[1] + "_rope_high16_mean"] = float(np.mean(band_rel[:16]))
            out[proj.split(".")[1] + "_rope_mid32_mean"] = float(np.mean(band_rel[16:48]))
            out[proj.split(".")[1] + "_rope_low16_mean"] = float(np.mean(band_rel[48:]))
            out[proj.split(".")[1] + "_rope_band_rel_64"] = band_rel

    # Bias norms (Q, K, V)
    for bname in ["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"]:
        bb = bf16_u16_to_f32(base.get_bf16_u16(pfx + bname)).astype(np.float64)
        bv = bf16_u16_to_f32(vt.get_bf16_u16(pfx + bname)).astype(np.float64)
        nb = float(np.linalg.norm(bb))
        nd = float(np.linalg.norm(bv - bb))
        out[bname.split(".")[1] + "_bias_rel_dw"] = nd / (nb + 1e-30)

    # SwiGLU gauge-invariant neuron product ratio: (||up_vt[i]||*||down_vt[:,i]||)/(||up_base[i]||*||down_base[:,i]||)
    up_b = bf16_u16_to_f32(base.get_bf16_u16(pfx + "mlp.up_proj.weight")).astype(np.float64)
    up_v = bf16_u16_to_f32(vt.get_bf16_u16(pfx + "mlp.up_proj.weight")).astype(np.float64)
    dn_b = bf16_u16_to_f32(base.get_bf16_u16(pfx + "mlp.down_proj.weight")).astype(np.float64)
    dn_v = bf16_u16_to_f32(vt.get_bf16_u16(pfx + "mlp.down_proj.weight")).astype(np.float64)
    gt_b = bf16_u16_to_f32(base.get_bf16_u16(pfx + "mlp.gate_proj.weight")).astype(np.float64)
    gt_v = bf16_u16_to_f32(vt.get_bf16_u16(pfx + "mlp.gate_proj.weight")).astype(np.float64)

    prod_b = np.linalg.norm(up_b, axis=1) * np.linalg.norm(dn_b, axis=0)
    prod_v = np.linalg.norm(up_v, axis=1) * np.linalg.norm(dn_v, axis=0)
    ratio = prod_v / (prod_b + 1e-30)
    gt_rel = np.linalg.norm(gt_v - gt_b, axis=1) / (np.linalg.norm(gt_b, axis=1) + 1e-30)
    up_rel = np.linalg.norm(up_v - up_b, axis=1) / (np.linalg.norm(up_b, axis=1) + 1e-30)
    dn_rel = np.linalg.norm(dn_v - dn_b, axis=0) / (np.linalg.norm(dn_b, axis=0) + 1e-30)

    out["swiglu_prod_ratio"] = {
        "mean": float(np.mean(ratio)),
        "std": float(np.std(ratio)),
        "p01": float(np.percentile(ratio, 1)),
        "p50": float(np.percentile(ratio, 50)),
        "p99": float(np.percentile(ratio, 99)),
        "max": float(np.max(ratio)),
        "min": float(np.min(ratio)),
    }
    out["mlp_neuron_rel_dw"] = {
        "gate_p50": float(np.percentile(gt_rel, 50)), "gate_p99": float(np.percentile(gt_rel, 99)), "gate_max": float(np.max(gt_rel)),
        "up_p50": float(np.percentile(up_rel, 50)), "up_p99": float(np.percentile(up_rel, 99)), "up_max": float(np.max(up_rel)),
        "down_p50": float(np.percentile(dn_rel, 50)), "down_p99": float(np.percentile(dn_rel, 99)), "down_max": float(np.max(dn_rel)),
    }
    return out


# ---------------------------------------------------------------------------
# 4. Embedding Tomography (Unbiased + Controlled + Proper Nulls)
# ---------------------------------------------------------------------------

def mantel_distance_corr(E_group: np.ndarray, n_perm: int, rng: np.random.Generator) -> dict:
    """Correlation between embedding Euclidean distance matrix and |i - j| with permutation p-value."""
    m = E_group.shape[0]
    iu, ju = np.triu_indices(m, k=1)
    d_idx = np.abs(iu - ju).astype(np.float64)
    d_idx = (d_idx - d_idx.mean()) / (d_idx.std() + 1e-30)
    # Pairwise Euclidean distances
    diff = E_group[:, None, :] - E_group[None, :, :]
    D = np.sqrt(np.sum(diff * diff, axis=-1))
    d_emb = D[iu, ju]
    d_emb = (d_emb - d_emb.mean()) / (d_emb.std() + 1e-30)
    obs = float(np.mean(d_emb * d_idx))
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(m)
        Dp = D[np.ix_(perm, perm)]
        dp = Dp[iu, ju]
        dp = (dp - dp.mean()) / (dp.std() + 1e-30)
        if abs(float(np.mean(dp * d_idx))) >= abs(obs):
            cnt += 1
    p_val = (cnt + 1.0) / (n_perm + 1.0)

    # Also compute DFT (low-freq k=1..2 energy share on mean-centered group)
    Ec = E_group - E_group.mean(axis=0, keepdims=True)
    tot_e = float(np.sum(Ec * Ec)) + 1e-30
    F = np.fft.rfft(Ec, axis=0)
    # Parseval for rfft: double interior freqs
    spec_e = np.sum(np.abs(F) ** 2, axis=1) / m
    if m % 2 == 0:
        spec_e[1:-1] *= 2.0
    else:
        spec_e[1:] *= 2.0
    spec_share = [float(x / tot_e) for x in spec_e[1:]]  # skip DC
    return {"mantel_r": obs, "perm_p": p_val, "dft_freq_shares": spec_share}


def analyze_embeddings(vt_dir: str, base_dir: str, base: SafetensorStore, vt: SafetensorStore, rng: np.random.Generator) -> dict:
    with open(os.path.join(vt_dir, "tokenizer.json"), "r", encoding="utf-8") as f:
        tok_vt = json.load(f)
    with open(os.path.join(vt_dir, "tokenizer_config.json"), "r", encoding="utf-8") as f:
        tcfg_vt = json.load(f)
    with open(os.path.join(base_dir, "tokenizer_config.json"), "r", encoding="utf-8") as f:
        tcfg_bs = json.load(f)

    vocab_map: Dict[str, int] = tok_vt["model"]["vocab"]
    id2tok = {v: k for k, v in vocab_map.items()}
    added_vt = tcfg_vt.get("added_tokens_decoder", {})
    added_bs = tcfg_bs.get("added_tokens_decoder", {})
    for sid, info in added_vt.items():
        id2tok[int(sid)] = info["content"]

    max_bpe_id = max(vocab_map.values())
    max_added_id = max(int(k) for k in added_vt.keys()) if added_vt else max_bpe_id
    active_end = max(max_bpe_id, max_added_id) + 1  # rows [active_end:] are unused pad

    u_b = base.get_bf16_u16("model.embed_tokens.weight")
    u_v = vt.get_bf16_u16("model.embed_tokens.weight")
    Eb = bf16_u16_to_f32(u_b).astype(np.float64)
    Ev = bf16_u16_to_f32(u_v).astype(np.float64)
    dE = Ev - Eb
    V_rows, D = Eb.shape

    norm_b = np.linalg.norm(Eb, axis=1)
    norm_v = np.linalg.norm(Ev, axis=1)
    norm_d = np.linalg.norm(dE, axis=1)
    rel_d = norm_d / (norm_b + 1e-30)
    dnorm = norm_v - norm_b
    cos_row = np.sum(Eb * Ev, axis=1) / (norm_b * norm_v + 1e-30)
    one_m_cos = np.maximum(0.0, 1.0 - cos_row)

    # Check exact added-token differences (151665, 151666, etc.)
    new_added = {}
    for sid in sorted(set(added_vt) - set(added_bs), key=lambda x: int(x)):
        i = int(sid)
        new_added[sid] = {
            "content": added_vt[sid]["content"],
            "norm_base": float(norm_b[i]),
            "norm_vt": float(norm_v[i]),
            "norm_dE": float(norm_d[i]),
            "rel_dE": float(rel_d[i]),
            "one_minus_cos": float(one_m_cos[i]),
        }

    # Check special tokens (Qwen2.5-Coder base vs Instruct check)
    special_check = {}
    for sid_str, info in sorted(added_vt.items(), key=lambda kv: int(kv[0])):
        i = int(sid_str)
        special_check[f"{i}:{info['content']}"] = {
            "norm_base": float(norm_b[i]), "norm_vt": float(norm_v[i]),
            "norm_dE": float(norm_d[i]), "rel_dE": float(rel_d[i]), "one_m_cos": float(one_m_cos[i]),
        }

    def row_summary(mask: np.ndarray) -> dict:
        return {
            "count": int(np.sum(mask)),
            "norm_base_mean": float(np.mean(norm_b[mask])),
            "norm_vt_mean": float(np.mean(norm_v[mask])),
            "norm_dE_mean": float(np.mean(norm_d[mask])),
            "norm_dE_p50": float(np.percentile(norm_d[mask], 50)),
            "norm_dE_p99": float(np.percentile(norm_d[mask], 99)),
            "rel_dE_mean": float(np.mean(rel_d[mask])),
            "one_m_cos_mean": float(np.mean(one_m_cos[mask])),
            "dnorm_mean": float(np.mean(dnorm[mask])),
        }

    mask_bpe = np.arange(V_rows) <= max_bpe_id
    mask_added = (np.arange(V_rows) > max_bpe_id) & (np.arange(V_rows) < active_end)
    mask_unused = np.arange(V_rows) >= active_end

    # Unbiased top-50 scans across active BPE tokens (Look Before You Name!)
    active_ids = np.where(mask_bpe)[0]
    def top_tokens(vals: np.ndarray, ids: np.ndarray, k: int = 50, largest: bool = True) -> List[dict]:
        sub = vals[ids]
        order = np.argsort(sub)[::-1][:k] if largest else np.argsort(sub)[:k]
        res = []
        for idx_local in order:
            ti = int(ids[idx_local])
            res.append({
                "id": ti,
                "tok": id2tok.get(ti, f"<id:{ti}>"),
                "norm_dE": float(norm_d[ti]),
                "rel_dE": float(rel_d[ti]),
                "one_m_cos": float(one_m_cos[ti]),
                "dnorm": float(dnorm[ti]),
                "norm_base": float(norm_b[ti]),
            })
        return res

    # Mean-centered active BPE spectral analysis (removes cone-effect anisotropy!)
    mu_b = Eb[mask_bpe].mean(axis=0)
    mu_v = Ev[mask_bpe].mean(axis=0)
    mu_d = dE[mask_bpe].mean(axis=0)

    sb_raw, _, _ = gram_eigh_f64(Eb[mask_bpe], top_k_vecs=0)
    sv_raw, _, _ = gram_eigh_f64(Ev[mask_bpe], top_k_vecs=0)
    sd_raw, _, _ = gram_eigh_f64(dE[mask_bpe], top_k_vecs=0)
    sd_ctr, _, _ = gram_eigh_f64(dE[mask_bpe] - mu_d[None, :], top_k_vecs=0)
    sb_ctr, _, _ = gram_eigh_f64(Eb[mask_bpe] - mu_b[None, :], top_k_vecs=0)
    sv_ctr, _, _ = gram_eigh_f64(Ev[mask_bpe] - mu_v[None, :], top_k_vecs=0)

    # Check if any 2^k single-token integer span exists (e.g. 0..15, 0..63, 0..99)
    int_single = [i for i in range(256) if str(i) in vocab_map]
    digit_ids = [vocab_map[str(i)] for i in range(10) if str(i) in vocab_map]
    lower_ids = [vocab_map[chr(ord("a") + i)] for i in range(10) if chr(ord("a") + i) in vocab_map]
    upper_ids = [vocab_map[chr(ord("A") + i)] for i in range(10) if chr(ord("A") + i) in vocab_map]

    ordered_geo = {}
    for label, ids in [("digits_0_9", digit_ids), ("ctrl_a_j", lower_ids), ("ctrl_A_J", upper_ids)]:
        if len(ids) == 10:
            ordered_geo[label] = {
                "base": mantel_distance_corr(Eb[ids], 5000, rng),
                "vt": mantel_distance_corr(Ev[ids], 5000, rng),
                "dE": mantel_distance_corr(dE[ids], 5000, rng),
            }

    # Named groups (separating leading-space Ġ BPE variants!)
    def find_ids(words: List[str]) -> List[int]:
        out = []
        for w in words:
            if w in vocab_map:
                out.append(vocab_map[w])
        return sorted(set(out))

    groups = {
        "digits_0_9": digit_ids,
        "math_ops_bare": find_ids(["+", "-", "*", "/", "=", "<", ">", "^", "&", "|", "%"]),
        "math_ops_space": find_ids(["Ġ+", "Ġ-", "Ġ*", "Ġ/", "Ġ=", "Ġ<", "Ġ>", "Ġ^", "Ġ&", "Ġ|", "Ġ%"]),
        "code_kw_bare": find_ids(["def", "return", "for", "while", "if", "else", "class", "import", "int", "struct"]),
        "code_kw_space": find_ids(["Ġdef", "Ġreturn", "Ġfor", "Ġwhile", "Ġif", "Ġelse", "Ġclass", "Ġimport", "Ġint", "Ġstruct"]),
        "reasoning_space": find_ids(["ĠWait", "ĠTherefore", "ĠThus", "ĠStep", "ĠLet", "ĠCheck", "ĠVerify", "ĠAlternatively", "ĠBecause", "ĠSuppose", "ĠHence", "ĠHowever"]),
        "reasoning_bare": find_ids(["Wait", "Therefore", "Thus", "Step", "Let", "Check", "Verify", "Alternatively", "Because", "Suppose", "Hence", "However"]),
    }
    group_stats = {}
    for gname, gids in groups.items():
        if len(gids) < 2:
            continue
        m = np.zeros(V_rows, dtype=bool)
        m[gids] = True
        st = row_summary(m)
        # Norm-matched random BPE control!
        matched = []
        bpe_norms = norm_b[active_ids]
        for ti in gids:
            nb = norm_b[ti]
            cand = active_ids[np.abs(bpe_norms - nb) <= 0.02 * nb]
            if len(cand) > 0:
                matched.append(int(rng.choice(cand)))
        if matched:
            cm = np.zeros(V_rows, dtype=bool)
            cm[matched] = True
            st["norm_matched_ctrl"] = row_summary(cm)
        group_stats[gname] = st

    return {
        "shape": [V_rows, D],
        "max_bpe_id": max_bpe_id,
        "active_end": active_end,
        "single_token_ints_0_255_count": len(int_single),
        "single_token_ints_0_255_sample": int_single[:20],
        "added_tokens_only_in_vt": new_added,
        "special_tokens": special_check,
        "partitions": {
            "active_bpe": row_summary(mask_bpe),
            "added_tokens": row_summary(mask_added),
            "unused_pad": row_summary(mask_unused),
        },
        "anisotropy": {
            "norm_mu_base": float(np.linalg.norm(mu_b)),
            "norm_mu_vt": float(np.linalg.norm(mu_v)),
            "norm_mu_dE": float(np.linalg.norm(mu_d)),
            "cos_mu_base_vt": float(np.dot(mu_b, mu_v) / (np.linalg.norm(mu_b) * np.linalg.norm(mu_v) + 1e-30)),
        },
        "spec_active_base_raw": spectrum_metrics(sb_raw),
        "spec_active_vt_raw": spectrum_metrics(sv_raw),
        "spec_active_dE_raw": spectrum_metrics(sd_raw),
        "spec_active_base_ctr": spectrum_metrics(sb_ctr),
        "spec_active_vt_ctr": spectrum_metrics(sv_ctr),
        "spec_active_dE_ctr": spectrum_metrics(sd_ctr),
        "ordered_geo_10": ordered_geo,
        "group_stats": group_stats,
        "top50_norm_dE": top_tokens(norm_d, active_ids, 50, True),
        "top50_rel_dE": top_tokens(rel_d, active_ids, 50, True),
        "top50_one_m_cos": top_tokens(one_m_cos, active_ids, 50, True),
        "top50_dnorm_up": top_tokens(dnorm, active_ids, 50, True),
        "top50_dnorm_down": top_tokens(dnorm, active_ids, 50, False),
        "ulp_full": ulp_histogram(u_b, u_v, dE.astype(np.float32)),
    }


# ---------------------------------------------------------------------------
# 5. 0B Synthetic Self-Test
# ---------------------------------------------------------------------------

def run_selftest() -> None:
    print("=== 0B SYNTHETIC SELF-TEST ===")
    # 1. BF16 bit conversions
    tests = [(0x3F80, 1.0), (0xBF80, -1.0), (0x0080, 2.0 ** -126), (0x0001, 2.0 ** -133), (0x0000, 0.0), (0x8000, -0.0)]
    for u, expected in tests:
        got = float(bf16_u16_to_f32(np.array([u], dtype=np.uint16))[0])
        assert got == expected or (expected == 0.0 and got == 0.0), f"BF16 fail: {hex(u)} -> {got} != {expected}"
    print("  [PASS] bf16_u16_to_f32 exact on 6 edge cases (incl. subnormal 2^-133 & -0.0)")

    # 2. BF16 ordinal ULP delta
    a = np.array([0x3F80, 0x0000, 0x8000, 0xBF80], dtype=np.uint16)  # 1.0, +0, -0, -1.0
    b = np.array([0x3F81, 0x0001, 0x8001, 0xBF81], dtype=np.uint16)
    d = np.abs(bf16_ordinal(b) - bf16_ordinal(a))
    assert np.all(d == 1), f"ULP fail: {d}"
    print("  [PASS] bf16_ordinal 1-ULP step exact across pos/neg/zero")

    # 3. gram_eigh_f64 vs np.linalg.svd on spiked 1024x256
    rng = np.random.default_rng(42)
    U0, _ = np.linalg.qr(rng.normal(size=(1024, 10)))
    V0, _ = np.linalg.qr(rng.normal(size=(256, 10)))
    spike = U0 @ np.diag(np.linspace(5.0, 1.0, 10)) @ V0.T
    A = spike + rng.normal(0.0, 0.02, size=(1024, 256))
    s_svd = np.linalg.svd(A, compute_uv=False)
    s_g, Ug, Vg = gram_eigh_f64(A, top_k_vecs=16)
    err = float(np.max(np.abs(s_g - s_svd)) / s_svd[0])
    assert err < 1e-6, f"Gram error too high: {err}"
    # Also test wide matrix 256x1024
    s_svd_w = np.linalg.svd(A.T, compute_uv=False)
    s_gw, _, _ = gram_eigh_f64(A.T, top_k_vecs=16)
    err_w = float(np.max(np.abs(s_gw - s_svd_w)) / s_svd_w[0])
    assert err_w < 1e-6, f"Wide Gram error too high: {err_w}"
    print(f"  [PASS] gram_eigh_f64 vs svd rel_err tall={err:.2e}, wide={err_w:.2e}")

    # 4. Orthogonal decay decomposition & null separation on rank-10 spike in BF16
    Wb = rng.normal(0.0, 0.02, size=(1024, 256)).astype(np.float32)
    u_wb = f32_to_bf16_u16_rne(Wb)
    Wb_q = bf16_u16_to_f32(u_wb)
    Wv_q = bf16_u16_to_f32(f32_to_bf16_u16_rne(Wb_q * 0.995 + (0.004 * spike).astype(np.float32)))
    u_wv = f32_to_bf16_u16_rne(Wv_q)
    res = analyze_matrix_pair("synth_rank10", u_wb, u_wv, rng, do_spectral=True, do_nulls=True)
    assert res["orth_check"] < 1e-12, f"orth_check failed: {res['orth_check']}"
    assert res["coherence_vs_rademacher"]["erank_ratio"] < 0.7, f"Failed to separate rank-10 from Rademacher: {res['coherence_vs_rademacher']}"
    print(f"  [PASS] orth_check={res['orth_check']:.2e}, scale-1={res['scale_minus_1']:.4f}, erank_vs_rad={res['coherence_vs_rademacher']['erank_ratio']:.3f}")

    # 5. BF16-rounded Gaussian noise null should sit near 1.0
    u_noise = f32_to_bf16_u16_rne(Wb_q + rng.normal(0.0, 0.002, size=Wb.shape).astype(np.float32))
    res_n = analyze_matrix_pair("synth_noise", u_wb, u_noise, rng, do_spectral=True, do_nulls=True)
    assert res_n["coherence_vs_rademacher"]["erank_ratio"] > 0.95, f"False low-rank on noise: {res_n['coherence_vs_rademacher']}"
    print(f"  [PASS] noise null erank_vs_rad={res_n['coherence_vs_rademacher']['erank_ratio']:.3f} (expected ~1.0)")
    print("SELFTEST_OK")


# ---------------------------------------------------------------------------
# 6. Runner (N=1 Gate & Full 434-Tensor Audit)
# ---------------------------------------------------------------------------

def _process_layer_worker(args_tuple):
    li, vt_dir, base_dir, do_nulls, seed = args_tuple
    t0 = time.time()
    rng = np.random.default_rng(seed + li * 1009)
    base = SafetensorStore(base_dir)
    vt = SafetensorStore(vt_dir)
    in_b = bf16_u16_to_f32(base.get_bf16_u16(f"model.layers.{li}.input_layernorm.weight")).astype(np.float64)
    in_v = bf16_u16_to_f32(vt.get_bf16_u16(f"model.layers.{li}.input_layernorm.weight")).astype(np.float64)
    po_b = bf16_u16_to_f32(base.get_bf16_u16(f"model.layers.{li}.post_attention_layernorm.weight")).astype(np.float64)
    po_v = bf16_u16_to_f32(vt.get_bf16_u16(f"model.layers.{li}.post_attention_layernorm.weight")).astype(np.float64)

    lrec = {"head_rope_mlp": head_and_rope_profile(li, base, vt), "matrices": {}}
    for pname, gb, gv in [
        ("self_attn.q_proj.weight", in_b, in_v),
        ("self_attn.k_proj.weight", in_b, in_v),
        ("self_attn.v_proj.weight", in_b, in_v),
        ("self_attn.o_proj.weight", None, None),
        ("mlp.gate_proj.weight", po_b, po_v),
        ("mlp.up_proj.weight", po_b, po_v),
        ("mlp.down_proj.weight", None, None),
    ]:
        nm = f"model.layers.{li}.{pname}"
        lrec["matrices"][pname] = analyze_matrix_pair(
            nm, base.get_bf16_u16(nm), vt.get_bf16_u16(nm), rng,
            do_spectral=True, do_nulls=do_nulls, gamma_base=gb, gamma_vt=gv,
        )
    for bname in ["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"]:
        nm = f"model.layers.{li}.{bname}"
        lrec["matrices"][bname] = analyze_matrix_pair(nm, base.get_bf16_u16(nm), vt.get_bf16_u16(nm), rng, do_spectral=False, do_nulls=False)
    return li, lrec, time.time() - t0


def _n1_matrix_worker(args_tuple):
    nm, vt_dir, base_dir, do_nulls, seed, gamma_name = args_tuple
    t0 = time.time()
    rng = np.random.default_rng(seed)
    base = SafetensorStore(base_dir)
    vt = SafetensorStore(vt_dir)
    gb = gv = None
    if gamma_name is not None:
        gb = bf16_u16_to_f32(base.get_bf16_u16(gamma_name)).astype(np.float64)
        gv = bf16_u16_to_f32(vt.get_bf16_u16(gamma_name)).astype(np.float64)
    r = analyze_matrix_pair(nm, base.get_bf16_u16(nm), vt.get_bf16_u16(nm), rng, do_spectral=True, do_nulls=do_nulls, gamma_base=gb, gamma_vt=gv)
    return nm, r, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["selftest", "n1", "full"], required=True)
    ap.add_argument("--vt", default="/root/vibethinker-lab/vt3b")
    ap.add_argument("--base", default="/root/vibethinker-lab/base3b")
    ap.add_argument("--out", default="/root/vibethinker-lab/out.json")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    base = SafetensorStore(args.base)
    vt = SafetensorStore(args.vt)
    keys = vt.keys()
    assert keys == base.keys(), "Tensor key mismatch!"

    with open(__file__, "rb") as f:
        script_sha256 = hashlib.sha256(f.read()).hexdigest()[:16]

    out = {
        "mode": args.mode,
        "script_sha256": script_sha256,
        "vt_dir": args.vt,
        "base_dir": args.base,
        "n_tensors": len(keys),
        "limitations": [
            "Static weight tomography cannot attribute changes separately to SFT vs RL vs self-distillation.",
            "Parameter/delta norm does not equal causal activation importance.",
            "Cannot prove 131k-token retrieval works without live activation probing.",
        ],
    }

    if args.mode == "n1":
        # Real N=1 gate on layer 18 + cross-check gram_eigh_f64 vs np.linalg.svd on real k_proj & q_proj[:512,:512]
        print("=== N=1 REAL GATE (layer 18, parallel 7 workers) ===", flush=True)
        for nm, slc in [
            ("model.layers.18.self_attn.k_proj.weight", None),
            ("model.layers.18.self_attn.q_proj.weight", (slice(0, 512), slice(0, 512))),
        ]:
            ub, uv = base.get_bf16_u16(nm), vt.get_bf16_u16(nm)
            dw = (bf16_u16_to_f32(uv).astype(np.float64) - bf16_u16_to_f32(ub).astype(np.float64))
            if slc is not None:
                dw = dw[slc]
            ts = time.time()
            s_g, _, _ = gram_eigh_f64(dw, top_k_vecs=64)
            tg = time.time() - ts
            s_svd = np.linalg.svd(dw, compute_uv=False)
            rel_err = float(np.max(np.abs(s_g - s_svd)) / (s_svd[0] + 1e-30))
            print(f"  SVD check {nm}: shape={list(dw.shape)} gram={tg:.3f}s svd_rel_err={rel_err:.2e}", flush=True)
            assert rel_err < 1e-6, f"SVD mismatch on {nm}: {rel_err}"

        jobs = [
            ("model.layers.18.self_attn.q_proj.weight", args.vt, args.base, True, args.seed + 1, "model.layers.18.input_layernorm.weight"),
            ("model.layers.18.self_attn.k_proj.weight", args.vt, args.base, True, args.seed + 2, "model.layers.18.input_layernorm.weight"),
            ("model.layers.18.self_attn.v_proj.weight", args.vt, args.base, True, args.seed + 3, "model.layers.18.input_layernorm.weight"),
            ("model.layers.18.self_attn.o_proj.weight", args.vt, args.base, True, args.seed + 4, None),
            ("model.layers.18.mlp.gate_proj.weight", args.vt, args.base, True, args.seed + 5, "model.layers.18.post_attention_layernorm.weight"),
            ("model.layers.18.mlp.up_proj.weight", args.vt, args.base, True, args.seed + 6, "model.layers.18.post_attention_layernorm.weight"),
            ("model.layers.18.mlp.down_proj.weight", args.vt, args.base, True, args.seed + 7, None),
        ]
        layer_res = {}
        with ProcessPoolExecutor(max_workers=7) as ex:
            for nm, r, dt in ex.map(_n1_matrix_worker, jobs):
                pname = nm.split("model.layers.18.")[1]
                layer_res[pname] = r
                print(f"  {pname:28s} rel_dw={r['rel_dw']:.4f} s-1={r['scale_minus_1']:+.4f} erank/rad={r['coherence_vs_rademacher']['erank_ratio']:.3f} U16_r={r['align_dwp_base']['U16_ratio']:.2f} V16_r={r['align_dwp_base']['V16_ratio']:.2f} ulp1E={r['ulp']['energy_ulp_1']:.3f} ({dt:.1f}s)", flush=True)

        out["layer_18"] = layer_res
        out["head_rope_18"] = head_and_rope_profile(18, base, vt)
        out["elapsed_s"] = time.time() - t0
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"N1_DONE elapsed={out['elapsed_s']:.2f}s -> {args.out}", flush=True)
        return

    # FULL 434-TENSOR AUDIT (parallelized across CPU cores)
    null_layers = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35}
    print(f"=== FULL 434-TENSOR TOMOGRAPHY (workers={args.workers}, null_layers={sorted(null_layers)}) ===", flush=True)
    norms = {}
    layers = {}
    for k in keys:
        if k.endswith("layernorm.weight") or k == "model.norm.weight":
            gb = bf16_u16_to_f32(base.get_bf16_u16(k)).astype(np.float64)
            gv = bf16_u16_to_f32(vt.get_bf16_u16(k)).astype(np.float64)
            ratio = gv / (gb + 1e-30)
            norms[k] = {
                "rel_dw": float(np.linalg.norm(gv - gb) / (np.linalg.norm(gb) + 1e-30)),
                "ratio_mean": float(np.mean(ratio)),
                "ratio_min": float(np.min(ratio)),
                "ratio_max": float(np.max(ratio)),
            }

    jobs = [(li, args.vt, args.base, li in null_layers, args.seed) for li in range(36)]
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_layer_worker, j) for j in jobs]
        for fut in as_completed(futs):
            li, lrec, dt = fut.result()
            layers[str(li)] = lrec
            done_cnt += 1
            q = lrec["matrices"]["self_attn.q_proj.weight"]
            g = lrec["matrices"]["mlp.gate_proj.weight"]
            er = f"{q['coherence_vs_rademacher']['erank_ratio']:.3f}" if "coherence_vs_rademacher" in q else "-"
            print(f"  [{done_cnt:02d}/36] L{li:02d} ({dt:.1f}s) | q: rel={q['rel_dw']:.4f} e/rad={er} U16r={q['align_dwp_base']['U16_ratio']:.2f} | gate: rel={g['rel_dw']:.4f} U16r={g['align_dwp_base']['U16_ratio']:.2f}", flush=True)

    print("  Analyzing model.embed_tokens.weight (151936x2048)...", flush=True)
    te = time.time()
    emb = analyze_embeddings(args.vt, args.base, base, vt, rng)
    print(f"  Embeddings done ({time.time()-te:.1f}s)", flush=True)

    out["norms"] = norms
    out["layers"] = layers
    out["embeddings"] = emb
    out["null_layers"] = sorted(null_layers)
    out["elapsed_s"] = time.time() - t0
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"FULL_DONE elapsed={out['elapsed_s']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
