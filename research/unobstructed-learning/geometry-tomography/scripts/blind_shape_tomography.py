#!/usr/bin/env python3
"""
Step 1: Blind Shape Tomography (Golden Rule: Look Before You Name!)
Trains D1, D2 (add+mul+sub), D2_add (add+sub), D2_mul (mul mod 64), D2_mul_p (mul mod 61),
and D3 across 2 independent scrambled seeds each, then inspects their RAW learned geometry
WITHOUT forcing them into predefined circle/hypercube labels:
  - Nearest neighbors of 0, 1, 2, 7, 16, 32 (raw learned topology!)
  - Intrinsic dimension (TwoNN MLE + SVD cumulative variance curve)
  - Curvature / non-flatness (kNN geodesic distance / Euclidean distance ratio)
  - Twin-seed distance-matrix correlation (Spearman/Pearson of D_s1 vs D_s2 —
    separates "same complex shape up to automorphism" from "different shapes"!)
  - Post-hoc distance correlation with multiple candidate metrics:
    circular |a-b|, Hamming, 2D torus, 2-adic valuation |v2(a)-v2(b)|, log-ratio (mod 61)
  - Sub-shell norms (do 0, 32, 16, 48, multiples of 2 vs odd numbers form distinct shells?)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bakeoff_task2_n1 as B
import bakeoff_task2_bilinear_n1 as BB


def pairwise_dist(E: np.ndarray) -> np.ndarray:
    sq = np.sum(E * E, axis=1, keepdims=True)
    d2 = np.maximum(sq + sq.T - 2.0 * (E @ E.T), 0.0)
    return np.sqrt(d2)


def twonn_intrinsic_dim(D: np.ndarray) -> float:
    """Facco et al. TwoNN intrinsic dimension estimator (label-free)."""
    n = D.shape[0]
    mus = []
    for i in range(n):
        row = np.sort(D[i])
        # skip self (row[0] == 0)
        r1 = row[1]
        r2 = row[2]
        if r1 > 1e-12 and r2 > r1:
            mus.append(r2 / r1)
    if len(mus) < 5:
        return 0.0
    mus = np.sort(np.array(mus))
    # MLE: d = n / sum(log(mu))
    return float(len(mus) / (np.sum(np.log(mus)) + 1e-30))


def geodesic_ratio(D: np.ndarray, k: int = 4) -> float:
    """Mean (kNN shortest-path distance / Euclidean distance) — >1.2 implies curved/folded manifold."""
    n = D.shape[0]
    INF = 1e18
    G = np.full((n, n), INF, dtype=np.float64)
    np.fill_diagonal(G, 0.0)
    for i in range(n):
        nn_idx = np.argsort(D[i])[1 : k + 1]
        for j in nn_idx:
            G[i, j] = min(G[i, j], D[i, j])
            G[j, i] = min(G[j, i], D[i, j])
    # Floyd-Warshall (N=64 takes <2ms)
    for m in range(n):
        G = np.minimum(G, G[:, m : m + 1] + G[m : m + 1, :])
    iu, ju = np.triu_indices(n, k=1)
    valid = (G[iu, ju] < INF / 2) & (D[iu, ju] > 1e-12)
    connected_frac = float(np.mean(G[iu, ju] < INF / 2))
    if not np.any(valid):
        return -1.0, connected_frac
    return float(np.median(G[iu, ju][valid] / D[iu, ju][valid])), connected_frac


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    return float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-30))


def v2(n: int) -> int:
    if n == 0:
        return 6
    c = 0
    while (n & 1) == 0:
        n >>= 1
        c += 1
    return c


def candidate_metric_corrs(D: np.ndarray, n_sym: int) -> dict:
    iu, ju = np.triu_indices(n_sym, k=1)
    de = D[iu, ju]
    # 1. Circular |a-b| mod N
    diff = np.abs(iu - ju)
    d_circ = np.minimum(diff, n_sym - diff).astype(np.float64)
    # 2. Hamming distance
    d_ham = np.array([bin(int(a) ^ int(b)).count("1") for a, b in zip(iu, ju)], dtype=np.float64)
    # 3. 2D 8x8 torus (when n_sym == 64)
    out = {
        "circ_1d": spearman_corr(de, d_circ),
        "hamming": spearman_corr(de, d_ham),
    }
    if n_sym == 64:
        dx = np.abs((iu // 8) - (ju // 8)); dx = np.minimum(dx, 8 - dx)
        dy = np.abs((iu % 8) - (ju % 8)); dy = np.minimum(dy, 8 - dy)
        out["torus_8x8"] = spearman_corr(de, (dx + dy).astype(np.float64))
        # 2-adic valuation distance |v2(a) - v2(b)| & ultrametric 2-adic distance 2^-v2(a-b)
        v2a = np.array([v2(int(a)) for a in range(64)])
        out["v2_level_diff"] = spearman_corr(de, np.abs(v2a[iu] - v2a[ju]).astype(np.float64))
        d_2adic = np.array([2.0 ** (-v2(int((a - b) % 64))) if a != b else 0.0 for a, b in zip(iu, ju)])
        out["two_adic_tree"] = spearman_corr(de, d_2adic)
        # Difference-mod-64 Hamming? Also check same-parity indicator
        out["same_parity"] = spearman_corr(de, ((iu & 1) != (ju & 1)).astype(np.float64))
        out["same_mod4"] = spearman_corr(de, ((iu % 4) != (ju % 4)).astype(np.float64))
        # Check GCD similarity
        d_gcd = np.array([math.gcd(int(a), 64) != math.gcd(int(b), 64) for a, b in zip(iu, ju)], dtype=np.float64)
        out["gcd64_shell"] = spearman_corr(de, d_gcd)
    # Discrete-log cyclic distance if prime (61)
    if n_sym == 61:
        # Primitive root mod 61 is 2
        g = 2
        dlog = {}
        val = 1
        for e in range(60):
            dlog[val] = e
            val = (val * g) % 61
        mask = (iu > 0) & (ju > 0)
        dl = np.array([min(abs(dlog[int(a)] - dlog[int(b)]), 60 - abs(dlog[int(a)] - dlog[int(b)])) for a, b in zip(iu[mask], ju[mask])], dtype=np.float64)
        out["dlog_circle_Z61*"] = spearman_corr(de[mask], dl)
    return out


def make_custom_dataset(n_sym, op_fns, pairs, perm):
    as_, bs_, ops_, cs_ = [], [], [], []
    for oi, fn in enumerate(op_fns):
        a = pairs[:, 0]; b = pairs[:, 1]; c = fn(a, b)
        as_.append(perm[a]); bs_.append(perm[b])
        ops_.append(np.full_like(a, oi)); cs_.append(perm[c])
    return tuple(torch.tensor(np.concatenate(x), dtype=torch.long) for x in (as_, bs_, ops_, cs_))


def train_custom(name, n_sym, op_fns, seed, d=16, h=64, wd=1.0, epochs=2500):
    rng = np.random.default_rng(seed)
    tr_pairs, te_pairs, _, _ = B.make_unordered_split(n_sym, 0.60, seed=2026)
    perm = rng.permutation(n_sym)
    torch.manual_seed(seed)
    m = BB.PureBilinearOrgan(n_ops=len(op_fns), n_sym=n_sym, d=d, h=h)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    a_tr, b_tr, op_tr, c_tr = make_custom_dataset(n_sym, op_fns, tr_pairs, perm)
    a_te, b_te, op_te, c_te = make_custom_dataset(n_sym, op_fns, te_pairs, perm)
    for _ in range(epochs):
        m.train(); opt.zero_grad()
        lg, _ = m(a_tr, b_tr, op_tr)
        F.cross_entropy(lg, c_tr).backward()
        opt.step(); sched.step()
    m.eval()
    with torch.no_grad():
        acc = float((m(a_te, b_te, op_te)[0].argmax(-1) == c_te).float().mean().item())
        raw_e = m.emb.weight.cpu().numpy().astype(np.float64)
        E_true = raw_e[perm]
        assert np.allclose(E_true[3], raw_e[perm[3]])
    return acc, E_true


def inspect_shape(name, n_sym, E1, E2, acc1, acc2, rng):
    D1 = pairwise_dist(E1); D2 = pairwise_dist(E2)
    Ec = E1 - E1.mean(0, keepdims=True)
    s = np.linalg.svd(Ec, compute_uv=False)
    e = s * s; cum = np.cumsum(e) / (e.sum() + 1e-30)
    r50 = int(np.searchsorted(cum, 0.50) + 1)
    r80 = int(np.searchsorted(cum, 0.80) + 1)
    r95 = int(np.searchsorted(cum, 0.95) + 1)
    id_2nn = twonn_intrinsic_dim(D1)
    geod_r, conn = geodesic_ratio(D1, k=4)
    # Twin distance matrix correlation (shape invariance across seeds!)
    iu, ju = np.triu_indices(n_sym, k=1)
    twin_r = spearman_corr(D1[iu, ju], D2[iu, ju])
    # Also Procrustes twin retrieval (32 anchors)
    anc = np.sort(rng.choice(n_sym, n_sym // 2, replace=False))
    uns = np.array([i for i in range(n_sym) if i not in set(anc.tolist())])
    pr = B.fit_procrustes(E1[anc], E2[anc], True)
    twin_proc = B.nn_retrieval(B.apply_procrustes(E1[uns], pr), E2, uns)

    # Norms by residue/2-adic shell
    norms = np.linalg.norm(E1, axis=1)
    cands = candidate_metric_corrs(D1, n_sym)

    print(f"\n=== {name} (N={n_sym}, acc={acc1:.3f}/{acc2:.3f}) ===")
    print(f"  SVD rank(50/80/95%) = {r50}/{r80}/{r95}  | top-6 sv = {[round(float(x),2) for x in s[:6]]}")
    print(f"  Intrinsic dim (TwoNN MLE) = {id_2nn:.2f}  | Geodesic/Euclid (k=4) = {geod_r:.2f} (conn={conn:.2f})")
    print(f"  Twin-seed SHAPE match: dist_Spearman = {twin_r:+.3f}  | Procrustes_32anc = {twin_proc:.3f}")
    print(f"  Raw embedding norms: min={norms.min():.3f} p50={np.median(norms):.3f} max={norms.max():.3f} | norm(0)={norms[0]:.3f} norm(1)={norms[1]:.3f}")
    if n_sym == 64:
        odd_m = norms[1::2].mean()
        ev2_m = norms[2::4].mean()
        ev4_m = norms[4::8].mean()
        ev8_m = norms[[8, 24, 40, 56]].mean()
        print(f"  2-adic norm shells: odd={odd_m:.3f}  2*odd={ev2_m:.3f}  4*odd={ev4_m:.3f}  8*odd={ev8_m:.3f}  16={norms[16]:.3f}  32={norms[32]:.3f}  0={norms[0]:.3f}")
    print(f"  Blind metric correlations (Spearman vs raw dist):")
    print("    " + "  ".join(f"{k}={v:+.3f}" for k, v in sorted(cands.items(), key=lambda t: abs(t[1]), reverse=True)))
    # Print raw nearest neighbors of key symbols!
    probe_ids = [0, 1, 2, 7, 16, 32] if n_sym == 64 else [0, 1, 2, 4, 8, 30]
    print("  Raw nearest neighbors (ZERO labels):")
    for idx in probe_ids:
        nns = np.argsort(D1[idx])[1:7].tolist()
        print(f"    {idx:2d} -> {nns}")
    return {"acc": [acc1, acc2], "r50_80_95": [r50, r80, r95], "id_2nn": id_2nn, "geod_ratio": geod_r, "twin_dist_r": twin_r, "twin_proc": twin_proc, "cands": cands}


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    rng = np.random.default_rng(2026)

    tasks = [
        ("D1_bool_Z2^6", 64, [lambda a,b: np.bitwise_xor(a,b), lambda a,b: np.bitwise_and(a,b), lambda a,b: np.bitwise_or(a,b)]),
        ("D2_mixed_add_mul_sub", 64, [lambda a,b: (a+b)%64, lambda a,b: (a*b)%64, lambda a,b: (a-b)%64]),
        ("D2_add_sub_mod64", 64, [lambda a,b: (a+b)%64, lambda a,b: (a-b)%64]),
        ("D2_mul_mod64", 64, [lambda a,b: (a*b)%64]),
        ("D2_mul_mod61_prime", 61, [lambda a,b: (a*b)%61]),
        ("D3_torus_8x8", 64, [lambda a,b: B.d3_op(0,a,b), lambda a,b: B.d3_op(1,a,b), lambda a,b: B.d3_op(2,a,b), lambda a,b: B.d3_op(3,a,b)]),
    ]
    summary = {}
    for name, n_sym, fns in tasks:
        acc1, E1 = train_custom(name, n_sym, fns, seed=2026)
        acc2, E2 = train_custom(name, n_sym, fns, seed=2126)
        summary[name] = inspect_shape(name, n_sym, E1, E2, acc1, acc2, rng)

    with open("/root/vibethinker-lab/blind_shape_tomography.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nBLIND_TOMO_DONE elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
