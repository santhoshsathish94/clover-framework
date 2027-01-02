#!/usr/bin/env python3
"""
Task 2 (N=1 Gate): Monolith+Router vs Frozen Specialists + Unaligned vs Aligned Bridges
Revised per clover-reviewer audit:
  - N = 64 symbols, d = 24, tied unit-norm embeddings (W_out = E)
  - Unordered-pair 60/40 split (zero commutativity leak!)
  - Strict 32 anchor / 32 unseen symbol split (n_anchors = 32 > d = 24)
  - Same-geometry positive controls (D1_s1<->D1_s2, D2_s1<->D2_s2, D3_s1<->D3_s2)
  - Oracle 5-fold CV diagnostic (Procrustes, Ridge, MLP) to classify isometric vs non-isometric pairs
  - Exact models: A-Shared, A-Scrambled, B1 (LOO-CV Ridge), B2 (Reg MLP), C1 (centered+scaled Procrustes + s=1 ablation)
  - Both continuous latent handoff and discrete round-trip across 4 disjoint buckets
  - 0B synthetic FWHT/DFT/Procrustes gates & exact param/SHA-256 checks
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N = 64
D = 24


# ---------------------------------------------------------------------------
# 1. Exact 0B Domain Oracles (D1: Z_2^6, D2: Z_64, D3: Z_8^2 torus)
# ---------------------------------------------------------------------------

def d1_op(op: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if op == 0:
        return np.bitwise_xor(a, b)
    if op == 1:
        return np.bitwise_and(a, b)
    if op == 2:
        return np.bitwise_or(a, b)
    raise ValueError(op)


def d2_op(op: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if op == 0:
        return (a + b) % N
    if op == 1:
        return (a * b) % N
    if op == 2:
        return (a - b) % N
    raise ValueError(op)


def d3_op(op: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = a // 8
    y = a % 8
    if op == 0:  # shift_x
        return ((x + (b % 8)) % 8) * 8 + y
    if op == 1:  # shift_y
        return x * 8 + ((y + (b % 8)) % 8)
    if op == 2:  # swap_xy if b odd
        mask = (b % 2) == 1
        nx = np.where(mask, y, x)
        ny = np.where(mask, x, y)
        return nx * 8 + ny
    if op == 3:  # rot90 applied (b % 4) times: (x, y) -> (y, (7 - x) % 8)
        r = b % 4
        rx, ry = x.copy(), y.copy()
        for step in range(3):
            m = r > step
            nx = np.where(m, ry, rx)
            ny = np.where(m, (7 - rx) % 8, ry)
            rx, ry = nx, ny
        return rx * 8 + ry
    raise ValueError(op)


DOMAIN_OPS = {
    "D1": (3, d1_op, ["xor", "and", "or"]),
    "D2": (3, d2_op, ["add", "mul", "sub"]),
    "D3": (4, d3_op, ["shift_x", "shift_y", "swap_xy", "rot90"]),
}


# ---------------------------------------------------------------------------
# 2. Exact Geometry Metrics (True Order vs Scrambled Null)
# ---------------------------------------------------------------------------

def fwht_64_matrix() -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        H = np.block([[H, H], [H, -H]])
    return H / 8.0


def geometry_metrics(E_true_order: np.ndarray, rng: np.random.Generator) -> dict:
    """E_true_order: [64, d] in TRUE order 0..63."""
    E = np.asarray(E_true_order, dtype=np.float64)
    Ec = E - E.mean(axis=0, keepdims=True)
    tot = float(np.sum(Ec * Ec)) + 1e-30

    # Roy-Vetterli effective rank on singular values sigma_i
    s = np.linalg.svd(Ec, compute_uv=False)
    ps = s / (float(np.sum(s)) + 1e-30)
    ps = ps[ps > 0]
    erank_sv = math.exp(-float(np.sum(ps * np.log(ps))))

    # FWHT degree-1 & <=2 energy fractions
    H = fwht_64_matrix()
    W = H.T @ Ec  # [64, d]
    row_e = np.sum(W * W, axis=1) / tot
    deg = np.array([bin(m).count("1") for m in range(64)])
    fwht_deg1 = float(np.sum(row_e[deg == 1]))
    fwht_le2 = float(np.sum(row_e[deg <= 2]))

    # 1D DFT low-harmonic energy (|f| in {1, 2}, excluding DC)
    F1 = np.fft.fft(Ec, axis=0) / math.sqrt(N)
    fe1 = np.sum(np.abs(F1) ** 2, axis=1) / tot
    dft1_f1 = float(fe1[1] + fe1[N - 1])
    dft1_f12 = float(fe1[1] + fe1[2] + fe1[N - 1] + fe1[N - 2])

    # 2D 8x8 torus DFT fundamental energy (|fx|+|fy| == 1 and <= 2, excluding DC)
    E2 = Ec.reshape(8, 8, -1)
    F2 = np.fft.fft2(E2, axes=(0, 1)) / 8.0
    fe2 = np.sum(np.abs(F2) ** 2, axis=2) / tot
    manh = np.zeros((8, 8), dtype=int)
    for fx in range(8):
        for fy in range(8):
            manh[fx, fy] = min(fx, 8 - fx) + min(fy, 8 - fy)
    dft2_f1 = float(np.sum(fe2[manh == 1]))
    dft2_le2 = float(np.sum(fe2[(manh >= 1) & (manh <= 2)]))

    # Scrambled-order null average (20 perms)
    null_fwht1, null_dft1, null_dft2 = [], [], []
    for _ in range(20):
        Ep = Ec[rng.permutation(N)]
        Wp = H.T @ Ep
        re_p = np.sum(Wp * Wp, axis=1) / tot
        null_fwht1.append(float(np.sum(re_p[deg == 1])))
        Fp1 = np.fft.fft(Ep, axis=0) / math.sqrt(N)
        f1p = np.sum(np.abs(Fp1) ** 2, axis=1) / tot
        null_dft1.append(float(f1p[1] + f1p[N - 1]))
        Fp2 = np.fft.fft2(Ep.reshape(8, 8, -1), axes=(0, 1)) / 8.0
        f2p = np.sum(np.abs(Fp2) ** 2, axis=2) / tot
        null_dft2.append(float(np.sum(f2p[manh == 1])))

    return {
        "erank_sv": erank_sv,
        "fwht_deg1": fwht_deg1,
        "fwht_le2": fwht_le2,
        "dft1_f1": dft1_f1,
        "dft1_f12": dft1_f12,
        "dft2_f1": dft2_f1,
        "dft2_le2": dft2_le2,
        "null_fwht_deg1": float(np.mean(null_fwht1)),
        "null_dft1_f1": float(np.mean(null_dft1)),
        "null_dft2_f1": float(np.mean(null_dft2)),
    }


def run_0b_selftest() -> None:
    print("=== 0B GEOMETRY & ALGEBRA SELF-TEST ===")
    rng = np.random.default_rng(7)
    # 1. Pure 6D hypercube
    bits = np.array([[((v >> k) & 1) * 2.0 - 1.0 for k in range(6)] for v in range(N)])
    gm_h = geometry_metrics(bits, rng)
    assert gm_h["fwht_deg1"] > 0.9999, gm_h
    # 2. Pure circle
    th = 2.0 * math.pi * np.arange(N) / N
    circ = np.stack([np.cos(th), np.sin(th)], axis=1)
    gm_c = geometry_metrics(circ, rng)
    assert gm_c["dft1_f1"] > 0.9999, gm_c
    # 3. Pure 8x8 torus
    tx = 2.0 * math.pi * (np.arange(N) // 8) / 8.0
    ty = 2.0 * math.pi * (np.arange(N) % 8) / 8.0
    tor = np.stack([np.cos(tx), np.sin(tx), np.cos(ty), np.sin(ty)], axis=1)
    gm_t = geometry_metrics(tor, rng)
    assert gm_t["dft2_f1"] > 0.9999, gm_t
    # 4. Gaussian null
    g = rng.normal(size=(N, D))
    gm_g = geometry_metrics(g, rng)
    assert gm_g["fwht_deg1"] < 0.25 and gm_g["dft1_f1"] < 0.15 and gm_g["dft2_f1"] < 0.20, gm_g
    # 5. Procrustes exact recovery on synthetic rotation + scale + shift
    X = rng.normal(size=(N, D))
    Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    Y = 1.7 * X @ Q + rng.normal(size=(1, D))
    s_est, R_est, mu_x, mu_y = fit_procrustes(X[:32], Y[:32], centered_scaled=True)
    Y_hat = s_est * (X[32:] - mu_x) @ R_est + mu_y
    err = float(np.max(np.abs(Y_hat - Y[32:])))
    assert err < 1e-5, f"Procrustes err={err}"
    print(f"  [PASS] FWHT={gm_h['fwht_deg1']:.4f} DFT1={gm_c['dft1_f1']:.4f} DFT2={gm_t['dft2_f1']:.4f} Procrustes_err={err:.2e}")


# ---------------------------------------------------------------------------
# 3. Models (Exact Tied Unit-Norm Embeddings, Clean Continuous Handoff)
# ---------------------------------------------------------------------------

def count_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


class SpecialistOrgan(nn.Module):
    """Single-domain neural organ with tied unit-norm embeddings (W_out = E)."""
    def __init__(self, n_ops: int, n_sym: int = N, d: int = D, hidden: int = 128):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(n_sym, d)
        nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(d))
        self.op_emb = nn.Embedding(n_ops, d)
        nn.init.normal_(self.op_emb.weight, std=1.0 / math.sqrt(d))
        self.net = nn.Sequential(
            nn.Linear(3 * d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )
        self.scale = nn.Parameter(torch.tensor(8.0))

    def unit_emb(self) -> torch.Tensor:
        return F.normalize(self.emb.weight, dim=-1)

    def forward_vec(self, ea: torch.Tensor, eb: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        eo = self.op_emb(op)
        h = self.net(torch.cat([ea, eb, eo], dim=-1))
        return F.normalize(h, dim=-1)

    def logits_from_vec(self, h_unit: torch.Tensor) -> torch.Tensor:
        return (h_unit @ self.unit_emb().T) * self.scale.clamp(1.0, 20.0)

    def forward(self, a: torch.Tensor, b: torch.Tensor, op: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        E = self.unit_emb()
        h = self.forward_vec(E[a], E[b], op)
        return self.logits_from_vec(h), h


class RoutedMonolith(nn.Module):
    """
    Model A: Single monolith with soft top-1/softmax router over 4 experts.
    Supports either shared embeddings (A-Shared) or 3 scrambled tables (A-Scrambled).
    """
    def __init__(self, total_ops: int = 10, n_domains: int = 3, n_experts: int = 4, n_sym: int = N, d: int = D, hidden: int = 128, shared_emb: bool = True):
        super().__init__()
        self.shared_emb = shared_emb
        self.d = d
        if shared_emb:
            self.emb = nn.Embedding(n_sym, d)
            nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(d))
        else:
            self.embs = nn.ModuleList([nn.Embedding(n_sym, d) for _ in range(n_domains)])
            for e in self.embs:
                nn.init.normal_(e.weight, std=1.0 / math.sqrt(d))
        self.op_emb = nn.Embedding(total_ops, d)
        nn.init.normal_(self.op_emb.weight, std=1.0 / math.sqrt(d))
        self.router = nn.Linear(3 * d, n_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(3 * d, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, d),
            )
            for _ in range(n_experts)
        ])
        self.scale = nn.Parameter(torch.tensor(8.0))

    def unit_emb(self, dom_idx: int = 0) -> torch.Tensor:
        w = self.emb.weight if self.shared_emb else self.embs[dom_idx].weight
        return F.normalize(w, dim=-1)

    def forward_vec(self, ea: torch.Tensor, eb: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        eo = self.op_emb(op)
        x = torch.cat([ea, eb, eo], dim=-1)
        g = torch.softmax(self.router(x), dim=-1)  # [B, E]
        outs = torch.stack([exp(x) for exp in self.experts], dim=1)  # [B, E, d]
        h = torch.sum(g.unsqueeze(-1) * outs, dim=1)
        return F.normalize(h, dim=-1)

    def logits_from_vec(self, h_unit: torch.Tensor, dom_idx: int = 0) -> torch.Tensor:
        return (h_unit @ self.unit_emb(dom_idx).T) * self.scale.clamp(1.0, 20.0)


# ---------------------------------------------------------------------------
# 4. Data Splits (Zero Unordered-Pair Overlap!)
# ---------------------------------------------------------------------------

def make_unordered_split(n_sym: int = N, train_frac: float = 0.60, seed: int = 100):
    rng = np.random.default_rng(seed)
    unordered = [(a, b) for a in range(n_sym) for b in range(a, n_sym)]
    rng.shuffle(unordered)
    n_tr = int(round(train_frac * len(unordered)))
    tr_set = set(unordered[:n_tr])
    tr_pairs, te_pairs = [], []
    for a in range(n_sym):
        for b in range(n_sym):
            key = (a, b) if a <= b else (b, a)
            if key in tr_set:
                tr_pairs.append((a, b))
            else:
                te_pairs.append((a, b))
    # 0B assert: zero unordered overlap
    u_tr = {(min(a, b), max(a, b)) for a, b in tr_pairs}
    u_te = {(min(a, b), max(a, b)) for a, b in te_pairs}
    assert len(u_tr & u_te) == 0, "Unordered-pair leak!"
    return np.array(tr_pairs, dtype=np.int64), np.array(te_pairs, dtype=np.int64), u_tr, u_te


def make_domain_dataset(dom: str, pairs: np.ndarray, perm: np.ndarray):
    n_ops, fn, _ = DOMAIN_OPS[dom]
    as_, bs_, ops_, cs_ = [], [], [], []
    for op in range(n_ops):
        a = pairs[:, 0]
        b = pairs[:, 1]
        c = fn(op, a, b)
        as_.append(perm[a])
        bs_.append(perm[b])
        ops_.append(np.full_like(a, op))
        cs_.append(perm[c])
    return (
        torch.tensor(np.concatenate(as_), dtype=torch.long),
        torch.tensor(np.concatenate(bs_), dtype=torch.long),
        torch.tensor(np.concatenate(ops_), dtype=torch.long),
        torch.tensor(np.concatenate(cs_), dtype=torch.long),
    )


def train_specialist(dom: str, tr_pairs: np.ndarray, te_pairs: np.ndarray, perm: np.ndarray, seed: int, epochs: int = 1200, wd: float = 0.03):
    torch.manual_seed(seed)
    n_ops, _, op_names = DOMAIN_OPS[dom]
    model = SpecialistOrgan(n_ops=n_ops, n_sym=N, d=D, hidden=128)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    a_tr, b_tr, op_tr, c_tr = make_domain_dataset(dom, tr_pairs, perm)
    a_te, b_te, op_te, c_te = make_domain_dataset(dom, te_pairs, perm)

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        logits, _ = model(a_tr, b_tr, op_tr)
        loss = F.cross_entropy(logits, c_tr)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        logits_te, _ = model(a_te, b_te, op_te)
        preds = logits_te.argmax(dim=-1)
        acc_all = float((preds == c_te).float().mean().item())
        per_op = {}
        for oi, onm in enumerate(op_names):
            m = op_te == oi
            per_op[onm] = float((preds[m] == c_te[m]).float().mean().item())
        E_scr = model.unit_emb().cpu().numpy().astype(np.float64)
        E_true = E_scr[perm]
    return model, acc_all, per_op, E_true


def train_monolith(shared_emb: bool, tr_pairs: np.ndarray, te_pairs: np.ndarray, perms: dict, anchors: np.ndarray, seed: int, epochs: int = 1500, wd: float = 0.03):
    torch.manual_seed(seed)
    # 10 total ops: D1=0..2, D2=3..5, D3=6..9
    op_offsets = {"D1": 0, "D2": 3, "D3": 6}
    dom_ids = {"D1": 0, "D2": 1, "D3": 2}
    model = RoutedMonolith(total_ops=10, n_domains=3, n_experts=4, n_sym=N, d=D, hidden=128, shared_emb=shared_emb)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_data, te_data = {}, {}
    for dom in ["D1", "D2", "D3"]:
        a_tr, b_tr, op_tr, c_tr = make_domain_dataset(dom, tr_pairs, perms[dom])
        a_te, b_te, op_te, c_te = make_domain_dataset(dom, te_pairs, perms[dom])
        tr_data[dom] = (a_tr, b_tr, op_tr + op_offsets[dom], c_tr)
        te_data[dom] = (a_te, b_te, op_te + op_offsets[dom], c_te)

    # Track cross-domain embedding gradient cosine in A-Shared (melting test!)
    grad_cos_logs = {"D1_D2": [], "D1_D3": [], "D2_D3": []}
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        total_loss = 0.0
        losses_by_dom = {}
        for dom in ["D1", "D2", "D3"]:
            di = dom_ids[dom]
            a, b, op, c = tr_data[dom]
            E = model.unit_emb(di)
            h = model.forward_vec(E[a], E[b], op)
            lg = model.logits_from_vec(h, di)
            l_d = F.cross_entropy(lg, c)
            losses_by_dom[dom] = l_d
            total_loss = total_loss + l_d
        if not shared_emb:
            # Strict parity auxiliary alignment on EXACT anchor subset only
            anc_t = torch.tensor(anchors, dtype=torch.long)
            for d1, d2 in [("D1", "D2"), ("D2", "D3"), ("D1", "D3")]:
                e1 = model.unit_emb(dom_ids[d1])[torch.tensor(perms[d1][anc_t], dtype=torch.long)]
                e2 = model.unit_emb(dom_ids[d2])[torch.tensor(perms[d2][anc_t], dtype=torch.long)]
                total_loss = total_loss + 0.5 * F.mse_loss(e1, e2)

        if shared_emb and ep in (100, 300, 600, 900, 1200):
            grads = {}
            for dom in ["D1", "D2", "D3"]:
                g = torch.autograd.grad(losses_by_dom[dom], model.emb.weight, retain_graph=True)[0].detach().cpu().numpy().ravel()
                grads[dom] = g
            for d1, d2 in [("D1", "D2"), ("D1", "D3"), ("D2", "D3")]:
                c = float(np.dot(grads[d1], grads[d2]) / (np.linalg.norm(grads[d1]) * np.linalg.norm(grads[d2]) + 1e-30))
                grad_cos_logs[f"{d1}_{d2}"].append(c)

        total_loss.backward()
        opt.step()
        sched.step()

    model.eval()
    accs = {}
    with torch.no_grad():
        for dom in ["D1", "D2", "D3"]:
            di = dom_ids[dom]
            a, b, op, c = te_data[dom]
            E = model.unit_emb(di)
            h = model.forward_vec(E[a], E[b], op)
            lg = model.logits_from_vec(h, di)
            accs[dom] = float((lg.argmax(dim=-1) == c).float().mean().item())
        E_true = {}
        for dom in ["D1", "D2", "D3"]:
            E_s = model.unit_emb(dom_ids[dom]).cpu().numpy().astype(np.float64)
            E_true[dom] = E_s[perms[dom]]
    return model, accs, E_true, grad_cos_logs


# ---------------------------------------------------------------------------
# 5. Bridges: C1 (Procrustes), B1 (LOO-CV Ridge), B2 (Regularized MLP)
# ---------------------------------------------------------------------------

def fit_procrustes(X: np.ndarray, Y: np.ndarray, centered_scaled: bool = True):
    if centered_scaled:
        mu_x = X.mean(axis=0)
        mu_y = Y.mean(axis=0)
        Xc = X - mu_x
        Yc = Y - mu_y
    else:
        mu_x = np.zeros(X.shape[1])
        mu_y = np.zeros(Y.shape[1])
        Xc, Yc = X, Y
    M = Xc.T @ Yc
    U, S, Vt = np.linalg.svd(M)
    R = U @ Vt
    if centered_scaled:
        s = float(np.sum(S) / (np.sum(Xc * Xc) + 1e-30))
    else:
        s = 1.0
    return s, R, mu_x, mu_y


def apply_procrustes(X: np.ndarray, params) -> np.ndarray:
    s, R, mu_x, mu_y = params
    return s * (X - mu_x) @ R + mu_y


def fit_ridge_loocv(X: np.ndarray, Y: np.ndarray):
    """Closed-form Ridge linear bridge with LOO-CV lambda selection (zero test peeking!)."""
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    n, d = Xc.shape
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Yc
    best_lam, best_err = 1.0, float("inf")
    for lam in np.logspace(-4, 3, 29):
        # Exact generalized/LOO error for ridge: sum || (y_i - y_hat_i) / (1 - H_ii) ||^2
        filt = s / (s * s + lam)
        H_diag = np.sum((U * ((s * filt)[None, :])) * U, axis=1)
        Y_hat = U @ (UtY * ((s * filt)[:, None]))
        resid = (Yc - Y_hat) / np.maximum(1.0 - H_diag[:, None], 1e-6)
        err = float(np.mean(resid * resid))
        if err < best_err:
            best_err = err
            best_lam = float(lam)
    W = (Vt.T * (s / (s * s + best_lam))[None, :]) @ UtY
    return W, mu_x, mu_y, best_lam


def apply_ridge(X: np.ndarray, params) -> np.ndarray:
    W, mu_x, mu_y, _ = params
    return (X - mu_x) @ W + mu_y


def fit_mlp_bridge(X: np.ndarray, Y: np.ndarray, seed: int = 0, hidden: int = 48, wd: float = 0.05, steps: int = 800):
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(D, hidden), nn.GELU(), nn.Linear(hidden, D))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(net(Xt), Yt)
        loss.backward()
        opt.step()
    net.eval()
    return net


def apply_mlp(X: np.ndarray, net: nn.Module) -> np.ndarray:
    with torch.no_grad():
        return net(torch.tensor(X, dtype=torch.float32)).numpy().astype(np.float64)


def nn_retrieval(Y_hat: np.ndarray, E_target_all: np.ndarray, true_ids: np.ndarray) -> float:
    yh = Y_hat / (np.linalg.norm(Y_hat, axis=1, keepdims=True) + 1e-30)
    et = E_target_all / (np.linalg.norm(E_target_all, axis=1, keepdims=True) + 1e-30)
    preds = np.argmax(yh @ et.T, axis=1)
    return float(np.mean(preds == true_ids))


def oracle_5fold_cv(E_i: np.ndarray, E_j: np.ndarray, rng: np.random.Generator) -> dict:
    order = rng.permutation(N)
    folds = np.array_split(order, 5)
    res = {"procrustes": [], "ridge": [], "mlp": []}
    for f in range(5):
        te = folds[f]
        tr = np.concatenate([folds[k] for k in range(5) if k != f])
        pr = fit_procrustes(E_i[tr], E_j[tr], True)
        res["procrustes"].append(nn_retrieval(apply_procrustes(E_i[te], pr), E_j, te))
        rg = fit_ridge_loocv(E_i[tr], E_j[tr])
        res["ridge"].append(nn_retrieval(apply_ridge(E_i[te], rg), E_j, te))
        ml = fit_mlp_bridge(E_i[tr], E_j[tr], seed=f)
        res["mlp"].append(nn_retrieval(apply_mlp(E_i[te], ml), E_j, te))
    return {k: float(np.mean(v)) for k, v in res.items()}


# ---------------------------------------------------------------------------
# 6. Stratified Cross-Domain Composition Eval (4 Disjoint Buckets!)
# ---------------------------------------------------------------------------

def eval_2step_buckets(org1, perm1, dom1, org2, perm2, dom2, bridge_fn, anchors_set, u_tr, rng, n_samples=1500):
    n_op1, fn1, _ = DOMAIN_OPS[dom1]
    n_op2, fn2, _ = DOMAIN_OPS[dom2]
    E1 = org1.unit_emb().detach().cpu().numpy().astype(np.float64)
    E2 = org2.unit_emb().detach().cpu().numpy().astype(np.float64)

    buckets = {"B1_anc_seen": [], "B2_anc_unseen": [], "B3_UNSEEN_unseen": []}
    buckets_disc = {"B1_anc_seen": [], "B2_anc_unseen": [], "B3_UNSEEN_unseen": []}

    for _ in range(n_samples * 4):
        if all(len(v) >= n_samples for v in buckets.values()):
            break
        op1 = int(rng.integers(n_op1))
        op2 = int(rng.integers(n_op2))
        a = int(rng.integers(N))
        b = int(rng.integers(N))
        c = int(rng.integers(N))
        x = int(fn1(op1, np.array([a]), np.array([b]))[0])
        y = int(fn2(op2, np.array([x]), np.array([c]))[0])
        s1 = (min(a, b), max(a, b)) in u_tr
        s2 = (min(x, c), max(x, c)) in u_tr
        if x in anchors_set and s1 and s2:
            bk = "B1_anc_seen"
        elif x in anchors_set and (not s1) and (not s2):
            bk = "B2_anc_unseen"
        elif (x not in anchors_set) and (not s1) and (not s2):
            bk = "B3_UNSEEN_unseen"
        else:
            continue
        if len(buckets[bk]) >= n_samples:
            continue

        with torch.no_grad():
            h1 = org1.forward_vec(
                torch.tensor(E1[perm1[a]], dtype=torch.float32).unsqueeze(0),
                torch.tensor(E1[perm1[b]], dtype=torch.float32).unsqueeze(0),
                torch.tensor([op1], dtype=torch.long),
            ).numpy().astype(np.float64)
            # Continuous latent handoff (NO argmax!)
            h2_in = bridge_fn(h1)
            h2_in_t = torch.tensor(h2_in / (np.linalg.norm(h2_in, axis=-1, keepdims=True) + 1e-30), dtype=torch.float32)
            h2_out = org2.forward_vec(
                h2_in_t,
                torch.tensor(E2[perm2[c]], dtype=torch.float32).unsqueeze(0),
                torch.tensor([op2], dtype=torch.long),
            )
            pred_c = int(org2.logits_from_vec(h2_out).argmax(dim=-1).item())
            buckets[bk].append(pred_c == int(perm2[y]))

            # Discrete round-trip (argmax -> lookup)
            x_hat_scr = int(org1.logits_from_vec(torch.tensor(h1, dtype=torch.float32)).argmax(dim=-1).item())
            x_hat_true = int(np.where(perm1 == x_hat_scr)[0][0])
            x_in_2 = bridge_fn(E1[perm1[x_hat_true]].reshape(1, -1))
            x_in_2_id = int(np.argmax((x_in_2 / (np.linalg.norm(x_in_2) + 1e-30)) @ (E2 / (np.linalg.norm(E2, axis=1, keepdims=True) + 1e-30)).T))
            h2d = org2.forward_vec(
                torch.tensor(E2[x_in_2_id], dtype=torch.float32).unsqueeze(0),
                torch.tensor(E2[perm2[c]], dtype=torch.float32).unsqueeze(0),
                torch.tensor([op2], dtype=torch.long),
            )
            pred_d = int(org2.logits_from_vec(h2d).argmax(dim=-1).item())
            buckets_disc[bk].append(pred_d == int(perm2[y]))

    return {
        "cont": {k: float(np.mean(v)) if v else None for k, v in buckets.items()},
        "disc": {k: float(np.mean(v)) if v else None for k, v in buckets_disc.items()},
        "counts": {k: len(v) for k, v in buckets.items()},
    }


def eval_3step_b4(org1, p1, org2, p2, org3, p3, b12_fn, b23_fn, anchors_set, rng, n_samples=800):
    E1 = org1.unit_emb().detach().cpu().numpy().astype(np.float64)
    E2 = org2.unit_emb().detach().cpu().numpy().astype(np.float64)
    E3 = org3.unit_emb().detach().cpu().numpy().astype(np.float64)
    cont_ok, disc_ok = [], []
    for _ in range(n_samples * 10):
        if len(cont_ok) >= n_samples:
            break
        op1, op2, op3 = int(rng.integers(3)), int(rng.integers(3)), int(rng.integers(4))
        a, b, c, d = [int(rng.integers(N)) for _ in range(4)]
        x1 = int(d1_op(op1, np.array([a]), np.array([b]))[0])
        x2 = int(d2_op(op2, np.array([x1]), np.array([c]))[0])
        if x1 in anchors_set or x2 in anchors_set:
            continue
        y = int(d3_op(op3, np.array([x2]), np.array([d]))[0])
        with torch.no_grad():
            h1 = org1.forward_vec(torch.tensor(E1[p1[a]], dtype=torch.float32)[None], torch.tensor(E1[p1[b]], dtype=torch.float32)[None], torch.tensor([op1])).numpy().astype(np.float64)
            in2 = b12_fn(h1); in2 /= (np.linalg.norm(in2, axis=-1, keepdims=True) + 1e-30)
            h2 = org2.forward_vec(torch.tensor(in2, dtype=torch.float32), torch.tensor(E2[p2[c]], dtype=torch.float32)[None], torch.tensor([op2])).numpy().astype(np.float64)
            in3 = b23_fn(h2); in3 /= (np.linalg.norm(in3, axis=-1, keepdims=True) + 1e-30)
            h3 = org3.forward_vec(torch.tensor(in3, dtype=torch.float32), torch.tensor(E3[p3[d]], dtype=torch.float32)[None], torch.tensor([op3]))
            cont_ok.append(int(org3.logits_from_vec(h3).argmax(-1).item()) == int(p3[y]))

            x1_s = int(org1.logits_from_vec(torch.tensor(h1, dtype=torch.float32)).argmax(-1).item())
            z1 = b12_fn(E1[x1_s][None]); z1 /= (np.linalg.norm(z1) + 1e-30)
            x1_2 = int(np.argmax(z1 @ (E2 / (np.linalg.norm(E2, axis=1, keepdims=True) + 1e-30)).T))
            h2d = org2.forward_vec(torch.tensor(E2[x1_2], dtype=torch.float32)[None], torch.tensor(E2[p2[c]], dtype=torch.float32)[None], torch.tensor([op2])).numpy().astype(np.float64)
            x2_s = int(org2.logits_from_vec(torch.tensor(h2d, dtype=torch.float32)).argmax(-1).item())
            z2 = b23_fn(E2[x2_s][None]); z2 /= (np.linalg.norm(z2) + 1e-30)
            x2_3 = int(np.argmax(z2 @ (E3 / (np.linalg.norm(E3, axis=1, keepdims=True) + 1e-30)).T))
            h3d = org3.forward_vec(torch.tensor(E3[x2_3], dtype=torch.float32)[None], torch.tensor(E3[p3[d]], dtype=torch.float32)[None], torch.tensor([op3]))
            disc_ok.append(int(org3.logits_from_vec(h3d).argmax(-1).item()) == int(p3[y]))
    return {"cont": float(np.mean(cont_ok)), "disc": float(np.mean(disc_ok)), "count": len(cont_ok)}


def eval_monolith_2step(mono, perms, dom1, dom2, anchors_set, u_tr, rng, n_samples=1500):
    op_off = {"D1": 0, "D2": 3, "D3": 6}
    di = {"D1": 0, "D2": 1, "D3": 2}
    n_op1, fn1, _ = DOMAIN_OPS[dom1]
    n_op2, fn2, _ = DOMAIN_OPS[dom2]
    E1 = mono.unit_emb(di[dom1]).detach()
    E2 = mono.unit_emb(di[dom2]).detach()
    b_cont = {"B3_UNSEEN_unseen": []}
    for _ in range(n_samples * 5):
        if len(b_cont["B3_UNSEEN_unseen"]) >= n_samples:
            break
        op1, op2 = int(rng.integers(n_op1)), int(rng.integers(n_op2))
        a, b, c = int(rng.integers(N)), int(rng.integers(N)), int(rng.integers(N))
        x = int(fn1(op1, np.array([a]), np.array([b]))[0])
        if x in anchors_set:
            continue
        if (min(a, b), max(a, b)) in u_tr or (min(x, c), max(x, c)) in u_tr:
            continue
        y = int(fn2(op2, np.array([x]), np.array([c]))[0])
        with torch.no_grad():
            h1 = mono.forward_vec(E1[perms[dom1][a]][None], E1[perms[dom1][b]][None], torch.tensor([op1 + op_off[dom1]]))
            h2 = mono.forward_vec(h1, E2[perms[dom2][c]][None], torch.tensor([op2 + op_off[dom2]]))
            pred = int(mono.logits_from_vec(h2, di[dom2]).argmax(-1).item())
            b_cont["B3_UNSEEN_unseen"].append(pred == int(perms[dom2][y]))
    return float(np.mean(b_cont["B3_UNSEEN_unseen"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="/root/vibethinker-lab/task2_n1.json")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)

    # 0B self-test
    run_0b_selftest()

    # Exact splits
    tr_pairs, te_pairs, u_tr, u_te = make_unordered_split(N, 0.60, seed=args.seed)
    anchors = np.sort(rng.choice(N, size=32, replace=False))
    unseen = np.array([i for i in range(N) if i not in set(anchors.tolist())], dtype=np.int64)
    assert len(set(anchors) & set(unseen)) == 0
    anchors_set = set(anchors.tolist())

    # Scrambled independent IDs per organ!
    perms = {d: rng.permutation(N) for d in ["D1", "D2", "D3"]}
    perms_pos = {d: rng.permutation(N) for d in ["D1", "D2", "D3"]}
    perms_shared = {d: np.arange(N) for d in ["D1", "D2", "D3"]}

    # 1. Train 3 specialist organs + 3 same-geometry positive-control twins
    print("\n=== TRAINING 3 SPECIALIST ORGANS + 3 POSITIVE-CONTROL TWINS ===", flush=True)
    orgs, org_acc, org_ops, E_true, org_sha = {}, {}, {}, {}, {}
    orgs2, org2_acc, E_true2 = {}, {}, {}
    for i, dom in enumerate(["D1", "D2", "D3"]):
        m, acc, po, et = train_specialist(dom, tr_pairs, te_pairs, perms[dom], seed=args.seed + 10 * i)
        orgs[dom], org_acc[dom], org_ops[dom], E_true[dom] = m, acc, po, et
        raw_bytes = b"".join(p.detach().cpu().numpy().tobytes() for p in m.parameters())
        org_sha[dom] = hashlib.sha256(raw_bytes).hexdigest()[:12]
        gm = geometry_metrics(et, rng)
        print(f"  {dom}: acc={acc:.4f} ops={ {k: round(v,3) for k,v in po.items()} } | erank={gm['erank_sv']:.2f} FWHT1={gm['fwht_deg1']:.3f}(null {gm['null_fwht_deg1']:.3f}) DFT1={gm['dft1_f1']:.3f}(null {gm['null_dft1_f1']:.3f}) DFT2={gm['dft2_f1']:.3f}(null {gm['null_dft2_f1']:.3f})", flush=True)

        m2, acc2, _, et2 = train_specialist(dom, tr_pairs, te_pairs, perms_pos[dom], seed=args.seed + 100 + 10 * i)
        orgs2[dom], org2_acc[dom], E_true2[dom] = m2, acc2, et2

    # 2. Train Model A-Shared and Model A-Scrambled
    print("\n=== TRAINING MODEL A-SHARED & A-SCRAMBLED ===", flush=True)
    a_sh, a_sh_acc, a_sh_E, gcos = train_monolith(True, tr_pairs, te_pairs, perms_shared, anchors, seed=args.seed + 500)
    a_sc, a_sc_acc, a_sc_E, _ = train_monolith(False, tr_pairs, te_pairs, perms, anchors, seed=args.seed + 600)
    gm_ash = geometry_metrics(a_sh_E["D1"], rng)
    print(f"  A-Shared   params={count_params(a_sh)} accs={ {k: round(v,4) for k,v in a_sh_acc.items()} } | sharedE: FWHT1={gm_ash['fwht_deg1']:.3f} DFT1={gm_ash['dft1_f1']:.3f} DFT2={gm_ash['dft2_f1']:.3f}")
    print(f"  A-Shared   grad cosines (ep 100..1200): { {k: [round(x,3) for x in v] for k,v in gcos.items()} }")
    print(f"  A-Scrambled params={count_params(a_sc)} accs={ {k: round(v,4) for k,v in a_sc_acc.items()} }")
    tot_spec_params = sum(count_params(orgs[d]) for d in ["D1", "D2", "D3"])
    print(f"  3 Frozen Specialists total params={tot_spec_params} (each: {[count_params(orgs[d]) for d in ['D1','D2','D3']]})")

    # 3. Same-Geometry Positive Control (n_anchors = 32, unseen = 32)
    print("\n=== POSITIVE CONTROL: SAME-GEOMETRY ALIGNMENT (n_anchors=32, 32 UNSEEN) ===", flush=True)
    pos_ctrl = {}
    for dom in ["D1", "D2", "D3"]:
        pr_cs = fit_procrustes(E_true[dom][anchors], E_true2[dom][anchors], True)
        pr_raw = fit_procrustes(E_true[dom][anchors], E_true2[dom][anchors], False)
        rg = fit_ridge_loocv(E_true[dom][anchors], E_true2[dom][anchors])
        ml = fit_mlp_bridge(E_true[dom][anchors], E_true2[dom][anchors], seed=args.seed)
        r_cs = nn_retrieval(apply_procrustes(E_true[dom][unseen], pr_cs), E_true2[dom], unseen)
        r_raw = nn_retrieval(apply_procrustes(E_true[dom][unseen], pr_raw), E_true2[dom], unseen)
        r_rg = nn_retrieval(apply_ridge(E_true[dom][unseen], rg), E_true2[dom], unseen)
        r_ml = nn_retrieval(apply_mlp(E_true[dom][unseen], ml), E_true2[dom], unseen)
        pos_ctrl[dom] = {"C1_cs": r_cs, "C1_s1": r_raw, "B1_ridge": r_rg, "B2_mlp": r_ml, "ridge_lam": rg[3]}
        print(f"  {dom}_s1<->{dom}_s2: C1(cs)={r_cs:.3f}  C1(s=1)={r_raw:.3f}  B1(ridge)={r_rg:.3f}  B2(mlp)={r_ml:.3f}", flush=True)

    # 4. Oracle 5-Fold CV Diagnostic Across Different Domains
    print("\n=== ORACLE 5-FOLD CV: CROSS-DOMAIN ISOMETRY DIAGNOSTIC ===", flush=True)
    oracle = {}
    for d1, d2 in [("D1", "D2"), ("D2", "D3"), ("D1", "D3")]:
        ov = oracle_5fold_cv(E_true[d1], E_true[d2], rng)
        oracle[f"{d1}->{d2}"] = ov
        print(f"  {d1}->{d2}: procrustes={ov['procrustes']:.3f}  ridge={ov['ridge']:.3f}  mlp={ov['mlp']:.3f}  (chance=0.016)", flush=True)

    # 5. Anchor-Limited (n_anchors = 32) Cross-Domain Retrieval & 2-Step / 3-Step Composition
    print("\n=== CROSS-DOMAIN BRIDGES (n_anchors=32, 32 UNSEEN, BUCKET 3 = PRIMARY) ===", flush=True)
    bridge_results = {}
    bridge_fns = {}
    for d1, d2 in [("D1", "D2"), ("D2", "D3"), ("D1", "D3")]:
        X_a, Y_a = E_true[d1][anchors], E_true[d2][anchors]
        X_u = E_true[d1][unseen]
        pr_cs = fit_procrustes(X_a, Y_a, True)
        pr_raw = fit_procrustes(X_a, Y_a, False)
        rg = fit_ridge_loocv(X_a, Y_a)
        ml = fit_mlp_bridge(X_a, Y_a, seed=args.seed)

        pair_res = {}
        for mname, fn in [
            ("C1_procrustes_cs", lambda x, p=pr_cs: apply_procrustes(x, p)),
            ("C1_procrustes_s1", lambda x, p=pr_raw: apply_procrustes(x, p)),
            ("B1_ridge_loocv", lambda x, p=rg: apply_ridge(x, p)),
            ("B2_mlp_reg", lambda x, p=ml: apply_mlp(x, p)),
        ]:
            ret = nn_retrieval(fn(X_u), E_true[d2], unseen)
            b_ev = eval_2step_buckets(orgs[d1], perms[d1], d1, orgs[d2], perms[d2], d2, fn, anchors_set, u_tr, rng, n_samples=1000)
            pair_res[mname] = {"unseen_retrieval": ret, "buckets": b_ev}
            bridge_fns[(d1, d2, mname)] = fn
            print(f"  {d1}->{d2} {mname:18s}: ret={ret:.3f} | B3_cont={b_ev['cont']['B3_UNSEEN_unseen']:.3f} B3_disc={b_ev['disc']['B3_UNSEEN_unseen']:.3f} | B1_cont={b_ev['cont']['B1_anc_seen']:.3f}", flush=True)

        # Model A-Shared & A-Scrambled upper bounds
        ash_b3 = eval_monolith_2step(a_sh, perms_shared, d1, d2, anchors_set, u_tr, rng, 1000)
        asc_b3 = eval_monolith_2step(a_sc, perms, d1, d2, anchors_set, u_tr, rng, 1000)
        pair_res["A_shared_B3_cont"] = ash_b3
        pair_res["A_scrambled_B3_cont"] = asc_b3
        print(f"  {d1}->{d2} A-Shared B3_cont={ash_b3:.3f} | A-Scrambled B3_cont={asc_b3:.3f}", flush=True)
        bridge_results[f"{d1}->{d2}"] = pair_res

    # 6. 3-Step Bucket 4 (D1 -> D2 -> D3, x1 & x2 both UNSEEN)
    print("\n=== 3-STEP BUCKET 4 (D1->D2->D3, x1 & x2 BOTH UNSEEN) ===", flush=True)
    b4 = {}
    for mname in ["C1_procrustes_cs", "B1_ridge_loocv", "B2_mlp_reg"]:
        r = eval_3step_b4(orgs["D1"], perms["D1"], orgs["D2"], perms["D2"], orgs["D3"], perms["D3"],
                          bridge_fns[("D1", "D2", mname)], bridge_fns[("D2", "D3", mname)], anchors_set, rng, 600)
        b4[mname] = r
        print(f"  {mname:18s}: cont={r['cont']:.3f}  disc={r['disc']:.3f}  (n={r['count']})")

    # Verify zero weight drift on frozen organs
    for dom in ["D1", "D2", "D3"]:
        raw_now = b"".join(p.detach().cpu().numpy().tobytes() for p in orgs[dom].parameters())
        assert hashlib.sha256(raw_now).hexdigest()[:12] == org_sha[dom], f"Frozen drift on {dom}!"
    print("\n  [PASS] Zero weight drift verified on all 3 frozen organs (SHA-256 exact)")

    out = {
        "seed": args.seed,
        "params": {
            "A_shared": count_params(a_sh),
            "A_scrambled": count_params(a_sc),
            "specialists_total": tot_spec_params,
            "specialists_each": {d: count_params(orgs[d]) for d in ["D1", "D2", "D3"]},
        },
        "single_domain_acc": {"specialists": org_acc, "specialist_ops": org_ops, "A_shared": a_sh_acc, "A_scrambled": a_sc_acc},
        "A_shared_grad_cos": gcos,
        "geometry": {d: geometry_metrics(E_true[d], rng) for d in ["D1", "D2", "D3"]},
        "geometry_A_shared_E": geometry_metrics(a_sh_E["D1"], rng),
        "positive_control": pos_ctrl,
        "oracle_5fold_cv": oracle,
        "cross_domain_bridges": bridge_results,
        "bucket4_3step": b4,
        "elapsed_s": time.time() - t0,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nTASK2_N1_DONE elapsed={out['elapsed_s']:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
