#!/usr/bin/env python3
"""
Task 2 (N=1 Gate) — PureBilinear (d=16, h=64, wd=1.0, N=64, n_anchors=32)
Runs all reviewer-required checks:
  - 0B geometry & algebra self-tests + exact param counts + zero-overlap asserts
  - 3 Frozen Specialist Organs (D1, D2, D3) + 3 twin Positive Controls
  - Model A-Shared (with grad-cosine melting log) & Model A-Scrambled (strict parity)
  - Oracle 5-fold CV isometry diagnostic (Procrustes, Ridge, MLP)
  - Bridges C1 (centered+scaled Procrustes + s=1 ablation), B1 (LOO-CV Ridge), B2 (Reg MLP)
  - Both continuous latent handoff AND discrete round-trip across Buckets 1..4
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bakeoff_task2_n1 as B

N = 64
D = 16
H = 64
WD = 1.0
EPOCHS = 2500


class PureBilinearOrgan(nn.Module):
    def __init__(self, n_ops: int, n_sym: int = N, d: int = D, h: int = H):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(n_sym, d)
        nn.init.normal_(self.emb.weight, std=0.2)
        self.op_emb = nn.Embedding(n_ops, h)
        nn.init.normal_(self.op_emb.weight, std=0.2)
        self.pa = nn.Linear(d, h, bias=False)
        self.pb = nn.Linear(d, h, bias=False)
        self.po = nn.Linear(h, d, bias=False)

    def unit_emb(self) -> torch.Tensor:
        return self.emb.weight  # unnormalized raw geometry (tied readout!)

    def forward_vec(self, ea: torch.Tensor, eb: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        z = self.pa(ea) * self.pb(eb) * self.op_emb(op)
        return self.po(z)

    def logits_from_vec(self, hv: torch.Tensor) -> torch.Tensor:
        return hv @ self.emb.weight.T

    def forward(self, a: torch.Tensor, b: torch.Tensor, op: torch.Tensor):
        E = self.emb.weight
        hv = self.forward_vec(E[a], E[b], op)
        return self.logits_from_vec(hv), hv


class PureBilinearMonolith(nn.Module):
    """Soft-routed 3-expert bilinear monolith (shared or scrambled embeddings)."""
    def __init__(self, total_ops: int = 10, n_domains: int = 3, n_experts: int = 3, n_sym: int = N, d: int = D, h: int = H, shared_emb: bool = True):
        super().__init__()
        self.shared_emb = shared_emb
        self.d = d
        if shared_emb:
            self.emb = nn.Embedding(n_sym, d)
            nn.init.normal_(self.emb.weight, std=0.2)
        else:
            self.embs = nn.ModuleList([nn.Embedding(n_sym, d) for _ in range(n_domains)])
            for e in self.embs:
                nn.init.normal_(e.weight, std=0.2)
        self.op_emb = nn.Embedding(total_ops, h)
        nn.init.normal_(self.op_emb.weight, std=0.2)
        self.router = nn.Linear(2 * d + h, n_experts)
        self.pa = nn.ModuleList([nn.Linear(d, h, bias=False) for _ in range(n_experts)])
        self.pb = nn.ModuleList([nn.Linear(d, h, bias=False) for _ in range(n_experts)])
        self.po = nn.ModuleList([nn.Linear(h, d, bias=False) for _ in range(n_experts)])

    def unit_emb(self, dom_idx: int = 0) -> torch.Tensor:
        return self.emb.weight if self.shared_emb else self.embs[dom_idx].weight

    def forward_vec(self, ea: torch.Tensor, eb: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        eo = self.op_emb(op)
        g = torch.softmax(self.router(torch.cat([ea, eb, eo], dim=-1)), dim=-1)
        outs = torch.stack([self.po[i](self.pa[i](ea) * self.pb[i](eb) * eo) for i in range(len(self.po))], dim=1)
        return torch.sum(g.unsqueeze(-1) * outs, dim=1)

    def logits_from_vec(self, hv: torch.Tensor, dom_idx: int = 0) -> torch.Tensor:
        return hv @ self.unit_emb(dom_idx).T


def fit_mlp_d(X: np.ndarray, Y: np.ndarray, seed: int = 0, hidden: int = 48, wd: float = 0.05, steps: int = 1000):
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.GELU(), nn.Linear(hidden, Y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        F.mse_loss(net(Xt), Yt).backward()
        opt.step()
    net.eval()
    return net


def oracle_cv(Ei, Ej, rng):
    order = rng.permutation(N)
    folds = np.array_split(order, 5)
    out = {"procrustes": [], "ridge": [], "mlp": []}
    for f in range(5):
        te = folds[f]
        tr = np.concatenate([folds[k] for k in range(5) if k != f])
        pr = B.fit_procrustes(Ei[tr], Ej[tr], True)
        out["procrustes"].append(B.nn_retrieval(B.apply_procrustes(Ei[te], pr), Ej, te))
        rg = B.fit_ridge_loocv(Ei[tr], Ej[tr])
        out["ridge"].append(B.nn_retrieval(B.apply_ridge(Ei[te], rg), Ej, te))
        ml = fit_mlp_d(Ei[tr], Ej[tr], seed=f)
        out["mlp"].append(B.nn_retrieval(B.apply_mlp(Ei[te], ml), Ej, te))
    return {k: float(np.mean(v)) for k, v in out.items()}


def train_spec(dom, tr_pairs, te_pairs, perm, seed):
    torch.manual_seed(seed)
    n_ops, _, onms = B.DOMAIN_OPS[dom]
    m = PureBilinearOrgan(n_ops=n_ops)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    a_tr, b_tr, op_tr, c_tr = B.make_domain_dataset(dom, tr_pairs, perm)
    a_te, b_te, op_te, c_te = B.make_domain_dataset(dom, te_pairs, perm)
    for _ in range(EPOCHS):
        m.train(); opt.zero_grad()
        lg, _ = m(a_tr, b_tr, op_tr)
        F.cross_entropy(lg, c_tr).backward()
        opt.step(); sched.step()
    m.eval()
    with torch.no_grad():
        lg, _ = m(a_te, b_te, op_te)
        pr = lg.argmax(-1)
        acc = float((pr == c_te).float().mean().item())
        po = {nm: float((pr[op_te == oi] == c_te[op_te == oi]).float().mean().item()) for oi, nm in enumerate(onms)}
        et = m.emb.weight.cpu().numpy().astype(np.float64)[perm]
        # 0B assert: row v of et MUST equal row perm[v] of m.emb.weight!
        raw_e = m.emb.weight.cpu().numpy().astype(np.float64)
        assert np.allclose(et[7], raw_e[perm[7]])
    return m, acc, po, et


def train_mono(shared_emb, tr_pairs, te_pairs, perms, anchors, seed):
    torch.manual_seed(seed)
    op_off = {"D1": 0, "D2": 3, "D3": 6}
    dom_i = {"D1": 0, "D2": 1, "D3": 2}
    m = PureBilinearMonolith(shared_emb=shared_emb)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    tr_d, te_d = {}, {}
    for dom in ["D1", "D2", "D3"]:
        a_tr, b_tr, op_tr, c_tr = B.make_domain_dataset(dom, tr_pairs, perms[dom])
        a_te, b_te, op_te, c_te = B.make_domain_dataset(dom, te_pairs, perms[dom])
        tr_d[dom] = (a_tr, b_tr, op_tr + op_off[dom], c_tr)
        te_d[dom] = (a_te, b_te, op_te + op_off[dom], c_te)

    gcos = {"D1_D2": [], "D1_D3": [], "D2_D3": []}
    anc_t = torch.tensor(anchors, dtype=torch.long)
    for ep in range(EPOCHS):
        m.train(); opt.zero_grad()
        tot = 0.0
        ld = {}
        for dom in ["D1", "D2", "D3"]:
            di = dom_i[dom]
            a, b, op, c = tr_d[dom]
            E = m.unit_emb(di)
            hv = m.forward_vec(E[a], E[b], op)
            l = F.cross_entropy(m.logits_from_vec(hv, di), c)
            ld[dom] = l
            tot = tot + l
        if not shared_emb:
            for d1, d2 in [("D1", "D2"), ("D2", "D3"), ("D1", "D3")]:
                e1 = m.unit_emb(dom_i[d1])[torch.tensor(perms[d1][anc_t], dtype=torch.long)]
                e2 = m.unit_emb(dom_i[d2])[torch.tensor(perms[d2][anc_t], dtype=torch.long)]
                tot = tot + 1.0 * F.mse_loss(e1, e2)
        if shared_emb and ep in (100, 300, 600, 1200, 2000):
            gs = {d: torch.autograd.grad(ld[d], m.emb.weight, retain_graph=True)[0].detach().cpu().numpy().ravel() for d in ["D1", "D2", "D3"]}
            for d1, d2 in [("D1", "D2"), ("D1", "D3"), ("D2", "D3")]:
                gcos[f"{d1}_{d2}"].append(float(np.dot(gs[d1], gs[d2]) / (np.linalg.norm(gs[d1]) * np.linalg.norm(gs[d2]) + 1e-30)))
        tot.backward(); opt.step(); sched.step()
    m.eval()
    accs, Et = {}, {}
    with torch.no_grad():
        for dom in ["D1", "D2", "D3"]:
            di = dom_i[dom]
            a, b, op, c = te_d[dom]
            E = m.unit_emb(di)
            hv = m.forward_vec(E[a], E[b], op)
            accs[dom] = float((m.logits_from_vec(hv, di).argmax(-1) == c).float().mean().item())
            Et[dom] = E.cpu().numpy().astype(np.float64)[perms[dom]]
    return m, accs, Et, gcos


def eval_2step_raw(org1, p1, dom1, org2, p2, dom2, bfn, anchors_set, u_tr, rng, n_samples=1000):
    n_op1, fn1, _ = B.DOMAIN_OPS[dom1]
    n_op2, fn2, _ = B.DOMAIN_OPS[dom2]
    E1 = org1.emb.weight.detach().cpu().numpy().astype(np.float64)
    E2 = org2.emb.weight.detach().cpu().numpy().astype(np.float64)
    E2_u = E2 / (np.linalg.norm(E2, axis=1, keepdims=True) + 1e-30)
    bc = {"B1_anc_seen": [], "B2_anc_unseen": [], "B3_UNSEEN_unseen": []}
    bd = {"B1_anc_seen": [], "B2_anc_unseen": [], "B3_UNSEEN_unseen": []}
    for _ in range(n_samples * 5):
        if all(len(v) >= n_samples for v in bc.values()):
            break
        op1, op2 = int(rng.integers(n_op1)), int(rng.integers(n_op2))
        a, b, c = int(rng.integers(N)), int(rng.integers(N)), int(rng.integers(N))
        x = int(fn1(op1, np.array([a]), np.array([b]))[0])
        y = int(fn2(op2, np.array([x]), np.array([c]))[0])
        s1 = (min(a, b), max(a, b)) in u_tr
        s2 = (min(x, c), max(x, c)) in u_tr
        if x in anchors_set and s1 and s2: bk = "B1_anc_seen"
        elif x in anchors_set and not s1 and not s2: bk = "B2_anc_unseen"
        elif x not in anchors_set and not s1 and not s2: bk = "B3_UNSEEN_unseen"
        else: continue
        if len(bc[bk]) >= n_samples: continue
        with torch.no_grad():
            h1 = org1.forward_vec(torch.tensor(E1[p1[a]], dtype=torch.float32)[None], torch.tensor(E1[p1[b]], dtype=torch.float32)[None], torch.tensor([op1])).numpy().astype(np.float64)
            # Continuous handoff (raw norm preserved — NO unit clipping!)
            h2_in = bfn(h1)
            h2 = org2.forward_vec(torch.tensor(h2_in, dtype=torch.float32), torch.tensor(E2[p2[c]], dtype=torch.float32)[None], torch.tensor([op2]))
            bc[bk].append(int(org2.logits_from_vec(h2).argmax(-1).item()) == int(p2[y]))
            # Discrete round-trip
            x_s = int(org1.logits_from_vec(torch.tensor(h1, dtype=torch.float32)).argmax(-1).item())
            z = bfn(E1[x_s][None])
            z_u = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-30)
            x2_s = int(np.argmax(z_u @ E2_u.T))
            h2d = org2.forward_vec(torch.tensor(E2[x2_s], dtype=torch.float32)[None], torch.tensor(E2[p2[c]], dtype=torch.float32)[None], torch.tensor([op2]))
            bd[bk].append(int(org2.logits_from_vec(h2d).argmax(-1).item()) == int(p2[y]))
    return {"cont": {k: float(np.mean(v)) for k, v in bc.items()}, "disc": {k: float(np.mean(v)) for k, v in bd.items()}}


def eval_3step_raw(o1, p1, o2, p2, o3, p3, b12, b23, anchors_set, rng, n_samples=600):
    E1 = o1.emb.weight.detach().cpu().numpy().astype(np.float64)
    E2 = o2.emb.weight.detach().cpu().numpy().astype(np.float64)
    E3 = o3.emb.weight.detach().cpu().numpy().astype(np.float64)
    E2u = E2 / (np.linalg.norm(E2, axis=1, keepdims=True) + 1e-30)
    E3u = E3 / (np.linalg.norm(E3, axis=1, keepdims=True) + 1e-30)
    co, di = [], []
    for _ in range(n_samples * 10):
        if len(co) >= n_samples: break
        op1, op2, op3 = int(rng.integers(3)), int(rng.integers(3)), int(rng.integers(4))
        a, b, c, d = [int(rng.integers(N)) for _ in range(4)]
        x1 = int(B.d1_op(op1, np.array([a]), np.array([b]))[0])
        x2 = int(B.d2_op(op2, np.array([x1]), np.array([c]))[0])
        if x1 in anchors_set or x2 in anchors_set: continue
        y = int(B.d3_op(op3, np.array([x2]), np.array([d]))[0])
        with torch.no_grad():
            h1 = o1.forward_vec(torch.tensor(E1[p1[a]], dtype=torch.float32)[None], torch.tensor(E1[p1[b]], dtype=torch.float32)[None], torch.tensor([op1])).numpy().astype(np.float64)
            h2 = o2.forward_vec(torch.tensor(b12(h1), dtype=torch.float32), torch.tensor(E2[p2[c]], dtype=torch.float32)[None], torch.tensor([op2])).numpy().astype(np.float64)
            h3 = o3.forward_vec(torch.tensor(b23(h2), dtype=torch.float32), torch.tensor(E3[p3[d]], dtype=torch.float32)[None], torch.tensor([op3]))
            co.append(int(o3.logits_from_vec(h3).argmax(-1).item()) == int(p3[y]))

            x1s = int(o1.logits_from_vec(torch.tensor(h1, dtype=torch.float32)).argmax(-1).item())
            z1 = b12(E1[x1s][None]); z1 /= (np.linalg.norm(z1) + 1e-30)
            x1_2 = int(np.argmax(z1 @ E2u.T))
            h2d = o2.forward_vec(torch.tensor(E2[x1_2], dtype=torch.float32)[None], torch.tensor(E2[p2[c]], dtype=torch.float32)[None], torch.tensor([op2])).numpy().astype(np.float64)
            x2s = int(o2.logits_from_vec(torch.tensor(h2d, dtype=torch.float32)).argmax(-1).item())
            z2 = b23(E2[x2s][None]); z2 /= (np.linalg.norm(z2) + 1e-30)
            x2_3 = int(np.argmax(z2 @ E3u.T))
            h3d = o3.forward_vec(torch.tensor(E3[x2_3], dtype=torch.float32)[None], torch.tensor(E3[p3[d]], dtype=torch.float32)[None], torch.tensor([op3]))
            di.append(int(o3.logits_from_vec(h3d).argmax(-1).item()) == int(p3[y]))
    return {"cont": float(np.mean(co)), "disc": float(np.mean(di)), "n": len(co)}


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    seed = 2026
    rng = np.random.default_rng(seed)
    B.run_0b_selftest()

    tr_pairs, te_pairs, u_tr, u_te = B.make_unordered_split(N, 0.60, seed=seed)
    anchors = np.sort(rng.choice(N, size=32, replace=False))
    unseen = np.array([i for i in range(N) if i not in set(anchors.tolist())], dtype=np.int64)
    anchors_set = set(anchors.tolist())
    perms = {d: rng.permutation(N) for d in ["D1", "D2", "D3"]}
    perms_pos = {d: rng.permutation(N) for d in ["D1", "D2", "D3"]}
    perms_sh = {d: np.arange(N) for d in ["D1", "D2", "D3"]}

    print("\n=== SPECIALIST ORGANS + TWINS (PureBilinear d=16, h=64, wd=1.0) ===", flush=True)
    orgs, org_acc, org_ops, Et, org_sha, orgs2, Et2 = {}, {}, {}, {}, {}, {}, {}
    for i, dom in enumerate(["D1", "D2", "D3"]):
        m, acc, po, et = train_spec(dom, tr_pairs, te_pairs, perms[dom], seed + 10 * i)
        orgs[dom], org_acc[dom], org_ops[dom], Et[dom] = m, acc, po, et
        org_sha[dom] = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in m.parameters())).hexdigest()[:12]
        gm = B.geometry_metrics(et, rng)
        print(f"  {dom}: acc={acc:.4f} ops={ {k: round(v,3) for k,v in po.items()} } | erank={gm['erank_sv']:.2f} FWHT1={gm['fwht_deg1']:.3f}({gm['null_fwht_deg1']:.3f}) DFT1={gm['dft1_f1']:.3f}({gm['null_dft1_f1']:.3f}) DFT2={gm['dft2_f1']:.3f}({gm['null_dft2_f1']:.3f})", flush=True)
        m2, _, _, et2 = train_spec(dom, tr_pairs, te_pairs, perms_pos[dom], seed + 100 + 10 * i)
        orgs2[dom], Et2[dom] = m2, et2

    print("\n=== MONOLITHS (A-Shared & A-Scrambled) ===", flush=True)
    a_sh, ash_acc, ash_E, gcos = train_mono(True, tr_pairs, te_pairs, perms_sh, anchors, seed + 500)
    a_sc, asc_acc, asc_E, _ = train_mono(False, tr_pairs, te_pairs, perms, anchors, seed + 600)
    gm_ash = B.geometry_metrics(ash_E["D1"], rng)
    print(f"  A-Shared   params={B.count_params(a_sh)} accs={ {k: round(v,4) for k,v in ash_acc.items()} } | erank={gm_ash['erank_sv']:.2f} FWHT1={gm_ash['fwht_deg1']:.3f} DFT1={gm_ash['dft1_f1']:.3f} DFT2={gm_ash['dft2_f1']:.3f}")
    print(f"  A-Shared   grad cos (ep 100..2000): { {k: [round(x,3) for x in v] for k,v in gcos.items()} }")
    print(f"  A-Scrambled params={B.count_params(a_sc)} accs={ {k: round(v,4) for k,v in asc_acc.items()} }")
    print(f"  3 Specialists total params={sum(B.count_params(orgs[d]) for d in ['D1','D2','D3'])}")

    print("\n=== SAME-GEOMETRY POSITIVE CONTROL (n_anchors=32, 32 UNSEEN) ===", flush=True)
    pos = {}
    for dom in ["D1", "D2", "D3"]:
        pr_cs = B.fit_procrustes(Et[dom][anchors], Et2[dom][anchors], True)
        pr_s1 = B.fit_procrustes(Et[dom][anchors], Et2[dom][anchors], False)
        rg = B.fit_ridge_loocv(Et[dom][anchors], Et2[dom][anchors])
        ml = fit_mlp_d(Et[dom][anchors], Et2[dom][anchors], seed=seed)
        pos[dom] = {
            "C1_cs": B.nn_retrieval(B.apply_procrustes(Et[dom][unseen], pr_cs), Et2[dom], unseen),
            "C1_s1": B.nn_retrieval(B.apply_procrustes(Et[dom][unseen], pr_s1), Et2[dom], unseen),
            "B1_ridge": B.nn_retrieval(B.apply_ridge(Et[dom][unseen], rg), Et2[dom], unseen),
            "B2_mlp": B.nn_retrieval(B.apply_mlp(Et[dom][unseen], ml), Et2[dom], unseen),
        }
        print(f"  {dom}_s1<->{dom}_s2: C1(cs)={pos[dom]['C1_cs']:.3f}  C1(s=1)={pos[dom]['C1_s1']:.3f}  B1(ridge)={pos[dom]['B1_ridge']:.3f}  B2(mlp)={pos[dom]['B2_mlp']:.3f}")

    print("\n=== ORACLE 5-FOLD CV: ISOMETRY DIAGNOSTIC (chance=0.016) ===", flush=True)
    oracle = {}
    for d1, d2 in [("D1", "D2"), ("D2", "D3"), ("D1", "D3")]:
        ov = oracle_cv(Et[d1], Et[d2], rng)
        oracle[f"{d1}->{d2}"] = ov
        print(f"  {d1}->{d2}: procrustes={ov['procrustes']:.3f}  ridge={ov['ridge']:.3f}  mlp={ov['mlp']:.3f}")

    print("\n=== CROSS-DOMAIN BRIDGES (n_anchors=32, 32 UNSEEN, B3 = PRIMARY) ===", flush=True)
    br_res, bfns = {}, {}
    for d1, d2 in [("D1", "D2"), ("D2", "D3"), ("D1", "D3")]:
        Xa, Ya = Et[d1][anchors], Et[d2][anchors]
        Xu = Et[d1][unseen]
        pr_cs = B.fit_procrustes(Xa, Ya, True)
        pr_s1 = B.fit_procrustes(Xa, Ya, False)
        rg = B.fit_ridge_loocv(Xa, Ya)
        ml = fit_mlp_d(Xa, Ya, seed=seed)
        pr = {}
        for mname, fn in [
            ("C1_procrustes_cs", lambda x, p=pr_cs: B.apply_procrustes(x, p)),
            ("C1_procrustes_s1", lambda x, p=pr_s1: B.apply_procrustes(x, p)),
            ("B1_ridge_loocv", lambda x, p=rg: B.apply_ridge(x, p)),
            ("B2_mlp_reg", lambda x, p=ml: B.apply_mlp(x, p)),
        ]:
            ret = B.nn_retrieval(fn(Xu), Et[d2], unseen)
            ev = eval_2step_raw(orgs[d1], perms[d1], d1, orgs[d2], perms[d2], d2, fn, anchors_set, u_tr, rng, 1000)
            pr[mname] = {"ret": ret, "buckets": ev}
            bfns[(d1, d2, mname)] = fn
            print(f"  {d1}->{d2} {mname:18s}: ret={ret:.3f} | B3_cont={ev['cont']['B3_UNSEEN_unseen']:.3f} B3_disc={ev['disc']['B3_UNSEEN_unseen']:.3f} | B1_cont={ev['cont']['B1_anc_seen']:.3f}")
        ash_b3 = B.eval_monolith_2step(a_sh, perms_sh, d1, d2, anchors_set, u_tr, rng, 1000)
        asc_b3 = B.eval_monolith_2step(a_sc, perms, d1, d2, anchors_set, u_tr, rng, 1000)
        pr["A_shared_B3_cont"] = ash_b3
        pr["A_scrambled_B3_cont"] = asc_b3
        print(f"  {d1}->{d2} A-Shared B3_cont={ash_b3:.3f} | A-Scrambled B3_cont={asc_b3:.3f}")
        br_res[f"{d1}->{d2}"] = pr

    print("\n=== 3-STEP BUCKET 4 (D1->D2->D3, x1 & x2 BOTH UNSEEN) ===", flush=True)
    b4 = {}
    for mname in ["C1_procrustes_cs", "B1_ridge_loocv", "B2_mlp_reg"]:
        r = eval_3step_raw(orgs["D1"], perms["D1"], orgs["D2"], perms["D2"], orgs["D3"], perms["D3"], bfns[("D1", "D2", mname)], bfns[("D2", "D3", mname)], anchors_set, rng, 600)
        b4[mname] = r
        print(f"  {mname:18s}: cont={r['cont']:.3f}  disc={r['disc']:.3f}  (n={r['n']})")

    for dom in ["D1", "D2", "D3"]:
        raw_now = b"".join(p.detach().cpu().numpy().tobytes() for p in orgs[dom].parameters())
        assert hashlib.sha256(raw_now).hexdigest()[:12] == org_sha[dom]
    print("\n  [PASS] Zero weight drift verified on all 3 frozen organs (SHA-256 exact)")

    out = {
        "params": {"A_shared": B.count_params(a_sh), "A_scrambled": B.count_params(a_sc), "specialists_total": sum(B.count_params(orgs[d]) for d in ["D1", "D2", "D3"])},
        "acc": {"spec": org_acc, "spec_ops": org_ops, "A_shared": ash_acc, "A_scrambled": asc_acc},
        "A_shared_grad_cos": gcos,
        "positive_control": pos,
        "oracle_5fold_cv": oracle,
        "cross_domain_bridges": br_res,
        "bucket4_3step": b4,
        "elapsed_s": time.time() - t0,
    }
    with open("/root/vibethinker-lab/task2_bilinear_n1.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nTASK2_BILINEAR_DONE elapsed={out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
