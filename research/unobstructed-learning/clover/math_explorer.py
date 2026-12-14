"""
Clover Pure Self-Directed Mathematical Explorer (`Cycles 23 -> 26`)
===================================================================
"Let Clover learn, don't teach — apply the Golden Rule without judgment."

  - Zero digits, zero pre-baked `cos/sin/log/prime` features: all `97` mathematical
    entities (`0..96`) are hidden behind one fixed random permutation `perm[0..96]`.
  - All `17` mathematical operations across Realms `1 -> 4` are presented ONLY as
    anonymous `45%`-sampled `(T_i, T_j) -> T_k` relation tables (`55%` unseen!).
  - Post-hoc blind tomography measures three orthogonal mathematical geometries:
      1. `DFT(97)` Additive Circle harmonics (`cos/sin(2*pi*k*v/97)`),
      2. `Discrete-Log DFT(96)` Multiplicative Spiral harmonics (`cos/sin(2*pi*k*ind_5(v)/96)`
         on `F_97^*` where `5` is the primitive root mod `97`),
      3. `1D` Ordinal Number Line (`Spearman |rho|` across `0..96`).
  - Zero-Supervision Concept & Theorem Discovery (`GPU 3`):
      Queries ONLY Clover's own neural predictions (never `perm` or Python!) to:
        * Locate additive zero `e_0` & multiplicative unit `e_1`,
        * Reconstruct the full `0..96` total order via tournament wins in `OP_2`,
        * Discover the `25` prime numbers `< 97` without a single prime label,
        * Discover non-trivial cross-realm mathematical theorems/identities (`H > 2.5 bits`)!
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNormMath(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.scale


class CloverCumulativeMathBrain(nn.Module):
    """
    Blank-slate `N(0, 1/sqrt(d_wide))` 3D Bilinear + Residual Math Core over `97`
    anonymous mystery symbols and `n_ops` anonymous relation slots.
    """

    def __init__(self, n_syms: int = 97, n_ops: int = 20, d_wide: int = 256, r_cube: int = 48):
        super().__init__()
        self.n_syms = n_syms
        self.n_ops = n_ops
        self.d_wide = d_wide
        self.r_cube = r_cube

        self.val_emb = nn.Embedding(n_syms, d_wide)
        self.op_emb = nn.Embedding(n_ops, r_cube)
        nn.init.normal_(self.val_emb.weight, std=1.0 / math.sqrt(d_wide))
        nn.init.normal_(self.op_emb.weight, std=1.0 / math.sqrt(r_cube))

        # Two complementary bilinear 3D pathways so symmetric AND asymmetric/exponent ops coexist cleanly!
        self.P_L1 = nn.Linear(d_wide, r_cube, bias=False)
        self.P_R1 = nn.Linear(d_wide, r_cube, bias=False)
        self.P_L2 = nn.Linear(d_wide, r_cube, bias=False)
        self.P_R2 = nn.Linear(d_wide, r_cube, bias=False)

        self.nL1 = RMSNormMath(r_cube)
        self.nR1 = RMSNormMath(r_cube)
        self.nL2 = RMSNormMath(r_cube)
        self.nR2 = RMSNormMath(r_cube)
        self.nOp = RMSNormMath(r_cube)

        self.W_cube1 = nn.Parameter(torch.randn(r_cube, r_cube, r_cube) / r_cube)
        self.W_cube2 = nn.Parameter(torch.randn(r_cube, r_cube, r_cube) / r_cube)
        self.W_op_a = nn.Parameter(torch.randn(r_cube, r_cube, r_cube) / r_cube)
        self.W_op_b = nn.Parameter(torch.randn(r_cube, r_cube, r_cube) / r_cube)

        self.mixer = nn.Sequential(
            nn.Linear(r_cube * 4 + d_wide * 2, d_wide * 2, bias=False),
            nn.GELU(),
            nn.Linear(d_wide * 2, d_wide, bias=False),
            nn.GELU(),
            nn.Linear(d_wide, d_wide, bias=False),
        )
        self.out_norm = RMSNormMath(d_wide)

    def forward_latent(self, ta: torch.Tensor, tb: torch.Tensor, op_id: torch.Tensor) -> torch.Tensor:
        ea = self.val_emb(ta)
        eb = self.val_emb(tb)
        uo = self.nOp(self.op_emb(op_id))

        u1 = self.nL1(self.P_L1(ea))
        v1 = self.nR1(self.P_R1(eb))
        u2 = self.nL2(self.P_L2(ea))
        v2 = self.nR2(self.P_R2(eb))

        z1 = torch.einsum("bi,bj,ijk->bk", u1, v1, self.W_cube1) * uo
        z2 = torch.einsum("bi,bj,ijk->bk", u2, v2, self.W_cube2) * uo
        za = torch.einsum("bi,bj,ijk->bk", uo, u1, self.W_op_a)
        zb = torch.einsum("bi,bj,ijk->bk", uo, v1, self.W_op_b)

        cat = torch.cat([z1, z2, za, zb, ea * uo[:, :1], eb * uo[:, 1:2]], dim=-1)
        return self.out_norm(self.mixer(cat))

    def forward(self, ta: torch.Tensor, tb: torch.Tensor, op_id: torch.Tensor) -> torch.Tensor:
        z = self.forward_latent(ta, tb, op_id)
        w_out = F.normalize(self.val_emb.weight, dim=-1)
        return (z @ w_out.T) * 4.5


# ---------------------------------------------------------------------------
# Blind Post-Hoc Mathematical Geometry Tomography (`N = 97` Prime Field + Integers)
# ---------------------------------------------------------------------------

def dft_97_orthonormal() -> np.ndarray:
    """97x97 orthonormal Real Additive Circle DFT basis (k = 0..48)."""
    P = 97
    v = np.arange(P, dtype=np.float64)
    cols = [np.ones(P) / math.sqrt(P)]
    for k in range(1, (P + 1) // 2):
        th = 2.0 * math.pi * k * v / P
        cols.append(np.cos(th) * math.sqrt(2.0 / P))
        cols.append(np.sin(th) * math.sqrt(2.0 / P))
    return np.stack(cols, axis=1)


def discrete_log_dft_96_orthonormal() -> Tuple[np.ndarray, List[int]]:
    """
    96x96 orthonormal Real Multiplicative Circle basis over `F_97^* = {1..96}`
    ordered by Discrete Logarithm base primitive root `g = 5` (`5^0, 5^1, ..., 5^95 mod 97`)!
    """
    order_vals = [pow(5, k, 97) for k in range(96)]  # exact cyclic generator of F_97^*!
    M = 96
    idx = np.arange(M, dtype=np.float64)
    cols = [np.ones(M) / math.sqrt(M)]
    for h in range(1, M // 2):
        th = 2.0 * math.pi * h * idx / M
        cols.append(np.cos(th) * math.sqrt(2.0 / M))
        cols.append(np.sin(th) * math.sqrt(2.0 / M))
    cols.append(np.cos(math.pi * idx) / math.sqrt(M))  # h=48 Nyquist: Quadratic Residue Legendre symbol (x/97)!
    return np.stack(cols, axis=1), order_vals


def spearman_corr_abs(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    return abs(float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12)))


def blind_math_geometry_tomography_97(E_unscrambled: np.ndarray) -> Dict[str, object]:
    """
    Applied ONLY post-hoc to `E_unscrambled [97, d_wide]`:
      1. Effective SVD rank (`90%` & `98%` variance),
      2. Additive Circle `DFT(97)` top-8 harmonic energy % (random expectation = `16/96 = 16.67%`),
      3. Multiplicative Discrete-Log `DFT(96)` top-8 harmonic energy % on `1..96` (random = `16/95 = 16.84%`),
      4. Quadratic-Residue Legendre Mode `(-1)^{ind_5(x)}` energy % (`h = 48` Nyquist on `F_97^*`!),
      5. `1D` Monotone Integer Order alignment (`max Spearman |rho|` across top-10 PCs).
    """
    E = np.asarray(E_unscrambled, dtype=np.float64)
    Ec = E - E.mean(axis=0, keepdims=True)
    tot_e = float(np.sum(Ec ** 2)) + 1e-12

    U, S, _ = np.linalg.svd(Ec, full_matrices=False)
    cum = np.cumsum(S ** 2) / tot_e
    r90 = int(np.searchsorted(cum, 0.90) + 1)
    r98 = int(np.searchsorted(cum, 0.98) + 1)

    # 1. Additive Circle DFT(97)
    F97 = dft_97_orthonormal()
    C97 = F97.T @ Ec  # [97, d]
    add_harms = []
    for k in range(1, 49):
        ek = float(np.sum(C97[2 * k - 1 : 2 * k + 1] ** 2)) / tot_e
        add_harms.append((k, ek))
    add_harms.sort(key=lambda t: t[1], reverse=True)
    top8_add_pct = 100.0 * sum(v for _, v in add_harms[:8])

    # 2. Multiplicative Discrete-Log Circle DFT(96) on non-zero {1..96}
    F96, cyc_order = discrete_log_dft_96_orthonormal()
    E_units = E[cyc_order]
    E_units_c = E_units - E_units.mean(axis=0, keepdims=True)
    tot_u = float(np.sum(E_units_c ** 2)) + 1e-12
    C96 = F96.T @ E_units_c
    mul_harms = []
    for h in range(1, 48):
        eh = float(np.sum(C96[2 * h - 1 : 2 * h + 1] ** 2)) / tot_u
        mul_harms.append((h, eh))
    legendre_qr_pct = 100.0 * float(np.sum(C96[95:96] ** 2)) / tot_u
    mul_harms.append((48, legendre_qr_pct / 100.0))
    mul_harms.sort(key=lambda t: t[1], reverse=True)
    top8_mul_log_pct = 100.0 * sum(v for _, v in mul_harms[:8])

    # 3. 1D Monotone Order Spearman
    v97 = np.arange(97, dtype=np.float64)
    spearmans = [spearman_corr_abs(U[:, idx], v97) for idx in range(min(12, U.shape[1]))]
    max_ord = max(spearmans)

    return {
        "rank_90_98": [r90, r98],
        "additive_circle_top8_dft97_pct": round(top8_add_pct, 2),
        "top_additive_harmonics": [(k, round(100.0 * v, 2)) for k, v in add_harms[:4]],
        "multiplicative_dlog_top8_dft96_pct": round(top8_mul_log_pct, 2),
        "top_multiplicative_dlog_harmonics": [(h, round(100.0 * v, 2)) for h, v in mul_harms[:4]],
        "quadratic_residue_legendre_mode_pct": round(legendre_qr_pct, 2),
        "monotone_1d_order_spearman": round(max_ord, 4),
    }


# ---------------------------------------------------------------------------
# Zero-Supervision Concept & Theorem Discovery Inside Clover's Neural Cubes
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_neural_op_tables(model: CloverCumulativeMathBrain, n_ops_active: int, device: torch.device) -> np.ndarray:
    """
    Materializes `T_pred[op, ta, tb] -> predicted_opaque_token` `[n_ops, 97, 97]`
    STRICTLY from Clover's forward pass on opaque IDs `0..96` (`0` ground-truth leakage!).
    """
    model.eval()
    N = model.n_syms
    tables = np.zeros((n_ops_active, N, N), dtype=np.int64)
    grid_a = torch.arange(N, device=device).repeat_interleave(N)
    grid_b = torch.arange(N, device=device).repeat(N)
    for op_i in range(n_ops_active):
        op_t = torch.full((N * N,), op_i, dtype=torch.long, device=device)
        preds = []
        for s in range(0, N * N, 2048):
            logits = model(grid_a[s : s + 2048], grid_b[s : s + 2048], op_t[s : s + 2048])
            preds.append(logits.argmax(dim=-1))
        tables[op_i] = torch.cat(preds, dim=0).cpu().numpy().reshape(N, N)
    return tables


def discover_concepts_and_theorems_blindly(
    T_pred: np.ndarray,
    op_names_for_audit_only: Sequence[str],
    inv_perm_for_audit_only: np.ndarray,
) -> Dict[str, object]:
    """
    Clover inspects ONLY `T_pred[op, u, v]` (`opaque token IDs 0..96`):
      1. Discovers additive zero `u_zero` (`T_pred[0, x, u] == x`),
      2. Discovers multiplicative unit `u_one` (`T_pred[5, x, u] == x`),
      3. Reconstructs total order of all 97 opaque symbols from `OP_2` (`min`),
      4. Discovers all PRIME mystery symbols (`u > u_one` that NEVER appear as an interior
         clamped product `OP_7(x, y)` for `u_one < x, y < u` AND satisfy `OP_10(u, d) == u_one`!),
      5. Discovers Quadratic Residues (`{OP_5(x, x) : x != u_zero}`),
      6. Searches depth-1 & depth-2 expression pairs across `OP_0..OP_16` to discover
         non-trivial universal mathematical identities (`output entropy H > 2.5 bits`)!
    ONLY AT THE END do we translate Clover's discovered opaque token IDs via `inv_perm_for_audit_only`
    to verify whether Clover got `0`, `1`, the `25` primes `< 97`, `48` squares, and true theorems right!
    """
    N = T_pred.shape[1]
    all_u = np.arange(N)

    # 1. Self-discover `0` (`additive right-identity in OP_0`)
    zero_scores = [int(np.sum(T_pred[0, :, u] == all_u)) for u in range(N)]
    u_zero = int(np.argmax(zero_scores))

    # 2. Self-discover `1` (`multiplicative right-identity in OP_5`, distinct from `u_zero`)
    one_scores = [(-1 if u == u_zero else int(np.sum(T_pred[5, :, u] == all_u))) for u in range(N)]
    u_one = int(np.argmax(one_scores))

    # 3. Self-discover total order of all 97 mystery symbols from `OP_2` (`min(u, v) == u` means `u <= v`)
    smaller_counts = np.array([int(np.sum(T_pred[2, u, :] == u)) for u in range(N)])
    # Larger `smaller_counts` = smaller integer (`0` is smaller than all 97 -> count ~97; `96` -> count ~1)!
    pred_rank_order = np.argsort(-smaller_counts)  # opaque tokens sorted from smallest to largest!
    rank_of_token = np.empty(N, dtype=np.int64)
    rank_of_token[pred_rank_order] = np.arange(N)

    # 4. Self-discover PRIME NUMBERS `< 97` (`ZERO prime labels ever shown to Clover!`):
    #    Using Clover's OWN reconstructed order (`rank > rank[u_one]`) and Clover's OWN
    #    `OP_7` (`clamped integer product`) + `OP_10` (`gcd`):
    #    A mystery token `p` (with `rank[p] >= 2`) is composite if some `x, y` with `2 <= rank[x], rank[y] < rank[p]`
    #    has `T_pred[7, x, y] == p` OR `T_pred[10, p, x] not in (u_one, p)`!
    #    Let's observe purely from Clover's own neural `OP_7` product image + `OP_10` coprimality!
    interior_tokens = [u for u in pred_rank_order if rank_of_token[u] >= 2]
    composite_products = set()
    for x in interior_tokens:
        for y in interior_tokens:
            prod_tok = int(T_pred[7, x, y])
            # Exclude saturation ceiling token (`pred_rank_order[-1]` = 96, which clamps all x*y >= 96!)
            if prod_tok != int(pred_rank_order[-1]):
                composite_products.add(prod_tok)

    # For ceiling token `96` (and general cross-check), also check Clover's own `OP_10` (`gcd`)!
    clover_prime_tokens = []
    for cand_p in interior_tokens:
        if cand_p in composite_products:
            continue
        # Check if Clover's own `OP_10` (`gcd`) sees any proper divisor `d` (`2 <= rank[d] < rank[cand_p]`)
        div_votes = sum(
            1 for d in interior_tokens
            if rank_of_token[d] < rank_of_token[cand_p] and int(T_pred[10, cand_p, d]) == d
        )
        if div_votes == 0:
            clover_prime_tokens.append(int(cand_p))

    discovered_primes_decoded = sorted(int(inv_perm_for_audit_only[t]) for t in clover_prime_tokens)
    true_primes_under_97 = [
        p for p in range(2, 97) if all(p % d != 0 for d in range(2, int(math.isqrt(p)) + 1))
    ]  # 25 primes!
    prime_tp = len(set(discovered_primes_decoded) & set(true_primes_under_97))
    prime_precision = round(100.0 * prime_tp / max(1, len(discovered_primes_decoded)), 2)
    prime_recall = round(100.0 * prime_tp / len(true_primes_under_97), 2)

    # 5. Self-discover Quadratic Residues (`non-zero squares mod 97` via diagonal `T_pred[5, x, x]`)
    qr_tokens = {int(T_pred[5, x, x]) for x in range(N) if x != u_zero} - {u_zero}
    decoded_qr = {int(inv_perm_for_audit_only[t]) for t in qr_tokens}
    true_qr = {(x * x) % 97 for x in range(1, 97)}  # exact 48 quadratic residues!
    qr_tp = len(decoded_qr & true_qr)

    # 6. Autonomous Cross-Realm Theorem & Law Discovery (`0` human theorem templates!)
    #    Evaluate candidate 2-variable expressions on `M = 250` random non-boundary pairs `(u, v)`
    rng = np.random.default_rng(20260414)
    non_zero_toks = [u for u in range(N) if u != u_zero]
    sample_u = rng.choice(non_zero_toks, size=250)
    sample_v = rng.choice(non_zero_toks, size=250)

    def shannon_bits(arr: np.ndarray) -> float:
        _, cnts = np.unique(arr, return_counts=True)
        p = cnts / len(arr)
        return float(-np.sum(p * np.log2(p + 1e-12)))

    # Build open expression pool purely from anonymous op indices `0..n_ops-1`!
    expr_pool: List[Tuple[str, int, np.ndarray]] = []
    expr_pool.append(("u", 0, sample_u.copy()))
    expr_pool.append(("v", 0, sample_v.copy()))

    n_ops = T_pred.shape[0]
    op_lbl = list(op_names_for_audit_only)

    # Depth-1 expressions: `op(u, v)`, `op(v, u)`, `op(u, u)`, `op(u, e_0)`, `op(u, e_1)`
    for oi in range(n_ops):
        nm = op_lbl[oi]
        expr_pool.append((f"{nm}(u, v)", 1, T_pred[oi, sample_u, sample_v]))
        expr_pool.append((f"{nm}(v, u)", 1, T_pred[oi, sample_v, sample_u]))
        expr_pool.append((f"{nm}(u, u)", 1, T_pred[oi, sample_u, sample_u]))
        expr_pool.append((f"{nm}(u, e0)", 1, T_pred[oi, sample_u, np.full_like(sample_u, u_zero)]))
        expr_pool.append((f"{nm}(u, e1)", 1, T_pred[oi, sample_u, np.full_like(sample_u, u_one)]))

    # Selected natural Depth-2 compositions `op_outer(d1_expr, w)` across core ops!
    d1_bi = [(desc, vec) for desc, d, vec in expr_pool if d == 1 and ("(u, v)" in desc or "(u, u)" in desc or "(v, u)" in desc)]
    for oi in range(min(n_ops, 14)):
        nm_out = op_lbl[oi]
        for desc_in, vec_in in d1_bi[:18]:
            expr_pool.append((f"{nm_out}({desc_in}, v)", 2, T_pred[oi, vec_in, sample_v]))
            expr_pool.append((f"{nm_out}({desc_in}, u)", 2, T_pred[oi, vec_in, sample_u]))
    # Also pairs of depth-1 `op_outer(op_a(u, v), op_b(u, v))` (`discovers (u+v)*(u-v), (u//v)*v + (u%v), etc.!`)
    uv_only = [(oi, op_lbl[oi], T_pred[oi, sample_u, sample_v]) for oi in range(n_ops)]
    for oi_out in (0, 1, 5, 10):  # anonymous indices that happen to be binary combiners
        nm_out = op_lbl[oi_out]
        for i1, nm1, v1 in uv_only:
            for i2, nm2, v2 in uv_only:
                if i1 < i2:
                    expr_pool.append((f"{nm_out}({nm1}(u, v), {nm2}(u, v))", 3, T_pred[oi_out, v1, v2]))

    # Find high-entropy (`H > 2.5 bits`) non-trivial distinct expression pairs agreeing >= 93% inside Clover's neural tables!
    identity_laws = []
    structural_theorems = []
    seen_pairs = set()

    # Check boundary/identity laws vs `u`, `e0`, `e1` first
    for desc, d, vec in expr_pool:
        if d == 1:
            if float(np.mean(vec == sample_u)) >= 0.95:
                identity_laws.append({"conjecture": f"{desc} == u", "neural_agreement_pct": round(100.0 * float(np.mean(vec == sample_u)), 2)})
            elif float(np.mean(vec == u_zero)) >= 0.95:
                identity_laws.append({"conjecture": f"{desc} == e0", "neural_agreement_pct": round(100.0 * float(np.mean(vec == u_zero)), 2)})
            elif float(np.mean(vec == u_one)) >= 0.95:
                identity_laws.append({"conjecture": f"{desc} == e1", "neural_agreement_pct": round(100.0 * float(np.mean(vec == u_one)), 2)})

    # Compare non-trivial high-entropy expressions (`H > 2.8 bits`) against simpler/peer expressions
    high_ent = [(desc, d, vec, shannon_bits(vec)) for desc, d, vec in expr_pool if shannon_bits(vec) > 2.8]
    for i in range(len(high_ent)):
        d_a, dep_a, v_a, _ = high_ent[i]
        for j in range(i + 1, len(high_ent)):
            d_b, dep_b, v_b, _ = high_ent[j]
            if dep_a == 3 and dep_b == 3:
                continue
            agree = float(np.mean(v_a == v_b))
            if agree >= 0.92:
                key = tuple(sorted((d_a, d_b)))
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    structural_theorems.append({
                        "conjecture": f"{d_a}  ==  {d_b}",
                        "neural_agreement_pct": round(100.0 * agree, 2),
                    })

    structural_theorems.sort(key=lambda x: x["neural_agreement_pct"], reverse=True)

    true_order_vals = np.array([int(inv_perm_for_audit_only[t]) for t in pred_rank_order], dtype=np.float64)
    order_spearman = spearman_corr_abs(true_order_vals, np.arange(N, dtype=np.float64))

    return {
        "discovered_zero_decoded": int(inv_perm_for_audit_only[u_zero]),
        "zero_identity_consistency": f"{zero_scores[u_zero]}/{N}",
        "discovered_one_decoded": int(inv_perm_for_audit_only[u_one]),
        "one_identity_consistency": f"{one_scores[u_one]}/{N}",
        "reconstructed_97_order_spearman": round(order_spearman, 6),
        "autonomous_prime_discovery": {
            "true_primes_count": len(true_primes_under_97),
            "clover_discovered_count": len(discovered_primes_decoded),
            "precision_pct": prime_precision,
            "recall_pct": prime_recall,
            "clover_primes_decoded": discovered_primes_decoded,
        },
        "autonomous_quadratic_residues": {
            "true_qr_count": len(true_qr),
            "clover_qr_count": len(decoded_qr),
            "exact_qr_overlap": f"{qr_tp}/48",
        },
        "identity_laws_discovered": identity_laws[:14],
        "structural_theorems_discovered_count": len(structural_theorems),
        "top_structural_theorems_discovered": structural_theorems[:22],
    }
