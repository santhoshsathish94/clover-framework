"""
Clover Pure Self-Taught C Discovery Organ (`Cycle 43` — Cup 2 & Cup 3)
======================================================================
**ZERO human-written functions, ZERO human repositories, ZERO style policing.**
Clover starts with an EMPTY C-writing cup (`random weights = 0`):
  - **Cup 2 (`100%` Tabula Rasa)**: Only raw C11 language symbols + live physical CPU execution.
  - **Cup 3 (`Empty C-Writer + Own Math Cubes`)**: Empty C-writer + Clover's OWN self-discovered
    `6D` Boolean Hypercube & Circular DFT number geometry from Cycles 20–21 (`0%` human code!).

Learning Law (*Work Is the Best Teacher*):
  1. **Phase 0 (Pure C11 Motor Babbling)**: Generates random syntactically valid C11 expressions,
     branches, loops, and pointer indexing from raw language grammar, executes them in a `sigsetjmp`
     (`SIGFPE / SIGILL / SIGSEGV / SIGALRM`) C11 sandbox, and learns `(Observed I/O -> Own C Code)`.
  2. **Rungs 1 -> 4 (Add 2 Numbers -> Bitwise/Order -> Loops & Primes -> Arrays/Pointers)**:
     Given ONLY `(20 probe inputs -> 20 target outputs)` with an anonymized name `f(...)`, Clover
     proposes candidates on GPU (`sweeping K=8 ways`) + recombines its OWN verified discoveries,
     verifies winners on `500` completely unseen 64-bit/array test cases, and fine-tunes its GPU
     weights strictly on verified working C (`0%` broken-code pollution!).
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Pure C11 Symbol Tokenizer (Only Raw Language Symbols, Variables & Digits)
# ---------------------------------------------------------------------------

PURE_LEX_RE = re.compile(
    r"(>>=|<<=|\+=|-=|\*=|/=|%=|\|=|&=|\^=|<=|>=|==|!=|&&|\|\||<<|>>|\+\+|--|"
    r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|\n|    |[+\-*/%&|^~!<>=?:;(){}\[\], ])"
)


class PureCSymbolTokenizer:
    """
    Minimal vocabulary containing ONLY raw C11 keywords, types, short variable symbols
    (`x, y, z, n, i, d, r, t, p`), earned helper names (`g0..g15`), operators, and digits.
    """

    BASE_TOKENS = [
        "<PAD>", "<BOS>", "<EOS>", "<UNK>",
        "\n", " ", "    ",
        "int64_t", "uint64_t", "const", "if", "else", "while", "for", "break", "continue", "return",
        "f", "x", "y", "z", "n", "i", "d", "r", "t", "p", "q", "m",
        "g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8", "g9",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "31", "63", "64",
        "+", "-", "*", "/", "%", "&", "|", "^", "~", "!", "<", ">", "=", "?", ":",
        "(", ")", "{", "}", "[", "]", ";", ",",
        "==", "!=", "<=", ">=", "&&", "||", "<<", ">>",
        "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", ">>=", "<<=",
    ]

    def __init__(self) -> None:
        self.id2tok: List[str] = list(self.BASE_TOKENS)
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_":
            if ch not in self.id2tok:
                self.id2tok.append(ch)
        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(self.id2tok)}

    @property
    def vocab_size(self) -> int:
        return len(self.id2tok)

    def encode_raw(self, src: str) -> List[int]:
        ids: List[int] = []
        for lex in PURE_LEX_RE.findall(src):
            tid = self.tok2id.get(lex)
            if tid is not None:
                ids.append(tid)
            else:
                for ch in lex:
                    ids.append(self.tok2id.get(ch, 3))
        return ids

    def encode_padded(self, src: str, max_len: int = 192) -> List[int]:
        raw = [1] + self.encode_raw(src)[: max_len - 2] + [2]
        if len(raw) < max_len:
            raw.extend([0] * (max_len - len(raw)))
        return raw

    def decode(self, ids: Sequence[int]) -> str:
        out: List[str] = []
        for idx in ids:
            if idx == 2:
                break
            if idx >= 4 and idx < len(self.id2tok):
                out.append(self.id2tok[idx])
        return "".join(out)


# ---------------------------------------------------------------------------
# 2. Dual Bit + Magnitude `(Input -> Output)` Behavioral Sensor (+ Cup 3 Math Cubes)
# ---------------------------------------------------------------------------

N_PROBES = 20


def scalar_to_bit_mag_vec(v: int) -> np.ndarray:
    """
    68-float pure mathematical representation of any 64-bit integer `v` (`no base-10 digits!`):
      - `64` binary bits `(uint64(v) >> b) & 1` (`0..63`)
      - `sign(v)` (`-1, 0, +1`)
      - `log1p(|v|) / 44.36` (`smooth scale across full 64-bit range`)
      - `float(v == 0)` and `float(v == 1)`
    """
    uv = int(v) & 0xFFFFFFFFFFFFFFFF
    bits = np.array([(uv >> b) & 1 for b in range(64)], dtype=np.float32)
    av = abs(int(v))
    sgn = 0.0 if v == 0 else (1.0 if v > 0 else -1.0)
    lg = math.log1p(min(float(av), 9.22e18)) / 44.36
    extra = np.array([sgn, lg, 1.0 if v == 0 else 0.0, 1.0 if v == 1 else 0.0], dtype=np.float32)
    return np.concatenate([bits, extra], axis=0)  # [68]


def encode_io_probe_table(
    arity_kind: str,  # "s1", "s2", "s3", "arr"
    probe_inputs: Sequence[Tuple],
    probe_outputs: Sequence[int],
    cup3_geom_table: Optional[np.ndarray] = None,  # [64, 96] projected self-grown C20/21 cubes!
) -> np.ndarray:
    """
    Encodes all `20` `(input -> output)` behavioral probes into a `[20, D_probe]` tensor:
      - 4 input slots (`x, y, z, len_or_elem`; unused = 0) + 1 output slot (`out`) -> `5 * 68 = 340` floats
      - Arity one-hot `[4]` -> `344` floats (`Cup 2`)
      - If `cup3_geom_table [64, 48]` is provided (`Cup 3`), appends Clover's OWN self-discovered
        6D Hypercube + Circular Harmonic lookup on `(x & 63, y & 63, out & 63)` (`+144` floats -> `488`)!
    """
    arity_oh = {
        "s1": [1.0, 0.0, 0.0, 0.0],
        "s2": [0.0, 1.0, 0.0, 0.0],
        "s3": [0.0, 0.0, 1.0, 0.0],
        "arr": [0.0, 0.0, 0.0, 1.0],
    }[arity_kind]
    a_vec = np.array(arity_oh, dtype=np.float32)

    rows: List[np.ndarray] = []
    for inp, out_v in zip(probe_inputs, probe_outputs):
        if arity_kind == "s1":
            s_vals = [int(inp[0]), 0, 0, 0]
        elif arity_kind == "s2":
            s_vals = [int(inp[0]), int(inp[1]), 0, 0]
        elif arity_kind == "s3":
            s_vals = [int(inp[0]), int(inp[1]), int(inp[2]), 0]
        elif arity_kind == "arr":
            arr_t, n_len = inp
            a0 = int(arr_t[0]) if n_len >= 1 else 0
            a1 = int(arr_t[1]) if n_len >= 2 else 0
            a2 = int(arr_t[2]) if n_len >= 3 else 0
            s_vals = [a0, a1, a2, int(n_len)]
        else:
            raise ValueError(arity_kind)

        parts = [scalar_to_bit_mag_vec(v) for v in s_vals]
        parts.append(scalar_to_bit_mag_vec(int(out_v)))
        parts.append(a_vec)

        if cup3_geom_table is not None:
            g_x = cup3_geom_table[s_vals[0] & 63]
            g_y = cup3_geom_table[s_vals[1] & 63]
            g_o = cup3_geom_table[int(out_v) & 63]
            parts.extend([g_x, g_y, g_o])

        rows.append(np.concatenate(parts, axis=0))

    return np.stack(rows, axis=0)  # [20, 344] or [20, 488]


def load_cup3_self_geometry_table(results_dir: Path) -> np.ndarray:
    """
    Loads Clover's OWN self-discovered Cycles 20–21 `6D` Hypercube + Circular DFT embeddings
    (`0%` human code — learned solely from scrambled mystery symbols `perm[0..63]`!) and
    compresses `[gpu0_arith_E, gpu1_bitwise_E, c21_unified_E]` via deterministic SVD to `[64, 48]`.
    """
    c20 = np.load(results_dir / "cycle20_emergent_c_geometry_weights.npz", allow_pickle=False)
    c21 = np.load(results_dir / "cycle21_unified_c_geometry.npz", allow_pickle=False)
    perm = c20["scrambled_perm"]  # maps real value v in 0..63 -> scrambled token ID!

    e_arith = c20["gpu0_arith_E"][perm]     # [64, 256] unscrambled into value order 0..63
    e_bit   = c20["gpu1_bitwise_E"][perm]   # [64, 256] 6D Boolean Hypercube!
    e_uni   = c21["E_seed1_wd15"][perm]     # [64, 256] unified circle + hypercube + line!

    cat = np.concatenate([e_arith, e_bit, e_uni], axis=-1).astype(np.float32)  # [64, 768]
    cat = cat - cat.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(cat, full_matrices=False)
    proj = (u[:, :48] * s[:48]).astype(np.float32)
    proj = proj / (np.linalg.norm(proj, axis=-1, keepdims=True) + 1e-8)
    return proj  # [64, 48]


# ---------------------------------------------------------------------------
# 3. `CloverPureSelfCoder3D`: Blank-Cup `z_goal_io (x) z_way_k` GPU Model
# ---------------------------------------------------------------------------

class CloverPureSelfCoder3D(nn.Module):
    """
    Starts 100% empty (`random weights, 0 human functions!`).
    Maps `(probe_io_tensor [B, 20, d_probe], way_id k in 0..7)` through an `Asymmetric3DCube`
    into `4` latent prefix vectors conditioning a `BF16` Causal C11 Transformer!
    """

    def __init__(
        self,
        vocab_size: int,
        d_probe: int = 344,
        n_ways: int = 8,
        d_model: int = 240,
        n_heads: int = 6,
        n_layers: int = 4,
        r_cube: int = 32,
        max_seq: int = 192,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_probe = d_probe
        self.n_ways = n_ways
        self.d_model = d_model
        self.n_ctx = 4
        self.max_seq = max_seq

        # Permutation-invariant cross-probe behavioral encoder (`20` probes -> `u_goal [B, r_cube]`)
        self.probe_mlp = nn.Sequential(
            nn.Linear(d_probe, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.probe_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True, dropout=0.05)
        self.goal_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, r_cube),
        )

        # Unsupervised `z_way` posterior over Clover's own C code (`8` emergent pure ways!)
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq + self.n_ctx + 8, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.03)
        nn.init.normal_(self.pos_emb.weight, std=0.03)

        self.way_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.way_encoder = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_ways),
        )
        self.way_codebook = nn.Parameter(torch.randn(n_ways, r_cube) / math.sqrt(r_cube))

        # Asymmetric 3D Weight Cube `W_cube[r, r, d_model]`
        self.W_cube = nn.Parameter(torch.randn(r_cube, r_cube, d_model) / r_cube)
        self.ctx_expand = nn.Linear(d_model, self.n_ctx * d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.08,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def encode_goal_io(self, io_probes: torch.Tensor) -> torch.Tensor:
        # io_probes: [B, 20, d_probe]
        h = self.probe_mlp(io_probes)
        ha, _ = self.probe_attn(h, h, h, need_weights=False)
        h = h + ha
        mean_p = h.mean(dim=1)
        max_p = h.max(dim=1).values
        return torch.tanh(self.goal_proj(torch.cat([mean_p, max_p], dim=-1)))  # [B, r_cube]

    def infer_way(self, seq_ids: torch.Tensor, gumbel_tau: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = (seq_ids != 0).float().unsqueeze(-1)
        h = self.tok_emb(seq_ids) * mask
        hc = F.gelu(self.way_conv(h.transpose(1, 2)).transpose(1, 2)) * mask
        mean_p = hc.sum(dim=1) / (mask.sum(dim=1) + 1e-6)
        max_p = hc.masked_fill(mask == 0, -1e4).max(dim=1).values
        logits = self.way_encoder(torch.cat([mean_p, max_p], dim=-1))
        soft_p = torch.softmax(logits.float(), dim=-1)
        if self.training and gumbel_tau > 0.25:
            st = F.gumbel_softmax(logits.float(), tau=gumbel_tau, hard=True).to(h.dtype)
            return st, soft_p
        idx = soft_p.argmax(dim=-1)
        oh = F.one_hot(idx, num_classes=self.n_ways).float()
        return (oh - soft_p.detach() + soft_p).to(h.dtype), soft_p

    def orth_loss(self) -> torch.Tensor:
        cn = F.normalize(self.way_codebook.float(), dim=-1)
        eye = torch.eye(self.n_ways, device=cn.device)
        return ((cn @ cn.t() - eye) ** 2).mean()

    def fuse_cube(self, u_goal: torch.Tensor, v_way: torch.Tensor) -> torch.Tensor:
        z3 = torch.einsum("bi,bj,ijk->bk", u_goal, v_way, self.W_cube)
        return self.ctx_expand(z3).view(u_goal.shape[0], self.n_ctx, self.d_model)

    def forward(
        self,
        io_probes: torch.Tensor,
        seq_in: torch.Tensor,
        full_seq_for_way: torch.Tensor,
        gumbel_tau: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = seq_in.shape
        u_goal = self.encode_goal_io(io_probes)
        route_w, soft_p = self.infer_way(full_seq_for_way, gumbel_tau=gumbel_tau)
        v_way = torch.tanh(route_w @ self.way_codebook)
        ctx = self.fuse_cube(u_goal, v_way)

        full = torch.cat([ctx, self.tok_emb(seq_in)], dim=1)
        T_tot = full.shape[1]
        full = full + self.pos_emb(torch.arange(T_tot, device=seq_in.device).unsqueeze(0))

        mask = torch.zeros((T_tot, T_tot), device=seq_in.device, dtype=torch.float32)
        mask[: self.n_ctx, self.n_ctx :] = float("-inf")
        mask[self.n_ctx :, self.n_ctx :] = torch.triu(torch.full((L, L), float("-inf"), device=seq_in.device), diagonal=1)

        h = self.ln_f(self.blocks(full, mask=mask))
        return self.lm_head(h[:, self.n_ctx :, :]), soft_p

    @torch.no_grad()
    def sample_pure_candidates(
        self,
        io_probes_single: torch.Tensor,  # [1, 20, d_probe]
        prefix_ids: List[int],
        samples_per_way: int = 8,
        max_new_tokens: int = 140,
        eos_id: int = 2,
    ) -> List[List[int]]:
        self.eval()
        device = io_probes_single.device
        K = self.n_ways
        B = K * samples_per_way
        io_b = io_probes_single.expand(B, -1, -1).contiguous()
        u_goal = self.encode_goal_io(io_b)

        way_ids = [m for m in range(K) for _ in range(samples_per_way)]
        v_way = torch.tanh(self.way_codebook[torch.tensor(way_ids, dtype=torch.long, device=device)])
        ctx = self.fuse_cube(u_goal, v_way)

        seq = torch.tensor([prefix_ids] * B, dtype=torch.long, device=device)
        temp_schedule = [0.05, 0.25, 0.45, 0.65, 0.85, 1.05, 1.20, 1.35]
        temps = torch.tensor(
            [temp_schedule[i % len(temp_schedule)] for i in range(B)],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(-1)
        done = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            if seq.shape[1] >= self.max_seq:
                break
            L = seq.shape[1]
            full = torch.cat([ctx, self.tok_emb(seq)], dim=1)
            T_tot = full.shape[1]
            full = full + self.pos_emb(torch.arange(T_tot, device=device).unsqueeze(0))

            mask = torch.zeros((T_tot, T_tot), device=device, dtype=torch.float32)
            mask[: self.n_ctx, self.n_ctx :] = float("-inf")
            mask[self.n_ctx :, self.n_ctx :] = torch.triu(torch.full((L, L), float("-inf"), device=device), diagonal=1)

            h = self.ln_f(self.blocks(full, mask=mask))
            next_logits = self.lm_head(h[:, -1, :])
            next_logits[:, 0] = -1e9
            next_logits[:, 1] = -1e9
            next_logits[:, 3] = -1e9

            probs = torch.softmax(next_logits / temps, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
            for m in range(K):
                g_i = m * samples_per_way
                nxt[g_i] = next_logits[g_i].argmax(dim=-1)

            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            seq = torch.cat([seq, nxt.unsqueeze(-1)], dim=-1)
            done |= (nxt == eos_id)
            if bool(done.all()):
                break

        return seq.cpu().tolist()


def save_pure_coder_npz(path: str | Path, model: CloverPureSelfCoder3D) -> None:
    arrs: Dict[str, np.ndarray] = {
        "__meta": np.array([model.vocab_size, model.d_probe, model.n_ways, model.d_model, model.max_seq], dtype=np.int64)
    }
    for k, v in model.state_dict().items():
        arrs[f"p__{k}"] = v.detach().cpu().float().numpy()
    np.savez(path, **arrs)


def load_pure_coder_npz(path: str | Path, device: torch.device) -> CloverPureSelfCoder3D:
    z = np.load(path, allow_pickle=False)
    vs, dp, nw, dm, ms = [int(x) for x in z["__meta"]]
    m = CloverPureSelfCoder3D(vocab_size=vs, d_probe=dp, n_ways=nw, d_model=dm, max_seq=ms).to(device)
    sd = {k[3:]: torch.tensor(z[k], device=device) for k in z.files if k.startswith("p__")}
    m.load_state_dict(sd)
    return m


# ---------------------------------------------------------------------------
# 4. 100% Atomic C11 BNF Grammar Babbler & Self-Crossover (`ZERO` Human Snippets!)
# ---------------------------------------------------------------------------

BIN_ARITH_BIT_OPS = ["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"]
ASSIGN_OPS = ["=", "+=", "-=", "*=", "&=", "|=", "^=", ">>=", "<<="]
CMP_OPS = ["<", "<=", ">", ">=", "==", "!="]
LOGIC_OPS = ["&&", "||"]
CONST_POOL = ["0", "1", "2", "3", "63"]


def _rand_atom(rng: np.random.Generator, vars_avail: List[str], allow_ptr: bool = False) -> str:
    non_p = [v for v in vars_avail if v != "p"]
    if allow_ptr and rng.random() < 0.36:
        idx_v = str(rng.choice(non_p + ["0"]))
        return f"p[{idx_v}]" if rng.random() < 0.55 else f"*(p + {idx_v})"
    if rng.random() < 0.76:
        return str(rng.choice(non_p))
    return str(rng.choice(CONST_POOL))


def _rand_expr(
    rng: np.random.Generator,
    vars_avail: List[str],
    depth: int,
    helpers: Sequence[Tuple[str, int]] = (),
    allow_ptr: bool = False,
) -> str:
    if depth <= 0 or rng.random() < 0.40:
        return _rand_atom(rng, vars_avail, allow_ptr=allow_ptr)

    roll = float(rng.random())
    if helpers and roll < 0.15:
        h_name, h_arity = helpers[int(rng.integers(0, len(helpers)))]
        args = [_rand_expr(rng, vars_avail, depth - 1, (), allow_ptr=allow_ptr) for _ in range(h_arity)]
        return f"{h_name}({', '.join(args)})"
    if roll < 0.29:
        uop = str(rng.choice(["-", "~", "!"]))
        return f"({uop}{_rand_expr(rng, vars_avail, depth - 1, helpers, allow_ptr=allow_ptr)})"
    if roll < 0.35:
        sub_a = _rand_expr(rng, vars_avail, depth - 1, helpers, allow_ptr=allow_ptr)
        sub_b = str(rng.choice(["1", "2", "63"]))
        return f"((int64_t)((uint64_t){sub_a} >> {sub_b}))"
    if roll < 0.48:
        c = _rand_cond(rng, vars_avail, depth - 1, allow_ptr=allow_ptr)
        t_b = _rand_expr(rng, vars_avail, depth - 1, helpers, allow_ptr=allow_ptr)
        f_b = _rand_expr(rng, vars_avail, depth - 1, helpers, allow_ptr=allow_ptr)
        return f"({c} ? {t_b} : {f_b})"
    op = str(rng.choice(BIN_ARITH_BIT_OPS + ["==", "!=", "<", "<=", ">", ">="]))
    lhs = _rand_expr(rng, vars_avail, depth - 1, helpers, allow_ptr=allow_ptr)
    rhs = _rand_expr(rng, vars_avail, depth - 1, helpers, allow_ptr=allow_ptr)
    return f"({lhs} {op} {rhs})"


def _rand_cond(rng: np.random.Generator, vars_avail: List[str], depth: int, allow_ptr: bool = False) -> str:
    if depth >= 1 and rng.random() < 0.18:
        lop = str(rng.choice(LOGIC_OPS))
        return f"({_rand_cond(rng, vars_avail, 0, allow_ptr)} {lop} {_rand_cond(rng, vars_avail, 0, allow_ptr)})"
    cop = str(rng.choice(CMP_OPS))
    # Start simple: 78% of comparisons compare simple atoms/1-op expressions rather than tangled nested trees!
    sub_d = 0 if (depth <= 0 or rng.random() < 0.78) else 1
    lhs = _rand_expr(rng, vars_avail, sub_d, (), allow_ptr=allow_ptr)
    rhs = _rand_expr(rng, vars_avail, 0 if rng.random() < 0.85 else sub_d, (), allow_ptr=allow_ptr)
    return f"({lhs} {cop} {rhs})"


def _rand_atomic_stmt(
    rng: np.random.Generator,
    mut_vars: List[str],
    read_vars: List[str],
    helpers: Sequence[Tuple[str, int]] = (),
    allow_ptr: bool = False,
    in_loop: bool = False,
) -> str:
    r = float(rng.random())
    v = str(rng.choice(mut_vars))
    if r < 0.22:
        return f"{v}++;" if rng.random() < 0.72 else f"{v}--;"
    if r < 0.70:
        aop = str(rng.choice(ASSIGN_OPS))
        rhs = _rand_expr(rng, read_vars, int(rng.integers(0, 2)), helpers, allow_ptr=allow_ptr)
        return f"{v} {aop} {rhs};"
    cond = _rand_cond(rng, read_vars, int(rng.integers(0, 2)), allow_ptr=allow_ptr)
    act_roll = float(rng.random())
    if act_roll < 0.42:
        ret_e = _rand_expr(rng, read_vars, int(rng.integers(0, 2)), helpers, allow_ptr=allow_ptr)
        return f"if {cond} return {ret_e};"
    if in_loop and act_roll < 0.62:
        return f"if {cond} break;"
    v2 = str(rng.choice(mut_vars))
    aop2 = str(rng.choice(["=", "+=", "-="]))
    rhs2 = _rand_expr(rng, read_vars, int(rng.integers(0, 2)), helpers, allow_ptr=allow_ptr)
    return f"if {cond} {v2} {aop2} {rhs2};"


def babble_pure_c11_function(
    rng: np.random.Generator,
    arity_kind: str,
    earned_helpers: Sequence[Tuple[str, int]] = (),
) -> str:
    """
    100% Pure Atomic BNF Grammar Roll (`0%` pre-packaged human algorithms!).
    Generates valid C11 functions solely from raw grammar productions:
      - `return Expr;`
      - local variables `int64_t r = Expr;` + atomic statements
      - `while (Cond) { Stmt_1; ... Stmt_m; }`
      - `for (int64_t i = ...; Cond; Step) { Stmt_1; ... Stmt_m; }`
    """
    allow_ptr = (arity_kind == "arr")
    if arity_kind == "s1":
        hdr = "int64_t f(int64_t x) {"
        arg_vars = ["x"]
    elif arity_kind == "s2":
        hdr = "int64_t f(int64_t x, int64_t y) {"
        arg_vars = ["x", "y"]
    elif arity_kind == "s3":
        hdr = "int64_t f(int64_t x, int64_t y, int64_t z) {"
        arg_vars = ["x", "y", "z"]
    elif arity_kind == "arr":
        hdr = "int64_t f(const int64_t *p, int64_t n) {"
        arg_vars = ["p", "n"]
    else:
        raise ValueError(arity_kind)

    scalar_args = [v for v in arg_vars if v != "p"]
    roll = float(rng.random())

    # Production 1: Pure expression (`return Expr;`)
    if not allow_ptr and roll < 0.44:
        e = _rand_expr(rng, scalar_args, int(rng.integers(1, 4)), earned_helpers, allow_ptr=False)
        return f"{hdr}\n    return {e};\n}}\n"

    # Production 2: Straight-line local variables + conditionals
    if not allow_ptr and roll < 0.70:
        init_r = _rand_expr(rng, scalar_args, int(rng.integers(0, 3)), earned_helpers, allow_ptr=False)
        mut_v = scalar_args + ["r"]
        n_st = int(rng.integers(1, 4))
        stmts = [
            "    " + _rand_atomic_stmt(rng, mut_v, mut_v, earned_helpers, allow_ptr=False, in_loop=False)
            for _ in range(n_st)
        ]
        ret_e = _rand_expr(rng, mut_v, int(rng.integers(0, 2)), earned_helpers, allow_ptr=False)
        return f"{hdr}\n    int64_t r = {init_r};\n" + "\n".join(stmts) + f"\n    return {ret_e};\n}}\n"

    # Production 3: General `while` or `for` loop from pure atomic statements
    for_mut_vars = (["r", "t"] + scalar_args) if not allow_ptr else ["r", "t"]
    while_mut_vars = (["r", "i", "t"] + scalar_args) if not allow_ptr else ["r", "i", "t"]
    cond_vars = while_mut_vars + (["n"] if allow_ptr else [])
    read_vars = cond_vars + (["p"] if allow_ptr else [])

    pre_guard = ""
    if rng.random() < 0.18:
        pre_guard = "    " + _rand_atomic_stmt(rng, ["t"] if allow_ptr else scalar_args, scalar_args, earned_helpers, allow_ptr=False, in_loop=False) + "\n"
        if "t " in pre_guard or "t++" in pre_guard or "t--" in pre_guard:
            pre_guard = ""

    init_r = (
        str(rng.choice(["0", "0", "1"] + scalar_args + (["p[0]"] if allow_ptr else [])))
        if rng.random() < 0.84
        else _rand_expr(rng, scalar_args + (["p"] if allow_ptr else []), 1, earned_helpers, allow_ptr=allow_ptr)
    )
    init_i = str(rng.choice(["0", "0", "1", "2"]))
    # Start with minimal 1-statement loop bodies first (65%), growing to 2-3 statements (35%)!
    n_loop_stmts = 1 if rng.random() < 0.65 else int(rng.integers(2, 4))

    if rng.random() < 0.62:
        l_cond = _rand_cond(rng, cond_vars, 0 if rng.random() < 0.80 else 1, allow_ptr=False)
        step_choice = "i++" if rng.random() < 0.75 else str(rng.choice(["i += 1", "i += 2", "i--"]))
        inner = "\n".join(
            "        " + _rand_atomic_stmt(rng, for_mut_vars, read_vars, earned_helpers, allow_ptr=allow_ptr, in_loop=True)
            for _ in range(n_loop_stmts)
        )
        ret_e = (
            str(rng.choice(["r", "i", "t"] + scalar_args))
            if rng.random() < 0.75
            else _rand_expr(rng, cond_vars, 1, earned_helpers, allow_ptr=False)
        )
        arr_guard = "    if (n <= 0) return 0;\n" if (allow_ptr and "p[0]" in init_r) else ""
        return (
            f"{hdr}\n"
            f"{arr_guard}"
            f"{pre_guard}"
            f"    int64_t r = {init_r};\n"
            f"    int64_t t = 0;\n"
            f"    for (int64_t i = {init_i}; {l_cond}; {step_choice}) {{\n"
            f"{inner}\n"
            f"    }}\n"
            f"    return {ret_e};\n"
            f"}}\n"
        )
    else:
        l_cond = _rand_cond(rng, cond_vars, 0 if rng.random() < 0.75 else 1, allow_ptr=False)
        inner = "\n".join(
            "        " + _rand_atomic_stmt(rng, while_mut_vars, read_vars, earned_helpers, allow_ptr=allow_ptr, in_loop=True)
            for _ in range(n_loop_stmts)
        )
        ret_e = (
            str(rng.choice(["r", "i", "t"] + scalar_args))
            if rng.random() < 0.75
            else _rand_expr(rng, cond_vars, 1, earned_helpers, allow_ptr=False)
        )
        arr_guard = "    if (n <= 0) return 0;\n" if (allow_ptr and "p[0]" in init_r) else ""
        return (
            f"{hdr}\n"
            f"{arr_guard}"
            f"{pre_guard}"
            f"    int64_t r = {init_r};\n"
            f"    int64_t i = {init_i};\n"
            f"    int64_t t = 0;\n"
            f"    while {l_cond} {{\n"
            f"{inner}\n"
            f"    }}\n"
            f"    return {ret_e};\n"
            f"}}\n"
        )


PAREN_SUBEXPR_RE = re.compile(r"\([^()]+\)")


def recombine_own_verified_c(
    rng: np.random.Generator,
    own_verified_pool: Sequence[str],
    arity_kind: str,
    earned_helpers: Sequence[Tuple[str, int]] = (),
) -> str:
    """
    Mutates or crosses over ONLY functions that Clover ITSELF previously invented & verified!
    """
    target_hdr = {
        "s1": "int64_t f(int64_t x)",
        "s2": "int64_t f(int64_t x, int64_t y)",
        "s3": "int64_t f(int64_t x, int64_t y, int64_t z)",
        "arr": "int64_t f(const int64_t *p, int64_t n)",
    }[arity_kind]
    matching = [fn_c for fn_c in own_verified_pool if fn_c.startswith(target_hdr)]
    if not matching or rng.random() < 0.35:
        return babble_pure_c11_function(rng, arity_kind, earned_helpers)

    parent = str(rng.choice(matching))
    if "{" not in parent:
        return babble_pure_c11_function(rng, arity_kind, earned_helpers)
    head, body = parent.split("{", 1)
    spans = list(PAREN_SUBEXPR_RE.finditer(body))
    allow_ptr = (arity_kind == "arr")
    vars_av = {
        "s1": ["x", "r", "i"],
        "s2": ["x", "y", "r", "i"],
        "s3": ["x", "y", "z", "r"],
        "arr": ["n", "r", "i", "p"],
    }[arity_kind]

    if spans and rng.random() < 0.65:
        sp = spans[int(rng.integers(0, len(spans)))]
        if len(matching) >= 2 and rng.random() < 0.50:
            donor = str(rng.choice(matching)).split("{", 1)[1]
            d_spans = list(PAREN_SUBEXPR_RE.finditer(donor))
            repl = d_spans[int(rng.integers(0, len(d_spans)))].group(0) if d_spans else _rand_expr(rng, vars_av, 1, earned_helpers, allow_ptr)
        else:
            repl = _rand_expr(rng, vars_av, int(rng.integers(1, 3)), earned_helpers, allow_ptr)
        return head + "{" + body[: sp.start()] + repl + body[sp.end() :]

    ops_swaps = [("+", "-"), ("-", "+"), ("<", "<="), ("<=", "<"), (">", ">="), ("&", "^"), ("^", "|"), ("==", "!=")]
    old_op, new_op = ops_swaps[int(rng.integers(0, len(ops_swaps)))]
    if old_op in body:
        return head + "{" + body.replace(old_op, new_op, 1)
    return babble_pure_c11_function(rng, arity_kind, earned_helpers)

