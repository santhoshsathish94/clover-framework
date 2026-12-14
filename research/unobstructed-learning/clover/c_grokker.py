"""
Clover Cycle 20 — Clock-Style Emergent Geometric Reasoning for C Programming
============================================================================
Zero pre-baked geometry (`0` cos/sin, `0` bit decompositions, scrambled `perm[0..63]`
value token IDs so even integer order is hidden!) + Zero Python `emit_c11()` wrappers:

  1. `BlankCSnippet3DGrokker`:
     - Tokenizes raw C snippets character/lexeme-by-lexeme (`return`, `if`, `for`, `+`, `-`,
       `^`, `&`, `|`, `<<`, `>>`, `?`, `:`, `*(p + ...)`, etc.) with `N(0, 1/sqrt(d))` weights.
     - Embeds scrambled value tokens `perm[a], perm[b]` with `N(0, 1/sqrt(d))` weights.
     - Contracts `(u_a, u_b, u_code)` inside a trainable 3D/bilinear tensor core under strong
       simplicity pressure (`weight_decay = 1.5`) on `45%` of `(a, b)` pairs (`55%` unseen!).
  2. `blind_posthoc_geometry_tomography(E_unscrambled)`:
     - Applied STRICTLY AFTER grokking (`Golden Rule: Look Before You Name!`):
       measures without prior bias how much of the emergent weight variance lives in:
         (a) Circular Fourier harmonics (`DFT` modes — circles/tori),
         (b) Boolean Hypercube parity characters (`6D Walsh-Hadamard FWHT` on `(Z_2)^6`),
         (c) Monotonic 1D Order Manifold (`Spearman rank correlation` of principal axes),
         (d) Effective SVD Rank (`95%` & `99%` singular energy).
  3. `RawCTokenPolicyGrokker`:
     - Neural autoregressive token policy over `76` raw C tokens (`#include <stdint.h>`,
       `int64_t`, `const int64_t*`, `for`, `while`, `if`, `a[i]`, `&`, `^`, `-`, `;`, `{`, `}`...).
     - Emits raw `.c` files purely via `"".join(tokens)` (`0` templates / `0` Python printers!),
       compiles via `gcc -O2 -Wall -Werror`, reinforces via `gcc` + execution reward + MDL
       length penalty, and verifies on `500` unseen `64`-bit `int64_t` + array fuzz tests.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import subprocess
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Raw C Lexer & Blank-Slate 3D Grokker (`Half A` — Mental C Execution)
# ---------------------------------------------------------------------------

C_LEX_PATTERN = re.compile(
    r"(<<|>>|<=|>=|==|!=|\+\+|\+=|-=|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[+\-*/%&|^<>?:;=(){}\[\],])"
)


class RawCLexicon:
    def __init__(self):
        base_tokens = [
            "<PAD>", "<BOS>", "<EOS>",
            "int", "const", "return", "if", "else", "for", "while",
            "a", "b", "i", "r", "s", "p",
            "0", "1", "2", "3", "4", "7", "63",
            "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>",
            "<", ">", "<=", ">=", "==", "!=", "?", ":", "=", "+=", "-=", "++",
            "(", ")", "{", "}", "[", "]", ";", ",",
        ]
        self.tok2id = {t: idx for idx, t in enumerate(base_tokens)}
        self.id2tok = list(base_tokens)

    def encode(self, c_code: str, max_len: int = 36) -> List[int]:
        toks = C_LEX_PATTERN.findall(c_code)
        ids = [self.tok2id["<BOS>"]]
        for t in toks[: max_len - 2]:
            if t not in self.tok2id:
                self.tok2id[t] = len(self.id2tok)
                self.id2tok.append(t)
            ids.append(self.tok2id[t])
        ids.append(self.tok2id["<EOS>"])
        while len(ids) < max_len:
            ids.append(0)
        return ids


class RMSNormTorch(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.scale


class BlankCSnippet3DGrokker(nn.Module):
    """
    Pure random `N(0, 1/sqrt(d_wide))` initialization (`0` cos/sin, `0` bit hints,
    `0` numeric ordering — `ta` and `tb` are scrambled opaque IDs `0..63`!).
    """

    def __init__(self, n_vals: int = 64, c_vocab: int = 64, d_wide: int = 256, r_cube: int = 36):
        super().__init__()
        self.n_vals = n_vals
        self.d_wide = d_wide
        self.r_cube = r_cube

        # Opaque value embedding table (shared across input & output gauge, blank Gaussian!)
        self.val_emb = nn.Embedding(n_vals, d_wide)
        nn.init.normal_(self.val_emb.weight, std=1.0 / math.sqrt(d_wide))

        # Raw C snippet token encoder (blank Gaussian!)
        self.code_emb = nn.Embedding(c_vocab, d_wide, padding_idx=0)
        nn.init.normal_(self.code_emb.weight, std=1.0 / math.sqrt(d_wide))
        with torch.no_grad():
            self.code_emb.weight[0].zero_()
        self.pos_emb = nn.Parameter(torch.randn(1, 36, d_wide) / math.sqrt(d_wide))
        self.code_attn_q = nn.Linear(d_wide, d_wide, bias=False)
        self.code_mlp = nn.Sequential(
            nn.Linear(d_wide, d_wide, bias=False),
            nn.GELU(),
            nn.Linear(d_wide, r_cube, bias=False),
        )

        # Asymmetric 3D + Bilinear Cube Core (`(u_a, u_b, u_code) -> z_out`)
        self.P_a = nn.Linear(d_wide, r_cube, bias=False)
        self.P_b = nn.Linear(d_wide, r_cube, bias=False)
        self.norm_a = RMSNormTorch(r_cube)
        self.norm_b = RMSNormTorch(r_cube)
        self.norm_c = RMSNormTorch(r_cube)

        # 3D interaction tensor W_ab[r, r, r] modulated by raw C code embedding `u_c`!
        self.W_ab = nn.Parameter(torch.randn(r_cube, r_cube, r_cube) / r_cube)
        self.W_ca = nn.Parameter(torch.randn(r_cube, r_cube, r_cube) / r_cube)
        self.W_cb = nn.Parameter(torch.randn(r_cube, r_cube, r_cube) / r_cube)
        self.res_mlp = nn.Sequential(
            nn.Linear(r_cube * 3, d_wide, bias=False),
            nn.GELU(),
            nn.Linear(d_wide, d_wide, bias=False),
        )
        self.out_norm = RMSNormTorch(d_wide)

    def encode_c_tokens(self, code_ids: torch.Tensor) -> torch.Tensor:
        # code_ids: [B, L]
        mask = (code_ids != 0).float().unsqueeze(-1)
        h = (self.code_emb(code_ids) + self.pos_emb[:, : code_ids.shape[1], :]) * mask
        # Lightweight self-pooling over raw C tokens
        scores = (self.code_attn_q(h).sum(dim=-1, keepdim=True) / math.sqrt(self.d_wide))
        scores = scores.masked_fill(mask == 0, -1e9)
        w = torch.softmax(scores, dim=1)
        pooled = (h * w).sum(dim=1)
        return self.norm_c(self.code_mlp(pooled))

    def forward(self, ta: torch.Tensor, tb: torch.Tensor, code_ids: torch.Tensor) -> torch.Tensor:
        ea = self.val_emb(ta)
        eb = self.val_emb(tb)
        ua = self.norm_a(self.P_a(ea))
        ub = self.norm_b(self.P_b(eb))
        uc = self.encode_c_tokens(code_ids)

        # Pairwise + Code-conditioned 3D contractions
        zab = torch.einsum("bi,bj,ijk->bk", ua, ub, self.W_ab) * uc
        zca = torch.einsum("bi,bj,ijk->bk", uc, ua, self.W_ca)
        zcb = torch.einsum("bi,bj,ijk->bk", uc, ub, self.W_cb)

        z = self.out_norm(self.res_mlp(torch.cat([zab, zca, zcb], dim=-1)))
        # Tie readout to normalized `val_emb` so geometry forms directly in `val_emb`!
        w_out = F.normalize(self.val_emb.weight, dim=-1)
        logits = (z @ w_out.T) * 4.0
        return logits


# ---------------------------------------------------------------------------
# 2. Blind Post-Hoc Geometric Tomography (`Golden Rule: Look Before You Name!`)
# ---------------------------------------------------------------------------

def fwht_64_matrix() -> np.ndarray:
    """Exact 64x64 orthonormal Boolean Hypercube `(Z_2)^6` Walsh-Hadamard basis `(-1)^{<m, bits(v)>} / 8`."""
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        H = np.block([[H, H], [H, -H]])
    return H / 8.0


def real_dft_64_matrix() -> Tuple[np.ndarray, List[str]]:
    """Exact 64x64 orthonormal Real Circular Fourier basis (`k=0..32`)."""
    N = 64
    v = np.arange(N, dtype=np.float64)
    cols = [np.ones(N) / math.sqrt(N)]
    names = ["DC_0"]
    for k in range(1, N // 2):
        th = 2.0 * math.pi * k * v / N
        cols.append(np.cos(th) * math.sqrt(2.0 / N))
        cols.append(np.sin(th) * math.sqrt(2.0 / N))
        names.append(f"cos_{k}")
        names.append(f"sin_{k}")
    cols.append(np.cos(math.pi * v) / math.sqrt(N))
    names.append("nyquist_32")
    return np.stack(cols, axis=1), names


def spearman_abs(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry)) + 1e-12
    return abs(float(np.dot(rx, ry)) / denom)


def blind_posthoc_geometry_tomography(E_unscrambled: np.ndarray) -> Dict[str, object]:
    """
    Takes `E_unscrambled` `[64, d_wide]` (ordered `0..63` ONLY AFTER training finished!)
    and measures without assumptions what geometry emerged inside the weights.
    """
    E = np.asarray(E_unscrambled, dtype=np.float64)
    E_centered = E - E.mean(axis=0, keepdims=True)
    total_energy = float(np.sum(E_centered ** 2)) + 1e-12

    # 1. Singular spectrum & effective crystallized rank
    U, S, Vt = np.linalg.svd(E_centered, full_matrices=False)
    cum_e = np.cumsum(S ** 2) / total_energy
    rank_90 = int(np.searchsorted(cum_e, 0.90) + 1)
    rank_98 = int(np.searchsorted(cum_e, 0.98) + 1)

    # 2. Circular Fourier (`DFT`) concentration (top-6 harmonics out of 32 frequencies)
    F_dft, _ = real_dft_64_matrix()
    dft_coeffs = F_dft.T @ E_centered  # [64, d]
    # Group into 32 frequency pairs (k=1..31 + nyquist)
    harm_energies = []
    for k in range(1, 32):
        e_k = float(np.sum(dft_coeffs[2 * k - 1 : 2 * k + 1] ** 2))
        harm_energies.append((k, e_k / total_energy))
    harm_energies.append((32, float(np.sum(dft_coeffs[63:64] ** 2)) / total_energy))
    harm_energies.sort(key=lambda t: t[1], reverse=True)
    top6_dft_share = sum(val for _, val in harm_energies[:6])

    # 3. Boolean Hypercube (`(Z_2)^6` Walsh-Hadamard `FWHT`) concentration:
    #    Specifically separate single-bit coordinate axes (Hamming weight 1: masks 1,2,4,8,16,32 = 6 modes!)
    #    and top-12 Walsh-Hadamard characters!
    H_walsh = fwht_64_matrix()
    walsh_coeffs = H_walsh.T @ E_centered  # [64, d]; row m corresponds to bitmask m!
    mode_energies = [(m, float(np.sum(walsh_coeffs[m] ** 2)) / total_energy) for m in range(1, 64)]
    single_bit_masks = {1, 2, 4, 8, 16, 32}
    single_bit_hypercube_share = sum(val for m, val in mode_energies if m in single_bit_masks)
    mode_energies.sort(key=lambda t: t[1], reverse=True)
    top6_walsh_share = sum(val for _, val in mode_energies[:6])
    top12_walsh_share = sum(val for _, val in mode_energies[:12])

    # 4. Monotone 1D Number-Line Order Alignment (`max Spearman |rho|` across top-8 PCs with `0..63`)
    v_lin = np.arange(64, dtype=np.float64)
    pc_spearmans = [round(spearman_abs(U[:, idx], v_lin), 4) for idx in range(min(8, U.shape[1]))]
    max_monotone_spearman = max(pc_spearmans)

    return {
        "effective_rank_90pct_of_256": rank_90,
        "effective_rank_98pct_of_256": rank_98,
        "top6_circular_dft_energy_pct": round(100.0 * top6_dft_share, 2),
        "top_circular_harmonics": [(k, round(100.0 * v, 2)) for k, v in harm_energies[:4]],
        "single_bit_6d_hypercube_energy_pct": round(100.0 * single_bit_hypercube_share, 2),
        "top6_boolean_walsh_energy_pct": round(100.0 * top6_walsh_share, 2),
        "top12_boolean_walsh_energy_pct": round(100.0 * top12_walsh_share, 2),
        "top_boolean_bitmasks": [(m, round(100.0 * v, 2)) for m, v in mode_energies[:6]],
        "max_1d_numberline_spearman": round(max_monotone_spearman, 4),
        "top4_pc_coords_64x4": (U[:, :4] * S[:4]).tolist(),
    }


# ---------------------------------------------------------------------------
# 3. Raw C Token Autoregressive Generator + `gcc -O2 -Wall -Werror` Verifier
#    (`Half B` — ZERO Python `emit_c11()` templates!)
# ---------------------------------------------------------------------------

RAW_C_VOCAB: List[str] = [
    "<PAD>", "<BOS>", "<EOS>",
    "#include <stdint.h>\n",
    "int64_t ", "const int64_t* ", "f(", ", ", ") {\n", "}\n",
    "    ", "return ", "if (", ") ", "else ", "while (", "for (",
    "x", "y", "z", "a", "n", "r", "i", "t",
    "[", "]", "(", ")", "{", "}", ";\n", "; ",
    " = ", " + ", " - ", " * ", " & ", " | ", " ^ ", " << ", " >> ",
    " < ", " > ", " <= ", " >= ", " == ", " != ",
    " += ", " -= ", " ^= ", " &= ", " >>= ", "++",
    "-", "~", "0", "1", "2", "63",
]


class RawCTokenGeneratorNet(nn.Module):
    """
    Compact Causal Transformer Decoder that emits raw `.c` source token-by-token (`"".join(...)`).
    Conditioned on a learned problem-spec embedding derived ONLY from `(signature_type, I/O table)`!
    """

    def __init__(self, n_tasks: int, vocab_size: int = len(RAW_C_VOCAB), d_model: int = 192, n_heads: int = 6, n_layers: int = 3, max_len: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.task_emb = nn.Embedding(n_tasks, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.04)
        nn.init.normal_(self.pos_emb.weight, std=0.04)
        nn.init.normal_(self.task_emb.weight, std=0.04)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, task_ids: torch.Tensor, seq_ids: torch.Tensor) -> torch.Tensor:
        B, L = seq_ids.shape
        pos = torch.arange(L, device=seq_ids.device).unsqueeze(0)
        h = self.tok_emb(seq_ids) + self.pos_emb(pos) + self.task_emb(task_ids).unsqueeze(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(L, device=seq_ids.device)
        h = self.blocks(h, mask=causal_mask)
        return self.head(self.ln_f(h))

    @torch.no_grad()
    def sample_raw_c_batch(
        self,
        task_id: int,
        batch_size: int,
        prefix_ids: List[int],
        temperature: float = 0.85,
        max_new_tokens: int = 42,
        device: torch.device = torch.device("cuda"),
    ) -> Tuple[List[List[int]], List[str]]:
        self.eval()
        seq = torch.tensor([prefix_ids] * batch_size, dtype=torch.long, device=device)
        t_ids = torch.full((batch_size,), task_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        eos_id = RAW_C_VOCAB.index("<EOS>")

        for _ in range(max_new_tokens):
            if seq.shape[1] >= self.max_len:
                break
            logits = self.forward(t_ids, seq)[:, -1, :] / max(temperature, 1e-3)
            logits[:, 0] = -1e9  # mask PAD
            logits[:, 1] = -1e9  # mask BOS
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
            nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
            seq = torch.cat([seq, nxt.unsqueeze(-1)], dim=-1)
            finished |= (nxt == eos_id)
            if bool(finished.all()):
                break

        out_id_lists: List[List[int]] = []
        out_c_strings: List[str] = []
        for row in seq.cpu().tolist():
            trimmed = []
            c_parts = []
            for tid in row:
                trimmed.append(tid)
                if tid == eos_id:
                    break
                if tid >= 3:
                    c_parts.append(RAW_C_VOCAB[tid])
            out_id_lists.append(trimmed)
            # Pure raw concatenation of generated C tokens — ZERO templates or post-formatting!
            out_c_strings.append("".join(c_parts))
        return out_id_lists, out_c_strings


def tokenize_raw_c_exact(c_src: str) -> List[int]:
    """Greedy longest-match tokenizer into `RAW_C_VOCAB` (`verifies "".join(tokens) == c_src`!)."""
    vocab_tokens = [(idx, tok) for idx, tok in enumerate(RAW_C_VOCAB) if idx >= 3]
    vocab_tokens.sort(key=lambda pair: len(pair[1]), reverse=True)
    ids = [RAW_C_VOCAB.index("<BOS>")]
    pos = 0
    while pos < len(c_src):
        matched = False
        for tid, tok in vocab_tokens:
            if c_src.startswith(tok, pos):
                ids.append(tid)
                pos += len(tok)
                matched = True
                break
        if not matched:
            raise ValueError(f"Untokenizable C slice at {pos}: {c_src[pos:pos+20]!r}")
    ids.append(RAW_C_VOCAB.index("<EOS>"))
    reconstructed = "".join(RAW_C_VOCAB[i] for i in ids if i >= 3)
    assert reconstructed == c_src, f"Roundtrip mismatch:\n{reconstructed}\nvs\n{c_src}"
    return ids


def compile_and_test_raw_c(
    raw_c_source: str,
    sig_kind: str,
    test_inputs: Sequence[Tuple],
    expected_outputs: Sequence[int],
    build_dir: str,
) -> Dict[str, object]:
    """
    Compiles raw neural-emitted C source directly with `gcc -O2 -Wall -Werror -shared -fPIC`
    plus a standalone C test-runner subprocess with a strict `0.25s` timeout so infinite loops
    written during exploration never hang the process!
    """
    os.makedirs(build_dir, exist_ok=True)
    h = f"{hashlib.blake2b(raw_c_source.encode('utf-8'), digest_size=8).hexdigest()}_{threading.get_ident()}"
    c_file = os.path.join(build_dir, f"cand_{h}.c")
    bin_file = os.path.join(build_dir, f"cand_{h}.bin")

    # Build a tiny C harness main() in a SEPARATE translation string linked after `raw_c_source`
    # so `raw_c_source` itself must be a 100% valid standalone C function `#include <stdint.h> ... int64_t f(...) { ... }`!
    harness_lines = [
        raw_c_source,
        "\n#include <stdio.h>",
        "int main(void) {",
        "    int64_t ok = 0;",
    ]
    for idx, (inp, exp) in enumerate(zip(test_inputs, expected_outputs)):
        if sig_kind == "1_int":
            harness_lines.append(f"    if (f({int(inp[0])}LL) == {int(exp)}LL) ok++;")
        elif sig_kind == "2_int":
            harness_lines.append(f"    if (f({int(inp[0])}LL, {int(inp[1])}LL) == {int(exp)}LL) ok++;")
        elif sig_kind == "3_int":
            harness_lines.append(f"    if (f({int(inp[0])}LL, {int(inp[1])}LL, {int(inp[2])}LL) == {int(exp)}LL) ok++;")
        elif sig_kind == "arr_n":
            arr_vals = ", ".join(f"{int(v)}LL" for v in inp[0]) if len(inp[0]) > 0 else "0LL"
            harness_lines.append(f"    {{ const int64_t _a{idx}[] = {{{arr_vals}}}; if (f(_a{idx}, {int(inp[1])}LL) == {int(exp)}LL) ok++; }}")
    harness_lines.append('    printf("%lld\\n", (long long)ok);')
    harness_lines.append("    return 0;")
    harness_lines.append("}")

    with open(c_file, "w", encoding="utf-8") as fp:
        fp.write("\n".join(harness_lines))

    comp = subprocess.run(
        ["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", c_file, "-o", bin_file],
        capture_output=True,
        text=True,
    )
    if comp.returncode != 0:
        try:
            os.remove(c_file)
        except OSError:
            pass
        return {"compiled": False, "passed": 0, "total": len(expected_outputs), "err": comp.stderr[:240]}

    try:
        run = subprocess.run([bin_file], capture_output=True, text=True, timeout=0.20)
        passed = int(run.stdout.strip()) if run.returncode == 0 and run.stdout.strip().isdigit() else 0
        timed_out = False
    except subprocess.TimeoutExpired:
        passed = 0
        timed_out = True
    finally:
        for p in (c_file, bin_file):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass

    return {
        "compiled": True,
        "timed_out": timed_out,
        "passed": passed,
        "total": len(expected_outputs),
    }
