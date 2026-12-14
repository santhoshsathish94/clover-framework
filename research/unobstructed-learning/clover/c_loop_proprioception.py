"""
Clover C Execution Proprioception & Neural Loop-Dynamics World Model (`Cycles 33–35`)
====================================================================================
Zero grammar restrictions (`dead while(2^2)`, `infinite while(n)`, `for`, `while`,
`break`, `continue`, early `return`, nested loops, `uint64_t* bits`, and
`__builtin_popcountll` are ALL permitted in the raw unrestricted C AST!).

Instead of human grammar surgery:
  1. `instrumented_c_render`: attaches lightweight generic hardware counters
     (`_lp0, _lp1` loop trip counts, `_br_t, _br_f` branch activity, `_ear` early
     loop exits, `_bw, _br` bit-buffer writes/reads) — 100% domain-agnostic (zero
     math or prime rules!).
  2. `CloverCLoopWorldModel` (`PyTorch CUDA`): learns from Clover's own open C play
     to predict from raw C tokens BEFORE compilation whether a program's loops will:
       - be dead (`0` trips),
       - spin-lock (`hit _step_cap`),
       - halt cleanly and scale with input `n`,
       - exercise live conditional branches & memory/bit operations!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Unrestricted Imperative C AST (`while`, `for`, `if/else`, `break`, `continue`,
# `return`, `+=`, `-=`, `*=`, `>>=`, `<<=`, `uint64_t* bits`, `popcount`)
# ---------------------------------------------------------------------------

C_VARS = ["a", "b", "c", "r"]
C_ATOMS = ["n", "k", "a", "b", "c", "r", "0", "1", "2"]
C_BIN_OPS = ["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", "<", "<=", ">", ">=", "==", "!="]
C_UN_OPS = ["-", "~", "!"]
C_ASSIGN_OPS = ["=", "+=", "-=", "*=", ">>=", "<<=", "|=", "^="]


@dataclass
class UExpr:
    kind: str  # "atom", "un", "bin", "gbit", "popword", "popbits"
    op: str = ""
    ch: Tuple["UExpr", ...] = ()

    def to_c(self, inst: bool = False) -> str:
        if self.kind == "atom":
            return self.op
        if self.kind == "un":
            return f"({self.op}{self.ch[0].to_c(inst)})"
        if self.kind == "bin":
            l = self.ch[0].to_c(inst)
            r = self.ch[1].to_c(inst)
            if self.op == "/":
                return f"(({r}) != 0 ? ({l}) / ({r}) : 0)"
            if self.op == "%":
                return f"(({r}) != 0 ? ({l}) % ({r}) : 0)"
            if self.op in ("<<", ">>"):
                return f"(({l}) {self.op} (({r}) & 63))"
            return f"({l} {self.op} {r})"
        if self.kind == "gbit":
            hm = ", &_br" if inst else ", NULL"
            return f"_gbit_i(bits, {self.ch[0].to_c(inst)}, max_b{hm})"
        if self.kind == "popword":
            return f"((int64_t)__builtin_popcountll((uint64_t)({self.ch[0].to_c(inst)})))"
        if self.kind == "popbits":
            hm = ", &_br" if inst else ", NULL"
            return f"_pop_unset_range_i(bits, {self.ch[0].to_c(inst)}, {self.ch[1].to_c(inst)}, max_b{hm})"
        raise ValueError(self.kind)


@dataclass
class UStmt:
    kind: str  # "assign", "sbit", "xbit", "if_block", "if_ret", "if_break", "while_loop", "for_loop"
    var: str = "a"
    assign_op: str = "="
    e1: Optional[UExpr] = None
    e2: Optional[UExpr] = None
    e3: Optional[UExpr] = None
    body: Tuple["UStmt", ...] = ()
    else_body: Tuple["UStmt", ...] = ()

    def to_c(self, ind: int = 1, has_bits: bool = False, inst: bool = False, loop_slot: List[int] | None = None) -> str:
        if loop_slot is None:
            loop_slot = [0]
        pad = "    " * ind
        if self.kind == "assign":
            rhs = self.e1.to_c(inst)  # type: ignore[union-attr]
            if self.assign_op in (">>=", "<<="):
                return f"{pad}{self.var} {self.assign_op} (({rhs}) & 63);"
            return f"{pad}{self.var} {self.assign_op} {rhs};"
        if self.kind == "sbit" and has_bits:
            hm = ", &_bw" if inst else ", NULL"
            return f"{pad}_sbit_i(bits, {self.e1.to_c(inst)}, max_b{hm});"  # type: ignore[union-attr]
        if self.kind == "xbit" and has_bits:
            hm = ", &_bw" if inst else ", NULL"
            return f"{pad}_xbit_i(bits, {self.e1.to_c(inst)}, max_b{hm});"  # type: ignore[union-attr]
        if self.kind == "if_ret":
            c_s = self.e1.to_c(inst)  # type: ignore[union-attr]
            r_s = self.e2.to_c(inst)  # type: ignore[union-attr]
            if inst:
                return f"{pad}if ({c_s}) {{ _br_t++; _ear++; return {r_s}; }} else {{ _br_f++; }}"
            return f"{pad}if ({c_s}) return {r_s};"
        if self.kind == "if_break":
            c_s = self.e1.to_c(inst)  # type: ignore[union-attr]
            if inst:
                return f"{pad}if ({c_s}) {{ _br_t++; _ear++; break; }} else {{ _br_f++; }}"
            return f"{pad}if ({c_s}) break;"
        if self.kind == "if_block":
            c_s = self.e1.to_c(inst)  # type: ignore[union-attr]
            b_in = "\n".join(s.to_c(ind + 1, has_bits, inst, loop_slot) for s in self.body)
            if self.else_body:
                e_in = "\n".join(s.to_c(ind + 1, has_bits, inst, loop_slot) for s in self.else_body)
                if inst:
                    return f"{pad}if ({c_s}) {{\n{pad}    _br_t++;\n{b_in}\n{pad}}} else {{\n{pad}    _br_f++;\n{e_in}\n{pad}}}"
                return f"{pad}if ({c_s}) {{\n{b_in}\n{pad}}} else {{\n{e_in}\n{pad}}}"
            if inst:
                return f"{pad}if ({c_s}) {{\n{pad}    _br_t++;\n{b_in}\n{pad}}} else {{ _br_f++; }}"
            return f"{pad}if ({c_s}) {{\n{b_in}\n{pad}}}"
        if self.kind == "while_loop":
            l_id = min(loop_slot[0], 1)
            loop_slot[0] += 1
            c_s = self.e1.to_c(inst)  # type: ignore[union-attr]
            b_in = "\n".join(s.to_c(ind + 1, has_bits, inst, loop_slot) for s in self.body)
            lp_inc = f"{pad}    _lp{l_id}++;\n" if inst else ""
            return f"{pad}while (({c_s}) && (++_steps < _step_cap)) {{\n{lp_inc}{b_in}\n{pad}}}"
        if self.kind == "for_loop":
            l_id = min(loop_slot[0], 1)
            loop_slot[0] += 1
            init_s = f"{self.var} = {self.e1.to_c(inst)}"  # type: ignore[union-attr]
            cond_s = self.e2.to_c(inst)  # type: ignore[union-attr]
            if self.assign_op in (">>=", "<<="):
                step_s = f"{self.var} {self.assign_op} (({self.e3.to_c(inst)}) & 63)"  # type: ignore[union-attr]
            else:
                step_s = f"{self.var} {self.assign_op} {self.e3.to_c(inst)}"  # type: ignore[union-attr]
            b_in = "\n".join(s.to_c(ind + 1, has_bits, inst, loop_slot) for s in self.body)
            lp_inc = f"{pad}    _lp{l_id}++;\n" if inst else ""
            return f"{pad}for ({init_s}; ({cond_s}) && (++_steps < _step_cap); {step_s}) {{\n{lp_inc}{b_in}\n{pad}}}"
        return f"{pad};"


@dataclass
class UProg:
    inits: Tuple[str, str, str, str]  # initial exprs for a, b, c, r
    stmts: Tuple[UStmt, ...]
    ret: UExpr

    def to_clean_c(self, fn_name: str = "f", has_bits: bool = False, has_k: bool = False, step_cap: int = 200_000) -> str:
        ia, ib, ic, ir = self.inits
        if has_bits and has_k:
            sig = f"int64_t {fn_name}(uint64_t* bits, int64_t n, int64_t k, int64_t max_b)"
            k_line = ""
        elif has_bits:
            sig = f"int64_t {fn_name}(uint64_t* bits, int64_t n, int64_t max_b)"
            k_line = "    int64_t k = 2;\n"
        else:
            sig = f"int64_t {fn_name}(int64_t n)"
            k_line = "    int64_t k = 2, max_b = 0; uint64_t* bits = NULL;\n"

        lines = [
            f"{sig} {{",
            f"{k_line}    int64_t a = {ia}, b = {ib}, c = {ic}, r = {ir};",
            f"    int64_t _steps = 0, _step_cap = {step_cap}LL;",
        ]
        lslot = [0]
        for s in self.stmts:
            lines.append(s.to_c(1, has_bits=has_bits, inst=False, loop_slot=lslot))
        lines.append(f"    return {self.ret.to_c(False)};")
        lines.append("}")
        return "\n".join(lines)

    def to_instrumented_c(self, fn_name: str = "f_inst", has_bits: bool = False, has_k: bool = False, step_cap: int = 50_000) -> str:
        ia, ib, ic, ir = self.inits
        sig = (
            f"static int64_t {fn_name}(uint64_t* bits, int64_t n, int64_t k, int64_t max_b, TraceObs* _obs)"
            if has_bits
            else f"static int64_t {fn_name}(int64_t n, int64_t k, TraceObs* _obs)"
        )
        null_bits_decl = "" if has_bits else "    uint64_t* bits = NULL; int64_t max_b = 0;\n"
        lines = [
            f"{sig} {{",
            f"{null_bits_decl}    int64_t a = {ia}, b = {ib}, c = {ic}, r = {ir};",
            f"    int64_t _steps = 0, _step_cap = {step_cap}LL;",
            "    int64_t _lp0 = 0, _lp1 = 0, _br_t = 0, _br_f = 0, _ear = 0, _bw = 0, _br = 0;",
        ]
        lslot = [0]
        body_lines = [s.to_c(1, has_bits=has_bits, inst=True, loop_slot=lslot) for s in self.stmts]
        body_txt = "\n".join(body_lines)
        # Ensure any early `return X;` flushes `_obs` before returning!
        body_txt = re.sub(
            r"return ([^;]+);",
            r"{ _obs->lp0 += _lp0; _obs->lp1 += _lp1; _obs->br_t += _br_t; _obs->br_f += _br_f; "
            r"_obs->ear += _ear; _obs->bw += _bw; _obs->br += _br; "
            r"if (_steps >= _step_cap) _obs->spins++; return \1; }",
            body_txt,
        )
        lines.append(body_txt)
        lines.append(
            "    _obs->lp0 += _lp0; _obs->lp1 += _lp1; _obs->br_t += _br_t; _obs->br_f += _br_f; "
            "_obs->ear += _ear; _obs->bw += _bw; _obs->br += _br; "
            "if (_steps >= _step_cap) _obs->spins++;"
        )
        lines.append(f"    return {self.ret.to_c(True)};")
        lines.append("}")
        return "\n".join(lines)


INSTRUMENTED_C_HEADER = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int64_t lp0;
    int64_t lp1;
    int64_t br_t;
    int64_t br_f;
    int64_t ear;
    int64_t bw;
    int64_t br;
    int64_t spins;
} TraceObs;

static inline int64_t _gbit_i(const uint64_t* bits, int64_t idx, int64_t max_b, int64_t* rd) {
    if (rd) (*rd)++;
    if (!bits || idx < 0 || idx >= max_b) return 0;
    return (int64_t)((bits[idx >> 6] >> (idx & 63)) & 1ULL);
}
static inline void _sbit_i(uint64_t* bits, int64_t idx, int64_t max_b, int64_t* wr) {
    if (wr) (*wr)++;
    if (bits && idx >= 0 && idx < max_b) bits[idx >> 6] |= (1ULL << (idx & 63));
}
static inline void _xbit_i(uint64_t* bits, int64_t idx, int64_t max_b, int64_t* wr) {
    if (wr) (*wr)++;
    if (bits && idx >= 0 && idx < max_b) bits[idx >> 6] ^= (1ULL << (idx & 63));
}
static inline int64_t _pop_unset_range_i(const uint64_t* bits, int64_t lo, int64_t hi, int64_t max_b, int64_t* rd) {
    if (rd) (*rd)++;
    if (!bits) return 0;
    if (lo < 0) lo = 0;
    if (hi >= max_b) hi = max_b - 1;
    if (lo > hi) return 0;
    int64_t set_cnt = 0;
    int64_t w_lo = lo >> 6, w_hi = hi >> 6;
    if (w_lo == w_hi) {
        for (int64_t i = lo; i <= hi; i++) set_cnt += (int64_t)((bits[i >> 6] >> (i & 63)) & 1ULL);
    } else {
        for (int64_t i = lo; i < ((w_lo + 1) << 6); i++) set_cnt += (int64_t)((bits[i >> 6] >> (i & 63)) & 1ULL);
        for (int64_t w = w_lo + 1; w < w_hi; w++) set_cnt += (int64_t)__builtin_popcountll(bits[w]);
        for (int64_t i = (w_hi << 6); i <= hi; i++) set_cnt += (int64_t)((bits[i >> 6] >> (i & 63)) & 1ULL);
    }
    return (hi - lo + 1) - set_cnt;
}
"""


# ---------------------------------------------------------------------------
# Neural C-Loop & Execution Proprioception World Model (`GPUs 0 & 1`)
# ---------------------------------------------------------------------------

C_LEX_RE = re.compile(
    r"(>>=|<<=|\+=|-=|\*=|\|=|\^=|<=|>=|==|!=|<<|>>|\+\+|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[+\-*/%&|^<>!=();{},])"
)


class CCodeTokenizer:
    def __init__(self, max_vocab: int = 128):
        base = [
            "<PAD>", "<BOS>", "<EOS>", "<UNK>",
            "int64_t", "uint64_t", "f", "bits", "n", "k", "max_b",
            "a", "b", "c", "r", "_steps", "_step_cap",
            "while", "for", "if", "else", "return", "break",
            "_gbit_i", "_sbit_i", "_xbit_i", "_pop_unset_range_i", "__builtin_popcountll",
            "0", "1", "2", "63", "NULL",
            "=", "+=", "-=", "*=", ">>=", "<<=", "|=", "^=",
            "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", "~", "!",
            "<", "<=", ">", ">=", "==", "!=",
            "(", ")", "{", "}", ";", ",",
        ]
        self.tok2id = {t: i for i, t in enumerate(base)}
        self.max_vocab = max_vocab

    def encode(self, c_src: str, max_len: int = 128) -> List[int]:
        toks = C_LEX_RE.findall(c_src)
        ids = [1]
        for t in toks[: max_len - 2]:
            ids.append(self.tok2id.get(t, 3))
        ids.append(2)
        while len(ids) < max_len:
            ids.append(0)
        return ids


class CloverCLoopWorldModel(nn.Module):
    """
    Blank-slate `N(0, 1/sqrt(d))` Causal/Bi-directional C-AST Dynamics Predictor:
    Given ONLY raw C tokens of an unseen C function, predicts its `6`-D runtime
    proprioception vector:
      0: `p_loop_alive`       (`lp0 > 0` AND `spins == 0`: loop actually runs AND halts!)
      1: `p_no_spinlock`      (`spins == 0`: does not hang at `_step_cap`!)
      2: `p_nested_2d_alive`  (`lp1 > 0` AND `spins == 0`: nested inner loop runs & halts!)
      3: `p_live_branch`      (`br_t > 0` AND `br_f > 0`: non-tautological `if`!)
      4: `p_early_exit`       (`ear > 0`: exercises conditional early `return`/`break`!)
      5: `p_nontrivial_out`   (`outputs vary across inputs — not a constant function!`)
    """

    def __init__(self, vocab_size: int = 96, d_model: int = 192, n_heads: int = 6, n_layers: int = 3, max_len: int = 128):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.tok_emb.weight, std=1.0 / math.sqrt(d_model))
        nn.init.normal_(self.pos_emb.weight, std=1.0 / math.sqrt(d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        # 3D bilinear interaction readout over pooled token pairs!
        self.P_L = nn.Linear(d_model, 32, bias=False)
        self.P_R = nn.Linear(d_model, 32, bias=False)
        self.W_cube = nn.Parameter(torch.randn(32, 32, 32) / 32.0)
        self.head = nn.Linear(32 + d_model, 6)

    def forward(self, tok_ids: torch.Tensor) -> torch.Tensor:
        B, L = tok_ids.shape
        pad_mask = (tok_ids == 0)
        pos = torch.arange(L, device=tok_ids.device).unsqueeze(0)
        h = self.tok_emb(tok_ids) + self.pos_emb(pos)
        h = self.norm(self.encoder(h, src_key_padding_mask=pad_mask))

        valid = (~pad_mask).float().unsqueeze(-1)
        mean_pool = (h * valid).sum(dim=1) / (valid.sum(dim=1) + 1e-6)
        max_pool = h.masked_fill(pad_mask.unsqueeze(-1), -1e4).max(dim=1).values

        u = torch.tanh(self.P_L(mean_pool))
        v = torch.tanh(self.P_R(max_pool))
        z3 = torch.einsum("bi,bj,ijk->bk", u, v, self.W_cube)
        return self.head(torch.cat([z3, mean_pool], dim=-1))  # raw logits [B, 6]
