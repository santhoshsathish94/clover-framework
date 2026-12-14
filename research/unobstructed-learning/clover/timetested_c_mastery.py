"""
Clover Time-Tested C Repository Mastery (`Cycle 40`)
====================================================
Learns C directly from humanity's cleanest, permissive, decades-proven C codebases:
  - `musl libc` (MIT)
  - `picolibc / newlib` (BSD / MIT)
  - `Lua` (MIT)
  - `libtommath` (Public Domain / Unlicense — arbitrary-precision bit-limbs, GCD, primes)
  - `zlib` (Zlib — bitstreams, CRC, Adler, Huffman tables)

Key Principles:
  1. **Graduated Complexity Ladder (`Start With Simple Ones -> Grow to Bigger Ones`)**:
       - Rung A (`2–10` lines, `0` loops): pure scalar, char, bit-twiddle, accessor functions
       - Rung B (`6–28` lines, `1` flat loop): 1D pointer walks, string/array scans, accumulators
       - Rung C (`15–65` lines, nested loops / bitmaps / multi-limb): 2D algorithms, hashes, limbs
       - Rung D (`66–160` lines): sorting, state machines, prime/modular & systems routines
  2. **Multi-Solution Craft Factoring (`z_what (x) z_how` in an `Asymmetric3DCube`)**:
       Respects that a single C problem has MULTIPLE valid time-tested solutions (`pointer walk`
       vs `64-bit word mask` vs `lookup table` vs `binary shift`) by factoring problem intent
       `z_what` from `K = 8` unsupervised learned C Craft Modes `z_how`!
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Clean Portable C Function Extractor & 4-Rung Complexity Analyzer
# ---------------------------------------------------------------------------

BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
LINE_COMMENT_RE = re.compile(r"//[^\n]*")
FUNC_START_RE = re.compile(
    r"(?m)^(?:static\s+|inline\s+|const\s+|unsigned\s+|signed\s+|struct\s+\w+\s+|\w+\s+)+"
    r"\*?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*\{"
)
C_KEYWORDS_NOT_FUNC = {"if", "for", "while", "switch", "return", "sizeof", "typeof", "__attribute__"}


def canonicalize_c_spacing(src: str) -> str:
    """
    Normalizes purely superficial C formatting differences across repositories (`PDCLib` spaces inside
    parens `( const char * s )`, `OpenBSD` `void * memset(`, `musl` `a==b`) while keeping 100% valid,
    clean, readable K&R/musl C11 formatting!
    """
    out_lines: List[str] = []
    for raw_ln in src.splitlines():
        s = raw_ln.expandtabs(4).rstrip()
        if not s.strip():
            continue
        indent_len = len(s) - len(s.lstrip(" "))
        indent = " " * ((indent_len // 2) * 2)
        body = s.lstrip(" ")
        # Collapse multiple spaces outside quotes
        toks = LEX_RE.findall(body)
        rebuilt: List[str] = []
        in_q = False
        q_ch = ""
        for tk in toks:
            if in_q:
                rebuilt.append(tk)
                if tk == q_ch:
                    in_q = False
                continue
            if tk in ("'", '"'):
                in_q = True
                q_ch = tk
                rebuilt.append(tk)
                continue
            if tk in (" ", "\t", "    "):
                if rebuilt and rebuilt[-1] != " ":
                    rebuilt.append(" ")
            else:
                rebuilt.append(tk)
        line_clean = "".join(rebuilt).strip()
        # Clean spaces right inside `( ... )` and `[ ... ]` and before `,` / `;`
        line_clean = re.sub(r"\(\s+", "(", line_clean)
        line_clean = re.sub(r"\s+\)", ")", line_clean)
        line_clean = re.sub(r"\[\s+", "[", line_clean)
        line_clean = re.sub(r"\s+\]", "]", line_clean)
        line_clean = re.sub(r"\s+([,;])", r"\1", line_clean)
        # Normalize pointer declarator `* name` -> `*name` after types/const/restrict
        line_clean = re.sub(r"(\*)\s+([A-Za-z_])", r"\1\2", line_clean)
        out_lines.append(indent + line_clean)
    return "\n".join(out_lines) + "\n"


def analyze_c_complexity_and_rung(fn_code: str) -> Dict[str, object]:
    lines = [ln for ln in fn_code.splitlines() if ln.strip()]
    n_lines = len(lines)

    # Count loops & max loop nesting depth
    loop_tokens = re.findall(r"\b(for|while|do)\b", fn_code)
    n_loops = len(loop_tokens)
    n_branches = len(re.findall(r"\b(if|switch)\b|\?", fn_code))

    # Approximate loop nesting by tracking brace stack at `for`/`while`
    max_loop_depth = 0
    loop_brace_depths: List[int] = []
    cur_brace = 0
    for tok in re.findall(r"\bfor\b|\bwhile\b|\{|\}", fn_code):
        if tok in ("for", "while"):
            active = len(loop_brace_depths) + 1
            if active > max_loop_depth:
                max_loop_depth = active
            loop_brace_depths.append(cur_brace)
        elif tok == "{":
            cur_brace += 1
        elif tok == "}":
            cur_brace -= 1
            while loop_brace_depths and cur_brace <= loop_brace_depths[-1]:
                loop_brace_depths.pop()

    if n_loops == 0 and n_lines <= 12:
        rung = "A"
    elif n_loops <= 1 and max_loop_depth <= 1 and n_lines <= 28:
        rung = "B"
    elif n_lines <= 65:
        rung = "C"
    else:
        rung = "D"

    return {
        "rung": rung,
        "n_lines": n_lines,
        "n_loops": n_loops,
        "max_loop_depth": max_loop_depth,
        "n_branches": n_branches,
    }


def strip_c_comments(src: str) -> str:
    s = BLOCK_COMMENT_RE.sub("", src)
    s = LINE_COMMENT_RE.sub("", s)
    return s


def _preprocess_repo_source(repo_name: str, raw: str) -> List[Tuple[str, str]]:
    """
    Normalizes repo-specific wrapper boilerplate (`PDCLib` `#ifndef REGTEST` / `#ifdef TEST`,
    `OpenBSD` `DEF_STRONG`/`DEF_WEAK`/`DEF_BUILTIN`, `picolibc` `__PREFER_SIZE_OVER_SPEED`)
    into clean standard C11 source strings (`0` synthetic code!).
    """
    if repo_name == "pdclib":
        # Cut off `#ifdef TEST ...` unit test harness at bottom of PDCLib files
        idx_t = raw.find("#ifdef TEST")
        if idx_t >= 0:
            raw = raw[:idx_t]
        raw = re.sub(r"(?m)^#\s*ifndef\s+REGTEST\b.*$", "", raw)
        raw = re.sub(r"(?m)^#\s*endif\b.*$", "", raw)
        raw = raw.replace("_PDCLIB_restrict", "restrict")
        return [("pdclib", raw)]

    if repo_name == "openbsd_libc":
        s = re.sub(r"(?m)^\s*DEF_(?:STRONG|WEAK|BUILTIN|NONSTD)\s*\([^)]*\)\s*;?\s*$", "", raw)
        s = re.sub(r"(?m)^\s*__weak_alias\s*\([^)]*\)\s*;?\s*$", "", s)
        return [("openbsd_libc", s)]

    if repo_name == "picolibc":
        # Many picolibc string files wrap a macro-heavy word loop in `#if !defined(__PREFER_SIZE_OVER_SPEED) ... #endif`
        # followed by the clean ANSI scalar loop! Extract the clean ANSI scalar path too!
        variants = [("picolibc", raw)]
        if "__PREFER_SIZE_OVER_SPEED" in raw and "#else" not in raw:
            compact = re.sub(
                r"#if\s+!defined\(__PREFER_SIZE_OVER_SPEED\).*?#endif[^\n]*",
                "",
                raw,
                flags=re.DOTALL,
            )
            if compact != raw:
                variants.append(("picolibc_compact", compact))
        return variants

    return [(repo_name, raw)]


PRIVATE_REPO_TOKEN_RE = re.compile(
    r"\b(?:_PDCLIB_[A-Za-z0-9_]*|__libc_[A-Za-z0-9_]*|UNALIGNED_[A-Za-z0-9_]*|DETECT_NULL|TLOOP1?|weak_alias|hidden_def)\b"
)


def extract_functions_from_repos(
    repos_root: Path,
    max_per_repo: int = 900,
    include_extended_repos: bool = False,
) -> List[Dict[str, object]]:
    """
    Extracts clean, portable C functions (`no inline asm, no private macro soup`)
    across permissive gold-standard C repositories.
    """
    repo_dirs = [
        ("musl", repos_root / "musl" / "src"),
        ("picolibc", repos_root / "picolibc" / "libc"),
        ("lua", repos_root / "lua"),
        ("libtommath", repos_root / "libtommath"),
        ("zlib", repos_root / "zlib"),
    ]
    if include_extended_repos:
        repo_dirs.extend([
            ("openbsd_libc", repos_root / "openbsd_libc" / "lib" / "libc"),
            ("pdclib", repos_root / "pdclib" / "functions"),
            ("lz4", repos_root / "lz4" / "lib"),
        ])

    extracted: List[Dict[str, object]] = []
    seen_dedup: set = set()

    for repo_name, base_dir in repo_dirs:
        if not base_dir.exists():
            continue
        c_files = sorted(base_dir.rglob("*.c"))
        repo_cnt = 0
        for cf in c_files:
            rel_parts = {p.lower() for p in cf.parts}
            if rel_parts & {"x86_64", "i386", "arm", "aarch64", "mips", "powerpc", "riscv64", "s390x", "machine", "compat"}:
                continue
            try:
                raw_orig = cf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "__asm__" in raw_orig or "asm volatile" in raw_orig:
                continue

            for sub_repo, raw in _preprocess_repo_source(repo_name, raw_orig):
                clean = strip_c_comments(raw)
                for m in FUNC_START_RE.finditer(clean):
                    fname = m.group(1)
                    args_str = m.group(2).strip()
                    if fname in C_KEYWORDS_NOT_FUNC or fname.startswith("_"):
                        continue
                    open_idx = clean.find("{", m.start())
                    if open_idx < 0:
                        continue
                    depth = 0
                    end_idx = -1
                    for idx in range(open_idx, min(len(clean), open_idx + 8000)):
                        ch = clean[idx]
                        if ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                end_idx = idx
                                break
                    if end_idx < 0:
                        continue

                    fn_src = clean[m.start() : end_idx + 1].strip()
                    if "#if" in fn_src or "#ifdef" in fn_src or "#else" in fn_src:
                        continue
                    if PRIVATE_REPO_TOKEN_RE.search(fn_src):
                        continue

                    # Normalize tabs -> 4 spaces and collapse multi-line return-type headers (`size_t\nstrlen(...)`)
                    lines = [ln.expandtabs(4).rstrip() for ln in fn_src.splitlines() if ln.strip()]
                    if len(lines) < 2 or len(lines) > 150:
                        continue
                    raw_joined = "\n".join(lines)
                    head_part, body_part = raw_joined.split("{", 1)
                    sig_single_line = " ".join(head_part.split()) + " {"
                    norm_fn = canonicalize_c_spacing(sig_single_line + "\n" + body_part.lstrip("\n"))
                    sig_single_line = norm_fn.split("{", 1)[0].strip() + " {"

                    dedup_key = (fname.lower(), " ".join(norm_fn.split()))
                    if dedup_key in seen_dedup:
                        continue
                    seen_dedup.add(dedup_key)

                    comp = analyze_c_complexity_and_rung(norm_fn)
                    extracted.append({
                        "repo": "picolibc" if sub_repo.startswith("picolibc") else sub_repo,
                        "file": str(cf.name),
                        "func_name": fname,
                        "canonical_concept": fname.lower(),
                        "signature": sig_single_line,
                        "args": " ".join(args_str.split()),
                        "code": norm_fn,
                        **comp,
                    })
                    repo_cnt += 1
                    if repo_cnt >= max_per_repo:
                        break
                if repo_cnt >= max_per_repo:
                    break
            if repo_cnt >= max_per_repo:
                break

    return extracted


# ---------------------------------------------------------------------------
# 2. Compact C Subword/Lexeme Tokenizer (`Fast Parallel GPU Batching`)
# ---------------------------------------------------------------------------

LEX_RE = re.compile(
    r"(\\[0abfnrtv\\'\"?]|>>=|<<=|\+=|-=|\*=|/=|\|=|&=|\^=|->|<=|>=|==|!=|&&|\|\||<<|>>|\+\+|--|"
    r"[A-Za-z_][A-Za-z0-9_]*|0x[0-9A-Fa-f]+|[0-9]+|\n|\t|    |[+\-*/%&|^~!<>=?:;(){}\[\].,'\"\\$#@` ])"
)


C_RESERVED_KEEP = {
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double",
    "else", "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long",
    "register", "restrict", "return", "short", "signed", "sizeof", "static", "struct",
    "switch", "typedef", "union", "unsigned", "void", "volatile", "while",
    "size_t", "ssize_t", "ptrdiff_t", "wchar_t", "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "uintptr_t", "intptr_t", "intmax_t", "uintmax_t",
    "NULL",
}

C_MORPHEME_STEMS = (
    "uintptr", "intmax", "uintmax", "uint64", "uint32", "uint16", "uint8",
    "int64", "int32", "int16", "int8", "size", "wchar",
    "wcs", "str", "mem", "isw", "tow",
    "upper", "lower", "alpha", "digit", "xdigit", "alnum", "space", "print", "punct", "cntrl", "graph", "blank", "ascii",
    "search", "sort", "spn", "cspn", "pbrk", "cpy", "cat", "cmp", "chr", "len", "set", "move", "dup", "tok",
    "imax", "abs", "div", "tol", "toul", "tod", "tof", "atoi", "atol",
    "is", "to", "ll",
)


def split_c_identifier_compositional(ident: str) -> List[str]:
    """
    Losslessly splits C identifiers into compositional C sub-morphemes (`"".join(parts) == ident`!)
    so unseen names like `strnlen`, `strncmp`, `memcmp`, `strchr`, `llabs`, `isupper`, `wmemset`
    immediately compose from trained morphemes (`["str", "n", "len"]`, `["ll", "abs"]`, etc.)!
    """
    if ident in C_RESERVED_KEEP or len(ident) <= 3:
        return [ident]
    out: List[str] = []
    # Split on underscores while preserving `_` literally for 100% lossless decode
    chunks = re.split(r"(_+)", ident)
    for ch in chunks:
        if not ch:
            continue
        if ch[0] == "_":
            out.append(ch)
            continue
        i = 0
        n = len(ch)
        while i < n:
            matched = None
            rem_low = ch[i:].lower()
            for stem in C_MORPHEME_STEMS:
                if rem_low.startswith(stem):
                    matched = ch[i : i + len(stem)]
                    break
            if matched is not None:
                out.append(matched)
                i += len(matched)
            else:
                # Emit up to next stem boundary or max 3 chars so pieces never shatter to 1-char noise unnecessarily
                step = 1
                while step < min(3, n - i):
                    sub_low = ch[i + step :].lower()
                    if any(sub_low.startswith(st) for st in C_MORPHEME_STEMS):
                        break
                    step += 1
                out.append(ch[i : i + step])
                i += step
    return out


IDENT_FULL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
NUM_LIT_RE = re.compile(r"^(?:0x[0-9A-Fa-f]+|[0-9]+|\\[0abfnrtv\\'\"?])$")


SKEL_ID_CH = "\x1e"
SKEL_LIT_CH = "\x1f"


def skeletonize_c_body(body_src: str) -> str:
    """
    Replaces variable/function identifiers (`except C keywords/types`) with `SKEL_ID_CH` and literals
    with `SKEL_LIT_CH` so `z_how` (`how_encoder`) clusters strictly by pure C control/operator skeleton
    (`pointer-walk *p++` vs `indexed s[i]` vs `do..while(--n)` vs `word-bitmask` vs `ternary`)!
    """
    out: List[str] = []
    in_char_or_str = False
    quote_ch = ""
    for lex in LEX_RE.findall(body_src):
        if in_char_or_str:
            if lex == quote_ch:
                in_char_or_str = False
            continue
        if lex in ("'", '"'):
            in_char_or_str = True
            quote_ch = lex
            out.append(SKEL_LIT_CH)
            continue
        if IDENT_FULL_RE.match(lex):
            out.append(lex if lex in C_RESERVED_KEEP else SKEL_ID_CH)
        elif NUM_LIT_RE.match(lex):
            out.append(SKEL_LIT_CH)
        else:
            out.append(lex)
    return "".join(out)


class RepoCTokenizer:
    def __init__(self, max_vocab: int = 2048, compositional_identifiers: bool = False):
        self.special = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", SKEL_ID_CH, SKEL_LIT_CH]
        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(self.special)}
        self.id2tok: List[str] = list(self.special)
        self.max_vocab = max_vocab
        self.compositional_identifiers = compositional_identifiers

    def _lex_stream(self, txt: str) -> List[str]:
        parts: List[str] = []
        i = 0
        while i < len(txt):
            ch = txt[i]
            if ch == SKEL_ID_CH or ch == SKEL_LIT_CH:
                parts.append(ch)
                i += 1
                continue
            nxt_id = txt.find(SKEL_ID_CH, i)
            nxt_lt = txt.find(SKEL_LIT_CH, i)
            cands = [x for x in (nxt_id, nxt_lt) if x >= 0]
            end = min(cands) if cands else len(txt)
            seg = txt[i:end]
            for lex in LEX_RE.findall(seg):
                if self.compositional_identifiers and IDENT_FULL_RE.match(lex):
                    parts.extend(split_c_identifier_compositional(lex))
                else:
                    parts.append(lex)
            i = end
        return parts

    def fit(self, texts: Sequence[str]) -> None:
        freq: Dict[str, int] = {}
        for t in texts:
            for lex in self._lex_stream(t):
                freq[lex] = freq.get(lex, 0) + 1
        # Keep top tokens + split rare identifiers cleanly by character fallback (`0` <UNK> loss!)
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+-*/%&|^~!<>=?:;(){}[],.'\"\\$#@` \n\t":
            if ch not in self.tok2id:
                self.tok2id[ch] = len(self.id2tok)
                self.id2tok.append(ch)
        for st in C_MORPHEME_STEMS:
            if len(self.id2tok) < self.max_vocab and st not in self.tok2id:
                self.tok2id[st] = len(self.id2tok)
                self.id2tok.append(st)
        ranked = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        for lex, _ in ranked:
            if len(self.id2tok) >= self.max_vocab:
                break
            if lex not in self.tok2id:
                self.tok2id[lex] = len(self.id2tok)
                self.id2tok.append(lex)

    @property
    def vocab_size(self) -> int:
        return len(self.id2tok)

    def encode_raw(self, txt: str) -> List[int]:
        ids: List[int] = []
        for lex in self._lex_stream(txt):
            tid = self.tok2id.get(lex)
            if tid is not None:
                ids.append(tid)
            else:
                for ch in lex:
                    ids.append(self.tok2id.get(ch, 3))
        return ids

    def encode_padded(self, txt: str, max_len: int = 256) -> List[int]:
        raw = [1] + self.encode_raw(txt)[: max_len - 2] + [2]
        if len(raw) < max_len:
            raw.extend([0] * (max_len - len(raw)))
        return raw

    def decode(self, ids: Sequence[int]) -> str:
        out = []
        n_spec = len(self.special)
        for i in ids:
            if i == 2:
                break
            if i >= n_spec and i < len(self.id2tok):
                out.append(self.id2tok[i])
        return "".join(out)


# ---------------------------------------------------------------------------
# 3. `CloverMultiIdiomC3DModel`: Factoring `z_what (x) z_how` on GPU!
# ---------------------------------------------------------------------------

class CloverMultiIdiomC3DModel(nn.Module):
    """
    Models MULTIPLE valid right solutions to the same C specification without blurring:
      - `encode_what(sig_ids, io_vec)` -> `u_what` `[B, r_cube]` (ordered morpheme/type + optional I/O spec)
      - `infer_craft_probs(skel_ids)`  -> `z_how` selected via Straight-Through Gumbel-Softmax over
                                          `K` orthogonal Craft Eigenmodes (`C_craft [K, r_cube]`)
      - `Asymmetric3DCube` fuses `(u_what, v_how) -> ctx_tokens [B, 4, d_model]`
        conditioning a `BF16` Causal C11 Transformer!
    """

    def __init__(
        self,
        vocab_size: int,
        n_craft_modes: int = 8,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        r_cube: int = 32,
        max_seq: int = 256,
        d_io_spec: int = 32,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_craft = n_craft_modes
        self.d_model = d_model
        self.n_ctx = 4
        self.max_seq = max_seq
        self.d_io_spec = d_io_spec

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq + self.n_ctx + 8, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.03)
        nn.init.normal_(self.pos_emb.weight, std=0.03)

        # Ordered `z_what` encoder (`1D local n-gram conv + positional mean/max + optional behavioral I/O spec`)
        self.what_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.io_proj = nn.Linear(d_io_spec, d_model)
        self.what_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, r_cube),
        )

        # Ordered Skeleton-Only `z_how` posterior & `K`-mode Orthogonal Craft Codebook
        self.how_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.how_encoder = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_craft_modes),
        )
        self.craft_codebook = nn.Parameter(torch.randn(n_craft_modes, r_cube) / math.sqrt(r_cube))

        # Asymmetric 3D Weight Cube `W_cube[r, r, d_model]`!
        self.W_cube = nn.Parameter(torch.randn(r_cube, r_cube, d_model) / r_cube)
        self.ctx_expand = nn.Linear(d_model, self.n_ctx * d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight-tied embedding & output!

    def encode_what(
        self,
        sig_ids: torch.Tensor,
        io_vec: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L_s = sig_ids.shape
        mask = (sig_ids != 0).float().unsqueeze(-1)
        pos = torch.arange(L_s, device=sig_ids.device).unsqueeze(0)
        h = (self.tok_emb(sig_ids) + self.pos_emb(pos)) * mask
        hc = F.gelu(self.what_conv(h.transpose(1, 2)).transpose(1, 2)) * mask
        mean_p = hc.sum(dim=1) / (mask.sum(dim=1) + 1e-6)
        max_p = hc.masked_fill(mask == 0, -1e4).max(dim=1).values
        if io_vec is not None:
            io_h = self.io_proj(io_vec.to(mean_p.dtype))
            mean_p = mean_p + io_h
        feat = torch.cat([mean_p, max_p], dim=-1)
        u_what = torch.tanh(self.what_proj(feat))
        return u_what, mean_p

    def codebook_orthogonality_loss(self) -> torch.Tensor:
        if self.n_craft <= 1:
            return torch.zeros((), device=self.craft_codebook.device)
        cn = F.normalize(self.craft_codebook.float(), dim=-1)
        gram = cn @ cn.t()
        eye = torch.eye(self.n_craft, device=cn.device)
        return ((gram - eye) ** 2).mean()

    def infer_craft_probs(self, skel_body_ids: torch.Tensor, gumbel_tau: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns `(routing_weights, soft_probs)` strictly from the SKELETONIZED BODY (`z_how`),
        using Straight-Through Gumbel-Softmax (`hard=True`) during training so every forward
        pass routes through a single discrete Craft Eigenmode (`matching test-time mode sweep!`).
        """
        if self.n_craft == 1:
            ones = torch.ones((skel_body_ids.shape[0], 1), device=skel_body_ids.device)
            return ones, ones
        mask = (skel_body_ids != 0).float().unsqueeze(-1)
        h = self.tok_emb(skel_body_ids) * mask
        hc = F.gelu(self.how_conv(h.transpose(1, 2)).transpose(1, 2)) * mask
        mean_p = hc.sum(dim=1) / (mask.sum(dim=1) + 1e-6)
        max_p = hc.masked_fill(mask == 0, -1e4).max(dim=1).values
        logits = self.how_encoder(torch.cat([mean_p, max_p], dim=-1))
        soft_probs = torch.softmax(logits.float(), dim=-1)
        if self.training and gumbel_tau > 0.25:
            st_one_hot = F.gumbel_softmax(logits.float(), tau=gumbel_tau, hard=True).to(h.dtype)
            return st_one_hot, soft_probs
        else:
            idx = soft_probs.argmax(dim=-1)
            hard_oh = F.one_hot(idx, num_classes=self.n_craft).float()
            # Straight-through gradient even in deterministic crisp phase!
            st_det = (hard_oh - soft_probs.detach() + soft_probs).to(h.dtype)
            return st_det, soft_probs

    def fuse_3d_context(self, u_what: torch.Tensor, v_how: torch.Tensor) -> torch.Tensor:
        z_3d = torch.einsum("bi,bj,ijk->bk", u_what, v_how, self.W_cube)
        return self.ctx_expand(z_3d).view(u_what.shape[0], self.n_ctx, self.d_model)

    def forward(
        self,
        sig_ids: torch.Tensor,
        seq_in: torch.Tensor,
        full_body_for_how: torch.Tensor | None = None,
        forced_craft_id: int | None = None,
        io_vec: torch.Tensor | None = None,
        gumbel_tau: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = seq_in.shape
        u_what, _ = self.encode_what(sig_ids, io_vec=io_vec)

        if forced_craft_id is not None:
            v_how = torch.tanh(self.craft_codebook[forced_craft_id]).unsqueeze(0).expand(B, -1)
            craft_probs = torch.zeros((B, self.n_craft), device=seq_in.device)
            craft_probs[:, forced_craft_id] = 1.0
        else:
            assert full_body_for_how is not None
            route_w, craft_probs = self.infer_craft_probs(full_body_for_how, gumbel_tau=gumbel_tau)  # [B, K]
            v_how = torch.tanh(route_w @ self.craft_codebook)                # [B, r_cube]

        ctx = self.fuse_3d_context(u_what, v_how)                    # [B, 4, D]
        tok_h = self.tok_emb(seq_in)                                 # [B, L, D]
        full = torch.cat([ctx, tok_h], dim=1)                        # [B, 4+L, D]
        T_tot = full.shape[1]

        pos = torch.arange(T_tot, device=seq_in.device).unsqueeze(0)
        full = full + self.pos_emb(pos)

        mask = torch.zeros((T_tot, T_tot), device=seq_in.device, dtype=torch.float32)
        causal = torch.triu(torch.full((L, L), float("-inf"), device=seq_in.device), diagonal=1)
        mask[: self.n_ctx, self.n_ctx :] = float("-inf")
        mask[self.n_ctx :, self.n_ctx :] = causal

        h = self.ln_f(self.blocks(full, mask=mask))
        logits = self.lm_head(h[:, self.n_ctx :, :])
        return logits, craft_probs

    @torch.no_grad()
    def sample_all_craft_modes(
        self,
        sig_ids_single: torch.Tensor,  # [1, L_sig]
        prefix_ids: List[int],
        samples_per_mode: int = 4,
        max_new_tokens: int = 190,
        eos_id: int = 2,
        io_vec_single: torch.Tensor | None = None,
    ) -> Tuple[List[List[int]], List[int]]:
        """
        Sweeps all `K` learned Craft Eigenmodes (`0 .. K-1`) in ONE single GPU batch
        (`K * samples_per_mode` sequences generated simultaneously in ~30 ms!) so Clover
        naturally proposes MULTIPLE distinct valid C algorithms for the same problem!
        """
        self.eval()
        device = sig_ids_single.device
        K = self.n_craft
        B = K * samples_per_mode
        sig_b = sig_ids_single.expand(B, -1).contiguous()
        io_b = io_vec_single.expand(B, -1).contiguous() if io_vec_single is not None else None
        u_what, _ = self.encode_what(sig_b, io_vec=io_b)

        mode_ids = [m for m in range(K) for _ in range(samples_per_mode)]
        mode_t = torch.tensor(mode_ids, dtype=torch.long, device=device)
        v_how = torch.tanh(self.craft_codebook[mode_t])
        ctx = self.fuse_3d_context(u_what, v_how)

        seq = torch.tensor([prefix_ids] * B, dtype=torch.long, device=device)
        temps = torch.tensor(
            [[0.05, 0.25, 0.50, 0.75][i % 4] for i in range(B)],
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
            for bad_id in (0, 1, 3, 4, 5):
                if bad_id < next_logits.shape[-1]:
                    next_logits[:, bad_id] = -1e9

            probs = torch.softmax(next_logits / temps, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
            # First sample of each craft mode is greedy argmax for crisp mode readout!
            for m in range(K):
                g_idx = m * samples_per_mode
                nxt[g_idx] = next_logits[g_idx].argmax(dim=-1)

            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            seq = torch.cat([seq, nxt.unsqueeze(-1)], dim=-1)
            done |= (nxt == eos_id)
            if bool(done.all()):
                break

        return seq.cpu().tolist(), mode_ids


def save_model_npz(
    path: str | Path,
    model: CloverMultiIdiomC3DModel,
    elapsed_sec: float = 0.0,
    loss_steps: Sequence[Tuple[int, float]] = (),
) -> None:
    arrays: Dict[str, np.ndarray] = {
        "__meta_vocab_size": np.array([model.vocab_size], dtype=np.int64),
        "__meta_n_craft": np.array([model.n_craft], dtype=np.int64),
        "__meta_d_model": np.array([model.d_model], dtype=np.int64),
        "__meta_elapsed": np.array([elapsed_sec], dtype=np.float64),
        "__meta_loss_trace": np.array(list(loss_steps), dtype=np.float64) if loss_steps else np.zeros((0, 2), dtype=np.float64),
    }
    for k, v in model.state_dict().items():
        arrays[f"p__{k}"] = v.detach().cpu().float().numpy()
    np.savez(path, **arrays)


def load_model_npz(
    path: str | Path,
    device: torch.device,
    n_heads: int = 6,
    n_layers: int = 6,
    r_cube: int = 32,
    max_seq: int = 256,
) -> Tuple[CloverMultiIdiomC3DModel, Dict[str, object]]:
    z = np.load(path, allow_pickle=False)
    vocab_sz = int(z["__meta_vocab_size"][0])
    n_craft = int(z["__meta_n_craft"][0])
    d_model = int(z["__meta_d_model"][0])
    m = CloverMultiIdiomC3DModel(
        vocab_size=vocab_sz,
        n_craft_modes=n_craft,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        r_cube=r_cube,
        max_seq=max_seq,
    ).to(device)
    sd = {}
    for k in z.files:
        if k.startswith("p__"):
            pname = k[3:]
            sd[pname] = torch.tensor(z[k], device=device)
    m.load_state_dict(sd)
    m.eval()
    meta = {
        "n_craft": n_craft,
        "vocab_size": vocab_sz,
        "elapsed_sec": float(z["__meta_elapsed"][0]),
        "loss_trace": z["__meta_loss_trace"].tolist(),
    }
    return m, meta
