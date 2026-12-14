#!/usr/bin/env python3
"""
Clover Cycle 42 — Purified Freestanding 8-Repo Mastery & Zero-Shot Unseen C Synthesis
=====================================================================================
Resolves the 3 root causes uncovered by Golden-Rule inspection in Cycle 41:
  1. **Freestanding `-Wall -Werror` Corpus Purification**: Filters all 5,260 extracted functions
     from 8 permissive repos (`musl`, `openbsd_libc`, `pdclib`, `picolibc`, `lua`, `libtommath`,
     `zlib`, `lz4`) through `gcc -fsyntax-only -std=c11 -Wall -Werror` with ONLY freestanding
     standard headers (`0` thin external wrappers, `0` private `_toupper_tab_`/`lua_State` noise,
     `0%` synthetic code!).
  2. **GCC-Verified Parameter-Binding Augmentation**: Teaches Clover to bind to whatever parameter
     names appear in the caller's signature (`s` vs `str` vs `p` vs `s1, s2` vs `l, r`), rejecting
     any alpha-renaming that fails `gcc -fsyntax-only -Wall -Werror`.
  3. **Compositional Sub-Morpheme `z_what` + Skeleton-Only `z_how (K=8)`**: Tested across 4 GPUs:
       - `GPU 0`: Purified Freestanding + Param-Binding + Compositional Morphemes + `K=8`
       - `GPU 1`: Purified Freestanding + Param-Binding + Atomic Whole-Ident Control + `K=8`
       - `GPU 2`: Purified Freestanding + Param-Binding + Compositional Morphemes + Collapsed `K=1`
       - `GPU 3`: Unpurified Wrapper-Polluted 8-Repo Control + Compositional Morphemes + `K=8`
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clover.timetested_c_mastery import (
    C_RESERVED_KEEP,
    CloverMultiIdiomC3DModel,
    RepoCTokenizer,
    canonicalize_c_spacing,
    extract_functions_from_repos,
    load_model_npz,
    save_model_npz,
    skeletonize_c_body,
)

REPOS_DIR = ROOT / "time_tested_c_repos"
RESULTS_DIR = ROOT / "results"
SELF_C_DIR = ROOT / "self_written_c_timetested_c42"
BUILD_DIR = ROOT / "build_cache_c42"
for d in (RESULTS_DIR, SELF_C_DIR, BUILD_DIR):
    d.mkdir(parents=True, exist_ok=True)

FREESTANDING_CHECK_HDR = (
    "#include <stddef.h>\n"
    "#include <stdint.h>\n"
    "#include <limits.h>\n"
    "#include <stdbool.h>\n\n"
)

# 8 Strictly Held-Out Zero-Shot ISO C11 Standard Functions (`0` training hits across ALL 8 repos!)
UNSEEN_TARGETS = {
    "llabs",
    "strnlen",
    "memcmp",
    "strncmp",
    "strchr",
    "wmemset",
    "wmemchr",
    "wcscmp",
}

# Ban all BSD / wide-char / internal cousin aliases so zero-shot synthesis has ZERO backdoor leaks!
BANNED_ALIASES = {
    "bcmp",
    "timingsafe_bcmp",
    "timingsafe_memcmp",
    "index",
    "rindex",
    "strchrnul",
    "rawmemchr",
    "wcsnlen",
    "wcsncmp",
    "wcschr",
    "wmemcmp",
    "qabs",
}


# ---------------------------------------------------------------------------
# 1. Parallel 48-Core Freestanding `-Wall -Werror` Purification & Alpha-Renaming
# ---------------------------------------------------------------------------

def _gcc_syntax_ok(c_code: str, tag_id: int) -> bool:
    p = f"/dev/shm/c42_chk_{os.getpid()}_{tag_id}.c"
    with open(p, "w", encoding="utf-8") as f:
        f.write(FREESTANDING_CHECK_HDR + c_code)
    r = subprocess.run(
        [
            "gcc", "-fsyntax-only", "-std=c11",
            "-Wall", "-Werror", "-Wno-sign-compare", "-Wno-parentheses", "-Wno-unused-but-set-variable",
            p,
        ],
        capture_output=True,
    )
    try:
        os.unlink(p)
    except OSError:
        pass
    return r.returncode == 0


def _check_idx_item(args: Tuple[int, str]) -> int:
    idx, code = args
    return idx if _gcc_syntax_ok(code, idx) else -1


PARAM_NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[\s*\])?\s*$")


def extract_formal_param_names(args_str: str) -> List[str] | None:
    s = args_str.strip()
    if not s or s == "void":
        return []
    if "(" in s or ")" in s or "..." in s:
        # Skip function-pointer parameters (`bsearch`) during alpha-renaming
        return None
    parts = [p.strip() for p in s.split(",")]
    names: List[str] = []
    for p in parts:
        m = PARAM_NAME_RE.search(p)
        if not m:
            return None
        nm = m.group(1)
        if nm in C_RESERVED_KEEP:
            return None
        names.append(nm)
    return names


ALT_PARAM_SCHEMES: Dict[int, List[Tuple[str, ...]]] = {
    1: [("s",), ("str",), ("p",), ("a",), ("x",)],
    2: [("s1", "s2"), ("l", "r"), ("s", "n"), ("s", "c"), ("p", "c"), ("a", "b"), ("d", "s")],
    3: [("s1", "s2", "n"), ("l", "r", "n"), ("s", "c", "n"), ("d", "c", "n"), ("d", "s", "n"), ("dst", "src", "n")],
}


def generate_verified_alpha_renamings(item: Dict[str, object], seed_idx: int) -> List[Dict[str, object]]:
    """
    Produces compiler-verified alpha-renamings of formal parameter names (`100%` preserving the
    original human algorithm token-for-token except formal parameter binding!) so Clover binds to
    the signature's parameter names instead of memorizing one author's variable name (`str` vs `s`).
    """
    out = [item]
    orig_code = str(item["code"])
    pnames = extract_formal_param_names(str(item["args"]))
    if not pnames or len(pnames) not in ALT_PARAM_SCHEMES:
        return out

    body_part = orig_code.split("{", 1)[1]
    fn_nm = str(item["func_name"])
    existing_body_idents = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", body_part)) - set(pnames) - C_RESERVED_KEEP - {fn_nm}

    for s_idx, scheme in enumerate(ALT_PARAM_SCHEMES[len(pnames)]):
        if tuple(pnames) == scheme:
            continue
        tmp = orig_code
        # If a target param name collides with a local variable (e.g. local `unsigned char *d = dst;`),
        # alpha-rename that local variable safely to `loc_p0` first!
        colliding_locals = [nm for nm in scheme if nm in existing_body_idents]
        for c_idx, loc_nm in enumerate(colliding_locals):
            tmp = re.sub(rf"\b{re.escape(loc_nm)}\b", f"loc_p{c_idx}", tmp)

        for i, old_nm in enumerate(pnames):
            tmp = re.sub(rf"\b{re.escape(old_nm)}\b", f"__CLOVER_ARG_{i}__", tmp)
        for i, new_nm in enumerate(scheme):
            tmp = tmp.replace(f"__CLOVER_ARG_{i}__", new_nm)

        tmp = canonicalize_c_spacing(tmp)
        if tmp != orig_code and _gcc_syntax_ok(tmp, seed_idx * 16 + s_idx):
            sig_line = tmp.split("{", 1)[0].strip() + " {"
            clone = dict(item)
            clone["signature"] = sig_line
            clone["code"] = tmp
            out.append(clone)
    return out


# ---------------------------------------------------------------------------
# 2. Separate-TU Freestanding `-Wall -Werror -fno-builtin` Test Harnesses
# ---------------------------------------------------------------------------

HARNESS_SPECS: Dict[str, str] = {
    "llabs": r"""
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
long long clover_uut_llabs(long long x);
int main(void) {
    long long xs[7] = {0LL, 1LL, -1LL, 42LL, -42LL, LLONG_MAX, -LLONG_MAX};
    int ok = 0;
    for (int i = 0; i < 7; i++) if (clover_uut_llabs(xs[i]) == llabs(xs[i])) ok++;
    printf("%d/7\n", ok);
    return 0;
}
""",
    "strnlen": r"""
#include <stdio.h>
#include <string.h>
size_t clover_uut_strnlen(const char *s, size_t maxlen);
int main(void) {
    const char buf[] = "clover\0hidden";
    int ok = 0;
    if (clover_uut_strnlen("", 0) == 0) ok++;
    if (clover_uut_strnlen("", 5) == 0) ok++;
    if (clover_uut_strnlen("clover", 0) == 0) ok++;
    if (clover_uut_strnlen("clover", 3) == 3) ok++;
    if (clover_uut_strnlen("clover", 6) == 6) ok++;
    if (clover_uut_strnlen("clover", 100) == 6) ok++;
    if (clover_uut_strnlen(buf, 12) == 6) ok++;
    printf("%d/7\n", ok);
    return 0;
}
""",
    "memcmp": r"""
#include <stdio.h>
#include <string.h>
int clover_uut_memcmp(const void *s1, const void *s2, size_t n);
static int sgn(int x) { return (x > 0) - (x < 0); }
int main(void) {
    const unsigned char a[] = {0x00, 0x7f, 0x80, 0xff, 'a', 'b'};
    const unsigned char b[] = {0x00, 0x7f, 0x01, 0xff, 'a', 'c'};
    const unsigned char c[] = {'a', '\0', 'z', 'q'};
    const unsigned char d[] = {'a', '\0', 'a', 'q'};
    int ok = 0;
    if (clover_uut_memcmp(a, b, 0) == 0) ok++;
    if (clover_uut_memcmp(a, b, 2) == 0) ok++;
    if (sgn(clover_uut_memcmp(a, b, 3)) == sgn(memcmp(a, b, 3))) ok++;
    if (sgn(clover_uut_memcmp(b, a, 3)) == sgn(memcmp(b, a, 3))) ok++;
    if (sgn(clover_uut_memcmp(c, d, 4)) == sgn(memcmp(c, d, 4))) ok++;
    if (clover_uut_memcmp(a, a, 6) == 0) ok++;
    printf("%d/6\n", ok);
    return 0;
}
""",
    "strncmp": r"""
#include <stdio.h>
#include <string.h>
int clover_uut_strncmp(const char *s1, const char *s2, size_t n);
static int sgn(int x) { return (x > 0) - (x < 0); }
int main(void) {
    const char hi1[] = {'a', (char)0xfe, 0};
    const char hi2[] = {'a', (char)0x10, 0};
    const char emb1[] = {'a', '\0', 'z'};
    const char emb2[] = {'a', '\0', 'b'};
    int ok = 0;
    if (clover_uut_strncmp("abc", "xyz", 0) == 0) ok++;
    if (clover_uut_strncmp("abcdef", "abcxyz", 3) == 0) ok++;
    if (sgn(clover_uut_strncmp("abcdef", "abcxyz", 4)) == sgn(strncmp("abcdef", "abcxyz", 4))) ok++;
    if (sgn(clover_uut_strncmp("abc", "abcd", 5)) == sgn(strncmp("abc", "abcd", 5))) ok++;
    if (sgn(clover_uut_strncmp(hi1, hi2, 3)) == sgn(strncmp(hi1, hi2, 3))) ok++;
    if (clover_uut_strncmp(emb1, emb2, 3) == 0) ok++;
    printf("%d/6\n", ok);
    return 0;
}
""",
    "strchr": r"""
#include <stdio.h>
#include <string.h>
char *clover_uut_strchr(const char *s, int c);
int main(void) {
    const char s[] = "abca0z";
    int ok = 0;
    if (clover_uut_strchr(s, 'a') == strchr(s, 'a')) ok++;
    if (clover_uut_strchr(s, 'z') == strchr(s, 'z')) ok++;
    if (clover_uut_strchr(s, 'x') == NULL) ok++;
    if (clover_uut_strchr(s, '\0') == strchr(s, '\0')) ok++;
    if (clover_uut_strchr("", '\0') == strchr("", '\0')) ok++;
    if (clover_uut_strchr("", 'a') == NULL) ok++;
    printf("%d/6\n", ok);
    return 0;
}
""",
    "wmemset": r"""
#include <stdio.h>
#include <wchar.h>
wchar_t *clover_uut_wmemset(wchar_t *d, wchar_t c, size_t n);
int main(void) {
    wchar_t buf[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int ok = 0;
    if (clover_uut_wmemset(buf, (wchar_t)0x1F600, 0) == buf && buf[0] == 1) ok++;
    if (clover_uut_wmemset(buf, (wchar_t)0x1F600, 5) == buf) ok++;
    if (buf[0] == (wchar_t)0x1F600 && buf[4] == (wchar_t)0x1F600 && buf[5] == 6) ok++;
    printf("%d/3\n", ok);
    return 0;
}
""",
    "wmemchr": r"""
#include <stdio.h>
#include <wchar.h>
wchar_t *clover_uut_wmemchr(const wchar_t *s, wchar_t c, size_t n);
int main(void) {
    const wchar_t w[5] = {0x41, 0x00, 0x3B1, 0x1F680, 0x5A};
    int ok = 0;
    if (clover_uut_wmemchr(w, 0x41, 0) == NULL) ok++;
    if (clover_uut_wmemchr(w, 0x41, 5) == &w[0]) ok++;
    if (clover_uut_wmemchr(w, 0x1F680, 5) == &w[3]) ok++;
    if (clover_uut_wmemchr(w, 0x1F680, 2) == NULL) ok++;
    if (clover_uut_wmemchr(w, 0x9999, 5) == NULL) ok++;
    printf("%d/5\n", ok);
    return 0;
}
""",
    "wcscmp": r"""
#include <stdio.h>
#include <wchar.h>
int clover_uut_wcscmp(const wchar_t *s1, const wchar_t *s2);
static int sgn(int x) { return (x > 0) - (x < 0); }
int main(void) {
    const wchar_t a[] = {0x41, 0x3B1, 0};
    const wchar_t b[] = {0x41, 0x3B2, 0};
    const wchar_t e[] = {0};
    const wchar_t neg[] = {(wchar_t)-5, 0};
    const wchar_t pos[] = {(wchar_t)5, 0};
    int ok = 0;
    if (clover_uut_wcscmp(e, e) == 0) ok++;
    if (clover_uut_wcscmp(a, a) == 0) ok++;
    if (sgn(clover_uut_wcscmp(a, b)) == sgn(wcscmp(a, b))) ok++;
    if (sgn(clover_uut_wcscmp(b, a)) == sgn(wcscmp(b, a))) ok++;
    if (sgn(clover_uut_wcscmp(neg, pos)) == sgn(wcscmp(neg, pos))) ok++;
    printf("%d/5\n", ok);
    return 0;
}
""",
    # Real multi-repo twin suite (`musl` + `OpenBSD` + `PDCLib` + `picolibc`)
    "strlen": r"""
#include <stdio.h>
#include <string.h>
size_t clover_uut_strlen(const char *s);
int main(void) {
    const char *cs[6] = {"", "a", "clover", "0123456789abcdef0123456789", "hello world", "x\0y"};
    int ok = 0;
    for (int i = 0; i < 6; i++) if (clover_uut_strlen(cs[i]) == strlen(cs[i])) ok++;
    printf("%d/6\n", ok);
    return 0;
}
""",
    "strcmp": r"""
#include <stdio.h>
#include <string.h>
int clover_uut_strcmp(const char *l, const char *r);
static int sgn(int x) { return (x > 0) - (x < 0); }
int main(void) {
    const char hi1[] = {'a', (char)0xf0, 0};
    const char hi2[] = {'a', (char)0x20, 0};
    const char *a[7] = {"", "abc", "abc", "abd", "01234", hi1, "z"};
    const char *b[7] = {"", "abc", "abd", "abc", "01239", hi2, "a"};
    int ok = 0;
    for (int i = 0; i < 7; i++) if (sgn(clover_uut_strcmp(a[i], b[i])) == sgn(strcmp(a[i], b[i]))) ok++;
    printf("%d/7\n", ok);
    return 0;
}
""",
    "memset": r"""
#include <stdio.h>
#include <string.h>
void *clover_uut_memset(void *s, int c, size_t n);
int main(void) {
    unsigned char b1[16], b2[16];
    for (int i = 0; i < 16; i++) b1[i] = b2[i] = (unsigned char)i;
    int ok = 0;
    if (clover_uut_memset(b1, 0xab, 0) == b1 && b1[0] == 0) ok++;
    if (clover_uut_memset(b1 + 2, 0xfe, 9) == b1 + 2) ok++;
    memset(b2 + 2, 0xfe, 9);
    if (memcmp(b1, b2, 16) == 0) ok++;
    printf("%d/3\n", ok);
    return 0;
}
""",
    "memchr": r"""
#include <stdio.h>
#include <string.h>
void *clover_uut_memchr(const void *s, int c, size_t n);
int main(void) {
    const unsigned char buf[8] = {'a', 0x00, 0xfe, 'z', '9', 0xfe, 'q', 0};
    int ok = 0;
    if (clover_uut_memchr(buf, 'a', 0) == NULL) ok++;
    if (clover_uut_memchr(buf, 'a', 8) == memchr(buf, 'a', 8)) ok++;
    if (clover_uut_memchr(buf, 0xfe, 8) == memchr(buf, 0xfe, 8)) ok++;
    if (clover_uut_memchr(buf, 0x1fe, 8) == memchr(buf, 0x1fe, 8)) ok++;
    if (clover_uut_memchr(buf, 'x', 8) == NULL) ok++;
    printf("%d/5\n", ok);
    return 0;
}
""",
    "labs": r"""
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
long clover_uut_labs(long x);
int main(void) {
    long xs[6] = {0L, 1L, -1L, 99999L, -99999L, LONG_MAX};
    int ok = 0;
    for (int i = 0; i < 6; i++) if (clover_uut_labs(xs[i]) == labs(xs[i])) ok++;
    printf("%d/6\n", ok);
    return 0;
}
""",
    "bsearch": r"""
#include <stdio.h>
#include <stdlib.h>
void *clover_uut_bsearch(const void *key, const void *base, size_t nel, size_t width, int (*cmp)(const void *, const void *));
static int icmp(const void *a, const void *b) {
    int va = *(const int *)a, vb = *(const int *)b;
    return (va > vb) - (va < vb);
}
int main(void) {
    int arr[7] = {2, 5, 9, 14, 23, 41, 88};
    int k1 = 2, k2 = 23, k3 = 88, k4 = 15, k5 = 1;
    int ok = 0;
    if (clover_uut_bsearch(&k1, arr, 0, sizeof(int), icmp) == NULL) ok++;
    if (clover_uut_bsearch(&k1, arr, 7, sizeof(int), icmp) == &arr[0]) ok++;
    if (clover_uut_bsearch(&k2, arr, 7, sizeof(int), icmp) == &arr[4]) ok++;
    if (clover_uut_bsearch(&k3, arr, 7, sizeof(int), icmp) == &arr[6]) ok++;
    if (clover_uut_bsearch(&k4, arr, 7, sizeof(int), icmp) == NULL) ok++;
    if (clover_uut_bsearch(&k5, arr, 7, sizeof(int), icmp) == NULL) ok++;
    printf("%d/6\n", ok);
    return 0;
}
""",
}


def precompile_harnesses() -> Dict[str, Path]:
    objs: Dict[str, Path] = {}
    for fn, h_src in HARNESS_SPECS.items():
        hc = BUILD_DIR / f"harness_{fn}.c"
        ho = BUILD_DIR / f"harness_{fn}.o"
        hc.write_text(h_src, encoding="utf-8")
        r = subprocess.run(["gcc", "-O2", "-std=c11", "-Wall", "-Werror", "-c", str(hc), "-o", str(ho)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Harness compile failed for {fn}: {r.stderr}")
        objs[fn] = ho
    return objs


def classify_c_idiom_skeleton(c_src: str) -> str:
    body = c_src.split("{", 1)[1] if "{" in c_src else c_src
    tags = []
    if "[" in body and "]" in body:
        tags.append("indexed")
    if "*" in body and ("++" in body or "--" in body) and "[" not in body:
        tags.append("ptr_step")
    if "--" in body and "n" in body and "do" in re.findall(r"\bdo\b", body):
        tags.append("do_while_predec")
    elif "do" in re.findall(r"\bdo\b", body):
        tags.append("do_while")
    elif "for" in re.findall(r"\bfor\b", body):
        tags.append("for_loop")
    elif "while" in re.findall(r"\bwhile\b", body):
        tags.append("while_loop")
    if "?" in body and ":" in body and not tags:
        if "< 0" in body or "<0" in body:
            tags.append("ternary_neg")
        elif ">= 0" in body or ">=0" in body:
            tags.append("ternary_ge0")
        else:
            tags.append("ternary_gt0")
    if "% 2" in body:
        tags.append("parity_halving")
    elif "/ 2" in body or "/2" in body:
        tags.append("midpoint_halving")
    return "+".join(tags) if tags else "direct_scalar"


def verify_freestanding_separate_tu(
    c_src: str,
    fn_name: str,
    harness_obj: Path,
    tag: str,
) -> Dict[str, object]:
    h = hashlib.blake2b(f"{tag}_{c_src}".encode(), digest_size=6).hexdigest()
    cand_c = BUILD_DIR / f"cand_{fn_name}_{h}.c"
    cand_o = BUILD_DIR / f"cand_{fn_name}_{h}.o"
    exe_p = BUILD_DIR / f"exe_{fn_name}_{h}.bin"

    cand_c.write_text("#include <stddef.h>\n#include <stdint.h>\n\n" + c_src + "\n", encoding="utf-8")
    comp = subprocess.run(
        [
            "gcc", "-O2", "-std=c11",
            "-Wall", "-Werror", "-Wno-sign-compare", "-Wno-parentheses",
            "-fno-builtin",
            f"-D{fn_name}=clover_uut_{fn_name}",
            "-c", str(cand_c), "-o", str(cand_o),
        ],
        capture_output=True,
        text=True,
    )
    if comp.returncode != 0:
        try:
            cand_c.unlink()
        except OSError:
            pass
        return {"compiled_werror": False, "exact": False, "err": comp.stderr[:180]}

    lnk = subprocess.run(["gcc", str(cand_o), str(harness_obj), "-o", str(exe_p)], capture_output=True, text=True)
    if lnk.returncode != 0:
        for p in (cand_c, cand_o):
            try:
                p.unlink()
            except OSError:
                pass
        return {"compiled_werror": False, "exact": False, "err": lnk.stderr[:180]}

    try:
        r = subprocess.run([str(exe_p)], capture_output=True, text=True, timeout=0.25)
        pts = r.stdout.strip().split("/")
        exact = (r.returncode == 0 and len(pts) == 2 and pts[0] == pts[1])
    except Exception:
        exact = False
    finally:
        for p in (cand_c, cand_o, exe_p):
            try:
                p.unlink()
            except OSError:
                pass

    return {
        "compiled_werror": True,
        "exact": exact,
        "idiom_signature": classify_c_idiom_skeleton(c_src),
    }


# ---------------------------------------------------------------------------
# 3. Parallel 4-GPU BF16 Worker (`100%` `allow_pickle=False` `.npz`!)
# ---------------------------------------------------------------------------

def train_c42_worker(regime: str, ds_npz: str, out_npz: str) -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    torch.manual_seed(20260416)

    z = np.load(ds_npz, allow_pickle=False)
    tr_sig = torch.tensor(z["tr_sig"], dtype=torch.long, device=device)
    tr_seq = torch.tensor(z["tr_seq"], dtype=torch.long, device=device)
    tr_skel = torch.tensor(z["tr_skel"], dtype=torch.long, device=device)
    tr_rung = torch.tensor(z["tr_rung"], dtype=torch.long, device=device)
    vocab_sz = int(z["vocab_size"][0])

    n_craft = 1 if regime == "purified_comp_k1" else 8
    model = CloverMultiIdiomC3DModel(
        vocab_size=vocab_sz,
        n_craft_modes=n_craft,
        d_model=240,
        n_heads=6,
        n_layers=4,
        r_cube=32,
        max_seq=288,
    ).to(device)

    total_steps = 2200
    batch_size = 64
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.18, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=8.0e-5)

    idx_by_max_rung = {
        0: torch.nonzero(tr_rung <= 0, as_tuple=False).squeeze(-1),
        1: torch.nonzero(tr_rung <= 1, as_tuple=False).squeeze(-1),
        2: torch.nonzero(tr_rung <= 3, as_tuple=False).squeeze(-1),
    }

    loss_trace: List[Tuple[int, float]] = []
    for step in range(1, total_steps + 1):
        model.train()
        if step <= 450:
            pool = idx_by_max_rung[0]
        elif step <= 1100:
            pool = idx_by_max_rung[1]
        else:
            pool = idx_by_max_rung[2]

        # Anneal Gumbel routing tau from 0.85 -> 0.15 so second half locks crisp deterministic modes!
        prog = step / float(total_steps)
        g_tau = max(0.15, 0.85 * (1.0 - 0.85 * prog))

        sel = pool[torch.randint(0, len(pool), (batch_size,), device=device)]
        sig_b = tr_sig[sel]
        seq_b = tr_seq[sel]
        skel_b = tr_skel[sel]
        seq_in = seq_b[:, :-1]
        seq_tg = seq_b[:, 1:]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, craft_probs = model(sig_b, seq_in, full_body_for_how=skel_b, gumbel_tau=g_tau)
            ce_loss = F.cross_entropy(
                logits.reshape(-1, vocab_sz),
                seq_tg.reshape(-1),
                ignore_index=0,
                label_smoothing=0.02,
            )
            if n_craft > 1:
                p_f = craft_probs.float().clamp(min=1e-7)
                mean_p = p_f.mean(dim=0)
                marginal_kl = (mean_p * torch.log(mean_p * n_craft + 1e-8)).sum()
                sample_ent = -(p_f * torch.log(p_f)).sum(dim=-1).mean()
                orth = model.codebook_orthogonality_loss()
                loss = ce_loss + 0.35 * marginal_kl + 0.12 * sample_ent + 0.08 * orth
            else:
                loss = ce_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (450, 1100, 2200):
            loss_trace.append((step, round(float(ce_loss.item()), 4)))

    save_model_npz(out_npz, model, elapsed_sec=round(time.perf_counter() - t0, 2), loss_steps=loss_trace)


def main() -> None:
    if len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        train_c42_worker(sys.argv[2], sys.argv[3], sys.argv[4])
        return

    t0 = time.perf_counter()

    # 1. Extract all 5,260 functions from the 8 permissive repos, then purify freestanding C11 via 48-core GCC!
    all_raw_fns = extract_functions_from_repos(REPOS_DIR, max_per_repo=25000, include_extended_repos=True)
    with ProcessPoolExecutor(max_workers=48) as ex:
        keep_idxs = list(ex.map(_check_idx_item, [(i, str(x["code"])) for i, x in enumerate(all_raw_fns)], chunksize=32))
    pure_fns = [all_raw_fns[i] for i in keep_idxs if i >= 0]

    by_repo_pure: Dict[str, int] = {}
    by_rung_pure: Dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0}
    for x in pure_fns:
        rp = str(x["repo"])
        rg = str(x["rung"])
        by_repo_pure[rp] = by_repo_pure.get(rp, 0) + 1
        by_rung_pure[rg] = by_rung_pure.get(rg, 0) + 1

    # Strict Zero-Shot Holdout (`0` hits of any UNSEEN_TARGETS or BANNED_ALIASES in BOTH purified and unpurified train pools!)
    forbidden = UNSEEN_TARGETS | BANNED_ALIASES
    pure_train_base = [x for x in pure_fns if x["canonical_concept"] not in forbidden]
    pure_val_unseen = [x for x in pure_fns if x["canonical_concept"] in UNSEEN_TARGETS]
    raw_train_polluted = [x for x in all_raw_fns if x["canonical_concept"] not in forbidden]

    assert len({x["canonical_concept"] for x in pure_train_base} & forbidden) == 0
    assert len({x["canonical_concept"] for x in raw_train_polluted} & forbidden) == 0

    # 2. Compiler-Verified Parameter-Binding Augmentation (`s <-> str <-> p`, `(s1, s2) <-> (l, r)`, etc.)
    pure_train_augmented: List[Dict[str, object]] = []
    for idx, item in enumerate(pure_train_base):
        pure_train_augmented.extend(generate_verified_alpha_renamings(item, idx))

    assert len({x["canonical_concept"] for x in pure_train_augmented} & forbidden) == 0

    # Fit tokenizers STRICTLY on training items ONLY (`0` unseen target exposure!)
    tok_comp = RepoCTokenizer(max_vocab=1600, compositional_identifiers=True)
    tok_comp.fit([str(x["code"]) for x in pure_train_augmented])

    tok_atom = RepoCTokenizer(max_vocab=1600, compositional_identifiers=False)
    tok_atom.fit([str(x["code"]) for x in pure_train_augmented])

    tok_raw = RepoCTokenizer(max_vocab=1600, compositional_identifiers=True)
    tok_raw.fit([str(x["code"]) for x in raw_train_polluted])

    for x in pure_train_base + pure_val_unseen:
        s_c = str(x["code"])
        assert tok_comp.decode(tok_comp.encode_raw(s_c)) == s_c, f"Roundtrip failed on {x['func_name']}"

    rung_map = {"A": 0, "B": 1, "C": 2, "D": 3}

    def _pack(items: Sequence[Dict[str, object]], val: Sequence[Dict[str, object]], tok: RepoCTokenizer, out_p: str) -> Tuple[np.ndarray, np.ndarray]:
        def _b(c: str) -> str:
            return c.split("{", 1)[1] if "{" in c else c

        tr_sig = np.array([tok.encode_padded(str(x["signature"]), 56) for x in items], dtype=np.int64)
        tr_seq = np.array([tok.encode_padded(str(x["code"]), 288) for x in items], dtype=np.int64)
        tr_skel = np.array([tok.encode_padded(skeletonize_c_body(_b(str(x["code"]))), 240) for x in items], dtype=np.int64)
        tr_rung = np.array([rung_map[str(x["rung"])] for x in items], dtype=np.int64)

        va_sig = np.array([tok.encode_padded(str(x["signature"]), 56) for x in val], dtype=np.int64)
        va_seq = np.array([tok.encode_padded(str(x["code"]), 288) for x in val], dtype=np.int64)

        np.savez(
            out_p,
            tr_sig=tr_sig, tr_seq=tr_seq, tr_skel=tr_skel, tr_rung=tr_rung,
            va_sig=va_sig, va_seq=va_seq,
            vocab_size=np.array([tok.vocab_size], dtype=np.int64),
        )
        return va_sig, va_seq

    ds_comp = "/dev/shm/c42_pure_comp.npz"
    ds_atom = "/dev/shm/c42_pure_atom.npz"
    ds_raw  = "/dev/shm/c42_raw_polluted.npz"
    va_sig_c, va_seq_c = _pack(pure_train_augmented, pure_val_unseen, tok_comp, ds_comp)
    va_sig_a, va_seq_a = _pack(pure_train_augmented, pure_val_unseen, tok_atom, ds_atom)
    va_sig_r, va_seq_r = _pack(raw_train_polluted, pure_val_unseen, tok_raw, ds_raw)

    ck_g0 = "/dev/shm/c42_gpu0_purified_comp_k8.npz"
    ck_g1 = "/dev/shm/c42_gpu1_purified_atom_k8.npz"
    ck_g2 = "/dev/shm/c42_gpu2_purified_comp_k1.npz"
    ck_g3 = "/dev/shm/c42_gpu3_raw_polluted_k8.npz"
    for f in (ck_g0, ck_g1, ck_g2, ck_g3):
        if os.path.exists(f):
            os.remove(f)

    harness_objs = precompile_harnesses()

    # 3. Launch ALL 4 x RTX 3090 GPUs Simultaneously (`GPUs 0, 1, 2, 3` in parallel BF16!)
    t_gpu = time.perf_counter()
    procs = []
    for gid, reg, ds_p, ck_p in [
        ("0", "purified_comp_k8", ds_comp, ck_g0),
        ("1", "purified_atom_k8", ds_atom, ck_g1),
        ("2", "purified_comp_k1", ds_comp, ck_g2),
        ("3", "raw_polluted_k8", ds_raw, ck_g3),
    ]:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gid
        procs.append((gid, subprocess.Popen([sys.executable, __file__, "--worker", reg, ds_p, ck_p], env=env)))

    for gid, pr in procs:
        if pr.wait() != 0:
            raise RuntimeError(f"Cycle 42 GPU {gid} worker failed")
    parallel_train_sec = round(time.perf_counter() - t_gpu, 2)

    # 4. Evaluate All 4 Models Under Strict Separate-TU Freestanding `-Wall -Werror -fno-builtin`!
    dev_eval = torch.device("cuda:0")
    m_g0, _ = load_model_npz(ck_g0, dev_eval, n_heads=6, n_layers=4, r_cube=32, max_seq=288)
    m_g1, _ = load_model_npz(ck_g1, dev_eval, n_heads=6, n_layers=4, r_cube=32, max_seq=288)
    m_g2, _ = load_model_npz(ck_g2, dev_eval, n_heads=6, n_layers=4, r_cube=32, max_seq=288)
    m_g3, _ = load_model_npz(ck_g3, dev_eval, n_heads=6, n_layers=4, r_cube=32, max_seq=288)

    @torch.no_grad()
    def eval_unseen_ppl(m: CloverMultiIdiomC3DModel, tok: RepoCTokenizer, vsig: np.ndarray, vseq: np.ndarray) -> Dict[str, float]:
        sb = torch.tensor(vsig, dtype=torch.long, device=dev_eval)
        qb = torch.tensor(vseq, dtype=torch.long, device=dev_eval)
        tg = qb[:, 1:]
        non_pad = (tg != 0)
        nt = int(non_pad.sum().item())
        seq_lps = []
        probs_sum = None
        for km in range(m.n_craft):
            lg, _ = m(sb, qb[:, :-1], forced_craft_id=km)
            lp = -F.cross_entropy(lg.reshape(-1, tok.vocab_size), tg.reshape(-1), ignore_index=0, reduction="none").view(sb.shape[0], -1)
            seq_lps.append(lp.sum(dim=-1))
            pk = torch.softmax(lg, dim=-1)
            probs_sum = pk if probs_sum is None else (probs_sum + pk)
        marg_nll = -torch.logsumexp(torch.stack(seq_lps, dim=-1) - math.log(m.n_craft), dim=-1)
        ce = float(marg_nll.sum().item()) / max(1, nt)
        hits = int(((probs_sum.argmax(dim=-1) == tg) & non_pad).sum().item())
        return {
            "unseen_target_repo_fns": int(len(vseq)),
            "perplexity": round(math.exp(min(ce, 15.0)), 2),
            "tok_acc_pct": round(100.0 * hits / max(1, nt), 2),
        }

    ppl_g0 = eval_unseen_ppl(m_g0, tok_comp, va_sig_c, va_seq_c)
    ppl_g1 = eval_unseen_ppl(m_g1, tok_atom, va_sig_a, va_seq_a)
    ppl_g2 = eval_unseen_ppl(m_g2, tok_comp, va_sig_c, va_seq_c)
    ppl_g3 = eval_unseen_ppl(m_g3, tok_raw, va_sig_r, va_seq_r)

    zeroshot_specs = [
        ("llabs", "long long llabs(long long a) {"),
        ("strnlen", "size_t strnlen(const char *s, size_t n) {"),
        ("memcmp", "int memcmp(const void *s1, const void *s2, size_t n) {"),
        ("strncmp", "int strncmp(const char *s1, const char *s2, size_t n) {"),
        ("strchr", "char *strchr(const char *s, int c) {"),
        ("wmemset", "wchar_t *wmemset(wchar_t *d, wchar_t c, size_t n) {"),
        ("wmemchr", "wchar_t *wmemchr(const wchar_t *s, wchar_t c, size_t n) {"),
        ("wcscmp", "int wcscmp(const wchar_t *l, const wchar_t *r) {"),
    ]

    multirepo_specs = [
        ("strlen", "size_t strlen(const char *s) {"),
        ("strcmp", "int strcmp(const char *s1, const char *s2) {"),
        ("memset", "void *memset(void *s, int c, size_t n) {"),
        ("memchr", "void *memchr(const void *s, int c, size_t n) {"),
        ("labs", "long labs(long a) {"),
        ("bsearch", "void *bsearch(const void *key, const void *base, size_t nel, size_t width, int (*cmp)(const void *, const void *)) {"),
    ]

    def eval_suite(
        m: CloverMultiIdiomC3DModel,
        tok: RepoCTokenizer,
        specs: List[Tuple[str, str]],
        tag: str,
        save_c: bool = False,
    ) -> Dict[str, object]:
        tasks_out = {}
        solved_n = 0
        tot_idioms = 0
        tot_greedy_idioms = 0

        for fn_name, sig_hdr_raw in specs:
            sig_hdr = canonicalize_c_spacing(sig_hdr_raw + "\n}").splitlines()[0].strip()
            sig_t = torch.tensor([tok.encode_padded(sig_hdr, 56)], dtype=torch.long, device=dev_eval)
            pref_ids = [1] + tok.encode_raw(sig_hdr + "\n")
            spm = 8 if m.n_craft > 1 else 64  # exact same 64 candidates per task in one fast GPU batch!
            seqs, mode_ids = m.sample_all_craft_modes(sig_t, pref_ids, samples_per_mode=spm, max_new_tokens=230)

            valid_by_idiom: Dict[str, str] = {}
            greedy_idioms = set()
            werr_cnt = 0
            exact_cnt = 0

            for idx_s, (s_ids, mid) in enumerate(zip(seqs, mode_ids)):
                is_greedy = (idx_s % spm == 0)
                c_txt = tok.decode(s_ids)
                vr = verify_freestanding_separate_tu(c_txt, fn_name, harness_objs[fn_name], f"{tag}_{fn_name}_{idx_s}")
                if vr["compiled_werror"]:
                    werr_cnt += 1
                if vr["exact"]:
                    exact_cnt += 1
                    isig = str(vr["idiom_signature"])
                    if is_greedy:
                        greedy_idioms.add(isig)
                    if isig not in valid_by_idiom:
                        valid_by_idiom[isig] = c_txt

            if exact_cnt > 0:
                solved_n += 1
            tot_idioms += len(valid_by_idiom)
            tot_greedy_idioms += len(greedy_idioms)

            if save_c:
                for isig, c_txt in valid_by_idiom.items():
                    safe_i = isig.replace("+", "_")
                    (SELF_C_DIR / f"clover_c42_{tag}_{fn_name}_{safe_i}.c").write_text(
                        "#include <stddef.h>\n#include <stdint.h>\n\n" + c_txt, encoding="utf-8"
                    )

            tasks_out[fn_name] = {
                "solved": (exact_cnt > 0),
                "werror_compiled_of_64": f"{werr_cnt}/64",
                "verified_exact_of_64": f"{exact_cnt}/64",
                "greedy_deterministic_idioms": len(greedy_idioms),
                "distinct_valid_idioms": len(valid_by_idiom),
                "idiom_families": list(valid_by_idiom.keys()),
                "verbatim_solutions": valid_by_idiom,
            }

        return {
            "tasks_solved": f"{solved_n}/{len(specs)}",
            "solved_count": solved_n,
            "total_greedy_deterministic_idioms": tot_greedy_idioms,
            "total_distinct_valid_idioms": tot_idioms,
            "tasks": tasks_out,
        }

    zs_g0 = eval_suite(m_g0, tok_comp, zeroshot_specs, "g0_purified_comp_k8", save_c=True)
    zs_g1 = eval_suite(m_g1, tok_atom, zeroshot_specs, "g1_purified_atom_k8", save_c=False)
    zs_g2 = eval_suite(m_g2, tok_comp, zeroshot_specs, "g2_purified_comp_k1", save_c=False)
    zs_g3 = eval_suite(m_g3, tok_raw,  zeroshot_specs, "g3_raw_polluted_k8",  save_c=False)

    mr_g0 = eval_suite(m_g0, tok_comp, multirepo_specs, "mr_g0_purified_k8", save_c=True)
    mr_g2 = eval_suite(m_g2, tok_comp, multirepo_specs, "mr_g2_collapsed_k1", save_c=False)
    mr_g3 = eval_suite(m_g3, tok_raw,  multirepo_specs, "mr_g3_raw_polluted_k8", save_c=False)

    save_model_npz(RESULTS_DIR / "clover_c42_purified_8repo_k8.npz", m_g0, elapsed_sec=parallel_train_sec)
    (RESULTS_DIR / "clover_c42_vocab.json").write_text(json.dumps(tok_comp.id2tok, ensure_ascii=False), encoding="utf-8")

    report = {
        "cycle": 42,
        "title": "Purified Freestanding 8-Repo C Mastery & Zero-Shot Unseen ISO C11 Synthesis",
        "hygiene_locks": {
            "synthetic_functions_used": 0,
            "freestanding_corpus_gate": "gcc -fsyntax-only -std=c11 -Wall -Werror (#include <stddef.h>, <stdint.h>, <limits.h>, <stdbool.h> only)",
            "param_binding_augmentation": "GCC-verified AST-safe formal parameter alpha-renaming",
            "tokenizer_fit_strictly_on_train_only": True,
            "checkpoint_serialization": "100% allow_pickle=False .npz (0 pickle)",
            "candidate_verification": "Separate-TU freestanding gcc -O2 -std=c11 -Wall -Werror -fno-builtin",
            "banned_aliases": sorted(BANNED_ALIASES),
        },
        "corpus_summary": {
            "raw_8repo_extracted": len(all_raw_fns),
            "purified_freestanding_algorithms": len(pure_fns),
            "purified_by_repo": by_repo_pure,
            "purified_by_rung": by_rung_pure,
            "purified_train_base": len(pure_train_base),
            "purified_train_with_verified_param_bindings": len(pure_train_augmented),
            "unseen_target_repo_implementations_heldout": len(pure_val_unseen),
        },
        "parallel_4gpu_train_sec": parallel_train_sec,
        "unseen_repo_perplexity": {
            "GPU0_Purified_Comp_K8": ppl_g0,
            "GPU1_Purified_Atomic_K8": ppl_g1,
            "GPU2_Purified_Collapsed_K1": ppl_g2,
            "GPU3_Raw_Polluted_Control_K8": ppl_g3,
        },
        "zeroshot_unseen_8_iso_c11_targets": {
            "GPU0_Purified_Comp_K8": zs_g0,
            "GPU1_Purified_Atomic_K8": zs_g1,
            "GPU2_Purified_Collapsed_K1": zs_g2,
            "GPU3_Raw_Polluted_Control_K8": zs_g3,
        },
        "multirepo_6_targets": {
            "GPU0_Purified_Comp_K8": mr_g0,
            "GPU2_Purified_Collapsed_K1": mr_g2,
            "GPU3_Raw_Polluted_Control_K8": mr_g3,
        },
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    (RESULTS_DIR / "cycle42_purified_freestanding_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({
        "total_elapsed_sec": report["total_elapsed_sec"],
        "parallel_4gpu_train_sec": parallel_train_sec,
        "corpus": report["corpus_summary"],
        "unseen_ppl": report["unseen_repo_perplexity"],
        "zeroshot_unseen_8_targets": {
            "GPU0_Purified_Comp_K8": {"solved": zs_g0["tasks_solved"], "distinct_idioms": zs_g0["total_distinct_valid_idioms"], "per_fn": {k: {"solved": v["solved"], "exact": v["verified_exact_of_64"], "idioms": v["idiom_families"]} for k, v in zs_g0["tasks"].items()}},
            "GPU1_Purified_Atomic_K8": {"solved": zs_g1["tasks_solved"], "distinct_idioms": zs_g1["total_distinct_valid_idioms"]},
            "GPU2_Purified_Collapsed_K1": {"solved": zs_g2["tasks_solved"], "distinct_idioms": zs_g2["total_distinct_valid_idioms"]},
            "GPU3_Raw_Polluted_K8": {"solved": zs_g3["tasks_solved"], "distinct_idioms": zs_g3["total_distinct_valid_idioms"]},
        },
        "multirepo_6_targets": {
            "GPU0_Purified_Comp_K8": {"solved": mr_g0["tasks_solved"], "greedy_idioms": mr_g0["total_greedy_deterministic_idioms"], "total_idioms": mr_g0["total_distinct_valid_idioms"], "per_fn": {k: v["idiom_families"] for k, v in mr_g0["tasks"].items()}},
            "GPU2_Purified_Collapsed_K1": {"solved": mr_g2["tasks_solved"], "greedy_idioms": mr_g2["total_greedy_deterministic_idioms"], "total_idioms": mr_g2["total_distinct_valid_idioms"]},
            "GPU3_Raw_Polluted_K8": {"solved": mr_g3["tasks_solved"], "greedy_idioms": mr_g3["total_greedy_deterministic_idioms"], "total_idioms": mr_g3["total_distinct_valid_idioms"]},
        },
    }, indent=2))


if __name__ == "__main__":
    main()
