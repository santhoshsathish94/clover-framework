#!/usr/bin/env python3
"""
Clover Cycle 43 — Cup 2 vs. Cup 3 Pure Self-Taught C Discovery (`0%` Human Code!)
=================================================================================
Runs side-by-side across all `4 x RTX 3090` GPUs (`Cup 1` human-repo weights are 100% untouched!):
  - `GPU 0` (`Cup2_Empty_SelfTune`): 100% brand-new empty cup + Phase-0 motor babble + Rung 1->4 GPU self-fine-tuning
  - `GPU 1` (`Cup2_Frozen_NoTune_Control`): 100% empty cup + Phase-0 motor babble ONLY (no rung self-fine-tuning)
  - `GPU 2` (`Cup3_OwnMathCubes_SelfTune_A`): Empty C-writer + Clover's OWN Cycles 20-21 6D Hypercube/Circle cubes + Rung 1->4 self-fine-tuning
  - `GPU 3` (`Cup3_OwnMathCubes_SelfTune_B`): Second independent Cup-3 explorer seed + Rung 1->4 self-fine-tuning

Every goal (`18` goals across Rungs 1->4, starting from `add2` = adding 2 numbers!) is given
SOLELY as `(20 probe inputs -> 20 target outputs)` with anonymized function name `f(...)`,
verified on `500` completely unseen 64-bit / guard-paged array test cases!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clover.pure_self_coder import (
    CloverPureSelfCoder3D,
    PureCSymbolTokenizer,
    babble_pure_c11_function,
    encode_io_probe_table,
    load_cup3_self_geometry_table,
    recombine_own_verified_c,
    save_pure_coder_npz,
)

RESULTS_DIR = ROOT / "results"
PURE_OUT_DIR = ROOT / "self_written_c_pure_c43"
BUILD_DIR = ROOT / "build_cache_c43"
for d in (RESULTS_DIR, PURE_OUT_DIR, BUILD_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Public `20` Spec Probes vs. Disjoint `500` Unseen Test Cases (`0` Overlap!)
# ---------------------------------------------------------------------------

PROBES_S1: List[Tuple[int]] = [
    (0,), (1,), (2,), (3,), (4,), (5,), (7,), (8,), (9,), (12,),
    (15,), (16,), (25,), (31,), (32,), (-1,), (-4,), (-9,), (64,), (97,),
]

PROBES_S2: List[Tuple[int, int]] = [
    (0, 0), (1, 0), (0, 5), (3, 5), (12, 8), (9, 3), (7, 7), (-4, 9), (10, -3), (-6, -2),
    (48, 18), (15, 25), (2, 10), (100, 25), (17, 31), (-15, 6), (64, 16), (8, 12), (21, 14), (1, 63),
]

PROBES_S3: List[Tuple[int, int, int]] = [
    (1, 2, 3), (3, 1, 2), (2, 3, 1), (5, 5, 1), (9, -3, 4),
    (0, 10, -10), (7, 7, 7), (-8, -2, -5), (100, 1, 50), (4, 9, 4),
    (12, 3, 8), (-1, 0, 1), (20, 30, 10), (6, 2, 9), (15, 15, 20),
    (-20, 5, -5), (8, 1, 3), (42, 17, 99), (0, 0, 5), (11, 22, 11),
]

PROBES_ARR: List[Tuple[Tuple[int, ...], int]] = [
    ((5,), 1), ((3, 7), 2), ((9, 2, 6), 3), ((-4, 8, -1, 3), 4), ((0, 5, 2), 3),
    ((4, 0, 9, 1), 4), ((1, 2, 3, 4, 5), 5), ((-9, -2, -5), 3), ((10, 20, 0, 30), 4), ((7, 7, 7), 3),
    ((0,), 1), ((12, -12, 4, 8), 4), ((1, 0, 0, 2), 4), ((100, 50, 75), 3), ((2, 4, 6, 8, 0), 5),
    ((-1, -5, -3, -2), 4), ((9, 8, 7, 6), 4), ((3, 3, 0, 9), 4), ((42, 11), 2), ((6, 1, 9, 2, 5), 5),
]


def _i64(v: int) -> int:
    v = int(v) & 0xFFFFFFFFFFFFFFFF
    return v - (1 << 64) if v >= (1 << 63) else v


def _is_prime_py(n: int) -> int:
    if n < 2:
        return 0
    if n in (2, 3):
        return 1
    if n % 2 == 0 or n % 3 == 0:
        return 0
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return 0
        d += 6
    return 1


GOALS_LADDER: List[Dict[str, object]] = [
    # Rung 1: Pure Numbers & Order (Starting at "Add 2 Numbers"!)
    {"id": "G01_add2", "rung": 1, "arity": "s2", "fn": lambda a, b: _i64(a + b)},
    {"id": "G02_sub2", "rung": 1, "arity": "s2", "fn": lambda a, b: _i64(a - b)},
    {"id": "G03_neg",  "rung": 1, "arity": "s1", "fn": lambda x: _i64(-x)},
    {"id": "G04_abs",  "rung": 1, "arity": "s1", "fn": lambda x: _i64(abs(x))},
    {"id": "G05_max2", "rung": 1, "arity": "s2", "fn": lambda a, b: a if a > b else b},
    {"id": "G06_min2", "rung": 1, "arity": "s2", "fn": lambda a, b: a if a < b else b},

    # Rung 2: Bitwise Shapes & 3-Way Order
    {"id": "G07_is_odd",     "rung": 2, "arity": "s1", "fn": lambda x: x & 1},
    {"id": "G08_lowest_bit", "rung": 2, "arity": "s1", "fn": lambda x: _i64(x & (-x))},
    {"id": "G09_is_pow2",    "rung": 2, "arity": "s1", "fn": lambda x: 1 if (x > 0 and (x & (x - 1)) == 0) else 0},
    {"id": "G10_median3",    "rung": 2, "arity": "s3", "fn": lambda a, b, c: sorted([a, b, c])[1]},

    # Rung 3: Emergent Loops, Sums, Roots & Number Theory
    {"id": "G11_sum_1_to_n", "rung": 3, "arity": "s1", "fn": lambda n: (n * (n + 1)) // 2 if n > 0 else 0, "domain": "small_int"},
    {"id": "G12_popcount64", "rung": 3, "arity": "s1", "fn": lambda x: bin(x & 0xFFFFFFFFFFFFFFFF).count("1")},
    {"id": "G13_isqrt",      "rung": 3, "arity": "s1", "fn": lambda n: math.isqrt(n) if n > 0 else 0, "domain": "nonneg"},
    {"id": "G14_gcd",        "rung": 3, "arity": "s2", "fn": lambda a, b: math.gcd(abs(a), abs(b)), "domain": "gcd_pair"},
    {"id": "G15_is_prime",   "rung": 3, "arity": "s1", "fn": _is_prime_py, "domain": "prime_int"},

    # Rung 4: Pointers & Memory Arrays
    {"id": "G16_array_sum",       "rung": 4, "arity": "arr", "fn": lambda p, n: _i64(sum(p[:n]))},
    {"id": "G17_array_max",       "rung": 4, "arity": "arr", "fn": lambda p, n: max(p[:n]) if n > 0 else 0},
    {"id": "G18_count_until_zero","rung": 4, "arity": "arr", "fn": lambda p, n: next((i for i in range(n) if p[i] == 0), n)},
]


def build_unseen_500_tests() -> Dict[str, List[Tuple]]:
    """
    Generates `500` unseen test cases per domain, strictly disjoint from the `20` spec probes!
    """
    rng = np.random.default_rng(9992043)
    p1_set = set(PROBES_S1)
    p2_set = set(PROBES_S2)
    p3_set = set(PROBES_S3)

    s1_gen: List[Tuple[int]] = []
    while len(s1_gen) < 500:
        r = float(rng.random())
        if r < 0.35:
            v = int(rng.integers(-5000, 5000))
        elif r < 0.70:
            v = int(1 << int(rng.integers(0, 61))) * (1 if rng.random() < 0.7 else -1)
        else:
            v = int(rng.integers(-(1 << 40), 1 << 40))
        if (v,) not in p1_set:
            s1_gen.append((v,))

    s1_small: List[Tuple[int]] = []
    for cand in list(range(-50, 600)):
        if (cand,) not in p1_set:
            s1_small.append((cand,))
        if len(s1_small) >= 500:
            break

    s1_nonneg: List[Tuple[int]] = []
    while len(s1_nonneg) < 500:
        v = int(rng.integers(-20, 0)) if rng.random() < 0.1 else int(rng.integers(0, 200000))
        if (v,) not in p1_set:
            s1_nonneg.append((v,))

    s1_prime: List[Tuple[int]] = []
    for cand in list(range(-10, 800)):
        if (cand,) not in p1_set:
            s1_prime.append((cand,))
        if len(s1_prime) >= 500:
            break

    s2_gen: List[Tuple[int, int]] = []
    while len(s2_gen) < 500:
        a = int(rng.integers(-(1 << 35), 1 << 35))
        b = int(rng.integers(-(1 << 35), 1 << 35))
        if (a, b) not in p2_set:
            s2_gen.append((a, b))

    s2_gcd: List[Tuple[int, int]] = []
    while len(s2_gcd) < 500:
        g = int(rng.integers(1, 80))
        a = int(rng.integers(-40, 120)) * g
        b = int(rng.integers(-40, 120)) * g
        if (a, b) not in p2_set:
            s2_gcd.append((a, b))

    s3_gen: List[Tuple[int, int, int]] = []
    while len(s3_gen) < 500:
        t = (int(rng.integers(-100000, 100000)), int(rng.integers(-100000, 100000)), int(rng.integers(-100000, 100000)))
        if t not in p3_set:
            s3_gen.append(t)

    arr_gen: List[Tuple[Tuple[int, ...], int]] = []
    p_arr_set = set(PROBES_ARR)
    while len(arr_gen) < 500:
        ln = int(rng.integers(1, 14))
        vals = tuple(int(0 if rng.random() < 0.18 else rng.integers(-500, 500)) for _ in range(ln))
        if (vals, ln) not in p_arr_set:
            arr_gen.append((vals, ln))

    return {
        "s1": s1_gen,
        "small_int": s1_small,
        "nonneg": s1_nonneg,
        "prime_int": s1_prime,
        "s2": s2_gen,
        "gcd_pair": s2_gcd,
        "s3": s3_gen,
        "arr": arr_gen,
    }


UNSEEN_TESTS = build_unseen_500_tests()


def get_probes_for_arity(arity: str) -> List[Tuple]:
    return {"s1": PROBES_S1, "s2": PROBES_S2, "s3": PROBES_S3, "arr": PROBES_ARR}[arity]


def compute_goal_probe_outputs(goal: Dict[str, object]) -> List[int]:
    arity = str(goal["arity"])
    fn: Callable = goal["fn"]  # type: ignore
    probes = get_probes_for_arity(arity)
    if arity == "arr":
        return [int(fn(p, n)) for (p, n) in probes]
    return [int(fn(*inp)) for inp in probes]


# ---------------------------------------------------------------------------
# 2. Fast Guard-Paged `sigsetjmp(SIGFPE|SIGILL|SIGSEGV|SIGALRM)` C11 Batch Sandbox
# ---------------------------------------------------------------------------

def _quick_c_balanced(src: str, arity: str) -> bool:
    req_hdr = {
        "s1": "int64_t f(int64_t x) {",
        "s2": "int64_t f(int64_t x, int64_t y) {",
        "s3": "int64_t f(int64_t x, int64_t y, int64_t z) {",
        "arr": "int64_t f(const int64_t *p, int64_t n) {",
    }[arity]
    s = src.strip()
    if not s.startswith(req_hdr) or not s.endswith("}") or "return" not in s:
        return False
    # Reject recursive `f(...)` calls inside body!
    body = s[len(req_hdr) :]
    if re.search(r"\bf\s*\(", body):
        return False
    for o_ch, c_ch in [("(", ")"), ("{", "}"), ("[", "]")]:
        if s.count(o_ch) != s.count(c_ch):
            return False
    return True


def evaluate_pure_c_batch(
    candidates: Sequence[str],
    arity: str,
    helper_defs_c: str,
    worker_tag: str,
) -> List[Optional[List[int]]]:
    """
    Compiles & executes a batch of candidate pure C11 functions on all `20` standardized probes
    inside a hardware-guard-paged (`mmap PROT_NONE`) + `sigsetjmp(SIGFPE|SIGILL|SIGSEGV|SIGALRM)`
    sandbox (`2,500 us` per candidate!). Returns `List[Optional[List[int]]]` (`None` if syntax/UB/hang).
    """
    n_cand = len(candidates)
    results: List[Optional[List[int]]] = [None] * n_cand
    if n_cand == 0:
        return results

    # 1. Fast parallel syntax filter (`chunks of 16` via `gcc -fsyntax-only`)
    pre_valid: List[int] = [i for i, c in enumerate(candidates) if _quick_c_balanced(c, arity)]
    if not pre_valid:
        return results

    hdr_only = "#include <stdint.h>\n#include <stddef.h>\n" + helper_defs_c + "\n"

    # Single-pass RAM `/dev/shm` syntax check for all balanced candidates (`~12 ms` vs 192 spawns!)
    shm_syn = Path(f"/dev/shm/synbatch_{os.getpid()}_{worker_tag}.c")
    blocks = [hdr_only]
    for idx in pre_valid:
        blocks.append(candidates[idx].replace("int64_t f(", f"int64_t cf_{idx}(", 1) + "\n")
    shm_syn.write_text("\n".join(blocks), encoding="utf-8")
    r_all = subprocess.run(["gcc", "-fsyntax-only", "-std=c11", "-fwrapv", "-w", str(shm_syn)], capture_output=True, text=True)
    try:
        shm_syn.unlink()
    except OSError:
        pass

    if r_all.returncode == 0:
        syn_ok = list(pre_valid)
    else:
        bad_ids = {int(m) for m in re.findall(r"cf_(\d+)", r_all.stderr)}
        syn_ok = [i for i in pre_valid if i not in bad_ids]
        # Verify the filtered survivors compile cleanly in 1 shot; if any stray error remains, check individually
        if syn_ok:
            shm_v2 = Path(f"/dev/shm/synv2_{os.getpid()}_{worker_tag}.c")
            shm_v2.write_text(hdr_only + "\n".join(candidates[i].replace("int64_t f(", f"int64_t cf_{i}(", 1) for i in syn_ok), encoding="utf-8")
            r_v2 = subprocess.run(["gcc", "-fsyntax-only", "-std=c11", "-fwrapv", "-w", str(shm_v2)], capture_output=True, text=True)
            try:
                shm_v2.unlink()
            except OSError:
                pass
            if r_v2.returncode != 0:
                bad2 = {int(m) for m in re.findall(r"cf_(\d+)", r_v2.stderr)}
                syn_ok = [i for i in syn_ok if i not in bad2]

    if not syn_ok:
        return results

    # 2. Pack all syntax-valid candidates into ONE C11 batch runner (`1` gcc call + `1` execution!)
    fn_defs = []
    ptr_tbl = []
    for k, orig_i in enumerate(syn_ok):
        fn_defs.append(candidates[orig_i].replace("int64_t f(", f"static int64_t cf_{k}(", 1))
        ptr_tbl.append(f"cf_{k}")

    probes = get_probes_for_arity(arity)
    if arity == "s1":
        probe_c = "static const int64_t P1[20] = {" + ", ".join(f"{x[0]}LL" for x in probes) + "};\n"
        fn_type = "typedef int64_t (*fn_t)(int64_t);"
        call_loop = "for (int j = 0; j < 20; j++) out[j] = FNS[k](P1[j]);"
    elif arity == "s2":
        probe_c = (
            "static const int64_t PA[20] = {" + ", ".join(f"{x[0]}LL" for x in probes) + "};\n"
            "static const int64_t PB[20] = {" + ", ".join(f"{x[1]}LL" for x in probes) + "};\n"
        )
        fn_type = "typedef int64_t (*fn_t)(int64_t, int64_t);"
        call_loop = "for (int j = 0; j < 20; j++) out[j] = FNS[k](PA[j], PB[j]);"
    elif arity == "s3":
        probe_c = (
            "static const int64_t PA[20] = {" + ", ".join(f"{x[0]}LL" for x in probes) + "};\n"
            "static const int64_t PB[20] = {" + ", ".join(f"{x[1]}LL" for x in probes) + "};\n"
            "static const int64_t PC[20] = {" + ", ".join(f"{x[2]}LL" for x in probes) + "};\n"
        )
        fn_type = "typedef int64_t (*fn_t)(int64_t, int64_t, int64_t);"
        call_loop = "for (int j = 0; j < 20; j++) out[j] = FNS[k](PA[j], PB[j], PC[j]);"
    elif arity == "arr":
        arr_rows = []
        len_rows = []
        for vals, ln in probes:
            padded = list(vals) + [0] * (8 - len(vals))
            arr_rows.append("{" + ", ".join(f"{v}LL" for v in padded) + "}")
            len_rows.append(str(ln))
        probe_c = (
            "static const int64_t PARR[20][8] = {" + ", ".join(arr_rows) + "};\n"
            "static const int64_t PLEN[20] = {" + ", ".join(len_rows) + "};\n"
        )
        fn_type = "typedef int64_t (*fn_t)(const int64_t *, int64_t);"
        # Place array right at upper boundary of guard-paged middle page AND lower boundary so OOB faults!
        call_loop = """
            for (int j = 0; j < 20; j++) {
                int64_t n = PLEN[j];
                int64_t *hi_buf = (int64_t *)(g_mid + 4096) - n;
                for (int q = 0; q < n; q++) hi_buf[q] = PARR[j][q];
                int64_t v1 = FNS[k](hi_buf, n);
                int64_t *lo_buf = (int64_t *)g_mid;
                for (int q = 0; q < n; q++) lo_buf[q] = PARR[j][q];
                int64_t v2 = FNS[k](lo_buf, n);
                if (v1 != v2) siglongjmp(g_jmp, 1);
                out[j] = v1;
            }
        """
    else:
        raise ValueError(arity)

    batch_h = hashlib.blake2b(f"{worker_tag}_{time.time_ns()}".encode(), digest_size=6).hexdigest()
    bc_path = BUILD_DIR / f"batch_{worker_tag}_{batch_h}.c"
    bb_path = BUILD_DIR / f"batch_{worker_tag}_{batch_h}.bin"

    c_prog = f"""#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/time.h>
#include <sys/mman.h>

static sigjmp_buf g_jmp;
static void trap_hdl(int sig) {{ (void)sig; siglongjmp(g_jmp, 1); }}

{helper_defs_c}

{chr(10).join(fn_defs)}

{fn_type}
static const fn_t FNS[{len(syn_ok)}] = {{{", ".join(ptr_tbl)}}};
{probe_c}

int main(void) {{
    char *g_arena = mmap(NULL, 12288, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char *g_mid = g_arena + 4096;
    mprotect(g_mid, 4096, PROT_READ | PROT_WRITE);

    struct sigaction sa = {{0}};
    sa.sa_handler = trap_hdl;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGFPE, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGALRM, &sa, NULL);

    int64_t out[20];
    for (int k = 0; k < {len(syn_ok)}; k++) {{
        struct itimerval itv = {{{{0, 0}}, {{0, 800}}}};
        setitimer(ITIMER_REAL, &itv, NULL);
        if (sigsetjmp(g_jmp, 1) == 0) {{
            {call_loop}
            struct itimerval off = {{{{0, 0}}, {{0, 0}}}};
            setitimer(ITIMER_REAL, &off, NULL);
            printf("OK %d", k);
            for (int j = 0; j < 20; j++) printf(" %lld", (long long)out[j]);
            printf("\\n");
        }} else {{
            struct itimerval off = {{{{0, 0}}, {{0, 0}}}};
            setitimer(ITIMER_REAL, &off, NULL);
        }}
    }}
    return 0;
}}
"""
    bc_path.write_text(c_prog, encoding="utf-8")
    comp = subprocess.run(
        ["gcc", "-O1", "-std=c11", "-fwrapv", "-fsanitize=shift,integer-divide-by-zero", "-fsanitize-trap=shift,integer-divide-by-zero", "-w", str(bc_path), "-o", str(bb_path)],
        capture_output=True,
    )
    if comp.returncode != 0:
        try:
            bc_path.unlink()
        except OSError:
            pass
        return results

    try:
        run_r = subprocess.run([str(bb_path)], capture_output=True, text=True, timeout=4.0)
        for line in run_r.stdout.splitlines():
            if line.startswith("OK "):
                parts = line.split()
                if len(parts) == 22:
                    k_idx = int(parts[1])
                    vals = [int(x) for x in parts[2:]]
                    results[syn_ok[k_idx]] = vals
    except Exception:
        pass
    finally:
        for p in (bc_path, bb_path):
            try:
                p.unlink()
            except OSError:
                pass

    return results


def verify_500_unseen_exact(
    c_src: str,
    goal: Dict[str, object],
    helper_defs_c: str,
    worker_tag: str,
) -> bool:
    """
    Tests a `20/20` probe-matching pure C discovery on `500` completely unseen 64-bit / guard-paged
    array test cases (`0` overlap with `20` probes -> `0%` lookup-table cheating possible!).
    """
    arity = str(goal["arity"])
    dom = str(goal.get("domain", arity))
    tests = UNSEEN_TESTS[dom]
    fn_py: Callable = goal["fn"]  # type: ignore

    h = hashlib.blake2b(f"v500_{worker_tag}_{c_src}".encode(), digest_size=6).hexdigest()
    vc_p = BUILD_DIR / f"v500_{worker_tag}_{h}.c"
    vb_p = BUILD_DIR / f"v500_{worker_tag}_{h}.bin"

    renamed_fn = c_src.replace("int64_t f(", "static int64_t uut_f(", 1)

    if arity == "s1":
        exp = [int(fn_py(t[0])) for t in tests]
        test_tbl = (
            "static const int64_t TX[500] = {" + ", ".join(f"{t[0]}LL" for t in tests) + "};\n"
            "static const int64_t TY[500] = {" + ", ".join(f"{y}LL" for y in exp) + "};\n"
        )
        loop_c = "for (int i = 0; i < 500; i++) if (uut_f(TX[i]) == TY[i]) hits++;"
    elif arity == "s2":
        exp = [int(fn_py(t[0], t[1])) for t in tests]
        test_tbl = (
            "static const int64_t TA[500] = {" + ", ".join(f"{t[0]}LL" for t in tests) + "};\n"
            "static const int64_t TB[500] = {" + ", ".join(f"{t[1]}LL" for t in tests) + "};\n"
            "static const int64_t TY[500] = {" + ", ".join(f"{y}LL" for y in exp) + "};\n"
        )
        loop_c = "for (int i = 0; i < 500; i++) if (uut_f(TA[i], TB[i]) == TY[i]) hits++;"
    elif arity == "s3":
        exp = [int(fn_py(t[0], t[1], t[2])) for t in tests]
        test_tbl = (
            "static const int64_t TA[500] = {" + ", ".join(f"{t[0]}LL" for t in tests) + "};\n"
            "static const int64_t TB[500] = {" + ", ".join(f"{t[1]}LL" for t in tests) + "};\n"
            "static const int64_t TC[500] = {" + ", ".join(f"{t[2]}LL" for t in tests) + "};\n"
            "static const int64_t TY[500] = {" + ", ".join(f"{y}LL" for y in exp) + "};\n"
        )
        loop_c = "for (int i = 0; i < 500; i++) if (uut_f(TA[i], TB[i], TC[i]) == TY[i]) hits++;"
    elif arity == "arr":
        exp = [int(fn_py(t[0], t[1])) for t in tests]
        rows_c = []
        lens_c = []
        for vals, ln in tests:
            pad = list(vals) + [0] * (16 - len(vals))
            rows_c.append("{" + ", ".join(f"{v}LL" for v in pad) + "}")
            lens_c.append(str(ln))
        test_tbl = (
            "static const int64_t TARR[500][16] = {" + ", ".join(rows_c) + "};\n"
            "static const int64_t TLEN[500] = {" + ", ".join(lens_c) + "};\n"
            "static const int64_t TY[500] = {" + ", ".join(f"{y}LL" for y in exp) + "};\n"
        )
        loop_c = """
            for (int i = 0; i < 500; i++) {
                int64_t n = TLEN[i];
                int64_t *hi = (int64_t *)(g_mid + 4096) - n;
                for (int q = 0; q < n; q++) hi[q] = TARR[i][q];
                if (uut_f(hi, n) == TY[i]) hits++;
            }
        """
    else:
        raise ValueError(arity)

    v_src = f"""#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/time.h>
#include <sys/mman.h>

static sigjmp_buf g_jmp;
static void trap_hdl(int sig) {{ (void)sig; siglongjmp(g_jmp, 1); }}

{helper_defs_c}
{renamed_fn}
{test_tbl}

int main(void) {{
    char *g_arena = mmap(NULL, 12288, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char *g_mid = g_arena + 4096;
    mprotect(g_mid, 4096, PROT_READ | PROT_WRITE);
    struct sigaction sa = {{0}};
    sa.sa_handler = trap_hdl;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGFPE, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGALRM, &sa, NULL);
    struct itimerval itv = {{{{0, 0}}, {{0, 150000}}}};
    setitimer(ITIMER_REAL, &itv, NULL);
    int hits = 0;
    if (sigsetjmp(g_jmp, 1) == 0) {{
        {loop_c}
    }}
    printf("%d/500\\n", hits);
    return 0;
}}
"""
    vc_p.write_text(v_src, encoding="utf-8")
    comp = subprocess.run(
        ["gcc", "-O1", "-std=c11", "-fwrapv", "-fsanitize=shift,integer-divide-by-zero", "-fsanitize-trap=shift,integer-divide-by-zero", "-w", str(vc_p), "-o", str(vb_p)],
        capture_output=True,
    )
    if comp.returncode != 0:
        try:
            vc_p.unlink()
        except OSError:
            pass
        return False
    try:
        r = subprocess.run([str(vb_p)], capture_output=True, text=True, timeout=0.5)
        ok = (r.stdout.strip() == "500/500")
    except Exception:
        ok = False
    finally:
        for p in (vc_p, vb_p):
            try:
                p.unlink()
            except OSError:
                pass
    return ok


def structural_fingerprint(c_src: str) -> str:
    """
    Deduplicates identical formulas (`whitespace-normalized`) while keeping every genuinely
    distinct C expression/loop Clover invents!
    """
    return " ".join(c_src.split())


# ---------------------------------------------------------------------------
# 3. Per-GPU Self-Discovery & Self-Fine-Tuning Worker (`Cup 2` vs `Cup 3`)
# ---------------------------------------------------------------------------

def run_gpu_cup_worker(regime: str, seed_val: int, out_json: str, out_npz: str) -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    torch.manual_seed(seed_val)
    rng = np.random.default_rng(seed_val)

    use_cup3_math_cubes = regime.startswith("Cup3_")
    do_rung_selftune = ("NoTune" not in regime)

    cup3_tbl = load_cup3_self_geometry_table(RESULTS_DIR) if use_cup3_math_cubes else None
    d_probe = 488 if use_cup3_math_cubes else 344

    tok = PureCSymbolTokenizer()
    # BRAND-NEW 100% EMPTY CUP (`random weights, ZERO human repository weights!`)
    model = CloverPureSelfCoder3D(
        vocab_size=tok.vocab_size,
        d_probe=d_probe,
        n_ways=8,
        d_model=240,
        n_heads=6,
        n_layers=4,
        r_cube=32,
        max_seq=192,
    ).to(device)

    # Experience buffer: `(io_tensor [20, d_probe], seq_ids [192])` + episodic `(arity, out_vec, code)`
    exp_io: List[np.ndarray] = []
    exp_seq: List[List[int]] = []
    seen_behavior_ways: Dict[bytes, set] = {}
    own_verified_c_pool: List[str] = []
    own_episodic_memory: List[Tuple[str, List[int], str]] = []

    def _add_verified_experience(arity: str, out_vec: Sequence[int], c_code: str, copies: int = 1) -> bool:
        # Filter trivial constant functions (`all 20 outputs identical`)
        if len(set(out_vec)) <= 1:
            return False
        beh_key = arity.encode() + b":" + np.array(out_vec, dtype=np.int64).tobytes()
        ways_set = seen_behavior_ways.setdefault(beh_key, set())
        fp = structural_fingerprint(c_code)
        if fp in ways_set:
            return False
        if copies == 1 and len(ways_set) >= 4:
            return False
        ways_set.add(fp)
        own_verified_c_pool.append(c_code)
        own_episodic_memory.append((arity, list(out_vec), c_code))

        io_mat = encode_io_probe_table(arity, get_probes_for_arity(arity), out_vec, cup3_geom_table=cup3_tbl)
        s_ids = tok.encode_padded(c_code, 192)
        for _ in range(copies):
            exp_io.append(io_mat)
            exp_seq.append(s_ids)
        return True

    # ---- PHASE 0: Pure Language Motor Babbling (`0%` Human Code!) ----
    t_p0 = time.perf_counter()
    for arity, n_babble in [("s1", 1100), ("s2", 1200), ("s3", 600), ("arr", 1100)]:
        babbles = [babble_pure_c11_function(rng, arity, ()) for _ in range(n_babble)]
        obs_list = evaluate_pure_c_batch(babbles, arity, "", f"{regime}_p0_{arity}")
        for b_src, obs in zip(babbles, obs_list):
            if obs is not None:
                _add_verified_experience(arity, obs, b_src, copies=1)
    p0_behaviors = len(seen_behavior_ways)
    p0_programs = len(own_verified_c_pool)

    def _train_gpu_steps(n_steps: int, lr: float) -> float:
        if len(exp_io) == 0:
            return 0.0
        io_t = torch.tensor(np.stack(exp_io, axis=0), dtype=torch.float32, device=device)
        sq_t = torch.tensor(np.array(exp_seq, dtype=np.int64), dtype=torch.long, device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.08, betas=(0.9, 0.98))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)
        last_ce = 0.0
        bs = min(64, len(exp_io))
        for st in range(1, n_steps + 1):
            model.train()
            tau = max(0.20, 0.80 * (1.0 - 0.8 * (st / float(n_steps))))
            idx = torch.randint(0, len(exp_io), (bs,), device=device)
            ib = io_t[idx]
            qb = sq_t[idx]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, soft_p = model(ib, qb[:, :-1], qb, gumbel_tau=tau)
                ce = F.cross_entropy(logits.reshape(-1, tok.vocab_size), qb[:, 1:].reshape(-1), ignore_index=0)
                pf = soft_p.float().clamp(min=1e-7)
                mp = pf.mean(dim=0)
                m_kl = (mp * torch.log(mp * 8.0 + 1e-8)).sum()
                s_ent = -(pf * torch.log(pf)).sum(dim=-1).mean()
                loss = ce + 0.30 * m_kl + 0.10 * s_ent + 0.06 * model.orth_loss()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            last_ce = float(ce.item())
        return round(last_ce, 4)

    # Train initial Phase-0 sensorimotor C grounding on GPU!
    p0_final_ce = _train_gpu_steps(n_steps=650, lr=1.2e-3)
    p0_sec = round(time.perf_counter() - t_p0, 2)

    # ---- RUNGS 1 -> 4: Pure Anonymized Goal Discovery & Self-Fine-Tuning ----
    earned_helpers: List[Tuple[str, int]] = []
    earned_helper_c_defs: List[str] = []
    promoted_goal_ids: set = set()
    goal_outcomes: Dict[str, Dict[str, object]] = {}
    rung_traces: List[Dict[str, object]] = []

    def _score_closeness(obs: Sequence[int], tgt: Sequence[int]) -> Tuple[int, float]:
        hits = sum(1 for a, b in zip(obs, tgt) if a == b)
        l1_log = -sum(math.log1p(min(abs(int(a) - int(b)), 10**18)) for a, b in zip(obs, tgt))
        return (hits, l1_log)

    for cur_rung in (1, 2, 3, 4):
        t_r = time.perf_counter()
        rung_goals = [g for g in GOALS_LADDER if int(g["rung"]) == cur_rung]

        # Multi-cycle self-exploration within the Rung (`4` short turtle waves per rung!)
        for wave in range(4):
            helper_c_blob = "\n".join(earned_helper_c_defs)
            for goal in rung_goals:
                gid = str(goal["id"])
                arity = str(goal["arity"])
                target_out = compute_goal_probe_outputs(goal)
                hdr_prefix = {
                    "s1": "int64_t f(int64_t x) {\n",
                    "s2": "int64_t f(int64_t x, int64_t y) {\n",
                    "s3": "int64_t f(int64_t x, int64_t y, int64_t z) {\n",
                    "arr": "int64_t f(const int64_t *p, int64_t n) {\n",
                }[arity]

                rec = goal_outcomes.setdefault(gid, {
                    "rung": cur_rung,
                    "arity": arity,
                    "solved_500_unseen": False,
                    "solved_by_neural_gpu": False,
                    "best_probe_hits_of_20": 0,
                    "closest_near_miss_code": "",
                    "distinct_pure_ways": [],
                    "way_fingerprints": set(),
                })

                # Pull Clover's OWN Top-10 closest valid C functions for this goal from its own episodic memory!
                scored_mem = [
                    (_score_closeness(m_obs, target_out), m_code)
                    for (m_ar, m_obs, m_code) in own_episodic_memory
                    if m_ar == arity
                ]
                scored_mem.sort(key=lambda x: x[0], reverse=True)
                top_near_pool = [c for _, c in scored_mem[:10]]
                if scored_mem and scored_mem[0][0][0] > int(rec["best_probe_hits_of_20"]):  # type: ignore
                    rec["best_probe_hits_of_20"] = int(scored_mem[0][0][0])
                    rec["closest_near_miss_code"] = scored_mem[0][1].strip()

                # 1. GPU Neural Candidates (`sweeping all K=8 ways` conditioned ONLY on `target_out`!)
                io_single = encode_io_probe_table(arity, get_probes_for_arity(arity), target_out, cup3_geom_table=cup3_tbl)
                io_t = torch.tensor(io_single, dtype=torch.float32, device=device).unsqueeze(0)
                pref_ids = [1] + tok.encode_raw(hdr_prefix)
                gpu_seqs = model.sample_pure_candidates(io_t, pref_ids, samples_per_way=12, max_new_tokens=135)
                neural_cands = [tok.decode(s) for s in gpu_seqs]

                # 2. Self-Refinement over Clover's OWN Top-10 near-misses + broader own pool (`0%` human code!)
                active_helpers = earned_helpers if cur_rung >= 2 else ()
                explore_cands = [
                    recombine_own_verified_c(
                        rng,
                        top_near_pool if (top_near_pool and i % 3 != 0) else own_verified_c_pool,
                        arity,
                        active_helpers,
                    )
                    for i in range(112)
                ]

                all_cands = neural_cands + explore_cands
                obs_batch = evaluate_pure_c_batch(all_cands, arity, helper_c_blob, f"{regime}_r{cur_rung}_w{wave}_{gid}")

                for idx_c, (c_txt, obs) in enumerate(zip(all_cands, obs_batch)):
                    if obs is None:
                        continue
                    is_from_neural = (idx_c < len(neural_cands))
                    sc_hits, _ = _score_closeness(obs, target_out)
                    if sc_hits > int(rec["best_probe_hits_of_20"]):  # type: ignore
                        rec["best_probe_hits_of_20"] = sc_hits
                        rec["closest_near_miss_code"] = c_txt.strip()

                    if obs == target_out:
                        fp = structural_fingerprint(c_txt)
                        if fp not in rec["way_fingerprints"]:  # type: ignore
                            if verify_500_unseen_exact(c_txt, goal, helper_c_blob, f"{regime}_{gid}_{idx_c}"):
                                rec["solved_500_unseen"] = True
                                if is_from_neural:
                                    rec["solved_by_neural_gpu"] = True
                                rec["way_fingerprints"].add(fp)  # type: ignore
                                if len(rec["distinct_pure_ways"]) < 6:  # type: ignore
                                    rec["distinct_pure_ways"].append({  # type: ignore
                                        "source": "neural_gpu_model" if is_from_neural else "self_babble_crossover",
                                        "wave": wave,
                                        "code": c_txt.strip(),
                                    })
                                if do_rung_selftune:
                                    _add_verified_experience(arity, obs, c_txt, copies=12)
                    else:
                        if do_rung_selftune:
                            _add_verified_experience(arity, obs, c_txt, copies=1)

            # Immediately promote newly solved scalar discoveries into Clover's Earned Self-Library for the very next wave!
            for goal in rung_goals:
                gid = str(goal["id"])
                rec = goal_outcomes[gid]
                if rec["solved_500_unseen"] and gid not in promoted_goal_ids and len(earned_helpers) < 10:
                    arity = str(goal["arity"])
                    if arity in ("s1", "s2"):
                        h_name = f"g{len(earned_helpers)}"
                        h_arity = 1 if arity == "s1" else 2
                        best_c = str(rec["distinct_pure_ways"][0]["code"])  # type: ignore
                        h_def = best_c.replace("int64_t f(", f"static inline int64_t {h_name}(", 1)
                        earned_helpers.append((h_name, h_arity))
                        earned_helper_c_defs.append(h_def)
                        promoted_goal_ids.add(gid)

            if do_rung_selftune:
                _train_gpu_steps(n_steps=200, lr=7.0e-4)

        rung_solved = sum(1 for g in rung_goals if goal_outcomes[str(g["id"])]["solved_500_unseen"])
        rung_neural = sum(1 for g in rung_goals if goal_outcomes[str(g["id"])]["solved_by_neural_gpu"])
        rung_traces.append({
            "rung": cur_rung,
            "solved_of_rung": f"{rung_solved}/{len(rung_goals)}",
            "neural_direct_hits": rung_neural,
            "experience_buffer_size": len(exp_io),
            "elapsed_sec": round(time.perf_counter() - t_r, 2),
        })

    # Clean non-JSON set objects & save pure C files
    clean_goals = {}
    tot_solved = 0
    tot_neural = 0
    tot_ways = 0
    for g in GOALS_LADDER:
        gid = str(g["id"])
        rec = goal_outcomes[gid]
        if rec["solved_500_unseen"]:
            tot_solved += 1
        if rec["solved_by_neural_gpu"]:
            tot_neural += 1
        ways_list = list(rec["distinct_pure_ways"])  # type: ignore
        tot_ways += len(ways_list)
        clean_goals[gid] = {
            "rung": rec["rung"],
            "solved_500_of_500_unseen": rec["solved_500_unseen"],
            "solved_directly_by_neural_gpu": rec["solved_by_neural_gpu"],
            "best_probe_hits_of_20": rec["best_probe_hits_of_20"],
            "distinct_ways_count": len(ways_list),
            "verbatim_pure_discoveries": ways_list,
            "closest_near_miss_code": "" if rec["solved_500_unseen"] else rec["closest_near_miss_code"],
        }

    save_pure_coder_npz(out_npz, model)
    summary = {
        "regime": regime,
        "used_human_code": False,
        "used_cup3_own_math_cubes": use_cup3_math_cubes,
        "rung_self_finetuning_enabled": do_rung_selftune,
        "phase0_babbled_unique_behaviors": p0_behaviors,
        "phase0_babbled_valid_programs": p0_programs,
        "phase0_final_ce": p0_final_ce,
        "phase0_sec": p0_sec,
        "goals_solved_500_unseen": f"{tot_solved}/{len(GOALS_LADDER)}",
        "goals_solved_count": tot_solved,
        "neural_gpu_direct_goal_solves": tot_neural,
        "total_distinct_pure_ways_discovered": tot_ways,
        "earned_self_helpers_count": len(earned_helpers),
        "rung_progression": rung_traces,
        "goals": clean_goals,
        "total_worker_sec": round(time.perf_counter() - t0, 2),
    }
    Path(out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    if len(sys.argv) >= 6 and sys.argv[1] == "--worker":
        run_gpu_cup_worker(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
        return

    t0 = time.perf_counter()
    workers = [
        ("0", "Cup2_Empty_SelfTune", 43001),
        ("1", "Cup2_Frozen_NoTune_Control", 43001),
        ("2", "Cup3_OwnMathCubes_SelfTune_A", 43002),
        ("3", "Cup3_OwnMathCubes_SelfTune_B", 43003),
    ]

    procs = []
    out_files = []
    for gid, reg, sd in workers:
        oj = str(RESULTS_DIR / f"c43_{reg}.json")
        on = str(RESULTS_DIR / f"clover_c43_{reg}.npz")
        for f in (oj, on):
            if os.path.exists(f):
                os.remove(f)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gid
        procs.append((gid, reg, subprocess.Popen([sys.executable, __file__, "--worker", reg, str(sd), oj, on], env=env)))
        out_files.append((reg, oj, on))

    for gid, reg, pr in procs:
        if pr.wait() != 0:
            raise RuntimeError(f"Cycle 43 GPU {gid} ({reg}) failed")

    merged_workers = {}
    for reg, oj, _ in out_files:
        merged_workers[reg] = json.loads(Path(oj).read_text(encoding="utf-8"))

    # Save best pure functions from Cup 2 & Cup 3 into `self_written_c_pure_c43/`
    for cup_key in ("Cup2_Empty_SelfTune", "Cup3_OwnMathCubes_SelfTune_A", "Cup3_OwnMathCubes_SelfTune_B"):
        w_data = merged_workers[cup_key]
        for gid, ginfo in w_data["goals"].items():
            for w_idx, w_entry in enumerate(ginfo["verbatim_pure_discoveries"]):
                (PURE_OUT_DIR / f"{cup_key}_{gid}_way{w_idx}.c").write_text(
                    "#include <stdint.h>\n\n" + w_entry["code"] + "\n",
                    encoding="utf-8",
                )

    report = {
        "cycle": 43,
        "title": "Pure Self-Taught C Discovery: Cup 2 (100% Empty) vs. Cup 3 (Empty + Own Cycles 20-21 Math Cubes)",
        "human_code_used_pct": 0.0,
        "cup1_human_repos_isolated": True,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "cups": merged_workers,
    }
    (RESULTS_DIR / "cycle43_pure_self_taught_cups_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print concise Golden-Rule comparison + sample verbatim pure functions invented!
    summary_out = {
        "total_elapsed_sec": report["total_elapsed_sec"],
        "human_code_used_pct": 0.0,
        "overview_by_gpu_cup": {},
    }
    for reg, wd in merged_workers.items():
        summary_out["overview_by_gpu_cup"][reg] = {
            "solved_500_unseen": wd["goals_solved_500_unseen"],
            "neural_gpu_direct_solves": wd["neural_gpu_direct_goal_solves"],
            "total_distinct_pure_ways": wd["total_distinct_pure_ways_discovered"],
            "phase0_unique_behaviors": wd["phase0_babbled_unique_behaviors"],
            "rung_progression": wd["rung_progression"],
        }
    print(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()
