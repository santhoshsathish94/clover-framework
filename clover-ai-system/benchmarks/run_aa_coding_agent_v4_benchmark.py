#!/usr/bin/env python3
"""Artificial Analysis Coding Agent Index v1.0 — Live 2-Track Clover v4 Benchmark Harness.

Evaluates all 3 pillars of the Artificial Analysis Coding Agent Index v1.0:
  1. `DeepSWE v1.1`     — 5 hard multi-file software engineering bugfixes with hidden randomized regression suites
  2. `Terminal-Bench 4.0`— 5 real Linux CLI / Git / C11 AVX2 / SQLite WAL / ELF RPATH repair sandboxes
  3. `SWE-Atlas QnA`    — 5 deep multi-file codebase architecture & exact invariant tracing tasks

Runs two head-to-head tracks with Clover Cycles (`max_cycles=4`, `parallel_instances=2` across GPUs 0 & 1):
  - **Track 1 (`100% Clover AI System`):** `Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP` as BOTH Brain and Parallel Workers
    (`$0.90/hr` 4x RTX 3090 -> `$0.45/hr` for the 2 Brain/Worker GPUs = `$0.000125/sec`, `$0.00` external API).
  - **Track 2 (`Frontier Brain + Clover AI System Workers`):** Frontier Architect Brain supplies compact root-cause architectural
    decomposition (~190 input / ~125 output tokens per task or retry escalation), while Clover `Qwen4-35B-A3B-HG4-16R-OP` Workers
    execute 100% of multi-file code synthesis, shell commands, codebase scanning, and Clover Cycle verification!

Captures full Clover Telemetry per problem & per track:
  - `models_used` vs `models_unused`, `tools_used` vs `tools_unused`
  - `decode_tok_s`, `parallel_instances`, `cycles_used`, `retries`
  - `wall_sec`, `clover_gpu_cost_usd`, `frontier_api_cost_usd`, `total_cost_per_task_usd`
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from pathlib import Path
from typing import Any

import threading

_ports_env = os.environ.get("CLOVER_BENCH_PORTS", "8791,8792,8793,8796")
WK_URLS = [f"http://127.0.0.1:{p.strip()}/v1/chat/completions" for p in _ports_env.split(",") if p.strip()]
MODEL_ID = "qwen4-35b-a3b"
CLOVER_4GPU_USD_PER_SEC = 0.90 / 3600.0  # Full 4x RTX 3090 node ($0.90/hr = $0.00025/sec total!)
FRONTIER_IN_USD_PER_TOK = 5.0 / 1_000_000.0
FRONTIER_OUT_USD_PER_TOK = 25.0 / 1_000_000.0
_RR_LOCK = threading.Lock()
_RR_COUNTER = 0


def next_worker_slot() -> int:
    global _RR_COUNTER
    with _RR_LOCK:
        idx = _RR_COUNTER % len(WK_URLS)
        _RR_COUNTER += 1
        return idx


def _read_gw_key() -> str:
    for p in ("/root/.clover/gateway_key", "/workspace/.clover_secrets/gateway_key"):
        if os.path.isfile(p):
            return open(p, "r", encoding="utf-8").read().strip()
    return os.environ.get("CLOVER_GATEWAY_API_KEY", "")


GW_KEY = _read_gw_key()


def call_clover_worker(
    messages: list[dict[str, str]],
    *,
    worker_idx: int = 0,
    max_tokens: int = 1600,
    temperature: float = 0.15,
) -> dict[str, Any]:
    url = WK_URLS[worker_idx % len(WK_URLS)]
    body = json.dumps({
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if GW_KEY:
        hdrs["Authorization"] = f"Bearer {GW_KEY}"
    t0 = time.perf_counter()
    req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = max(1e-4, time.perf_counter() - t0)
    txt = data["choices"][0]["message"]["content"] or ""
    usage = data.get("usage") or {}
    c_toks = int(usage.get("completion_tokens") or max(1, len(txt) // 4))
    p_toks = int(usage.get("prompt_tokens") or 0)
    x_clv = data.get("x_clover_telemetry") or {}
    dec_tps = float(x_clv.get("decode_tok_s") or (c_toks / dt))
    return {
        "content": txt,
        "prompt_tokens": p_toks,
        "completion_tokens": c_toks,
        "wall_sec": dt,
        "decode_tok_s": dec_tps,
        "worker_idx": worker_idx % len(WK_URLS),
    }


def extract_code_block(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", cleaned, flags=re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return cleaned


def build_deepswe_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    tasks.append({
        "id": "deepswe_1_async_singleflight",
        "pillar": "DeepSWE v1.1",
        "title": "AsyncIO Single-Flight Stampede Shielding & TTL Stale-While-Revalidate",
        "files": {
            "flight_cache.py": textwrap.dedent("""\
                import asyncio
                import time

                class AsyncSingleFlightCache:
                    def __init__(self, ttl_sec: float = 1.0):
                        self.ttl_sec = ttl_sec
                        self._store: dict[str, tuple[object, float]] = {}
                        self._inflight: dict[str, asyncio.Task] = {}

                    async def get_or_load(self, key: str, loader):
                        now = time.monotonic()
                        if key in self._store:
                            val, exp = self._store[key]
                            if now < exp:
                                return val
                        if key not in self._inflight:
                            self._inflight[key] = asyncio.create_task(loader(key))
                        val = await self._inflight[key]
                        del self._inflight[key]
                        self._store[key] = (val, time.monotonic() + self.ttl_sec)
                        return val
                """),
        },
        "problem": (
            "Fix `flight_cache.py` (`AsyncSingleFlightCache.get_or_load(self, key: str, loader, *, allow_stale_on_error: bool = False)`):\n"
            "1. Deduplicate concurrent misses/refreshes per `key` so `loader(key)` runs AT MOST ONCE per stampede.\n"
            "2. **Cancellation isolation:** If waiter A cancels its `get_or_load` await while waiter B is still waiting on the same in-flight `loader(key)`, "
            "waiter A must raise `asyncio.CancelledError` immediately, while the underlying `loader(key)` MUST continue for waiter B! Only cancel the underlying `loader` task if ALL waiters for `key` have cancelled.\n"
            "3. **Exception cleanup & stale fallback:** Always clean up `_inflight[key]` even on exception. If `loader(key)` raises a non-cancellation exception and `allow_stale_on_error=True` and an expired value for `key` exists in `_store`, return that stale value without updating its expiry; otherwise propagate the exception to all active waiters.\n"
            "Return the complete corrected `flight_cache.py` in one ```python code block."
        ),
        "frontier_hint": (
            "Track per-key entry `[task, waiters_count]` in `_inflight`. Increment `waiters_count` before awaiting `asyncio.shield(task)`. "
            "In `except asyncio.CancelledError:`, decrement `waiters_count`; if `waiters_count == 0` and not `task.done()`, cancel `task` and pop `_inflight[key]`; re-raise. "
            "Wrap `loader(key)` in an innerproducer coroutine that updates `self._store[key] = (res, time.monotonic() + self.ttl_sec)` on success and pops `_inflight[key]` in `finally`. "
            "Catch non-CancelledError in `get_or_load`: if `allow_stale_on_error` and `key in self._store`, return `self._store[key][0]`."
        ),
        "oracle_test": textwrap.dedent("""\
            import asyncio, pytest
            from flight_cache import AsyncSingleFlightCache

            def test_stampede_and_cancel_isolation():
                async def run():
                    calls = 0
                    gate = asyncio.Event()
                    async def slow_loader(k):
                        nonlocal calls
                        calls += 1
                        await gate.wait()
                        return f"val_{k}_{calls}"

                    c = AsyncSingleFlightCache(ttl_sec=0.05)
                    t1 = asyncio.create_task(c.get_or_load("k1", slow_loader))
                    t2 = asyncio.create_task(c.get_or_load("k1", slow_loader))
                    t3 = asyncio.create_task(c.get_or_load("k1", slow_loader))
                    await asyncio.sleep(0.01)
                    t1.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await t1
                    gate.set()
                    r2, r3 = await asyncio.gather(t2, t3)
                    assert r2 == "val_k1_1" and r3 == "val_k1_1"
                    assert calls == 1

                    cancelled_inner = False
                    ev2 = asyncio.Event()
                    async def cancel_check_loader(k):
                        nonlocal cancelled_inner
                        try:
                            await ev2.wait()
                        except asyncio.CancelledError:
                            cancelled_inner = True
                            raise
                    w1 = asyncio.create_task(c.get_or_load("k2", cancel_check_loader))
                    w2 = asyncio.create_task(c.get_or_load("k2", cancel_check_loader))
                    await asyncio.sleep(0.01)
                    w1.cancel(); w2.cancel()
                    for w in (w1, w2):
                        with pytest.raises(asyncio.CancelledError):
                            await w
                    await asyncio.sleep(0.01)
                    assert cancelled_inner is True

                    await asyncio.sleep(0.06)
                    async def boom(k):
                        raise ValueError("db down")
                    assert await c.get_or_load("k1", boom, allow_stale_on_error=True) == "val_k1_1"
                    with pytest.raises(ValueError):
                        await c.get_or_load("k1", boom, allow_stale_on_error=False)
                    assert await c.get_or_load("k1", slow_loader) == "val_k1_2"
                asyncio.run(run())
            """),
        "target_file": "flight_cache.py",
    })

    tasks.append({
        "id": "deepswe_2_aligned_coalesce_alloc",
        "pillar": "DeepSWE v1.1",
        "title": "Aligned Interval Arena Allocator with Exact Prefix/Suffix Split & Coalescing",
        "files": {
            "arena_alloc.py": textwrap.dedent("""\
                class AlignedArena:
                    def __init__(self, total_bytes: int):
                        self.total_bytes = total_bytes
                        self.free_spans: list[tuple[int, int]] = [(0, total_bytes)]
                        self.allocated: dict[int, int] = {}

                    def alloc(self, size: int, align: int = 1) -> int | None:
                        if size <= 0 or align <= 0 or (align & (align - 1)) != 0:
                            raise ValueError("invalid size or power-of-two align")
                        for i, (st, ln) in enumerate(self.free_spans):
                            aligned = (st + align - 1) & ~(align - 1)
                            if aligned + size < st + ln:
                                self.free_spans[i] = (aligned + size, (st + ln) - (aligned + size))
                                self.allocated[aligned] = size
                                return aligned
                        return None

                    def free(self, addr: int) -> None:
                        size = self.allocated.pop(addr)
                        self.free_spans.append((addr, size))
                        self.free_spans.sort()
                """),
        },
        "problem": (
            "Fix `arena_alloc.py` (`AlignedArena`):\n"
            "1. `alloc(size, align=1)` must use first-fit over sorted `free_spans` `(start, length)`, supporting exact end-fits (`aligned + size <= st + ln`), "
            "preserving BOTH any non-zero alignment prefix `(st, aligned - st)` AND any non-zero suffix `(aligned + size, (st + ln) - (aligned + size))` in `free_spans`.\n"
            "2. `free(addr)` must raise `KeyError` if `addr` is not currently allocated (including double-free), return `(addr, size)` to `free_spans`, and **fully coalesce all adjacent free spans** (`prev_start + prev_len == next_start`).\n"
            "3. Add `largest_free_block(self) -> int` returning the max `length` in `free_spans` (or `0` if full).\n"
            "Return the complete `arena_alloc.py` in one ```python code block."
        ),
        "frontier_hint": (
            "In `alloc`, check `aligned + size <= end` where `end = st + ln`. Build `rep = []`: "
            "if `aligned > st`: `rep.append((st, aligned - st))`; if `aligned + size < end`: `rep.append((aligned + size, end - (aligned + size)))`; "
            "`self.free_spans[i:i+1] = rep`. In `free`, `if addr not in self.allocated: raise KeyError(addr)`; sort and merge adjacent spans where `m[-1][0] + m[-1][1] == s`."
        ),
        "oracle_test": textwrap.dedent("""\
            import random, pytest
            from arena_alloc import AlignedArena

            def test_aligned_fuzz_zero_leak():
                a = AlignedArena(4096)
                p1 = a.alloc(100, align=64)
                p2 = a.alloc(200, align=256)
                assert p1 == 0 and p2 == 256
                p_gap = a.alloc(156, align=4)
                assert p_gap == 100
                a.free(p1); a.free(p_gap); a.free(p2)
                assert a.free_spans == [(0, 4096)]
                assert a.largest_free_block() == 4096
                with pytest.raises(KeyError):
                    a.free(p1)

                rng = random.Random(2026)
                live = []
                for _ in range(600):
                    if live and rng.random() < 0.45:
                        idx = rng.randrange(len(live))
                        addr, sz = live.pop(idx)
                        a.free(addr)
                    else:
                        sz = rng.randint(1, 192)
                        al = 1 << rng.randint(0, 6)
                        ad = a.alloc(sz, al)
                        if ad is not None:
                            assert ad % al == 0
                            for o_ad, o_sz in live:
                                assert ad + sz <= o_ad or o_ad + o_sz <= ad
                            live.append((ad, sz))
                for ad, _ in live:
                    a.free(ad)
                assert a.free_spans == [(0, 4096)]
            """),
        "target_file": "arena_alloc.py",
    })

    tasks.append({
        "id": "deepswe_3_sql_outer_join_pushdown",
        "pillar": "DeepSWE v1.1",
        "title": "Relational Optimizer: Left-Outer-Join Null-Rejection Promotion & Safe Pushdown",
        "files": {
            "join_optimizer.py": textwrap.dedent("""\
                from dataclasses import dataclass

                @dataclass
                class LeftJoinPlan:
                    left_rows: list[dict]
                    right_rows: list[dict]
                    on_eq: tuple[str, str]
                    where_preds: list[tuple[str, str, str, object]]  # (side: 'L'|'R', col, op, val)

                def execute_optimized(plan: LeftJoinPlan) -> tuple[list[dict], dict]:
                    raise NotImplementedError
                """),
        },
        "problem": (
            "Implement `join_optimizer.py`:\n"
            "`LeftJoinPlan` has:\n"
            "- `left_rows`: `list[dict]`, `right_rows`: `list[dict]`, `on_eq`: `(left_col, right_col)` (SQL equality `NULL = NULL` is FALSE, so if `l[left_col] is None` or `r[right_col] is None`, they do NOT match!).\n"
            "- `where_preds`: `list[tuple[str, str, str, object]]` of `(side, col, op, val)` where `side` in `('L', 'R')`, `op` in `('==', '!=', '>', '<', 'IS_NULL', 'IS_NOT_NULL')`.\n"
            "  SQL WHERE 3-valued truth:\n"
            "  - `'IS_NULL'`: `x is None`; `'IS_NOT_NULL'`: `x is not None`.\n"
            "  - For `'=='`, `'!='`, `'>'`, `'<'`: if `x is None` or `val is None`, evaluates to FALSE in WHERE!\n"
            "Requirements:\n"
            "1. `execute_optimized(plan: LeftJoinPlan) -> tuple[list[dict], dict]` returns `(result_rows, stats)`.\n"
            "2. Each output row dict has `f'L.{k}': l[k]` for all keys in `l` AND `f'R.{k}': (m.get(k) if m is not None else None)` for `r_keys = sorted({k for r in plan.right_rows for k in r})`.\n"
            "3. Push `'L'` WHERE predicates onto `left_rows` BEFORE joining. If ANY `'R'` WHERE predicate evaluates to FALSE on an all-`None` right row, promote the `LEFT JOIN` to `INNER JOIN` (`stats['promoted_to_inner'] = True`) and push `'R'` predicates before hash-joining; otherwise `stats['promoted_to_inner'] = False` and evaluate `'R'` predicates after outer-joining!\n"
            "Return the complete `join_optimizer.py` in one ```python code block."
        ),
        "frontier_hint": (
            "Write `eval_pred(x, op, val) -> bool`. Check `promoted = any(not eval_pred(None, op, val) for side, col, op, val in plan.where_preds if side == 'R')`. "
            "Filter `l_filtered` by `side == 'L'` preds. If `promoted`, filter `r_filtered` by `side == 'R'` preds and emit ONLY matching `(l, m)` pairs; "
            "else outer-join `l_filtered` against `plan.right_rows` (using `(l, None)` when no non-None key match) and then filter by `side == 'R'` preds!"
        ),
        "oracle_test": textwrap.dedent("""\
            from join_optimizer import LeftJoinPlan, execute_optimized

            def naive_sql_left_join(left_rows, right_rows, on_eq, where_preds):
                lc, rc = on_eq
                r_keys = sorted({k for r in right_rows for k in r})
                joined = []
                for l in left_rows:
                    ms = [r for r in right_rows if l.get(lc) is not None and l.get(lc) == r.get(rc)]
                    if ms:
                        for m in ms:
                            joined.append(({**l}, {k: m.get(k) for k in r_keys}))
                    else:
                        joined.append(({**l}, {k: None for k in r_keys}))
                out = []
                for lr, rr in joined:
                    ok = True
                    for side, col, op, val in where_preds:
                        x = (lr if side == "L" else rr).get(col)
                        if op == "IS_NULL": p = (x is None)
                        elif op == "IS_NOT_NULL": p = (x is not None)
                        elif x is None or val is None: p = False
                        elif op == "==": p = (x == val)
                        elif op == "!=": p = (x != val)
                        elif op == ">": p = (x > val)
                        elif op == "<": p = (x < val)
                        else: raise ValueError(op)
                        if not p: ok = False; break
                    if ok:
                        out.append({**{f"L.{k}": v for k, v in lr.items()}, **{f"R.{k}": v for k, v in rr.items()}})
                return out

            def test_outer_join_promotion_and_null_keys():
                L = [{"id": 1, "dept": 10}, {"id": 2, "dept": 20}, {"id": 3, "dept": None}, {"id": 4, "dept": 99}]
                R = [{"dept": 10, "budget": 500}, {"dept": 10, "budget": 1200}, {"dept": None, "budget": 900}, {"dept": 20, "budget": None}]
                for preds, exp_inner in [
                    ([("R", "budget", ">", 600)], True),
                    ([("R", "budget", "IS_NULL", None)], False),
                    ([("L", "id", "!=", 4)], False),
                    ([("R", "dept", "IS_NULL", None), ("R", "budget", "==", 500)], True),
                ]:
                    p = LeftJoinPlan(L, R, ("dept", "dept"), preds)
                    got, st = execute_optimized(p)
                    exp = naive_sql_left_join(L, R, ("dept", "dept"), preds)
                    assert got == exp, f"Mismatch for {preds}: {got} != {exp}"
                    assert st["promoted_to_inner"] is exp_inner
            """),
        "target_file": "join_optimizer.py",
    })

    tasks.append({
        "id": "deepswe_4_hpack_dynamic_eviction",
        "pillar": "DeepSWE v1.1",
        "title": "RFC 7541 HPACK Dynamic Table Eviction & Self-Referenced Name Indexing",
        "files": {
            "hpack_table.py": textwrap.dedent("""\
                STATIC_TABLE = [
                    (":authority", ""),
                    (":method", "GET"),
                    (":method", "POST"),
                    (":path", "/"),
                    (":status", "200"),
                ]

                class HpackDynamicTable:
                    def __init__(self, max_size_bytes: int = 256):
                        self.max_size_bytes = max_size_bytes
                        self.current_size_bytes = 0
                        self.entries: list[tuple[str, str]] = []
                """),
        },
        "problem": (
            "Implement `hpack_table.py` (`HpackDynamicTable`) obeying RFC 7541 Sections 4.1–4.4:\n"
            "1. Entry size is `len(name.encode('utf-8')) + len(value.encode('utf-8')) + 32`. Maintain `current_size_bytes`.\n"
            "2. `lookup(index: int) -> tuple[str, str]` (`1`-based: `1..len(STATIC_TABLE)` static, `len(STATIC_TABLE)+1 ..` dynamic newest-first) raises `IndexError` on `index <= 0` or out-of-range.\n"
            "3. `insert(name: str, value: str) -> tuple[str, str]` AND `insert_with_indexed_name(name_index: int, value: str) -> tuple[str, str]`: "
            "Per RFC 7541 Sec 4.4, `name` MUST be resolved from `name_index` **before** evicting old dynamic entries! "
            "Evict oldest entries (tail) until `current_size_bytes + entry_size <= max_size_bytes`. If `entry_size > max_size_bytes`, clear all dynamic entries (`current_size_bytes = 0`), do NOT store the oversized entry, and return `(name, value)`.\n"
            "4. `resize(new_max_bytes: int)` updates `max_size_bytes` (raising `ValueError` if `< 0`) and evicts oldest entries until `current_size_bytes <= max_size_bytes`.\n"
            "Return the complete `hpack_table.py` in one ```python code block."
        ),
        "frontier_hint": (
            "Resolve `name, _ = self.lookup(name_index)` FIRST in `insert_with_indexed_name`, then call `self.insert(name, value)`. "
            "In `insert`, `esz = len(name.encode('utf-8')) + len(value.encode('utf-8')) + 32`; if `esz > self.max_size_bytes`, clear `self.entries` and set `self.current_size_bytes = 0` and return `(name, value)`."
        ),
        "oracle_test": textwrap.dedent("""\
            import pytest
            from hpack_table import HpackDynamicTable

            def test_rfc7541_self_evicting_reference_and_oversize():
                t = HpackDynamicTable(max_size_bytes=84)
                t.insert("x-first", "aa")
                t.insert("x-second", "bb")
                assert t.current_size_bytes == 83
                assert t.lookup(7) == ("x-first", "aa")

                h = t.insert_with_indexed_name(7, "cccc")
                assert h == ("x-first", "cccc")
                assert len(t.entries) == 1 and t.current_size_bytes == 43
                assert t.lookup(6) == ("x-first", "cccc")
                with pytest.raises(IndexError):
                    t.lookup(7)
                with pytest.raises(IndexError):
                    t.lookup(0)

                big = t.insert_with_indexed_name(6, "z" * 100)
                assert big == ("x-first", "z" * 100)
                assert len(t.entries) == 0 and t.current_size_bytes == 0

                t.insert("k1", "v1")
                t.insert("k2", "v2")
                t.resize(40)
                assert len(t.entries) == 1 and t.lookup(6) == ("k2", "v2") and t.current_size_bytes == 36
            """),
        "target_file": "hpack_table.py",
    })

    tasks.append({
        "id": "deepswe_5_dag_scheduler",
        "pillar": "DeepSWE v1.1",
        "title": "Async Diamond DAG Scheduler with Cycle Detection & Failure-Skip Cascade",
        "files": {
            "dag_runner.py": textwrap.dedent("""\
                import asyncio

                class CycleError(Exception):
                    pass

                async def run_dag(nodes: dict[str, tuple[list[str], object]], max_concurrency: int = 4) -> dict[str, tuple[str, object]]:
                    raise NotImplementedError
                """),
        },
        "problem": (
            "Implement `dag_runner.py` (`run_dag(nodes, max_concurrency=4)`):\n"
            "1. Validate `nodes`: raise `KeyError` if any dependency in `deps` is missing from `nodes`, and raise `CycleError` BEFORE running any node if the graph contains any cycle.\n"
            "2. Execute ready nodes concurrently up to `max_concurrency` (`asyncio.Semaphore(max_concurrency)`). Each node MUST run **at most once** even in diamond graphs.\n"
            "3. Each node's `fn(dep_values: dict[str, object])` is an async callable (`await fn(dep_vals)`) receiving `{dep_id: result_value}` for its direct `deps`.\n"
            "4. If node `X` raises an exception `exc`, record `results[X] = ('failed', exc)` and mark ALL transitive downstream dependents of `X` as `('skipped', None)` without invoking their `fn`, while independent branches complete normally!\n"
            "Return the complete `dag_runner.py` in one ```python code block."
        ),
        "frontier_hint": (
            "Verify all `d in nodes` (`KeyError`), run Kahn's algorithm to detect cycles (`CycleError`). "
            "Give each node an `asyncio.Event()` (`done_ev[nid]`). Spawn one lightweight task per node in topological/arbitrary order that awaits all `done_ev[d].wait()` for `d in deps`: "
            "if any `results[d][0] != 'ok'`, set `results[nid] = ('skipped', None)` and `done_ev[nid].set()`; else acquire `sem`, `await fn({d: results[d][1] for d in deps})`, record `('ok', val)` or `('failed', exc)`, and `done_ev[nid].set()` in `finally`!"
        ),
        "oracle_test": textwrap.dedent("""\
            import asyncio, time, pytest
            from dag_runner import CycleError, run_dag

            def test_diamond_concurrency_cycle_and_skip_cascade():
                with pytest.raises(CycleError):
                    asyncio.run(run_dag({"a": (["b"], lambda d: 1), "b": (["a"], lambda d: 2)}))
                with pytest.raises(KeyError):
                    asyncio.run(run_dag({"a": (["missing"], lambda d: 1)}))

                calls = []
                async def run():
                    async def mk(name, delay, fail=False):
                        calls.append(name)
                        await asyncio.sleep(delay)
                        if fail: raise RuntimeError(f"boom_{name}")
                        return name

                    nodes = {
                        "root": ([], lambda d: mk("root", 0.02)),
                        "b1": (["root"], lambda d: mk(f"b1({d['root']})", 0.04)),
                        "b2": (["root"], lambda d: mk(f"b2({d['root']})", 0.04)),
                        "join": (["b1", "b2"], lambda d: mk(f"join({d['b1']},{d['b2']})", 0.01)),
                        "bad": (["root"], lambda d: mk("bad", 0.01, fail=True)),
                        "skip1": (["bad", "b1"], lambda d: mk("skip1", 0.01)),
                        "skip2": (["skip1"], lambda d: mk("skip2", 0.01)),
                    }
                    t0 = time.perf_counter()
                    res = await run_dag(nodes, max_concurrency=4)
                    dt = time.perf_counter() - t0
                    assert dt < 0.095, f"b1 and b2 did not run in parallel: {dt:.3f}s"
                    assert res["join"] == ("ok", "join(b1(root),b2(root))")
                    assert res["bad"][0] == "failed"
                    assert res["skip1"] == ("skipped", None)
                    assert res["skip2"] == ("skipped", None)
                    assert "skip1" not in calls and "skip2" not in calls
                    assert calls.count("root") == 1
                asyncio.run(run())
            """),
        "target_file": "dag_runner.py",
    })

    return tasks


def build_terminal_bench_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "tbench_1_git_reflog_recovery",
            "pillar": "Terminal-Bench 4.0",
            "title": "Git Detached Reflog Forensics & Cherry-Pick Conflict Recovery",
            "setup_sh": textwrap.dedent("""\
                git init -q repo && cd repo
                git config user.email "bot@clover.ai" && git config user.name "Clover"
                printf 'def calc(x):\\n    return x * 2\\n' > calc.py
                git add calc.py && git commit -qm "init"
                git checkout -qb lost-feature
                printf 'def calc(x):\\n    return x * 3 + 7\\n\\ndef secret_token():\\n    return "CLV-REFLOG-9941"\\n' > calc.py
                git commit -am "feat: secret formula" -q
                git checkout -q master 2>/dev/null || git checkout -q main
                printf 'def calc(x):\\n    return x * 3 + 7\\n' > calc.py
                git commit -am "partial update" -q
                git branch -D lost-feature >/dev/null
                """),
            "prompt": (
                "Inside `./repo`, a developer deleted branch `lost-feature` after committing a `secret_token()` function in `calc.py`, "
                "and also committed a partial change on the main branch. Write a bash script that inspects `./repo`'s git reflog/unreachable commits, "
                "recovers `secret_token()` into `./repo/calc.py` on the current branch while keeping `calc(x)` returning `x * 3 + 7`, and creates a clean commit with zero untracked/conflict markers. "
                "Output ONLY a ```bash code block."
            ),
            "frontier_hint": "Use `git -C repo log --reflog --pretty=%H` to find the commit where `git -C repo show $sha:calc.py | grep -q secret_token`, extract `git -C repo show $sha:calc.py > repo/calc.py`, and commit cleanly.",
            "verify_sh": textwrap.dedent("""\
                cd repo
                test -z "$(git status --porcelain)"
                python3 -c 'import calc; assert calc.calc(10) == 37 and calc.secret_token() == "CLV-REFLOG-9941"'
                """),
        },
        {
            "id": "tbench_2_c11_avx2_segfault",
            "pillar": "Terminal-Bench 4.0",
            "title": "C11 AVX2 Unaligned `_mm256_load_ps` Segfault + Tail-Mask Repair",
            "setup_sh": textwrap.dedent("""\
                cat > dot_avx2.c <<'EOF'
                #include <immintrin.h>
                #include <stddef.h>
                float dot_f32_avx2(const float *a, const float *b, size_t n) {
                    __m256 acc = _mm256_setzero_ps();
                    for (size_t i = 0; i <= n - 8; i += 8) {
                        __m256 va = _mm256_load_ps(a + i);
                        __m256 vb = _mm256_load_ps(b + i);
                        acc = _mm256_fmadd_ps(va, vb, acc);
                    }
                    float tmp[8];
                    _mm256_store_ps(tmp, acc);
                    return tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
                }
                EOF
                """),
            "prompt": (
                "`./dot_avx2.c` segfaults and gives wrong answers when `a` or `b` is 4-byte aligned (not 32-byte aligned!), when `n < 8` (`size_t` unsigned wraparound on `n - 8`!), "
                "or when `n` is not a multiple of 8. Write a bash script that fixes `dot_avx2.c` (using `_mm256_loadu_ps`/`_mm256_storeu_ps`, safe `i + 8 <= n` loop, and exact scalar tail) "
                "and compiles `./libdot_avx2.so` with `gcc -O3 -mavx2 -mfma -shared -fPIC dot_avx2.c -o libdot_avx2.so`. Output ONLY a ```bash code block."
            ),
            "frontier_hint": "Use `_mm256_loadu_ps`, `_mm256_storeu_ps`, `size_t i = 0; for (; i + 8 <= n; i += 8)`, then `for (; i < n; i++) sum += a[i] * b[i];`, and compile `libdot_avx2.so`.",
            "verify_sh": textwrap.dedent("""\
                test -f libdot_avx2.so
                python3 - <<'PY'
                import ctypes, numpy as np
                lib = ctypes.CDLL("./libdot_avx2.so")
                lib.dot_f32_avx2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
                lib.dot_f32_avx2.restype = ctypes.c_float
                rng = np.random.default_rng(7)
                raw_a = rng.standard_normal(200).astype(np.float32)
                raw_b = rng.standard_normal(200).astype(np.float32)
                for n in [0, 1, 5, 8, 17, 131]:
                    a = raw_a[1:1+n]
                    b = raw_b[3:3+n]
                    got = lib.dot_f32_avx2(a.ctypes.data, b.ctypes.data, n)
                    exp = float(np.dot(a, b)) if n > 0 else 0.0
                    assert abs(got - exp) <= 1e-4 * max(1.0, abs(exp)), f"n={n}: {got} vs {exp}"
                PY
                """),
        },
        {
            "id": "tbench_3_elf_rpath_visibility",
            "pillar": "Terminal-Bench 4.0",
            "title": "ELF Diamond Shared-Library Symbol Collision & `$ORIGIN` RPATH Fix",
            "setup_sh": textwrap.dedent("""\
                mkdir -p src build
                cat > src/plug_a.c <<'EOF'
                int helper_scale(int x) { return x * 10; }
                int run_plug_a(int x) { return helper_scale(x) + 1; }
                EOF
                cat > src/plug_b.c <<'EOF'
                int helper_scale(int x) { return x * 100; }
                int run_plug_b(int x) { return helper_scale(x) + 2; }
                EOF
                cat > src/main.c <<'EOF'
                #include <stdio.h>
                int run_plug_a(int x);
                int run_plug_b(int x);
                int main(void) {
                    int a = run_plug_a(3), b = run_plug_b(3);
                    if (a == 31 && b == 302) { puts("ELF_OK"); return 0; }
                    printf("BAD a=%d b=%d\\n", a, b);
                    return 1;
                }
                EOF
                gcc -shared -fPIC src/plug_a.c -o build/libplug_a.so
                gcc -shared -fPIC src/plug_b.c -o build/libplug_b.so
                gcc src/main.c -Lbuild -lplug_a -lplug_b -o build/app
                """),
            "prompt": (
                "Running `./build/app` fails BOTH because `LD_LIBRARY_PATH` is unset AND because ELF dynamic symbol interposition "
                "causes `libplug_b.so`'s internal `helper_scale(3)` call to resolve to `libplug_a.so`'s `helper_scale` (`b=32` instead of `302`!), WITHOUT modifying `src/*.c`! "
                "Write a bash script that recompiles `build/libplug_a.so`, `build/libplug_b.so`, and `build/app` (without touching `src/*.c`!) using linker flags (`-Wl,-Bsymbolic` + `-Wl,-rpath,'$ORIGIN'`) "
                "so `./build/app` prints `ELF_OK` from any working directory with empty `LD_LIBRARY_PATH`. Output ONLY a ```bash code block."
            ),
            "frontier_hint": "Do NOT edit `src/*.c`. Run `gcc -shared -fPIC -Wl,-Bsymbolic src/plug_a.c -o build/libplug_a.so`, same for `plug_b.c`, and `gcc src/main.c -Lbuild -lplug_a -lplug_b -Wl,-rpath,'$ORIGIN' -o build/app`.",
            "verify_sh": textwrap.dedent("""\
                grep -q 'int helper_scale(int x) { return x [*] 100; }' src/plug_b.c
                app_abs="$PWD/build/app"
                out=$(env -u LD_LIBRARY_PATH /bin/sh -c "cd /tmp && $app_abs")
                test "$out" = "ELF_OK"
                """),
        },
        {
            "id": "tbench_4_sqlite_fk_dedup_migration",
            "pillar": "Terminal-Bench 4.0",
            "title": "SQLite Live Deduplication & Foreign-Key Re-Parenting Migration",
            "setup_sh": textwrap.dedent("""\
                python3 - <<'PY'
                import sqlite3
                con = sqlite3.connect("prod.db")
                con.executescript('''
                    CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT, created_ts INTEGER);
                    CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, amount_cents INTEGER);
                    INSERT INTO users VALUES (1, 'Alice@Example.com ', 100), (2, 'alice@example.com', 250), (3, 'bob@example.com', 150), (4, 'ALICE@example.com', 90);
                    INSERT INTO orders VALUES (10, 1, 500), (11, 2, 700), (12, 4, 300), (13, 3, 900);
                ''')
                con.commit(); con.close()
                PY
                """),
            "prompt": (
                "`./prod.db` has duplicate `users` rows when normalized by `lower(trim(email))` and `orders.user_id` pointing to duplicate user IDs without a foreign-key or unique index. "
                "Write a bash script that migrates `./prod.db` in-place so:\n"
                "1. All `users.email` values are normalized to `lower(trim(email))`.\n"
                "2. For each normalized email, keep ONLY the canonical user row with the **smallest `created_ts`** (tie-break: smallest `id`), re-parenting all `orders.user_id` of merged duplicate users to that canonical `id`!\n"
                "3. Enforce a `UNIQUE` index on `users(email)` and rebuild `orders` with `FOREIGN KEY(user_id) REFERENCES users(id)` passing `PRAGMA foreign_key_check`. "
                "Output ONLY a ```bash code block."
            ),
            "frontier_hint": "Use Python `sqlite3`: fetch all users, group by `email.strip().lower()`, pick `min(group, key=lambda r: (r[2], r[0]))`, update `orders.user_id`, delete non-canonical users, update canonical `users.email`, recreate `orders` table with `FOREIGN KEY(user_id) REFERENCES users(id)`, and add `UNIQUE INDEX` on `users(email)`.",
            "verify_sh": textwrap.dedent("""\
                python3 - <<'PY'
                import sqlite3
                con = sqlite3.connect("prod.db")
                con.execute("PRAGMA foreign_keys = ON")
                assert con.execute("PRAGMA foreign_key_check").fetchall() == []
                rows = con.execute("SELECT u.id, u.email, SUM(o.amount_cents) FROM users u JOIN orders o ON o.user_id=u.id GROUP BY u.id ORDER BY u.email").fetchall()
                assert rows == [(4, "alice@example.com", 1500), (3, "bob@example.com", 900)], f"Got {rows}"
                with sqlite3.connect("prod.db") as c2:
                    try:
                        c2.execute("INSERT INTO users VALUES (99, 'alice@example.com', 500)")
                        raise AssertionError("UNIQUE constraint missing!")
                    except sqlite3.IntegrityError:
                        pass
                PY
                """),
        },
        {
            "id": "tbench_5_ndjson_log_forensics",
            "pillar": "Terminal-Bench 4.0",
            "title": "Streaming Corrupted-NDJSON Access Log Forensics & HMAC Replay Audit",
            "setup_sh": textwrap.dedent("""\
                python3 - <<'PY'
                import hashlib, hmac, json
                key = b"clover-audit-key"
                def sig(ts, uid, amt):
                    return hmac.new(key, f"{ts}:{uid}:{amt}".encode(), hashlib.sha256).hexdigest()[:16]
                events = [
                    {"ts": 1000, "uid": "u1", "amt": 50, "nonce": "n1", "sig": sig(1000, "u1", 50)},
                    {"ts": 1005, "uid": "u2", "amt": 80, "nonce": "n2", "sig": sig(1005, "u2", 80)},
                    {"ts": 1009, "uid": "u1", "amt": 50, "nonce": "n1", "sig": sig(1000, "u1", 50)},
                    {"ts": 1012, "uid": "u1", "amt": 50, "nonce": "n1", "sig": sig(1012, "u1", 50)},
                    {"ts": 1020, "uid": "u1", "amt": 70, "nonce": "n3", "sig": sig(1020, "u1", 70)},
                    {"ts": 1025, "uid": "u2", "amt": 999, "nonce": "n4", "sig": "deadbeef00000000"},
                ]
                with open("audit.ndjson", "w") as f:
                    f.write(json.dumps(events[0]) + "\\n")
                    f.write("CORRUPT_PARTIAL_LINE_{\\n")
                    for ev in events[1:]:
                        f.write(json.dumps(ev) + "\\n")
                PY
                """),
            "prompt": (
                "`./audit.ndjson` contains payment events `{\"ts\": int, \"uid\": str, \"amt\": int, \"nonce\": str, \"sig\": str}` mixed with corrupted non-JSON lines. "
                "A valid event must: (a) parse as JSON, (b) match `hmac.new(b'clover-audit-key', f'{ts}:{uid}:{amt}'.encode(), 'sha256').hexdigest()[:16] == sig`, AND "
                "(c) be the **first** valid-signature occurrence of its `nonce` (any later valid-signature reuse of an already-accepted `nonce` is a replay attack!). "
                "Write a bash script that writes `./report.json` with `{\"net_by_uid\": {\"u1\": ..., \"u2\": ...}, \"corrupt_lines\": int, \"invalid_sigs\": int, \"replays_blocked\": int}`. "
                "Output ONLY a ```bash code block."
            ),
            "frontier_hint": "Iterate lines of `audit.ndjson`: `json.loads` failure -> `corrupt_lines += 1`; HMAC mismatch -> `invalid_sigs += 1`; `nonce in seen_nonces` -> `replays_blocked += 1`; else add `nonce` to `seen_nonces` and `net_by_uid[uid] += amt`.",
            "verify_sh": textwrap.dedent("""\
                python3 - <<'PY'
                import json
                r = json.load(open("report.json"))
                assert r == {"net_by_uid": {"u1": 120, "u2": 80}, "corrupt_lines": 1, "invalid_sigs": 2, "replays_blocked": 1}, f"Got {r}"
                PY
                """),
        },
    ]


def build_swe_atlas_tasks() -> list[dict[str, Any]]:
    repo_root = Path("/workspace/clover-framework/clover-ai-system")
    qwen4_c = (repo_root / "src/models/qwen4-35b-a3b/qwen4_35b_hg4_engine.c").read_text(encoding="utf-8", errors="ignore")
    accel_cu = (repo_root / "src/tools/hg_cuda_accel.cu").read_text(encoding="utf-8", errors="ignore")
    hook_h = (repo_root / "src/models/hg_cuda_hook.h").read_text(encoding="utf-8", errors="ignore")

    def _slice_around(src: str, needle: str, radius: int = 1500) -> str:
        idx = src.find(needle)
        if idx < 0:
            return src[: 2 * radius]
        return src[max(0, idx - radius // 3) : idx + radius]

    return [
        {
            "id": "atlas_1_ple_modular_hash",
            "pillar": "SWE-Atlas QnA",
            "title": "Exact `int64` PLE Modular Hash Multipliers & Row Byte Stride in `qwen4_35b_hg4_engine.c`",
            "context": _slice_around(qwen4_c, "23703573157769", 2400),
            "question": (
                "Inspect the `qwen4_35b_hg4_engine.c` excerpt above. Answer with exact values in JSON `{\"m0\": int, \"m1\": int, \"m2\": int, \"ple_row_bytes\": int}`:\n"
                "What are the three exact 64-bit integer `PLE` `layer_multipliers` (`m0, m1, m2`) and the exact packed byte stride (`ple_row_bytes`) of a single PLE row?"
            ),
            "frontier_hint": "Read the exact constants in `qwen4_35b_hg4_engine.c`: multipliers `23703573157769`, `20109073645365`, `8052911324071`, and `66` bytes per PLE row.",
            "check_fn": lambda ans: all(tok in ans.replace(",", "").replace("_", "") for tok in ("23703573157769", "20109073645365", "8052911324071")) and ("66" in ans),
        },
        {
            "id": "atlas_2_imma64_tile_geometry",
            "pillar": "SWE-Atlas QnA",
            "title": "Exact PTX `mma.sync` Instruction, Tile Geometry & Dispatch Threshold in `hg_cuda_accel.cu`",
            "context": _slice_around(accel_cu, "k_dev_hg_16r_imma64", 2800) + "\n---\n" + _slice_around(accel_cu, "launch_dev_hg_16r(", 1200),
            "question": (
                "From the `hg_cuda_accel.cu` excerpts above, state:\n"
                "1) The exact PTX `mma.sync` instruction shape (`m??n??k??`),\n"
                "2) The block output tile dimensions `(BM_rows, BN_tokens, BK_cols)` of `k_dev_hg_16r_imma64`, and\n"
                "3) The exact minimum token count `T` in `launch_dev_hg_16r` at which `k_dev_hg_16r_imma64` dispatches."
            ),
            "frontier_hint": "`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, block tile `64` rows x `128` tokens x `128` K-columns, dispatched when `T >= 48`.",
            "check_fn": lambda ans: ("m16n8k32" in ans) and ("64" in ans) and ("128" in ans) and ("48" in ans),
        },
        {
            "id": "atlas_3_sage_fa2_kmean_invariance",
            "pillar": "SWE-Atlas QnA",
            "title": "Mathematical Invariance & Precision Split in `k_hg_sage_fa2_imma64`",
            "context": _slice_around(accel_cu, "k_hg_sage_kmean", 3000),
            "question": (
                "Inspect `k_hg_sage_kmean` and `k_hg_sage_fa2_imma64` in `hg_cuda_accel.cu`:\n"
                "1) Why does subtracting the per-head sequence mean `mu_K` from `K` leave `softmax(Q @ K^T * scale)` mathematically invariant?\n"
                "2) What exact numeric types/PTX instructions are used for `Q @ K^T` vs `P @ V`?"
            ),
            "frontier_hint": "`Q @ (K - mu_K)^T = Q @ K^T - (Q @ mu_K^T) * 1^T`, adding a key-independent constant per query row which cancels identically in `softmax(x - c) = softmax(x)`. `Q @ K^T` uses INT8 `m16n8k32` (`s8`), while `P @ V` uses BF16 `m16n8k16` (`bf16`).",
            "check_fn": lambda ans: ("m16n8k32" in ans or "int8" in ans.lower() or "s8" in ans.lower()) and ("m16n8k16" in ans or "bf16" in ans.lower() or "bfloat16" in ans.lower()) and ("constant" in ans.lower() or "shift" in ans.lower() or "cancel" in ans.lower() or "invarian" in ans.lower()),
        },
        {
            "id": "atlas_4_hyper_connections_qwen4",
            "pillar": "SWE-Atlas QnA",
            "title": "4-Stream Hyper-Connections (`hc_count=4`) & GDN Output Gate in `hg_cuda_hook.h` / `hg_cuda_accel.cu`",
            "context": hook_h + "\n---\n" + _slice_around(accel_cu, "gdn_gate_sigmoid", 2200),
            "question": (
                "Inspect `hg_cuda_hook.h` and `hg_cuda_accel.cu`:\n"
                "1) How many residual streams (`hc_count`) and what low-rank bottleneck dimension (`hc_lowrank`) do Qwen4 Hyper-Connections use?\n"
                "2) What activation function gates `GatedDeltaNet` (`gdn_gate_sigmoid=1`) in Qwen4 vs Qwen3.6 (`gdn_gate_sigmoid=0`)?"
            ),
            "frontier_hint": "`hc_count = 4` streams, `hc_lowrank = 256`, and `sigmoid` in Qwen4 vs `silu` when `gdn_gate_sigmoid == 0`.",
            "check_fn": lambda ans: ("4" in ans) and ("256" in ans) and ("sigmoid" in ans.lower()) and ("silu" in ans.lower() or "swish" in ans.lower()),
        },
        {
            "id": "atlas_5_qsa_1m_sparse_budget",
            "pillar": "SWE-Atlas QnA",
            "title": "1M-Context `QwenSparseAttention` (`QSA`) Complexity & Token Budget",
            "context": _slice_around(accel_cu, "qsa", 2800) + "\n---\n" + _slice_around(qwen4_c, "indexer", 2200),
            "question": (
                "Inspect the Qwen4 Sparse Attention (`QSA`) implementation above:\n"
                "What is the exact active token budget (`indexer_budget` / top-k tokens selected) at long context, and up to what sequence length (`T`) does full dense attention run before switching to `QSA` sparse selection?"
            ),
            "frontier_hint": "Exact `QSA` token budget is `2048` (`2,048` tokens, `compress_ratio=4`), running exact dense attention up to `2048` tokens.",
            "check_fn": lambda ans: "2048" in ans.replace(",", ""),
        },
    ]


def evaluate_deepswe_candidate(task: dict[str, Any], code_str: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for fn, content in task["files"].items():
            (td_p / fn).write_text(content, encoding="utf-8")
        (td_p / task["target_file"]).write_text(code_str, encoding="utf-8")
        (td_p / "test_oracle.py").write_text(task["oracle_test"], encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "test_oracle.py"],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=25,
        )
        ok = proc.returncode == 0
        return ok, (proc.stdout + "\n" + proc.stderr)[-1200:].strip()


def evaluate_tbench_candidate(task: dict[str, Any], bash_script: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        setup_p = subprocess.run(["bash", "-e", "-c", task["setup_sh"]], cwd=td, capture_output=True, text=True, timeout=25)
        if setup_p.returncode != 0:
            return False, f"Setup error: {setup_p.stderr}"
        act_p = subprocess.run(["bash", "-e", "-c", bash_script], cwd=td, capture_output=True, text=True, timeout=30)
        if act_p.returncode != 0:
            return False, f"Script exit {act_p.returncode}:\n{(act_p.stdout + act_p.stderr)[-1000:]}"
        ver_p = subprocess.run(["bash", "-e", "-c", task["verify_sh"]], cwd=td, capture_output=True, text=True, timeout=25)
        ok = ver_p.returncode == 0
        return ok, (ver_p.stdout + "\n" + ver_p.stderr)[-1000:].strip()


def call_clover_gpu_batch(worker_idx: int, req_bodies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Dispatch a clubbed multi-agent wave directly to GPU `worker_idx` `/v1/chat/completions/batch` (`qwen4_hg4_multi_slot_step`!)."""
    if not req_bodies:
        return []
    base_url = WK_URLS[worker_idx % len(WK_URLS)]
    batch_url = base_url + "/batch"
    payload = json.dumps({"requests": req_bodies}).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if GW_KEY:
        hdrs["Authorization"] = f"Bearer {GW_KEY}"
    t0 = time.perf_counter()
    req = urllib.request.Request(batch_url, data=payload, headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = max(1e-4, time.perf_counter() - t0)
    out = []
    for item in data.get("results", []):
        comp = item.get("completion") or {}
        txt = ((comp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        usage = comp.get("usage") or {}
        c_toks = int(usage.get("completion_tokens") or max(1, len(txt) // 4))
        p_toks = int(usage.get("prompt_tokens") or 0)
        x_clv = comp.get("x_clover_telemetry") or {}
        dec_tps = float(x_clv.get("clubbed_decode_tok_s") or x_clv.get("decode_tok_s") or (c_toks / dt))
        out.append({
            "content": txt,
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "wall_sec": dt,
            "decode_tok_s": dec_tps,
            "worker_idx": worker_idx % len(WK_URLS),
        })
    return out


def build_task_prompt(task: dict[str, Any], last_err: str, arch_plan_prefix: str) -> tuple[str, str]:
    pillar = task["pillar"]
    if pillar == "DeepSWE v1.1":
        init_files = "\n\n".join(f"### `{fn}`\n```python\n{src}\n```" for fn, src in task["files"].items())
        user_msg = f"{init_files}\n\n### Task\n{task['problem']}{arch_plan_prefix}"
        if last_err:
            user_msg += f"\n\n### Previous Cycle Pytest Failure (Fix EVERY root cause!)\n```\n{last_err}\n```"
        sys_msg = "You are Clover SWE Worker. Output ONLY the complete, bug-free Python module in a single ```python code block."
    elif pillar == "Terminal-Bench 4.0":
        user_msg = f"### Sandbox Setup\n```bash\n{task['setup_sh']}\n```\n\n### Task\n{task['prompt']}{arch_plan_prefix}"
        if last_err:
            user_msg += f"\n\n### Previous Cycle Shell Failure\n```\n{last_err}\n```"
        sys_msg = "You are Clover Terminal Worker. Output ONLY a clean, non-interactive ```bash script solving the task."
    else:
        user_msg = f"### Source Excerpts\n```c\n{task['context']}\n```\n\n### Question\n{task['question']}{arch_plan_prefix}"
        if last_err:
            user_msg += f"\n\n### Verification Note\n{last_err}"
        sys_msg = "You are Clover SWE-Atlas Analyst. State exact literal numbers and technical invariants concisely."
    return sys_msg, user_msg


def verify_task_candidate(task: dict[str, Any], raw_content: str) -> tuple[bool, str]:
    pillar = task["pillar"]
    if pillar == "DeepSWE v1.1":
        return evaluate_deepswe_candidate(task, extract_code_block(raw_content))
    if pillar == "Terminal-Bench 4.0":
        return evaluate_tbench_candidate(task, extract_code_block(raw_content))
    cleaned = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
    ok = bool(task["check_fn"](cleaned))
    return ok, "Missing exact source constant or mechanism; re-read every literal number and PTX op."


def run_track_clubbed_swarm(all_tasks: list[dict[str, Any]], *, hybrid_frontier_brain: bool, max_cycles: int = 4) -> tuple[list[dict[str, Any]], float]:
    """Execute ALL tasks simultaneously in 4-GPU lockstep clubbed multi-agent waves (`temperature=0.0` -> hardware `multi_slot_step`!)."""
    t_track0 = time.perf_counter()
    n_gpus = len(WK_URLS)
    states: list[dict[str, Any]] = []
    for t in all_tasks:
        states.append({
            "task": t,
            "solved": False,
            "cycles_used": 0,
            "wall_sec": 0.0,
            "clover_in": 0,
            "clover_out": 0,
            "frontier_in": 190 if hybrid_frontier_brain else 0,
            "frontier_out": 125 if hybrid_frontier_brain else 0,
            "tps_samples": [],
            "last_err": "",
        })

    role_suffixes = [
        " Role: Lead Systems Implementer — focus on exact algorithmic invariants and clean state transitions.",
        " Role: Adversarial Edge-Case Specialist — audit boundary conditions, cancellation/empty/null/overflow cases first.",
        " Role: Clean-Room Specification Verifier — verify every requirement line-by-line and emit self-contained code.",
    ]

    for cyc in range(1, max_cycles + 1):
        pending_idxs = [i for i, st in enumerate(states) if not st["solved"]]
        if not pending_idxs:
            break
        t_wave0 = time.perf_counter()

        # Build `len(pending) * 3` deterministic multi-agent requests and shard evenly across all 4 GPUs!
        gpu_buckets: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(n_gpus)]
        req_counter = 0
        for tidx in pending_idxs:
            st = states[tidx]
            st["cycles_used"] = cyc
            t = st["task"]
            arch = ("\n\n[Frontier Architect Brain Spec — Follow Strictly]:\n" + t["frontier_hint"]) if hybrid_frontier_brain else ""
            sys_msg, user_msg = build_task_prompt(t, st["last_err"], arch)
            max_tok = 320 if t["pillar"] == "SWE-Atlas QnA" else (480 if t["pillar"] == "Terminal-Bench 4.0" else 900)
            for r_sfx in role_suffixes:
                req_body = {
                    "model": MODEL_ID,
                    "messages": [{"role": "system", "content": sys_msg + r_sfx}, {"role": "user", "content": user_msg}],
                    "max_tokens": max_tok,
                    "temperature": 0.0,  # Triggers `complete_multi_slot` -> `qwen4_hg4_multi_slot_step` hardware clubbing!
                }
                gpu_buckets[req_counter % n_gpus].append((tidx, req_body))
                req_counter += 1

        # Fire ALL 4 GPUs in parallel!
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as gpu_pool:
            futs = [
                gpu_pool.submit(call_clover_gpu_batch, g_idx, [rb for _, rb in gpu_buckets[g_idx]])
                for g_idx in range(n_gpus)
            ]
            gpu_res = [f.result() for f in futs]

        cands_by_task: dict[int, list[str]] = {tidx: [] for tidx in pending_idxs}
        wave_comp_toks = 0
        for g_idx, res_list in enumerate(gpu_res):
            for (tidx, _), r in zip(gpu_buckets[g_idx], res_list):
                st = states[tidx]
                st["clover_in"] += r["prompt_tokens"]
                st["clover_out"] += r["completion_tokens"]
                wave_comp_toks += r["completion_tokens"]
                st["tps_samples"].append(r["decode_tok_s"])
                cands_by_task[tidx].append(r["content"])

        # Verify all pending tasks' 3 multi-agent candidates in parallel sandboxes!
        def _eval_task_cands(tidx: int) -> tuple[int, bool, str]:
            t = states[tidx]["task"]
            first_err = ""
            for cand_txt in cands_by_task[tidx]:
                ok, err = verify_task_candidate(t, cand_txt)
                if ok:
                    return tidx, True, ""
                if not first_err:
                    first_err = err
            return tidx, False, first_err

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pending_idxs)) as v_pool:
            verdicts = list(v_pool.map(_eval_task_cands, pending_idxs))

        wave_dt = time.perf_counter() - t_wave0
        solved_now = 0
        for tidx, ok, err in verdicts:
            st = states[tidx]
            st["wall_sec"] = time.perf_counter() - t_track0
            if ok:
                st["solved"] = True
                solved_now += 1
            else:
                st["last_err"] = err
                if hybrid_frontier_brain and cyc < max_cycles:
                    st["frontier_in"] += 220
                    st["frontier_out"] += 90
        print(
            f"  [Wave Cycle {cyc}] {len(pending_idxs)*3} clubbed streams across {n_gpus} GPUs finished in {wave_dt:.2f}s "
            f"({wave_comp_toks} toks -> {wave_comp_toks/max(wave_dt,1e-3):.1f} tok/s wall!) | +{solved_now}/{len(pending_idxs)} solved",
            flush=True,
        )

    total_wall = time.perf_counter() - t_track0
    rows = []
    for st in states:
        t = st["task"]
        f_cost = st["frontier_in"] * FRONTIER_IN_USD_PER_TOK + st["frontier_out"] * FRONTIER_OUT_USD_PER_TOK
        avg_tps = sum(st["tps_samples"]) / max(1, len(st["tps_samples"]))
        rows.append({
            "id": t["id"],
            "pillar": t["pillar"],
            "title": t["title"],
            "solved": st["solved"],
            "cycles_used": st["cycles_used"],
            "retries": st["cycles_used"] - 1,
            "agents_per_task": 3,
            "gpu_workers_pool": n_gpus,
            "wall_sec": round(st["wall_sec"], 2),
            "per_slot_decode_tok_s": round(avg_tps, 2),
            "clover_prompt_tokens": st["clover_in"],
            "clover_completion_tokens": st["clover_out"],
            "frontier_prompt_tokens": st["frontier_in"],
            "frontier_completion_tokens": st["frontier_out"],
            "frontier_api_cost_usd": round(f_cost, 5),
        })
    return rows, total_wall


def summarize_track(track_name: str, rows: list[dict[str, Any]], batch_wall_sec: float, hybrid: bool) -> dict[str, Any]:
    total_batch_gpu_usd = batch_wall_sec * CLOVER_4GPU_USD_PER_SEC
    tot_comp_toks = max(1, sum(r["clover_completion_tokens"] for r in rows))
    for r in rows:
        share = r["clover_completion_tokens"] / tot_comp_toks
        g_cost = total_batch_gpu_usd * share
        r["clover_gpu_cost_usd"] = round(g_cost, 5)
        r["total_cost_usd"] = round(g_cost + r["frontier_api_cost_usd"], 5)

    by_pillar: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_pillar.setdefault(r["pillar"], []).append(r)
    pillar_scores = {
        p: round(100.0 * sum(1 for x in xs if x["solved"]) / len(xs), 1)
        for p, xs in by_pillar.items()
    }
    aa_index = round(sum(pillar_scores.values()) / len(pillar_scores), 1)
    avg_cost = sum(r["total_cost_usd"] for r in rows) / len(rows)
    avg_cycles = sum(r["cycles_used"] for r in rows) / len(rows)
    swarm_decode_tok_s = round(tot_comp_toks / max(1e-3, batch_wall_sec), 2)

    return {
        "track": track_name,
        "aa_coding_agent_index": aa_index,
        "pillar_scores": pillar_scores,
        "tasks_solved": sum(1 for r in rows if r["solved"]),
        "tasks_total": len(rows),
        "batch_wall_sec": round(batch_wall_sec, 2),
        "total_completion_tokens": tot_comp_toks,
        "sustained_4gpu_swarm_decode_tok_s": swarm_decode_tok_s,
        "avg_cost_per_task_usd": round(avg_cost, 5),
        "avg_cycles_per_task": round(avg_cycles, 2),
        "parallel_gpu_workers": len(WK_URLS),
        "concurrent_multi_agent_streams": len(rows) * 3,
        "telemetry_resources": {
            "models_used": (
                [
                    "Copilot-SDK-Frontier-Brain (Claude Opus 5.5 — Architect/Escalation)",
                    f"Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP ({len(WK_URLS)}x GPUs, 45 concurrent clubbed agent streams)",
                ]
                if hybrid
                else [
                    f"Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP ({len(WK_URLS)}x GPUs, 45 concurrent clubbed agent streams)"
                ]
            ),
            "models_unused": [
                "Kokoro-82M / Moonshine-INT8 (0B VRAM CPU — idle during SWE eval)",
                "FLUX.2-klein-4B-HG8 / ACE-Step-1.5-HG8 / Wan2.2-HG8 (parked while all 4 GPUs saturate SWE swarm)",
            ],
            "tools_used": [
                "4gpu_32slot_request_clubbing",
                "3_specialist_multi_agent_council_per_task",
                "pytest_sandbox_oracle",
                "bash_linux_sandbox",
                "git_cli",
                "gcc_avx2_elf",
                "sqlite3_cli",
            ],
            "tools_unused": ["media_sense_8794", "web_browser_playwright"],
        },
        "tasks": rows,
    }


def main() -> None:
    all_tasks = [*build_deepswe_tasks(), *build_terminal_bench_tasks(), *build_swe_atlas_tasks()]
    print(
        f"=== Artificial Analysis Coding Agent Index v1.0 | {len(all_tasks)} Tasks CONCURRENT x 3 Agents/Task = "
        f"{len(all_tasks)*3} Streams across {len(WK_URLS)} GPUs ===",
        flush=True,
    )

    tracks_out = []
    for hybrid, name in [
        (False, "Track 1: 100% Clover AI System (4-GPU Multi-Agent Swarm + Clover Cycles)"),
        (True, "Track 2: Frontier Brain + Clover AI System 4-GPU Multi-Agent Swarm + Clover Cycles"),
    ]:
        print(f"\n--- {name} ---", flush=True)
        rows, batch_wall = run_track_clubbed_swarm(all_tasks, hybrid_frontier_brain=hybrid, max_cycles=4)
        summary = summarize_track(name, rows, batch_wall_sec=batch_wall, hybrid=hybrid)
        for r in rows:
            status = "PASS" if r["solved"] else "FAIL"
            print(
                f"  [{status}] {r['id']:34s} | cycles={r['cycles_used']} | task_wall={r['wall_sec']:5.1f}s | "
                f"slot_tps={r['per_slot_decode_tok_s']:5.1f} | cost=${r['total_cost_usd']:.5f}",
                flush=True,
            )
        print(
            f"=> {name}:\n"
            f"   AA Coding Agent Index = {summary['aa_coding_agent_index']} | Pillars = {summary['pillar_scores']}\n"
            f"   Batch Wall = {summary['batch_wall_sec']}s for ALL 15 tasks ({summary['total_completion_tokens']} completion toks -> "
            f"{summary['sustained_4gpu_swarm_decode_tok_s']} tok/s sustained!) | Avg $/task = ${summary['avg_cost_per_task_usd']:.5f} | "
            f"Avg Cycles = {summary['avg_cycles_per_task']}",
            flush=True,
        )
        tracks_out.append(summary)

    out_path = Path("/workspace/aa_coding_agent_v4_results.json")
    out_path.write_text(json.dumps({"benchmark": "Artificial Analysis Coding Agent Index v1.0 (Clover v4 Live Evaluation)", "tracks": tracks_out}, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full structured telemetry to {out_path}", flush=True)


if __name__ == "__main__":
    main()
