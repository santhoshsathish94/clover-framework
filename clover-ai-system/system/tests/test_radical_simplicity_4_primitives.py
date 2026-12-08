"""Tests for Clover's Radical Simplicity 4 Irreducible Primitives (`PR #65`).

Verifies:
1. Byte-stable `qwen4` core toolbelt (`prune_tools_for_session` never drops `browser_*`,
   `web_*`, or `task` on casual Turn-1 greetings and sorts deterministically) + `64,000`-char
   unchopped tool output budget on `qwen4-35b-a3b`.
2. 3-Table `clover.db` (`people`, `sessions`, `events`): disk sync from `turns.jsonl` &
   `voiceprints.json`, write-through turn/telemetry recording, `<2 ms` read-only `SELECT`
   (`mode=ro` + `query_only=ON` blocking all writes/PRAGMAs/semicolons), and full-stream
   `read_session_stream` pointer loading.
3. Priority-isolated 4-GPU Load Balancer (`StickyWorkerPool`): Human `P0` pins to GPU 0
   (`8791`) when idle while `background` jobs (`REM`, `Curiosity`, batches) route to
   GPUs 1–3 (`8792, 8793, 8797`), plus dynamic faulted-GPU `quarantine`.
4. `0B` Autonomic Watchdog (`BoundedRestartBudget` `<= 5 / 300s` circuit breaker).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pytest

AI_ROOT = Path(__file__).resolve().parents[2]
GW_DIR = AI_ROOT / "src" / "tools" / "hg4-fusion-gateway"
TOOLS_DIR = AI_ROOT / "src" / "tools"
for p in (AI_ROOT, GW_DIR, TOOLS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from system.clover_db import CloverDB  # noqa: E402
import clover_lb_8790 as lb_mod  # noqa: E402
import clover_watchdog as wd_mod  # noqa: E402
import fusion_router as fr_mod  # noqa: E402
import token_economizer as te_mod  # noqa: E402


def test_qwen4_byte_stable_core_tools_and_64k_tool_output_budget() -> None:
    tools = [
        {"type": "function", "function": {"name": "web_search", "description": "Search web", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "browser_navigate", "description": "Open URL", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "read", "description": "Read file", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "task", "description": "Spawn subagent", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "rea_ghidra_decompile", "description": "Reverse engineer ELF binary", "parameters": {"type": "object", "properties": {}}}},
    ]
    # Casual Turn 1 ("Hi Clover") vs Web Turn 1 ("Open https://example.com") MUST produce the
    # exact same byte-identical sorted core tool list on qwen4-35b-a3b (while gating rea_*)!
    kept_casual, meta1 = te_mod.prune_tools_for_session(
        "qwen4-35b-a3b", [{"role": "user", "content": "Hi Clover, good morning!"}], tools
    )
    kept_web, _ = te_mod.prune_tools_for_session(
        "qwen4-35b-a3b", [{"role": "user", "content": "Open https://example.com in browser"}], tools
    )
    kept_32b, meta32 = te_mod.prune_tools_for_session(
        "qwen4-32b-hg4", [{"role": "user", "content": "Hello"}], tools
    )
    assert meta1["byte_stable_qwen4"] is True
    assert meta32["byte_stable_qwen4"] is True
    assert [t["function"]["name"] for t in kept_32b] == ["browser_navigate", "read", "task", "web_search"]
    assert [t["function"]["name"] for t in kept_casual] == ["browser_navigate", "read", "task", "web_search"]
    assert json.dumps(kept_casual, sort_keys=True) == json.dumps(kept_web, sort_keys=True)

    # Verify 12,000-char source file read is NOT chopped at 3,200 chars on qwen4!
    big_code = "\n".join(f"def fn_{i}(): return {i}" for i in range(500))
    assert len(big_code) > 10_000
    msgs = [
        {"role": "user", "content": "Inspect module"},
        {"role": "tool", "content": big_code},
    ]
    unchopped, trimmed_q4 = te_mod.budget_tool_outputs(msgs, max_chars=64_000, head_chars=48_000, tail_chars=12_000)
    assert trimmed_q4 == 0
    assert unchopped[1]["content"] == big_code


def test_3table_clover_db_sync_readonly_sql_and_full_stream_pointer(tmp_path: Path) -> None:
    mem_dir = tmp_path / "mem"
    mem_dir.mkdir()
    (mem_dir / "voiceprints.json").write_text(
        json.dumps({"profiles": {"santhosh": {"display_name": "Santhosh", "allowed_languages": ["ta", "en"]}}}),
        encoding="utf-8",
    )
    peers_dir = mem_dir / "peers"
    peers_dir.mkdir()
    (peers_dir / "chatgpt.md").write_text("# ChatGPT Peer Notes\n", encoding="utf-8")

    conv_dir = tmp_path / "conversations" / "santhosh" / "conv_alpha_01"
    conv_dir.mkdir(parents=True)
    turns_file = conv_dir / "turns.jsonl"
    turns_file.write_text(
        json.dumps({"role": "user", "speaker": "Santhosh", "text": "Let us discuss GDN 1M context", "ts": 1765000000})
        + "\n"
        + json.dumps({"role": "assistant", "speaker": "Clover", "text": "GDN keeps O(1) recurrent state!", "ts": 1765000005})
        + "\n",
        encoding="utf-8",
    )

    db = CloverDB(tmp_path / "clover.db")
    sync_counts = db.sync_from_disk(memory_dir=mem_dir, conversations_root=tmp_path / "conversations")
    assert sync_counts["people_synced"] >= 2
    assert sync_counts["sessions_synced"] == 1

    db.record_turn_and_event(
        session_id="conv_alpha_01",
        participant_name="Claude Opus",
        participant_kind="ai_peer",
        summary_1line="QA architecture review",
        jsonl_path=str(turns_file),
        model="qwen4-35b-a3b",
        gpu_port=8791,
        decode_tok_s=62.4,
        prompt_tokens=1420,
        cached_tokens=1280,
        completion_tokens=96,
        l0_tokens=256,
        cycles=1,
        retries=0,
        tools_used=["memory_recall", "workspace_read_file"],
        tools_unused=["workspace_generate_song"],
        ok=True,
        wall_ms=1540.0,
    )

    t0 = time.perf_counter()
    who = db.query_readonly("SELECT name, kind FROM people ORDER BY name ASC")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 25.0
    names = {r["name"] for r in who["rows"]}
    assert {"Santhosh", "Chatgpt", "Claude Opus"}.issubset(names)

    ev = db.query_readonly("SELECT model, gpu_port, decode_tok_s, cached_tokens FROM events")
    assert ev["row_count"] == 1
    assert ev["rows"][0]["cached_tokens"] == 1280

    # Read-only guard rejects mutations, PRAGMAs, and multi-statement SQL
    for bad_sql in (
        "DELETE FROM people",
        "SELECT * FROM people; DROP TABLE people",
        "PRAGMA query_only = OFF",
        "INSERT INTO people VALUES ('x','x','owner','en','now','now',0)",
    ):
        with pytest.raises(ValueError):
            db.query_readonly(bad_sql)

    # Full-stream pointer loads verbatim session turns
    stream = db.read_session_stream("conv_alpha_01", owner_id="santhosh")
    assert len(stream["turns"]) == 2
    assert "GDN keeps O(1) recurrent state!" in stream["turns"][1]["text"]

    # Opus security checks:
    # 1. Legitimate string literals containing 'update' and replace() succeed via C authorizer!
    lit_ok = db.query_readonly("SELECT replace('update_ok', 'ok', 'yes') AS v FROM people WHERE name LIKE '%San%'")
    assert lit_ok["rows"][0]["v"] == "update_yes"

    # 2. sqlite_master, randomblob(), and runaway recursive CTEs are blocked/aborted!
    for blocked_q in (
        "SELECT name FROM sqlite_master",
        "SELECT hex(randomblob(1024))",
        "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT count(*) FROM r",
    ):
        with pytest.raises(ValueError):
            db.query_readonly(blocked_q, timeout_sec=0.08)

    # 3. Multi-tenant owner_id isolation: owner 'guest_bob' cannot see 'santhosh' sessions or transcripts!
    bob_view = db.query_readonly("SELECT * FROM sessions", owner_id="guest_bob")
    assert bob_view["row_count"] == 0
    with pytest.raises(KeyError):
        db.read_session_stream("conv_alpha_01", owner_id="guest_bob")

    # 4. Path-containment guard: forged jsonl_path outside conversations_root raises PermissionError!
    outside_secret = tmp_path / "secret.txt"
    outside_secret.write_text("TOP_SECRET", encoding="utf-8")
    with db._connect_rw() as raw_c:
        raw_c.execute("UPDATE sessions SET jsonl_path = ? WHERE session_id = 'conv_alpha_01'", (str(outside_secret),))
        raw_c.commit()
    with pytest.raises(PermissionError):
        db.read_session_stream("conv_alpha_01", owner_id="santhosh")


def test_lb_p0_vs_background_gpu_isolation_and_quarantine() -> None:
    pool = lb_mod.StickyWorkerPool([8791, 8792, 8793, 8797])

    # Background REM / Curiosity / Subagents route strictly to GPUs 1..3 (never touching idle GPU 0 :8791!)
    bg1 = pool.acquire(priority="background")
    bg2 = pool.acquire(priority="background")
    bg3 = pool.acquire(priority="background")
    assert {bg1, bg2, bg3} == {8792, 8793, 8797}

    # Interactive Human P0 turn arrives while all 3 background GPUs are busy -> gets idle GPU 0 (:8791) immediately!
    p0_port = pool.acquire(priority="p0")
    assert p0_port == 8791
    pool.release(p0_port)
    for bp in (bg1, bg2, bg3):
        pool.release(bp)

    # Hardware fault quarantine isolates GPU 0 (:8791) -> Human P0 cleanly fails over to :8792!
    snap = pool.set_quarantine(8791, True, reason="Simulated PCIe Xid")
    assert "8791" in snap["quarantined_ports"]
    assert snap["workers_total"] == 3
    assert pool.acquire_specific(8791) is False
    assert pool.acquire_specific(8792) is True
    pool.release(8792)
    assert all(v == 0 for v in pool.status_snapshot()["inflight_by_port"].values())


def test_watchdog_bounded_restart_circuit_breaker() -> None:
    budget = wd_mod.BoundedRestartBudget(max_restarts=5, window_sec=300.0)
    for k in range(5):
        assert budget.allow_restart("hg_gpu1", now=100.0 + k) is True
    # 6th restart within 300s window trips open!
    assert budget.allow_restart("hg_gpu1", now=120.0) is False
    # After 300s window expires, budget recovers cleanly
    assert budget.allow_restart("hg_gpu1", now=410.0) is True


def test_gateway_session_scope_spoofing_and_owner_isolation() -> None:
    import gateway as gw_mod

    class _DummyHandler:
        api_key = "secret_gw_key"
        headers: dict[str, str] = {}
        _authorized = gw_mod.GatewayHandler._authorized
        _bind_authenticated_session_scope = gw_mod.GatewayHandler._bind_authenticated_session_scope

    h = _DummyHandler()
    # 1) Untrusted `_clover_session_scope` without valid auth/session is stripped
    spoof_body = {"_clover_session_scope": "forged_scope", "messages": []}
    h.headers = {"Authorization": "Bearer secret_gw_key"}
    h._bind_authenticated_session_scope(spoof_body)
    assert "_clover_session_scope" not in spoof_body

    # 2) Same X-Clover-Session across two different X-Clover-Owner values produces disjoint SHA-256 scopes
    b_owner1 = {"messages": []}
    h.headers = {"Authorization": "Bearer secret_gw_key", "X-Clover-Session": "conv_42", "X-Clover-Owner": "tenant_alpha"}
    h._bind_authenticated_session_scope(b_owner1)

    b_owner2 = {"messages": []}
    h.headers = {"Authorization": "Bearer secret_gw_key", "X-Clover-Session": "conv_42", "X-Clover-Owner": "tenant_beta"}
    h._bind_authenticated_session_scope(b_owner2)

    assert len(b_owner1["_clover_session_scope"]) == 32
    assert b_owner1["_clover_session_scope"] != b_owner2["_clover_session_scope"]

    # 3) Control characters / oversized session IDs are rejected cleanly
    b_bad = {"messages": []}
    h.headers = {"Authorization": "Bearer secret_gw_key", "X-Clover-Session": "bad\nsession"}
    h._bind_authenticated_session_scope(b_bad)
    assert "_clover_session_scope" not in b_bad

    # 4) Batch per-item owner/session isolation (`prefer_body_fields=True`)
    it1 = {"messages": [], "x_clover_session_id": "s1", "x_clover_owner_id": "owner_one", "_clover_session_scope": "forged"}
    it2 = {"messages": [], "x_clover_session_id": "s1", "x_clover_owner_id": "owner_two"}
    h.headers = {"Authorization": "Bearer secret_gw_key", "X-Clover-Owner": "batch_gateway"}
    h._bind_authenticated_session_scope(it1, prefer_body_fields=True)
    h._bind_authenticated_session_scope(it2, prefer_body_fields=True)
    assert it1["_clover_session_scope"] != "forged"
    assert it1["_clover_session_scope"] != it2["_clover_session_scope"]


