"""One Tiny 3-Table SQLite Index & Diagnostics Store (`clover.db` — Radical Simplicity Primitive #3).

Combines a `1M` GDN+QSA Context Brain with exact `<0.2 ms` relational counting & pointers:
  1. `people`   — Every human & AI peer Clover has interacted with (owner-scoped)
  2. `sessions` — Conversation metadata + `jsonl_path` pointer confined inside `conversations_root`
  3. `events`   — Unified structured telemetry (`model`, `gpu_port`, `decode_tok_s`, `cached_tokens`,
                  `l0_tokens`, `clubbed_hit`, `cycles`, `retries`, `tools_csv`, `ok`, `wall_ms`)

Security & Isolation Invariants:
  - C-level `sqlite3.Connection.set_authorizer` allows ONLY `SELECT` / `READ` on `{people, sessions, events}`
    (blocks `sqlite_master`, PRAGMAs, mutations, `randomblob`/`zeroblob`/`load_extension`) while
    allowing `LIKE '%update%'` and `replace()` cleanly!
  - `set_progress_handler` enforces a strict `<250 ms` wall-clock cap on recursive CTEs.
  - `read_session_stream` verifies `owner_id` AND `Path.is_relative_to(allowed_conversations_root)`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any

CLOVER_DB_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS people (
    owner_id TEXT NOT NULL DEFAULT 'santhosh',
    person_id TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'owner',
    preferred_language TEXT NOT NULL DEFAULT 'en',
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    total_turns INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (owner_id, person_id)
);

CREATE TABLE IF NOT EXISTS sessions (
    owner_id TEXT NOT NULL DEFAULT 'santhosh',
    session_id TEXT NOT NULL,
    title TEXT NOT NULL,
    participants_csv TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT 'studio',
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    turn_count INTEGER NOT NULL DEFAULT 0,
    summary_1line TEXT NOT NULL DEFAULT '',
    jsonl_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (owner_id, session_id)
);
CREATE INDEX IF NOT EXISTS idx_sessions_owner_updated ON sessions(owner_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    owner_id TEXT NOT NULL DEFAULT 'santhosh',
    session_id TEXT NOT NULL DEFAULT '',
    event_kind TEXT NOT NULL DEFAULT 'turn',
    model TEXT NOT NULL DEFAULT '',
    gpu_port INTEGER NOT NULL DEFAULT 0,
    decode_tok_s REAL NOT NULL DEFAULT 0.0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    l0_tokens INTEGER NOT NULL DEFAULT 0,
    clubbed_hit INTEGER NOT NULL DEFAULT 0,
    cycles INTEGER NOT NULL DEFAULT 1,
    retries INTEGER NOT NULL DEFAULT 0,
    tools_csv TEXT NOT NULL DEFAULT '',
    tools_unused_csv TEXT NOT NULL DEFAULT '',
    ok INTEGER NOT NULL DEFAULT 1,
    wall_ms REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_events_owner_ts ON events(owner_id, ts DESC);
"""

_READONLY_SQL_START_RE = re.compile(r"^\s*(?:SELECT|WITH)\b", re.IGNORECASE)
_ALLOWED_TABLES = frozenset({"people", "sessions", "events", "owner_people", "owner_sessions", "owner_events"})
_BLOCKED_FUNCS = frozenset({"randomblob", "zeroblob", "load_extension", "fts3_tokenizer"})


def _utc_iso(ts_val: Any = None) -> str:
    if isinstance(ts_val, str) and ts_val.strip():
        return ts_val.strip()
    if isinstance(ts_val, (int, float)) and ts_val > 0:
        return datetime.fromtimestamp(float(ts_val), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_owner(owner_id: str | None) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", (owner_id or "santhosh").strip())[:64]
    return cleaned or "santhosh"


class CloverDB:
    """Thread-safe 3-table SQLite WAL index + authorizer-sandboxed read-only query executor."""

    def __init__(self, db_path: Path, *, allowed_conversations_root: Path | None = None) -> None:
        self.db_path = Path(db_path).resolve()
        self.allowed_conversations_root = (
            Path(allowed_conversations_root).resolve() if allowed_conversations_root else None
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.db_path.parent, 0o700)
        except OSError:
            pass
        self._lock = threading.Lock()
        with self._connect_rw() as conn:
            conn.executescript(CLOVER_DB_SCHEMA_SQL)
            conn.commit()
        try:
            if self.db_path.exists():
                os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def _connect_rw(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _connect_ro_sandboxed(self, deadline_monotonic: float) -> sqlite3.Connection:
        uri = f"{self.db_path.as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")

        allowed_actions = {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION,
            getattr(sqlite3, "SQLITE_RECURSIVE", 33),
        }

        def _authorizer(action: int, arg1: str | None, arg2: str | None, dbname: str | None, source: str | None) -> int:
            if action == sqlite3.SQLITE_READ:
                tbl = (arg1 or "").lower()
                if tbl not in _ALLOWED_TABLES:
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION:
                fn = (arg2 or "").lower()
                if fn in _BLOCKED_FUNCS:
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            if action in allowed_actions:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn.set_authorizer(_authorizer)
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline_monotonic else 0, 10_000)
        return conn

    def upsert_person(
        self,
        *,
        person_id: str,
        name: str,
        owner_id: str = "santhosh",
        kind: str = "owner",
        preferred_language: str = "en",
        seen_at: str | None = None,
        add_turns: int = 0,
    ) -> None:
        own = _clean_owner(owner_id)
        pid = re.sub(r"[^a-z0-9_-]", "_", (person_id or name or "unknown").strip().lower())[:64] or "unknown"
        ts = _utc_iso(seen_at)
        with self._lock, self._connect_rw() as conn:
            row = conn.execute(
                "SELECT total_turns FROM people WHERE owner_id = ? AND person_id = ?",
                (own, pid),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO people (owner_id, person_id, name, kind, preferred_language, first_seen, last_seen, total_turns)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (own, pid, name.strip() or pid, kind, preferred_language or "en", ts, ts, max(0, int(add_turns))),
                )
            else:
                conn.execute(
                    """
                    UPDATE people
                    SET name = ?, kind = ?, preferred_language = COALESCE(NULLIF(?, ''), preferred_language),
                        last_seen = ?, total_turns = total_turns + ?
                    WHERE owner_id = ? AND person_id = ?
                    """,
                    (name.strip() or pid, kind, preferred_language, ts, max(0, int(add_turns)), own, pid),
                )
            conn.commit()

    def sync_from_disk(
        self,
        *,
        memory_dir: Path | None = None,
        conversations_root: Path | None = None,
        default_owner: str = "santhosh",
    ) -> dict[str, int]:
        people_synced = 0
        sessions_synced = 0
        own_def = _clean_owner(default_owner)

        if conversations_root:
            self.allowed_conversations_root = Path(conversations_root).resolve()

        if memory_dir and Path(memory_dir).is_dir():
            mdir = Path(memory_dir)
            vp_file = mdir / "voiceprints.json"
            if vp_file.is_file():
                try:
                    vp_data = json.loads(vp_file.read_text(encoding="utf-8", errors="ignore"))
                    profiles = vp_data.get("profiles") if isinstance(vp_data, dict) else vp_data
                    if isinstance(profiles, dict):
                        for spk_id, pinfo in profiles.items():
                            if isinstance(pinfo, dict):
                                langs = pinfo.get("allowed_languages") or pinfo.get("languages") or ["en"]
                                pref = langs[0] if isinstance(langs, list) and langs else "en"
                                self.upsert_person(
                                    owner_id=own_def,
                                    person_id=str(spk_id),
                                    name=str(pinfo.get("display_name") or spk_id),
                                    kind="owner" if "santhosh" in str(spk_id).lower() else "human",
                                    preferred_language=str(pref),
                                )
                                people_synced += 1
                except Exception:
                    pass

            for sub_name, kind_lbl in (("people", "human"), ("peers", "ai_peer")):
                sub_dir = mdir / sub_name
                if sub_dir.is_dir():
                    for md_file in sub_dir.glob("*.md"):
                        stem = md_file.stem
                        self.upsert_person(
                            owner_id=own_def,
                            person_id=stem,
                            name=stem.replace("-", " ").title(),
                            kind=kind_lbl,
                        )
                        people_synced += 1

        if conversations_root and Path(conversations_root).is_dir():
            croot = Path(conversations_root).resolve()
            with self._lock, self._connect_rw() as conn:
                for tfile in croot.rglob("turns.jsonl"):
                    try:
                        resolved_t = tfile.resolve()
                        if not resolved_t.is_relative_to(croot):
                            continue
                        lines = [ln for ln in resolved_t.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                        if not lines:
                            continue
                        first_obj = json.loads(lines[0])
                        last_obj = json.loads(lines[-1])
                        sid = resolved_t.parent.name
                        owner = _clean_owner(resolved_t.parent.parent.name if resolved_t.parent.parent != croot else own_def)
                        if owner.startswith("_sys_"):
                            continue
                        first_txt = str(first_obj.get("text") or first_obj.get("content") or "").strip()
                        title = (first_txt.splitlines()[0][:80] if first_txt else sid) or sid
                        started = _utc_iso(first_obj.get("ts") or first_obj.get("timestamp"))
                        updated = _utc_iso(last_obj.get("ts") or last_obj.get("timestamp"))
                        speaker_turns: dict[str, tuple[str, int]] = {}
                        for raw_ln in lines:
                            try:
                                tobj = json.loads(raw_ln)
                                role_t = str(tobj.get("role") or "")
                                if role_t == "assistant":
                                    continue
                                orig_t = str(tobj.get("origin") or "user")
                                peer_t = str(tobj.get("peer_id") or tobj.get("peer") or "").strip()
                                spk_t = str(tobj.get("speaker") or "").strip()
                                if peer_t or orig_t == "ai_peer":
                                    who_lbl = peer_t or spk_t or "AI Peer"
                                    kind_t = "ai_peer"
                                else:
                                    who_lbl = spk_t if (spk_t and spk_t.lower() not in ("user", "human")) else "Santhosh"
                                    kind_t = "owner" if who_lbl.lower() == "santhosh" else "human"
                                prev_k, prev_c = speaker_turns.get(who_lbl, (kind_t, 0))
                                speaker_turns[who_lbl] = (prev_k, prev_c + 1)
                            except Exception:
                                continue
                        if not speaker_turns:
                            speaker_turns["Santhosh"] = ("owner", max(1, len(lines) // 2))
                        part_csv = ",".join(sorted(speaker_turns.keys()))
                        for who_lbl, (kind_t, t_cnt) in speaker_turns.items():
                            pid_s = re.sub(r"[^a-z0-9_-]", "_", who_lbl.lower())[:64] or "owner"
                            conn.execute(
                                """
                                INSERT INTO people (owner_id, person_id, name, kind, preferred_language, first_seen, last_seen, total_turns)
                                VALUES (?, ?, ?, ?, 'en', ?, ?, ?)
                                ON CONFLICT(owner_id, person_id) DO UPDATE SET
                                    last_seen = MAX(people.last_seen, excluded.last_seen),
                                    total_turns = MAX(people.total_turns, excluded.total_turns)
                                """,
                                (owner, pid_s, who_lbl, kind_t, started, updated, t_cnt),
                            )
                            people_synced += 1
                        conn.execute(
                            """
                            INSERT INTO sessions (
                                owner_id, session_id, title, participants_csv, channel, started_at,
                                updated_at, turn_count, summary_1line, jsonl_path
                            ) VALUES (?, ?, ?, ?, 'studio', ?, ?, ?, ?, ?)
                            ON CONFLICT(owner_id, session_id) DO UPDATE SET
                                updated_at = excluded.updated_at,
                                turn_count = MAX(sessions.turn_count, excluded.turn_count),
                                jsonl_path = excluded.jsonl_path
                            """,
                            (owner, sid, title, part_csv, started, updated, len(lines), first_txt[:160], str(resolved_t)),
                        )
                        sessions_synced += 1
                    except Exception:
                        continue
                conn.commit()

        return {"people_synced": people_synced, "sessions_synced": sessions_synced}

    def record_system_event(
        self,
        *,
        event_kind: str,
        model: str = "0b-watchdog",
        gpu_port: int = 0,
        ok: bool = True,
        wall_ms: float = 0.0,
        tools_csv: str = "",
    ) -> None:
        """Insert a lightweight autonomic/system diagnostic row into `events` without polluting `people`."""
        with self._lock, self._connect_rw() as conn:
            conn.execute(
                """
                INSERT INTO events (ts, owner_id, session_id, event_kind, model, gpu_port, tools_csv, ok, wall_ms)
                VALUES (?, 'system', '', ?, ?, ?, ?, ?, ?)
                """,
                (_utc_iso(), event_kind[:64], model[:64], int(gpu_port), tools_csv[:200], 1 if ok else 0, round(float(wall_ms), 2)),
            )
            conn.commit()

    def record_turn_and_event(
        self,
        *,
        session_id: str,
        owner_id: str = "santhosh",
        participant_name: str = "Santhosh",
        participant_kind: str = "owner",
        preferred_language: str = "en",
        title: str = "",
        summary_1line: str = "",
        jsonl_path: str = "",
        channel: str = "studio",
        event_kind: str = "turn",
        model: str = "qwen4-35b-a3b",
        gpu_port: int = 0,
        decode_tok_s: float = 0.0,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        l0_tokens: int = 0,
        clubbed_hit: int = 0,
        cycles: int = 1,
        retries: int = 0,
        tools_used: list[str] | tuple[str, ...] = (),
        tools_unused: list[str] | tuple[str, ...] = (),
        ok: bool = True,
        wall_ms: float = 0.0,
    ) -> None:
        if record_owner_skip := (owner_id or "").strip().startswith("_sys_"):
            return
        now = _utc_iso()
        own = _clean_owner(owner_id)
        pid = re.sub(r"[^a-z0-9_-]", "_", (participant_name or "owner").strip().lower())[:64] or "owner"
        sid = re.sub(r"[^A-Za-z0-9_-]", "_", (session_id or "default").strip())[:96] or "default"
        t_used_csv = ",".join(str(x) for x in tools_used if x)
        t_unused_csv = ",".join(str(x) for x in tools_unused if x)

        safe_jsonl = ""
        if jsonl_path:
            cand = Path(jsonl_path).resolve()
            if self.allowed_conversations_root is None or cand.is_relative_to(self.allowed_conversations_root):
                safe_jsonl = str(cand)

        with self._lock, self._connect_rw() as conn:
            p_row = conn.execute(
                "SELECT total_turns FROM people WHERE owner_id = ? AND person_id = ?",
                (own, pid),
            ).fetchone()
            if p_row is None:
                conn.execute(
                    "INSERT INTO people (owner_id, person_id, name, kind, preferred_language, first_seen, last_seen, total_turns) VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
                    (own, pid, participant_name or pid, participant_kind, preferred_language or "en", now, now),
                )
            else:
                conn.execute(
                    "UPDATE people SET last_seen = ?, total_turns = total_turns + 1 WHERE owner_id = ? AND person_id = ?",
                    (now, own, pid),
                )

            s_row = conn.execute(
                "SELECT participants_csv, turn_count FROM sessions WHERE owner_id = ? AND session_id = ?",
                (own, sid),
            ).fetchone()
            if s_row is None:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        owner_id, session_id, title, participants_csv, channel, started_at,
                        updated_at, turn_count, summary_1line, jsonl_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        own,
                        sid,
                        (title or summary_1line or sid)[:100],
                        participant_name or pid,
                        channel,
                        now,
                        now,
                        (summary_1line or title)[:180],
                        safe_jsonl,
                    ),
                )
            else:
                parts = {x.strip() for x in str(s_row["participants_csv"]).split(",") if x.strip()}
                if participant_name:
                    parts.add(participant_name)
                conn.execute(
                    """
                    UPDATE sessions
                    SET participants_csv = ?, updated_at = ?, turn_count = turn_count + 1,
                        summary_1line = COALESCE(NULLIF(?, ''), summary_1line),
                        jsonl_path = COALESCE(NULLIF(?, ''), jsonl_path)
                    WHERE owner_id = ? AND session_id = ?
                    """,
                    (",".join(sorted(parts)), now, summary_1line[:180], safe_jsonl, own, sid),
                )

            conn.execute(
                """
                INSERT INTO events (
                    ts, owner_id, session_id, event_kind, model, gpu_port, decode_tok_s,
                    prompt_tokens, cached_tokens, completion_tokens, l0_tokens,
                    clubbed_hit, cycles, retries, tools_csv, tools_unused_csv, ok, wall_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    own,
                    sid,
                    event_kind,
                    model,
                    int(gpu_port),
                    round(float(decode_tok_s), 2),
                    int(prompt_tokens),
                    int(cached_tokens),
                    int(completion_tokens),
                    int(l0_tokens),
                    int(clubbed_hit),
                    int(cycles),
                    int(retries),
                    t_used_csv,
                    t_unused_csv,
                    1 if ok else 0,
                    round(float(wall_ms), 2),
                ),
            )
            conn.commit()

    def query_readonly(
        self,
        sql: str,
        *,
        owner_id: str | None = None,
        max_rows: int = 100,
        timeout_sec: float = 0.25,
    ) -> dict[str, Any]:
        """Execute a single authorizer-sandboxed SELECT/WITH query over `people`, `sessions`, and `events`."""
        q = (sql or "").strip().rstrip(";").strip()
        if not q or ";" in q or not _READONLY_SQL_START_RE.match(q):
            raise ValueError("Provide a single read-only SELECT or WITH query without semicolons.")
        cap = max(1, min(int(max_rows), 200))
        deadline = time.monotonic() + max(0.05, float(timeout_sec))

        if owner_id is not None:
            own = _clean_owner(owner_id)
            # Rewrite bare table references via owner-filtered CTE shadow views so tenants only see their own rows!
            scoped_cte = (
                "WITH "
                "owner_people AS (SELECT * FROM people WHERE owner_id = ?), "
                "owner_sessions AS (SELECT * FROM sessions WHERE owner_id = ?), "
                "owner_events AS (SELECT * FROM events WHERE owner_id = ? OR owner_id = 'system') "
            )
            rewritten = re.sub(r"\bpeople\b", "owner_people", q, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bsessions\b", "owner_sessions", rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bevents\b", "owner_events", rewritten, flags=re.IGNORECASE)
            if re.match(r"^\s*WITH\b", rewritten, flags=re.IGNORECASE):
                final_sql = scoped_cte + ", " + re.sub(r"^\s*WITH\s+", "", rewritten, count=1, flags=re.IGNORECASE)
            else:
                final_sql = scoped_cte + rewritten
            params: tuple[Any, ...] = (own, own, own)
        else:
            final_sql = q
            params = ()

        conn = self._connect_ro_sandboxed(deadline)
        try:
            cur = conn.execute(final_sql, params)
            cols = [d[0] for d in (cur.description or ())]
            rows = [dict(r) for r in cur.fetchmany(cap)]
            return {"columns": cols, "row_count": len(rows), "rows": rows}
        except (sqlite3.DatabaseError, sqlite3.OperationalError) as exc:
            raise ValueError(f"Read-only query rejected or timed out: {exc}") from exc
        finally:
            conn.close()

    def read_session_stream(
        self,
        session_id: str,
        *,
        owner_id: str = "santhosh",
        max_chars: int = 48_000,
    ) -> dict[str, Any]:
        """Follow `sessions.jsonl_path` pointer after verifying `owner_id` AND root path containment."""
        own = _clean_owner(owner_id)
        sid = re.sub(r"[^A-Za-z0-9_-]", "_", (session_id or "").strip())[:96]
        conn = self._connect_ro_sandboxed(time.monotonic() + 0.25)
        try:
            row = conn.execute(
                "SELECT * FROM sessions WHERE owner_id = ? AND session_id = ?",
                (own, sid),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            raise KeyError(f"Unknown session_id for owner: {session_id}")
        meta = dict(row)
        raw_p = meta.get("jsonl_path") or ""
        if not raw_p:
            return {"session": meta, "turns": [], "truncated": False}
        jpath = Path(raw_p).resolve()
        if self.allowed_conversations_root is not None and not jpath.is_relative_to(self.allowed_conversations_root):
            raise PermissionError("Refusing to read session path outside allowed conversations root")
        if jpath.name != "turns.jsonl" or not jpath.is_file():
            return {"session": meta, "turns": [], "truncated": False}

        raw_lines = [ln for ln in jpath.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        turns_out: list[dict[str, Any]] = []
        used_chars = 0
        truncated = False
        for raw_ln in raw_lines:
            try:
                obj = json.loads(raw_ln)
                entry = {
                    "role": obj.get("role", "user"),
                    "speaker": obj.get("speaker") or obj.get("role", "user"),
                    "text": str(obj.get("text") or obj.get("content") or ""),
                    "ts": obj.get("ts") or obj.get("timestamp"),
                }
            except Exception:
                entry = {"role": "raw", "text": raw_ln}
            used_chars += len(entry.get("text", ""))
            if used_chars > max_chars:
                truncated = True
                break
            turns_out.append(entry)
        return {"session": meta, "turns": turns_out, "truncated": truncated}
