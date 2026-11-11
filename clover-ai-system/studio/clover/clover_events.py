"""Clover Personal Mesh, events: one append-only log per device, merged into one state by a deterministic order.

Each device writes only its own files (events/<device>/<YYYY-MM>.jsonl), so copying logs between machines never needs
a merge (clover_sync.py). Every event has a unique id (<device>:<seq>), a Lamport clock and a wall-clock time. All
replicas order events by (lamport, device, seq), so the same set of events gives the same state everywhere, whatever
order the events arrived in. Two edits of one memory made without seeing each other stay visible as a conflict until
an edit made after seeing both resolves it.

Knowledge only: conversations and memory. Model weights, KV caches and other runtime state never become events."""
from __future__ import annotations

import datetime
import hashlib
import json
import threading
from pathlib import Path

KINDS = ("message", "memory.put", "memory.retire")


def _complete(fp: Path) -> bytes:
    """The file's bytes up to its last newline: a torn last line (a write cut short) is not an event yet."""
    try:
        data = fp.read_bytes()
    except FileNotFoundError:
        return b""
    return data[:data.rfind(b"\n") + 1]


def read_all(events_dir) -> list[dict]:
    """Every event known to this replica, once each, in the order every replica uses."""
    seen = {}
    for fp in sorted(Path(events_dir).glob("*/*.jsonl")):
        for n, raw in enumerate(_complete(fp).splitlines(), 1):
            if not raw.strip():
                continue
            try:
                ev = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"damaged event log {fp} line {n}: {exc}") from exc
            if seen.setdefault(ev["id"], ev) != ev:  # e.g. a device restored from an old backup kept writing
                raise ValueError(f"event {ev['id']} exists in two different versions ({fp} line {n}); not merging")
    return sorted(seen.values(), key=lambda e: (e["lamport"], e["device"], e["seq"]))


def materialize(events) -> dict:
    """-> {"sessions": {sid: [messages]}, "memory": {key: entry}, "heads": {key: event id}}."""
    sessions, memory, heads = {}, {}, {}
    for ev in events:
        kind, data = ev["kind"], ev["data"]
        if kind == "message":
            sessions.setdefault(data["session"], []).append(
                {"id": ev["id"], "role": data["role"], "text": data["text"], "time": ev["time"]})
        elif kind in ("memory.put", "memory.retire"):
            key, cur = data["key"], memory.get(data["key"])
            value = data.get("value") if kind == "memory.put" else None
            entry = {"value": value, "retired": kind == "memory.retire", "by": ev["id"]}
            if cur is not None and ev["base"] != heads.get(key):  # written without seeing the current version
                entry["conflict"] = dict(cur.get("conflict") or {cur["by"]: cur["value"]}, **{ev["id"]: value})
            memory[key] = entry
            heads[key] = ev["id"]
    return {"sessions": sessions, "memory": memory, "heads": heads}


def digest(state) -> str:
    return hashlib.sha256(json.dumps(state, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class EventLog:
    """The writer for one device's log (one writer per device: the Studio process on that device)."""

    def __init__(self, events_dir, device: str):
        self.dir, self.device = Path(events_dir), device
        self.own = self.dir / device
        self.own.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        for fp in self.own.glob("*.jsonl"):
            whole = _complete(fp)
            if len(whole) != fp.stat().st_size:
                with open(fp, "r+b") as f:
                    f.truncate(len(whole))
        self.refresh()

    def refresh(self):
        """Re-read every replica's events (after a sync): the clock and the latest version of each memory move on."""
        with self.lock:
            events = read_all(self.dir)
            self.seq = max((e["seq"] for e in events if e["device"] == self.device), default=0)
            self.lamport = max((e["lamport"] for e in events), default=0)
            self.heads = materialize(events)["heads"]
            return events

    def _append(self, kind, data, **extra):
        with self.lock:
            self.seq += 1
            self.lamport += 1
            now = datetime.datetime.now(datetime.timezone.utc)
            ev = {"id": f"{self.device}:{self.seq}", "device": self.device, "seq": self.seq, "lamport": self.lamport,
                  "time": now.isoformat(timespec="milliseconds"), "kind": kind, "data": data, **extra}
            line = (json.dumps(ev, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            with open(self.own / f"{now:%Y-%m}.jsonl", "ab") as f:
                f.write(line)
            if kind != "message":
                self.heads[data["key"]] = ev["id"]
            return ev

    def message(self, session: str, role: str, text: str) -> dict:
        return self._append("message", {"session": session, "role": role, "text": text})

    def put(self, key: str, value) -> dict:
        return self._append("memory.put", {"key": key, "value": value}, base=self.heads.get(key))

    def retire(self, key: str) -> dict:
        return self._append("memory.retire", {"key": key}, base=self.heads.get(key))
