"""Clover Personal Mesh, sync: bring two replicas' event logs level, in both directions.

Only its own device ever writes a device's log, and only at the end, so every other replica holds a prefix of it.
Syncing therefore copies missing files and appends the missing tail of shorter copies. Two copies where neither is a
prefix of the other are reported as diverged and left untouched: nothing is merged, overwritten or dropped.
Transport-agnostic: `a` and `b` are directories (a local replica and a mounted or downloaded copy of another one)."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

from clover_events import _complete

LOCK_WAIT_S = 30.0


@contextmanager
def _locked(events_dir: Path):
    lock = events_dir / ".sync.lock"
    deadline = time.monotonic() + LOCK_WAIT_S
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except (FileExistsError, PermissionError):
            if time.monotonic() > deadline:
                raise TimeoutError(f"another sync holds {lock}")
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def _extend(dst: Path, have: bytes, want: bytes):
    """dst holds `have` (complete lines) and maybe a torn line after it; make it hold `want`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "r+b" if dst.exists() else "wb") as f:
        f.truncate(len(have))
        f.seek(len(have))
        f.write(want[len(have):])


def sync(a, b) -> dict:
    """-> {"to_a": [files], "to_b": [files], "diverged": [files]} (paths relative to the events directory)."""
    a, b = Path(a), Path(b)
    a.mkdir(parents=True, exist_ok=True)
    b.mkdir(parents=True, exist_ok=True)
    report = {"to_a": [], "to_b": [], "diverged": []}
    with _locked(a), _locked(b):
        rels = {p.relative_to(a) for p in a.glob("*/*.jsonl")} | {p.relative_to(b) for p in b.glob("*/*.jsonl")}
        for rel in sorted(rels):
            da, db = _complete(a / rel), _complete(b / rel)
            if da == db:
                continue
            if da.startswith(db):
                _extend(b / rel, db, da)
                report["to_b"].append(rel.as_posix())
            elif db.startswith(da):
                _extend(a / rel, da, db)
                report["to_a"].append(rel.as_posix())
            else:
                report["diverged"].append(rel.as_posix())
    return report
