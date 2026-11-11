"""Shared work board for agent sessions working toward one goal.

One board is one JSON-lines file of CloverSuperAgent events (clover-ai-system/studio/clover/superagent_jev_dory.py,
used unchanged): the task graph, the 7-state lifecycle, the verification gate and replay all come from it. The board
adds what separate processes need: every change holds a lock file and replays the board from disk first, so each
session sees the others' changes, task ids stay unique and a stale revision is refused across processes.

    python scripts/work-board.py --board PATH add "subject" --why "text" [--writes SCOPE]... [--blocked-by task-N]...
    python scripts/work-board.py --board PATH list [--open]
    python scripts/work-board.py --board PATH claim task-N --as NAME [--accept-overlap "who approved and why"]
    python scripts/work-board.py --board PATH submit task-N --as NAME --evidence "what the worker claims"
    python scripts/work-board.py --board PATH verify task-N --as NAME --cmd "command whose exit code decides"
    python scripts/work-board.py --board PATH fail task-N --as NAME --reason "text"
    python scripts/work-board.py --board PATH show task-N

Scopes are strings compared by path prefix: repo:<repo>/<path>, branch:<name>, k3:<dir>, port:<host>:<n>.
A claim is refused while its write scopes overlap an active task of another owner, and a task is completed only
by a verification command run by someone other than its owner. The board is a shared record: it can refuse only
sessions that use it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

_SA_PATH = Path(__file__).resolve().parents[1] / "clover-ai-system" / "studio" / "clover" / "superagent_jev_dory.py"
_SPEC = importlib.util.spec_from_file_location("superagent_jev_dory", _SA_PATH)
_SA = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _SA  # dataclasses resolves the module through sys.modules
_SPEC.loader.exec_module(_SA)
CloverSuperAgent = _SA.CloverSuperAgent
scopes_overlap = _SA._scopes_overlap

ACTIVE = tuple(sorted(_SA.ACTIVE_WRITE_SCOPE_STATUSES))
LOCK_WAIT_S = 30.0
STALE_LOCK_S = 120.0
OUTPUT_TAIL = 2000


class BoardError(Exception):
    """A refused change: the message says why, and nothing was written."""


@contextmanager
def board_lock(board: Path, wait_s: float | None = None):
    lock = board.with_name(board.name + ".lock")
    board.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + (LOCK_WAIT_S if wait_s is None else wait_s)
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError) as exc:
            # Windows reports a lock file that is still being deleted as PermissionError.
            if time.monotonic() > deadline:
                try:
                    age = time.time() - lock.stat().st_mtime
                except FileNotFoundError:
                    raise BoardError(f"cannot create the lock file {lock}: {exc}") from exc
                hint = (f"; it is {age:.0f} s old, so its holder may have died: remove it only after checking"
                        if age > STALE_LOCK_S else "")
                raise BoardError(f"board is locked by another session ({lock}){hint}") from exc
            time.sleep(0.02)
            continue
        try:
            os.write(fd, json.dumps({"pid": os.getpid(), "since": time.time()}).encode())
        finally:
            os.close(fd)
        break
    try:
        yield
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def _load(board: Path):
    return CloverSuperAgent(storage_path=board)


def _view(sa, task_id: str) -> dict:
    v = asdict(sa.get_task_view(task_id))
    rec = sa.tasks[task_id]
    v["candidate_output"] = rec.candidate_output
    v["failure_reason"] = rec.failure_reason
    return v


def _task(sa, task_id: str):
    if task_id not in sa.tasks:
        raise BoardError(f"no such task: {task_id}")
    return sa.tasks[task_id]


def overlapping(sa, task_id: str, owner: str) -> list[str]:
    """Active tasks of other owners whose write scopes overlap this task's."""
    cur = sa.tasks[task_id]
    hits = []
    for other in sa.tasks.values():
        if other.id == cur.id or other.status not in ACTIVE or other.owner_id in (None, owner):
            continue
        if any(scopes_overlap(a, b) for a in cur.write_scopes for b in other.write_scopes):
            hits.append(f"{other.id} ({other.owner_id}: {', '.join(other.write_scopes)})")
    return hits


def add(board: Path, subject: str, why: str, writes=(), blocked_by=(), owner=None) -> dict:
    with board_lock(board):
        sa = _load(board)
        try:
            t = sa.create_task(subject, why, blocked_by=list(blocked_by), write_scopes=list(writes), owner_id=owner)
        except ValueError as exc:
            raise BoardError(str(exc)) from exc
        return _view(sa, t.id)


def claim(board: Path, task_id: str, name: str, accept_overlap: str | None = None) -> dict:
    with board_lock(board):
        sa = _load(board)
        cur = _task(sa, task_id)
        if cur.status not in ("created", "routed"):
            raise BoardError(f"{task_id} is {cur.status} (owner {cur.owner_id}); only created or routed tasks can be claimed")
        if cur.owner_id not in (None, name):
            raise BoardError(f"{task_id} is assigned to {cur.owner_id}")
        hits = overlapping(sa, task_id, name)
        if hits and not accept_overlap:
            raise BoardError(f"{task_id} writes where active work already writes: {'; '.join(hits)}")
        try:
            v = sa.transition_task(task_id, cur.revision, "running", owner_id=name)
        except ValueError as exc:
            raise BoardError(str(exc)) from exc
        if hits:
            sa._append_event("board/overlap-accepted",
                             {"task_id": task_id, "by": name, "overlaps": hits, "approval": accept_overlap},
                             ignorable=True)
        return _view(sa, v.id)


def submit(board: Path, task_id: str, name: str, evidence: str) -> dict:
    with board_lock(board):
        sa = _load(board)
        cur = _task(sa, task_id)
        if cur.status != "running" or cur.owner_id != name:
            raise BoardError(f"{task_id} is {cur.status} owned by {cur.owner_id}; only its running owner can submit it")
        v = sa.transition_task(task_id, cur.revision, "verifying",
                               candidate_output={"claim": evidence, "by": name, "at": time.time()})
        return _view(sa, v.id)


def verify(board: Path, task_id: str, name: str, cmd: str, timeout_s: float = 1800.0) -> dict:
    with board_lock(board):
        sa = _load(board)
        cur = _task(sa, task_id)
        if cur.status != "verifying":
            raise BoardError(f"{task_id} is {cur.status}; it must be submitted before it can be verified")
        if name == cur.owner_id:
            raise BoardError(f"{name} owns {task_id}; a worker cannot verify its own task")
        revision = cur.revision
    # The check runs outside the lock so a long test run does not block other sessions.
    t0 = time.time()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout_s,
                           stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
        code, out = p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        code, out = None, f"timed out after {timeout_s:.0f} s"
    evidence = {"checked": "command", "verifier": name, "cmd": cmd, "exit_code": code,
                "seconds": round(time.time() - t0, 1), "output_tail": out[-OUTPUT_TAIL:], "passed": code == 0}
    if code != 0:
        evidence["reason"] = f"verification command exited {code}"
    with board_lock(board):
        sa = _load(board)
        try:
            v = sa.verify_and_complete_task(task_id, revision, verifier_fn=lambda _out: (code == 0, evidence))
        except ValueError as exc:
            raise BoardError(f"{exc} (the task changed while the check ran; nothing recorded)") from exc
        return _view(sa, v.id)


def fail(board: Path, task_id: str, name: str, reason: str) -> dict:
    with board_lock(board):
        sa = _load(board)
        cur = _task(sa, task_id)
        if cur.status in ("completed", "failed"):
            raise BoardError(f"{task_id} is already {cur.status}")
        v = sa.transition_task(task_id, cur.revision, "failed", failure_reason=f"{name}: {reason}")
        return _view(sa, v.id)


def listing(board: Path, open_only: bool = False) -> list[dict]:
    with board_lock(board):
        sa = _load(board)
        return [_view(sa, tid) for tid, t in sa.tasks.items()
                if not open_only or t.status not in ("completed", "failed")]


def show(board: Path, task_id: str) -> dict:
    with board_lock(board):
        sa = _load(board)
        _task(sa, task_id)
        return _view(sa, task_id)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--board", required=True, type=Path, help="the board file (JSON lines)")
    sub = ap.add_subparsers(dest="action", required=True)
    a = sub.add_parser("add")
    a.add_argument("subject")
    a.add_argument("--why", required=True)
    a.add_argument("--writes", action="append", default=[])
    a.add_argument("--blocked-by", action="append", default=[])
    a.add_argument("--owner")
    ls = sub.add_parser("list")
    ls.add_argument("--open", action="store_true")
    for name in ("claim", "submit", "verify", "fail", "show"):
        p = sub.add_parser(name)
        p.add_argument("task")
        if name != "show":
            p.add_argument("--as", dest="name", required=True)
    sub.choices["claim"].add_argument("--accept-overlap")
    sub.choices["submit"].add_argument("--evidence", required=True)
    sub.choices["verify"].add_argument("--cmd", required=True)
    sub.choices["fail"].add_argument("--reason", required=True)
    args = ap.parse_args(argv)
    try:
        if args.action == "add":
            out = add(args.board, args.subject, args.why, args.writes, args.blocked_by, args.owner)
        elif args.action == "list":
            out = listing(args.board, args.open)
        elif args.action == "claim":
            out = claim(args.board, args.task, args.name, args.accept_overlap)
        elif args.action == "submit":
            out = submit(args.board, args.task, args.name, args.evidence)
        elif args.action == "verify":
            out = verify(args.board, args.task, args.name, args.cmd)
        elif args.action == "fail":
            out = fail(args.board, args.task, args.name, args.reason)
        else:
            out = show(args.board, args.task)
    except BoardError as exc:
        print(json.dumps({"refused": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1, default=str))
    if args.action == "verify":
        return 0 if out.get("status") == "completed" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
