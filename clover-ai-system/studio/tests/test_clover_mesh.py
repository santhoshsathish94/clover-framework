"""Clover Personal Mesh: per-device event logs + sync (no model, no engine). Each check states what must hold.
The first check is the case where today's GitHub sync (git merge -X ours) loses a message: here all must survive.
Usage: python tests/test_clover_mesh.py"""
import random
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "clover"))
import clover_events as E  # noqa: E402
import clover_sync as S  # noqa: E402


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    return bool(cond)


def texts(events_dir, session="s1"):
    return [m["text"] for m in E.materialize(E.read_all(events_dir))["sessions"].get(session, [])]


def state(events_dir):
    return E.materialize(E.read_all(events_dir))


def scenario(root, sync_fn):
    """Laptop and phone share message 1, then each adds one offline, then they sync through the CPU server."""
    lap, ph, srv = root / "laptop", root / "phone", root / "server"
    L, P = E.EventLog(lap, "laptop"), E.EventLog(ph, "phone")
    L.message("s1", "user", "My daughter's name is Asha.")
    sync_fn(lap, srv)
    sync_fn(ph, srv)
    P.refresh()
    L.message("s1", "user", "I moved to Pune last week.")
    P.message("s1", "user", "Remember: I am allergic to peanuts.")
    for d in (lap, ph, lap):
        sync_fn(d, srv)
    return lap, ph, srv


def broken_sync(a, b):
    """A sync that copies only whole missing files (never the new tail of a log): it must make the checks fail."""
    for x, y in ((a, b), (b, a)):
        for fp in Path(x).glob("*/*.jsonl"):
            dst = Path(y) / fp.relative_to(x)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(fp, dst)
    return {}


ok = True
tmp = Path(tempfile.mkdtemp(prefix="clover-mesh-"))
WANT = ["My daughter's name is Asha.", "I moved to Pune last week.", "Remember: I am allergic to peanuts."]

lap, ph, srv = scenario(tmp / "real", S.sync)
ok &= check("offline messages from laptop and phone: every replica keeps all 3, in one order",
            texts(lap) == texts(ph) == texts(srv) and sorted(texts(lap)) == sorted(WANT) and len(texts(lap)) == 3)
ok &= check("the three replicas materialize the identical state (same digest)",
            len({E.digest(state(d)) for d in (lap, ph, srv)}) == 1)
lap2, ph2, _ = scenario(tmp / "broken", broken_sync)
ok &= check("control: a sync that skips the new tail of a log loses messages, and this test sees it",
            len(texts(lap2)) < 3 or len(texts(ph2)) < 3)

# Four replicas, many events, random sync orders: all orders must end in the same state.
digests = set()
for seed in range(5):
    rnd = random.Random(seed)
    root = tmp / f"four-{seed}"
    names = ["phone", "laptop", "gpu", "cpu"]
    logs = {n: E.EventLog(root / n, n) for n in names}
    for step in range(40):
        n = rnd.choice(names)
        logs[n].refresh()
        if rnd.random() < 0.6:
            logs[n].message(f"s{rnd.randint(1, 3)}", "user", f"{n} says {step}")
        else:
            logs[n].put(f"k{rnd.randint(1, 4)}", f"{n}-{step}")
        if rnd.random() < 0.4:
            a, b = rnd.sample(names, 2)
            S.sync(root / a, root / b)
    for _ in range(2):  # two full rounds bring every replica level
        for a in names:
            for b in names:
                if a < b:
                    S.sync(root / a, root / b)
    finals = {E.digest(state(root / n)) for n in names}
    ok &= check(f"seed {seed}: 4 replicas, 40 events, random sync order -> one identical state", len(finals) == 1)
    digests |= finals
    msgs = sum(len(v) for v in state(root / "phone")["sessions"].values())
    expected = sum(1 for n in names for ev in E.read_all(root / n) if ev["device"] == n and ev["kind"] == "message")
    ok &= check(f"seed {seed}: no message lost ({msgs} materialized = {expected} written)", msgs == expected)

# Memory: a causal update wins everywhere; concurrent updates become a visible conflict until resolved.
root = tmp / "memory"
L, P = E.EventLog(root / "laptop", "laptop"), E.EventLog(root / "phone", "phone")
L.put("home_city", "Chennai")
S.sync(root / "laptop", root / "phone")
P.refresh()
P.put("home_city", "Pune")
S.sync(root / "laptop", root / "phone")
m = state(root / "laptop")["memory"]["home_city"]
ok &= check("an update made after seeing the old value replaces it everywhere, no conflict",
            m["value"] == "Pune" and "conflict" not in m and state(root / "phone")["memory"]["home_city"] == m)
L.refresh()
L.put("diet", "vegetarian")
P.put("diet", "vegan")  # the phone has not seen the laptop's value
S.sync(root / "laptop", root / "phone")
ml, mp = state(root / "laptop")["memory"]["diet"], state(root / "phone")["memory"]["diet"]
ok &= check("two offline edits of one memory: both values kept as a visible conflict, same on both replicas",
            ml == mp and sorted((ml.get("conflict") or {}).values()) == ["vegan", "vegetarian"])
L.refresh()
L.put("diet", "vegan")  # the user settles it on the laptop after seeing both
S.sync(root / "laptop", root / "phone")
md = state(root / "phone")["memory"]["diet"]
ok &= check("an edit made after seeing the conflict resolves it on every replica",
            md["value"] == "vegan" and "conflict" not in md and state(root / "laptop")["memory"]["diet"] == md)
P.refresh()
P.retire("home_city")
S.sync(root / "laptop", root / "phone")
ok &= check("retiring a memory on one device retires it everywhere",
            state(root / "laptop")["memory"]["home_city"]["retired"] is True)

# A write cut short by a crash is not an event: readers skip it, sync does not copy it, the writer repairs it.
root = tmp / "torn"
L = E.EventLog(root / "laptop", "laptop")
L.message("s1", "user", "complete line")
fp = next((root / "laptop" / "laptop").glob("*.jsonl"))
with open(fp, "ab") as f:
    f.write(b'{"id": "laptop:2", "device": "lap')
try:
    torn_ok = texts(root / "laptop") == ["complete line"]
except ValueError:  # a reader that takes the torn line as an event finds it damaged
    torn_ok = False
ok &= check("a torn last line is ignored by readers", torn_ok)
S.sync(root / "laptop", root / "other")
ok &= check("sync does not copy a torn line", (root / "other" / "laptop" / fp.name).read_bytes().endswith(b"}\n"))
L2 = E.EventLog(root / "laptop", "laptop")
L2.message("s1", "user", "after the crash")
ok &= check("the writer drops the torn line on restart and continues the sequence",
            texts(root / "laptop") == ["complete line", "after the crash"] and L2.seq == 2)

# A log rewritten on one replica (e.g. restored from an old backup) is reported and never merged or overwritten.
root = tmp / "diverged"
L = E.EventLog(root / "a", "laptop")
L.message("s1", "user", "one")
S.sync(root / "a", root / "b")
(root / "b" / "laptop" / fp.name).write_text('{"id": "laptop:1", "device": "laptop", "seq": 1, "lamport": 1, '
                                              '"time": "x", "kind": "message", "data": {"session": "s1", "role": '
                                              '"user", "text": "rewritten"}}\n', encoding="utf-8")
before = [(root / d / "laptop" / fp.name).read_bytes() for d in ("a", "b")]
rep = S.sync(root / "a", root / "b")
ok &= check("two different versions of one device's log: reported as diverged, both files left untouched",
            rep["diverged"] == [f"laptop/{fp.name}"]
            and [(root / d / "laptop" / fp.name).read_bytes() for d in ("a", "b")] == before)
try:
    E.read_all(root / "c" if False else root / "b")
    shutil.copyfile(root / "a" / "laptop" / fp.name, root / "b" / "laptop" / "other-month.jsonl")
    E.read_all(root / "b")
    collided = False
except ValueError as exc:
    collided = "two different versions" in str(exc)
ok &= check("one event id with two different contents is refused, never silently dropped", collided)

shutil.rmtree(tmp, ignore_errors=True)
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
