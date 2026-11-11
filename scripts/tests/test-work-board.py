import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


MODULE = Path(__file__).resolve().parents[1] / "work-board.py"
_spec = importlib.util.spec_from_file_location("work_board", MODULE)
wb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wb)

PY = f'"{sys.executable}"'


def py_cmd(code):
    """A shell command that runs `code` (no double quotes inside) with this interpreter."""
    return f'{PY} -c "{code}"'


# One session in its own process: loads the board module, waits at a shared gate so all sessions start together,
# then adds tasks or claims task-1. Mode "plain" uses CloverSuperAgent directly (the control); "nolock" is the
# board with its lock removed (the liveness probe).
CHILD = r"""
import contextlib, importlib.util, json, sys, time
from pathlib import Path
module, mode, op, board, gate, ready, me, count = sys.argv[1:9]
board, gate, ready, count = Path(board), Path(gate), Path(ready), int(count)
spec = importlib.util.spec_from_file_location("work_board", module)
wb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wb)
if mode == "nolock":
    wb.board_lock = lambda *a, **k: contextlib.nullcontext()
plain = wb.CloverSuperAgent(storage_path=board) if mode == "plain" else None
ready.write_text("ready")
while not gate.exists():
    time.sleep(0.001)
out = []
for i in range(count):
    try:
        if plain is not None:
            out.append(plain.create_task(f"{me}-{i}", "control").id)
        elif op == "add":
            out.append(wb.add(board, f"{me}-{i}", "concurrency")["id"])
        else:
            out.append(wb.claim(board, "task-1", me)["owner_id"])
    except (wb.BoardError, ValueError) as exc:
        out.append("refused: " + str(exc))
print(json.dumps(out))
"""


class BoardCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.board = self.dir / "goal.jsonl"

    def tearDown(self):
        self._tmp.cleanup()

    def lines(self, board=None):
        board = board or self.board
        return board.read_text(encoding="utf-8").splitlines() if board.exists() else []

    def refused(self, fn, *args, contains, **kwargs):
        before = self.lines()
        with self.assertRaises(wb.BoardError) as ctx:
            fn(self.board, *args, **kwargs)
        self.assertIn(contains, str(ctx.exception))
        self.assertEqual(self.lines(), before, "a refused change must write nothing")
        self.assertFalse(self.board.with_name(self.board.name + ".lock").exists())

    def submitted(self, subject="task", owner="worker", **add_kwargs):
        task_id = wb.add(self.board, subject, "why", **add_kwargs)["id"]
        wb.claim(self.board, task_id, owner)
        wb.submit(self.board, task_id, owner, "done")
        return task_id


class WorkBoardLifecycle(BoardCase):
    def test_worker_and_separate_verifier_complete_a_task_and_unblock_its_dependent(self):
        first = wb.add(self.board, "build the apps", "the release needs them", writes=["repo:clover/apps"])
        self.assertEqual((first["id"], first["status"]), ("task-1", "created"))
        second = wb.add(self.board, "write release notes", "after the build", blocked_by=["task-1"], owner="writer")
        self.assertEqual((second["status"], second["ready"]), ("created", False))
        self.refused(wb.claim, "task-2", "writer", contains="TEAM_TASK_BLOCKED")

        self.assertEqual(wb.claim(self.board, "task-1", "builder")["status"], "running")
        sub = wb.submit(self.board, "task-1", "builder", "apps built")
        self.assertEqual((sub["status"], sub["candidate_output"]["claim"]), ("verifying", "apps built"))

        done = wb.verify(self.board, "task-1", "checker", py_cmd("print('checked-ok')"))
        self.assertEqual(done["status"], "completed")
        evidence = done["verification_evidence"]
        self.assertEqual((evidence["verifier"], evidence["exit_code"], evidence["passed"]), ("checker", 0, True))
        self.assertIn("checked-ok", evidence["output_tail"])

        second = wb.show(self.board, "task-2")
        self.assertEqual((second["status"], second["owner_id"], second["ready"]), ("routed", "writer", True))
        self.assertEqual(wb.claim(self.board, "task-2", "writer")["status"], "running")

    def test_owner_cannot_verify_own_task(self):
        task_id = self.submitted(owner="worker")
        self.refused(wb.verify, task_id, "worker", py_cmd("print(1)"), contains="cannot verify its own task")

    def test_a_failing_check_fails_the_task(self):
        task_id = self.submitted()
        out = wb.verify(self.board, task_id, "checker", py_cmd("raise SystemExit(3)"))
        self.assertEqual(out["status"], "failed")
        self.assertEqual(out["verification_evidence"]["exit_code"], 3)
        self.assertEqual(out["failure_reason"], "verification command exited 3")

    def test_only_a_running_owner_submits_and_only_submitted_tasks_are_verified(self):
        wb.add(self.board, "task", "why")
        self.refused(wb.verify, "task-1", "checker", py_cmd("print(1)"), contains="must be submitted")
        wb.claim(self.board, "task-1", "worker")
        self.refused(wb.submit, "task-1", "intruder", "done", contains="only its running owner")
        self.refused(wb.verify, "task-1", "checker", py_cmd("print(1)"), contains="must be submitted")

    def test_claim_respects_assignment_status_and_existence(self):
        self.assertEqual(wb.add(self.board, "task", "why", owner="alice")["status"], "routed")
        self.refused(wb.claim, "task-1", "bob", contains="assigned to alice")
        wb.claim(self.board, "task-1", "alice")
        self.refused(wb.claim, "task-1", "alice", contains="is running")
        self.refused(wb.claim, "task-9", "alice", contains="no such task")
        self.refused(wb.add, "late", "why", blocked_by=["task-9"], contains="TEAM_TASK_NOT_FOUND")

    def test_overlapping_write_scopes_of_another_owner_are_refused_unless_accepted(self):
        wb.add(self.board, "edit scripts", "why", writes=["repo:clover/scripts"])
        wb.claim(self.board, "task-1", "alice")
        wb.add(self.board, "edit one script", "why", writes=["repo:clover/scripts/work-board.py"])
        self.refused(wb.claim, "task-2", "bob", contains="task-1 (alice")
        wb.add(self.board, "edit the site", "why", writes=["repo:clover/site"])
        self.assertEqual(wb.claim(self.board, "task-3", "bob")["status"], "running")
        wb.add(self.board, "more of alice's work", "why", writes=["repo:clover/scripts/x.py"])
        self.assertEqual(wb.claim(self.board, "task-4", "alice")["status"], "running")

        out = wb.claim(self.board, "task-2", "bob", accept_overlap="human: separate functions")
        self.assertEqual((out["status"], out["owner_id"]), ("running", "bob"))
        accepted = [json.loads(line) for line in self.lines() if '"board/overlap-accepted"' in line]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]["data"]["approval"], "human: separate functions")
        self.assertEqual(len(accepted[0]["data"]["overlaps"]), 1)

    def test_a_scope_is_held_until_the_task_is_verified(self):
        wb.add(self.board, "deploy", "why", writes=["k3:/opt/clover-k3/web"])
        wb.claim(self.board, "task-1", "alice")
        wb.add(self.board, "redeploy", "why", writes=["k3:/opt/clover-k3/web"])
        self.refused(wb.claim, "task-2", "bob", contains="task-1")
        wb.submit(self.board, "task-1", "alice", "deployed")
        self.refused(wb.claim, "task-2", "bob", contains="task-1")
        wb.verify(self.board, "task-1", "carol", py_cmd("print(1)"))
        self.assertEqual(wb.claim(self.board, "task-2", "bob")["status"], "running")

    def test_a_task_changed_by_another_process_while_its_check_runs_is_not_recorded(self):
        task_id = self.submitted(owner="worker")
        withdraw = f'{PY} "{MODULE}" --board "{self.board}" fail {task_id} --as worker --reason withdrawn'
        with self.assertRaises(wb.BoardError) as ctx:
            wb.verify(self.board, task_id, "checker", withdraw)
        self.assertIn("TEAM_TASK_STALE_REVISION", str(ctx.exception))
        task = wb.show(self.board, task_id)
        self.assertEqual((task["status"], task["failure_reason"]), ("failed", "worker: withdrawn"))
        self.assertIsNone(task["verification_evidence"])

    def test_an_old_lock_is_reported_and_left_in_place(self):
        lock = self.board.with_name(self.board.name + ".lock")
        lock.write_text("{}")
        old = time.time() - wb.STALE_LOCK_S - 60
        os.utime(lock, (old, old))
        with mock.patch.object(wb, "LOCK_WAIT_S", 0.2):
            with self.assertRaises(wb.BoardError) as ctx:
                wb.add(self.board, "task", "why")
            self.assertIn("holder may have died", str(ctx.exception))
            self.assertTrue(lock.exists())
            self.assertFalse(self.board.exists())
            os.utime(lock, None)
            with self.assertRaises(wb.BoardError) as ctx:
                wb.add(self.board, "task", "why")
            self.assertNotIn("holder may have died", str(ctx.exception))

    def test_command_line_exit_codes(self):
        def run(*args):
            return subprocess.run([sys.executable, str(MODULE), "--board", str(self.board), *args],
                                  capture_output=True, text=True)

        r = run("add", "task", "--why", "why")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["id"], "task-1")
        self.assertEqual(run("claim", "task-1", "--as", "worker").returncode, 0)
        r = run("claim", "task-1", "--as", "other")
        self.assertEqual(r.returncode, 2)
        self.assertIn("refused", json.loads(r.stderr))
        self.assertEqual(run("submit", "task-1", "--as", "worker", "--evidence", "done").returncode, 0)
        r = run("verify", "task-1", "--as", "checker", "--cmd", py_cmd("raise SystemExit(4)"))
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertEqual(json.loads(r.stdout)["verification_evidence"]["exit_code"], 4)


class WorkBoardProcesses(BoardCase):
    def run_children(self, mode, op, n, count, board=None):
        board = board or self.board
        gate = board.with_name(board.name + ".gate")
        procs = []
        try:
            for i in range(n):
                ready = board.with_name(f"{board.name}.ready-{i}")
                args = [sys.executable, "-c", CHILD, str(MODULE), mode, op, str(board), str(gate), str(ready),
                        f"w{i}", str(count)]
                procs.append((ready, subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                                      text=True)))
            deadline = time.monotonic() + 60
            while not all(ready.exists() for ready, _ in procs):
                exited = [p for _, p in procs if p.poll() is not None]
                if exited:
                    self.fail(f"a session exited before the start: {exited[0].communicate()[1]}")
                if time.monotonic() > deadline:
                    self.fail("sessions were not ready within 60 s")
                time.sleep(0.01)
            gate.write_text("go")
            results = []
            for _, p in procs:
                out, err = p.communicate(timeout=180)
                results.append((p.returncode, out, err))
            return results
        finally:
            for _, p in procs:
                if p.poll() is None:
                    p.kill()
                    p.communicate()

    def outputs(self, results):
        out = []
        for code, stdout, stderr in results:
            self.assertEqual(code, 0, stderr)
            out += json.loads(stdout)
        return out

    def replayed_tasks(self, board):
        try:
            return len(wb.CloverSuperAgent(storage_path=board).tasks)
        except (ValueError, KeyError, TypeError):  # unlocked appends can also interleave inside a line
            return None

    def test_parallel_adds_from_separate_processes_get_unique_ids_and_lose_nothing(self):
        n, count = 8, 15
        ids = self.outputs(self.run_children("lock", "add", n, count))
        self.assertEqual(len(ids), n * count)
        self.assertEqual(set(ids), {f"task-{k}" for k in range(1, n * count + 1)})
        events = [json.loads(line) for line in self.lines()]
        self.assertEqual([e["seq"] for e in events], list(range(n * count)))
        subjects = {t.subject for t in wb.CloverSuperAgent(storage_path=self.board).tasks.values()}
        self.assertEqual(subjects, {f"w{i}-{j}" for i in range(n) for j in range(count)})

    def test_control_plain_superagent_in_separate_processes_duplicates_ids_and_loses_tasks(self):
        n, count = 8, 15
        ids = self.outputs(self.run_children("plain", "add", n, count))
        self.assertEqual(len(set(ids)), count, "each process numbered its own tasks from task-1")
        self.assertNotEqual(self.replayed_tasks(self.board), n * count)

    def test_control_re_reading_without_the_lock_is_not_enough(self):
        session_one = wb.CloverSuperAgent(storage_path=self.board)
        session_two = wb.CloverSuperAgent(storage_path=self.board)
        a = session_one.create_task("from session one", "why")
        b = session_two.create_task("from session two", "why")
        self.assertEqual(a.id, b.id)
        self.assertEqual(len(wb.CloverSuperAgent(storage_path=self.board).tasks), 1)

    def test_parallel_claims_from_separate_processes_have_exactly_one_winner(self):
        wb.add(self.board, "one task", "why")
        outcomes = self.outputs(self.run_children("lock", "claim", 8, 1))
        winners = [o for o in outcomes if not o.startswith("refused")]
        self.assertEqual(len(winners), 1, outcomes)
        task = wb.show(self.board, "task-1")
        self.assertEqual((task["owner_id"], task["status"], task["revision"]), (winners[0], "running", 2))
        self.assertEqual(len(self.lines()), 2)

    @unittest.skipUnless(os.environ.get("WORK_BOARD_LIVENESS") == "1",
                         "liveness probe: set WORK_BOARD_LIVENESS=1 to run the process checks without the lock")
    def test_liveness_the_process_checks_catch_a_board_without_its_lock(self):
        trials = []
        for trial in range(5):
            adds = self.dir / f"adds-{trial}" / "goal.jsonl"
            claims = self.dir / f"claims-{trial}" / "goal.jsonl"
            adds.parent.mkdir()
            claims.parent.mkdir()
            n, count = 8, 25
            results = self.run_children("nolock", "add", n, count, adds)
            crashed = sum(1 for code, _, _ in results if code != 0)
            ids = [i for code, out, _ in results if code == 0 for i in json.loads(out) if not i.startswith("refused")]
            wb.add(claims, "one task", "why")
            claim_results = self.run_children("nolock", "claim", n, 1, claims)
            winners = [o for code, out, _ in claim_results if code == 0
                       for o in json.loads(out) if not o.startswith("refused")]
            trials.append({"crashed": crashed, "unique_ids": len(set(ids)), "expected": n * count,
                           "replayed": self.replayed_tasks(adds), "claim_winners": len(winners)})
        print("\nliveness without the lock: " + json.dumps(trials), file=sys.stderr)
        broken = [t for t in trials if t["crashed"] or t["unique_ids"] != t["expected"]
                  or t["replayed"] != t["expected"] or t["claim_winners"] != 1]
        self.assertTrue(broken, f"no trial showed a defect without the lock: {trials}")


if __name__ == "__main__":
    unittest.main()
