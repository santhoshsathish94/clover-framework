"""Multi-Agent GPU Constellation Orchestrator (`multi_agent_constellation.py`).

Grounded in Clover `AGENTS.md` (§§4, 5, 6, 8, 9), Clover Phases `S0–S7`, Anthropic's Multi-Agent
Research System, Google's Scaling Science (`arXiv:2512.08296`), and Berkeley MAST (`arXiv:2503.13657`):

Implements the deterministic `0B` 3-Topology Dispatch Rule across a Multi-GPU Host
(e.g. `4× RTX 4090`: `GPUs 0, 1, 2` Brain Workers + `GPU 3` Dedicated Vision/Audio Senses):
  - **Topology `A` (`single_sticky`)**: Coherent focus on `:8790` sticky prefix-affinity gateway
    for Q&A, `/math`, `0B` tools, package installs, or initial exploration.
  - **Topology `B` (`parallel_candidates_verified`)**: When an executable verifier (`pristine_tests`
    or `oracle_fn`) exists, fans out up to `3` diverse candidate strategies in isolated `git worktree`s
    pinned to `GPU 0`, `GPU 1`, and `GPU 2` simultaneously, selecting the winner strictly by
    `(verified_pass, tests_ran, -diff_lines, -cycles, -gpu_idx)` — never majority voting! If no
    deterministic verifier exists and parallel solvers disagree, returns honest `DO_NOT_KNOW`.
  - **Topology `C` (`breadth_first_subagents`)**: When `>= 2` ready `todo.md` subtasks have pairwise
    disjoint `owned_paths` (touching zero shared manifests/lockfiles/protected paths) and explicit
    `verify_cmd`, executes up to `3` Subagents concurrently on `GPUs 0, 1, 2` in isolated `git worktree`s,
    verifies `git diff --name-only` stays inside `owned_paths`, merges in deterministic `todo_id`
    order, and runs pristine integration verification.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import contextvars
from dataclasses import dataclass, field
import json
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import subprocess
import threading
import time
from typing import Any, Callable, Sequence
import unicodedata
import weakref

from .agent_workspace import (
    QUIET_GIT,
    SAFE_GIT_FLAGS,
    AgentSandboxRunner,
    ScopedCustomToolManager,
    _chown_single_no_symlink,
    _ensure_linux_agent_user,
    build_workspace_tool_specs,
)
from .canary_ratchet import SystemMetricsLedger
from .coordinator_brain import (
    BrainStepRequest,
    BrainStepResponse,
    CloverCoordinatorBrain,
    CloverTodoStore,
    ToolSpec,
)

SHARED_MANIFEST_NAMES = frozenset(
    {
        "package.json",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "pyproject.toml",
        "poetry.lock",
        "uv.lock",
        "requirements.txt",
        "cargo.toml",
        "cargo.lock",
        "go.mod",
        "go.sum",
        "conftest.py",
        "pytest.ini",
        "context.md",
        "todo.md",
    }
)


def _norm_rel_path(p: str) -> str:
    folded = unicodedata.normalize("NFC", p.strip().replace("\\", "/")).lstrip("/").rstrip("/").lower()
    return PurePosixPath(folded).as_posix() if folded else ""


def paths_are_disjoint_and_safe(owned_sets: Sequence[Sequence[str]]) -> tuple[bool, str]:
    """Verify every subagent has non-empty, pairwise non-overlapping `owned_paths` touching zero shared manifests."""
    normalized_groups: list[list[str]] = []
    for grp in owned_sets:
        cleaned = [_norm_rel_path(x) for x in grp if _norm_rel_path(x) and _norm_rel_path(x) != "."]
        if not cleaned:
            return False, "Subagent has empty or root-wide owned_paths"
        for p in cleaned:
            parts = p.split("/")
            if ".." in parts:
                return False, f"Parent traversal in owned_path: {p}"
            if parts[0] in ("test", "tests", "spec", "specs", ".clover", ".venv", "venv", ".git"):
                return False, f"Protected directory in owned_path: {p}"
            if parts[-1] in SHARED_MANIFEST_NAMES:
                return False, f"Shared manifest/lockfile in owned_path: {p}"
        normalized_groups.append(cleaned)

    for i in range(len(normalized_groups)):
        for j in range(i + 1, len(normalized_groups)):
            for pa in normalized_groups[i]:
                for pb in normalized_groups[j]:
                    if pa == pb or pa.startswith(pb + "/") or pb.startswith(pa + "/"):
                        return False, f"Overlapping owned_paths between subagents: {pa!r} vs {pb!r}"
    return True, "ok"


@dataclass(frozen=True)
class SubagentTodoPlanItem:
    todo_id: str
    title: str
    description: str = ""
    depends_on: tuple[str, ...] = ()
    owned_paths: tuple[str, ...] = ()
    verify_cmd: str = ""


class TodoMetaSidecar:
    """Sidecar metadata store (`owned_paths`, `verify_cmd`, `gpu_worker`) paired with `CloverTodoStore`."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self._db_path = db_path
        self._mem_conn: sqlite3.Connection | None = (
            sqlite3.connect(":memory:", check_same_thread=False) if db_path == ":memory:" else None
        )
        if self._mem_conn is not None:
            weakref.finalize(self, self._mem_conn.close)
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS clover_todo_meta (
                    task_id TEXT NOT NULL,
                    todo_id TEXT NOT NULL,
                    owned_paths_json TEXT NOT NULL DEFAULT '[]',
                    assignee TEXT NOT NULL DEFAULT '',
                    gpu_worker INTEGER NOT NULL DEFAULT -1,
                    verify_cmd TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (task_id, todo_id)
                )
                """
            )

    def _conn(self) -> Any:
        if self._mem_conn is not None:
            return self._mem_conn
        return sqlite3.connect(self._db_path, timeout=15.0)

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None

    def load_two_pass_plan(
        self,
        todo_store: CloverTodoStore,
        task_id: str,
        items: Sequence[SubagentTodoPlanItem],
    ) -> list[dict[str, Any]]:
        """Two-pass load (`Opus Section 1`): insert all todos first, then wire `depends_on` & metadata!"""
        for it in items:
            todo_store.upsert(
                task_id=task_id,
                todo_id=it.todo_id,
                title=it.title,
                status="pending",
                description=it.description,
                depends_on=[],
            )
        for it in items:
            if it.depends_on:
                todo_store.upsert(
                    task_id=task_id,
                    todo_id=it.todo_id,
                    depends_on=list(it.depends_on),
                )
            self.set_meta(
                task_id,
                it.todo_id,
                owned_paths=list(it.owned_paths),
                verify_cmd=it.verify_cmd,
            )
        return self.get_ready_enriched_todos(todo_store, task_id)

    def set_meta(
        self,
        task_id: str,
        todo_id: str,
        *,
        owned_paths: list[str] | None = None,
        assignee: str = "",
        gpu_worker: int = -1,
        verify_cmd: str = "",
    ) -> None:
        with self._lock:
            conn = self._conn()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO clover_todo_meta (task_id, todo_id, owned_paths_json, assignee, gpu_worker, verify_cmd)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(task_id, todo_id) DO UPDATE SET
                            owned_paths_json=excluded.owned_paths_json,
                            assignee=excluded.assignee,
                            gpu_worker=excluded.gpu_worker,
                            verify_cmd=excluded.verify_cmd
                        """,
                        (
                            task_id,
                            todo_id,
                            json.dumps(owned_paths or []),
                            assignee,
                            int(gpu_worker),
                            verify_cmd,
                        ),
                    )
            finally:
                if self._mem_conn is None:
                    conn.close()

    def get_meta(self, task_id: str, todo_id: str) -> dict[str, Any]:
        with self._lock:
            conn = self._conn()
            try:
                row = conn.execute(
                    "SELECT owned_paths_json, assignee, gpu_worker, verify_cmd FROM clover_todo_meta WHERE task_id=? AND todo_id=?",
                    (task_id, todo_id),
                ).fetchone()
            finally:
                if self._mem_conn is None:
                    conn.close()
        if not row:
            return {"owned_paths": [], "assignee": "", "gpu_worker": -1, "verify_cmd": ""}
        return {
            "owned_paths": json.loads(row[0] or "[]"),
            "assignee": str(row[1]),
            "gpu_worker": int(row[2]),
            "verify_cmd": str(row[3]),
        }

    def get_ready_enriched_todos(self, todo_store: CloverTodoStore, task_id: str) -> list[dict[str, Any]]:
        ready = [
            it
            for it in todo_store.list_todos(task_id).get("todos", [])
            if it.get("ready")
        ]
        enriched: list[dict[str, Any]] = []
        for rt in ready:
            meta = self.get_meta(task_id, rt["todo_id"])
            enriched.append({**rt, **meta})
        return enriched


def decide_constellation_topology_0b(
    *,
    healthy_brain_gpus: int,
    goal: str,
    ready_todos: Sequence[dict[str, Any]] = (),
    has_executable_verifier: bool = False,
    prior_cycle_failed: bool = False,
    force_parallel_candidates: bool = False,
) -> dict[str, Any]:
    """Exact `0B` topology decision rule (`Google arXiv:2512.08296` + `Opus Section 3`)."""
    g_low = goal.strip().lower()
    if healthy_brain_gpus < 2:
        return {"topology": "A", "mode": "single_sticky", "reason": "fewer_than_2_brain_gpus"}

    if any(g_low.startswith(p) for p in ("/math ", "/forecast ", "/pi", "/ast ")):
        return {"topology": "A", "mode": "single_sticky", "reason": "deterministic_0b_slash_tool"}

    # Check Topology C: >= 2 ready todos with pairwise disjoint owned_paths & explicit verify_cmd
    eligible_c = [
        t
        for t in ready_todos
        if t.get("owned_paths") and str(t.get("verify_cmd", "")).strip()
    ]
    if len(eligible_c) >= 2:
        disjoint_ok, disjoint_msg = paths_are_disjoint_and_safe([t["owned_paths"] for t in eligible_c])
        if disjoint_ok:
            return {
                "topology": "C",
                "mode": "breadth_first_subagents",
                "worker_count": min(len(eligible_c), healthy_brain_gpus, 3),
                "ready_todo_ids": [t["todo_id"] for t in eligible_c[: min(len(eligible_c), healthy_brain_gpus, 3)]],
                "reason": "independent_disjoint_ready_todos",
            }

    # Check Topology B: single target + trusted executable verifier + (escalated failure OR explicit parallel verification)
    if has_executable_verifier and (prior_cycle_failed or force_parallel_candidates):
        return {
            "topology": "B",
            "mode": "parallel_candidates_verified",
            "worker_count": min(healthy_brain_gpus, 3),
            "reason": "executable_verifier_parallel_candidates",
        }

    return {"topology": "A", "mode": "single_sticky", "reason": "coherent_single_agent_default"}


def _run_safe_git(repo_dir: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    git_bin = shutil.which("git")
    if not git_bin:
        raise RuntimeError("git is required for isolated worktree execution")
    dot_git = repo_dir / ".git"
    if dot_git.is_symlink():
        raise PermissionError(f"Refusing to run git when .git is a symlink: {dot_git}")
    is_win = subprocess.os.name == "nt"
    env = {
        "PATH": subprocess.os.environ.get("PATH", "") if is_win else "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(repo_dir),
        "GIT_CONFIG_GLOBAL": "NUL" if is_win else "/dev/null",
        **QUIET_GIT,
    }
    if is_win:
        for k in ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "USERPROFILE"):
            if k in subprocess.os.environ:
                env[k] = subprocess.os.environ[k]
    run_kwargs: dict[str, Any] = {}
    git_flags: list[str] = [*SAFE_GIT_FLAGS, "-c", f"safe.directory={repo_dir.resolve().as_posix()}"]
    # Never run `git` as root on an agent-writable repo (prevents `.git/config` filter privilege escalation).
    if not is_win and hasattr(subprocess.os, "geteuid") and subprocess.os.geteuid() == 0:
        uid_gid = _ensure_linux_agent_user()
        _chown_single_no_symlink(repo_dir, uid_gid)
        run_kwargs["user"] = uid_gid[0]
        run_kwargs["group"] = uid_gid[1]
        run_kwargs["extra_groups"] = []
    return subprocess.run(
        [git_bin, *git_flags, *args],
        cwd=str(repo_dir),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
        **run_kwargs,
    )


def _prepare_agent_owned_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if subprocess.os.name != "nt" and hasattr(subprocess.os, "geteuid") and subprocess.os.geteuid() == 0:
        _chown_single_no_symlink(path, _ensure_linux_agent_user())


def ensure_workspace_git_initialized(ws_root: Path) -> bool:
    if not shutil.which("git"):
        return False
    is_root_posix = subprocess.os.name != "nt" and hasattr(subprocess.os, "geteuid") and subprocess.os.geteuid() == 0
    uid_gid = _ensure_linux_agent_user() if is_root_posix else None
    if uid_gid is not None:
        # Keep `ws_root`, `config/`, and `.clover/` owned by root (`0o1777` sticky on `ws_root`) so `clover_agent` cannot rename/unlink `config/AGENTS.md`!
        for dirpath, dirnames, filenames in subprocess.os.walk(ws_root, followlinks=False):
            dp = Path(dirpath)
            if dp == ws_root:
                dirnames[:] = [d for d in dirnames if d not in ("config", ".clover") and not (dp / d).is_symlink()]
            else:
                dirnames[:] = [d for d in dirnames if d != ".clover" and not (dp / d).is_symlink()]
                _chown_single_no_symlink(dp, uid_gid)
            for fn in filenames:
                fp = dp / fn
                if dp == ws_root and fn in (".gitignore",):
                    _chown_single_no_symlink(fp, uid_gid)
                elif dp != ws_root and not fp.is_symlink():
                    _chown_single_no_symlink(fp, uid_gid)
    if not (ws_root / ".git").exists():
        gitignore = ws_root / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(".venv/\n.home/\n.tmp/\n.clover/\n__pycache__/\n.pytest_cache/\n", encoding="utf-8")
            if uid_gid is not None:
                _chown_single_no_symlink(gitignore, uid_gid)
        _run_safe_git(ws_root, ["init", "-q"])
        _run_safe_git(ws_root, ["config", "user.email", "clover-agent@localhost"])
        _run_safe_git(ws_root, ["config", "user.name", "Clover Coordinator"])
    _run_safe_git(ws_root, ["add", "-A"])
    status = _run_safe_git(ws_root, ["status", "--porcelain"])
    if status.stdout.strip() or _run_safe_git(ws_root, ["rev-parse", "--verify", "HEAD"]).returncode != 0:
        _run_safe_git(ws_root, ["commit", "--allow-empty", "-m", "clover-baseline"])
    return True


CANDIDATE_STRATEGIES: tuple[tuple[str, int, str], ...] = (
    (
        "direct_analytical",
        101,
        "[Strategy A — Direct & Analytical]: Derive the exact solution cleanly using minimal code/steps and verify with tools.",
    ),
    (
        "programmatic_test_first",
        202,
        "[Strategy B — Programmatic & Edge-Case First]: Check boundary conditions (0, empty, negative, overflow) explicitly before finalizing.",
    ),
    (
        "minimal_surgical",
        303,
        "[Strategy C — Minimal Surgical Implementation]: Prefer the smallest, simplest stdlib/exact implementation that satisfies every constraint.",
    ),
)


@dataclass
class MultiAgentConstellation:
    """Orchestrates `1..N` GPU Brain workers (`GPUs 0..2`) + `GPU 3` Senses under `AGENTS.md`."""

    primary_brain_fn: Callable[[BrainStepRequest], BrainStepResponse]
    worker_brain_fns: Sequence[Callable[[BrainStepRequest], BrainStepResponse]] = ()
    metrics: SystemMetricsLedger = field(default_factory=SystemMetricsLedger)
    state_root: Path | None = None
    max_cycles_per_worker: int = 6

    def __post_init__(self) -> None:
        self._workers: list[Callable[[BrainStepRequest], BrainStepResponse]] = (
            list(self.worker_brain_fns) if self.worker_brain_fns else [self.primary_brain_fn]
        )
        self.todo_store = CloverTodoStore(
            db_path=":memory:",
            context_dir=str(self.state_root) if self.state_root is not None else None,
        )
        self.todo_meta = TodoMetaSidecar(":memory:")
        self.paused_brains: dict[str, tuple[CloverCoordinatorBrain, Callable[[dict[str, Any]], None] | None]] = {}

    def close(self) -> None:
        self.todo_store.close()
        self.todo_meta.close()
        self.metrics.close()

    @property
    def healthy_worker_count(self) -> int:
        return len(self._workers)

    def _tag_worker_fn(
        self, fn: Callable[[BrainStepRequest], BrainStepResponse], gpu_idx: int
    ) -> Callable[[BrainStepRequest], BrainStepResponse]:
        def _wrapped(req: BrainStepRequest) -> BrainStepResponse:
            r = fn(req)
            return BrainStepResponse(
                model_id=r.model_id,
                tool_calls=r.tool_calls,
                final_answer=r.final_answer,
                thought_text=r.thought_text,
                decode_tok_s=r.decode_tok_s,
                model_ms=r.model_ms,
                completion_tokens=r.completion_tokens,
                parallel_instances=max(r.parallel_instances, len(self._workers)),
                parse_errors=r.parse_errors,
                gpu_worker=gpu_idx if r.gpu_worker < 0 else r.gpu_worker,
                endpoint_used=r.endpoint_used,
                l39_out_f16_b64=r.l39_out_f16_b64,
                l39_rms=r.l39_rms,
                l0_soft_tokens_fed=r.l0_soft_tokens_fed,
            )

        return _wrapped

    def _build_worker_brain(
        self,
        gpu_idx: int,
        *,
        sandbox: AgentSandboxRunner | None = None,
        custom_tools: ScopedCustomToolManager | None = None,
        scope_id: str = "default",
        seed: int = 0,
        pr_auto_approved: bool = False,
        subagent_runner_cb: Callable[[str, str], dict[str, Any]] | None = None,
        model_mount_cb: Callable[[str, str, int], dict[str, Any]] | None = None,
        media_gen_cb: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        extra_tools: Sequence[ToolSpec] = (),
        brain_first_core_toolbelt: bool = False,
        brain_role: str = "worker",
    ) -> CloverCoordinatorBrain:
        fn = self._tag_worker_fn(self._workers[gpu_idx % len(self._workers)], gpu_idx)
        brain = CloverCoordinatorBrain(
            brain_fn=fn,
            metrics=self.metrics,
            max_cycles=self.max_cycles_per_worker,
            context_dir=self.state_root,
            workspace_mirror_dir=sandbox.workspace_root if sandbox is not None else None,
            todo_store=self.todo_store,
            scoped_tape_per_task=True,
            brain_first_core_toolbelt=brain_first_core_toolbelt,
            seed=seed,
            brain_role=brain_role,
        )
        if sandbox is not None:
            for spec in build_workspace_tool_specs(
                sandbox,
                custom_tools=custom_tools,
                scope_id=scope_id,
                builder_writes_preauthorized=True,
                pr_auto_approved=pr_auto_approved,
                subagent_runner_cb=subagent_runner_cb,
                model_mount_cb=model_mount_cb,
                media_gen_cb=media_gen_cb,
            ):
                brain.register_tool(spec)
        for ex_sp in extra_tools:
            brain.register_tool(ex_sp)
        return brain

    def run_constellation_task(
        self,
        task_id: str,
        goal: str,
        *,
        sandbox: AgentSandboxRunner | None = None,
        custom_tools: ScopedCustomToolManager | None = None,
        scope_id: str = "default",
        feature_slug: str = "",
        persist_task_files: bool = True,
        oracle_fn: Callable[[str, list[dict[str, Any]]], tuple[bool, str]] | None = None,
        conversation_history: Sequence[dict[str, str]] = (),
        grounding_sources: Sequence[str] = (),
        multimodal_images: Sequence[dict[str, str]] = (),
        l0_packets: Sequence[dict[str, Any]] = (),
        reasoning_effort: str = "",
        on_l39_cb: Callable[[str], None] | None = None,
        preferred_worker_idx: int = 0,
        human_approved: bool = False,
        pr_auto_approved: bool = False,
        subagent_runner_cb: Callable[[str, str], dict[str, Any]] | None = None,
        model_mount_cb: Callable[[str, str, int], dict[str, Any]] | None = None,
        media_gen_cb: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        extra_tools: Sequence[ToolSpec] = (),
        brain_first_core_toolbelt: bool = False,
        force_parallel_candidates: bool = False,
        require_consensus_when_unverified: bool = False,
        self_state: Any = None,
        cancel_event: threading.Event | None = None,
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run `AGENTS.md` Constellation task with automatic A / B / C topology dispatch and ledger accountability."""
        t0 = time.perf_counter()

        def _emit(ev_type: str, **kw: Any) -> None:
            if event_cb is not None:
                try:
                    event_cb({"type": ev_type, "task_id": task_id, **kw})
                except Exception:
                    pass

        if cancel_event is not None and cancel_event.is_set():
            lead_c = self._build_worker_brain(
                preferred_worker_idx,
                sandbox=sandbox,
                custom_tools=custom_tools,
                scope_id=scope_id,
                brain_first_core_toolbelt=brain_first_core_toolbelt,
            )
            res_c = lead_c.run_task(
                task_id,
                goal,
                scope=scope_id,
                self_state=self_state,
                cancel_event=cancel_event,
                event_cb=event_cb,
            )
            res_c["topology"] = "A"
            return res_c

        has_pristine = bool(
            sandbox is not None
            and (sandbox.state_root / "pristine_tests").is_dir()
            and any((sandbox.state_root / "pristine_tests").rglob("*.py"))
        )
        has_exec_verifier = (oracle_fn is not None) or has_pristine
        ready_todos = self.todo_meta.get_ready_enriched_todos(self.todo_store, task_id)

        topo = decide_constellation_topology_0b(
            healthy_brain_gpus=self.healthy_worker_count,
            goal=goal,
            ready_todos=ready_todos,
            has_executable_verifier=has_exec_verifier,
            prior_cycle_failed=False,
            force_parallel_candidates=force_parallel_candidates,
        )
        _emit("CONSTELLATION_TOPOLOGY", **topo)

        # --- Unverified Parallel Solver Disagreement Gate (`AGENTS.md` §9 + `Opus Stagnation #6`) ---
        if require_consensus_when_unverified and not has_exec_verifier and self.healthy_worker_count >= 2:
            n_w = min(self.healthy_worker_count, 3)
            results_u: list[dict[str, Any]] = []

            def _run_u(w_idx: int) -> dict[str, Any]:
                b = self._build_worker_brain(
                    w_idx, sandbox=sandbox, custom_tools=custom_tools, scope_id=scope_id, seed=100 + w_idx
                )
                return b.run_task(
                    f"{task_id}_u{w_idx}",
                    goal,
                    scope=scope_id,
                    conversation_history=conversation_history,
                    grounding_sources=grounding_sources,
                    multimodal_images=multimodal_images,
                    self_state=self_state,
                    cancel_event=cancel_event,
                )

            with ThreadPoolExecutor(max_workers=n_w) as pool:
                futs = [pool.submit(contextvars.copy_context().run, _run_u, i) for i in range(n_w)]
                for f in futs:
                    results_u.append(f.result())

            if cancel_event is not None and cancel_event.is_set():
                first_c = next((r for r in results_u if r.get("status") == "CANCELLED"), results_u[0])
                first_c = dict(first_c)
                first_c["task_id"] = task_id
                first_c["status"] = "CANCELLED"
                first_c["discernment_state"] = "CANCELLED"
                first_c["topology"] = "B_UNVERIFIED_CONSENSUS_CHECK"
                return first_c

            norm_answers = {
                " ".join(r.get("final_answer", "").strip().lower().split())
                for r in results_u
                if r.get("status") == "VERIFIED"
            }
            gpus_all = sorted({g for r in results_u for g in r.get("gpu_workers_used", [])})
            if len(norm_answers) != 1:
                return {
                    "task_id": task_id,
                    "status": "DO_NOT_KNOW",
                    "discernment_state": "DO_NOT_KNOW",
                    "topology": "B_UNVERIFIED_CONSENSUS_CHECK",
                    "final_answer": (
                        "Parallel solver workers produced conflicting conclusions with no deterministic "
                        "verifier available to adjudicate; halting in DO_NOT_KNOW per AGENTS.md §9 rather than guessing."
                    ),
                    "candidate_answers": [r.get("final_answer", "") for r in results_u],
                    "gpu_workers_used": gpus_all,
                    "cycles": sum(int(r.get("cycles", 1)) for r in results_u),
                    "components_used": sorted({c for r in results_u for c in r.get("components_used", [])}),
                    "openui_surfaces": [],
                    "spoken_summary": "Solvers disagreed without deterministic proof; clarification needed.",
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            winner_u = results_u[0]
            winner_u["gpu_workers_used"] = gpus_all
            winner_u["topology"] = "B_CONSENSUS"
            return winner_u

        # --- Topology C: Breadth-First Disjoint `todo.md` Subagents across GPUs 0, 1, 2 ---
        if topo["topology"] == "C" and sandbox is not None:
            return self._execute_topology_c_subagents(
                task_id=task_id,
                goal=goal,
                ready_todos=ready_todos[: topo["worker_count"]],
                sandbox=sandbox,
                custom_tools=custom_tools,
                scope_id=scope_id,
                self_state=self_state,
                cancel_event=cancel_event,
                event_cb=event_cb,
                t0=t0,
            )

        # --- Topology B: Parallel Candidate Worktrees + Executable Test/Oracle Selector ---
        if topo["topology"] == "B":
            return self._execute_topology_b_candidates(
                task_id=task_id,
                goal=goal,
                sandbox=sandbox,
                custom_tools=custom_tools,
                scope_id=scope_id,
                oracle_fn=oracle_fn,
                has_pristine=has_pristine,
                conversation_history=conversation_history,
                grounding_sources=grounding_sources,
                multimodal_images=multimodal_images,
                self_state=self_state,
                cancel_event=cancel_event,
                event_cb=event_cb,
                t0=t0,
            )

        # --- Topology A: Single Sticky Session (choosing Specialist GPU worker once per run!) ---
        lead_brain = self._build_worker_brain(
            preferred_worker_idx,
            sandbox=sandbox,
            custom_tools=custom_tools,
            scope_id=scope_id,
            pr_auto_approved=pr_auto_approved,
            subagent_runner_cb=subagent_runner_cb,
            model_mount_cb=model_mount_cb,
            media_gen_cb=media_gen_cb,
            extra_tools=extra_tools,
            brain_first_core_toolbelt=brain_first_core_toolbelt,
        )

        combined_oracle = oracle_fn
        if has_pristine and sandbox is not None and combined_oracle is None:

            def _pristine_oracle(_cand: str, _obs: list[dict[str, Any]]) -> tuple[bool, str]:
                pv = sandbox.run_pristine_verification()
                return (bool(pv["verified"]), str(pv.get("reason") or pv.get("stdout") or "tests failed"))

            combined_oracle = _pristine_oracle

        res_a = lead_brain.run_task(
            task_id,
            goal,
            scope=scope_id,
            human_approved=human_approved,
            feature_slug=feature_slug,
            persist_task_files=persist_task_files,
            oracle_fn=combined_oracle,
            conversation_history=conversation_history,
            grounding_sources=grounding_sources,
            multimodal_images=multimodal_images,
            l0_packets=l0_packets,
            reasoning_effort=reasoning_effort,
            on_l39_cb=on_l39_cb,
            self_state=self_state,
            cancel_event=cancel_event,
            event_cb=event_cb,
        )
        res_a["topology"] = "A"
        if res_a.get("status") == "STOP_AND_ASK" and res_a.get("pause_id"):
            self.paused_brains[str(res_a["pause_id"])] = (lead_brain, None)
        if (
            res_a.get("status") not in ("VERIFIED", "STOP_AND_ASK", "DO_NOT_KNOW", "ASK_CLARIFY", "REFUSE", "CANCELLED")
            and (cancel_event is None or not cancel_event.is_set())
            and has_exec_verifier
            and self.healthy_worker_count >= 2
        ):
            _emit("CONSTELLATION_ESCALATE", from_topology="A", to_topology="B", reason="single_agent_unverified")
            return self._execute_topology_b_candidates(
                task_id=task_id,
                goal=goal,
                sandbox=sandbox,
                custom_tools=custom_tools,
                scope_id=scope_id,
                oracle_fn=oracle_fn,
                has_pristine=has_pristine,
                conversation_history=conversation_history,
                grounding_sources=grounding_sources,
                multimodal_images=multimodal_images,
                self_state=self_state,
                cancel_event=cancel_event,
                event_cb=event_cb,
                t0=t0,
            )
        return res_a

    def _execute_topology_b_candidates(
        self,
        *,
        task_id: str,
        goal: str,
        sandbox: AgentSandboxRunner | None,
        custom_tools: ScopedCustomToolManager | None,
        scope_id: str,
        oracle_fn: Callable[[str, list[dict[str, Any]]], tuple[bool, str]] | None,
        has_pristine: bool,
        conversation_history: Sequence[dict[str, str]],
        grounding_sources: Sequence[str],
        multimodal_images: Sequence[dict[str, str]],
        self_state: Any = None,
        cancel_event: threading.Event | None = None,
        event_cb: Callable[[dict[str, Any]], None] | None,
        t0: float,
    ) -> dict[str, Any]:
        """Run up to 3 parallel candidate strategies on GPUs 0, 1, 2 and select strictly by executable verification!"""
        n_cand = min(self.healthy_worker_count, 3)
        use_git_wt = sandbox is not None and ensure_workspace_git_initialized(sandbox.workspace_root)
        wt_base = (sandbox.workspace_root.parent / f".clover_wt_b_{sandbox.workspace_root.name}") if sandbox is not None else None
        if wt_base is not None:
            if wt_base.exists():
                shutil.rmtree(wt_base, ignore_errors=True)
            _prepare_agent_owned_dir(wt_base)

        pause_abort = threading.Event()

        def _run_candidate(c_idx: int) -> dict[str, Any]:
            if pause_abort.is_set() or (cancel_event is not None and cancel_event.is_set()):
                return {"cand_idx": c_idx, "aborted": True, "verified_pass": False, "gpu_workers_used": []}
            strat_name, seed_val, strat_note = CANDIDATE_STRATEGIES[c_idx % len(CANDIDATE_STRATEGIES)]
            cand_sandbox: AgentSandboxRunner | None = None
            wt_dir: Path | None = None
            branch_name = f"clover_cand_{task_id}_{c_idx}"
            if sandbox is not None and wt_base is not None:
                wt_dir = wt_base / f"cand_{c_idx}"
                wt_dir.parent.mkdir(parents=True, exist_ok=True)
                if use_git_wt:
                    _run_safe_git(sandbox.workspace_root, ["branch", "-D", branch_name])
                    _run_safe_git(
                        sandbox.workspace_root,
                        ["worktree", "add", "-f", "-b", branch_name, str(wt_dir), "HEAD"],
                    )
                else:
                    shutil.copytree(
                        sandbox.workspace_root,
                        wt_dir,
                        ignore=shutil.ignore_patterns(".venv", ".home", ".tmp", ".git"),
                    )
                cand_state = sandbox.state_root / f"cand_state_{c_idx}"
                cand_sandbox = AgentSandboxRunner(
                    wt_dir,
                    state_root=cand_state,
                    max_workspace_bytes=sandbox.max_workspace_bytes,
                )
                if has_pristine:
                    shutil.copytree(
                        sandbox.state_root / "pristine_tests",
                        cand_state / "pristine_tests",
                        dirs_exist_ok=True,
                    )
                    if subprocess.os.name != "nt":
                        try:
                            subprocess.os.chmod(cand_state, 0o711)
                            subprocess.os.chmod(cand_state / "pristine_tests", 0o755)
                        except OSError:
                            pass
                    exp_f = sandbox.state_root / "expected_test_count.json"
                    if exp_f.is_file():
                        shutil.copy2(exp_f, cand_state / "expected_test_count.json")

            w_brain = self._build_worker_brain(
                c_idx,
                sandbox=cand_sandbox,
                custom_tools=custom_tools,
                scope_id=scope_id,
                seed=seed_val,
            )
            cand_oracle = oracle_fn
            tests_ran_holder = [0]
            if has_pristine and cand_sandbox is not None and cand_oracle is None:

                def _wt_oracle(_ans: str, _obs: list[dict[str, Any]]) -> tuple[bool, str]:
                    pv = cand_sandbox.run_pristine_verification()
                    tests_ran_holder[0] = int(pv.get("tests_ran", 0))
                    return (bool(pv["verified"]), str(pv.get("reason") or pv.get("stdout") or "tests failed"))

                cand_oracle = _wt_oracle

            steered_goal = f"{goal}\n\n{strat_note}"
            res = w_brain.run_task(
                f"{task_id}_cand{c_idx}",
                steered_goal,
                scope=scope_id,
                oracle_fn=cand_oracle,
                conversation_history=conversation_history,
                grounding_sources=grounding_sources,
                multimodal_images=multimodal_images,
                self_state=self_state,
                cancel_event=cancel_event,
            )
            if res.get("status") in ("STOP_AND_ASK", "CANCELLED"):
                pause_abort.set()

            diff_lines = 0
            if wt_dir is not None and use_git_wt:
                _run_safe_git(wt_dir, ["add", "-A"])
                diff_out = _run_safe_git(wt_dir, ["diff", "--cached", "--numstat"])
                for ln in diff_out.stdout.splitlines():
                    parts = ln.split()
                    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                        diff_lines += int(parts[0]) + int(parts[1])

            return {
                "cand_idx": c_idx,
                "strategy": strat_name,
                "brain": w_brain,
                "result": res,
                "verified_pass": res.get("status") == "VERIFIED",
                "tests_ran": tests_ran_holder[0],
                "diff_lines": diff_lines,
                "wt_dir": wt_dir,
                "branch_name": branch_name,
                "gpu_workers_used": res.get("gpu_workers_used", [c_idx]),
            }

        cand_outcomes: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=n_cand) as pool:
            futs = [pool.submit(contextvars.copy_context().run, _run_candidate, i) for i in range(n_cand)]
            for fut in as_completed(futs):
                cand_outcomes.append(fut.result())

        all_gpus = sorted({g for co in cand_outcomes for g in co.get("gpu_workers_used", [])})

        if cancel_event is not None and cancel_event.is_set():
            self._cleanup_worktrees(sandbox, cand_outcomes, use_git_wt)
            canc_co = next((co for co in cand_outcomes if co.get("result")), None)
            out_c = dict(canc_co["result"]) if canc_co else {"final_answer": "", "cycles": 0, "components_used": [], "openui_surfaces": [], "spoken_summary": ""}
            out_c["task_id"] = task_id
            out_c["status"] = "CANCELLED"
            out_c["discernment_state"] = "CANCELLED"
            out_c["topology"] = "B"
            out_c["gpu_workers_used"] = all_gpus
            out_c["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return out_c

        # If any candidate hit STOP_AND_ASK, keep ONLY that paused candidate's brain + worktree alive for `resume()`
        paused_cands = [co for co in cand_outcomes if co.get("result", {}).get("status") == "STOP_AND_ASK"]
        if paused_cands:
            chosen_p = paused_cands[0]
            other_cands = [co for co in cand_outcomes if co is not chosen_p]
            self._cleanup_worktrees(sandbox, other_cands, use_git_wt)
            out_p = dict(chosen_p["result"])
            out_p["task_id"] = task_id
            out_p["topology"] = "B"
            out_p["gpu_workers_used"] = all_gpus
            p_id = str(out_p.get("pause_id") or "")
            if p_id and chosen_p.get("brain") is not None:

                def _finish_cand_wt(resumed: dict[str, Any], _co: dict[str, Any] = chosen_p) -> None:
                    if resumed.get("status") == "VERIFIED" and sandbox is not None and _co.get("wt_dir") is not None:
                        if use_git_wt:
                            _run_safe_git(_co["wt_dir"], ["add", "-A"])
                            _run_safe_git(_co["wt_dir"], ["commit", "--allow-empty", "-m", f"clover-resumed-{_co['cand_idx']}"])
                            _run_safe_git(sandbox.workspace_root, ["merge", "--no-edit", _co["branch_name"]])
                        else:
                            for src_f in Path(_co["wt_dir"]).rglob("*"):
                                if src_f.is_file():
                                    rel = src_f.relative_to(_co["wt_dir"])
                                    if rel.parts[0] not in (".clover", ".home", ".tmp", ".venv", ".git"):
                                        dst_f = sandbox.workspace_root / rel
                                        dst_f.parent.mkdir(parents=True, exist_ok=True)
                                        shutil.copy2(src_f, dst_f)
                    self._cleanup_worktrees(sandbox, [_co], use_git_wt)

                self.paused_brains[p_id] = (chosen_p["brain"], _finish_cand_wt)
            else:
                self._cleanup_worktrees(sandbox, [chosen_p], use_git_wt)
            return out_p

        valid_cands = [co for co in cand_outcomes if not co.get("aborted")]
        # Deterministic selection key (`Opus Section 3`): verified_pass -> tests_ran -> -diff_lines -> -cycles -> -cand_idx
        valid_cands.sort(
            key=lambda co: (
                1 if co["verified_pass"] else 0,
                int(co["tests_ran"]),
                -int(co["diff_lines"]),
                -int(co["result"].get("cycles", 99)),
                -int(co["cand_idx"]),
            ),
            reverse=True,
        )
        winner = valid_cands[0]
        if winner["verified_pass"] and sandbox is not None and winner.get("wt_dir") is not None:
            if use_git_wt:
                _run_safe_git(winner["wt_dir"], ["commit", "-m", f"clover-winner-{winner['cand_idx']}"])
                _run_safe_git(sandbox.workspace_root, ["merge", "--no-edit", winner["branch_name"]])
            else:
                for src_f in Path(winner["wt_dir"]).rglob("*"):
                    if src_f.is_file():
                        rel = src_f.relative_to(winner["wt_dir"])
                        if rel.parts[0] not in (".clover", ".home", ".tmp", ".venv", ".git"):
                            dst_f = sandbox.workspace_root / rel
                            dst_f.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src_f, dst_f)

        self._cleanup_worktrees(sandbox, cand_outcomes, use_git_wt)
        win_res = dict(winner["result"])
        win_res["task_id"] = task_id
        win_res["topology"] = "B"
        win_res["winning_strategy"] = winner["strategy"]
        win_res["winning_gpu_worker"] = winner["cand_idx"]
        win_res["gpu_workers_used"] = all_gpus
        win_res["candidate_summary"] = [
            {
                "gpu_worker": co["cand_idx"],
                "strategy": co["strategy"],
                "verified": co["verified_pass"],
                "cycles": co["result"].get("cycles", 0),
                "diff_lines": co["diff_lines"],
            }
            for co in sorted(valid_cands, key=lambda x: x["cand_idx"])
        ]
        win_res["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if event_cb is not None:
            event_cb(
                {
                    "type": "CONSTELLATION_WINNER",
                    "task_id": task_id,
                    "topology": "B",
                    "winning_gpu": winner["cand_idx"],
                    "winning_strategy": winner["strategy"],
                    "gpu_workers_used": all_gpus,
                }
            )
        return win_res

    def _execute_topology_c_subagents(
        self,
        *,
        task_id: str,
        goal: str,
        ready_todos: Sequence[dict[str, Any]],
        sandbox: AgentSandboxRunner,
        custom_tools: ScopedCustomToolManager | None,
        scope_id: str,
        self_state: Any = None,
        cancel_event: threading.Event | None = None,
        event_cb: Callable[[dict[str, Any]], None] | None,
        t0: float,
    ) -> dict[str, Any]:
        """Run independent `todo.md` subtasks concurrently on GPUs 0, 1, 2 in isolated `git worktree`s, verify `owned_paths`, and merge!"""
        use_git_wt = ensure_workspace_git_initialized(sandbox.workspace_root)
        wt_base = sandbox.workspace_root.parent / f".clover_wt_c_{sandbox.workspace_root.name}"
        if wt_base.exists():
            shutil.rmtree(wt_base, ignore_errors=True)
        _prepare_agent_owned_dir(wt_base)
        pause_abort = threading.Event()

        ordered_todos = sorted(ready_todos, key=lambda x: str(x["todo_id"]))
        for idx, td in enumerate(ordered_todos):
            self.todo_store.upsert(task_id=task_id, todo_id=td["todo_id"], status="in_progress")
            self.todo_meta.set_meta(
                task_id,
                td["todo_id"],
                owned_paths=list(td["owned_paths"]),
                assignee=f"subagent_gpu_{idx}",
                gpu_worker=idx,
                verify_cmd=str(td["verify_cmd"]),
            )

        def _run_subagent(w_idx: int, td: dict[str, Any]) -> dict[str, Any]:
            if pause_abort.is_set() or (cancel_event is not None and cancel_event.is_set()):
                return {"w_idx": w_idx, "todo": td, "aborted": True, "ok": False, "gpu_workers_used": []}
            wt_dir = wt_base / f"sub_{w_idx}_{td['todo_id']}"
            wt_dir.parent.mkdir(parents=True, exist_ok=True)
            branch_name = f"clover_sub_{task_id}_{td['todo_id']}"
            if use_git_wt:
                _run_safe_git(sandbox.workspace_root, ["branch", "-D", branch_name])
                _run_safe_git(
                    sandbox.workspace_root,
                    ["worktree", "add", "-f", "-b", branch_name, str(wt_dir), "HEAD"],
                )
            else:
                shutil.copytree(
                    sandbox.workspace_root,
                    wt_dir,
                    ignore=shutil.ignore_patterns(".venv", ".home", ".tmp", ".git"),
                )

            sub_sandbox = AgentSandboxRunner(
                wt_dir,
                state_root=sandbox.state_root / f"sub_state_{td['todo_id']}",
                max_workspace_bytes=sandbox.max_workspace_bytes,
            )
            sub_sandbox.guard.owned_paths = tuple(td["owned_paths"])

            sub_brain = self._build_worker_brain(
                w_idx, sandbox=sub_sandbox, custom_tools=custom_tools, scope_id=scope_id, seed=400 + w_idx
            )
            # Anthropic 4-part Subagent Brief: Objective, Output Format, Allowed Tools, Strict Boundaries
            sub_brief = (
                f"[Clover Subagent Brief — Todo `{td['todo_id']}` on GPU {w_idx}]\n"
                f"Overall Human Direction: {goal}\n"
                f"Assigned Subtask Objective: {td['title']} — {td.get('description', '')}\n"
                f"Strict Owned Paths Boundary (WRITE ONLY HERE): {td['owned_paths']}\n"
                f"Required Verification Command: {td['verify_cmd']}\n"
                f"Output Format: Concise summary of files written and verification outcome."
            )

            def _sub_oracle(_ans: str, _obs: list[dict[str, Any]]) -> tuple[bool, str]:
                vres = sub_sandbox.run_command(str(td["verify_cmd"]), timeout_sec=45.0)
                if not vres.ok:
                    return False, f"verify_cmd failed (exit {vres.exit_code}): {vres.stderr or vres.stdout}"
                return True, "verify_cmd passed"

            res = sub_brain.run_task(
                f"{task_id}__{td['todo_id']}",
                sub_brief,
                scope=scope_id,
                oracle_fn=_sub_oracle,
                self_state=self_state,
                cancel_event=cancel_event,
            )
            if res.get("status") == "CANCELLED":
                pause_abort.set()
                return {
                    "w_idx": w_idx,
                    "todo": td,
                    "result": res,
                    "ok": False,
                    "aborted": True,
                    "wt_dir": wt_dir,
                    "branch_name": branch_name,
                    "gpu_workers_used": res.get("gpu_workers_used", [w_idx]),
                }
            if res.get("status") == "STOP_AND_ASK":
                pause_abort.set()
                return {
                    "w_idx": w_idx,
                    "todo": td,
                    "brain": sub_brain,
                    "result": res,
                    "ok": False,
                    "paused": True,
                    "wt_dir": wt_dir,
                    "branch_name": branch_name,
                    "gpu_workers_used": res.get("gpu_workers_used", [w_idx]),
                }

            # Post-run check (`Opus Concurrency #2`): verify `git diff --name-only` didn't touch unowned files via shell `sed`!
            boundary_violation = ""
            changed_files: list[str] = []
            if use_git_wt:
                _run_safe_git(wt_dir, ["add", "-A"])
                diff_names = _run_safe_git(wt_dir, ["diff", "--cached", "--name-only"]).stdout.splitlines()
                norm_owned = [_norm_rel_path(op) for op in td["owned_paths"]]
                for cf in diff_names:
                    ncf = _norm_rel_path(cf)
                    if not ncf or ncf.startswith(".clover/"):
                        continue
                    changed_files.append(cf)
                    if not any(ncf == op or ncf.startswith(op + "/") for op in norm_owned):
                        boundary_violation = (
                            f"Subagent `{td['todo_id']}` modified file {cf!r} outside owned_paths {td['owned_paths']}"
                        )
                        break

            ok_sub = (res.get("status") == "VERIFIED") and not boundary_violation
            return {
                "w_idx": w_idx,
                "todo": td,
                "result": res,
                "ok": ok_sub,
                "boundary_violation": boundary_violation,
                "changed_files": changed_files,
                "wt_dir": wt_dir,
                "branch_name": branch_name,
                "gpu_workers_used": res.get("gpu_workers_used", [w_idx]),
            }

        sub_results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=len(ordered_todos)) as pool:
            futs = [
                pool.submit(contextvars.copy_context().run, _run_subagent, idx, td)
                for idx, td in enumerate(ordered_todos)
            ]
            for fut in as_completed(futs):
                sub_results.append(fut.result())

        sub_results.sort(key=lambda r: str(r["todo"]["todo_id"]))
        all_gpus = sorted({g for sr in sub_results for g in sr.get("gpu_workers_used", [])})

        if cancel_event is not None and cancel_event.is_set():
            for td in ordered_todos:
                self.todo_store.upsert(task_id=task_id, todo_id=td["todo_id"], status="pending")
            self._cleanup_worktrees(sandbox, sub_results, use_git_wt)
            return {
                "task_id": task_id,
                "status": "CANCELLED",
                "discernment_state": "CANCELLED",
                "topology": "C",
                "final_answer": "",
                "merged_todos": [],
                "errors": [],
                "gpu_workers_used": all_gpus,
                "cycles": sum(int(sr.get("result", {}).get("cycles", 0)) for sr in sub_results),
                "components_used": sorted({c for sr in sub_results for c in sr.get("result", {}).get("components_used", [])}),
                "openui_surfaces": [],
                "spoken_summary": "",
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        paused_subs = [sr for sr in sub_results if sr.get("paused")]
        if paused_subs:
            for td in ordered_todos:
                self.todo_store.upsert(task_id=task_id, todo_id=td["todo_id"], status="pending")
            chosen_ps = paused_subs[0]
            other_subs = [sr for sr in sub_results if sr is not chosen_ps]
            self._cleanup_worktrees(sandbox, other_subs, use_git_wt)
            out_p = dict(chosen_ps["result"])
            out_p["task_id"] = task_id
            out_p["topology"] = "C"
            out_p["gpu_workers_used"] = all_gpus
            p_id = str(out_p.get("pause_id") or "")
            if p_id and chosen_ps.get("brain") is not None:

                def _finish_sub_wt(resumed: dict[str, Any], _sr: dict[str, Any] = chosen_ps) -> None:
                    if resumed.get("status") == "VERIFIED" and sandbox is not None and _sr.get("wt_dir") is not None:
                        if use_git_wt:
                            _run_safe_git(_sr["wt_dir"], ["add", "-A"])
                            _run_safe_git(
                                _sr["wt_dir"], ["commit", "--allow-empty", "-m", f"subagent-resumed-{_sr['todo']['todo_id']}"]
                            )
                            _run_safe_git(sandbox.workspace_root, ["merge", "--no-edit", _sr["branch_name"]])
                        else:
                            for src_f in Path(_sr["wt_dir"]).rglob("*"):
                                if src_f.is_file():
                                    rel = src_f.relative_to(_sr["wt_dir"])
                                    if rel.parts[0] not in (".clover", ".home", ".tmp", ".venv", ".git"):
                                        dst_f = sandbox.workspace_root / rel
                                        dst_f.parent.mkdir(parents=True, exist_ok=True)
                                        shutil.copy2(src_f, dst_f)
                    self._cleanup_worktrees(sandbox, [_sr], use_git_wt)

                self.paused_brains[p_id] = (chosen_ps["brain"], _finish_sub_wt)
            else:
                self._cleanup_worktrees(sandbox, [chosen_ps], use_git_wt)
            return out_p

        merge_errors: list[str] = []
        merged_todos: list[str] = []
        for sr in sub_results:
            tid_item = sr["todo"]["todo_id"]
            if not sr.get("ok"):
                reason_b = sr.get("boundary_violation") or "; ".join(sr.get("result", {}).get("errors", [])) or "subagent verification failed"
                merge_errors.append(f"{tid_item}: {reason_b}")
                self.todo_store.upsert(task_id=task_id, todo_id=tid_item, status="blocked", description=reason_b[:200])
                continue
            if use_git_wt:
                _run_safe_git(sr["wt_dir"], ["commit", "--allow-empty", "-m", f"subagent-{tid_item}"])
                m_res = _run_safe_git(sandbox.workspace_root, ["merge", "--no-edit", sr["branch_name"]])
                if m_res.returncode != 0:
                    _run_safe_git(sandbox.workspace_root, ["merge", "--abort"])
                    err_m = f"Git merge conflict on {tid_item}: {m_res.stderr or m_res.stdout}"
                    merge_errors.append(err_m)
                    self.todo_store.upsert(task_id=task_id, todo_id=tid_item, status="blocked", description=err_m[:200])
                    continue
            self.todo_store.upsert(task_id=task_id, todo_id=tid_item, status="done")
            merged_todos.append(tid_item)

        self._cleanup_worktrees(sandbox, sub_results, use_git_wt)

        # Final pristine integration test in workspace if configured
        integration_ok = len(merge_errors) == 0
        integration_msg = "All parallel subagents verified and merged cleanly."
        if integration_ok and (sandbox.state_root / "pristine_tests").is_dir():
            pv = sandbox.run_pristine_verification()
            integration_ok = bool(pv["verified"])
            if not integration_ok:
                integration_msg = f"Integration pristine verification failed: {pv['reason']}"
                merge_errors.append(integration_msg)

        summary_lines = [
            f"Executed {len(ordered_todos)} parallel subagents across GPUs {all_gpus}:"
        ]
        for sr in sub_results:
            t_id = sr["todo"]["todo_id"]
            st = "MERGED & VERIFIED" if t_id in merged_todos else f"BLOCKED ({sr.get('boundary_violation') or 'failed'})"
            summary_lines.append(f"- `{t_id}` (GPU {sr['w_idx']}): {st}")
        summary_lines.append(integration_msg)

        return {
            "task_id": task_id,
            "status": "VERIFIED" if integration_ok else "SUBAGENT_CONFLICT_OR_FAILURE",
            "discernment_state": "PROCEED" if integration_ok else "DO_NOT_KNOW",
            "topology": "C",
            "final_answer": "\n".join(summary_lines),
            "merged_todos": merged_todos,
            "errors": merge_errors,
            "gpu_workers_used": all_gpus,
            "cycles": sum(int(sr.get("result", {}).get("cycles", 1)) for sr in sub_results),
            "components_used": sorted({c for sr in sub_results for c in sr.get("result", {}).get("components_used", [])}),
            "openui_surfaces": [],
            "spoken_summary": integration_msg,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @staticmethod
    def _cleanup_worktrees(
        sandbox: AgentSandboxRunner | None, outcomes: Sequence[dict[str, Any]], use_git_wt: bool
    ) -> None:
        if sandbox is None:
            return
        for co in outcomes:
            wt = co.get("wt_dir")
            br = co.get("branch_name")
            if use_git_wt and wt is not None:
                _run_safe_git(sandbox.workspace_root, ["worktree", "remove", "--force", str(wt)])
            if use_git_wt and br:
                _run_safe_git(sandbox.workspace_root, ["branch", "-D", str(br)])
            if wt is not None and Path(wt).exists():
                shutil.rmtree(wt, ignore_errors=True)
