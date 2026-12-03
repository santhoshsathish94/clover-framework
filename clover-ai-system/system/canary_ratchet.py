"""Piece 1.5 — Structured Telemetry Ledger & Sealed Canary Auto-Rollback Ratchet."""
from __future__ import annotations

import copy
import dataclasses
import json
import sqlite3
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable
import weakref


def _safe_close_sqlite(conn: sqlite3.Connection) -> None:
    try:
        conn.close()
    except Exception:
        pass


@dataclasses.dataclass(frozen=True)
class TaskRunMetric:
    task_id: str
    components_used: tuple[str, ...]
    models_used: tuple[str, ...]
    decode_tok_s: float
    parallel_instances: int
    cycles: int
    repaired_in_cycle2_plus: bool
    verified_outcome: bool
    wall_ms: float


class SystemMetricsLedger:
    """SQLite-backed telemetry ledger tracking used vs. unused components/models, tok/s, and cycles."""

    def __init__(
        self,
        db_path: Path | str = ":memory:",
        *,
        registered_components: Iterable[str] = (),
        registered_models: Iterable[str] = (),
    ) -> None:
        self._db_lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        weakref.finalize(self, _safe_close_sqlite, self._conn)
        self._registered_components: set[str] = set(registered_components)
        self._registered_models: set[str] = set(registered_models)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS task_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                task_id TEXT NOT NULL,
                components_json TEXT NOT NULL,
                models_json TEXT NOT NULL,
                decode_tok_s REAL NOT NULL,
                parallel_instances INTEGER NOT NULL,
                cycles INTEGER NOT NULL,
                repaired INTEGER NOT NULL,
                verified INTEGER NOT NULL,
                wall_ms REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._db_lock:
            self._conn.close()

    def register_inventory(self, *, components: Iterable[str] = (), models: Iterable[str] = ()) -> None:
        with self._db_lock:
            self._registered_components.update(components)
            self._registered_models.update(models)

    def record(self, run: TaskRunMetric) -> None:
        with self._db_lock:
            self._registered_components.update(run.components_used)
            self._registered_models.update(run.models_used)
            self._conn.execute(
                """
                INSERT INTO task_runs
                (ts, task_id, components_json, models_json, decode_tok_s, parallel_instances, cycles, repaired, verified, wall_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    run.task_id,
                    json.dumps(list(run.components_used)),
                    json.dumps(list(run.models_used)),
                    float(run.decode_tok_s),
                    int(run.parallel_instances),
                    int(run.cycles),
                    1 if run.repaired_in_cycle2_plus else 0,
                    1 if run.verified_outcome else 0,
                    float(run.wall_ms),
                ),
            )
            self._conn.commit()

    def summary(self) -> dict[str, Any]:
        with self._db_lock:
            rows = self._conn.execute(
                "SELECT components_json, models_json, decode_tok_s, parallel_instances, cycles, repaired, verified, wall_ms FROM task_runs"
            ).fetchall()
            comp_counts: dict[str, int] = {c: 0 for c in sorted(self._registered_components)}
            model_counts: dict[str, int] = {m: 0 for m in sorted(self._registered_models)}
        tok_rates: list[float] = []
        cycles_list: list[int] = []
        instances_list: list[int] = []
        repairs = 0
        verified = 0

        for c_json, m_json, tok_s, inst, cyc, rep, ver, _ in rows:
            for c in json.loads(c_json):
                comp_counts[c] = comp_counts.get(c, 0) + 1
            for m in json.loads(m_json):
                model_counts[m] = model_counts.get(m, 0) + 1
            if tok_s > 0:
                tok_rates.append(float(tok_s))
            cycles_list.append(int(cyc))
            instances_list.append(int(inst))
            repairs += int(rep)
            verified += int(ver)

        tok_sorted = sorted(tok_rates)

        def _pct(vals: list[float], q: float) -> float:
            if not vals:
                return 0.0
            idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
            return round(vals[idx], 2)

        return {
            "total_runs": len(rows),
            "verified_runs": verified,
            "components_used": {k: v for k, v in comp_counts.items() if v > 0},
            "components_unused": sorted(k for k, v in comp_counts.items() if v == 0),
            "models_used": {k: v for k, v in model_counts.items() if v > 0},
            "models_unused": sorted(k for k, v in model_counts.items() if v == 0),
            "decode_tok_s": {
                "mean": round(statistics.mean(tok_sorted), 2) if tok_sorted else 0.0,
                "p50": _pct(tok_sorted, 0.50),
                "p95": _pct(tok_sorted, 0.95),
                "max": round(max(tok_sorted), 2) if tok_sorted else 0.0,
            },
            "parallel_instances_max": max(instances_list) if instances_list else 0,
            "cycles_mean": round(statistics.mean(cycles_list), 2) if cycles_list else 0.0,
            "cycle2_plus_repairs": repairs,
        }


@dataclasses.dataclass(frozen=True)
class CanaryCheck:
    canary_id: str
    fn: Callable[[Any], bool]


class SealedCanaryRatchet:
    """Evaluates sealed canary checks before committing any candidate state mutation; auto-rolls back on failure."""

    def __init__(self, initial_state: Any, canaries: Iterable[CanaryCheck]) -> None:
        self._state = copy.deepcopy(initial_state)
        self._canaries = tuple(canaries)
        self.promotions: int = 0
        self.rollbacks: int = 0

        baseline_failures = self._failed_canaries(self._state)
        if baseline_failures:
            raise RuntimeError(f"Initial state failed sealed canaries: {baseline_failures}")

    @property
    def state(self) -> Any:
        return copy.deepcopy(self._state)

    def _failed_canaries(self, candidate: Any) -> list[str]:
        failed: list[str] = []
        for c in self._canaries:
            try:
                ok = bool(c.fn(candidate))
            except Exception:
                ok = False
            if not ok:
                failed.append(c.canary_id)
        return failed

    def try_promote(self, mutator: Callable[[Any], Any]) -> dict[str, Any]:
        candidate = copy.deepcopy(self._state)
        mutated = mutator(candidate)
        if mutated is not None:
            candidate = mutated

        failed = self._failed_canaries(candidate)
        if failed:
            self.rollbacks += 1
            return {
                "promoted": False,
                "rolled_back": True,
                "failed_canaries": failed,
            }

        self._state = copy.deepcopy(candidate)
        self.promotions += 1
        return {
            "promoted": True,
            "rolled_back": False,
            "failed_canaries": [],
        }
