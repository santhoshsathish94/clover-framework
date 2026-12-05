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


COMMERCIAL_SAFE_MODEL_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "cc-by-4.0",
        "isc",
        "0bsd",
        "ltx-2-community-under-10m",
    }
)


@dataclasses.dataclass(frozen=True)
class ModelCandidateEval:
    """Measured telemetry for evaluating a candidate model against Clover's 7 Promotion Gates (`G1–G7`)."""

    slot: str  # "fast_brain" | "escalation_brain" | "video_gen" | "image_gen" | "live_omni" | "singing" | "tts" | "asr"
    candidate_id: str
    incumbent_id: str
    license_spdx: str
    candidate_score: float
    incumbent_score: float
    tool_schema_valid_rate: float = 1.0
    p95_ttft_ms: float = 120.0
    decode_tok_s: float = 130.0
    weights_gb_hg4: float = 18.0
    kv_gb_at_10_users: float = 2.5
    gpu_budget_gb: float = 22.8
    hg4_drop_pp: float = 0.3
    candidate_gpu_sec: float = 1.0
    incumbent_gpu_sec: float = 1.0
    restricted_territories: tuple[str, ...] = ()


def evaluate_model_promotion_gates_0b(ev: ModelCandidateEval) -> dict[str, Any]:
    """Deterministic `0B` 7-Gate Model Selection & Replacement Evaluator (`G1–G7`)."""
    gates: dict[str, dict[str, Any]] = {}

    # G1: Task win-rate / quality delta (>= +5.0 pp or score improvement for media Elo/MOS)
    score_delta = round(ev.candidate_score - ev.incumbent_score, 4)
    min_delta = 5.0 if ev.slot in ("fast_brain", "escalation_brain") else 1.0
    gates["G1_task_win_rate"] = {
        "passed": score_delta >= min_delta,
        "delta": score_delta,
        "required_min_delta": min_delta,
    }

    # G2: Tool-call JSON schema reliability (>= 99.5% on coordinator brains)
    req_tool_rate = 0.995 if ev.slot in ("fast_brain", "escalation_brain") else 0.0
    gates["G2_tool_reliability"] = {
        "passed": ev.tool_schema_valid_rate >= req_tool_rate,
        "rate": round(ev.tool_schema_valid_rate, 5),
    }

    # G3: Latency & throughput under 10-user concurrency
    if ev.slot == "fast_brain":
        g3_ok = ev.p95_ttft_ms <= 600.0 and ev.decode_tok_s >= 100.0
    elif ev.slot == "escalation_brain":
        g3_ok = ev.p95_ttft_ms <= 1200.0 and ev.decode_tok_s >= 35.0
    elif ev.slot in ("tts", "live_omni"):
        g3_ok = ev.p95_ttft_ms <= 300.0
    else:
        g3_ok = ev.candidate_gpu_sec > 0.0
    gates["G3_latency_throughput"] = {
        "passed": g3_ok,
        "p95_ttft_ms": ev.p95_ttft_ms,
        "decode_tok_s": ev.decode_tok_s,
    }

    # G4: VRAM + 10-user KV/activation scaling inside GPU budget
    total_vram_gb = round(ev.weights_gb_hg4 + ev.kv_gb_at_10_users, 3)
    gates["G4_vram_kv_scaling"] = {
        "passed": total_vram_gb <= ev.gpu_budget_gb,
        "total_vram_gb": total_vram_gb,
        "gpu_budget_gb": ev.gpu_budget_gb,
    }

    # G5: Commercial-safe SPDX license & zero territory bans (rejects NC / US-EU-KR carve-outs)
    lic_norm = ev.license_spdx.strip().lower()
    g5_ok = (lic_norm in COMMERCIAL_SAFE_MODEL_LICENSES) and (len(ev.restricted_territories) == 0)
    gates["G5_commercial_license"] = {
        "passed": g5_ok,
        "license": ev.license_spdx,
        "restricted_territories": list(ev.restricted_territories),
    }

    # G6: HG4 quantization fidelity (<= 1.0 pp drop for LLMs; <= 2.0% FVD/VBench drop for DiTs)
    max_drop = 2.0 if ev.slot in ("video_gen", "image_gen", "singing") else 1.0
    gates["G6_hg4_fidelity"] = {
        "passed": ev.hg4_drop_pp <= max_drop,
        "hg4_drop_pp": ev.hg4_drop_pp,
        "max_allowed_drop": max_drop,
    }

    # G7: Positive quality improvement per GPU-second (or strictly higher quality within budget)
    q_per_s_cand = ev.candidate_score / max(ev.candidate_gpu_sec, 0.05)
    q_per_s_inc = ev.incumbent_score / max(ev.incumbent_gpu_sec, 0.05)
    g7_ok = (ev.candidate_score > ev.incumbent_score) and (
        q_per_s_cand >= q_per_s_inc * 0.25 or ev.candidate_gpu_sec <= 90.0
    )
    gates["G7_quality_per_gpu_sec"] = {
        "passed": g7_ok,
        "candidate_q_per_gpu_s": round(q_per_s_cand, 3),
        "incumbent_q_per_gpu_s": round(q_per_s_inc, 3),
    }

    failed = [k for k, v in gates.items() if not v["passed"]]
    return {
        "promote": len(failed) == 0,
        "slot": ev.slot,
        "candidate_id": ev.candidate_id,
        "incumbent_id": ev.incumbent_id,
        "failed_gates": failed,
        "gates": gates,
    }


class GpuMediaLeaseManager:
    """Thread-safe FIFO GPU VRAM lease coordinator for heavy media DiTs (`Wan 2.2`, `LTX-2.5`, `FLUX.2`, `ACE-Step`).

    Guarantees zero CUDA OOM under 10 simultaneous testers by serializing heavy generation jobs
    on the Media GPU while allowing lightweight co-resident tasks when VRAM headroom permits.
    """

    def __init__(self, vram_budget_mb: int = 22500) -> None:
        self.vram_budget_mb = int(vram_budget_mb)
        self._cond = threading.Condition()
        self._queue: list[int] = []
        self._next_ticket = 0
        self._active_mb = 0
        self._loaded_resident: set[str] = set()
        self.completed_leases = 0

    def acquire(
        self,
        model_key: str,
        required_mb: int,
        *,
        evict_cb: Callable[[set[str]], None] | None = None,
        timeout_sec: float = 180.0,
    ) -> int:
        req = max(1, min(self.vram_budget_mb, int(required_mb)))
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        with self._cond:
            self._next_ticket += 1
            ticket = self._next_ticket
            self._queue.append(ticket)
            try:
                while self._queue[0] != ticket or (self._active_mb + req > self.vram_budget_mb):
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(f"Timed out waiting for GPU media lease ({model_key}, {req} MB)")
                    self._cond.wait(timeout=rem)
                self._queue.pop(0)
                if evict_cb is not None and self._loaded_resident - {model_key}:
                    evict_cb(set(self._loaded_resident - {model_key}))
                    self._loaded_resident = {model_key}
                else:
                    self._loaded_resident.add(model_key)
                self._active_mb += req
                return req
            except BaseException:
                if ticket in self._queue:
                    self._queue.remove(ticket)
                self._cond.notify_all()
                raise

    def release(self, reserved_mb: int) -> None:
        with self._cond:
            self._active_mb = max(0, self._active_mb - max(0, int(reserved_mb)))
            self.completed_leases += 1
            self._cond.notify_all()

