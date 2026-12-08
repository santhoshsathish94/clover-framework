#!/usr/bin/env python3
"""~120-Line `0B` Autonomic Homeostasis Watchdog (`clover_watchdog.py` — Radical Simplicity Primitive #4).

Uses ZERO neural parameters and ZERO LLM tokens:
1. Inspects `nvidia-smi` for dropped / `ERR!` GPUs (requiring 2 consecutive fault ticks before
   quarantining only the affected GPU port, and lifting quarantine automatically on recovery).
2. Authenticates quarantine updates with `--api-key-file` Bearer token + `application/json`.
3. Optionally restarts crashed local endpoints within a strict `BoundedRestartBudget` (`<=5 / 300s`).
4. Logs only state-transition events into `clover.db:events` (`record_system_event`), never polluting `people`.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

REPO_AI_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_AI_ROOT))


def check_gpu_health_0b(gpu_to_port: dict[int, int]) -> dict[int, str]:
    """Return `{gpu_idx: reason}` ONLY for specific GPUs missing from PCIe or reporting `ERR!`."""
    faults: dict[int, str] = {}
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,temperature.gpu,memory.used", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except FileNotFoundError:
        return {}
    except Exception:
        # Transient timeout on nvidia-smi itself does NOT blindly quarantine all GPUs
        return {}

    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    first_err = combined.splitlines()[0][:140] if combined else f"nvidia-smi rc={proc.returncode}"
    seen_gpus: set[int] = set()
    for ln in (proc.stdout or "").splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if not parts or not parts[0].isdigit():
            continue
        g_idx = int(parts[0])
        seen_gpus.add(g_idx)
        if any("ERR!" in x or "Unknown Error" in x for x in parts) and g_idx in gpu_to_port:
            faults[g_idx] = f"nvidia-smi ERR row: {ln.strip()}"

    if proc.returncode != 0 or "Unable to determine the device handle" in combined:
        for g_idx in gpu_to_port:
            if g_idx not in seen_gpus or re.search(rf"\bGPU\s*{g_idx}\b", combined):
                faults.setdefault(g_idx, first_err)
    return faults


def update_worker_quarantine(lb_url: str, port: int, quarantined: bool, reason: str, api_key: str = "") -> bool:
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{lb_url.rstrip('/')}/v1/lb/quarantine",
        data=json.dumps({"port": port, "quarantined": quarantined, "reason": reason}).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2.5) as r:
            return r.status == 200
    except Exception:
        return False


class BoundedRestartBudget:
    """Allow at most `max_restarts` within `window_sec` before tripping open."""

    def __init__(self, max_restarts: int = 5, window_sec: float = 300.0) -> None:
        self.max_restarts = max_restarts
        self.window_sec = window_sec
        self._history: dict[str, deque[float]] = {}

    def allow_restart(self, name: str, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        dq = self._history.setdefault(name, deque())
        while dq and (ts - dq[0]) > self.window_sec:
            dq.popleft()
        if len(dq) >= self.max_restarts:
            return False
        dq.append(ts)
        return True


def probe_http_alive(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 500
    except urllib.error.HTTPError as exc:
        return 200 <= exc.code < 500
    except Exception:
        return False


class WatchdogMonitor:
    def __init__(
        self,
        *,
        lb_url: str,
        gpu_to_port: dict[int, int],
        api_key: str = "",
        clover_db_path: Path | None = None,
        lb_restart_cmd: list[str] | None = None,
    ) -> None:
        self.lb_url = lb_url
        self.gpu_to_port = dict(gpu_to_port)
        self.api_key = api_key
        self.db = None
        if clover_db_path:
            try:
                from system.clover_db import CloverDB
                self.db = CloverDB(clover_db_path)
            except Exception:
                self.db = None
        self.lb_restart_cmd = lb_restart_cmd
        self.budget = BoundedRestartBudget()
        self._fault_streaks: dict[int, int] = {}
        self._quarantined_active: set[int] = set()

    def step(self) -> dict[str, object]:
        t0 = time.perf_counter()
        raw_faults = check_gpu_health_0b(self.gpu_to_port)
        newly_quarantined: list[int] = []
        recovered: list[int] = []

        for g_idx, port in self.gpu_to_port.items():
            if g_idx in raw_faults:
                self._fault_streaks[g_idx] = self._fault_streaks.get(g_idx, 0) + 1
                if self._fault_streaks[g_idx] >= 2 and port not in self._quarantined_active:
                    if update_worker_quarantine(self.lb_url, port, True, raw_faults[g_idx], self.api_key):
                        self._quarantined_active.add(port)
                        newly_quarantined.append(port)
            else:
                self._fault_streaks[g_idx] = 0
                if port in self._quarantined_active:
                    if update_worker_quarantine(self.lb_url, port, False, "recovered", self.api_key):
                        self._quarantined_active.discard(port)
                        recovered.append(port)

        lb_ok = probe_http_alive(f"{self.lb_url.rstrip('/')}/v1/lb/status")
        restarted_lb = False
        if not lb_ok and self.lb_restart_cmd and self.budget.allow_restart("lb_8790"):
            subprocess.Popen(self.lb_restart_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            restarted_lb = True

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if self.db is not None and (newly_quarantined or recovered or restarted_lb):
            for p_q in newly_quarantined:
                self.db.record_system_event(event_kind="gpu_quarantined", gpu_port=p_q, ok=False, wall_ms=dt_ms)
            for p_r in recovered:
                self.db.record_system_event(event_kind="gpu_recovered", gpu_port=p_r, ok=True, wall_ms=dt_ms)
        return {
            "lb_ok": lb_ok,
            "restarted_lb": restarted_lb,
            "quarantined_active": sorted(self._quarantined_active),
            "wall_ms": dt_ms,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lb-url", default="http://127.0.0.1:8790")
    ap.add_argument("--gpu-map", default="0:8791,1:8792,2:8793,3:8797")
    ap.add_argument("--api-key-file", default="/root/.clover/gateway_key")
    ap.add_argument("--clover-db", default="")
    ap.add_argument("--interval-sec", type=float, default=5.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    gpu_map = {}
    for pair in args.gpu_map.split(","):
        if ":" in pair:
            g_s, p_s = pair.split(":", 1)
            gpu_map[int(g_s.strip())] = int(p_s.strip())

    key = Path(args.api_key_file).read_text(encoding="utf-8").strip() if args.api_key_file and Path(args.api_key_file).is_file() else ""
    mon = WatchdogMonitor(
        lb_url=args.lb_url,
        gpu_to_port=gpu_map,
        api_key=key,
        clover_db_path=Path(args.clover_db) if args.clover_db else None,
    )
    while True:
        try:
            res = mon.step()
            if args.once:
                print(json.dumps(res))
                return
        except Exception as exc:
            if args.once:
                print(json.dumps({"ok": False, "error": str(exc)}))
                return
        time.sleep(max(1.0, args.interval_sec))


if __name__ == "__main__":
    main()
