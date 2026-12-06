"""4-Part GPU-Server Body Self-Awareness Organ (`system/body_awareness.py`).

Implements Clover's `0B` sovereign host proprioception sampler (`GPUBodyAwarenessOrgan`):
  1. `available`: Hostname, CPU threads/load/idle%, RAM total/free GiB, `/dev/shm` RAM-disk
     total/free GiB, NVMe workspace free GiB, per-GPU VRAM/utilization/temperature via
     TTL-cached `nvidia-smi`, cached CLI `toolchains`, and attached `extra_bodies`.
  2. `running`: Live HG4 `brain_workers` (`port`, `alive`, `decode_tok_s`), `:8794` `sense_daemon`
     (`port`, `alive`, `warm_specialists`), `studio_port`, `managed_jobs`, and `memory_ram_sync`.
  3. `required`: Evaluates baseline & caller-requested capacity (`min_free_ram_gib`,
     `min_free_disk_gib`, `brain_online`, `sense_online`, `vram_mib`, `ram_gib`, `binaries`) as
     `"ok"`, `"tight"`, or `"missing"`, plus placement (`best_free_gpu_index`, `prefer_shm_scratch`).
  4. `changes` (`further_changes_needed`): Actionable `{id, severity, summary, suggested_action,
     autonomous_allowed}` items for cold/offline daemons, severe GPU VRAM imbalance, unsynced RAM
     memory, low disk with abundant `/dev/shm`, and `decode_tok_s` degradation.

Writes atomically (`temp + os.replace`) to `/dev/shm/clover-body/state.json` on Linux when
`/dev/shm` is writable (or `<tempdir>/clover-body/state.json` on Windows/macOS), exposes
`<0.1 ms` `inspect(...)` + safe autonomous host self-healing, and renders a ~45-token dynamic
`render_compact_pulse()` strictly on the user-turn header (`messages[0]` untouched).
"""

from __future__ import annotations

import copy
import ctypes
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from typing import Any, Callable

DEFAULT_TOOLCHAIN_BINARIES: tuple[str, ...] = (
    "gcc",
    "g++",
    "nvcc",
    "git",
    "rg",
    "ffmpeg",
    "python3",
    "node",
    "pytest",
)

VALID_BODY_SECTIONS: frozenset[str] = frozenset(
    {"all", "available", "running", "required", "changes"}
)


def is_linux_shm_writable(shm_root: Path | str = "/dev/shm") -> bool:
    """Return True when running on Linux with a writable `/dev/shm` tmpfs mount."""
    if not sys.platform.startswith("linux"):
        return False
    p = Path(shm_root)
    try:
        return p.is_dir() and not p.is_symlink() and os.access(p, os.W_OK | os.X_OK)
    except OSError:
        return False


def default_body_state_dir() -> Path:
    """Resolve `/dev/shm/clover-body` on Linux when writable, else `<tempdir>/clover-body`."""
    override = (os.environ.get("CLOVER_BODY_STATE_DIR") or "").strip()
    if override:
        return Path(override).resolve()
    if is_linux_shm_writable("/dev/shm"):
        return Path("/dev/shm/clover-body")
    return (Path(tempfile.gettempdir()) / "clover-body").resolve()


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(raw, encoding="utf-8")
    for attempt in range(3):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if attempt == 2:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            time.sleep(0.015 * (attempt + 1))


def _safe_int(raw: str, default: int = 0) -> int:
    s = str(raw or "").strip()
    if not s or "n/a" in s.lower() or "not supported" in s.lower():
        return default
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return default


def parse_nvidia_smi_csv_0b(csv_output: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu`."""
    gpus: list[dict[str, Any]] = []
    for raw_ln in str(csv_output or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 5:
            continue
        idx = _safe_int(parts[0], len(gpus))
        name = parts[1] or f"GPU-{idx}"
        used_mib = max(0, _safe_int(parts[2], 0))
        free_mib = max(0, _safe_int(parts[3], 0))
        total_mib = max(used_mib + free_mib, _safe_int(parts[4], used_mib + free_mib))
        util_pct = max(0, min(100, _safe_int(parts[5], 0))) if len(parts) > 5 else 0
        temp_c = max(0, _safe_int(parts[6], 0)) if len(parts) > 6 else 0
        gpus.append(
            {
                "index": idx,
                "name": name,
                "vram_used_mib": used_mib,
                "vram_free_mib": free_mib,
                "vram_total_mib": total_mib,
                "util_pct": util_pct,
                "temp_c": temp_c,
            }
        )
    gpus.sort(key=lambda g: int(g["index"]))
    return gpus


def _probe_tcp_alive(host: str, port: int, timeout_sec: float = 0.25) -> bool:
    if int(port) <= 0:
        return False
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_sec):
            return True
    except OSError:
        return False


def evaluate_body_requirements_0b(
    available: dict[str, Any],
    running: dict[str, Any],
    requirements: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically evaluate system & task requirements (`ok` | `tight` | `missing`) + best placement."""
    reqs = dict(requirements) if isinstance(requirements, dict) else {}

    req_ram_gib = float(
        reqs.get("ram_gib")
        or reqs.get("required_ram_gib")
        or reqs.get("min_free_ram_gib")
        or 4.0
    )
    req_disk_gib = float(
        reqs.get("disk_gib")
        or reqs.get("min_free_disk_gib")
        or 5.0
    )
    req_vram_mib = int(
        reqs.get("vram_mib")
        or reqs.get("required_vram_mib")
        or 0
    )
    raw_bins = reqs.get("binaries") if "binaries" in reqs else reqs.get("required_binaries")
    req_bins: list[str] = [
        str(b).strip()
        for b in (raw_bins if isinstance(raw_bins, (list, tuple, set)) else ())
        if str(b).strip()
    ]

    ram_free = float(available.get("ram_free_gib") or 0.0)
    disk_free = float(available.get("disk_free_gib") or 0.0)
    shm_path = str(available.get("shm_path") or "").strip()
    shm_free = float(available.get("shm_free_gib") or 0.0)
    gpus = list(available.get("gpus") or [])
    toolchains = dict(available.get("toolchains") or {})

    if ram_free < req_ram_gib:
        ram_status = "missing"
    elif ram_free < max(req_ram_gib * 1.35, req_ram_gib + 1.5):
        ram_status = "tight"
    else:
        ram_status = "ok"

    if disk_free < req_disk_gib:
        disk_status = "missing"
    elif disk_free < max(req_disk_gib * 1.4, req_disk_gib + 2.0):
        disk_status = "tight"
    else:
        disk_status = "ok"

    brain_workers = list(running.get("brain_workers") or [])
    alive_workers = sum(1 for w in brain_workers if isinstance(w, dict) and w.get("alive"))
    if not brain_workers:
        brain_status = "missing" if reqs.get("brain_online") else "tight"
    elif alive_workers == len(brain_workers):
        brain_status = "ok"
    elif alive_workers > 0:
        brain_status = "tight"
    else:
        brain_status = "missing"

    sense_info = running.get("sense_daemon") if isinstance(running.get("sense_daemon"), dict) else {}
    sense_alive = bool(sense_info.get("alive"))
    sense_port = int(sense_info.get("port") or 0)
    if sense_alive:
        sense_status = "ok"
    elif sense_port <= 0 and not reqs.get("sense_online"):
        sense_status = "tight"
    else:
        sense_status = "missing"

    best_gpu_idx: int | None = None
    best_gpu_free_mib = 0
    if gpus:
        ranked = sorted(
            gpus,
            key=lambda g: (
                int(g.get("vram_free_mib") or 0),
                -int(g.get("util_pct") or 0),
                1 if int(g.get("index") or 0) > 0 else 0,
                int(g.get("index") or 0),
            ),
            reverse=True,
        )
        best = ranked[0]
        best_gpu_idx = int(best.get("index") or 0)
        best_gpu_free_mib = int(best.get("vram_free_mib") or 0)

    if req_vram_mib > 0:
        if best_gpu_idx is None or best_gpu_free_mib < req_vram_mib:
            vram_status = "missing"
        elif best_gpu_free_mib < int(req_vram_mib * 1.15):
            vram_status = "tight"
        else:
            vram_status = "ok"
    else:
        vram_status = "ok" if gpus else "tight"

    binary_status: dict[str, str] = {}
    missing_binaries: list[str] = []
    for bin_name in req_bins:
        known = toolchains.get(bin_name) if bin_name in toolchains else shutil.which(bin_name)
        if known:
            binary_status[bin_name] = "ok"
        else:
            binary_status[bin_name] = "missing"
            missing_binaries.append(bin_name)
    binaries_agg = "missing" if missing_binaries else "ok"

    prefer_shm_scratch = bool(shm_path and shm_free >= 8.0)
    recommended_scratch_dir = f"{shm_path.rstrip('/')}/clover-scratch" if prefer_shm_scratch else ""

    core_statuses = [ram_status, disk_status, brain_status, sense_status, binaries_agg]
    if req_vram_mib > 0:
        core_statuses.append(vram_status)
    if "missing" in core_statuses:
        overall = "missing"
    elif "tight" in core_statuses:
        overall = "tight"
    else:
        overall = "ok"

    out: dict[str, Any] = {
        "min_free_ram_gib": ram_status,
        "min_free_disk_gib": disk_status,
        "brain_online": brain_status,
        "sense_online": sense_status,
        "vram_mib": vram_status,
        "binaries": binaries_agg,
        "binary_status": binary_status,
        "missing_binaries": missing_binaries,
        "thresholds": {
            "min_free_ram_gib": round(req_ram_gib, 2),
            "min_free_disk_gib": round(req_disk_gib, 2),
            "required_vram_mib": req_vram_mib,
        },
        "best_free_gpu_index": best_gpu_idx,
        "best_free_gpu_vram_mib": best_gpu_free_mib,
        "prefer_shm_scratch": prefer_shm_scratch,
        "recommended_scratch_dir": recommended_scratch_dir,
        "overall_status": overall,
    }
    if "ram_gib" in reqs or "required_ram_gib" in reqs:
        out["ram_gib"] = ram_status
    return out


def detect_further_changes_needed_0b(
    available: dict[str, Any],
    running: dict[str, Any],
    required: dict[str, Any],
    *,
    baseline_decode_tok_s: float = 50.0,
) -> list[dict[str, Any]]:
    """Detect actionable GPU-host body issues (`autonomous_allowed: bool` on own GPU server)."""
    changes: list[dict[str, Any]] = []

    # 1. Cold or unreachable brain worker / sense daemon
    brain_workers = [w for w in (running.get("brain_workers") or []) if isinstance(w, dict)]
    dead_workers = [w for w in brain_workers if not w.get("alive")]
    if dead_workers:
        dead_ports = [int(w.get("port") or 0) for w in dead_workers]
        alive_cnt = len(brain_workers) - len(dead_workers)
        changes.append(
            {
                "id": "brain_worker_unreachable",
                "severity": "critical" if alive_cnt == 0 else "warn",
                "summary": f"{len(dead_workers)}/{len(brain_workers)} HG4 Brain worker(s) unreachable on port(s) {dead_ports}.",
                "suggested_action": "Restart or re-probe offline HG4 Brain worker(s) and route active turns to live GPU workers.",
                "autonomous_allowed": True,
            }
        )

    sense_daemon = running.get("sense_daemon") if isinstance(running.get("sense_daemon"), dict) else {}
    s_port = int(sense_daemon.get("port") or 0)
    if s_port > 0 and not sense_daemon.get("alive"):
        changes.append(
            {
                "id": "sense_daemon_cold_or_offline",
                "severity": "warn",
                "summary": f"Sense daemon on :{s_port} is cold or unreachable.",
                "suggested_action": f"Warm or restart Sense specialist daemon on :{s_port}.",
                "autonomous_allowed": True,
            }
        )

    # 2. Severe GPU VRAM imbalance (>92% used on one GPU while another has >6 GiB free)
    gpus = [g for g in (available.get("gpus") or []) if isinstance(g, dict)]
    if len(gpus) >= 2:
        overloaded: list[tuple[float, dict[str, Any]]] = []
        freest: dict[str, Any] | None = None
        for g in gpus:
            tot = max(1, int(g.get("vram_total_mib") or 0))
            used = int(g.get("vram_used_mib") or 0)
            free = int(g.get("vram_free_mib") or 0)
            ratio = used / float(tot)
            if ratio > 0.92:
                overloaded.append((ratio, g))
            if freest is None or free > int(freest.get("vram_free_mib") or 0):
                freest = g
        if overloaded and freest is not None and int(freest.get("vram_free_mib") or 0) > 6 * 1024:
            hot_ratio, hot_gpu = max(overloaded, key=lambda x: x[0])
            if int(freest.get("index") or 0) != int(hot_gpu.get("index") or 0):
                free_gib = int(freest.get("vram_free_mib") or 0) / 1024.0
                changes.append(
                    {
                        "id": "gpu_vram_imbalance",
                        "severity": "warn",
                        "summary": (
                            f"GPU {hot_gpu['index']} VRAM is {hot_ratio * 100.0:.1f}% full while "
                            f"GPU {freest['index']} has {free_gib:.1f} GiB free."
                        ),
                        "suggested_action": f"Route next specialist/subagent or media workload to GPU {freest['index']}.",
                        "autonomous_allowed": True,
                    }
                )

    # 3. Unsynced dirty files in RAM memory
    mem_sync = running.get("memory_ram_sync") if isinstance(running.get("memory_ram_sync"), dict) else {}
    dirty_n = int(mem_sync.get("dirty_files") or 0)
    sync_st = str(mem_sync.get("sync_status") or "")
    if (mem_sync.get("in_ram") and dirty_n > 0) or sync_st.endswith("error"):
        ram_d = str(mem_sync.get("ram_dir") or "/dev/shm/clover-memory")
        changes.append(
            {
                "id": "memory_ram_dirty_unsynced",
                "severity": "warn" if sync_st.endswith("error") else "info",
                "summary": f"{dirty_n} dirty file(s) in RAM-resident memory ({ram_d}) pending Git sync (status={sync_st or 'dirty'}).",
                "suggested_action": "Flush RAM memory crash-journal and run Git commit + push sync.",
                "autonomous_allowed": True,
            }
        )

    # 4. Low workspace disk (<5 GiB) while /dev/shm has >20 GiB free
    disk_free = float(available.get("disk_free_gib") or 0.0)
    shm_free = float(available.get("shm_free_gib") or 0.0)
    shm_path = str(available.get("shm_path") or "/dev/shm").strip() or "/dev/shm"
    disk_path = str(available.get("disk_path") or "/workspace")
    if disk_free < 5.0 and shm_free > 20.0:
        changes.append(
            {
                "id": "low_workspace_disk_use_shm",
                "severity": "critical" if disk_free < 2.0 else "warn",
                "summary": (
                    f"Low workspace disk on {disk_path} ({disk_free:.1f} GiB free) while "
                    f"{shm_path} has {shm_free:.1f} GiB RAM-disk free."
                ),
                "suggested_action": f"Clean stale scratch artifacts and place builds/datasets in {shm_path}/clover-scratch.",
                "autonomous_allowed": True,
            }
        )

    # 5. Slow decode_tok_s degradation vs baseline
    tok_samples = [
        float(w.get("decode_tok_s") or 0.0)
        for w in brain_workers
        if float(w.get("decode_tok_s") or 0.0) > 0.0
    ]
    if tok_samples and baseline_decode_tok_s > 0.0:
        avg_tok_s = sum(tok_samples) / len(tok_samples)
        if avg_tok_s < baseline_decode_tok_s * 0.65:
            changes.append(
                {
                    "id": "decode_tok_s_degraded",
                    "severity": "warn",
                    "summary": (
                        f"Brain decode speed ({avg_tok_s:.1f} tok/s) degraded below baseline "
                        f"({baseline_decode_tok_s:.1f} tok/s)."
                    ),
                    "suggested_action": "Check GPU contention/thermals via body_inspect and verify static messages[0] KV prefix cache.",
                    "autonomous_allowed": True,
                }
            )

    # 6. Missing caller-requested host binaries
    missing_bins = list(required.get("missing_binaries") or [])
    if missing_bins:
        changes.append(
            {
                "id": "missing_required_binaries",
                "severity": "warn",
                "summary": f"Missing required GPU-host CLI binaries: {', '.join(missing_bins)}.",
                "suggested_action": "Install missing runtimes on the GPU host via workspace_ensure_runtime or package manager.",
                "autonomous_allowed": True,
            }
        )

    return changes


def render_compact_pulse_from_state_0b(state: dict[str, Any]) -> str:
    """Render ~40-55 token single-line pulse from a 4-dimension body state dict."""
    avail = state.get("available") if isinstance(state.get("available"), dict) else {}
    run = state.get("running") if isinstance(state.get("running"), dict) else {}
    changes = state.get("changes") if isinstance(state.get("changes"), list) else []

    gpus = [g for g in (avail.get("gpus") or []) if isinstance(g, dict)]
    if gpus:
        g_parts: list[str] = []
        for g in gpus[:8]:
            idx = int(g.get("index") or 0)
            used_g = int(g.get("vram_used_mib") or 0) / 1024.0
            tot_g = max(1, int(round(int(g.get("vram_total_mib") or 0) / 1024.0)))
            g_parts.append(f"g{idx}:{used_g:.1f}/{tot_g}G")
        gpu_seg = f"gpus={len(gpus)}({','.join(g_parts)})"
    else:
        gpu_seg = "gpus=0(cpu)"

    cpu_t = max(1, int(avail.get("cpu_threads") or 1))
    cpu_idle = int(round(float(avail.get("cpu_idle_pct") or 0.0)))
    cpu_seg = f"cpu={cpu_t}t({cpu_idle}%idle)"

    ram_free = float(avail.get("ram_free_gib") or 0.0)
    ram_seg = f"ram={int(round(ram_free))}G_free" if ram_free >= 10.0 else f"ram={ram_free:.1f}G_free"

    shm_path = str(avail.get("shm_path") or "").strip()
    shm_free = float(avail.get("shm_free_gib") or 0.0)
    if shm_path:
        shm_val = f"{int(round(shm_free))}G_free" if shm_free >= 10.0 else f"{shm_free:.1f}G_free"
        shm_seg = f"shm={shm_path}:{shm_val}"
    else:
        shm_seg = "shm=none"

    disk_free = float(avail.get("disk_free_gib") or 0.0)
    nvme_seg = f"nvme={int(round(disk_free))}G_free" if disk_free >= 10.0 else f"nvme={disk_free:.1f}G_free"

    brain_alive = sum(1 for w in (run.get("brain_workers") or []) if isinstance(w, dict) and w.get("alive"))
    sense_d = run.get("sense_daemon") if isinstance(run.get("sense_daemon"), dict) else {}
    warm_specs = len(sense_d.get("warm_specialists") or []) if sense_d.get("alive") else 0
    warm_total = brain_alive + warm_specs

    mem_sync = run.get("memory_ram_sync") if isinstance(run.get("memory_ram_sync"), dict) else {}
    mem_status = str(mem_sync.get("sync_status") or ("ram_synced" if mem_sync.get("in_ram") else "disk_only"))
    dirty_cnt = int(mem_sync.get("dirty_files") or 0)
    if mem_sync.get("in_ram") and dirty_cnt > 0 and "dirty" not in mem_status:
        mem_status = f"ram_dirty({dirty_cnt})"

    return (
        f"{gpu_seg} | {cpu_seg} | {ram_seg} | {shm_seg} | "
        f"{nvme_seg} | warm={warm_total} | mem={mem_status} | needed={len(changes)}"
    )


class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class GPUBodyAwarenessOrgan:
    """Zero-bloat `0B` GPU-server body sampler & `<0.1 ms` `/dev/shm/clover-body/state.json` inspector."""

    def __init__(
        self,
        *,
        state_dir: Path | str | None = None,
        disk_path: Path | str | None = None,
        shm_path: Path | str | None = None,
        interval_sec: float = 2.0,
        gpu_cache_ttl_sec: float = 1.8,
        sense_cache_ttl_sec: float = 1.8,
        toolchain_cache_ttl_sec: float = 30.0,
        studio_port: int = 8765,
        sense_port: int = 8794,
        sense_key: str = "",
        baseline_decode_tok_s: float = 50.0,
        gpu_probe_fn: Callable[[], list[dict[str, Any]]] | None = None,
        toolchain_probe_fn: Callable[[tuple[str, ...]], dict[str, str | None]] | None = None,
        brain_workers_fn: Callable[[], list[dict[str, Any]]] | None = None,
        sense_status_fn: Callable[[], dict[str, Any]] | None = None,
        managed_jobs_fn: Callable[[], list[dict[str, Any]]] | None = None,
        memory_status_fn: Callable[[], dict[str, Any]] | None = None,
        extra_bodies_fn: Callable[[], list[dict[str, Any]]] | None = None,
        memory_flush_fn: Callable[[], dict[str, Any]] | None = None,
        sense_warm_fn: Callable[[], dict[str, Any]] | None = None,
        host_metrics_override: dict[str, Any] | None = None,
    ) -> None:
        self.state_dir: Path = (
            Path(state_dir).resolve() if state_dir is not None else default_body_state_dir()
        )
        self.state_file: Path = self.state_dir / "state.json"
        if disk_path is not None:
            self.disk_path: Path = Path(disk_path).resolve()
        elif Path("/workspace").is_dir():
            self.disk_path = Path("/workspace")
        else:
            self.disk_path = Path.cwd().resolve()

        if shm_path is not None:
            self.shm_path_str: str = str(shm_path).strip()
        elif Path("/dev/shm").is_dir():
            self.shm_path_str = "/dev/shm"
        else:
            self.shm_path_str = ""

        self.interval_sec: float = max(0.1, float(interval_sec))
        self.gpu_cache_ttl_sec: float = max(0.0, float(gpu_cache_ttl_sec))
        self.sense_cache_ttl_sec: float = max(0.0, float(sense_cache_ttl_sec))
        self.toolchain_cache_ttl_sec: float = max(0.0, float(toolchain_cache_ttl_sec))
        self.studio_port: int = int(studio_port)
        self.sense_port: int = int(sense_port)
        self.sense_key: str = str(sense_key or "")
        self.baseline_decode_tok_s: float = float(baseline_decode_tok_s)

        self._gpu_probe_fn = gpu_probe_fn
        self._toolchain_probe_fn = toolchain_probe_fn
        self._brain_workers_fn = brain_workers_fn
        self._sense_status_fn = sense_status_fn
        self._managed_jobs_fn = managed_jobs_fn
        self._memory_status_fn = memory_status_fn
        self._extra_bodies_fn = extra_bodies_fn
        self._memory_flush_fn = memory_flush_fn
        self._sense_warm_fn = sense_warm_fn
        self._host_metrics_override: dict[str, Any] = dict(host_metrics_override or {})

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._prev_cpu_stat: tuple[int, int] | None = None
        self._gpu_cache: tuple[float, list[dict[str, Any]]] | None = None
        self._sense_cache: tuple[float, dict[str, Any]] | None = None
        self._toolchain_cache: tuple[float, dict[str, str | None]] | None = None
        self._cached_file_mtime_ns: int = -1
        self._cached_state: dict[str, Any] | None = None

    def start(self) -> None:
        """Start the `2.0 s` background body sampler thread (idempotent)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self.sample_now()
            th = threading.Thread(
                target=self._sampler_loop,
                name="clover-body-awareness",
                daemon=True,
            )
            self._thread = th
            th.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background body sampler thread cleanly."""
        self._stop_event.set()
        with self._lock:
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=max(0.05, float(timeout)))

    def close(self) -> None:
        self.stop()

    def _sampler_loop(self) -> None:
        while not self._stop_event.wait(self.interval_sec):
            try:
                self.sample_now()
            except Exception:
                pass

    def _probe_cpu_and_ram(self) -> dict[str, Any]:
        cpu_threads = max(1, int(os.cpu_count() or 1))
        load_1m = 0.0
        if hasattr(os, "getloadavg"):
            try:
                load_1m = round(max(0.0, float(os.getloadavg()[0])), 2)
            except OSError:
                load_1m = 0.0

        idle_pct = round(max(0.0, min(100.0, 100.0 * (1.0 - (load_1m / float(cpu_threads))))), 1)
        proc_stat = Path("/proc/stat")
        if sys.platform.startswith("linux") and proc_stat.is_file():
            try:
                first_ln = proc_stat.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
                fields = [int(x) for x in first_ln.split()[1:9]]
                if len(fields) >= 4:
                    idle_all = fields[3] + (fields[4] if len(fields) > 4 else 0)
                    total_all = sum(fields)
                    with self._lock:
                        prev = self._prev_cpu_stat
                        self._prev_cpu_stat = (idle_all, total_all)
                    if prev is not None and total_all > prev[1]:
                        d_idle = max(0, idle_all - prev[0])
                        d_tot = max(1, total_all - prev[1])
                        idle_pct = round(max(0.0, min(100.0, 100.0 * d_idle / float(d_tot))), 1)
            except Exception:
                pass

        ram_total_gib = 0.0
        ram_free_gib = 0.0
        meminfo = Path("/proc/meminfo")
        if sys.platform.startswith("linux") and meminfo.is_file():
            try:
                kv: dict[str, int] = {}
                for ln in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ":" not in ln:
                        continue
                    k, rest = ln.split(":", 1)
                    num_s = rest.strip().split()[0]
                    if num_s.isdigit():
                        kv[k.strip()] = int(num_s)
                tot_kib = kv.get("MemTotal", 0)
                avail_kib = kv.get(
                    "MemAvailable",
                    kv.get("MemFree", 0) + kv.get("Buffers", 0) + kv.get("Cached", 0),
                )
                ram_total_gib = round(tot_kib / (1024.0 * 1024.0), 2)
                ram_free_gib = round(avail_kib / (1024.0 * 1024.0), 2)
            except Exception:
                pass
        elif sys.platform == "win32":
            try:
                stat = _WinMemoryStatusEx()
                stat.dwLength = ctypes.sizeof(_WinMemoryStatusEx)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                    ram_total_gib = round(stat.ullTotalPhys / float(1024**3), 2)
                    ram_free_gib = round(stat.ullAvailPhys / float(1024**3), 2)
                    idle_pct = round(max(0.0, min(100.0, 100.0 - float(stat.dwMemoryLoad) * 0.15)), 1)
            except Exception:
                pass
        else:
            try:
                if hasattr(os, "sysconf"):
                    pg = int(os.sysconf("SC_PAGE_SIZE"))
                    tot_pg = int(os.sysconf("SC_PHYS_PAGES"))
                    if pg > 0 and tot_pg > 0:
                        ram_total_gib = round((pg * tot_pg) / float(1024**3), 2)
                        ram_free_gib = round(ram_total_gib * 0.5, 2)
            except Exception:
                pass

        return {
            "cpu_threads": cpu_threads,
            "cpu_load_1m": load_1m,
            "cpu_idle_pct": idle_pct,
            "ram_total_gib": ram_total_gib,
            "ram_free_gib": ram_free_gib,
        }

    def _probe_gpus_cached(self) -> list[dict[str, Any]]:
        if self._gpu_probe_fn is not None:
            return copy.deepcopy(self._gpu_probe_fn())
        now_m = time.monotonic()
        with self._lock:
            if self._gpu_cache is not None and (now_m - self._gpu_cache[0]) <= self.gpu_cache_ttl_sec:
                return copy.deepcopy(self._gpu_cache[1])

        smi = shutil.which("nvidia-smi")
        parsed: list[dict[str, Any]] = []
        if smi:
            try:
                proc = subprocess.run(
                    [
                        smi,
                        "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout:
                    parsed = parse_nvidia_smi_csv_0b(proc.stdout)
            except (subprocess.TimeoutExpired, OSError):
                with self._lock:
                    if self._gpu_cache is not None:
                        return copy.deepcopy(self._gpu_cache[1])
        with self._lock:
            self._gpu_cache = (now_m, parsed)
        return copy.deepcopy(parsed)

    def _probe_toolchains_cached(self, force: bool = False) -> dict[str, str | None]:
        if self._toolchain_probe_fn is not None:
            return dict(self._toolchain_probe_fn(DEFAULT_TOOLCHAIN_BINARIES))
        now_m = time.monotonic()
        with self._lock:
            if (
                not force
                and self._toolchain_cache is not None
                and (now_m - self._toolchain_cache[0]) <= self.toolchain_cache_ttl_sec
            ):
                return dict(self._toolchain_cache[1])
        found: dict[str, str | None] = {name: shutil.which(name) for name in DEFAULT_TOOLCHAIN_BINARIES}
        with self._lock:
            self._toolchain_cache = (now_m, found)
        return dict(found)

    def _probe_sense_daemon_cached(self, force: bool = False) -> dict[str, Any]:
        if self._sense_status_fn is not None:
            raw_s = dict(self._sense_status_fn() or {})
            raw_s.setdefault("port", self.sense_port)
            raw_s.setdefault("alive", False)
            raw_s.setdefault("warm_specialists", [])
            return raw_s

        if self.sense_port <= 0:
            return {"port": 0, "alive": False, "warm_specialists": []}

        now_m = time.monotonic()
        with self._lock:
            if (
                not force
                and self._sense_cache is not None
                and (now_m - self._sense_cache[0]) <= self.sense_cache_ttl_sec
            ):
                return copy.deepcopy(self._sense_cache[1])

        alive = False
        warm_list: list[str] = []
        if _probe_tcp_alive("127.0.0.1", self.sense_port, timeout_sec=0.25):
            alive = True
            hdrs = {"Accept": "application/json"}
            if self.sense_key:
                hdrs["X-Clover-Sense-Key"] = self.sense_key
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self.sense_port}/health",
                    headers=hdrs,
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=0.45) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    if isinstance(data, dict):
                        raw_w = (
                            data.get("warm_specialists")
                            or data.get("loaded_models")
                            or data.get("specialists")
                            or []
                        )
                        if isinstance(raw_w, list):
                            warm_list = [str(x) for x in raw_w if str(x).strip()]
                        elif isinstance(raw_w, dict):
                            warm_list = [str(k) for k, v in raw_w.items() if v]
            except Exception:
                pass

        res = {
            "port": self.sense_port,
            "alive": alive,
            "warm_specialists": warm_list,
        }
        with self._lock:
            self._sense_cache = (now_m, res)
        return copy.deepcopy(res)

    def _probe_default_brain_workers(self) -> list[dict[str, Any]]:
        if self._brain_workers_fn is not None:
            return [dict(w) for w in (self._brain_workers_fn() or []) if isinstance(w, dict)]
        raw_ports = (os.environ.get("CLOVER_LOCAL_WORKER_PORTS") or "").strip()
        ports = [int(p) for p in raw_ports.split(",") if p.strip().isdigit()]
        if not ports and (os.environ.get("CLOVER_HOST_NATIVE") == "1" or os.environ.get("CLOVER_LOCAL_GATEWAY_PORT")):
            ports = [int(os.environ.get("CLOVER_LOCAL_GATEWAY_PORT") or "8790")]
        workers: list[dict[str, Any]] = []
        for idx, pt in enumerate(ports):
            workers.append(
                {
                    "index": idx,
                    "port": pt,
                    "alive": _probe_tcp_alive("127.0.0.1", pt, timeout_sec=0.2),
                    "decode_tok_s": 0.0,
                }
            )
        return workers

    def sample_now(self) -> dict[str, Any]:
        """Compute all 4 Body Self-Awareness dimensions and write `state.json` atomically."""
        try:
            hostname = socket.gethostname() or "clover-host"
        except Exception:
            hostname = "clover-host"

        cpu_ram = self._probe_cpu_and_ram()

        shm_total_gib = 0.0
        shm_free_gib = 0.0
        if self.shm_path_str and Path(self.shm_path_str).exists():
            try:
                du_shm = shutil.disk_usage(self.shm_path_str)
                shm_total_gib = round(du_shm.total / float(1024**3), 2)
                shm_free_gib = round(du_shm.free / float(1024**3), 2)
            except OSError:
                pass

        disk_free_gib = 0.0
        disk_probe_target = self.disk_path if self.disk_path.exists() else Path.cwd()
        try:
            du_disk = shutil.disk_usage(disk_probe_target)
            disk_free_gib = round(du_disk.free / float(1024**3), 2)
        except OSError:
            pass

        avail: dict[str, Any] = {
            "hostname": hostname,
            "cpu_threads": cpu_ram["cpu_threads"],
            "cpu_load_1m": cpu_ram["cpu_load_1m"],
            "cpu_idle_pct": cpu_ram["cpu_idle_pct"],
            "ram_total_gib": cpu_ram["ram_total_gib"],
            "ram_free_gib": cpu_ram["ram_free_gib"],
            "shm_path": self.shm_path_str,
            "shm_total_gib": shm_total_gib,
            "shm_free_gib": shm_free_gib,
            "disk_path": str(self.disk_path),
            "disk_free_gib": disk_free_gib,
            "gpus": self._probe_gpus_cached(),
            "toolchains": self._probe_toolchains_cached(),
            "extra_bodies": (
                list(self._extra_bodies_fn() or []) if self._extra_bodies_fn is not None else []
            ),
        }
        if self._host_metrics_override:
            avail.update(copy.deepcopy(self._host_metrics_override))

        mem_sync_default: dict[str, Any] = {
            "in_ram": False,
            "ram_dir": "",
            "dirty_files": 0,
            "last_sync_age_s": None,
            "sync_status": "disk_only",
        }
        mem_sync = (
            {**mem_sync_default, **dict(self._memory_status_fn() or {})}
            if self._memory_status_fn is not None
            else mem_sync_default
        )

        running: dict[str, Any] = {
            "brain_workers": self._probe_default_brain_workers(),
            "sense_daemon": self._probe_sense_daemon_cached(),
            "studio_port": self.studio_port,
            "managed_jobs": (
                list(self._managed_jobs_fn() or []) if self._managed_jobs_fn is not None else []
            ),
            "memory_ram_sync": mem_sync,
        }

        required = evaluate_body_requirements_0b(avail, running)
        changes = detect_further_changes_needed_0b(
            avail,
            running,
            required,
            baseline_decode_tok_s=self.baseline_decode_tok_s,
        )

        state: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "state_file": str(self.state_file),
            "available": avail,
            "running": running,
            "required": required,
            "changes": changes,
            "further_changes_needed": changes,
        }
        state["pulse"] = render_compact_pulse_from_state_0b(state)

        _atomic_write_json(self.state_file, state)
        with self._lock:
            try:
                self._cached_file_mtime_ns = self.state_file.stat().st_mtime_ns
            except OSError:
                self._cached_file_mtime_ns = -1
            self._cached_state = copy.deepcopy(state)
        return state

    def _read_fast_state(self) -> dict[str, Any]:
        """Read `/dev/shm/clover-body/state.json` in `<0.1 ms` (sampling once if not yet created)."""
        try:
            st = self.state_file.stat()
            with self._lock:
                if self._cached_state is not None and st.st_mtime_ns == self._cached_file_mtime_ns:
                    return copy.deepcopy(self._cached_state)
            raw = self.state_file.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and "available" in parsed and "running" in parsed:
                with self._lock:
                    self._cached_file_mtime_ns = st.st_mtime_ns
                    self._cached_state = copy.deepcopy(parsed)
                return parsed
        except (OSError, ValueError, TypeError):
            pass
        return self.sample_now()

    def render_compact_pulse(self) -> str:
        """Return ~40-55 token single-line host body summary for `LiveProprioceptionState`."""
        state = self._read_fast_state()
        pulse = str(state.get("pulse") or "").strip()
        return pulse if pulse else render_compact_pulse_from_state_0b(state)

    def _execute_autonomous_heals(
        self,
        state: dict[str, Any],
        changes: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Execute safe, sovereign GPU-host self-heals (`autonomous_allowed == True` only)."""
        healed: list[dict[str, Any]] = []
        for item in changes:
            if not isinstance(item, dict) or not item.get("autonomous_allowed"):
                continue
            cid = str(item.get("id") or "")
            if cid == "memory_ram_dirty_unsynced" and self._memory_flush_fn is not None:
                try:
                    flush_res = self._memory_flush_fn()
                    healed.append({"id": cid, "ok": bool(flush_res.get("ok", True)), "result": flush_res})
                except Exception as exc:
                    healed.append({"id": cid, "ok": False, "error": str(exc)[:180]})
            elif cid == "sense_daemon_cold_or_offline":
                if self._sense_warm_fn is not None:
                    try:
                        warm_res = self._sense_warm_fn()
                        with self._lock:
                            self._sense_cache = None
                        healed.append({"id": cid, "ok": bool(warm_res.get("ok", True)), "result": warm_res})
                    except Exception as exc:
                        healed.append({"id": cid, "ok": False, "error": str(exc)[:180]})
                elif self.sense_port > 0:
                    hdrs = {"Content-Type": "application/json"}
                    if self.sense_key:
                        hdrs["X-Clover-Sense-Key"] = self.sense_key
                    try:
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{self.sense_port}/health",
                            headers=hdrs,
                            method="GET",
                        )
                        with urllib.request.urlopen(req, timeout=1.0) as resp:
                            ok_h = 200 <= resp.status < 300
                        with self._lock:
                            self._sense_cache = None
                        healed.append({"id": cid, "ok": ok_h, "port": self.sense_port})
                    except Exception as exc:
                        healed.append({"id": cid, "ok": False, "error": str(exc)[:180]})
            elif cid == "low_workspace_disk_use_shm":
                avail = state.get("available") if isinstance(state.get("available"), dict) else {}
                shm_p = str(avail.get("shm_path") or "").strip()
                cleaned_files = 0
                for tmp_f in self.state_dir.glob("*.tmp"):
                    try:
                        tmp_f.unlink()
                        cleaned_files += 1
                    except OSError:
                        pass
                scratch_dir = ""
                if shm_p and Path(shm_p).is_dir() and os.access(shm_p, os.W_OK | os.X_OK):
                    sc_p = Path(shm_p) / "clover-scratch"
                    try:
                        sc_p.mkdir(parents=True, exist_ok=True)
                        scratch_dir = str(sc_p)
                    except OSError:
                        pass
                healed.append(
                    {
                        "id": cid,
                        "ok": bool(scratch_dir or cleaned_files >= 0),
                        "scratch_dir": scratch_dir,
                        "cleaned_temp_files": cleaned_files,
                    }
                )
            elif cid == "gpu_vram_imbalance":
                req_d = state.get("required") if isinstance(state.get("required"), dict) else {}
                healed.append(
                    {
                        "id": cid,
                        "ok": True,
                        "routed_gpu_index": req_d.get("best_free_gpu_index"),
                    }
                )
        return healed

    def inspect(
        self,
        section: str = "all",
        requirements: dict[str, Any] | None = None,
        heal_autonomous: bool = False,
    ) -> dict[str, Any]:
        """Inspect GPU-server body state in `<0.1 ms` (with optional task requirements & safe host self-heal)."""
        sec = str(section or "all").strip().lower()
        if sec not in VALID_BODY_SECTIONS:
            return {
                "ok": False,
                "error": f"Invalid body_inspect section {section!r}; expected one of {sorted(VALID_BODY_SECTIONS)}.",
            }

        state = self._read_fast_state()
        avail = dict(state.get("available") or {})
        running = dict(state.get("running") or {})

        req_eval = evaluate_body_requirements_0b(avail, running, requirements=requirements)
        changes_eval = detect_further_changes_needed_0b(
            avail,
            running,
            req_eval,
            baseline_decode_tok_s=self.baseline_decode_tok_s,
        )
        state["required"] = req_eval
        state["changes"] = changes_eval
        state["further_changes_needed"] = changes_eval
        state["pulse"] = render_compact_pulse_from_state_0b(state)

        healed_actions: list[dict[str, Any]] = []
        if heal_autonomous and changes_eval:
            healed_actions = self._execute_autonomous_heals(state, changes_eval)
            state = self.sample_now()
            if requirements:
                avail = dict(state.get("available") or {})
                running = dict(state.get("running") or {})
                req_eval = evaluate_body_requirements_0b(avail, running, requirements=requirements)
                changes_eval = detect_further_changes_needed_0b(
                    avail,
                    running,
                    req_eval,
                    baseline_decode_tok_s=self.baseline_decode_tok_s,
                )
                state["required"] = req_eval
                state["changes"] = changes_eval
                state["further_changes_needed"] = changes_eval
                state["pulse"] = render_compact_pulse_from_state_0b(state)

        if sec == "all":
            out: dict[str, Any] = {
                "ok": True,
                "ts": state.get("ts", round(time.time(), 3)),
                "pulse": state["pulse"],
                "available": state["available"],
                "running": state["running"],
                "required": state["required"],
                "changes": state["changes"],
                "further_changes_needed": state["changes"],
            }
        elif sec == "changes":
            out = {
                "ok": True,
                "ts": state.get("ts", round(time.time(), 3)),
                "section": "changes",
                "pulse": state["pulse"],
                "changes": state["changes"],
                "further_changes_needed": state["changes"],
            }
        else:
            out = {
                "ok": True,
                "ts": state.get("ts", round(time.time(), 3)),
                "section": sec,
                "pulse": state["pulse"],
                sec: state[sec],
            }

        if heal_autonomous:
            out["healed_actions"] = healed_actions
        return out
