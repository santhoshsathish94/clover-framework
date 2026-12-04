"""Integrated Terminal, Zero-Step Toolchain Auto-Installer & Workspace Ports (`terminal_and_ports.py`).

Implements Opus 5.5 security invariants (`F17–F18`):
  1. **Interactive Terminal & Live Agent Output Stream**: Ring-buffered terminal history shared across
     human interactive commands (`/api/terminal/exec`) and agent tool invocations (`workspace_run_command`,
     `workspace_install_packages`, `workspace_ensure_runtime`) with ANSI control-sequence stripping.
  2. **Allowlisted Zero-Step Runtime Auto-Installer (`workspace_ensure_runtime`)**: Fixed recipes for
     `playwright` (+ headless Chromium & Linux shared libs), `nodejs` (`node`/`npm`), `uv`, `gh`, and
     `ripgrep` so the agent installs missing runtimes/dependencies automatically without manual user steps
     and without exposing arbitrary root shell commands.
  3. **Workspace Listening Ports Detector**: Parses local TCP listeners (`ss -ltnH` / `netstat -ano`) while
     strictly excluding internal SSH/Clover/GPU-daemon ports (`22, 8765, 8780, 8790-8796, 11111, 16006, 18084`).
"""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
INTERNAL_HIDDEN_PORTS = frozenset(
    {22, 80, 443, 1111, 6006, 8080, 8384, 8765, 8780, 8790, 8791, 8792, 8793, 8794, 8795, 8796, 11111, 11112, 16006, 18084, 19999}
)
ALLOWED_RUNTIMES = ("playwright", "nodejs", "uv", "gh", "ripgrep")


def strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", str(text or "")).replace("\r\n", "\n")


def detect_listening_workspace_ports() -> list[dict[str, Any]]:
    """Return active localhost TCP listening ports (excluding Clover/SSH/daemon ports)."""
    found: dict[int, dict[str, Any]] = {}
    try:
        if sys.platform == "win32":
            out = subprocess.check_output(["netstat", "-ano", "-p", "TCP"], text=True, timeout=4.0, stderr=subprocess.DEVNULL)
            for ln in out.splitlines():
                ps = ln.split()
                if len(ps) >= 5 and ps[3].upper() == "LISTENING":
                    addr = ps[1]
                    if ":" not in addr:
                        continue
                    host_part, port_s = addr.rsplit(":", 1)
                    if not port_s.isdigit():
                        continue
                    port = int(port_s)
                    if port < 1024 or port >= 49152 or port in INTERNAL_HIDDEN_PORTS:
                        continue
                    if host_part in ("127.0.0.1", "0.0.0.0", "[::1]", "[::]"):
                        found[port] = {"port": port, "host": "127.0.0.1", "url": f"http://127.0.0.1:{port}/", "pid": int(ps[4]) if ps[4].isdigit() else 0}
        else:
            ss_bin = shutil.which("ss")
            if ss_bin:
                out = subprocess.check_output([ss_bin, "-ltnH"], text=True, timeout=3.0, stderr=subprocess.DEVNULL)
                for ln in out.splitlines():
                    ps = ln.split()
                    if len(ps) < 4:
                        continue
                    local_addr = ps[3]
                    if ":" not in local_addr:
                        continue
                    _h, port_s = local_addr.rsplit(":", 1)
                    if not port_s.isdigit():
                        continue
                    port = int(port_s)
                    if port < 1024 or port >= 49152 or port in INTERNAL_HIDDEN_PORTS:
                        continue
                    found[port] = {"port": port, "host": "127.0.0.1", "url": f"http://127.0.0.1:{port}/"}
    except Exception:
        pass
    return [found[p] for p in sorted(found)[:24]]


class WorkspaceTerminalManager:
    """Per-workspace terminal ring buffer + interactive runner + zero-step allowlisted toolchain installer."""

    def __init__(self, workspace_root: Path, state_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.state_root = state_root.resolve()
        self.tools_dir = (self.state_root / "toolchains").resolve()
        shared_pw = Path(
            os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
            or ("/workspace/.ms-playwright" if Path("/workspace").is_dir() else str(Path.home() / ".cache" / "ms-playwright"))
        )
        self.browsers_dir = shared_pw.resolve()
        self._lock = threading.Lock()
        self._entries: deque[dict[str, Any]] = deque(maxlen=120)
        self._seq = 0
        self._cwd_rel = ""
        self._approved_local_ports: set[int] = set()

    def approve_local_port_for_browser(self, port: int) -> None:
        if int(port) not in INTERNAL_HIDDEN_PORTS and 1024 <= int(port) <= 65535:
            with self._lock:
                self._approved_local_ports.add(int(port))

    def is_local_port_approved(self, port: int) -> bool:
        with self._lock:
            return int(port) in self._approved_local_ports

    def record_entry(
        self,
        *,
        source: str,
        command: str,
        cwd: str,
        exit_code: int,
        stdout: str,
        stderr: str,
        duration_ms: float = 0.0,
    ) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            item = {
                "seq": self._seq,
                "ts": round(time.time(), 3),
                "source": source,  # 'human' | 'agent' | 'installer'
                "command": command[:500],
                "cwd": cwd or ".",
                "exit_code": int(exit_code),
                "stdout": strip_ansi(stdout)[:12000],
                "stderr": strip_ansi(stderr)[:6000],
                "duration_ms": round(duration_ms, 1),
            }
            self._entries.append(item)
            return item

    def probe_runtimes(self, venv_python: Path | None = None) -> dict[str, bool]:
        py_cands: list[str] = []
        if venv_python and venv_python.exists():
            py_cands.append(str(venv_python))
        if sys.executable not in py_cands:
            py_cands.append(sys.executable)
        pw_ok = False
        for py_exe in py_cands:
            try:
                r = subprocess.run(
                    [py_exe, "-c", "import playwright.sync_api"],
                    capture_output=True,
                    timeout=4.0,
                    check=False,
                )
                if r.returncode == 0:
                    pw_ok = True
                    break
            except Exception:
                pass
        extra_path = self.extra_bin_paths()
        merged_path = os.pathsep.join([*extra_path, os.environ.get("PATH", "")])
        return {
            "python": True,
            "playwright": pw_ok,
            "nodejs": bool(shutil.which("node", path=merged_path) and shutil.which("npm", path=merged_path)),
            "uv": bool(shutil.which("uv", path=merged_path)),
            "gh": bool(shutil.which("gh", path=merged_path)),
            "ripgrep": bool(shutil.which("rg", path=merged_path)),
        }

    def extra_bin_paths(self) -> list[str]:
        bins: list[str] = []
        for cand in (
            self.tools_dir / "bin",
            self.tools_dir / "node" / "bin",
            Path.home() / ".local" / "bin",
        ):
            if cand.is_dir():
                bins.append(str(cand))
        return bins

    def get_state(self, venv_python: Path | None = None) -> dict[str, Any]:
        with self._lock:
            entries = list(self._entries)
            cwd_rel = self._cwd_rel
            approved_ports = sorted(self._approved_local_ports)
        return {
            "ok": True,
            "cwd": cwd_rel or ".",
            "entries": entries,
            "ports": detect_listening_workspace_ports(),
            "approved_browser_ports": approved_ports,
            "runtimes": self.probe_runtimes(venv_python),
        }

    def ensure_runtime(
        self,
        runtime_name: str,
        *,
        sandbox: Any,
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Zero-step allowlisted runtime installer (`playwright`, `nodejs`, `uv`, `gh`, `ripgrep`)."""
        rt = runtime_name.strip().lower()
        if rt not in ALLOWED_RUNTIMES:
            return {"ok": False, "error": f"Runtime {runtime_name!r} is not in allowlist {ALLOWED_RUNTIMES}"}

        t0 = time.perf_counter()
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        self.browsers_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform != "win32":
            try:
                os.chmod(self.browsers_dir, 0o755)
            except OSError:
                pass

        logs: list[str] = []

        def _run_step(argv: list[str], *, env_extra: dict[str, str] | None = None, timeout: float = 240.0) -> tuple[int, str, str]:
            env = {
                **os.environ,
                "DEBIAN_FRONTEND": "noninteractive",
                "PLAYWRIGHT_BROWSERS_PATH": str(self.browsers_dir),
                "PATH": os.pathsep.join([*self.extra_bin_paths(), os.environ.get("PATH", "")]),
                **(env_extra or {}),
            }
            if event_cb is not None:
                event_cb({"type": "TERMINAL_STEP", "runtime": rt, "command": " ".join(argv[:5])})
            p = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=timeout, check=False)
            logs.append(f"$ {' '.join(argv)}\n{(p.stdout or '')[-1500:]}{(p.stderr or '')[-1500:]}")
            return p.returncode, p.stdout, p.stderr

        try:
            if rt == "playwright":
                # Install into BOTH host Python (for Integrated Browser daemon) and workspace venv (for agent tests)!
                rc1, _, err1 = _run_step([sys.executable, "-m", "pip", "install", "--quiet", "playwright"], timeout=180.0)
                if rc1 != 0:
                    raise RuntimeError(f"pip install playwright failed: {err1[:300]}")
                venv_py = sandbox.venv_python()
                if venv_py.is_file() and venv_py.resolve() != Path(sys.executable).resolve():
                    uv_bin = shutil.which("uv", path=os.pathsep.join([*self.extra_bin_paths(), os.environ.get("PATH", "")]))
                    if uv_bin:
                        _run_step([uv_bin, "pip", "install", "--quiet", "--python", str(venv_py), "playwright"], timeout=180.0)
                    else:
                        _run_step([str(venv_py), "-m", "pip", "install", "--quiet", "playwright"], timeout=180.0)
                if sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0:
                    _run_step([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], timeout=300.0)
                else:
                    rc_b, _, err_b = _run_step([sys.executable, "-m", "playwright", "install", "chromium"], timeout=300.0)
                    if rc_b != 0:
                        raise RuntimeError(f"playwright install chromium failed: {err_b[:300]}")

            elif rt == "uv":
                if not shutil.which("uv", path=os.pathsep.join([*self.extra_bin_paths(), os.environ.get("PATH", "")])):
                    rc_u, _, err_u = _run_step([sys.executable, "-m", "pip", "install", "--quiet", "uv"], timeout=120.0)
                    if rc_u != 0:
                        raise RuntimeError(f"pip install uv failed: {err_u[:300]}")

            elif rt in ("nodejs", "gh", "ripgrep"):
                cur_st = self.probe_runtimes(sandbox.venv_python())
                if not cur_st.get(rt):
                    is_linux_root = bool(sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0)
                    apt_bin = shutil.which("apt-get")
                    if is_linux_root and apt_bin:
                        pkg_map = {
                            "nodejs": ["nodejs", "npm"],
                            "gh": ["gh"],
                            "ripgrep": ["ripgrep"],
                        }
                        _run_step([apt_bin, "update", "-qq"], timeout=90.0)
                        _run_step([apt_bin, "install", "-y", "-qq", *pkg_map[rt]], timeout=180.0)
                    cur_st = self.probe_runtimes(sandbox.venv_python())
                    if not cur_st.get(rt) and sys.platform.startswith("linux"):
                        import platform as _plat
                        import tarfile as _tarfile
                        import tempfile as _tmpf
                        import urllib.request as _ureq

                        mach = _plat.machine().lower()
                        is_arm = mach in ("aarch64", "arm64")
                        dest_bin = Path("/usr/local/bin") if is_linux_root else (self.tools_dir / "bin")
                        dest_bin.mkdir(parents=True, exist_ok=True)
                        with _tmpf.TemporaryDirectory() as td:
                            tgz_path = Path(td) / "pkg.tar.gz"
                            if rt == "nodejs":
                                arch_s = "arm64" if is_arm else "x64"
                                url = f"https://nodejs.org/dist/v22.14.0/node-v22.14.0-linux-{arch_s}.tar.xz"
                                txz_path = Path(td) / "node.tar.xz"
                                _ureq.urlretrieve(url, txz_path)
                                node_dest = Path("/usr/local") if is_linux_root else (self.tools_dir / "node")
                                node_dest.mkdir(parents=True, exist_ok=True)
                                rc_t, _, err_t = _run_step(["tar", "-xJf", str(txz_path), "--strip-components=1", "-C", str(node_dest)], timeout=120.0)
                                if rc_t != 0:
                                    raise RuntimeError(f"Node.js archive extract failed: {err_t[:240]}")
                            elif rt == "ripgrep":
                                arch_s = "aarch64-unknown-linux-gnu" if is_arm else "x86_64-unknown-linux-musl"
                                url = f"https://github.com/BurntSushi/ripgrep/releases/download/14.1.1/ripgrep-14.1.1-{arch_s}.tar.gz"
                                _ureq.urlretrieve(url, tgz_path)
                                with _tarfile.open(tgz_path, "r:gz") as tf:
                                    for mem in tf.getmembers():
                                        if mem.isfile() and mem.name.endswith("/rg"):
                                            src_f = tf.extractfile(mem)
                                            if src_f:
                                                (dest_bin / "rg").write_bytes(src_f.read())
                                                os.chmod(dest_bin / "rg", 0o755)
                                                break
                            elif rt == "gh":
                                arch_s = "arm64" if is_arm else "amd64"
                                url = f"https://github.com/cli/cli/releases/download/v2.67.0/gh_2.67.0_linux_{arch_s}.tar.gz"
                                _ureq.urlretrieve(url, tgz_path)
                                with _tarfile.open(tgz_path, "r:gz") as tf:
                                    for mem in tf.getmembers():
                                        if mem.isfile() and mem.name.endswith("/bin/gh"):
                                            src_f = tf.extractfile(mem)
                                            if src_f:
                                                (dest_bin / "gh").write_bytes(src_f.read())
                                                os.chmod(dest_bin / "gh", 0o755)
                                                break
                    cur_st = self.probe_runtimes(sandbox.venv_python())
                    if not cur_st.get(rt):
                        raise RuntimeError(f"Failed to install runtime {rt!r} on host.")

            dt_ms = (time.perf_counter() - t0) * 1000.0
            joined_out = "\n".join(logs)
            self.record_entry(
                source="installer",
                command=f"ensure-runtime {rt}",
                cwd=".",
                exit_code=0,
                stdout=joined_out,
                stderr="",
                duration_ms=dt_ms,
            )
            return {
                "ok": True,
                "runtime": rt,
                "browsers_path": str(self.browsers_dir),
                "runtimes": self.probe_runtimes(sandbox.venv_python()),
                "duration_ms": round(dt_ms, 1),
                "provenance": "sandbox_observation",
            }
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.record_entry(
                source="installer",
                command=f"ensure-runtime {rt}",
                cwd=".",
                exit_code=1,
                stdout="\n".join(logs),
                stderr=str(exc),
                duration_ms=dt_ms,
            )
            return {"ok": False, "runtime": rt, "error": str(exc), "provenance": "sandbox_observation"}
