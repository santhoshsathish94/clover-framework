"""Real Interactive PTY Terminal Backend (`pty_terminal.py` — MIT `xterm.js` Backend).

Provides stateful, interactive terminal sessions with bounded `64 KB` scrollback ring restoration:
  - **POSIX (`os.name == "posix"` — Linux `80.15.7.37` & macOS)**: Uses stdlib `pty.openpty()`,
    `termios`, and `fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))`,
    spawning `$SHELL` / `/bin/bash -i` in its own session (`TERM="xterm-256color"`, `COLORTERM="truecolor"`).
    Supports interactive REPLs (`python3`), `Ctrl+C` (`\\x03`), tab completion, ANSI colors, and `SIGWINCH` resize.
  - **Windows (`os.name == "nt"` — local dev & CI fallback)**: Uses `subprocess.Popen` (`cmd.exe /Q` or
    `powershell.exe -NoLogo`) with raw non-blocking pipe reader threads so cross-platform unit tests and
    POSIX production PTYs share one clean `PTYTerminalManager` contract.
"""

from __future__ import annotations

import codecs
import inspect
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import threading
import time
from typing import Any, Callable

if os.name == "posix":
    import fcntl
    import pty
    import termios
else:  # pragma: no cover - Windows fallback imports
    fcntl = None  # type: ignore[assignment]
    pty = None  # type: ignore[assignment]
    termios = None  # type: ignore[assignment]

MAX_SCROLLBACK_BYTES = 64 * 1024  # 64 KB ring buffer
DEFAULT_MAX_SESSIONS_PER_OWNER = 4
DEFAULT_IDLE_TIMEOUT_SEC = 1800.0
_BARE_LF_RE = re.compile(rb"(?<!\r)\n")

_REDACTED_ENV_KEYS = frozenset(
    {
        "CLOVER_DAEMON_TOKEN",
        "CLOVER_ADMIN_SECRET",
        "CLOVER_SESSION_SECRET",
        "HF_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
    }
)
_CLOVER_SECRET_SUBSTRS = ("KEY", "SECRET", "TOKEN", "PASS", "AUTH")


def _is_redacted_pty_env_key(key: str) -> bool:
    k_up = str(key).upper()
    if k_up in _REDACTED_ENV_KEYS:
        return True
    return k_up.startswith("CLOVER_") and any(s in k_up for s in _CLOVER_SECRET_SUBSTRS)


def _clamp_dims(cols: int, rows: int) -> tuple[int, int]:
    return max(20, min(500, int(cols or 100))), max(5, min(200, int(rows or 28)))


def _callback_accepts_two_positional_args(cb: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(cb)
    except (TypeError, ValueError):
        return False
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(pos_params) >= 2 and pos_params[1].default is inspect.Parameter.empty:
        return True
    return False


def _build_pty_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not _is_redacted_pty_env_key(k)}
    env["TERM"] = "xterm-256color"
    env["COLORTERM"] = "truecolor"
    return env


def _resolve_posix_shell_cmd(explicit_shell: str | None = None) -> list[str]:
    if explicit_shell:
        return [explicit_shell, "-i"]
    cand = os.environ.get("SHELL") or "/bin/bash"
    if not Path(cand).is_file():
        cand = shutil.which("bash") or "/bin/sh"
    base = Path(cand).name.lower()
    if base in ("bash", "zsh", "sh", "dash", "ash"):
        return [cand, "-i"]
    return [cand]


def _posix_pty_child_setup() -> None:
    """Create new POSIX session and acquire slave fd `0` as controlling TTY (`TIOCSCTTY`)."""
    os.setsid()
    if fcntl is not None and termios is not None and hasattr(termios, "TIOCSCTTY"):
        try:
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)
        except OSError:
            pass


class PTYSession:
    """Single interactive PTY (POSIX `openpty`) or non-blocking shell pipe (Windows fallback) session."""

    def __init__(
        self,
        session_id: str,
        cwd: Path,
        *,
        owner_id: str = "project",
        cols: int = 100,
        rows: int = 28,
        on_output: Callable[..., Any] | None = None,
        max_scrollback_bytes: int = MAX_SCROLLBACK_BYTES,
        shell: str | None = None,
    ) -> None:
        self.session_id = str(session_id)
        self.owner_id = str(owner_id or "project")
        self.cwd = cwd.resolve()
        self.cols, self.rows = _clamp_dims(cols, rows)
        self.max_scrollback_bytes = max(1024, int(max_scrollback_bytes))
        self._explicit_shell = shell

        now = time.monotonic()
        self.created_at = now
        self.last_activity = now

        self._lock = threading.Lock()
        self._scrollback = bytearray()
        self._closed = False

        self._primary_cb: tuple[Callable[..., Any], bool] | None = None
        self._extra_cbs: list[tuple[Callable[..., Any], bool]] = []
        if on_output is not None:
            self.set_output_callback(on_output)

        self._master_fd: int | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None

    def set_output_callback(self, on_output: Callable[..., Any] | None) -> None:
        """Set or replace the primary WebSocket output callback attached via `open_or_attach`."""
        with self._lock:
            if on_output is None:
                self._primary_cb = None
            else:
                self._primary_cb = (on_output, _callback_accepts_two_positional_args(on_output))

    def add_output_listener(self, listener: Callable[..., Any]) -> Callable[[], None]:
        """Add an auxiliary output listener and return an unsubscribe function."""
        entry = (listener, _callback_accepts_two_positional_args(listener))
        with self._lock:
            self._extra_cbs.append(entry)

        def _unsub() -> None:
            with self._lock:
                self._extra_cbs = [it for it in self._extra_cbs if it[0] is not listener]

        return _unsub

    def touch(self) -> None:
        with self._lock:
            self.last_activity = time.monotonic()

    def is_alive(self) -> bool:
        with self._lock:
            if self._closed or self._proc is None:
                return False
            return self._proc.poll() is None

    def start(self) -> None:
        if os.name == "posix":
            self._start_posix()
        else:
            self._start_windows()

    def _start_posix(self) -> None:
        assert pty is not None and fcntl is not None and termios is not None
        master_fd, slave_fd = pty.openpty()
        try:
            winsz = struct.pack("HHHH", self.rows, self.cols, 0, 0)
            fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, winsz)
            cmd = _resolve_posix_shell_cmd(self._explicit_shell)
            proc = subprocess.Popen(
                cmd,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                cwd=str(self.cwd),
                env=_build_pty_env(),
                close_fds=True,
                preexec_fn=_posix_pty_child_setup,
            )
        except Exception:
            for fd in (master_fd, slave_fd):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        try:
            os.close(slave_fd)
        except OSError:
            pass

        self._master_fd = master_fd
        self._proc = proc
        t = threading.Thread(
            target=self._posix_reader_loop,
            name=f"clover-pty-{self.session_id[:16]}",
            daemon=True,
        )
        self._reader_thread = t
        t.start()

    def _start_windows(self) -> None:
        if self._explicit_shell:
            cmd = [self._explicit_shell]
            if self._explicit_shell.lower().endswith("powershell.exe"):
                cmd.append("-NoLogo")
        else:
            cmd = ["cmd.exe", "/Q"]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(self.cwd),
            env=_build_pty_env(),
            bufsize=0,
        )
        self._proc = proc
        t = threading.Thread(
            target=self._windows_reader_loop,
            name=f"clover-pty-win-{self.session_id[:16]}",
            daemon=True,
        )
        self._reader_thread = t
        t.start()

    def _emit_chunk(self, raw_chunk: bytes, decoder: codecs.IncrementalDecoder) -> None:
        if not raw_chunk:
            return
        text_piece = decoder.decode(raw_chunk, final=False)
        with self._lock:
            self.last_activity = time.monotonic()
            self._scrollback.extend(raw_chunk)
            overflow = len(self._scrollback) - self.max_scrollback_bytes
            if overflow > 0:
                del self._scrollback[:overflow]
            cbs: list[tuple[Callable[..., Any], bool]] = []
            if self._primary_cb is not None:
                cbs.append(self._primary_cb)
            if self._extra_cbs:
                cbs.extend(self._extra_cbs)

        if text_piece and cbs:
            for fn, two_arg in cbs:
                try:
                    if two_arg:
                        fn(self.session_id, text_piece)
                    else:
                        fn(text_piece)
                except Exception:
                    pass

    def _posix_reader_loop(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            with self._lock:
                fd = self._master_fd
                if self._closed or fd is None:
                    break
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            self._emit_chunk(chunk, decoder)

    def _windows_reader_loop(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        proc = self._proc
        stdout = proc.stdout if proc is not None else None
        if stdout is None:
            return
        while True:
            with self._lock:
                if self._closed:
                    break
            try:
                chunk = stdout.read(4096)
            except (OSError, ValueError):
                break
            if not chunk:
                break
            self._emit_chunk(chunk, decoder)

    def write_input(self, data: bytes | str) -> int:
        if isinstance(data, str):
            payload = data.encode("utf-8")
        elif isinstance(data, (bytes, bytearray, memoryview)):
            payload = bytes(data)
        else:
            raise TypeError(f"Expected bytes or str for PTY input, got {type(data).__name__}")

        if not payload:
            return 0

        with self._lock:
            if self._closed or self._proc is None or self._proc.poll() is not None:
                raise RuntimeError(f"PTY session {self.session_id!r} is closed")
            self.last_activity = time.monotonic()
            master_fd = self._master_fd
            proc = self._proc

        if os.name == "posix":
            if master_fd is None:
                raise RuntimeError(f"PTY master fd unavailable for {self.session_id!r}")
            total = 0
            view = memoryview(payload)
            while total < len(payload):
                written = os.write(master_fd, view[total:])
                if written <= 0:
                    break
                total += written
            return total

        stdin = proc.stdin
        if stdin is None:
            raise RuntimeError(f"PTY stdin unavailable for {self.session_id!r}")
        # Normalize bare LF to CRLF on Windows console pipes while leaving raw control bytes (e.g. \x03) intact
        win_payload = _BARE_LF_RE.sub(b"\r\n", payload)
        written = stdin.write(win_payload)
        stdin.flush()
        return int(written or len(win_payload))

    def resize(self, cols: int, rows: int) -> dict[str, Any]:
        new_cols, new_rows = _clamp_dims(cols, rows)
        with self._lock:
            self.cols = new_cols
            self.rows = new_rows
            self.last_activity = time.monotonic()
            master_fd = self._master_fd
            proc = self._proc
            closed = self._closed

        if not closed and os.name == "posix" and master_fd is not None and fcntl is not None and termios is not None:
            winsz = struct.pack("HHHH", new_rows, new_cols, 0, 0)
            fcntl.ioctl(master_fd, termios.TIOCSWINSZ, winsz)
            if proc is not None and proc.poll() is None and hasattr(signal, "SIGWINCH"):
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGWINCH)
                except OSError:
                    pass

        return {
            "ok": True,
            "session_id": self.session_id,
            "cols": new_cols,
            "rows": new_rows,
        }

    def get_scrollback(self) -> str:
        with self._lock:
            raw = bytes(self._scrollback)
        return raw.decode("utf-8", errors="ignore")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            master_fd = self._master_fd
            self._master_fd = None
            proc = self._proc
            self._proc = None
            reader = self._reader_thread
            self._reader_thread = None
            self._primary_cb = None
            self._extra_cbs.clear()

        if os.name == "posix":
            if master_fd is not None:
                try:
                    os.close(master_fd)
                except OSError:
                    pass
            if proc is not None:
                if proc.poll() is None:
                    try:
                        pgid = os.getpgid(proc.pid)
                        os.killpg(pgid, signal.SIGHUP)
                    except OSError:
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                    try:
                        proc.wait(timeout=0.4)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except OSError:
                            try:
                                proc.kill()
                            except OSError:
                                pass
                        try:
                            proc.wait(timeout=1.0)
                        except Exception:
                            pass
                else:
                    try:
                        proc.wait(timeout=0.2)
                    except Exception:
                        pass
            if reader is not None and reader.is_alive() and reader is not threading.current_thread():
                reader.join(timeout=1.0)
            return

        # Windows pipe cleanup: close stdin, terminate/wait process, join reader, close stdout cleanly
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
            else:
                try:
                    proc.wait(timeout=0.2)
                except Exception:
                    pass
            if reader is not None and reader.is_alive() and reader is not threading.current_thread():
                reader.join(timeout=1.0)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass


class PTYTerminalManager:
    """Thread-safe multi-session PTY terminal manager (`max_sessions_per_owner = 4`, idle cleanup, `64 KB` ring)."""

    def __init__(
        self,
        workspace_root: Path | str | None = None,
        *,
        max_sessions_per_owner: int = DEFAULT_MAX_SESSIONS_PER_OWNER,
        idle_timeout_sec: float = DEFAULT_IDLE_TIMEOUT_SEC,
        scrollback_max_bytes: int = MAX_SCROLLBACK_BYTES,
    ) -> None:
        self.workspace_root: Path | None = Path(workspace_root).resolve() if workspace_root is not None else None
        self.max_sessions_per_owner = max(1, int(max_sessions_per_owner))
        self.idle_timeout_sec = max(5.0, float(idle_timeout_sec))
        self.scrollback_max_bytes = max(1024, int(scrollback_max_bytes))
        self._lock = threading.Lock()
        self._sessions: dict[str, PTYSession] = {}

    def _resolve_cwd(self, cwd: Path | str | None) -> Path:
        if self.workspace_root is not None:
            self.workspace_root.mkdir(parents=True, exist_ok=True)
            if cwd is None or str(cwd).strip() in ("", "."):
                return self.workspace_root
            cand = Path(cwd)
            resolved = cand.resolve() if cand.is_absolute() else (self.workspace_root / cand).resolve()
            if not resolved.is_relative_to(self.workspace_root):
                raise PermissionError(
                    f"PTY cwd {str(cwd)!r} escapes workspace root {str(self.workspace_root)!r}"
                )
            resolved.mkdir(parents=True, exist_ok=True)
            return resolved

        if cwd is None or str(cwd).strip() == "":
            return Path(os.getcwd()).resolve()
        resolved_any = Path(cwd).resolve()
        if not resolved_any.is_dir():
            resolved_any.mkdir(parents=True, exist_ok=True)
        return resolved_any

    def cleanup_idle_sessions(self, *, now: float | None = None) -> int:
        """Close and remove dead or idle (`> idle_timeout_sec`) PTY sessions."""
        ts = float(now) if now is not None else time.monotonic()
        stale: list[PTYSession] = []
        with self._lock:
            for sid, sess in list(self._sessions.items()):
                if not sess.is_alive() or (ts - sess.last_activity) > self.idle_timeout_sec:
                    stale.append(self._sessions.pop(sid))
        for sess in stale:
            sess.close()
        return len(stale)

    def open_or_attach(
        self,
        session_id: str,
        cwd: Path | str | None = None,
        cols: int = 100,
        rows: int = 28,
        on_output: Callable[..., Any] | None = None,
        *,
        owner_id: str = "project",
        shell: str | None = None,
    ) -> PTYSession:
        clean_id = str(session_id or "").strip()
        if not clean_id:
            raise ValueError("session_id must be a non-empty string")
        eff_owner = str(owner_id or "project").strip() or "project"
        if eff_owner == "project" and ":" in clean_id:
            prefix = clean_id.split(":", 1)[0].strip()
            if prefix:
                eff_owner = prefix

        self.cleanup_idle_sessions()
        target_cwd = self._resolve_cwd(cwd)

        old_dead: PTYSession | None = None
        with self._lock:
            existing = self._sessions.get(clean_id)
            if existing is not None:
                if existing.is_alive():
                    existing.touch()
                    if on_output is not None:
                        existing.set_output_callback(on_output)
                    c_clamped, r_clamped = _clamp_dims(cols, rows)
                    if (existing.cols, existing.rows) != (c_clamped, r_clamped):
                        existing.resize(c_clamped, r_clamped)
                    return existing
                old_dead = self._sessions.pop(clean_id, None)

            owner_count = sum(
                1 for s in self._sessions.values() if s.owner_id == eff_owner and s.is_alive()
            )
            if owner_count >= self.max_sessions_per_owner:
                raise RuntimeError(
                    f"Maximum PTY sessions ({self.max_sessions_per_owner}) reached for owner {eff_owner!r}"
                )

            sess = PTYSession(
                clean_id,
                target_cwd,
                owner_id=eff_owner,
                cols=cols,
                rows=rows,
                on_output=on_output,
                max_scrollback_bytes=self.scrollback_max_bytes,
                shell=shell,
            )
            self._sessions[clean_id] = sess

        if old_dead is not None:
            old_dead.close()

        try:
            sess.start()
        except Exception:
            with self._lock:
                self._sessions.pop(clean_id, None)
            sess.close()
            raise
        return sess

    def _get_live_session(self, session_id: str) -> PTYSession:
        clean_id = str(session_id or "").strip()
        with self._lock:
            sess = self._sessions.get(clean_id)
        if sess is None or not sess.is_alive():
            raise KeyError(f"Unknown or closed PTY session {clean_id!r}")
        return sess

    def write_input(self, session_id: str, data: bytes | str) -> int:
        sess = self._get_live_session(session_id)
        return sess.write_input(data)

    def resize(self, session_id: str, cols: int, rows: int) -> dict[str, Any]:
        sess = self._get_live_session(session_id)
        return sess.resize(cols, rows)

    def get_scrollback(self, session_id: str) -> str:
        clean_id = str(session_id or "").strip()
        with self._lock:
            sess = self._sessions.get(clean_id)
        if sess is None:
            return ""
        return sess.get_scrollback()

    def close_session(self, session_id: str) -> bool:
        clean_id = str(session_id or "").strip()
        with self._lock:
            sess = self._sessions.pop(clean_id, None)
        if sess is None:
            return False
        sess.close()
        return True

    def list_sessions(self, owner_id: str | None = None) -> list[dict[str, Any]]:
        self.cleanup_idle_sessions()
        with self._lock:
            items = list(self._sessions.values())
        out: list[dict[str, Any]] = []
        for s in items:
            if owner_id is not None and s.owner_id != owner_id:
                continue
            out.append(
                {
                    "session_id": s.session_id,
                    "owner_id": s.owner_id,
                    "cwd": str(s.cwd),
                    "cols": s.cols,
                    "rows": s.rows,
                    "alive": s.is_alive(),
                }
            )
        return out

    def close_all(self) -> None:
        with self._lock:
            all_sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in all_sessions:
            sess.close()
