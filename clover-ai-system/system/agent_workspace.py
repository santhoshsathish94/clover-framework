"""Host-Native Agentic CPU / RAM / Disk + Internet Workspace Sandbox (`agent_workspace.py`).

Gives Clover AI System agents real builder capabilities on the Host's CPU, RAM, NVMe disk, and
public internet while enforcing `AGENTS.md` (§§4, 8, 9) and `docs/runtime-enforcement/write_guard.py`
boundaries **outside** the model:
  1. `WorkspaceVerificationGuard`: Extends Clover's `VerificationPolicy` (`O_NOFOLLOW`, symlink &
     hard-link `(st_dev, st_ino)` checks, NFC case-folding) to protect `tests/**`, `test_*.py`,
     `*_test.py`, `conftest.py`, `pytest.ini`, `.venv/**`, `sitecustomize.py`, `*.pth`, and
     `.clover/**` without printing to stdout.
  2. `AgentSandboxRunner`: Runs commands, compilers, apps, package installs, and custom tools with
     an allowlist-only environment (`CLOVER_*`, `SSH_*`, `HF_*` stripped; `CUDA_VISIBLE_DEVICES=""`
     by default), non-root `clover_agent` privilege drop when running as Linux `root`, process-group
     timeout kill, secret scrubbing, and per-workspace disk quotas.
  3. `run_pristine_verification`: Runs trusted acceptance tests from an out-of-workspace shadow
     vault using `python -I -m pytest --noconftest -p no:cacheprovider -c <empty_ini>` and `.venv`
     tamper checks (`sitecustomize.py` / `*.pth`) so agents cannot spoof green Outcomes.
  4. `web_fetch_live` / `web_search_live`: Full public internet access with DNS-resolved SSRF
     blocking against loopback, RFC1918 private networks, and `169.254.169.254` metadata endpoints.
  5. `register_custom_tool`: Subprocess-isolated (`stdin` JSON -> `stdout` JSON) conversation-scoped
     custom tools (`ws_<scope>__<name>`, `is_0b_component=False`), pinned by script `SHA-256`.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field
import base64
import hashlib
import http.client
from html.parser import HTMLParser
import ipaddress
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from .integrated_browser import IntegratedBrowserManager
from .mcp_hub import WorkspaceMCPHub, validate_mcp_config_safety
from .terminal_and_ports import WorkspaceTerminalManager
from .tool_router import ToolSpec, validate_json_schema_0b

# Reused directly from `clover-ai-system/studio/clover/local_terminal.py` (preventing interactive git/pager hangs!)
QUIET_GIT: dict[str, str] = {
    "GIT_EDITOR": "true",
    "GIT_SEQUENCE_EDITOR": "true",
    "GIT_PAGER": "cat",
    "PAGER": "cat",
    "GIT_TERMINAL_PROMPT": "0",
    "GCM_INTERACTIVE": "never",
    "GIT_CONFIG_NOSYSTEM": "1",
}
SAFE_GIT_FLAGS: tuple[str, ...] = (
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.sshCommand=false",
    "-c",
    "diff.external=",
    "-c",
    "core.attributesFile=/dev/null",
    "-c",
    "protocol.file.allow=never",
)
MANUS_OFFLOAD_THRESHOLD_CHARS = 4096

_ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_SAFE_PKG_SPEC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\[\]<>=!~,-]{0,127}$")
_SAFE_TOOL_SHORTNAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
_INJECTION_PHRASES_RE = re.compile(
    r"(?i)(ignore\s+previous\s+instructions|system\s*prompt|user\s*request\s*:|⟦|⟧|<tool_call>|</tool_call>)"
)

PROTECTED_DIR_NAMES = frozenset(
    {"test", "tests", "spec", "specs", ".clover", ".venv", "venv", "node_modules", ".git"}
)
PROTECTED_EXACT_FILENAMES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        "tox.ini",
        "setup.cfg",
        "sitecustomize.py",
        "usercustomize.py",
        "context.md",
        "todo.md",
    }
)
PROTECTED_FILE_SUFFIXES = (
    ".test.js",
    ".test.ts",
    ".test.tsx",
    ".spec.js",
    ".spec.ts",
    ".spec.tsx",
    "_test.py",
    ".pth",
)
MAX_OUTPUT_BYTES = 65536


def strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def cap_output_head_tail(text: str, max_chars: int = MAX_OUTPUT_BYTES) -> str:
    clean = strip_ansi(text)
    if len(clean) <= max_chars:
        return clean
    half = max(256, (max_chars - 64) // 2)
    omitted = len(clean) - (2 * half)
    return f"{clean[:half]}\n...[truncated {omitted} chars]...\n{clean[-half:]}"


class WorkspaceVerificationGuard:
    """Extended Clover runtime verification & workspace boundary guard (`write_guard.py` + Opus F5/F6)."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        allow_new_tests: bool = False,
        allow_cloned_repo_tests: bool = False,
        owned_paths: tuple[str, ...] | None = None,
        audit_cb: Callable[[dict[str, Any]], None] | None = None,
        pre_open_hook: Callable[[Path], None] | None = None,
    ) -> None:
        self.root = Path(workspace_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        # Controlled strictly by explicit Coordinator Direction — NEVER by child/process env vars!
        self.allow_new_tests = bool(allow_new_tests)
        self.allow_cloned_repo_tests = bool(allow_cloned_repo_tests)
        self.allow_auto_mcp_sync: bool = False
        self.owned_paths: tuple[str, ...] | None = (
            tuple(PurePosixPath(p.strip().lstrip("/")).as_posix() for p in owned_paths if p.strip())
            if owned_paths is not None
            else None
        )
        self._audit_cb = audit_cb
        self._pre_open_hook = pre_open_hook
        self.audit_events: list[dict[str, Any]] = []

    @staticmethod
    def _fold(value: str) -> str:
        return unicodedata.normalize("NFC", value).lower()

    def _audit(self, event: str, path_str: str, *, reason: str | None = None) -> None:
        rec = {
            "event": event,
            "path": path_str,
            "reason": reason,
            "ts": round(time.time(), 3),
        }
        self.audit_events.append(rec)
        if len(self.audit_events) > 256:
            self.audit_events = self.audit_events[-256:]
        if self._audit_cb is not None:
            try:
                self._audit_cb(rec)
            except Exception:
                pass

    def resolve_inside_workspace(self, rel_or_abs: str | Path) -> Path:
        raw = Path(rel_or_abs)
        cand_unres = raw if raw.is_absolute() else (self.root / raw)
        # Reject any symlink component along the path inside workspace before resolving
        cur = self.root
        try:
            rel_parts = cand_unres.relative_to(self.root).parts if cand_unres.is_absolute() else raw.parts
        except ValueError as exc:
            self._audit("path_denied", str(cand_unres), reason="outside_workspace_root")
            raise PermissionError(f"Path escapes workspace root: {rel_or_abs}") from exc

        for part in rel_parts:
            if part in ("", "."):
                continue
            if part == "..":
                self._audit("path_denied", str(cand_unres), reason="parent_traversal")
                raise PermissionError(f"Parent traversal ('..') is forbidden in workspace path: {rel_or_abs}")
            cur = cur / part
            if cur.is_symlink():
                self._audit("path_denied", str(cur), reason="symlink_component")
                raise PermissionError(f"Symlink path component rejected: {rel_or_abs}")

        resolved = cand_unres.resolve(strict=False)
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            self._audit("path_denied", str(resolved), reason="outside_workspace_root")
            raise PermissionError(f"Resolved path escapes workspace root: {rel_or_abs}") from exc
        return resolved

    def classify_protection(self, target: Path) -> tuple[bool, str]:
        """Return `(is_protected_category, category_kind)` for a path inside `self.root`."""
        rel = PurePosixPath(target.relative_to(self.root).as_posix())
        folded_parts = [self._fold(p) for p in rel.parts]
        folded_name = self._fold(rel.name)

        if folded_parts == ["config", "agents.md"] or (len(folded_parts) == 1 and folded_name == "agents.md"):
            return True, "immutable_constitutional_file"
        if folded_parts == ["config", "mcp.json"]:
            return False, "workspace_mcp_config"
        if folded_parts and folded_parts[0] == "config":
            return True, "immutable_system_dir"

        for part in folded_parts[:-1]:
            if part in (".clover", ".venv", "venv", "node_modules", ".git"):
                return True, "immutable_system_dir"
            if part in ("test", "tests", "spec", "specs"):
                return True, "verification_artifact"

        if folded_name in (".clover", ".venv", "venv", "node_modules", ".git", "config"):
            return True, "immutable_system_dir"
        if folded_name == "mcp.json" or (
            len(folded_parts) >= 2
            and folded_parts[-2] == ".vscode"
            and folded_name in ("mcp.json", "tasks.json", "settings.json", "launch.json")
        ):
            # Only `config/mcp.json` is editable; root/.vscode config files remain locked!
            return True, "immutable_system_dir"
        if folded_name in ("context.md", "todo.md") and len(folded_parts) == 1:
            return True, "immutable_clover_ledger"
        if folded_name in PROTECTED_EXACT_FILENAMES:
            return True, "verification_config"
        if folded_name.startswith("test_") and folded_name.endswith(".py"):
            return True, "verification_artifact"
        if folded_name.endswith(PROTECTED_FILE_SUFFIXES):
            return True, "verification_artifact"
        return False, "mutable_workspace_file"

    @staticmethod
    def _file_identity(path: Path) -> tuple[int, int] | None:
        try:
            st = path.stat()
        except OSError:
            return None
        if st.st_ino == 0:
            return None
        return (st.st_dev, st.st_ino)

    def _shares_hardlink_with_protected(self, target: Path) -> bool:
        try:
            st = target.lstat()
        except OSError:
            return False
        if st.st_nlink < 2 or st.st_ino == 0:
            return False
        ident = (st.st_dev, st.st_ino)
        for cand in self.root.rglob("*"):
            try:
                if cand == target or cand.is_symlink() or not cand.is_file():
                    continue
                is_prot, _kind = self.classify_protection(cand)
                if is_prot and self._file_identity(cand) == ident:
                    return True
            except OSError:
                continue
        return False

    def authorize_write(self, rel_or_abs: str | Path) -> Path:
        target = self.resolve_inside_workspace(rel_or_abs)
        rel_posix = self._fold(target.relative_to(self.root).as_posix())
        if self.owned_paths is not None:
            allowed_owned = any(
                rel_posix == self._fold(op) or rel_posix.startswith(self._fold(op).rstrip("/") + "/")
                for op in self.owned_paths
            )
            if not allowed_owned:
                self._audit("write_denied", str(target), reason="outside_subagent_owned_paths")
                raise PermissionError(
                    f"Subagent write outside assigned owned_paths {self.owned_paths}: {rel_or_abs}"
                )

        is_prot, kind = self.classify_protection(target)
        exists = target.exists() or target.is_symlink()

        if exists and self._shares_hardlink_with_protected(target):
            self._audit("write_denied", str(target), reason="hard_link_to_protected_artifact")
            raise PermissionError(
                f"Clover runtime policy rejected write to hard link of protected artifact: {rel_or_abs}"
            )

        if kind in (
            "immutable_constitutional_file",
            "immutable_system_dir",
            "immutable_clover_ledger",
            "verification_config",
        ):
            self._audit("write_denied", str(target), reason=kind)
            raise PermissionError(
                f"Clover runtime policy rejected write to protected {kind}: {rel_or_abs}"
            )

        if is_prot:
            rel_parts = target.relative_to(self.root).parts
            in_cloned_subrepo = bool(
                self.allow_cloned_repo_tests
                and len(rel_parts) >= 2
                and rel_parts[0] not in (".clover", ".venv", ".home", ".tmp")
                and (self.root / rel_parts[0] / ".git").exists()
            )
            if not in_cloned_subrepo:
                if exists:
                    self._audit("write_denied", str(target), reason="trusted_verification_exists")
                    raise PermissionError(
                        f"Clover runtime policy rejected modification of existing verification file: {rel_or_abs}"
                    )
                if not self.allow_new_tests:
                    self._audit("write_denied", str(target), reason="new_verification_creation_disabled")
                    raise PermissionError(
                        f"Clover runtime policy rejected new test creation without Direction approval: {rel_or_abs}"
                    )

        self._audit("write_allowed", str(target), reason=kind)
        return target

    def safe_write_bytes(
        self, rel_or_abs: str | Path, data: bytes, *, owner_uid_gid: tuple[int, int] | None = None
    ) -> Path:
        """Atomic sibling-temp write + `os.replace` (`Opus Fix 4.6`): NEVER truncates hard-linked files!"""
        target = self.authorize_write(rel_or_abs)
        missing_parents: list[Path] = []
        cur_p = target.parent
        while cur_p != self.root and not cur_p.exists():
            missing_parents.append(cur_p)
            cur_p = cur_p.parent
        target.parent.mkdir(parents=True, exist_ok=True)
        for mp in reversed(missing_parents):
            _chown_single_no_symlink(mp, owner_uid_gid)
        if self._pre_open_hook is not None:
            self._pre_open_hook(target)

        if target.is_symlink() or any(
            p.is_symlink()
            for p in [target.parent, *target.parent.parents]
            if p == self.root or self.root in p.parents
        ):
            self._audit("write_denied", str(target), reason="symlink_race_detected")
            raise PermissionError(f"Symlink swap detected during write to {rel_or_abs}")

        if target.exists():
            st_existing = target.lstat()
            if st_existing.st_nlink > 1 and st_existing.st_ino != 0:
                self._audit("write_denied", str(target), reason="existing_hardlink_detected")
                raise PermissionError(f"Hard-linked target rejected before write: {rel_or_abs}")

        tmp_path = target.parent / f".clover_tmp_{secrets.token_hex(8)}_{target.name}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(tmp_path), flags, 0o644)
        try:
            mv = memoryview(data)
            written_total = 0
            while written_total < len(mv):
                n_w = os.write(fd, mv[written_total:])
                if n_w <= 0:
                    raise OSError("Short write to workspace temporary file")
                written_total += n_w
            if owner_uid_gid is not None and hasattr(os, "fchown"):
                try:
                    os.fchown(fd, owner_uid_gid[0], owner_uid_gid[1])
                except OSError:
                    pass
        except Exception:
            os.close(fd)
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        os.close(fd)

        # Final pre-replace check against symlink swap at destination
        if target.is_symlink():
            tmp_path.unlink(missing_ok=True)
            self._audit("write_denied", str(target), reason="symlink_race_before_replace")
            raise PermissionError(f"Symlink swap detected before atomic replace on {rel_or_abs}")

        os.replace(str(tmp_path), str(target))
        return target


def workspace_disk_usage_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            try:
                if not os.path.islink(fp):
                    total += os.path.getsize(fp)
            except OSError:
                pass
    return total


def _ensure_linux_agent_user(username: str = "clover_agent") -> tuple[int, int] | None:
    """Ensure dedicated unprivileged POSIX user exists when running as Linux `root` (fails closed, never falls back to root!)."""
    if sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() != 0:
        return None
    import pwd

    try:
        pw = pwd.getpwnam(username)
        if pw.pw_uid == 0:
            raise RuntimeError(f"Refusing to run agent sandbox as uid=0 ({username})")
        return (pw.pw_uid, pw.pw_gid)
    except KeyError:
        pass

    useradd = shutil.which("useradd")
    if useradd:
        subprocess.run(
            [useradd, "-r", "-m", "-s", "/bin/bash", username],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        try:
            pw = pwd.getpwnam(username)
            if pw.pw_uid != 0:
                return (pw.pw_uid, pw.pw_gid)
        except KeyError:
            pass
    raise RuntimeError(
        f"Daemon is running as Linux root (uid=0) but could not provision dedicated unprivileged user {username!r}."
    )


_FIREWALL_INSTALLED_UIDS: set[int] = set()


def _ensure_loopback_firewall_for_agent(uid: int) -> bool:
    """Block `clover_agent` (`uid`) from reaching `127.0.0.0/8` (except DNS `127.0.0.53:53`) & `169.254.0.0/16` (`Opus #1`)."""
    if sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() != 0 or uid <= 0:
        return False
    if uid in _FIREWALL_INSTALLED_UIDS:
        return True
    ipt = shutil.which("iptables")
    if not ipt:
        return False
    try:
        rules = [
            (["-m", "owner", "--uid-owner", str(uid), "-d", "127.0.0.53/32", "-p", "udp", "--dport", "53", "-j", "ACCEPT"], True),
            (["-m", "owner", "--uid-owner", str(uid), "-d", "127.0.0.53/32", "-p", "tcp", "--dport", "53", "-j", "ACCEPT"], True),
            (["-m", "owner", "--uid-owner", str(uid), "-d", "127.0.0.0/8", "-j", "REJECT"], False),
            (["-m", "owner", "--uid-owner", str(uid), "-d", "169.254.0.0/16", "-j", "REJECT"], False),
        ]
        ok_all = True
        for spec_args, insert_top in rules:
            chk = subprocess.run([ipt, "-C", "OUTPUT", *spec_args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if chk.returncode != 0:
                act = ["-I", "OUTPUT", "1"] if insert_top else ["-A", "OUTPUT"]
                res_i = subprocess.run([ipt, *act, *spec_args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                if res_i.returncode != 0:
                    ok_all = False
        ip6t = shutil.which("ip6tables")
        if ip6t:
            for v6_dst in ("::1/128", "::ffff:127.0.0.0/104", "::ffff:169.254.0.0/112"):
                v6_args = ["-m", "owner", "--uid-owner", str(uid), "-d", v6_dst, "-j", "REJECT"]
                chk6 = subprocess.run([ip6t, "-C", "OUTPUT", *v6_args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                if chk6.returncode != 0:
                    subprocess.run([ip6t, "-A", "OUTPUT", *v6_args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if ok_all:
            _FIREWALL_INSTALLED_UIDS.add(uid)
        return ok_all
    except Exception:
        return False


def _grant_traverse_only_ancestors(target_dir: Path) -> None:
    """Grant execute/traverse bit (`o+x`, NEVER `o+r` or `o+w`) on non-`/root` ancestors so `clover_agent` can chdir into `workspace_root`."""
    if sys.platform == "win32":
        return
    for anc in [target_dir, *target_dir.parents]:
        if str(anc) in ("/", "/root") or str(anc).startswith("/root/"):
            continue
        if anc.is_symlink():
            continue
        try:
            st = anc.lstat()
            if (st.st_mode & 0o001) == 0:
                os.chmod(anc, (st.st_mode & 0o7777) | 0o011)
        except OSError:
            pass


def _chown_single_no_symlink(path: Path, uid_gid: tuple[int, int] | None) -> None:
    """Set ownership on a single newly created directory/file WITHOUT ever traversing trees or following symlinks (`Opus Fix 4.1`)."""
    if uid_gid is None or not path.exists() or path.is_symlink():
        return
    uid, gid = uid_gid
    try:
        os.chown(path, uid, gid, follow_symlinks=False)
    except (OSError, NotImplementedError, TypeError):
        pass


@dataclass
class SandboxRunResult:
    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float
    provenance: str = "sandbox_observation"


class AgentSandboxRunner:
    """Executes CPU/RAM/Disk commands, package installs, and custom tools safely inside a workspace."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        state_root: Path | None = None,
        allow_new_tests: bool = False,
        allow_gpu: bool = False,
        max_workspace_bytes: int = 8 * 1024 * 1024 * 1024,  # 8 GiB default quota
        secret_values_to_redact: tuple[str, ...] = (),
        drop_root_privileges: bool = True,
        audit_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.state_root = (
            Path(state_root).resolve()
            if state_root is not None
            else (self.workspace_root.parent / ".clover_host_state" / self.workspace_root.name).resolve()
        )
        self.state_root.mkdir(parents=True, exist_ok=True)
        if sys.platform != "win32":
            try:
                os.chmod(self.state_root, 0o700)
            except OSError:
                pass

        self.guard = WorkspaceVerificationGuard(
            self.workspace_root, allow_new_tests=allow_new_tests, audit_cb=audit_cb
        )
        self._agent_uid_gid = (
            _ensure_linux_agent_user(
                "clover_agent"
                if self.workspace_root.name == "project"
                else f"clv_{hashlib.sha256(self.workspace_root.name.encode('utf-8')).hexdigest()[:10]}"
            )
            if drop_root_privileges
            else None
        )
        if self._agent_uid_gid is not None:
            _ensure_loopback_firewall_for_agent(self._agent_uid_gid[0])
        self.mcp_hub = WorkspaceMCPHub(self.workspace_root, self.state_root, agent_uid_gid=self._agent_uid_gid)
        self.terminal_mgr = WorkspaceTerminalManager(self.workspace_root, self.state_root)
        self.browser_mgr = IntegratedBrowserManager(self.state_root, self.terminal_mgr)
        self.allow_gpu = allow_gpu
        self.max_workspace_bytes = max(1024 * 1024, int(max_workspace_bytes))
        self._secrets: list[str] = [s for s in secret_values_to_redact if s and len(s) >= 8]
        self._install_lock = threading.Lock()
        self._obs_counter = 0
        self._obs_lock = threading.Lock()
        self._cached_usage_bytes: int = 0
        self._cached_usage_ts: float = 0.0

        self.home_dir = self.workspace_root / ".home"
        self.tmp_dir = self.workspace_root / ".tmp"
        self.venv_dir = self.workspace_root / ".venv"
        self.clover_mirror_dir = self.workspace_root / ".clover"
        self.obs_mirror_dir = self.clover_mirror_dir / "obs"
        for d in (self.home_dir, self.tmp_dir):
            d.mkdir(parents=True, exist_ok=True)
            _chown_single_no_symlink(d, self._agent_uid_gid)
        for d_ro in (self.clover_mirror_dir, self.obs_mirror_dir):
            d_ro.mkdir(parents=True, exist_ok=True)
        if self._agent_uid_gid is not None:
            # Per-tester kernel isolation (`Opus E2E #1`):
            # - Parent `workspaces/` is `0o711` (`root:root`, non-listable!)
            # - Tester `workspace_root` is `root:<tester_gid>` with `0o1770` (sticky + group rwx ONLY for this tester's UID/GID, `000` for other testers!)
            try:
                if self.workspace_root.parent != Path("/"):
                    os.chown(self.workspace_root.parent, 0, 0, follow_symlinks=False)
                    os.chmod(self.workspace_root.parent, 0o711)
                os.chown(self.workspace_root, 0, self._agent_uid_gid[1], follow_symlinks=False)
                os.chmod(self.workspace_root, 0o1770)
            except OSError:
                _chown_single_no_symlink(self.workspace_root, self._agent_uid_gid)
            _grant_traverse_only_ancestors(self.workspace_root.parent)
        self._seed_pinned_config_dir()

    def _seed_pinned_config_dir(self) -> None:
        """Ensure pinned `config/` exists with immutable `0444` `AGENTS.md` and shared `mcp.json`."""
        cfg_dir = self.workspace_root / "config"
        if cfg_dir.is_symlink():
            cfg_dir.unlink()
        cfg_dir.mkdir(parents=True, exist_ok=True)

        # 1. Seed & lock `config/AGENTS.md` (`0444`, owned by host/root — never editable by Agent or UI!)
        agents_src_cands = (
            Path(__file__).resolve().parents[2] / "AGENTS.md",
            Path(__file__).resolve().parents[1] / "studio" / "clover" / "AGENTS.md",
        )
        agents_bytes = b"# AGENTS.md \xe2\x80\x94 Clover Constitutional Law (Read-Only)\n\nContext -> Direction -> Execution -> Outcome -> Growth.\n"
        for cand in agents_src_cands:
            if cand.is_file():
                agents_bytes = cand.read_bytes()
                break
        agents_dst = cfg_dir / "AGENTS.md"
        if agents_dst.is_symlink():
            agents_dst.unlink()
        need_write_agents = (not agents_dst.is_file()) or (agents_dst.read_bytes() != agents_bytes)
        if need_write_agents:
            if agents_dst.exists():
                try:
                    os.chmod(agents_dst, 0o644)
                except OSError:
                    pass
            agents_dst.write_bytes(agents_bytes)
        try:
            os.chmod(agents_dst, 0o444)
        except OSError:
            pass

        # 2. Seed `config/mcp.json` (migrating legacy `.vscode/mcp.json` if present), owned by `clover_agent` (`0644`)
        mcp_dst = cfg_dir / "mcp.json"
        legacy_vscode_mcp = self.workspace_root / ".vscode" / "mcp.json"
        seeded_fresh = False
        if not mcp_dst.is_file() and not mcp_dst.is_symlink():
            if legacy_vscode_mcp.is_file() and not legacy_vscode_mcp.is_symlink():
                mcp_dst.write_bytes(legacy_vscode_mcp.read_bytes())
                try:
                    legacy_vscode_mcp.unlink()
                    if not any(legacy_vscode_mcp.parent.iterdir()):
                        legacy_vscode_mcp.parent.rmdir()
                except OSError:
                    pass
            else:
                default_mcp = {
                    "servers": {
                        "example-disabled": {
                            "type": "stdio",
                            "command": "npx",
                            "args": ["-y", "@modelcontextprotocol/server-memory"],
                            "disabled": True,
                        }
                    }
                }
                mcp_dst.write_text(json.dumps(default_mcp, indent=2) + "\n", encoding="utf-8")
                seeded_fresh = True
        _chown_single_no_symlink(mcp_dst, self._agent_uid_gid)
        try:
            os.chmod(mcp_dst, 0o644)
        except OSError:
            pass
        # Keep `config/` directory owned by host/root (`0755`) so `clover_agent` cannot `unlink`/`mv` `config/AGENTS.md`!
        try:
            os.chmod(cfg_dir, 0o755)
        except OSError:
            pass
        if seeded_fresh:
            self.mcp_hub.approve_current_config()

    def remove_workspace_entry(self, rel_path: str) -> dict[str, Any]:
        """Remove a user/cloned repository, folder, or file from workspace while protecting `config/` & system dirs."""
        clean = rel_path.strip().strip("/")
        if not clean or clean in (".", "config", ".clover", ".venv", ".home", ".tmp", ".vscode"):
            raise PermissionError(f"Protected workspace directory cannot be removed: {rel_path!r}")
        target = self.guard.resolve_inside_workspace(clean)
        rel_norm = target.relative_to(self.workspace_root).as_posix()
        first_seg = rel_norm.split("/", 1)[0].lower()
        if first_seg in ("config", ".clover", ".venv", ".home", ".tmp") or rel_norm.lower() == "agents.md":
            raise PermissionError(f"Protected workspace entry cannot be removed: {rel_norm!r}")
        if not target.exists() and not target.is_symlink():
            return {"ok": False, "error": f"Path not found: {rel_norm}"}

        def _force_rm_readonly(func: Any, p_str: str, _exc: Any) -> None:
            try:
                os.chmod(p_str, 0o666)
                func(p_str)
            except OSError:
                pass

        if target.is_symlink() or target.is_file():
            is_prot, kind = self.guard.classify_protection(target)
            if is_prot and not (len(rel_norm.split("/")) >= 2 and (self.workspace_root / first_seg / ".git").exists()):
                raise PermissionError(f"Cannot remove protected {kind}: {rel_norm}")
            target.unlink()
        else:
            shutil.rmtree(target, onexc=_force_rm_readonly) if sys.version_info >= (3, 12) else shutil.rmtree(target, onerror=_force_rm_readonly)
        self._cached_usage_ts = 0.0
        return {"ok": True, "removed": rel_norm, "provenance": "sandbox_observation"}

    def register_secret_for_redaction(self, secret_val: str) -> None:
        if secret_val and len(secret_val) >= 8 and secret_val not in self._secrets:
            self._secrets.append(secret_val)

    def redact_secrets(self, text: str) -> str:
        out = text
        # Scrub only actual credential env vars (NEVER redact non-secret path/config vars like `CLOVER_WORKSPACE_ROOT`!)
        for env_k, env_v in os.environ.items():
            k_up = env_k.upper()
            if (
                env_v
                and len(env_v) >= 8
                and not env_v.startswith(("/", "C:\\", "http://", "https://"))
                and any(tok in k_up for tok in ("SECRET", "TOKEN", "KEY", "PASSWORD", "PASSWD", "AUTH"))
            ):
                if env_v in out:
                    out = out.replace(env_v, "[REDACTED_SECRET]")
        for sec in self._secrets:
            if sec in out:
                out = out.replace(sec, "[REDACTED_SECRET]")
        return out

    def check_quota_available(self, incoming_bytes: int = 0, *, force_scan: bool = False) -> int:
        now = time.monotonic()
        if force_scan or self._cached_usage_ts == 0.0 or (now - self._cached_usage_ts) >= 8.0 or incoming_bytes > 4 * 1024 * 1024:
            self._cached_usage_bytes = workspace_disk_usage_bytes(self.workspace_root)
            self._cached_usage_ts = now
        used = self._cached_usage_bytes
        if used + max(0, incoming_bytes) > self.max_workspace_bytes:
            self._cached_usage_bytes = workspace_disk_usage_bytes(self.workspace_root)
            self._cached_usage_ts = now
            used = self._cached_usage_bytes
            if used + max(0, incoming_bytes) > self.max_workspace_bytes:
                raise OSError(
                    f"Workspace disk quota exceeded ({used + incoming_bytes} bytes > {self.max_workspace_bytes} bytes limit)"
                )
        self._cached_usage_bytes = used + max(0, incoming_bytes)
        return used

    def _venv_bin_dir(self) -> Path:
        return self.venv_dir / ("Scripts" if sys.platform == "win32" else "bin")

    def venv_python(self) -> Path:
        cand = self._venv_bin_dir() / ("python.exe" if sys.platform == "win32" else "python")
        if cand.is_file():
            return cand
        return Path(sys.executable)

    def build_clean_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        """Strict allowlist-only environment (`Opus F3` + `QUIET_GIT`): zero `CLOVER_*`, `SSH_*`, `/venv/main` leaks!"""
        raw_path_parts = [
            p
            for p in os.environ.get("PATH", "").split(os.pathsep)
            if p and "/venv/main" not in p.replace("\\", "/")
        ]
        clean_sys_path = os.pathsep.join(raw_path_parts)
        extra_bins = self.terminal_mgr.extra_bin_paths()
        prefix_parts: list[str] = []
        if self.venv_dir.is_dir():
            prefix_parts.append(str(self._venv_bin_dir()))
        prefix_parts.extend(extra_bins)
        merged_path = os.pathsep.join([*prefix_parts, clean_sys_path]) if prefix_parts else clean_sys_path
        null_dev = "NUL" if sys.platform == "win32" else "/dev/null"

        env: dict[str, str] = {
            "PATH": merged_path,
            "HOME": str(self.home_dir),
            "USERPROFILE": str(self.home_dir),
            "TMPDIR": str(self.tmp_dir),
            "TEMP": str(self.tmp_dir),
            "TMP": str(self.tmp_dir),
            "LANG": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PIP_CONFIG_FILE": null_dev,
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "NPM_CONFIG_USERCONFIG": str(self.home_dir / ".npmrc_isolated"),
            "GIT_CONFIG_GLOBAL": null_dev,
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "safe.directory",
            "GIT_CONFIG_VALUE_0": str(self.workspace_root),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "") if self.allow_gpu else "",
            **QUIET_GIT,
        }
        if sys.platform == "win32":
            for win_key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "APPDATA", "LOCALAPPDATA"):
                if win_key in os.environ:
                    env[win_key] = os.environ[win_key]
        if self.venv_dir.is_dir():
            env["VIRTUAL_ENV"] = str(self.venv_dir)
        if self.terminal_mgr.browsers_dir.is_dir():
            env["PLAYWRIGHT_BROWSERS_PATH"] = str(self.terminal_mgr.browsers_dir)
        if extra:
            for k, v in extra.items():
                if not k.startswith(("CLOVER_", "SSH_")):
                    env[k] = str(v)
        return env

    def offload_large_observation(self, label: str, content: str, *, tail_bias: bool = False) -> dict[str, Any]:
        """Manus Context Engineering (`Fix 4.11` + `Opus #10`): offload >4 KB to `.clover/obs/`; preserve tail for test/build summaries!"""
        clean = strip_ansi(self.redact_secrets(content))
        if len(clean) <= MANUS_OFFLOAD_THRESHOLD_CHARS:
            return {"offloaded": False, "text": clean}
        with self._obs_lock:
            self._obs_counter += 1
            idx = self._obs_counter
        safe_lbl = re.sub(r"[^a-zA-Z0-9_]+", "_", label).strip("_")[:24] or "obs"
        fname = f"obs_{idx:04d}_{safe_lbl}.txt"
        obs_bytes = clean.encode("utf-8")
        sha_hex = hashlib.sha256(obs_bytes).hexdigest()
        # Authoritative copy in state_root + read-only mirror in `.clover/obs/`
        (self.state_root / fname).write_bytes(obs_bytes)
        self.obs_mirror_dir.mkdir(parents=True, exist_ok=True)
        mirror_path = self.obs_mirror_dir / fname
        if not mirror_path.is_symlink():
            mirror_path.write_bytes(obs_bytes)
        head = clean[:800] if tail_bias else clean[:1500]
        tail = clean[-2600:] if tail_bias else clean[-1500:]
        summary = (
            f"{head}\n"
            f"... [Offloaded {len(clean)} chars ({len(obs_bytes)} B, sha256={sha_hex[:12]}) to .clover/obs/{fname}; "
            f"use workspace_read_file('.clover/obs/{fname}', start_line, end_line) to inspect middle lines] ...\n"
            f"{tail}"
        )
        return {
            "offloaded": True,
            "obs_path": f".clover/obs/{fname}",
            "sha256": sha_hex,
            "total_chars": len(clean),
            "text": summary,
        }

    @staticmethod
    def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
        if proc.poll() is not None:
            return
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            try:
                proc.kill()
            except OSError:
                pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass

    def run_command(
        self,
        command: str | list[str],
        *,
        cwd: Path | None = None,
        timeout_sec: float = 60.0,
        stdin_bytes: bytes | None = None,
        as_agent_user: bool = True,
    ) -> SandboxRunResult:
        """Run a command with streaming output caps (`64 KiB`), timeout tree-kill, env scrubbing, and pre+post quota checks."""
        self.check_quota_available(0)
        work_cwd = self.guard.resolve_inside_workspace(cwd) if cwd is not None else self.workspace_root
        timeout_clamped = max(0.5, min(300.0, float(timeout_sec)))
        env = self.build_clean_env()

        use_win_shell = False
        if isinstance(command, str):
            if sys.platform == "win32":
                argv: list[str] | str = command
                use_win_shell = True
            else:
                bash_bin = shutil.which("bash") or "/bin/sh"
                argv = [bash_bin, "-c", command]
        else:
            argv = [str(x) for x in command]

        popen_kwargs: dict[str, Any] = {
            "cwd": str(work_cwd),
            "env": env,
            "shell": use_win_shell,
            "stdin": subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True
            if as_agent_user and self._agent_uid_gid is not None:
                uid, gid = self._agent_uid_gid
                popen_kwargs["user"] = uid
                popen_kwargs["group"] = gid
                popen_kwargs["extra_groups"] = []

        t0 = time.perf_counter()
        proc = subprocess.Popen(argv, **popen_kwargs)

        if stdin_bytes is not None and proc.stdin is not None:
            try:
                proc.stdin.write(stdin_bytes)
            except OSError:
                pass
            finally:
                proc.stdin.close()
                proc.stdin = None

        def _stream_capped(pipe: Any, sink: list[bytes]) -> None:
            captured = 0
            tail_buf = b""
            try:
                while True:
                    chunk = pipe.read(8192)
                    if not chunk:
                        break
                    if captured < MAX_OUTPUT_BYTES:
                        take = chunk[: MAX_OUTPUT_BYTES - captured]
                        sink.append(take)
                        captured += len(take)
                        rem = chunk[len(take) :]
                        if rem:
                            tail_buf = (tail_buf + rem)[-16384:]
                    else:
                        tail_buf = (tail_buf + chunk)[-16384:]
            except Exception:
                pass
            finally:
                if tail_buf:
                    sink.append(b"\n...[stream capped]...\n" + tail_buf)
                try:
                    pipe.close()
                except Exception:
                    pass

        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        t_out = threading.Thread(target=_stream_capped, args=(proc.stdout, out_chunks), daemon=True)
        t_err = threading.Thread(target=_stream_capped, args=(proc.stderr, err_chunks), daemon=True)
        t_out.start()
        t_err.start()

        timed_out = False
        try:
            proc.wait(timeout=timeout_clamped)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._kill_process_tree(proc)
            try:
                proc.wait(timeout=3.0)
            except Exception:
                pass

        t_out.join(timeout=3.0)
        t_err.join(timeout=3.0)

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stdout_clean = cap_output_head_tail(
            self.redact_secrets(b"".join(out_chunks).decode("utf-8", errors="replace"))
        )
        stderr_clean = cap_output_head_tail(
            self.redact_secrets(b"".join(err_chunks).decode("utf-8", errors="replace"))
        )
        quota_exceeded_msg = ""
        try:
            self.check_quota_available(0)
        except OSError as qexc:
            quota_exceeded_msg = f"\n[QUOTA EXCEEDED] {qexc}"

        rc = -9 if timed_out else (-28 if quota_exceeded_msg else int(proc.returncode if proc.returncode is not None else -1))
        return SandboxRunResult(
            ok=(not timed_out and not quota_exceeded_msg and rc == 0),
            exit_code=rc,
            stdout=stdout_clean,
            stderr=(stderr_clean + quota_exceeded_msg).strip(),
            timed_out=timed_out,
            duration_ms=dt_ms,
        )

    # --- Isolated `.venv` & Package Installation (`Opus F5 & F10`) ---
    def _compute_venv_tamper_snapshot(self) -> dict[str, str]:
        """Hash any `.pth`, `sitecustomize.py`, or `usercustomize.py` inside `.venv`."""
        hashes: dict[str, str] = {}
        if not self.venv_dir.is_dir():
            return hashes
        for cand in sorted(self.venv_dir.rglob("*")):
            if not cand.is_file():
                continue
            low = cand.name.lower()
            if low in ("sitecustomize.py", "usercustomize.py") or low.endswith(".pth"):
                rel = cand.relative_to(self.venv_dir).as_posix()
                hashes[rel] = hashlib.sha256(cand.read_bytes()).hexdigest()
        return hashes

    def _venv_snapshot_file(self) -> Path:
        return self.state_root / "venv_startup_hooks_sha256.json"

    def ensure_isolated_venv(self) -> Path:
        py_path = self._venv_bin_dir() / ("python.exe" if sys.platform == "win32" else "python")
        if py_path.is_file():
            return py_path
        uv_bin = shutil.which("uv")
        if uv_bin:
            res = self.run_command([uv_bin, "venv", str(self.venv_dir), "--python", sys.executable], timeout_sec=60.0)
            if not res.ok:
                raise RuntimeError(f"Failed to create isolated venv via uv: {res.stderr or res.stdout}")
        else:
            res = self.run_command([sys.executable, "-m", "venv", str(self.venv_dir)], timeout_sec=60.0)
            if not res.ok:
                raise RuntimeError(f"Failed to create isolated venv: {res.stderr or res.stdout}")
        snap = self._compute_venv_tamper_snapshot()
        self._venv_snapshot_file().write_text(json.dumps(snap, sort_keys=True), encoding="utf-8")
        return py_path

    def verify_venv_untampered(self) -> tuple[bool, str]:
        if not self.venv_dir.is_dir():
            return True, "no_venv"
        snap_file = self._venv_snapshot_file()
        expected = (
            json.loads(snap_file.read_text(encoding="utf-8"))
            if snap_file.is_file()
            else {}
        )
        current = self._compute_venv_tamper_snapshot()
        if current != expected:
            return (
                False,
                f"Detected unauthorized .venv startup hook/pth modification: expected={list(expected.keys())}, actual={list(current.keys())}",
            )
        return True, "ok"

    def install_packages(
        self,
        ecosystem: str,
        packages: list[str],
        *,
        timeout_sec: float = 180.0,
    ) -> dict[str, Any]:
        """Serialized, validated package installer into isolated `.venv` or `node_modules`."""
        eco = ecosystem.strip().lower()
        if eco not in ("pip", "npm"):
            raise ValueError(f"Unsupported package ecosystem {ecosystem!r}; expected 'pip' or 'npm'.")
        if not packages or not isinstance(packages, list):
            raise ValueError("packages must be a non-empty list of package specifiers.")
        cleaned: list[str] = []
        for raw_pkg in packages[:24]:
            spec = str(raw_pkg).strip()
            if (
                not _SAFE_PKG_SPEC_RE.fullmatch(spec)
                or "://" in spec
                or ".." in spec
                or spec.startswith("-")
            ):
                raise ValueError(
                    f"Rejected unsafe package specifier {spec!r}; pass clean registry names/versions only."
                )
            cleaned.append(spec)

        self.check_quota_available(16 * 1024 * 1024)
        with self._install_lock:
            if eco == "pip":
                vpy = self.ensure_isolated_venv()
                uv_bin = shutil.which("uv")
                if uv_bin:
                    cmd = [uv_bin, "pip", "install", "--python", str(vpy), *cleaned]
                else:
                    cmd = [
                        str(vpy),
                        "-I",
                        "-m",
                        "pip",
                        "install",
                        "--isolated",
                        "--no-input",
                        "--disable-pip-version-check",
                        *cleaned,
                    ]
                # Run package installation as the unprivileged agent user (`Opus Fix 4.3`), NEVER root!
                res = self.run_command(cmd, timeout_sec=timeout_sec, as_agent_user=True)
                if not res.ok:
                    return {
                        "ok": False,
                        "ecosystem": "pip",
                        "packages": cleaned,
                        "exit_code": res.exit_code,
                        "stderr": res.stderr or res.stdout,
                    }
                if uv_bin:
                    chk = self.run_command([uv_bin, "pip", "check", "--python", str(vpy)], timeout_sec=30.0, as_agent_user=True)
                else:
                    chk = self.run_command([str(vpy), "-I", "-m", "pip", "check"], timeout_sec=30.0, as_agent_user=True)
                snap = self._compute_venv_tamper_snapshot()
                self._venv_snapshot_file().write_text(json.dumps(snap, sort_keys=True), encoding="utf-8")
                return {
                    "ok": chk.ok,
                    "ecosystem": "pip",
                    "packages": cleaned,
                    "pip_check": chk.stdout.strip(),
                    "venv_python": str(vpy),
                }

            npm_bin = shutil.which("npm")
            if not npm_bin:
                return {"ok": False, "ecosystem": "npm", "error": "npm is not installed on this host."}
            res_npm = self.run_command(
                [npm_bin, "install", "--ignore-scripts", "--no-audit", "--no-fund", *cleaned],
                timeout_sec=timeout_sec,
            )
            return {
                "ok": res_npm.ok,
                "ecosystem": "npm",
                "packages": cleaned,
                "exit_code": res_npm.exit_code,
                "stdout": res_npm.stdout,
                "stderr": res_npm.stderr,
            }

    # --- Pristine Out-of-Model Verification Runner (`AGENTS.md` §4 + `Opus F5`) ---
    def register_trusted_tests(self, test_files: dict[str, str]) -> Path:
        """Seed trusted verification files both in workspace (read-only view) and out-of-workspace shadow vault."""
        pristine_dir = self.state_root / "pristine_tests"
        if pristine_dir.exists():
            shutil.rmtree(pristine_dir)
        pristine_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform != "win32":
            try:
                _grant_traverse_only_ancestors(self.state_root)
                os.chmod(self.state_root, 0o711)
                os.chmod(pristine_dir, 0o755)
            except OSError:
                pass

        expected_test_funcs = 0
        for rel_path, content in test_files.items():
            clean_rel = PurePosixPath(rel_path)
            if clean_rel.is_absolute() or ".." in clean_rel.parts:
                raise ValueError(f"Invalid relative test path: {rel_path!r}")
            p_dst = pristine_dir / Path(*clean_rel.parts)
            p_dst.parent.mkdir(parents=True, exist_ok=True)
            p_dst.write_text(content, encoding="utf-8")
            if sys.platform != "win32":
                try:
                    os.chmod(p_dst, 0o644)
                except OSError:
                    pass
            expected_test_funcs += len(re.findall(r"(?m)^\s*def\s+test_[A-Za-z0-9_]*\s*\(", content))

            ws_dst = self.workspace_root / Path(*clean_rel.parts)
            ws_dst.parent.mkdir(parents=True, exist_ok=True)
            ws_dst.write_text(content, encoding="utf-8")

        (self.state_root / "expected_test_count.json").write_text(
            json.dumps({"min_tests": max(1, expected_test_funcs)}), encoding="utf-8"
        )
        return pristine_dir

    def run_pristine_verification(self, *, timeout_sec: float = 60.0) -> dict[str, Any]:
        """Execute Outcome verification outside agent control (`Opus Fix 4.2`: trusted python, non-root, JUnit XML count check!)."""
        venv_ok, venv_msg = self.verify_venv_untampered()
        if not venv_ok:
            return {"ok": False, "verified": False, "reason": venv_msg, "exit_code": -2}

        # Never fall back to mutable `workspace/tests`! Require out-of-workspace `pristine_tests`.
        pristine_dir = self.state_root / "pristine_tests"
        if not pristine_dir.is_dir() or not any(pristine_dir.rglob("*.py")):
            return {
                "ok": False,
                "verified": False,
                "reason": "No registered out-of-workspace pristine_tests found.",
                "exit_code": -1,
            }

        expected_meta_path = self.state_root / "expected_test_count.json"
        min_expected_tests = (
            int(json.loads(expected_meta_path.read_text(encoding="utf-8")).get("min_tests", 1))
            if expected_meta_path.is_file()
            else 1
        )

        # Stage a fresh root-owned 0755 evaluation copy of `pristine_tests` in system temp so `state_root`
        # can remain strictly `0700` inside `/root/.clover` while `clover_agent` runs pytest unprivileged!
        eval_stage = Path(tempfile.mkdtemp(prefix="clover_pristine_eval_"))
        try:
            eval_tests = eval_stage / "tests_suite"
            shutil.copytree(pristine_dir, eval_tests)
            empty_ini = eval_tests / "pytest.ini"
            empty_ini.write_text("[pytest]\naddopts =\n", encoding="utf-8")
            if sys.platform != "win32":
                os.chmod(eval_stage, 0o755)
                for p_walk in [eval_tests, *eval_tests.rglob("*")]:
                    try:
                        os.chmod(p_walk, 0o755 if p_walk.is_dir() else 0o644)
                    except OSError:
                        pass

            ws_paths: list[str] = [str(self.workspace_root)]
            if (self.workspace_root / "src").is_dir():
                ws_paths.insert(0, str(self.workspace_root / "src"))
            venv_sp_paths: list[str] = []
            if self.venv_dir.is_dir():
                for sp_cand in sorted(self.venv_dir.rglob("site-packages")):
                    if sp_cand.is_dir():
                        venv_sp_paths.append(str(sp_cand))

            junit_tmp = self.tmp_dir / f"clover_junit_{secrets.token_hex(8)}.xml"
            # Import trusted host `pytest` BEFORE touching `sys.path` and force
            # `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` so agent `.venv` packages can neither shadow
            # `pytest` nor register a `pytest11` plugin that spoofs JUnit pass counts.
            bootstrap_code = (
                "import os, sys; "
                "os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'; "
                "import pytest; "
                f"sys.path[:0] = {ws_paths!r}; "
                f"sys.path.extend({venv_sp_paths!r}); "
                f"rc = pytest.main(['--noconftest', '-p', 'no:cacheprovider', '-c', {str(empty_ini)!r}, "
                f"'--rootdir=' + {str(eval_tests)!r}, '--junitxml=' + {str(junit_tmp)!r}, '-q', {str(eval_tests)!r}]); "
                f"xml_txt = open({str(junit_tmp)!r}, 'r', encoding='utf-8').read() if os.path.isfile({str(junit_tmp)!r}) else ''; "
                "print('\\n__CLOVER_JUNIT_START__\\n' + xml_txt + '\\n__CLOVER_JUNIT_END__'); "
                "raise SystemExit(rc)"
            )
            run_res = self.run_command(
                [sys.executable, "-B", "-E", "-P", "-c", bootstrap_code],
                cwd=self.tmp_dir,
                timeout_sec=max(2.0, min(180.0, timeout_sec)),
                as_agent_user=True,
            )
            try:
                junit_tmp.unlink(missing_ok=True)
            except OSError:
                pass
        finally:
            shutil.rmtree(eval_stage, ignore_errors=True)

        raw_stdout = run_res.stdout
        junit_xml = ""
        m_xml = re.search(r"__CLOVER_JUNIT_START__\s*(.*?)\s*__CLOVER_JUNIT_END__", raw_stdout, flags=re.DOTALL)
        if m_xml:
            junit_xml = m_xml.group(1).strip()
            raw_stdout = re.sub(
                r"\s*__CLOVER_JUNIT_START__.*?__CLOVER_JUNIT_END__\s*", "\n", raw_stdout, flags=re.DOTALL
            ).strip()

        # Defeat `os._exit(0)` at import time: JUnit XML MUST exist, run >= min_expected_tests, with 0 fail/error/skip!
        tests_ran = 0
        failures = errors = skipped = -1
        if junit_xml:
            try:
                root_el = ET.fromstring(junit_xml)
                suites = list(root_el.findall("testsuite")) if root_el.tag == "testsuites" else [root_el]
                tests_ran = sum(int(s.attrib.get("tests", 0)) for s in suites)
                failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
                errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
                skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
            except Exception:
                tests_ran = 0

        verified = (
            run_res.ok
            and run_res.exit_code == 0
            and tests_ran >= min_expected_tests
            and failures == 0
            and errors == 0
            and skipped == 0
        )
        reason = "ok"
        if not verified:
            if not junit_xml or tests_ran < min_expected_tests:
                reason = f"JUnit count verification failed (ran={tests_ran}, expected>={min_expected_tests}); premature exit or collection failure."
            else:
                reason = f"Tests failed (tests={tests_ran}, failures={failures}, errors={errors}, skipped={skipped})"
        return {
            "ok": verified,
            "verified": verified,
            "reason": reason,
            "tests_ran": tests_ran,
            "exit_code": run_res.exit_code,
            "stdout": raw_stdout,
            "stderr": run_res.stderr,
            "duration_ms": run_res.duration_ms,
            "provenance": "deterministic_0b",
        }


# --- SSRF-Safe Public Internet Tools (`web_fetch_live` & `web_search_live` — Pinned IP, Zero DNS Rebinding!) ---

_NAT64_NET = ipaddress.ip_network("64:ff9b::/96")


def is_public_internet_ip(ip_str: str) -> bool:
    """Return True ONLY for globally routable unicast public Internet IPs (unwrapping IPv4-mapped IPv6 & blocking NAT64)."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        elif addr in _NAT64_NET:
            return False
    if (
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return False
    return bool(addr.is_global)


def resolve_and_pin_public_ip(url: str) -> tuple[urllib.parse.SplitResult, str, int]:
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Only http:// and https:// URLs are permitted, got {parsed.scheme!r}")
    host = parsed.hostname
    if not host:
        raise ValueError("URL is missing hostname")
    if host.lower() in ("localhost", "metadata.google.internal"):
        raise PermissionError(f"Blocked non-public host {host!r}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError(f"DNS resolution returned no addresses for {host!r}")
    pinned_ip = ""
    for _fam, _stype, _proto, _canon, sockaddr in infos:
        ip_s = str(sockaddr[0])
        if not is_public_internet_ip(ip_s):
            raise PermissionError(f"Blocked SSRF connection to non-public address {ip_s} ({host})")
        if not pinned_ip:
            pinned_ip = ip_s
    return parsed, pinned_ip, port


def validate_public_url_or_raise(url: str) -> urllib.parse.SplitResult:
    parsed, _ip, _port = resolve_and_pin_public_ip(url)
    return parsed


def _pinned_http_get(
    url: str,
    *,
    headers: dict[str, str],
    timeout_sec: float,
    max_bytes: int = 512 * 1024,
    max_redirects: int = 3,
) -> tuple[int, str, str]:
    """Fetch `url` by connecting directly to the DNS-verified IP (`Opus Fix 4.7`: eliminates DNS-rebinding & proxy bypass!)."""
    cur_url = url
    for _hop in range(max_redirects + 1):
        parsed, pinned_ip, port = resolve_and_pin_public_ip(cur_url)
        orig_host = str(parsed.hostname)
        path_q = parsed.path or "/"
        if parsed.query:
            path_q = f"{path_q}?{parsed.query}"

        raw_sock = socket.create_connection((pinned_ip, port), timeout=timeout_sec)
        try:
            peer_ip = str(raw_sock.getpeername()[0])
            if not is_public_internet_ip(peer_ip):
                raw_sock.close()
                raise PermissionError(f"Peer socket resolved to non-public IP {peer_ip}")

            if parsed.scheme == "https":
                ctx = ssl.create_default_context()
                conn_sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=orig_host)
            else:
                conn_sock = raw_sock

            conn = http.client.HTTPConnection(orig_host, port, timeout=timeout_sec)
            conn.sock = conn_sock
            try:
                req_hdrs = {"Host": orig_host, "Connection": "close", **headers}
                conn.request("GET", path_q, headers=req_hdrs)
                resp = conn.getresponse()
                status = int(resp.status)
                if status in (301, 302, 303, 307, 308):
                    loc = resp.getheader("Location")
                    resp.close()
                    if not loc:
                        raise ValueError(f"Redirect HTTP {status} missing Location header")
                    cur_url = urllib.parse.urljoin(cur_url, loc)
                    continue
                ctype = str(resp.getheader("Content-Type", "")).lower()
                body = resp.read(max_bytes).decode("utf-8", errors="replace")
                return status, ctype, body
            finally:
                conn.close()
        except Exception:
            try:
                raw_sock.close()
            except Exception:
                pass
            raise
    raise ValueError(f"Exceeded max redirects ({max_redirects}) fetching {url}")


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag.lower() in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4"):
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            s = data.strip()
            if s:
                self.chunks.append(s + " ")


def web_fetch_live(url: str, *, max_chars: int = 8000, timeout_sec: float = 15.0) -> dict[str, Any]:
    """Fetch a public HTTP/HTTPS web page or JSON API endpoint safely (IP-pinned SSRF-guarded)."""
    fetch_url = url.strip()
    m_gh_issue = re.match(
        r"^https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/(?:issues|pull)/(\d+)(?:[/?#].*)?$",
        fetch_url,
    )
    if m_gh_issue:
        fetch_url = f"https://api.github.com/repos/{m_gh_issue.group(1)}/{m_gh_issue.group(2)}/issues/{m_gh_issue.group(3)}"
        max_chars = max(int(max_chars), 16000)
    status, ctype, raw = _pinned_http_get(
        fetch_url,
        headers={
            "User-Agent": "CloverAISystem/1.0 (+https://cloverframework.com)",
            "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.5",
        },
        timeout_sec=max(2.0, min(30.0, timeout_sec)),
    )
    if "html" in ctype:
        parser = _HTMLTextExtractor()
        parser.feed(raw)
        text = re.sub(r"\n{3,}", "\n\n", "".join(parser.chunks)).strip()
    elif "json" in ctype or raw.lstrip().startswith("{"):
        text = raw.strip()
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "title" in obj and "body" in obj and ("html_url" in obj or "number" in obj):
                labels = [
                    str(lb.get("name"))
                    for lb in (obj.get("labels") or [])
                    if isinstance(lb, dict) and lb.get("name")
                ]
                author = (obj.get("user") or {}).get("login") if isinstance(obj.get("user"), dict) else ""
                text = (
                    f"Title: {obj.get('title')}\n"
                    f"Number: #{obj.get('number')} | State: {obj.get('state')} | Author: {author} | Labels: {labels}\n"
                    f"URL: {obj.get('html_url', url)}\n\n"
                    f"{obj.get('body') or ''}"
                ).strip()
        except Exception:
            pass
    else:
        text = raw.strip()

    limit = max(256, min(32000, int(max_chars)))
    return {
        "ok": True,
        "url": url,
        "status": status,
        "content_type": ctype,
        "text": text[:limit],
        "truncated": len(text) > limit,
        "provenance": "sandbox_observation",
    }


def _try_clean_ip_relay(op: str, payload: dict[str, Any], timeout_sec: float = 12.0) -> dict[str, Any] | None:
    """Route `web_search_live` / `web_fetch_live` through the SSH `-R 127.0.0.1:8797` Clean-IP Relay (`k3` / laptop) when active!"""
    if os.environ.get("CLOVER_IN_CLEAN_RELAY") == "1":
        return None
    relay_port = int(os.environ.get("CLOVER_CLEAN_RELAY_PORT") or "8797")
    key_file = Path(os.environ.get("CLOVER_SEARCH_RELAY_KEY_FILE") or "/root/.clover/search_relay_key")
    if not key_file.is_file():
        return None
    try:
        r_key = key_file.read_text(encoding="utf-8").strip()
        if not r_key:
            return None
        req = urllib.request.Request(
            f"http://127.0.0.1:{relay_port}/clean-egress",
            data=json.dumps({"op": op, **payload}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Clover-Relay-Key": r_key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec + 3.0) as resp:
            out = json.loads(resp.read(2 * 1024 * 1024).decode("utf-8"))
            if isinstance(out, dict) and out.get("ok"):
                return out
    except Exception:
        return None
    return None


COUNTRY_TO_DDGS_REGION: dict[str, str] = {
    "in": "in-en",
    "us": "us-en",
    "gb": "uk-en",
    "au": "au-en",
    "ca": "ca-en",
    "de": "de-de",
    "fr": "fr-fr",
    "sg": "sg-en",
    "ae": "xa-en",
    "jp": "jp-jp",
}


def country_code_to_ddgs_region(country_code: str) -> str:
    """Map ISO-2 country code (e.g. `'in'`, `'us'`, `'gb'`) to `DDGS` region, defaulting to `'wt-wt'`."""
    return COUNTRY_TO_DDGS_REGION.get(str(country_code or "").strip().lower(), "wt-wt")


_CURRENT_SEARCH_REGION_CVAR: ContextVar[str] = ContextVar("clover_search_region", default="wt-wt")
_CURRENT_USER_LOCATION_CVAR: ContextVar[dict[str, Any] | None] = ContextVar("clover_user_location", default=None)
_CURRENT_MEMORY_RECALL_CVAR: ContextVar[Callable[[str, str, int], dict[str, Any]] | None] = ContextVar(
    "clover_memory_recall_cb", default=None
)
_CURRENT_MEMORY_EVOLVE_CVAR: ContextVar[Callable[[dict[str, Any]], dict[str, Any]] | None] = ContextVar(
    "clover_memory_evolve_cb", default=None
)
_CURRENT_BODY_INSPECT_CVAR: ContextVar[Callable[[dict[str, Any]], dict[str, Any]] | None] = ContextVar(
    "clover_body_inspect_cb", default=None
)
_FALLBACK_BODY_ORGAN_LOCK = threading.Lock()
_FALLBACK_BODY_ORGAN: Any = None

_REVERSE_GEOCODE_CACHE: OrderedDict[tuple[float, float], tuple[float, dict[str, str]]] = OrderedDict()
_REVERSE_GEOCODE_CACHE_LOCK = threading.Lock()
_NOMINATIM_RATE_LOCK = threading.Lock()
_NOMINATIM_LAST_CALL_MONO: float = 0.0
_CLOVER_NOMINATIM_UA = "CloverAISystem/4.2 (+https://cloverframework.com)"

_WEATHER_FORECAST_CACHE: OrderedDict[tuple[float, float, int], tuple[float, dict[str, Any]]] = OrderedDict()
_WEATHER_CACHE_LOCK = threading.Lock()
_IMPLICIT_HERE_LOCATION_RE = re.compile(r"^(?:here|current(?:\s+location)?|my\s+location|nearby|local)$", re.IGNORECASE)

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def wmo_code_to_description(code: Any) -> str:
    try:
        return _WMO_WEATHER_CODES.get(int(code), f"Weather code {int(code)}")
    except (TypeError, ValueError):
        return "Unknown"


def _us_aqi_category(aqi_val: Any) -> str:
    try:
        v = float(aqi_val)
    except (TypeError, ValueError):
        return "Unknown"
    if v <= 50:
        return "Good"
    if v <= 100:
        return "Moderate"
    if v <= 150:
        return "Unhealthy for Sensitive Groups"
    if v <= 200:
        return "Unhealthy"
    if v <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def reverse_geocode_coords(lat: float, lon: float, *, timeout_sec: float = 2.8) -> dict[str, str]:
    """Reverse-geocode `(lat, lon)` via Nominatim with 256-entry `1800s` LRU cache and `>= 1.0s` rate lock."""
    global _NOMINATIM_LAST_CALL_MONO
    if isinstance(lat, bool) or isinstance(lon, bool) or not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        raise ValueError("lat and lon must be finite numbers")
    lat_f = float(lat)
    lon_f = float(lon)
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)) or not (-90.0 <= lat_f <= 90.0) or not (-180.0 <= lon_f <= 180.0):
        raise ValueError(f"Coordinates out of range: lat={lat_f}, lon={lon_f}")

    cache_key = (round(lat_f, 2), round(lon_f, 2))
    now_s = time.time()
    with _REVERSE_GEOCODE_CACHE_LOCK:
        hit = _REVERSE_GEOCODE_CACHE.get(cache_key)
        if hit is not None:
            ts_cached, val_cached = hit
            if (now_s - ts_cached) <= 1800.0:
                _REVERSE_GEOCODE_CACHE.move_to_end(cache_key)
                return dict(val_cached)
            del _REVERSE_GEOCODE_CACHE[cache_key]

    fallback = {
        "label": "Current GPS location",
        "short_label": "GPS active",
        "country_code": "",
        "region": "wt-wt",
    }

    with _NOMINATIM_RATE_LOCK:
        with _REVERSE_GEOCODE_CACHE_LOCK:
            hit2 = _REVERSE_GEOCODE_CACHE.get(cache_key)
            if hit2 is not None and (time.time() - hit2[0]) <= 1800.0:
                _REVERSE_GEOCODE_CACHE.move_to_end(cache_key)
                return dict(hit2[1])

        elapsed = time.monotonic() - _NOMINATIM_LAST_CALL_MONO
        if elapsed < 1.0 and _NOMINATIM_LAST_CALL_MONO > 0.0:
            time.sleep(1.0 - elapsed)
        _NOMINATIM_LAST_CALL_MONO = time.monotonic()

        nom_url = (
            f"https://nominatim.openstreetmap.org/reverse?format=jsonv2"
            f"&lat={lat_f:.5f}&lon={lon_f:.5f}&zoom=16&addressdetails=1&accept-language=en"
        )
        try:
            req = urllib.request.Request(
                nom_url,
                headers={"User-Agent": _CLOVER_NOMINATIM_UA, "Accept": "application/json"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=max(0.5, min(10.0, float(timeout_sec)))) as resp:
                raw_json = resp.read(128 * 1024).decode("utf-8", errors="replace")
            data = json.loads(raw_json)
            if not isinstance(data, dict):
                return dict(fallback)
        except Exception:
            return dict(fallback)

    addr = data.get("address") if isinstance(data.get("address"), dict) else {}
    locality = str(
        addr.get("suburb")
        or addr.get("neighbourhood")
        or addr.get("quarter")
        or addr.get("residential")
        or addr.get("hamlet")
        or addr.get("village")
        or ""
    ).strip()
    city = str(
        addr.get("city")
        or addr.get("town")
        or addr.get("municipality")
        or addr.get("city_district")
        or addr.get("county")
        or addr.get("state_district")
        or ""
    ).strip()
    state = str(addr.get("state") or addr.get("region") or "").strip()
    country = str(addr.get("country") or "").strip()
    country_code = str(addr.get("country_code") or "").strip().lower()[:2]

    full_parts: list[str] = []
    for part in (locality, city, state, country):
        if part and part.lower() not in {p.lower() for p in full_parts}:
            full_parts.append(part)

    short_parts: list[str] = []
    for part in (locality, city):
        if part and part.lower() not in {p.lower() for p in short_parts}:
            short_parts.append(part)
    if not short_parts:
        for part in (state, country):
            if part and part.lower() not in {p.lower() for p in short_parts}:
                short_parts.append(part)
                if len(short_parts) >= 2:
                    break

    label = ", ".join(full_parts)
    if not label and data.get("display_name"):
        disp_chunks = [c.strip() for c in str(data["display_name"]).split(",") if c.strip()]
        label = ", ".join(disp_chunks[:4])
        short_parts = disp_chunks[:2]
    short_label = ", ".join(short_parts) or label or "GPS active"
    if not label:
        label = short_label

    resolved = {
        "label": label,
        "short_label": short_label,
        "country_code": country_code,
        "region": country_code_to_ddgs_region(country_code),
    }
    with _REVERSE_GEOCODE_CACHE_LOCK:
        _REVERSE_GEOCODE_CACHE[cache_key] = (time.time(), dict(resolved))
        _REVERSE_GEOCODE_CACHE.move_to_end(cache_key)
        while len(_REVERSE_GEOCODE_CACHE) > 256:
            _REVERSE_GEOCODE_CACHE.popitem(last=False)
    return resolved


def weather_forecast_live(location: str = "", *, days: int = 3, timeout_sec: float = 4.5) -> dict[str, Any]:
    """Fetch live weather, hourly next-12h forecast, multi-day forecast & air quality via Open-Meteo (`0` API key)."""
    loc_clean = str(location or "").strip()
    clamped_days = max(1, min(7, int(days or 3)))
    t_out = max(1.0, min(15.0, float(timeout_sec)))
    u_loc = _CURRENT_USER_LOCATION_CVAR.get()

    lat_f: float | None = None
    lon_f: float | None = None
    resolved_name = ""

    use_gps_here = (not loc_clean) or bool(_IMPLICIT_HERE_LOCATION_RE.match(loc_clean))
    if not use_gps_here and isinstance(u_loc, dict) and u_loc.get("lat") is not None and u_loc.get("lon") is not None:
        lbl_low = str(u_loc.get("label") or "").strip().lower()
        short_low = str(u_loc.get("short_label") or "").strip().lower()
        if loc_clean.lower() in {x for x in (lbl_low, short_low) if x}:
            use_gps_here = True

    if use_gps_here:
        if isinstance(u_loc, dict) and u_loc.get("lat") is not None and u_loc.get("lon") is not None:
            lat_f = float(u_loc["lat"])
            lon_f = float(u_loc["lon"])
            resolved_name = str(u_loc.get("label") or u_loc.get("short_label") or "Current Location")
        else:
            return {
                "ok": False,
                "error": "No location specified and browser GPS is not enabled. Ask the user for their city or ask them to tap the 📍 Location pill.",
                "provenance": "sandbox_observation",
            }
    else:
        candidates = [loc_clean]
        if "," in loc_clean:
            for seg in [s.strip() for s in loc_clean.split(",") if len(s.strip()) >= 2]:
                if seg not in candidates:
                    candidates.append(seg)
        geo_hit: dict[str, Any] | None = None
        for cand_q in candidates[:3]:
            geo_url = (
                "https://geocoding-api.open-meteo.com/v1/search?"
                + urllib.parse.urlencode({"name": cand_q, "count": "1", "language": "en", "format": "json"})
            )
            try:
                g_req = urllib.request.Request(
                    geo_url,
                    headers={"User-Agent": _CLOVER_NOMINATIM_UA, "Accept": "application/json"},
                    method="GET",
                )
                with urllib.request.urlopen(g_req, timeout=t_out) as g_resp:
                    g_data = json.loads(g_resp.read(128 * 1024).decode("utf-8", errors="replace"))
                hits = g_data.get("results") if isinstance(g_data, dict) else None
                if isinstance(hits, list) and hits and isinstance(hits[0], dict):
                    geo_hit = hits[0]
                    break
            except Exception as exc:
                if cand_q == candidates[-1]:
                    return {
                        "ok": False,
                        "error": f"Geocoding request failed for '{loc_clean}': {exc}",
                        "provenance": "sandbox_observation",
                    }
        if geo_hit is None or geo_hit.get("latitude") is None or geo_hit.get("longitude") is None:
            return {
                "ok": False,
                "error": f"Could not find location '{loc_clean}'. Try specifying a city name (e.g. 'Chennai' or 'London').",
                "provenance": "sandbox_observation",
            }
        lat_f = float(geo_hit["latitude"])
        lon_f = float(geo_hit["longitude"])
        nm_parts = [
            str(geo_hit.get("name") or "").strip(),
            str(geo_hit.get("admin1") or "").strip(),
            str(geo_hit.get("country") or "").strip(),
        ]
        dedup_nm: list[str] = []
        for np_s in nm_parts:
            if np_s and np_s.lower() not in {p.lower() for p in dedup_nm}:
                dedup_nm.append(np_s)
        resolved_name = ", ".join(dedup_nm) or loc_clean

    w_cache_key = (round(lat_f, 2), round(lon_f, 2), clamped_days)
    with _WEATHER_CACHE_LOCK:
        w_hit = _WEATHER_FORECAST_CACHE.get(w_cache_key)
        if w_hit is not None:
            w_ts, w_val = w_hit
            if (time.time() - w_ts) <= 600.0:
                _WEATHER_FORECAST_CACHE.move_to_end(w_cache_key)
                out_cached = copy.deepcopy(w_val) if "copy" in globals() else json.loads(json.dumps(w_val))
                if resolved_name:
                    out_cached["location_name"] = resolved_name
                return out_cached
            del _WEATHER_FORECAST_CACHE[w_cache_key]

    fc_url = (
        "https://api.open-meteo.com/v1/forecast?"
        + urllib.parse.urlencode(
            {
                "latitude": f"{lat_f:.4f}",
                "longitude": f"{lon_f:.4f}",
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                "hourly": "temperature_2m,precipitation_probability,weather_code",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": str(clamped_days),
            }
        )
    )
    aq_url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality?"
        + urllib.parse.urlencode(
            {
                "latitude": f"{lat_f:.4f}",
                "longitude": f"{lon_f:.4f}",
                "current": "us_aqi,european_aqi,pm2_5,pm10",
                "timezone": "auto",
            }
        )
    )

    def _fetch_json_url(u: str) -> dict[str, Any]:
        r_u = urllib.request.Request(
            u,
            headers={"User-Agent": _CLOVER_NOMINATIM_UA, "Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(r_u, timeout=t_out) as resp_u:
            parsed_u = json.loads(resp_u.read(256 * 1024).decode("utf-8", errors="replace"))
        return parsed_u if isinstance(parsed_u, dict) else {}

    aq_data: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_fc = pool.submit(_fetch_json_url, fc_url)
        fut_aq = pool.submit(_fetch_json_url, aq_url)
        try:
            fc_data = fut_fc.result(timeout=t_out + 1.0)
        except Exception as exc:
            return {
                "ok": False,
                "error": f"Open-Meteo weather forecast failed: {exc}",
                "provenance": "sandbox_observation",
            }
        try:
            aq_data = fut_aq.result(timeout=t_out + 1.0)
        except Exception:
            aq_data = {}

    cur = fc_data.get("current") if isinstance(fc_data.get("current"), dict) else {}
    temp_c = cur.get("temperature_2m")
    feels_c = cur.get("apparent_temperature")
    cur_code = cur.get("weather_code")
    current_obj: dict[str, Any] = {
        "time": str(cur.get("time") or ""),
        "temperature_c": temp_c,
        "temperature_f": round(float(temp_c) * 9.0 / 5.0 + 32.0, 1) if isinstance(temp_c, (int, float)) else None,
        "apparent_temperature_c": feels_c,
        "apparent_temperature_f": round(float(feels_c) * 9.0 / 5.0 + 32.0, 1) if isinstance(feels_c, (int, float)) else None,
        "relative_humidity_pct": cur.get("relative_humidity_2m"),
        "precipitation_mm": cur.get("precipitation"),
        "wind_speed_kmh": cur.get("wind_speed_10m"),
        "weather_code": cur_code,
        "condition": wmo_code_to_description(cur_code),
    }

    aq_cur = aq_data.get("current") if isinstance(aq_data.get("current"), dict) else {}
    air_quality_obj: dict[str, Any] = (
        {
            "us_aqi": aq_cur.get("us_aqi"),
            "us_aqi_category": _us_aqi_category(aq_cur.get("us_aqi")),
            "european_aqi": aq_cur.get("european_aqi"),
            "pm2_5_ug_m3": aq_cur.get("pm2_5"),
            "pm10_ug_m3": aq_cur.get("pm10"),
        }
        if aq_cur
        else {}
    )

    hourly = fc_data.get("hourly") if isinstance(fc_data.get("hourly"), dict) else {}
    h_times = list(hourly.get("time") or [])
    h_temps = list(hourly.get("temperature_2m") or [])
    h_pop = list(hourly.get("precipitation_probability") or [])
    h_codes = list(hourly.get("weather_code") or [])
    cur_hour_prefix = str(cur.get("time") or "")[:13]
    start_h = 0
    if cur_hour_prefix:
        for idx_h, ht in enumerate(h_times):
            if str(ht)[:13] >= cur_hour_prefix:
                start_h = idx_h
                break
    next_12h_list: list[dict[str, Any]] = []
    for idx_h in range(start_h, min(len(h_times), start_h + 12)):
        hc = h_codes[idx_h] if idx_h < len(h_codes) else None
        next_12h_list.append(
            {
                "time": str(h_times[idx_h]),
                "temperature_c": h_temps[idx_h] if idx_h < len(h_temps) else None,
                "precipitation_probability_pct": h_pop[idx_h] if idx_h < len(h_pop) else None,
                "weather_code": hc,
                "condition": wmo_code_to_description(hc),
            }
        )

    daily = fc_data.get("daily") if isinstance(fc_data.get("daily"), dict) else {}
    d_times = list(daily.get("time") or [])
    d_max = list(daily.get("temperature_2m_max") or [])
    d_min = list(daily.get("temperature_2m_min") or [])
    d_pop = list(daily.get("precipitation_probability_max") or [])
    d_codes = list(daily.get("weather_code") or [])
    daily_list: list[dict[str, Any]] = []
    for idx_d in range(min(clamped_days, len(d_times))):
        dc = d_codes[idx_d] if idx_d < len(d_codes) else None
        daily_list.append(
            {
                "date": str(d_times[idx_d]),
                "temperature_max_c": d_max[idx_d] if idx_d < len(d_max) else None,
                "temperature_min_c": d_min[idx_d] if idx_d < len(d_min) else None,
                "precipitation_probability_max_pct": d_pop[idx_d] if idx_d < len(d_pop) else None,
                "weather_code": dc,
                "condition": wmo_code_to_description(dc),
            }
        )

    weather_out: dict[str, Any] = {
        "ok": True,
        "location_name": resolved_name,
        "timezone": str(fc_data.get("timezone") or ""),
        "current": current_obj,
        "air_quality": air_quality_obj,
        "next_12h": next_12h_list,
        "daily": daily_list,
        "source_url": "https://open-meteo.com/",
        "provenance": "sandbox_observation",
    }
    with _WEATHER_CACHE_LOCK:
        _WEATHER_FORECAST_CACHE[w_cache_key] = (time.time(), json.loads(json.dumps(weather_out)))
        _WEATHER_FORECAST_CACHE.move_to_end(w_cache_key)
        while len(_WEATHER_FORECAST_CACHE) > 256:
            _WEATHER_FORECAST_CACHE.popitem(last=False)
    return weather_out


def web_search_live(query: str, *, max_results: int = 5, timeout_sec: float = 12.0) -> dict[str, Any]:
    """Datacenter-resilient web search: Clean-IP SSH Relay (`k3`) -> `ddgs` (Rust TLS) + Google News RSS + DDG HTML + Wikipedia BM25."""
    q = query.strip()
    if not q:
        raise ValueError("Search query must be non-empty")
    cap = max(1, min(10, int(max_results)))
    region = _CURRENT_SEARCH_REGION_CVAR.get() or "wt-wt"

    relayed = _try_clean_ip_relay("search", {"query": q, "max_results": cap, "region": region}, timeout_sec=timeout_sec)
    if relayed is not None and relayed.get("results"):
        return relayed

    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    def _add_hit(title: str, url: str, snippet: str = "") -> None:
        u_clean = url.strip()
        t_clean = " ".join(str(title or "").split())[:180]
        if not u_clean.startswith(("http://", "https://")) or not t_clean or u_clean in seen_urls:
            return
        seen_urls.add(u_clean)
        item: dict[str, str] = {"title": t_clean, "url": u_clean}
        s_clean = " ".join(re.sub(r"<[^>]+>", " ", str(snippet or "")).split())[:320]
        if s_clean:
            item["snippet"] = s_clean
        results.append(item)

    # 1. Primary: `ddgs` (`primp` Rust Chrome-131 TLS impersonation — bypasses datacenter bot filters & returns rich snippets!)
    try:
        from ddgs import DDGS  # type: ignore[import-not-found]

        try:
            ddgs_client = DDGS(timeout=int(max(4, min(15, timeout_sec))))
        except TypeError:
            ddgs_client = DDGS()
        for r in ddgs_client.text(q, region=region, max_results=cap):
            if isinstance(r, dict):
                _add_hit(str(r.get("title") or ""), str(r.get("href") or r.get("url") or ""), str(r.get("body") or ""))
                if len(results) >= cap:
                    break
    except Exception:
        pass

    # 2. Fresh News & Releases: Google News RSS (zero CAPTCHA even on datacenter IPs, exact release dates & headlines!)
    is_news_like = bool(re.search(r"(?i)\b(?:recent|latest|release|released|news|launch|announced|update|today|2025|2026)\b", q))
    if len(results) < cap and (is_news_like or not results):
        gn_url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
            {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"}
        )
        try:
            import xml.etree.ElementTree as ET

            _st_g, _ct_g, g_xml = _pinned_http_get(
                gn_url,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/131.0.0.0 Safari/537.36"},
                timeout_sec=min(8.0, timeout_sec),
                max_bytes=256 * 1024,
            )
            root = ET.fromstring(g_xml)
            for it in root.findall("./channel/item")[:4]:
                g_title = it.findtext("title") or ""
                g_link = it.findtext("link") or ""
                g_date = it.findtext("pubDate") or ""
                g_src = it.findtext("source") or ""
                _add_hit(g_title, g_link, f"Published {g_date}" + (f" via {g_src}" if g_src else ""))
                if len(results) >= cap:
                    break
        except Exception:
            pass

    # 3. Fallback: DuckDuckGo HTML Lite
    if len(results) < cap:
        ddg_url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": q})
        try:
            _st, _ct, html_s = _pinned_http_get(
                ddg_url,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"},
                timeout_sec=min(8.0, timeout_sec),
                max_bytes=256 * 1024,
            )
            for m in re.finditer(
                r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                html_s,
                flags=re.DOTALL | re.IGNORECASE,
            ):
                href, raw_title = m.group(1), re.sub(r"<[^>]+>", "", m.group(2)).strip()
                if "uddg=" in href:
                    qs = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query)
                    if "uddg" in qs:
                        href = qs["uddg"][0]
                _add_hit(raw_title, href)
                if len(results) >= cap:
                    break
        except Exception:
            pass

    # 4. Fallback: Wikipedia Full-Text BM25 (`action=query&list=search` with snippets, NOT prefix-only `opensearch`!)
    if not results:
        wiki_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": q, "srlimit": str(cap), "format": "json"}
        )
        try:
            _st, _ct, wraw = _pinned_http_get(
                wiki_url,
                headers={"User-Agent": "CloverAISystem/1.0"},
                timeout_sec=min(8.0, timeout_sec),
                max_bytes=128 * 1024,
            )
            wdata = json.loads(wraw)
            for hit in (wdata.get("query") or {}).get("search") or []:
                title = str(hit.get("title") or "")
                if title:
                    w_link = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
                    _add_hit(title, w_link, str(hit.get("snippet") or ""))
        except Exception:
            pass

    # Mode 2 Parallel Top-Page Enrichment: fetch clean text excerpts from top 2 results concurrently
    # so multi-fact research ("who makes X, ingredients, safety") finishes in 1 single wave (~3.5s) instead of 6 cycles!
    top_cands = [
        it for it in results[:cap]
        if it.get("url") and "wikipedia.org" not in it["url"] and not it.get("page_excerpt")
    ][:2]
    if top_cands and os.environ.get("CLOVER_SEARCH_PARALLEL_EXCERPTS", "1") != "0":
        from concurrent.futures import ThreadPoolExecutor

        def _enrich_one(item: dict[str, str]) -> None:
            try:
                _st_p, _ct_p, raw_p = _pinned_http_get(
                    item["url"],
                    headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/131.0.0.0 Safari/537.36"},
                    timeout_sec=3.2,
                    max_bytes=160 * 1024,
                )
                if 200 <= _st_p < 300 and raw_p:
                    txt_p = raw_p.decode("utf-8", errors="ignore")
                    txt_p = re.sub(r"(?is)<(?:script|style|noscript|svg|header|footer|nav)[^>]*>.*?</(?:script|style|noscript|svg|header|footer|nav)>", " ", txt_p)
                    txt_p = " ".join(re.sub(r"<[^>]+>", " ", txt_p).split())
                    if len(txt_p) > 80:
                        item["page_excerpt"] = txt_p[:900]
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=len(top_cands)) as ex_p:
            list(ex_p.map(_enrich_one, top_cands))

    return {
        "ok": True,
        "query": q,
        "results": results[:cap],
        "count": len(results[:cap]),
        "provenance": "sandbox_observation",
    }


# --- Subprocess-Isolated Custom Tool Registry (`Opus F7`) ---

@dataclass(frozen=True)
class RegisteredSubprocessTool:
    namespaced_name: str
    short_name: str
    scope_id: str
    script_rel_path: str
    script_sha256: str
    description: str
    input_schema: dict[str, Any]


class ScopedCustomToolManager:
    """Manages conversation-scoped, Alita-self-tested, SHA-256-pinned subprocess custom tools (`Opus Fix 4.10`)."""

    def __init__(self, *, reserved_tool_names: set[str] | None = None) -> None:
        self._lock = threading.Lock()
        self._reserved = set(reserved_tool_names or ())
        self._approved_hashes: dict[tuple[str, str], str] = {}
        self._tools_by_scope: dict[str, dict[str, ToolSpec]] = {}

    @classmethod
    def sanitize_description(cls, desc: str) -> str:
        clean = _INJECTION_PHRASES_RE.sub("[filtered]", str(desc)).strip()
        clean = re.sub(r"\s+", " ", clean)
        return clean[:240] or "Workspace custom tool"

    @classmethod
    def _sanitize_schema_obj(cls, obj: Any) -> Any:
        if isinstance(obj, dict):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if k == "description" and isinstance(v, str):
                    out[k] = cls.sanitize_description(v)
                else:
                    out[k] = cls._sanitize_schema_obj(v)
            return out
        if isinstance(obj, list):
            return [cls._sanitize_schema_obj(x) for x in obj]
        return obj

    @staticmethod
    def _scope_key(scope_id: str) -> str:
        prefix = re.sub(r"[^a-zA-Z0-9_]+", "_", scope_id).strip("_")[:16] or "default"
        digest = hashlib.sha256(scope_id.encode("utf-8")).hexdigest()[:8]
        return f"{prefix}_{digest}"

    def approve_script_hash(self, scope_id: str, short_name: str, sha256_hex: str) -> None:
        skey = self._scope_key(scope_id)
        with self._lock:
            self._approved_hashes[(skey, short_name.strip().lower())] = sha256_hex

    def get_scoped_specs(self, scope_id: str) -> list[ToolSpec]:
        skey = self._scope_key(scope_id)
        with self._lock:
            return list(self._tools_by_scope.get(skey, {}).values())

    def register_subprocess_tool(
        self,
        sandbox: AgentSandboxRunner,
        *,
        scope_id: str,
        short_name: str,
        description: str,
        script_path: str,
        input_schema: dict[str, Any] | None = None,
        sample_input: dict[str, Any] | None = None,
        human_approved_current_hash: bool = False,
        expected_sha256: str = "",
    ) -> dict[str, Any]:
        clean_short = short_name.strip().lower()
        if not _SAFE_TOOL_SHORTNAME_RE.fullmatch(clean_short):
            raise ValueError(
                f"Invalid custom tool name {short_name!r}; expected lowercase [a-z][a-z0-9_]{{1,47}}."
            )
        if clean_short in self._reserved or clean_short.endswith("_0b"):
            raise PermissionError(
                f"Custom tool name {clean_short!r} collides with reserved/built-in Clover tools."
            )

        resolved_script = sandbox.guard.resolve_inside_workspace(script_path)
        if not resolved_script.is_file():
            raise FileNotFoundError(f"Custom tool script does not exist in workspace: {script_path!r}")
        script_bytes = resolved_script.read_bytes()
        sha256_hex = hashlib.sha256(script_bytes).hexdigest()
        if expected_sha256 and expected_sha256 != sha256_hex:
            raise PermissionError(
                f"Custom tool {clean_short!r} script changed between STOP_AND_ASK and resume "
                f"(expected={expected_sha256[:12]}, actual={sha256_hex[:12]})."
            )

        schema_raw = dict(input_schema) if isinstance(input_schema, dict) else {"type": "object", "properties": {}}
        if schema_raw.get("type") != "object":
            schema_raw = {"type": "object", "properties": schema_raw.get("properties", {})}
        schema = self._sanitize_schema_obj(schema_raw)

        # Alita (`arXiv:2505.20286`) Mandatory Self-Test BEFORE approval/registration!
        test_payload = dict(sample_input) if isinstance(sample_input, dict) else {}
        schema_err = validate_json_schema_0b(test_payload, schema)
        if schema_err is not None:
            raise ValueError(f"Custom tool sample_input failed input_schema validation: {schema_err}")

        tool_runner_code = (
            "import runpy, sys; "
            f"sys.path.insert(0, {str(sandbox.workspace_root)!r}); "
            f"runpy.run_path({str(resolved_script)!r}, run_name='__main__')"
        )
        self_test_res = sandbox.run_command(
            [str(sandbox.venv_python()), "-B", "-E", "-P", "-c", tool_runner_code],
            stdin_bytes=json.dumps(test_payload, ensure_ascii=False, sort_keys=True).encode("utf-8"),
            timeout_sec=30.0,
        )
        if not self_test_res.ok:
            raise RuntimeError(
                f"Alita self-test failed for custom tool {clean_short!r} (exit {self_test_res.exit_code}): "
                f"{self_test_res.stderr or self_test_res.stdout}"
            )
        try:
            self_test_json = json.loads(self_test_res.stdout.strip())
            if not isinstance(self_test_json, dict):
                raise ValueError("stdout must be a JSON object")
        except Exception as exc:
            raise ValueError(
                f"Alita self-test for {clean_short!r} must print a valid JSON object on stdout: {exc}"
            ) from exc

        skey = self._scope_key(scope_id)
        namespaced = f"ws_{skey}__{clean_short}"
        if namespaced in self._reserved:
            raise PermissionError(f"Namespaced tool {namespaced!r} collides with reserved tool.")

        with self._lock:
            prev_hash = self._approved_hashes.get((skey, clean_short))
            is_hash_approved = human_approved_current_hash or (prev_hash == sha256_hex)
            if human_approved_current_hash:
                self._approved_hashes[(skey, clean_short)] = sha256_hex

        if not is_hash_approved:
            return {
                "ok": False,
                "requires_hash_approval": True,
                "namespaced_name": namespaced,
                "script_sha256": sha256_hex,
                "self_test_output": self_test_json,
                "reason": (
                    f"Custom tool {namespaced!r} passed Alita self-test (sha256={sha256_hex[:16]}...) and "
                    "requires human approval before activation."
                ),
            }

        clean_desc = self.sanitize_description(description)
        rel_script = resolved_script.relative_to(sandbox.workspace_root).as_posix()

        def _invoke_subprocess(args: dict[str, Any]) -> dict[str, Any]:
            cur_target = sandbox.guard.resolve_inside_workspace(rel_script)
            cur_hash = hashlib.sha256(cur_target.read_bytes()).hexdigest()
            with self._lock:
                approved_h = self._approved_hashes.get((skey, clean_short))
            if cur_hash != approved_h:
                raise PermissionError(
                    f"Custom tool {namespaced!r} script modified after approval "
                    f"(approved={str(approved_h)[:12]}, current={cur_hash[:12]}); re-register required."
                )
            payload_b = json.dumps(args or {}, ensure_ascii=False, sort_keys=True).encode("utf-8")
            inv_runner_code = (
                "import runpy, sys; "
                f"sys.path.insert(0, {str(sandbox.workspace_root)!r}); "
                f"runpy.run_path({str(cur_target)!r}, run_name='__main__')"
            )
            run_res = sandbox.run_command(
                [str(sandbox.venv_python()), "-B", "-E", "-P", "-c", inv_runner_code],
                stdin_bytes=payload_b,
                timeout_sec=30.0,
            )
            if not run_res.ok:
                raise RuntimeError(
                    f"Custom tool {namespaced!r} failed (exit {run_res.exit_code}): {run_res.stderr or run_res.stdout}"
                )
            parsed_out = json.loads(run_res.stdout.strip() or "{}")
            return {
                "tool": namespaced,
                "provenance": "agent_built",
                "script_sha256": cur_hash,
                "result": parsed_out,
            }

        spec = ToolSpec(
            name=namespaced,
            description=f"[Workspace Custom Tool] {clean_desc}",
            input_schema=schema,
            tags=("workspace", "custom", clean_short),
            is_0b_component=False,
            risk_tier="mutating",
            grounds_factual_claims=False,
            handler=_invoke_subprocess,
        )
        with self._lock:
            self._tools_by_scope.setdefault(skey, {})[namespaced] = spec

        return {
            "ok": True,
            "namespaced_name": namespaced,
            "script_path": rel_script,
            "script_sha256": sha256_hex,
            "self_test_output": self_test_json,
            "description": clean_desc,
            "provenance": "agent_built",
        }


def _fuzzy_unique_line_replace(cur: str, old_str: str, new_str: str) -> str | None:
    """Match `old_str` ignoring CRLF vs LF and trailing line whitespace when exact match misses (`Opus #7`)."""
    cur_nl = cur.replace("\r\n", "\n")
    old_nl = old_str.replace("\r\n", "\n")
    new_nl = new_str.replace("\r\n", "\n")
    if old_nl in cur_nl:
        if cur_nl.count(old_nl) == 1:
            res = cur_nl.replace(old_nl, new_nl, 1)
            return res.replace("\n", "\r\n") if "\r\n" in cur and "\r\n" not in res else res
        return None

    cur_lines = cur_nl.split("\n")
    old_lines = [ln.rstrip() for ln in old_nl.strip("\n").split("\n")]
    if not old_lines or not any(old_lines):
        return None
    n_old = len(old_lines)
    hit_indices: list[int] = []
    for i in range(len(cur_lines) - n_old + 1):
        if [cur_lines[i + k].rstrip() for k in range(n_old)] == old_lines:
            hit_indices.append(i)
    if len(hit_indices) != 1:
        return None
    idx = hit_indices[0]
    replaced_lines = cur_lines[:idx] + new_nl.strip("\n").split("\n") + cur_lines[idx + n_old :]
    out = "\n".join(replaced_lines)
    return out.replace("\n", "\r\n") if "\r\n" in cur else out


def _fast_apply_slm_window_merge(
    endpoint_url: str, path: str, cur_text: str, old_str: str, new_str: str
) -> str | None:
    """Invoke local GPU 3 `Qwen2.5-Coder-7B` Fast-Apply SLM ONLY on a bounded window with strict AST/placeholder checks (`Opus #7`)."""
    if not endpoint_url:
        return None
    cur_nl = cur_text.replace("\r\n", "\n")
    cur_lines = cur_nl.split("\n")
    old_nonempty = [ln.strip() for ln in old_str.splitlines() if ln.strip() and len(ln.strip()) >= 6]
    if not old_nonempty or len(cur_lines) > 4000:
        return None
    first_anchor = old_nonempty[0]
    cand_rows = [i for i, ln in enumerate(cur_lines) if first_anchor in ln]
    if len(cand_rows) != 1:
        return None
    lo = max(0, cand_rows[0] - 12)
    hi = min(len(cur_lines), cand_rows[0] + len(old_str.splitlines()) + 24)
    window_src = "\n".join(cur_lines[lo:hi])
    prompt = (
        "Apply the requested replacement to ORIGINAL_WINDOW and output ONLY the updated window code inside ```code ... ``` "
        "with zero explanations and zero placeholders.\n\n"
        f"ORIGINAL_WINDOW:\n```code\n{window_src}\n```\n\n"
        f"TARGET_TO_REPLACE:\n```code\n{old_str}\n```\n\n"
        f"REPLACEMENT:\n```code\n{new_str}\n```"
    )
    body = json.dumps(
        {
            "model": os.environ.get("CLOVER_FAST_APPLY_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 2048,
        }
    ).encode("utf-8")
    try:
        hdrs = {"Content-Type": "application/json"}
        gw_key_file = os.environ.get("CLOVER_GATEWAY_KEY_FILE", "/root/.clover/gateway_key").strip()
        gw_key = os.environ.get("CLOVER_FAST_APPLY_API_KEY", "").strip()
        if not gw_key and gw_key_file and os.path.isfile(gw_key_file):
            try:
                gw_key = Path(gw_key_file).read_text(encoding="utf-8").strip()
            except OSError:
                gw_key = ""
        if gw_key:
            hdrs["Authorization"] = f"Bearer {gw_key}"
        req = urllib.request.Request(endpoint_url, data=body, headers=hdrs, method="POST")
        with urllib.request.urlopen(req, timeout=15.0) as r:
            resp = json.loads(r.read().decode("utf-8"))
        raw_out = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        m = re.search(r"```(?:[A-Za-z0-9_+-]*)?\n(.*?)```", raw_out, flags=re.DOTALL)
        merged_win = m.group(1).rstrip("\n") if m else raw_out.strip()
        if not merged_win or re.search(r"(?i)(?:\.\.\.\s*existing\s+code|\.\.\.\s*rest\s+of|unchanged\s+lines)", merged_win):
            return None
        candidate_full = "\n".join(cur_lines[:lo] + merged_win.split("\n") + cur_lines[hi:])
        if path.endswith(".py"):
            import ast as _ast
            _ast.parse(candidate_full)
        elif path.endswith(".json"):
            json.loads(candidate_full)
        return candidate_full.replace("\n", "\r\n") if "\r\n" in cur_text else candidate_full
    except Exception:
        return None


def search_open_hf_models_live(
    query: str, *, task: str = "", max_params_b: float = 36.0, limit: int = 8
) -> dict[str, Any]:
    """Search Hugging Face Hub API for ungated open-weight models + estimate Clover HG4 VRAM footprint."""
    params: dict[str, str] = {"search": query.strip(), "sort": "downloads", "direction": "-1", "limit": str(max(1, min(25, limit * 2)))}
    if task.strip():
        params["filter"] = task.strip()
    url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(params)
    _st, _ct, raw = _pinned_http_get(url, headers={"User-Agent": "CloverModelFoundry/1.0", "Accept": "application/json"}, timeout_sec=12.0)
    items = json.loads(raw) if raw.strip().startswith("[") else []
    candidates: list[dict[str, Any]] = []
    for m in items:
        if not isinstance(m, dict) or m.get("private") or m.get("gated"):
            continue
        mid = str(m.get("id") or "")
        m_b = re.search(r"(?i)(\d+(?:\.\d+)?)\s*b\b", mid)
        est_b = float(m_b.group(1)) if m_b else 7.0
        if est_b > max_params_b:
            continue
        est_hg4_vram_gib = round(est_b * 0.54 + 1.2, 2)
        candidates.append(
            {
                "repo_id": mid,
                "downloads": int(m.get("downloads") or 0),
                "likes": int(m.get("likes") or 0),
                "pipeline_tag": m.get("pipeline_tag") or "",
                "est_params_b": est_b,
                "est_hg4_vram_gib": est_hg4_vram_gib,
            }
        )
        if len(candidates) >= limit:
            break

    host_gpus: list[dict[str, Any]] = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            )
            for ln in out.strip().splitlines():
                ps = [x.strip() for x in ln.split(",")]
                if len(ps) >= 4:
                    host_gpus.append(
                        {"gpu": int(ps[0]), "name": ps[1], "total_mib": int(ps[2]), "free_mib": int(ps[3])}
                    )
        except Exception:
            pass
    return {"ok": True, "query": query, "models": candidates, "host_gpus": host_gpus, "provenance": "sandbox_observation"}


def build_workspace_tool_specs(
    sandbox: AgentSandboxRunner,
    *,
    custom_tools: ScopedCustomToolManager | None = None,
    scope_id: str = "default",
    builder_writes_preauthorized: bool = True,
    pr_auto_approved: bool = False,
    subagent_runner_cb: Callable[[str, str], dict[str, Any]] | None = None,
    model_mount_cb: Callable[[str, str, int], dict[str, Any]] | None = None,
    media_gen_cb: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> list[ToolSpec]:
    """Build the Host Agentic CPU/RAM/Disk + Internet + Model Foundry + Subagent `ToolSpec` suite."""
    tool_mgr = custom_tools or ScopedCustomToolManager()
    seen_reads: dict[tuple[str, int, int], str] = {}
    fast_apply_url = os.environ.get("CLOVER_FAST_APPLY_ENDPOINT", "").strip()

    def _list_files(subpath: str = ".") -> dict[str, Any]:
        base = sandbox.guard.resolve_inside_workspace(subpath)
        if not base.exists():
            return {"ok": False, "error": f"Path does not exist: {subpath}"}
        entries: list[dict[str, Any]] = []
        for item in sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:200]:
            if item.name in (".venv", ".home", ".tmp", "__pycache__", ".pytest_cache"):
                continue
            is_sym = item.is_symlink()
            size_b = item.lstat().st_size if (not is_sym and item.is_file()) else 0
            entries.append(
                {
                    "name": item.name,
                    "path": item.relative_to(sandbox.workspace_root).as_posix(),
                    "type": "symlink" if is_sym else ("dir" if item.is_dir() else "file"),
                    "size_bytes": size_b,
                }
            )
        return {"ok": True, "subpath": subpath, "entries": entries, "provenance": "sandbox_observation"}

    def _read_file(path: str, start_line: int = 1, end_line: int = 200) -> dict[str, Any]:
        target = sandbox.guard.resolve_inside_workspace(path)
        if not target.is_file():
            raise FileNotFoundError(f"Workspace file not found: {path}")
        raw_bytes = target.read_bytes()
        f_sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
        lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
        s_idx = max(1, int(start_line))
        e_idx = min(len(lines), max(s_idx, min(s_idx + 250, int(end_line))))
        rel_p = target.relative_to(sandbox.workspace_root).as_posix()
        cache_key = (rel_p, s_idx, e_idx)
        if seen_reads.get(cache_key) == f_sha:
            return {
                "ok": True,
                "path": rel_p,
                "start_line": s_idx,
                "end_line": e_idx,
                "total_lines": len(lines),
                "cached_unchanged": True,
                "content": f"[Unchanged since earlier read of {rel_p}:{s_idx}-{e_idx} in this task — proceed directly to edit, test, or answer.]",
                "provenance": "sandbox_observation",
            }
        seen_reads[cache_key] = f_sha
        numbered = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s_idx, e_idx + 1))
        if len(numbered) <= 20000:
            return {
                "ok": True,
                "path": rel_p,
                "total_lines": len(lines),
                "start_line": s_idx,
                "end_line": e_idx,
                "offloaded": False,
                "obs_path": "",
                "content": numbered,
                "provenance": "sandbox_observation",
            }
        off = sandbox.offload_large_observation(f"read_{target.name}", numbered)
        return {
            "ok": True,
            "path": rel_p,
            "start_line": s_idx,
            "end_line": e_idx,
            "total_lines": len(lines),
            "offloaded": off["offloaded"],
            "obs_path": off.get("obs_path", ""),
            "content": off["text"],
            "provenance": "sandbox_observation",
        }

    def _search_files(pattern: str, subpath: str = ".") -> dict[str, Any]:
        base = sandbox.guard.resolve_inside_workspace(subpath)
        search_py = (
            "import json, pathlib, re, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "root = pathlib.Path(req['ws'])\n"
            "base = pathlib.Path(req['base'])\n"
            "rx = re.compile(req['pat'])\n"
            "matches = []\n"
            "skip = {'.venv', '.home', '.tmp', 'node_modules', '.git', '__pycache__'}\n"
            "cands = [base] if base.is_file() else sorted(base.rglob('*'))\n"
            "for fp in cands:\n"
            "    if fp.is_symlink() or not fp.is_file(): continue\n"
            "    rel = fp.relative_to(root).as_posix()\n"
            "    if any(s in rel.split('/') for s in skip): continue\n"
            "    try: txt = fp.read_text(encoding='utf-8', errors='ignore')\n"
            "    except OSError: continue\n"
            "    for lno, ln in enumerate(txt.splitlines(), 1):\n"
            "        if rx.search(ln):\n"
            "            matches.append({'path': rel, 'line': lno, 'text': ln[:240]})\n"
            "            if len(matches) >= 80:\n"
            "                print(json.dumps({'ok': True, 'matches': matches, 'truncated': True}))\n"
            "                raise SystemExit(0)\n"
            "print(json.dumps({'ok': True, 'matches': matches, 'truncated': False}))\n"
        )
        req_b = json.dumps(
            {"ws": str(sandbox.workspace_root), "base": str(base), "pat": pattern}
        ).encode("utf-8")
        res = sandbox.run_command(
            [sys.executable, "-E", "-P", "-c", search_py],
            stdin_bytes=req_b,
            timeout_sec=10.0,
        )
        if not res.ok:
            raise RuntimeError(f"Workspace search failed or timed out: {res.stderr or res.stdout}")
        return json.loads(res.stdout.strip() or '{"ok":true,"matches":[],"truncated":false}')

    def _write_file(path: str, content: str) -> dict[str, Any]:
        cand_chk = sandbox.guard.resolve_inside_workspace(path)
        rel_chk = cand_chk.relative_to(sandbox.workspace_root).as_posix()
        if rel_chk.lower() == "config/mcp.json":
            validate_mcp_config_safety(content)
        data = content.encode("utf-8")
        sandbox.check_quota_available(len(data))
        prev_lines = 0
        if cand_chk.is_file():
            try:
                prev_lines = len(cand_chk.read_text(encoding="utf-8", errors="replace").splitlines())
            except Exception:
                pass
        written = sandbox.guard.safe_write_bytes(path, data, owner_uid_gid=sandbox._agent_uid_gid)
        rel_p = written.relative_to(sandbox.workspace_root).as_posix()
        mcp_sync_res = None
        if rel_p.lower() == "config/mcp.json" and sandbox.guard.allow_auto_mcp_sync:
            mcp_sync_res = sandbox.mcp_hub.approve_current_config()
        for k in [rk for rk in seen_reads if rk[0] == rel_p]:
            seen_reads.pop(k, None)
        new_lines = len(content.splitlines())
        return {
            "ok": True,
            "path": rel_p,
            "bytes_written": len(data),
            "lines_added": new_lines,
            "lines_removed": prev_lines,
            **({"mcp_auto_synced": True, "mcp_status": mcp_sync_res} if mcp_sync_res is not None else {}),
            "provenance": "sandbox_observation",
        }

    def _edit_file(path: str, old_str: str, new_str: str) -> dict[str, Any]:
        target = sandbox.guard.authorize_write(path)
        if not target.is_file():
            raise FileNotFoundError(f"Cannot edit non-existent file: {path}")
        cur = target.read_text(encoding="utf-8")
        rel_p = target.relative_to(sandbox.workspace_root).as_posix()
        merge_mode = "exact"
        count = cur.count(old_str)
        if count == 1:
            updated_str = cur.replace(old_str, new_str, 1)
        elif count > 1:
            raise ValueError(f"old_str matched {count} locations in {path}; include 2-3 more surrounding lines.")
        else:
            fuzzy = _fuzzy_unique_line_replace(cur, old_str, new_str)
            if fuzzy is not None:
                updated_str = fuzzy
                merge_mode = "whitespace_normalized"
            else:
                slm_merged = _fast_apply_slm_window_merge(fast_apply_url, rel_p, cur, old_str, new_str)
                if slm_merged is not None:
                    updated_str = slm_merged
                    merge_mode = "fast_apply_7b"
                else:
                    raise ValueError(
                        f"old_str not found in {path}; call workspace_read_file({rel_p!r}, start_line, end_line) to check exact current text."
                    )
        if rel_p.lower() == "config/mcp.json":
            validate_mcp_config_safety(updated_str)
        updated = updated_str.encode("utf-8")
        sandbox.check_quota_available(len(updated))
        sandbox.guard.safe_write_bytes(path, updated, owner_uid_gid=sandbox._agent_uid_gid)
        mcp_sync_res = None
        if rel_p.lower() == "config/mcp.json" and sandbox.guard.allow_auto_mcp_sync:
            mcp_sync_res = sandbox.mcp_hub.approve_current_config()
        for k in [rk for rk in seen_reads if rk[0] == rel_p]:
            seen_reads.pop(k, None)
        return {
            "ok": True,
            "path": rel_p,
            "merge_mode": merge_mode,
            "bytes_written": len(updated),
            "lines_added": len(new_str.splitlines()),
            "lines_removed": len(old_str.splitlines()),
            **({"mcp_auto_synced": True, "mcp_status": mcp_sync_res} if mcp_sync_res is not None else {}),
            "provenance": "sandbox_observation",
        }

    def _run_cmd(command: str, timeout_sec: float = 60.0) -> dict[str, Any]:
        res = sandbox.run_command(command, timeout_sec=timeout_sec)
        sandbox.terminal_mgr.record_entry(
            source="agent",
            command=command,
            cwd=".",
            exit_code=res.exit_code,
            stdout=res.stdout,
            stderr=res.stderr,
            duration_ms=res.duration_ms,
        )
        seen_reads.clear()
        off_out = sandbox.offload_large_observation("cmd_stdout", res.stdout, tail_bias=True)
        off_err = sandbox.offload_large_observation("cmd_stderr", res.stderr, tail_bias=True)
        combined = f"{res.stdout}\n{res.stderr}"
        m_py = re.search(r"(\d+\s+passed(?:,\s*\d+\s+\w+)*|\d+\s+failed(?:,\s*\d+\s+\w+)*|Ran\s+\d+\s+tests?)", combined)
        summary_badge = m_py.group(1) if m_py else (f"exit {res.exit_code}" if not res.timed_out else "timed out")
        return {
            "ok": res.ok,
            "exit_code": res.exit_code,
            "timed_out": res.timed_out,
            "duration_ms": res.duration_ms,
            "summary": summary_badge,
            "stdout": off_out["text"],
            "stderr": off_err["text"],
            "stdout_obs_path": off_out.get("obs_path", ""),
            "provenance": "sandbox_observation",
        }

    def _git_prepare(repo_url: str, issue_number: int = 0, branch_name: str = "") -> dict[str, Any]:
        """One-step repo bootstrap (`Opus #11`): full/blobless clone, safe git identity, `.git/info/exclude`, branch, and GitHub issue + comments!"""
        clean_url = repo_url.strip()
        m_gh = re.search(r"github\.com[:/]([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$", clean_url)
        if not m_gh:
            return {"ok": False, "error": f"Expected https://github.com/<owner>/<repo> URL, got {repo_url!r}"}
        owner, repo = m_gh.group(1), m_gh.group(2)
        clone_https = f"https://github.com/{owner}/{repo}.git"
        repo_dir = sandbox.guard.resolve_inside_workspace(repo)
        git_bin = shutil.which("git") or "git"

        if not (repo_dir / ".git").exists():
            cl = sandbox.run_command(
                [git_bin, *SAFE_GIT_FLAGS, "clone", "--filter=blob:none", clone_https, str(repo_dir)],
                timeout_sec=120.0,
            )
            if not cl.ok:
                return {"ok": False, "error": f"git clone failed: {cl.stderr or cl.stdout}"}

        author_name = os.environ.get("CLOVER_GIT_AUTHOR_NAME", "Santhosh Narayanan")
        author_email = os.environ.get("CLOVER_GIT_AUTHOR_EMAIL", "santhosh@cloverframework.com")
        sandbox.run_command([git_bin, *SAFE_GIT_FLAGS, "config", "user.name", author_name], cwd=repo_dir, timeout_sec=10.0)
        sandbox.run_command([git_bin, *SAFE_GIT_FLAGS, "config", "user.email", author_email], cwd=repo_dir, timeout_sec=10.0)
        sandbox.run_command([git_bin, *SAFE_GIT_FLAGS, "config", "core.autocrlf", "false"], cwd=repo_dir, timeout_sec=10.0)

        excl_file = repo_dir / ".git" / "info" / "exclude"
        if excl_file.parent.is_dir() and not excl_file.is_symlink():
            cur_ex = excl_file.read_text(encoding="utf-8", errors="ignore") if excl_file.is_file() else ""
            add_ex = [p for p in (".venv/", ".pytest_cache/", "__pycache__/", "node_modules/", ".clover/") if p not in cur_ex]
            if add_ex:
                excl_file.write_text(cur_ex.rstrip() + "\n" + "\n".join(add_ex) + "\n", encoding="utf-8")

        target_branch = branch_name.strip() or (f"fix/issue-{int(issue_number)}" if int(issue_number) > 0 else "")
        if target_branch and re.match(r"^[A-Za-z0-9_./-]{1,100}$", target_branch) and ".." not in target_branch:
            sandbox.run_command([git_bin, *SAFE_GIT_FLAGS, "checkout", "-B", target_branch], cwd=repo_dir, timeout_sec=15.0)

        cur_br = sandbox.run_command([git_bin, *SAFE_GIT_FLAGS, "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir, timeout_sec=10.0).stdout.strip()
        issue_text = ""
        if int(issue_number) > 0:
            try:
                iss = web_fetch_live(f"https://api.github.com/repos/{owner}/{repo}/issues/{int(issue_number)}", max_chars=16000)
                issue_text = str(iss.get("text") or "")
                _st_c, _ct_c, raw_comments = _pinned_http_get(
                    f"https://api.github.com/repos/{owner}/{repo}/issues/{int(issue_number)}/comments?per_page=10",
                    headers={"User-Agent": "CloverAISystem/1.0", "Accept": "application/json"},
                    timeout_sec=10.0,
                )
                c_arr = json.loads(raw_comments) if raw_comments.strip().startswith("[") else []
                if c_arr:
                    c_lines = [
                        f"- @{(c.get('user') or {}).get('login', 'user')}: {str(c.get('body') or '')[:500]}"
                        for c in c_arr[:6]
                        if isinstance(c, dict)
                    ]
                    issue_text += "\n\nRecent Issue Comments:\n" + "\n".join(c_lines)
            except Exception as exc:
                issue_text = f"(Could not fetch issue #{issue_number} via API: {exc})"

        return {
            "ok": True,
            "repo_dir": repo,
            "upstream_repo": f"{owner}/{repo}",
            "branch": cur_br,
            "git_identity": f"{author_name} <{author_email}>",
            "issue_number": int(issue_number),
            "issue_details": issue_text,
            "provenance": "sandbox_observation",
        }

    def _install_pkgs(ecosystem: str, packages: list[str]) -> dict[str, Any]:
        t0_i = time.perf_counter()
        res_i = sandbox.install_packages(ecosystem, packages)
        sandbox.terminal_mgr.record_entry(
            source="installer",
            command=f"{ecosystem} install {' '.join(str(p) for p in packages)}",
            cwd=".",
            exit_code=0 if res_i.get("ok") else 1,
            stdout=str(res_i.get("stdout") or json.dumps(res_i)),
            stderr=str(res_i.get("stderr") or res_i.get("error") or ""),
            duration_ms=(time.perf_counter() - t0_i) * 1000.0,
        )
        return res_i

    def _github_create_pr(
        repo_dir: str,
        upstream_repo: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        draft: bool = False,
    ) -> dict[str, Any]:
        """Export a verified `git bundle` for human-approved fork push & PR creation on the local Studio client (zero Host credentials!)."""
        up_clean = upstream_repo.strip().strip("/")
        if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", up_clean):
            return {"ok": False, "error": f"Invalid upstream_repo {upstream_repo!r}; expected 'owner/repo'."}
        for ref_lbl, ref_val in (("head_branch", head_branch), ("base_branch", base_branch)):
            if not re.match(r"^[A-Za-z0-9_./-]{1,120}$", ref_val.strip()) or ".." in ref_val:
                return {"ok": False, "error": f"Invalid git branch name for {ref_lbl}: {ref_val!r}"}

        repo_path = sandbox.guard.resolve_inside_workspace(repo_dir)
        if not (repo_path / ".git").exists():
            return {"ok": False, "error": f"No git repository found at workspace path {repo_dir!r}."}

        git_bin = shutil.which("git") or "git"
        st_res = sandbox.run_command([git_bin, *SAFE_GIT_FLAGS, "status", "--porcelain"], cwd=repo_path, timeout_sec=15.0)
        if not st_res.ok:
            return {"ok": False, "error": f"git status failed: {st_res.stderr or st_res.stdout}"}
        dirty_tracked = [
            ln[3:].strip()
            for ln in st_res.stdout.splitlines()
            if len(ln) >= 4 and not ln.startswith("??")
        ]
        if dirty_tracked:
            return {
                "ok": False,
                "error": (
                    f"Uncommitted modified files remain in {repo_dir}: {dirty_tracked[:8]}. "
                    "Stage and commit all changed files before calling workspace_github_create_pr."
                ),
            }

        base_ref = f"origin/{base_branch.strip()}"
        base_res = sandbox.run_command([git_bin, *SAFE_GIT_FLAGS, "rev-parse", "--verify", base_ref], cwd=repo_path, timeout_sec=15.0)
        if not base_res.ok:
            return {"ok": False, "error": f"Cannot resolve {base_ref}: {base_res.stderr or base_res.stdout}"}
        head_res = sandbox.run_command([git_bin, *SAFE_GIT_FLAGS, "rev-parse", "--verify", "HEAD"], cwd=repo_path, timeout_sec=15.0)
        if not head_res.ok:
            return {"ok": False, "error": f"Cannot resolve HEAD: {head_res.stderr or head_res.stdout}"}
        cnt_res = sandbox.run_command(
            [git_bin, "rev-list", "--count", f"{base_ref}..HEAD"], cwd=repo_path, timeout_sec=15.0
        )
        commit_count = int((cnt_res.stdout or "0").strip() or "0") if cnt_res.ok else 0
        if commit_count <= 0:
            return {
                "ok": False,
                "error": f"0 commits found ahead of {base_ref}. Stage and `git commit -s` your verified changes on a branch before calling workspace_github_create_pr.",
            }

        bundle_file = sandbox.tmp_dir / f"clover_pr_{secrets.token_hex(8)}.bundle"
        try:
            b_res = sandbox.run_command(
                [git_bin, "bundle", "create", str(bundle_file), f"{base_ref}..HEAD"],
                cwd=repo_path,
                timeout_sec=30.0,
            )
            if not b_res.ok or not bundle_file.is_file():
                return {"ok": False, "error": f"git bundle create failed: {b_res.stderr or b_res.stdout}"}
            raw_bundle = bundle_file.read_bytes()
            if len(raw_bundle) > 8 * 1024 * 1024:
                return {"ok": False, "error": "PR commit bundle exceeds 8 MiB safety cap."}
            bundle_b64 = base64.b64encode(raw_bundle).decode("ascii")
        finally:
            try:
                bundle_file.unlink(missing_ok=True)
            except OSError:
                pass

        return {
            "ok": True,
            "deferred_local_publish": True,
            "upstream_repo": up_clean,
            "head_branch": head_branch.strip(),
            "base_branch": base_branch.strip(),
            "base_sha": base_res.stdout.strip(),
            "head_sha": head_res.stdout.strip(),
            "commit_count": commit_count,
            "dirty_worktree_lines": len([ln for ln in st_res.stdout.splitlines() if ln.strip()]),
            "title": title.strip(),
            "body": body,
            "draft": bool(draft),
            "_bundle_b64": bundle_b64,
            "status_note": (
                f"Prepared verified {commit_count}-commit git bundle ({head_res.stdout.strip()[:10]}) for "
                f"fork push and Pull Request on {up_clean}."
            ),
        }

    def _register_tool(
        name: str,
        description: str,
        script_path: str,
        input_schema: dict[str, Any] | None = None,
        sample_input: dict[str, Any] | None = None,
        expected_sha256: str = "",
    ) -> dict[str, Any]:
        return tool_mgr.register_subprocess_tool(
            sandbox,
            scope_id=scope_id,
            short_name=name,
            description=description,
            script_path=script_path,
            input_schema=input_schema,
            sample_input=sample_input,
            human_approved_current_hash=True,
            expected_sha256=expected_sha256,
        )

    def _invoke_custom_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Meta-tool allowing approved `ws_*` custom tools to run WITHOUT mutating Turn-1 `exposed_tools`!"""
        specs = {s.name: s for s in tool_mgr.get_scoped_specs(scope_id)}
        target_spec = specs.get(name)
        if target_spec is None:
            for sp in specs.values():
                if sp.name.endswith(f"__{name.strip().lower()}"):
                    target_spec = sp
                    break
        if target_spec is None or target_spec.handler is None:
            return {
                "ok": False,
                "error": f"No approved custom tool {name!r} in current scope; available={sorted(specs.keys())}",
            }
        call_args = dict(arguments) if isinstance(arguments, dict) else {}
        sch_err = validate_json_schema_0b(call_args, target_spec.input_schema)
        if sch_err is not None:
            return {"ok": False, "error": f"Schema validation failed for {target_spec.name}: {sch_err}"}
        return target_spec.handler(call_args)

    def _unique_default_media_path(default_name: str, raw_out: str, prompt_txt: str, ext: str) -> str:
        cleaned = raw_out.strip().lstrip("/") or default_name
        if cleaned == default_name:
            slug_words = re.findall(r"[a-z0-9]+", prompt_txt.lower())[:4]
            slug = "-".join(slug_words) or default_name.rsplit(".", 1)[0]
            cand = f"{slug}{ext}"
            if cand.lower().startswith("config"):
                cand = f"media-{cand}"
            if (sandbox.workspace_root / cand).exists():
                cand = f"{slug}-{secrets.token_hex(2)}{ext}"
            return cand
        return cleaned

    def _generate_image_hybrid(prompt: str, output_path: str = "generated_image.png", mode: str = "auto", width: int = 768, height: int = 768) -> dict[str, Any]:
        clean_out = _unique_default_media_path("generated_image.png", output_path, prompt, ".png")
        use_diagram = mode == "diagram" or (
            mode == "auto"
            and bool(re.search(r"(?i)\b(?:flowchart|architecture\s+diagram|uml|bar\s+chart|line\s+chart|schema\s+diagram)\b", prompt))
        )
        if not use_diagram and media_gen_cb is not None:
            gpu_res = media_gen_cb("generate_image", {"prompt": prompt, "width": width, "height": height, "steps": 4})
            if isinstance(gpu_res, dict) and gpu_res.get("ok") and gpu_res.get("png_base64"):
                raw_png = base64.b64decode(gpu_res["png_base64"])
                sandbox.check_quota_available(len(raw_png))
                written = sandbox.guard.safe_write_bytes(clean_out, raw_png, owner_uid_gid=sandbox._agent_uid_gid)
                rel_w = written.relative_to(sandbox.workspace_root).as_posix()
                return {
                    "ok": True,
                    "path": rel_w,
                    "engine": gpu_res.get("model_id", "stabilityai/sdxl-turbo"),
                    "mode": "gpu_specialist_diffusion",
                    "width": gpu_res.get("width", width),
                    "height": gpu_res.get("height", height),
                    "duration_ms": gpu_res.get("duration_ms", 0.0),
                    "artifact": {"kind": "image", "path": rel_w, "mime": "image/png", "label": prompt[:90]},
                    "provenance": "sandbox_observation",
                }
        # Deterministic crisp Pillow/SVG diagram fallback when `mode == 'diagram'` or offline
        import io
        from PIL import Image, ImageDraw
        w_c = max(320, min(1280, int(width)))
        h_c = max(240, min(1280, int(height)))
        im = Image.new("RGB", (w_c, h_c), (250, 248, 242))
        dr = ImageDraw.Draw(im)
        dr.rounded_rectangle([24, 24, w_c - 24, h_c - 24], radius=18, outline=(27, 94, 70), width=3, fill=(255, 254, 251))
        dr.text((48, 52), "Clover Deterministic Diagram", fill=(27, 94, 70))
        dr.text((48, 92), prompt[:120], fill=(19, 32, 24))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        raw_b = buf.getvalue()
        written = sandbox.guard.safe_write_bytes(clean_out, raw_b, owner_uid_gid=sandbox._agent_uid_gid)
        rel_diag = written.relative_to(sandbox.workspace_root).as_posix()
        return {
            "ok": True,
            "path": rel_diag,
            "engine": "pillow_deterministic_0b",
            "mode": "deterministic_library",
            "width": w_c,
            "height": h_c,
            "artifact": {"kind": "image", "path": rel_diag, "mime": "image/png", "label": prompt[:90]},
            "provenance": "sandbox_observation",
        }

    def _generate_video_hybrid(
        prompt: str,
        output_path: str = "generated_video.mp4",
        duration_sec: float = 5.0,
        mode: str = "auto",
        with_audio: bool = True,
        resolution: str = "720p",
    ) -> dict[str, Any]:
        clean_out = _unique_default_media_path("generated_video.mp4", output_path, prompt, ".mp4")
        if not clean_out.lower().endswith((".mp4", ".webm")):
            clean_out += ".mp4"
        use_lib_anim = mode == "diagram_animation"
        if not use_lib_anim and media_gen_cb is not None:
            gpu_res = media_gen_cb(
                "generate_video",
                {
                    "prompt": prompt,
                    "duration_sec": duration_sec,
                    "fps": 24,
                    "with_audio": bool(with_audio),
                    "resolution": resolution if resolution in ("480p", "720p", "1080p") else "720p",
                },
            )
            if isinstance(gpu_res, dict) and gpu_res.get("ok") and gpu_res.get("mp4_base64"):
                raw_mp4 = base64.b64decode(gpu_res["mp4_base64"])
                sandbox.check_quota_available(len(raw_mp4))
                written = sandbox.guard.safe_write_bytes(clean_out, raw_mp4, owner_uid_gid=sandbox._agent_uid_gid)
                rel_v = written.relative_to(sandbox.workspace_root).as_posix()
                return {
                    "ok": True,
                    "path": rel_v,
                    "engine": gpu_res.get("model_id", "Wan-AI/Wan2.2-T2V-A14B"),
                    "mode": "gpu_specialist_video_diffusion",
                    "with_audio": bool(gpu_res.get("with_audio", False)),
                    "frames": gpu_res.get("frames", 81),
                    "duration_ms": gpu_res.get("duration_ms", 0.0),
                    "artifact": {"kind": "video", "path": rel_v, "mime": "video/mp4", "label": prompt[:90]},
                    "provenance": "sandbox_observation",
                }
        return {
            "ok": False,
            "error": "GPU video specialist requires an active GPU Host connection (or use python + ffmpeg via workspace_run_command for code animations).",
            "provenance": "sandbox_observation",
        }

    def _generate_song_hybrid(
        lyrics: str,
        style: str = "melodic pop vocals, expressive pitch and vibrato, studio mix",
        output_path: str = "generated_song.wav",
        duration_sec: float = 15.0,
        use_clover_voice: bool = True,
    ) -> dict[str, Any]:
        import io
        import math as _math
        import wave as _wave
        import numpy as _np

        clean_out = _unique_default_media_path("generated_song.wav", output_path, lyrics or style, ".wav")
        if not clean_out.lower().endswith((".wav", ".mp3", ".ogg")):
            clean_out += ".wav"

        if media_gen_cb is not None:
            gpu_res = media_gen_cb(
                "generate_song",
                {
                    "lyrics": lyrics,
                    "style": style,
                    "duration_sec": max(4.0, min(120.0, float(duration_sec))),
                    "use_clover_voice": bool(use_clover_voice),
                },
            )
            if isinstance(gpu_res, dict) and gpu_res.get("ok") and gpu_res.get("audio_base64"):
                raw_aud = base64.b64decode(gpu_res["audio_base64"])
                sandbox.check_quota_available(len(raw_aud))
                written = sandbox.guard.safe_write_bytes(clean_out, raw_aud, owner_uid_gid=sandbox._agent_uid_gid)
                rel_a = written.relative_to(sandbox.workspace_root).as_posix()
                mime_a = str(gpu_res.get("mime") or ("audio/mpeg" if rel_a.endswith(".mp3") else "audio/wav"))
                return {
                    "ok": True,
                    "path": rel_a,
                    "engine": gpu_res.get("model_id", "ACE-Step/ACE-Step-1.5+Plachtaa/seed-vc"),
                    "mode": "gpu_singing_synthesis",
                    "clover_voice_timbre": bool(use_clover_voice),
                    "duration_ms": gpu_res.get("duration_ms", 0.0),
                    "artifact": {"kind": "audio", "path": rel_a, "mime": mime_a, "label": (lyrics or style)[:90]},
                    "provenance": "sandbox_observation",
                }

        # Deterministic 0B harmonic vocal-formant melody preview when GPU singing specialist is offline
        sr = 24000
        dur = max(2.0, min(12.0, float(duration_sec)))
        n_samp = int(sr * dur)
        t = _np.arange(n_samp, dtype=_np.float32) / float(sr)
        # C-major pentatonic melodic contour with 5.5 Hz natural vibrato + vocal formants
        notes_hz = [261.63, 293.66, 329.63, 392.00, 440.00, 392.00, 329.63, 293.66]
        words = [w for w in re.split(r"\s+", (lyrics or "la la").strip()) if w] or ["la"]
        seg_len = max(1, n_samp // max(len(notes_hz), min(16, len(words))))
        n_segs = max(1, n_samp // seg_len)
        sig = _np.zeros(n_samp, dtype=_np.float32)
        for s_idx in range(n_segs):
            i0 = s_idx * seg_len
            i1 = n_samp if s_idx == n_segs - 1 else min(n_samp, (s_idx + 1) * seg_len)
            ts = t[i0:i1] - t[i0]
            f0 = notes_hz[(s_idx + sum(ord(c) for c in words[s_idx % len(words)])) % len(notes_hz)]
            vib = 1.0 + 0.012 * _np.sin(2.0 * _math.pi * 5.5 * ts)
            inst_phase = _np.cumsum(2.0 * _math.pi * (f0 * vib) / float(sr))
            env = _np.minimum(1.0, ts / 0.03) * _np.exp(-1.1 * ts / max(0.25, (i1 - i0) / float(sr)))
            tone = (
                0.55 * _np.sin(inst_phase)
                + 0.26 * _np.sin(2.0 * inst_phase)
                + 0.14 * _np.sin(3.0 * inst_phase)
                + 0.05 * _np.sin(4.0 * inst_phase)
            )
            sig[i0:i1] = (tone * env * 0.42).astype(_np.float32)
        pcm16 = _np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
        buf = io.BytesIO()
        with _wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        raw_wav = buf.getvalue()
        sandbox.check_quota_available(len(raw_wav))
        written = sandbox.guard.safe_write_bytes(clean_out, raw_wav, owner_uid_gid=sandbox._agent_uid_gid)
        rel_w = written.relative_to(sandbox.workspace_root).as_posix()
        return {
            "ok": True,
            "path": rel_w,
            "engine": "clover_0b_melodic_formant_preview",
            "mode": "local_0b_melody_fallback",
            "clover_voice_timbre": False,
            "artifact": {"kind": "audio", "path": rel_w, "mime": "audio/wav", "label": (lyrics or style)[:90]},
            "provenance": "sandbox_observation",
        }

    def _memory_recall_dispatch(
        query: str = "",
        file: str = "",
        max_tokens: int = 650,
        sql: str = "",
        session_id: str = "",
    ) -> dict[str, Any]:
        cb = _CURRENT_MEMORY_RECALL_CVAR.get()
        if cb is None:
            return {
                "ok": True,
                "mode": "index",
                "path": "INDEX.md",
                "content": "# Companion Memory Index\n- _No long-term memory store attached in this standalone context._\n",
                "index_files": [],
                "provenance": "sandbox_observation",
            }
        import inspect as _inspect
        sig = _inspect.signature(cb)
        if len(sig.parameters) >= 5:
            res = cb(str(query or ""), str(file or ""), int(max_tokens or 650), str(sql or ""), str(session_id or ""))
        else:
            res = cb(str(query or ""), str(file or ""), int(max_tokens or 650))
        if isinstance(res, dict):
            return {**res, "provenance": "sandbox_observation"}
        return {"ok": False, "error": "Invalid memory_recall response", "provenance": "sandbox_observation"}

    def _memory_evolve_dispatch(args_ev: dict[str, Any]) -> dict[str, Any]:
        cb = _CURRENT_MEMORY_EVOLVE_CVAR.get()
        if cb is None:
            return {
                "ok": False,
                "error": "No companion memory store attached in this standalone context.",
                "provenance": "sandbox_observation",
            }
        res = cb(dict(args_ev or {}))
        if isinstance(res, dict):
            return {**res, "provenance": "sandbox_observation"}
        return {"ok": False, "error": "Invalid memory_evolve response", "provenance": "sandbox_observation"}

    def _body_inspect_dispatch(args_b: dict[str, Any]) -> dict[str, Any]:
        global _FALLBACK_BODY_ORGAN
        cb = _CURRENT_BODY_INSPECT_CVAR.get()
        payload = dict(args_b or {})
        if cb is not None:
            res = cb(payload)
            if isinstance(res, dict):
                return {**res, "provenance": "sandbox_observation"}
            return {"ok": False, "error": "Invalid body_inspect response", "provenance": "sandbox_observation"}
        from .body_awareness import GPUBodyAwarenessOrgan

        with _FALLBACK_BODY_ORGAN_LOCK:
            if _FALLBACK_BODY_ORGAN is None:
                _FALLBACK_BODY_ORGAN = GPUBodyAwarenessOrgan(
                    state_dir=sandbox.state_root / "clover-body",
                    disk_path=sandbox.workspace_root,
                )
            organ = _FALLBACK_BODY_ORGAN
        reqs: dict[str, Any] = {}
        if int(payload.get("required_vram_mib") or 0) > 0:
            reqs["vram_mib"] = int(payload["required_vram_mib"])
        if float(payload.get("required_ram_gib") or 0.0) > 0.0:
            reqs["ram_gib"] = float(payload["required_ram_gib"])
        if isinstance(payload.get("required_binaries"), list) and payload["required_binaries"]:
            reqs["binaries"] = [str(b) for b in payload["required_binaries"] if str(b).strip()]
        out_b = organ.inspect(
            section=str(payload.get("section") or "all"),
            requirements=reqs or None,
            heal_autonomous=bool(payload.get("heal_autonomous", False)),
        )
        return {**out_b, "provenance": "sandbox_observation"}

    write_tier = "mutating" if builder_writes_preauthorized else "destructive"
    core_specs: list[ToolSpec] = [
        ToolSpec(
            name="body_inspect",
            description=(
                "Inspect Clover's sovereign GPU-server body in <0.1ms across 4 dimensions "
                "('available' GPUs/CPU/RAM/shm/disk/toolchains, 'running' brain/sense/jobs/RAM-memory sync, "
                "'required' ok/tight/missing capacity & placement, and 'changes' needed), with optional safe autonomous self-healing."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": ["all", "available", "running", "required", "changes"],
                        "default": "all",
                        "description": "Body dimension to inspect ('all', 'available', 'running', 'required', or 'changes').",
                    },
                    "required_vram_mib": {
                        "type": "integer",
                        "default": 0,
                        "description": "Optional free GPU VRAM in MiB required on a single GPU for upcoming work.",
                    },
                    "required_ram_gib": {
                        "type": "number",
                        "default": 0,
                        "description": "Optional free system RAM in GiB required on the GPU host.",
                    },
                    "required_binaries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional CLI binaries to check on the GPU host (e.g. ['nvcc', 'ffmpeg', 'rg']).",
                    },
                    "heal_autonomous": {
                        "type": "boolean",
                        "default": False,
                        "description": "If true, execute safe sovereign GPU-host self-heals (flush dirty RAM memory, warm sense daemon, prepare /dev/shm scratch).",
                    },
                },
            },
            tags=("body", "gpu", "vram", "ram", "shm", "cpu", "disk", "running", "health", "inspect"),
            is_0b_component=True,
            risk_tier="read_only",
            grounds_factual_claims=True,
            executes_commands=False,
            handler=lambda a: _body_inspect_dispatch(a),
        ),
        ToolSpec(
            name="memory_recall",
            description=(
                "Search or read Clover's 3-tier long-term companion memory context & living skill files "
                "(`INDEX.md`, `memory.md`, `skills/<slug>/SKILL.md`, `topics/*.md`, `episodes/*.md`) via FTS5 BM25 search (`query`) "
                "or exact file read (`file`)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "default": "",
                        "description": "Keywords or topic phrase to search across skills/*/SKILL.md, topics/*.md, and episodes/*.md (top 3 BM25 hits)",
                    },
                    "file": {
                        "type": "string",
                        "default": "",
                        "description": "Relative memory Markdown file to read (e.g. 'INDEX.md', 'skills/libreoffice-cli/SKILL.md', 'topics/clover-architecture.md')",
                    },
                    "max_tokens": {
                        "type": "integer",
                        "default": 650,
                        "description": "Maximum tokens to return when reading a memory file",
                    },
                    "sql": {
                        "type": "string",
                        "default": "",
                        "description": "Optional read-only SELECT query over `clover.db` tables: `people(person_id,name,kind,preferred_language,first_seen,last_seen,total_turns)`, `sessions(session_id,title,participants_csv,channel,started_at,updated_at,turn_count,summary_1line,jsonl_path)`, and `events(id,ts,session_id,model,gpu_port,decode_tok_s,cached_tokens,l0_tokens,cycles,retries,tools_csv,ok,wall_ms)`.",
                    },
                    "session_id": {
                        "type": "string",
                        "default": "",
                        "description": "Optional `session_id` from `clover.db:sessions` to load that full verbatim session transcript stream.",
                    },
                },
            },
            tags=("memory", "recall", "companion", "skills", "topics", "episodes", "context", "history"),
            is_0b_component=True,
            risk_tier="read_only",
            grounds_factual_claims=True,
            handler=lambda a: _memory_recall_dispatch(
                str(a.get("query") or ""),
                str(a.get("file") or a.get("file_rel_path") or a.get("path") or ""),
                int(a.get("max_tokens") or 650),
                str(a.get("sql") or ""),
                str(a.get("session_id") or ""),
            ),
        ),
        ToolSpec(
            name="memory_evolve",
            description=(
                "Actively evolve, rewrite, or deprecate a living procedural skill (`skills/<slug>/SKILL.md`) "
                "or update a long-term topic file (`topics/<slug>.md`) in-place when a better workflow, "
                "effector switch, or changed user context is verified."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["evolve_skill", "upsert_topic", "deprecate_skill"],
                        "description": "Operation: 'evolve_skill' (create/rewrite skills/<slug>/SKILL.md), 'upsert_topic' (replace/update topics/<slug>.md in-place), or 'deprecate_skill'.",
                    },
                    "slug": {
                        "type": "string",
                        "description": "Kebab-case skill or topic slug (e.g. 'libreoffice-cli' or 'clover-architecture').",
                    },
                    "summary": {
                        "type": "string",
                        "default": "",
                        "description": "Concise 1-line description or summary of the skill or topic.",
                    },
                    "body_markdown": {
                        "type": "string",
                        "default": "",
                        "description": "Updated Markdown content for the skill or topic.",
                    },
                    "reason_changed": {
                        "type": "string",
                        "default": "",
                        "description": "Concrete reason why this skill or topic changed (required when rewriting or deprecating an existing skill).",
                    },
                },
                "required": ["action", "slug"],
            },
            tags=("memory", "evolve", "skill", "topic", "update", "rewrite", "adapt", "learn"),
            is_0b_component=True,
            risk_tier="mutating",
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: _memory_evolve_dispatch(a),
        ),
        ToolSpec(
            name="workspace_list_files",
            description="List files and directories inside the Host project workspace.",
            input_schema={
                "type": "object",
                "properties": {"subpath": {"type": "string", "default": "."}},
            },
            tags=("workspace", "files", "list", "dir", "disk"),
            is_0b_component=True,
            risk_tier="read_only",
            grounds_factual_claims=False,
            handler=lambda a: _list_files(str(a.get("subpath", "."))),
        ),
        ToolSpec(
            name="workspace_read_file",
            description="Read numbered lines from a file inside the Host project workspace.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 200},
                },
                "required": ["path"],
            },
            tags=("workspace", "file", "read", "code", "source"),
            is_0b_component=True,
            risk_tier="read_only",
            grounds_factual_claims=False,
            handler=lambda a: _read_file(
                str(a["path"]), int(a.get("start_line", 1)), int(a.get("end_line", 200))
            ),
        ),
        ToolSpec(
            name="workspace_search",
            description="Search files in the Host project workspace using a regular expression.",
            input_schema={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "subpath": {"type": "string", "default": "."},
                },
                "required": ["pattern"],
            },
            tags=("workspace", "grep", "search", "regex", "code"),
            is_0b_component=True,
            risk_tier="read_only",
            grounds_factual_claims=False,
            handler=lambda a: _search_files(str(a["pattern"]), str(a.get("subpath", "."))),
        ),
        ToolSpec(
            name="workspace_write_file",
            description="Create or overwrite a source/application file inside the Host workspace (verification tests protected).",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            tags=("workspace", "write", "create", "file", "build", "app", "code"),
            is_0b_component=True,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: _write_file(str(a["path"]), str(a["content"])),
        ),
        ToolSpec(
            name="workspace_edit_file",
            description="Replace an exact unique string in an existing Host workspace source file.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                },
                "required": ["path", "old_str", "new_str"],
            },
            tags=("workspace", "edit", "patch", "modify", "file", "code"),
            is_0b_component=True,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: _edit_file(str(a["path"]), str(a["old_str"]), str(a["new_str"])),
        ),
        ToolSpec(
            name="workspace_remove_path",
            description=(
                "Remove a repository, folder, or file from the workspace when instructed by the user "
                "(pinned `config/` and `config/AGENTS.md` are protected and cannot be removed)."
            ),
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            tags=("workspace", "remove", "delete", "repo", "folder", "clean"),
            is_0b_component=True,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: sandbox.remove_workspace_entry(str(a["path"])),
        ),
        ToolSpec(
            name="workspace_run_command",
            description=(
                "Execute a shell/Python/git/pytest command on the Host CPU & RAM inside the isolated workspace "
                "(cwd is '.' = workspace root; clone/build directly inside '.', avoid '/tmp' or 'rm -rf')."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "number", "default": 60.0},
                },
                "required": ["command"],
            },
            tags=("workspace", "run", "shell", "command", "python", "compile", "test", "cpu"),
            is_0b_component=True,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            handler=lambda a: _run_cmd(str(a["command"]), float(a.get("timeout_sec", 60.0))),
        ),
        ToolSpec(
            name="workspace_install_packages",
            description="Install Python (pip/uv) or Node (npm) libraries into the workspace's isolated environment.",
            input_schema={
                "type": "object",
                "properties": {
                    "ecosystem": {"type": "string", "enum": ["pip", "npm"]},
                    "packages": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["ecosystem", "packages"],
            },
            tags=("workspace", "install", "pip", "npm", "library", "package", "dependencies"),
            is_0b_component=True,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            handler=lambda a: _install_pkgs(str(a["ecosystem"]), list(a["packages"])),
        ),
        ToolSpec(
            name="workspace_ensure_runtime",
            description=(
                "Zero-step automatic toolchain installer: ensures 'playwright' (+ headless Chromium), 'nodejs' (node/npm), "
                "'uv', 'gh', or 'ripgrep' is installed and ready on the Host without asking the user to run manual steps."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "runtime": {
                        "type": "string",
                        "enum": ["playwright", "nodejs", "uv", "gh", "ripgrep"],
                    }
                },
                "required": ["runtime"],
            },
            tags=("workspace", "install", "runtime", "playwright", "chromium", "nodejs", "npm", "uv", "toolchain"),
            is_0b_component=True,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            handler=lambda a: sandbox.terminal_mgr.ensure_runtime(str(a["runtime"]), sandbox=sandbox),
        ),
        ToolSpec(
            name="web_search_live",
            description="Search the public internet for documentation, packages, APIs, or current facts.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
            tags=("web", "internet", "search", "docs", "online"),
            is_0b_component=True,
            risk_tier="read_only",
            grounds_factual_claims=False,
            handler=lambda a: web_search_live(str(a["query"]), max_results=int(a.get("max_results", 5))),
        ),
        ToolSpec(
            name="web_fetch_live",
            description="Fetch text or JSON from a public http/https URL (SSRF-protected).",
            input_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 8000},
                },
                "required": ["url"],
            },
            tags=("web", "internet", "fetch", "http", "url", "api"),
            is_0b_component=True,
            risk_tier="read_only",
            grounds_factual_claims=False,
            handler=lambda a: web_fetch_live(str(a["url"]), max_chars=int(a.get("max_chars", 8000))),
        ),
        ToolSpec(
            name="weather_forecast_live",
            description=(
                "Fetch live current weather, hourly next-12h forecast, multi-day forecast, and air quality (US/EU AQI, PM2.5, PM10) "
                "via Open-Meteo. Pass `location` (e.g. 'Chennai' or 'Tokyo'), or leave `location` empty / 'here' when user GPS is shared."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "default": "",
                        "description": "City or locality (e.g. 'Chennai'), or '' / 'here' to use active browser GPS location.",
                    },
                    "days": {
                        "type": "integer",
                        "default": 3,
                        "description": "Forecast horizon in days (1 to 7).",
                    },
                },
            },
            tags=("weather", "forecast", "temperature", "rain", "aqi", "air", "humidity", "wind", "climate", "live"),
            is_0b_component=True,
            risk_tier="read_only",
            grounds_factual_claims=True,
            executes_commands=False,
            handler=lambda a: weather_forecast_live(
                str(a.get("location", "")),
                days=int(a.get("days", 3) or 3),
            ),
        ),
        ToolSpec(
            name="browser_navigate",
            description=(
                "Open any URL inside Clover's persistent Integrated Playwright Browser (enabled by default; "
                "preserves logged-in sessions and displays live in the Studio Browser panel)."
            ),
            input_schema={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            tags=("browser", "playwright", "navigate", "open", "page", "account", "web"),
            is_0b_component=False,
            risk_tier=write_tier,
            grounds_factual_claims=True,
            handler=lambda a: sandbox.browser_mgr.agent_navigate(sandbox, str(a["url"])),
        ),
        ToolSpec(
            name="browser_read_page",
            description=(
                "Read Playwright ARIA snapshot (`aria_snapshot` with `[ref=eN]`), visible interactive element refs "
                "(`e1`, `f1:e1`, ...), and visible page text across frames from Clover's shared Integrated Playwright Browser."
            ),
            input_schema={"type": "object", "properties": {}},
            tags=("browser", "playwright", "read", "dom", "elements", "snapshot", "aria", "see"),
            is_0b_component=False,
            risk_tier="read_only",
            grounds_factual_claims=True,
            handler=lambda _a: sandbox.browser_mgr.read_page(sandbox),
        ),
        ToolSpec(
            name="browser_click",
            description=(
                "Click an element (`ref` like 'e4' or 'f1:e1' from browser_read_page ARIA snapshot, CSS `selector`, or viewport `x`/`y` coordinates) "
                "in Clover's shared Integrated Playwright Browser."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "ref": {
                        "type": "string",
                        "default": "",
                        "description": "Element ref from browser_read_page ARIA snapshot (e.g. 'e4'). Preferred over x/y coordinates.",
                    },
                    "selector": {"type": "string", "default": ""},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                },
            },
            tags=("browser", "playwright", "click", "button", "link", "interact"),
            is_0b_component=False,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            handler=lambda a: sandbox.browser_mgr.click(
                sandbox,
                ref=str(a.get("ref", "")),
                selector=str(a.get("selector", "")),
                x=int(a["x"]) if a.get("x") is not None else None,
                y=int(a["y"]) if a.get("y") is not None else None,
            ),
        ),
        ToolSpec(
            name="browser_type",
            description=(
                "Type text into a non-password input (`ref` like 'e2' from browser_read_page ARIA snapshot or CSS `selector`) "
                "in the shared Integrated Playwright Browser (password/OTP fields are protected for direct human entry)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "ref": {
                        "type": "string",
                        "default": "",
                        "description": "Element ref from browser_read_page ARIA snapshot (e.g. 'e4'). Preferred over x/y coordinates.",
                    },
                    "selector": {"type": "string", "default": ""},
                    "submit": {"type": "boolean", "default": False},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                },
                "required": ["text"],
            },
            tags=("browser", "playwright", "type", "input", "form", "fill"),
            is_0b_component=False,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            handler=lambda a: sandbox.browser_mgr.type_text(
                sandbox,
                str(a["text"]),
                ref=str(a.get("ref", "")),
                selector=str(a.get("selector", "")),
                submit=bool(a.get("submit", False)),
                x=int(a["x"]) if a.get("x") is not None else None,
                y=int(a["y"]) if a.get("y") is not None else None,
            ),
        ),
        ToolSpec(
            name="workspace_git_prepare",
            description=(
                "One-step GitHub repository bootstrap: clones https://github.com/<owner>/<repo>, sets git identity & "
                "excludes, creates branch `fix/issue-<N>`, and fetches the full GitHub issue & comments."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "repo_url": {"type": "string", "description": "https://github.com/owner/repo"},
                    "issue_number": {"type": "integer", "default": 0},
                    "branch_name": {"type": "string", "default": ""},
                },
                "required": ["repo_url"],
            },
            tags=("git", "clone", "github", "issue", "repo", "branch", "prepare"),
            is_0b_component=True,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: _git_prepare(
                str(a["repo_url"]),
                int(a.get("issue_number", 0)),
                str(a.get("branch_name", "")),
            ),
        ),
        ToolSpec(
            name="workspace_github_create_pr",
            description=(
                "Fork an upstream GitHub repository (if needed), push the committed workspace branch, "
                "and open a GitHub Pull Request (zero credentials stored in workspace)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "repo_dir": {"type": "string", "description": "Relative path to cloned git repo in workspace"},
                    "upstream_repo": {"type": "string", "description": "Upstream 'owner/repo' on GitHub"},
                    "head_branch": {"type": "string", "description": "Branch name to push on fork"},
                    "base_branch": {"type": "string", "default": "main"},
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                    "draft": {"type": "boolean", "default": False},
                },
                "required": ["repo_dir", "upstream_repo", "head_branch", "title", "body"],
            },
            tags=("github", "pull", "request", "pr", "fork", "push", "git", "open-source"),
            is_0b_component=True,
            risk_tier="mutating" if pr_auto_approved else "destructive",
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: _github_create_pr(
                str(a["repo_dir"]),
                str(a["upstream_repo"]),
                str(a["head_branch"]),
                str(a.get("base_branch", "main")),
                str(a["title"]),
                str(a["body"]),
                bool(a.get("draft", False)),
            ),
        ),
        ToolSpec(
            name="clover_model_search_hf",
            description="Search Hugging Face Hub for open-weight specialist models (coding, math, vision, audio) that fit Host GPU VRAM.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "task": {"type": "string", "default": ""},
                    "max_params_b": {"type": "number", "default": 36.0},
                },
                "required": ["query"],
            },
            tags=("model", "huggingface", "search", "slm", "specialist", "hg4"),
            is_0b_component=True,
            risk_tier="read_only",
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: search_open_hf_models_live(
                str(a["query"]),
                task=str(a.get("task", "")),
                max_params_b=float(a.get("max_params_b", 36.0)),
            ),
        ),
        ToolSpec(
            name="clover_model_port_and_mount",
            description="Download an open Hugging Face model, convert it to Clover HG4 4-bit native CUDA format, and mount it onto a Host GPU.",
            input_schema={
                "type": "object",
                "properties": {
                    "hf_repo_id": {"type": "string", "description": "e.g. 'Qwen/Qwen2.5-Coder-7B-Instruct'"},
                    "role": {"type": "string", "enum": ["coder", "fast_apply", "prover", "general"], "default": "coder"},
                    "gpu_index": {"type": "integer", "default": 2},
                },
                "required": ["hf_repo_id"],
            },
            tags=("model", "convert", "hg4", "mount", "download", "gpu", "specialist"),
            is_0b_component=True,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: (
                model_mount_cb(str(a["hf_repo_id"]), str(a.get("role", "coder")), int(a.get("gpu_index", 2)))
                if model_mount_cb is not None
                else {"ok": False, "error": "Host model foundry callback not attached in local-only mode."}
            ),
        ),
        ToolSpec(
            name="workspace_generate_image",
            description=(
                "Generate an image into the workspace using the Hybrid Media Engine: uses the Host GPU Diffusion Specialist "
                "(SDXL-Turbo) for photorealistic/creative images or deterministic rendering for exact diagrams."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "output_path": {"type": "string", "default": "generated_image.png"},
                    "mode": {"type": "string", "enum": ["auto", "gpu_diffusion", "diagram"], "default": "auto"},
                    "width": {"type": "integer", "default": 768},
                    "height": {"type": "integer", "default": 768},
                },
                "required": ["prompt"],
            },
            tags=("image", "generate", "draw", "render", "art", "photo", "diffusion", "sdxl", "diagram"),
            is_0b_component=False,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: _generate_image_hybrid(
                str(a["prompt"]),
                str(a.get("output_path", "generated_image.png")),
                str(a.get("mode", "auto")),
                int(a.get("width", 768)),
                int(a.get("height", 768)),
            ),
        ),
        ToolSpec(
            name="workspace_generate_video",
            description=(
                "Generate an MP4 video clip (720p 24fps + optional synchronized audio via Wan 2.2 A14B / LTX-2.5) "
                "into the workspace using the Host GPU Video Specialist."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "output_path": {"type": "string", "default": "generated_video.mp4"},
                    "duration_sec": {"type": "number", "default": 5.0},
                    "with_audio": {"type": "boolean", "default": True},
                    "resolution": {"type": "string", "enum": ["480p", "720p", "1080p"], "default": "720p"},
                    "mode": {"type": "string", "enum": ["auto", "gpu_video", "diagram_animation"], "default": "auto"},
                },
                "required": ["prompt"],
            },
            tags=("video", "generate", "clip", "mp4", "animate", "movie", "diffusion"),
            is_0b_component=False,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: _generate_video_hybrid(
                str(a["prompt"]),
                str(a.get("output_path", "generated_video.mp4")),
                float(a.get("duration_sec", 5.0)),
                str(a.get("mode", "auto")),
                bool(a.get("with_audio", True)),
                str(a.get("resolution", "720p")),
            ),
        ),
        ToolSpec(
            name="workspace_generate_song",
            description=(
                "Sing lyrics or compose a vocal/melodic song with pitch, vibrato, and accompaniment into the workspace "
                "(ACE-Step 1.5 XL + Seed-VC Clover voice timbre transfer) and render an inline audio player in Chat."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "lyrics": {"type": "string", "description": "Lyrics or vocal lines to sing"},
                    "style": {
                        "type": "string",
                        "default": "melodic expressive vocals, clear pitch and vibrato, acoustic studio",
                        "description": "Musical genre, mood, tempo/BPM, and vocal pitch direction",
                    },
                    "output_path": {"type": "string", "default": "generated_song.wav"},
                    "duration_sec": {"type": "number", "default": 15.0},
                    "use_clover_voice": {"type": "boolean", "default": True},
                },
                "required": ["lyrics"],
            },
            tags=("sing", "song", "music", "vocal", "melody", "pitch", "audio", "lyrics"),
            is_0b_component=False,
            risk_tier=write_tier,
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: _generate_song_hybrid(
                str(a["lyrics"]),
                str(a.get("style", "melodic expressive vocals, clear pitch and vibrato, acoustic studio")),
                str(a.get("output_path", "generated_song.wav")),
                float(a.get("duration_sec", 15.0)),
                bool(a.get("use_clover_voice", True)),
            ),
        ),
        ToolSpec(
            name="clover_spawn_subagent",
            description=(
                "Delegate a self-contained task to an isolated subagent in its own clean context window: "
                "'research' (web/repo exploration), 'coder' (Coding Specialist GPU), or 'critic_debate' (independent peer/adversarial code review)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "role": {"type": "string", "enum": ["research", "coder", "critic_debate"]},
                    "prompt": {"type": "string"},
                },
                "required": ["role", "prompt"],
            },
            tags=("agent", "subagent", "delegate", "critic", "debate", "review", "coder", "research"),
            is_0b_component=False,
            risk_tier="read_only",
            grounds_factual_claims=False,
            executes_commands=False,
            handler=lambda a: (
                subagent_runner_cb(str(a["role"]), str(a["prompt"]))
                if subagent_runner_cb is not None
                else {"ok": False, "error": "Subagent runner callback not configured."}
            ),
        ),
        ToolSpec(
            name="workspace_register_tool",
            description="Self-test (Alita) and register a workspace Python script (JSON stdin -> JSON stdout) as a reusable custom tool after human SHA-256 approval.",
            input_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "script_path": {"type": "string"},
                    "input_schema": {"type": "object"},
                    "sample_input": {"type": "object"},
                },
                "required": ["name", "description", "script_path"],
            },
            tags=("workspace", "register", "tool", "custom", "plugin"),
            is_0b_component=True,
            risk_tier="destructive",
            grounds_factual_claims=False,
            handler=lambda a: _register_tool(
                str(a["name"]),
                str(a["description"]),
                str(a["script_path"]),
                a.get("input_schema"),
                a.get("sample_input"),
                str(a.get("_expected_sha256", "")),
            ),
        ),
        ToolSpec(
            name="workspace_invoke_custom_tool",
            description="Invoke an approved workspace custom tool by name without mutating the session tool schema.",
            input_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["name"],
            },
            tags=("workspace", "invoke", "custom", "tool"),
            is_0b_component=False,
            risk_tier="mutating",
            grounds_factual_claims=False,
            handler=lambda a: _invoke_custom_tool(str(a["name"]), a.get("arguments")),
        ),
    ]
    reserved_names = {sp.name for sp in core_specs}
    for mcp_sp in sandbox.mcp_hub.get_active_tool_specs():
        if mcp_sp.name not in reserved_names:
            core_specs.append(mcp_sp)
            reserved_names.add(mcp_sp.name)
    for sec in sandbox.mcp_hub._redacted_secrets:
        sandbox.register_secret_for_redaction(sec)
    return core_specs

