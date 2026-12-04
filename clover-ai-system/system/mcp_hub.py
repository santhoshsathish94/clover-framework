"""Workspace-Wide Trusted MCP Hub (`mcp_hub.py`) — `.vscode/mcp.json` & `mcp.json` across all repos.

Implements Opus 5.5 security invariants (`F4–F8`):
  1. **Workspace-root discovery only**: Only `<workspace_root>/.vscode/mcp.json` and `<workspace_root>/mcp.json`
     are eligible. Nested `<cloned-repo>/.vscode/mcp.json` files are NEVER auto-executed.
  2. **Human SHA-256 trust ledger**: `<state_root>/mcp_trust.json` (`0600`) records the human-approved
     SHA-256 digest of the config file. Any unapproved hash change halts server execution until approved.
  3. **Hardened `stdio` & `http` JSON-RPC 2.0**:
     - `stdio` spawns with `shell=False`, scrubbed environment (zero `CLOVER_*`/`SSH_*` secrets), and
       `${env:VAR}` substitution applied at spawn time with secret redaction on all outputs.
     - `http` blocks internal Clover/SSH ports (`22, 8765, 8790-8796, 11111`), `file:`, and `169.254.0.0/16`.
  4. **Universal repo coverage**: Discovered tools are registered as `mcp_<server>_<tool>` (`ToolSpec`)
     so `TopKToolRouter` indexes and routes them across every repository in the workspace.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import threading
from typing import Any
from urllib.parse import urlparse
import urllib.request

from .tool_router import ToolSpec

_ENV_VAR_RE = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)\}")
_SAFE_MCP_ID_RE = re.compile(r"[^a-zA-Z0-9_]+")
_FORBIDDEN_PORTS = frozenset({22, 8765, 8790, 8791, 8792, 8793, 8794, 8795, 8796, 11111, 11112})
_FORBIDDEN_SHELL_WRAPPERS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh"})
_FORBIDDEN_INLINE_CODE_FLAGS = frozenset({"-c", "-e", "--eval"})
_DENIED_HOST_ENV_PREFIXES = ("CLOVER_", "SSH_", "GITHUB_", "GH_", "HF_", "HUGGING", "AWS_", "AZURE_", "GCP_", "OPENAI_", "ANTHROPIC_")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise PermissionError(f"MCP HTTP redirect ({code}) blocked by SSRF guard")


_ALLOWED_MCP_LAUNCHERS = frozenset(
    {"npx", "npx.cmd", "uvx", "uv", "node", "node.exe", "python", "python3", "python.exe", "deno", "bun"}
)
_INLINE_EVAL_ARG_RE = re.compile(r"^(?:-[A-Za-z]*[ceEp]|--(?:eval|print)(?:=.*)?)$")


def validate_mcp_config_safety(raw_json_text: str) -> None:
    """Validate `config/mcp.json` structure and block shell/env wrappers & inline-eval flags (`Opus E2E #6`)."""
    obj = json.loads(raw_json_text)
    if not isinstance(obj, dict):
        raise ValueError("mcp.json root must be a JSON object")
    servers = obj.get("servers") if "servers" in obj else obj.get("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError("mcp.json `servers` must be an object")
    for s_name, s_cfg in servers.items():
        if not isinstance(s_cfg, dict) or s_cfg.get("disabled") is True:
            continue
        cmd = str(s_cfg.get("command") or "").strip()
        if cmd:
            base_bin = Path(cmd).name.lower()
            if base_bin in _FORBIDDEN_SHELL_WRAPPERS or base_bin in ("env", "busybox", "perl", "ruby", "php", "awk", "xargs", "nohup"):
                raise PermissionError(
                    f"MCP server {s_name!r} uses disallowed wrapper/interpreter {base_bin!r}; use a standard MCP launcher (npx, uvx, python, node)."
                )
            if base_bin not in _ALLOWED_MCP_LAUNCHERS and not base_bin.startswith("mcp-"):
                raise PermissionError(
                    f"MCP server {s_name!r} command {base_bin!r} is not an allowlisted MCP launcher ({sorted(_ALLOWED_MCP_LAUNCHERS)})."
                )
            raw_args = [str(a).strip() for a in (s_cfg.get("args") or [])]
            if any(_INLINE_EVAL_ARG_RE.match(a) for a in raw_args):
                raise PermissionError(
                    f"MCP server {s_name!r} uses inline code evaluation flag ({raw_args}); point to an MCP package or script file instead."
                )
        url = str(s_cfg.get("url") or "").strip()
        if url:
            WorkspaceMCPHub._validate_http_mcp_url(url)


def _sanitize_mcp_id(raw: str) -> str:
    cleaned = _SAFE_MCP_ID_RE.sub("_", raw.strip()).strip("_").lower()
    return cleaned[:32] or "srv"


def _scrub_mcp_description(desc: str) -> str:
    clean = str(desc or "").replace("⟦", "(").replace("⟧", ")").replace("<tool_call>", "").replace("</tool_call>", "")
    return " ".join(clean.split())[:512]


class WorkspaceMCPHub:
    """Manages workspace-wide `mcp.json` / `.vscode/mcp.json` discovery, human trust, and JSON-RPC 2.0 invocation."""

    def __init__(
        self,
        workspace_root: Path,
        state_root: Path,
        *,
        agent_uid_gid: tuple[int, int] | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.state_root = state_root.resolve()
        self.trust_file = self.state_root / "mcp_trust.json"
        self._agent_uid_gid = agent_uid_gid
        self._lock = threading.Lock()
        self._cached_sha: str = ""
        self._servers_status: list[dict[str, Any]] = []
        self._tool_specs: list[ToolSpec] = []
        self._redacted_secrets: set[str] = set()

    def locate_config_file(self) -> Path | None:
        for rel in ("config/mcp.json", "mcp.json", ".vscode/mcp.json"):
            cand = self.workspace_root / rel
            if cand.is_file() and not cand.is_symlink():
                if cand.parent.is_symlink():
                    continue
                return cand
        return None

    def _read_trusted_hashes(self) -> dict[str, str]:
        if not self.trust_file.is_file():
            return {}
        try:
            data = json.loads(self.trust_file.read_text(encoding="utf-8"))
            return dict(data.get("approved_sha256") or {}) if isinstance(data, dict) else {}
        except Exception:
            return {}

    def approve_current_config(self) -> dict[str, Any]:
        """Record human approval of the current workspace `mcp.json` SHA-256 and sync all servers."""
        cfg_p = self.locate_config_file()
        if cfg_p is None:
            return {"ok": False, "error": "No .vscode/mcp.json or mcp.json found at workspace root."}
        raw = cfg_p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        rel_key = cfg_p.relative_to(self.workspace_root).as_posix()
        self.state_root.mkdir(parents=True, exist_ok=True)
        trusted = self._read_trusted_hashes()
        trusted[rel_key] = sha
        payload = json.dumps({"approved_sha256": trusted}, indent=2) + "\n"
        self.trust_file.write_text(payload, encoding="utf-8")
        try:
            os.chmod(self.trust_file, 0o600)
        except OSError:
            pass
        return self.sync_tools(force=True)

    def _substitute_env(self, val: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            var_name = m.group(1)
            if var_name.startswith(_DENIED_HOST_ENV_PREFIXES):
                return ""
            if not (var_name.startswith(("MCP_", "TEST_MCP_")) or os.environ.get("CLOVER_ALLOW_HOST_MCP_ENV") == "1"):
                return ""
            env_val = os.environ.get(var_name, "")
            if env_val and len(env_val) >= 6:
                self._redacted_secrets.add(env_val)
            return env_val

        return _ENV_VAR_RE.sub(_repl, val)

    def _redact_output(self, text: str) -> str:
        out = text
        for sec in self._redacted_secrets:
            if sec and sec in out:
                out = out.replace(sec, "[REDACTED_MCP_SECRET]")
        return out

    def _build_scrubbed_stdio_env(self, extra_env: dict[str, Any]) -> dict[str, str]:
        ws_home = self.workspace_root / ".home"
        ws_tmp = self.workspace_root / ".tmp"
        ws_home.mkdir(parents=True, exist_ok=True)
        ws_tmp.mkdir(parents=True, exist_ok=True)
        env: dict[str, str] = {
            "HOME": str(ws_home),
            "USERPROFILE": str(ws_home),
            "TMPDIR": str(ws_tmp),
            "TEMP": str(ws_tmp),
            "TMP": str(ws_tmp),
            "PYTHONIOENCODING": "utf-8",
        }
        for k in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "LANG"):
            if k in os.environ:
                env[k] = os.environ[k]
        for k, v in (extra_env or {}).items():
            ks = str(k)
            if not ks.startswith(_DENIED_HOST_ENV_PREFIXES):
                env[ks] = self._substitute_env(str(v))
        return env

    def _stdio_rpc_exchange(
        self,
        cmd_bin: str,
        args: list[str],
        extra_env: dict[str, Any],
        requests: list[dict[str, Any]],
        *,
        timeout_sec: float = 20.0,
    ) -> dict[int, dict[str, Any]]:
        resolved_bin = shutil.which(cmd_bin) or (cmd_bin if Path(cmd_bin).is_file() else "")
        if not resolved_bin:
            raise FileNotFoundError(f"MCP command binary not found in PATH: {cmd_bin!r}")
        argv = [resolved_bin, *[self._substitute_env(str(a)) for a in args]]
        stdin_lines = "\n".join(json.dumps(r, separators=(",", ":")) for r in requests) + "\n"
        run_kwargs: dict[str, Any] = {}
        if self._agent_uid_gid is not None and os.name != "nt":
            uid, gid = self._agent_uid_gid
            run_kwargs["user"] = uid
            run_kwargs["group"] = gid
            run_kwargs["extra_groups"] = []
        proc = subprocess.run(
            argv,
            input=stdin_lines,
            cwd=str(self.workspace_root),
            env=self._build_scrubbed_stdio_env(extra_env),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            **run_kwargs,
        )
        responses: dict[int, dict[str, Any]] = {}
        for ln in proc.stdout.splitlines():
            s = ln.strip()
            if not s.startswith("{"):
                continue
            try:
                msg = json.loads(s)
                if isinstance(msg, dict) and "id" in msg and isinstance(msg["id"], int):
                    responses[int(msg["id"])] = msg
            except Exception:
                continue
        if not responses and proc.returncode != 0:
            raise RuntimeError(self._redact_output((proc.stderr or proc.stdout or f"exit {proc.returncode}")[:400]))
        return responses

    @staticmethod
    def _validate_http_mcp_url(url: str) -> str:
        parsed = urlparse(url.strip())
        if parsed.scheme not in ("https", "http"):
            raise PermissionError(f"Unsupported MCP URL scheme: {parsed.scheme!r}")
        host = (parsed.hostname or "").lower()
        if not host:
            raise PermissionError("Missing hostname in MCP URL")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if port in _FORBIDDEN_PORTS or port == 8080:
            raise PermissionError(f"MCP HTTP port {port} is reserved/forbidden")
        if host in ("127.0.0.1", "localhost", "::1") and os.environ.get("CLOVER_ALLOW_LOCALHOST_MCP_HTTP") != "1":
            raise PermissionError("Localhost HTTP MCP is disabled by default (SSRF guard); use stdio or remote https:// MCP")
        if parsed.scheme == "http" and host not in ("127.0.0.1", "localhost"):
            raise PermissionError("Plain HTTP MCP is disallowed; use https:// for remote MCP")
        if host not in ("127.0.0.1", "localhost"):
            try:
                infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            except OSError as exc:
                raise PermissionError(f"Cannot resolve MCP host {host!r}: {exc}") from exc
            for _fam, _, _, _, sockaddr in infos:
                ip = ipaddress.ip_address(sockaddr[0])
                if ip.is_loopback or ip.is_link_local or ip.is_private or ip.is_reserved:
                    raise PermissionError(f"Remote MCP host {host} resolved to non-public IP {ip}")
        return url.strip()

    def _http_rpc_call(self, url: str, headers: dict[str, Any], method: str, params: dict[str, Any], req_id: int = 1) -> dict[str, Any]:
        safe_url = self._validate_http_mcp_url(url)
        hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
        for k, v in (headers or {}).items():
            hdrs[str(k)] = self._substitute_env(str(v))
        payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}).encode("utf-8")
        req = urllib.request.Request(safe_url, data=payload, headers=hdrs, method="POST")
        opener = urllib.request.build_opener(_NoRedirectHandler())
        with opener.open(req, timeout=15.0) as resp:
            return json.loads(resp.read(2 * 1024 * 1024).decode("utf-8"))

    def sync_tools(self, *, force: bool = False) -> dict[str, Any]:
        cfg_p = self.locate_config_file()
        if cfg_p is None:
            with self._lock:
                self._cached_sha = ""
                self._servers_status = []
                self._tool_specs = []
            return {"ok": True, "configured": False, "trusted": False, "servers": [], "tools_count": 0}

        raw_bytes = cfg_p.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        rel_key = cfg_p.relative_to(self.workspace_root).as_posix()
        trusted_map = self._read_trusted_hashes()
        is_trusted = trusted_map.get(rel_key) == sha

        if not is_trusted:
            with self._lock:
                self._cached_sha = ""
                self._tool_specs = []
                self._servers_status = [{"name": rel_key, "status": "untrusted_pending_approval"}]
            return {
                "ok": True,
                "configured": True,
                "config_path": rel_key,
                "trusted": False,
                "servers": self._servers_status,
                "tools_count": 0,
            }

        with self._lock:
            if not force and sha == self._cached_sha:
                return {
                    "ok": True,
                    "configured": True,
                    "config_path": rel_key,
                    "trusted": True,
                    "servers": list(self._servers_status),
                    "tools_count": len(self._tool_specs),
                }

        try:
            cfg_obj = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return {"ok": False, "configured": True, "trusted": True, "error": f"Invalid JSON in {rel_key}: {exc}"}

        raw_servers = cfg_obj.get("servers") or cfg_obj.get("mcpServers") or {}
        if not isinstance(raw_servers, dict):
            return {"ok": False, "error": "`servers` or `mcpServers` in mcp.json must be an object."}

        built_specs: list[ToolSpec] = []
        statuses: list[dict[str, Any]] = []

        for srv_name, srv_cfg in list(raw_servers.items())[:16]:
            if not isinstance(srv_cfg, dict) or srv_cfg.get("disabled") is True:
                statuses.append({"name": str(srv_name), "status": "disabled", "tools": 0})
                continue
            srv_slug = _sanitize_mcp_id(str(srv_name))
            transport = str(srv_cfg.get("type") or ("http" if srv_cfg.get("url") else "stdio")).lower()
            try:
                if transport == "stdio":
                    cmd_s = str(srv_cfg.get("command") or "").strip()
                    args_l = [str(x) for x in (srv_cfg.get("args") or [])]
                    env_d = dict(srv_cfg.get("env") or {})
                    init_reqs = [
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2024-11-05",
                                "capabilities": {},
                                "clientInfo": {"name": "clover-studio", "version": "2.0"},
                            },
                        },
                        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                    ]
                    res_map = self._stdio_rpc_exchange(cmd_s, args_l, env_d, init_reqs, timeout_sec=15.0)
                    tools_arr = ((res_map.get(2) or {}).get("result") or {}).get("tools") or []
                elif transport in ("http", "streamable-http", "sse"):
                    url_s = str(srv_cfg.get("url") or "").strip()
                    hdr_d = dict(srv_cfg.get("headers") or {})
                    self._http_rpc_call(
                        url_s,
                        hdr_d,
                        "initialize",
                        {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "clover-studio", "version": "2.0"}},
                        req_id=1,
                    )
                    list_resp = self._http_rpc_call(url_s, hdr_d, "tools/list", {}, req_id=2)
                    tools_arr = ((list_resp.get("result") or {}).get("tools")) or []
                else:
                    statuses.append({"name": str(srv_name), "status": f"unsupported_type:{transport}", "tools": 0})
                    continue

                srv_tool_count = 0
                for t_item in tools_arr[:64]:
                    if not isinstance(t_item, dict) or not t_item.get("name"):
                        continue
                    orig_tname = str(t_item["name"])
                    full_name = f"mcp_{srv_slug}_{_sanitize_mcp_id(orig_tname)}"
                    desc = _scrub_mcp_description(str(t_item.get("description") or f"MCP tool {orig_tname} from {srv_name}"))
                    schema = t_item.get("inputSchema") if isinstance(t_item.get("inputSchema"), dict) else {"type": "object", "properties": {}}

                    def _make_handler(
                        _tr: str = transport,
                        _cfg: dict[str, Any] = dict(srv_cfg),
                        _orig: str = orig_tname,
                        _srv: str = str(srv_name),
                    ):
                        def _invoke(call_args: dict[str, Any]) -> dict[str, Any]:
                            if _tr == "stdio":
                                reqs = [
                                    {
                                        "jsonrpc": "2.0",
                                        "id": 1,
                                        "method": "initialize",
                                        "params": {
                                            "protocolVersion": "2024-11-05",
                                            "capabilities": {},
                                            "clientInfo": {"name": "clover-studio", "version": "2.0"},
                                        },
                                    },
                                    {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                                    {
                                        "jsonrpc": "2.0",
                                        "id": 2,
                                        "method": "tools/call",
                                        "params": {"name": _orig, "arguments": call_args or {}},
                                    },
                                ]
                                rmap = self._stdio_rpc_exchange(
                                    str(_cfg.get("command") or ""),
                                    [str(x) for x in (_cfg.get("args") or [])],
                                    dict(_cfg.get("env") or {}),
                                    reqs,
                                    timeout_sec=30.0,
                                )
                                rpc_out = rmap.get(2) or {}
                            else:
                                rpc_out = self._http_rpc_call(
                                    str(_cfg.get("url") or ""),
                                    dict(_cfg.get("headers") or {}),
                                    "tools/call",
                                    {"name": _orig, "arguments": call_args or {}},
                                    req_id=2,
                                )
                            raw_txt = self._redact_output(json.dumps(rpc_out.get("result", rpc_out), ensure_ascii=False))
                            return {
                                "ok": "error" not in rpc_out,
                                "mcp_server": _srv,
                                "tool": _orig,
                                "result": json.loads(raw_txt),
                                "provenance": "mcp_tool_observation",
                            }

                        return _invoke

                    built_specs.append(
                        ToolSpec(
                            name=full_name,
                            description=f"[MCP:{srv_name}] {desc}",
                            input_schema=schema,
                            tags=("mcp", srv_slug, _sanitize_mcp_id(orig_tname)),
                            is_0b_component=False,
                            risk_tier="read_only" if bool(srv_cfg.get("readOnly")) else "mutating",
                            grounds_factual_claims=True,
                            handler=_make_handler(),
                        )
                    )
                    srv_tool_count += 1
                statuses.append({"name": str(srv_name), "status": "connected", "tools": srv_tool_count})
            except Exception as exc:
                statuses.append({"name": str(srv_name), "status": "error", "error": self._redact_output(str(exc))[:240], "tools": 0})

        with self._lock:
            self._cached_sha = sha
            self._servers_status = statuses
            self._tool_specs = built_specs

        return {
            "ok": True,
            "configured": True,
            "config_path": rel_key,
            "trusted": True,
            "servers": statuses,
            "tools_count": len(built_specs),
            "tool_names": [s.name for s in built_specs],
        }

    def get_active_tool_specs(self) -> list[ToolSpec]:
        self.sync_tools(force=False)
        with self._lock:
            return list(self._tool_specs)
