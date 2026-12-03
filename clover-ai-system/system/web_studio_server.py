"""Clover Studio v2 — Streaming 5-Sense + OpenUI Generative UI Server (`web_studio_server.py`).

Serves the adaptive 5-Modality Clover AI System Studio (`Text + OpenUI`, `Voice`, `Images`,
`Documents/PDF`, `Camera/Screen`) on `http://127.0.0.1:<port>`, featuring:
  - Anti-CSRF session token (`X-Clover-Token`), strict non-empty loopback `Host`/`Origin` check,
    and per-boot nonce `Content-Security-Policy` (`frame-ancestors 'none'`, `X-Frame-Options: DENY`).
  - `JobRegistry` + ring-buffered `/api/events` NDJSON stream (`after_seq` reconnect, heartbeats,
    and explicit `/api/jobs/cancel` so browser refreshes never kill long SSH/model operations).
  - Stateful multi-turn `ConversationThread` memory (`turns` + `media_vault` attachments remembered
    across follow-up turns without leaving stale attachments stuck in the composer).
  - `SSHHostManager` dual-tunnel (`HG4` Brain + warm `clover_sense_daemon`) + `CloverCoordinatorBrain`
    5-Gate loop with `0B` + `OpenUI Lang` Generative UI surfaces and Voice-vs-Visual spoken summaries.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import argparse
import base64
import hashlib
import hmac
import http.client
import http.cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageOps

from .agent_workspace import (
    AgentSandboxRunner,
    ScopedCustomToolManager,
    build_workspace_tool_specs,
)
from .canary_ratchet import SystemMetricsLedger
from .coordinator_brain import (
    BrainStepRequest,
    BrainStepResponse,
    BrainToolCall,
    CloverCoordinatorBrain,
    classify_turn_intent_0b,
    derive_feature_slug_0b,
    make_http_hg_brain_callable,
)
from .host_provisioner import (
    SSHHostManager,
    get_minimum_and_scaling_requirements_0b,
    list_local_ssh_keys,
)
from .multi_agent_constellation import MultiAgentConstellation
from .openui_engine import auto_emit_openui_surfaces_0b
from .sense_hear_speak import (
    extract_neutral_prosody_telemetry_0b,
    normalize_tts_text_0b,
    read_wav_pcm_0b,
)
from .sense_see import (
    detect_visual_regions_0b,
    extract_pdf_with_mojibake_gate_0b,
    parse_html_interactive_tree_0b,
)

MAX_REQUEST_BYTES = 25 * 1024 * 1024
MAX_RING_EVENTS = 2000
MAX_MEDIA_PER_CONV = 24
MAX_CONVERSATIONS = 32
UI_HTML_PATH = Path(__file__).resolve().parent / "web_studio_ui.html"
ROBO_CLOVER_LOCAL_PNG = Path(__file__).resolve().parent / "robo_clover.png"
ROBO_CLOVER_MASTER_PNG = (
    Path(__file__).resolve().parents[2] / "assets" / "robo-icon" / "robo-clover" / "robo-clover-master.png"
)


_HANDLE_OR_INT_TOKEN = r"(?:⟦lit:[a-z]+:[a-z]+⟧|-?\d+)"
_DIRECT_BIN_MATH_RE = re.compile(
    rf"^\s*(?:/math\s+|compute\s+|calculate\s+)?({_HANDLE_OR_INT_TOKEN})\s*(\+|\-|\*|/|×|÷|\^|\*\*|gcd|lcm|mod)\s*({_HANDLE_OR_INT_TOKEN})\s*\??\s*$",
    re.IGNORECASE,
)
_DIRECT_FACT_RE = re.compile(rf"^\s*(?:/math\s+)?fact(?:orial)?\s*\(?\s*({_HANDLE_OR_INT_TOKEN})\s*\)?\s*$", re.IGNORECASE)
_DIRECT_PI_RE = re.compile(r"^\s*/pi(?:\s+(\d+))?\s*$", re.IGNORECASE)
_DIRECT_ARRAY_RE = re.compile(r"\[([^\[\]]{3,4000})\]")
_HORIZON_HINT_RE = re.compile(r"(?:next|horizon\s*=?\s*|forecast\s+)(\d{1,3})", re.IGNORECASE)


def _try_parse_0b_tool_call(encoded_goal: str, exposed_names: set[str]) -> BrainToolCall | None:
    """Detect deterministic `0B` intents (`/math`, `/forecast`, `/pi`, `/ast`, or clean offline arithmetic/series)."""
    tail = encoded_goal.split("User Request:")[-1].strip() if "User Request:" in encoded_goal else encoded_goal.strip()

    if tail.lower().startswith("/ast "):
        code_src = tail[5:].strip()
        if code_src and "inspect_code_ast_0b" in exposed_names:
            return BrainToolCall("inspect_code_ast_0b", {"source": code_src, "language": "python"})

    m_pi = _DIRECT_PI_RE.match(tail)
    if m_pi and "exact_bigint_math_0b" in exposed_names:
        pos = int(m_pi.group(1) or "0")
        return BrainToolCall("exact_bigint_math_0b", {"op": "bbp_pi_hex", "a": str(pos)})

    m_fact = _DIRECT_FACT_RE.match(tail)
    if m_fact and "exact_bigint_math_0b" in exposed_names:
        return BrainToolCall("exact_bigint_math_0b", {"op": "fact", "a": m_fact.group(1)})

    m_bin = _DIRECT_BIN_MATH_RE.match(tail)
    if m_bin and "exact_bigint_math_0b" in exposed_names:
        op_raw = m_bin.group(2).lower()
        op_map = {
            "+": "add",
            "-": "sub",
            "*": "mul",
            "×": "mul",
            "/": "div",
            "÷": "div",
            "^": "pow",
            "**": "pow",
            "mod": "mod",
            "gcd": "gcd",
            "lcm": "lcm",
        }
        return BrainToolCall(
            "exact_bigint_math_0b",
            {"op": op_map[op_raw], "a": m_bin.group(1), "b": m_bin.group(3)},
        )

    if ("/forecast" in tail.lower() or "forecast" in tail.lower()) and "conformal_forecast_0b" in exposed_names:
        m_arr = _DIRECT_ARRAY_RE.search(tail)
        if m_arr:
            try:
                nums = [float(x.strip()) for x in m_arr.group(1).split(",") if x.strip()]
                if len(nums) >= 8:
                    m_h = _HORIZON_HINT_RE.search(tail)
                    horizon = max(1, min(64, int(m_h.group(1)))) if m_h else 8
                    return BrainToolCall("conformal_forecast_0b", {"values": nums, "horizon": horizon})
            except ValueError:
                pass
    return None


def _local_0b_fallback_brain(req: BrainStepRequest) -> BrainStepResponse:
    """Deterministic `0B` local dispatcher for Laptop/Phone Minimal Mode and `/` slash commands."""
    if req.tool_observations:
        last = req.tool_observations[-1]
        tname = last["tool"]
        out = last["output"]
        if isinstance(out, dict):
            if tname == "exact_bigint_math_0b":
                val = out.get("result") or out.get("hex_digits") or ""
                return BrainStepResponse(
                    model_id="local-0b-dispatcher",
                    final_answer=f"Exact 0B result: {val}",
                    decode_tok_s=0.0,
                )
            if tname == "conformal_forecast_0b" and out.get("p50"):
                p50 = out["p50"]
                return BrainStepResponse(
                    model_id="local-0b-dispatcher",
                    final_answer=f"Computed {len(p50)}-step conformal forecast; final p50 forecast is {p50[-1]}.",
                    decode_tok_s=0.0,
                )
            if tname == "inspect_code_ast_0b":
                return BrainStepResponse(
                    model_id="local-0b-dispatcher",
                    final_answer=f"AST check complete (valid_syntax={out.get('valid_syntax')}). Symbol map opened in Stage.",
                    decode_tok_s=0.0,
                )
        out_str = json.dumps(out, ensure_ascii=False, default=str)
        return BrainStepResponse(
            model_id="local-0b-dispatcher",
            final_answer=f"Computed deterministically via {tname}: {out_str}",
            decode_tok_s=0.0,
        )

    exposed_names = {t["name"] for t in req.exposed_tools}
    direct_call = _try_parse_0b_tool_call(req.encoded_goal, exposed_names)
    if direct_call is not None:
        return BrainStepResponse(
            model_id="local-0b-dispatcher",
            tool_calls=(direct_call,),
            decode_tok_s=0.0,
        )

    return BrainStepResponse(
        model_id="local-0b-dispatcher",
        final_answer=(
            "No remote SSH GPU/CPU Brain connected yet. Running in Minimal Local 0B Mode "
            "(instant exact /math, /forecast, /pi, /ast, and born-digital PDF/HTML extraction work offline; "
            "connect a remote SSH host via the top-right Host button for full neural reasoning, OCR, and voice)."
        ),
        decode_tok_s=0.0,
    )


def _describe_image_0b(pil_img: Image.Image) -> tuple[str, list[str]]:
    """Compute deterministic `0B` visual telemetry (resolution, aspect, brightness, dominant colors)."""
    w, h = pil_img.size
    arr = np.asarray(pil_img.resize((min(64, max(1, w)), min(64, max(1, h)))), dtype=np.float32)
    mean_rgb = arr.mean(axis=(0, 1))
    luma = float(0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2])
    tone_desc = "bright/document-like" if luma > 185 else ("balanced" if luma > 85 else "dark/low-key")

    q = pil_img.resize((32, 32)).quantize(colors=4)
    pal = q.getpalette() or []
    counts = sorted(q.getcolors() or [], reverse=True)
    hex_colors: list[str] = []
    for _cnt, idx in counts[:3]:
        base = int(idx) * 3
        if base + 2 < len(pal):
            hex_colors.append(f"#{pal[base]:02x}{pal[base + 1]:02x}{pal[base + 2]:02x}")
    summary = f"{w}x{h}px ({tone_desc}, luma={luma:.0f})"
    return summary, hex_colors


def _make_jpeg_preview_b64(pil_img: Image.Image, max_side: int = 1024) -> tuple[str, str]:
    """Create EXIF-stripped JPEG base64 for UI preview & VLM multimodal transport."""
    copy_img = pil_img.copy()
    copy_img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    copy_img.save(buf, format="JPEG", quality=84)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return "image/jpeg", b64


@dataclass
class AttachmentRecord:
    attachment_id: str
    filename: str
    kind: str  # "image" | "pdf" | "html"
    mime: str
    engine_summary: str
    extracted_text: str
    width: int = 0
    height: int = 0
    skipped_patch_ratio: float = 0.0
    visual_summary_0b: str = ""
    dominant_colors: list[str] = field(default_factory=list)
    regions: list[dict[str, Any]] = field(default_factory=list)
    pages: list[dict[str, Any]] = field(default_factory=list)
    prosody: dict[str, Any] = field(default_factory=dict)
    preview_b64: str = ""
    created_at: float = field(default_factory=time.time)

    def to_client_dict(self, *, include_preview: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "attachment_id": self.attachment_id,
            "filename": self.filename,
            "kind": self.kind,
            "mime": self.mime,
            "engine_summary": self.engine_summary,
            "extracted_text": self.extracted_text,
            "width": self.width,
            "height": self.height,
            "skipped_patch_ratio": round(self.skipped_patch_ratio, 4),
            "visual_summary_0b": self.visual_summary_0b,
            "dominant_colors": self.dominant_colors,
            "regions": self.regions,
            "pages": self.pages,
            "prosody": self.prosody,
        }
        if include_preview and self.preview_b64:
            out["preview_data_url"] = f"data:{self.mime};base64,{self.preview_b64}"
        return out

    def build_prompt_context(self) -> str:
        header = f"[Attachment {self.attachment_id} — {self.filename} ({self.kind}, {self.engine_summary})]"
        if self.kind == "pdf" and self.pages:
            page_blocks = []
            for p in self.pages:
                pno = int(p["page_index"]) + 1
                txt = str(p.get("text", "")).strip() or "(no text extracted)"
                page_blocks.append(f"[p.{pno} via {p.get('engine', '0B')}]:\n{txt}")
            return header + "\n" + "\n\n".join(page_blocks)
        if self.kind == "image":
            parts = [header, f"Visual 0B Telemetry: {self.visual_summary_0b}, {len(self.regions)} salient region(s)"]
            if self.regions:
                top_boxes = ", ".join(
                    f"{r['id']}=({r['x']},{r['y']},{r['w']}x{r['h']})" for r in self.regions[:8]
                )
                parts.append(f"Detected Regions: {top_boxes}")
            if self.extracted_text.strip():
                parts.append(f"OCR / Scene Text:\n{self.extracted_text.strip()}")
            return "\n".join(parts)
        return f"{header}\n{self.extracted_text.strip()}"


@dataclass
class ConversationThread:
    conversation_id: str
    title: str = "New Conversation"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    turns: list[dict[str, Any]] = field(default_factory=list)
    media_vault: dict[str, AttachmentRecord] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "title": self.title,
            "turn_count": len(self.turns),
            "media_count": len(self.media_vault),
            "updated_at": self.updated_at,
        }

    def full_dict(self) -> dict[str, Any]:
        return {
            **self.summary_dict(),
            "turns": self.turns,
            "media": {
                aid: rec.to_client_dict(include_preview=True)
                for aid, rec in self.media_vault.items()
            },
        }


class JobRegistry:
    """Ring-buffered background job & NDJSON event bus (`seq`, reconnectable, explicit cancel)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._seq: int = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=MAX_RING_EVENTS)
        self._jobs: dict[str, dict[str, Any]] = {}

    @property
    def current_seq(self) -> int:
        with self._cond:
            return self._seq

    def has_running_local_connect(self) -> bool:
        with self._cond:
            return any(
                v.get("status") == "running" and v.get("kind") in ("host_connect", "host_connect_secondary")
                for v in self._jobs.values()
            )

    def publish(self, event: dict[str, Any]) -> dict[str, Any]:
        with self._cond:
            self._seq += 1
            stamped = {
                "seq": self._seq,
                "ts": round(time.time(), 3),
                "v": 1,
                **event,
            }
            self._events.append(stamped)
            self._cond.notify_all()
            return stamped

    def wait_for_events(self, after_seq: int, timeout: float = 1.0) -> list[dict[str, Any]]:
        with self._cond:
            ready = [ev for ev in self._events if int(ev["seq"]) > after_seq]
            if not ready:
                self._cond.wait(timeout=timeout)
                ready = [ev for ev in self._events if int(ev["seq"]) > after_seq]
            return ready

    def start_job(
        self,
        kind: str,
        runner: Callable[[str, threading.Event, Callable[[dict[str, Any]], None]], dict[str, Any]],
        *,
        requested_job_id: str = "",
    ) -> str:
        cancel_ev = threading.Event()
        with self._cond:
            if (
                requested_job_id
                and re.fullmatch(r"job_[A-Za-z0-9_]{6,48}", requested_job_id)
                and requested_job_id not in self._jobs
            ):
                job_id = requested_job_id
            else:
                job_id = f"job_{int(time.time() * 1000)}_{secrets.token_hex(4)}"
            if len(self._jobs) >= 256:
                done_ids = [k for k, v in self._jobs.items() if v.get("status") in ("done", "error")]
                for k in done_ids[:64]:
                    del self._jobs[k]
            self._jobs[job_id] = {
                "job_id": job_id,
                "kind": kind,
                "status": "running",
                "cancel_event": cancel_ev,
                "started_at": time.time(),
            }

        def _emit(payload: dict[str, Any]) -> None:
            self.publish({"job_id": job_id, "job_kind": kind, **payload})

        def _worker() -> None:
            self.publish({"type": "JOB_START", "job_id": job_id, "job_kind": kind})
            try:
                res = runner(job_id, cancel_ev, _emit)
                with self._cond:
                    if job_id in self._jobs:
                        self._jobs[job_id]["status"] = "done"
                        self._jobs[job_id]["result"] = res
                self.publish({"type": "JOB_DONE", "job_id": job_id, "job_kind": kind, "result": res})
            except Exception as exc:
                err_s = str(exc)
                with self._cond:
                    if job_id in self._jobs:
                        self._jobs[job_id]["status"] = "error"
                        self._jobs[job_id]["error"] = err_s
                self.publish({"type": "JOB_ERROR", "job_id": job_id, "job_kind": kind, "error": err_s})

        threading.Thread(target=_worker, name=f"clover-{job_id}", daemon=True).start()
        return job_id

    def cancel_job(self, job_id: str) -> bool:
        with self._cond:
            info = self._jobs.get(job_id)
            if not info:
                return False
            info["cancel_event"].set()
            info["status"] = "cancelling"
        self.publish({"type": "JOB_CANCELLING", "job_id": job_id})
        return True


def _read_secret_file(env_var: str) -> str:
    fpath = (os.environ.get(env_var) or "").strip()
    if fpath and os.path.isfile(fpath):
        try:
            return Path(fpath).read_text(encoding="utf-8").strip()
        except OSError:
            return ""
    return ""


RELAY_ALLOWED_GET_PATHS = frozenset(
    {
        "/api/health",
        "/api/conversations",
        "/api/workspace",
        "/api/workspace/tree",
        "/api/workspace/file",
        "/api/workspace/diff",
    }
)
RELAY_ALLOWED_POST_PATHS = frozenset(
    {
        "/api/events",
        "/api/jobs/start",
        "/api/jobs/cancel",
        "/api/conversations/new",
        "/api/conversations/select",
        "/api/conversations/clear",
        "/api/solve",
        "/api/solve/resume",
        "/api/sense/see",
        "/api/sense/hear",
        "/api/sense/speak",
    }
)


class CloverStudioRuntime:
    """Thread-safe runtime supporting Host-Native Multi-Agent execution (`--host-native`), Pure SSH Relay, and Local 0B Mode."""

    def __init__(
        self,
        *,
        ssh_dir: Path | None = None,
        context_dir: Path | None = None,
        workspace_root: Path | None = None,
        state_root: Path | None = None,
        host_native: bool = False,
        relay_upstream_url: str = "",
        relay_daemon_token: str = "",
        relay_human_token: str = "",
    ) -> None:
        self.csrf_token: str = secrets.token_hex(16)
        self.csp_nonce: str = secrets.token_hex(16)
        self.host_native: bool = bool(host_native or os.environ.get("CLOVER_HOST_NATIVE") == "1")
        self.daemon_token: str = _read_secret_file("CLOVER_DAEMON_SECRET_FILE") or secrets.token_hex(24)
        self.human_token: str = _read_secret_file("CLOVER_HUMAN_SECRET_FILE") or secrets.token_hex(24)

        self._relay_lock = threading.Lock()
        self._relay_upstream_url: str = relay_upstream_url.rstrip("/")
        self._relay_daemon_token: str = relay_daemon_token
        self._relay_human_token: str = relay_human_token

        base_tmp = Path(tempfile.gettempdir()) / "clover_studio_default"
        self.workspace_root: Path = (
            Path(workspace_root).resolve()
            if workspace_root is not None
            else Path(os.environ.get("CLOVER_WORKSPACE_ROOT") or (base_tmp / "workspaces")).resolve()
        )
        self.state_root: Path = (
            Path(state_root).resolve()
            if state_root is not None
            else (
                Path(context_dir).resolve()
                if context_dir is not None
                else Path(os.environ.get("CLOVER_STATE_ROOT") or (base_tmp / "state")).resolve()
            )
        )
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.state_root.mkdir(parents=True, exist_ok=True)

        self._brain_fn_lock = threading.Lock()
        self._active_brain_fn: Callable[[BrainStepRequest], BrainStepResponse] = _local_0b_fallback_brain
        self._worker_brain_fns: list[Callable[[BrainStepRequest], BrainStepResponse]] = []
        self._worker_model_ids: list[str] = []
        self._mounted_procs: list[subprocess.Popen[Any]] = []
        self._secondary_brain_fn: Callable[[BrainStepRequest], BrainStepResponse] | None = None
        self._rr_counter: int = 0
        self._active_model_supports_vision: bool = False
        self._local_sense_port: int = int(os.environ.get("CLOVER_LOCAL_SENSE_PORT") or "0")
        self._local_sense_key: str = _read_secret_file("CLOVER_SENSE_KEY_FILE")

        self.ssh_mgr = SSHHostManager(ssh_dir=ssh_dir)
        self.secondary_ssh_mgr = SSHHostManager(ssh_dir=ssh_dir)
        self.metrics = SystemMetricsLedger()
        self.jobs = JobRegistry()
        self.brain = CloverCoordinatorBrain(
            brain_fn=self._dispatch_brain_fn,
            metrics=self.metrics,
            max_cycles=6,
            context_dir=self.state_root,
        )
        self.custom_tools = ScopedCustomToolManager(
            reserved_tool_names=set(self.brain.router.registered_names)
        )
        self._sandboxes: dict[str, AgentSandboxRunner] = {}

        self._conv_lock = threading.Lock()
        default_conv = ConversationThread(conversation_id=f"conv_{secrets.token_hex(6)}")
        self._conversations: dict[str, ConversationThread] = {default_conv.conversation_id: default_conv}
        self._active_conv_id: str = default_conv.conversation_id
        self._staging_media: dict[str, AttachmentRecord] = {}
        self._pause_to_conv: dict[str, str] = {}
        self._paused_brains: dict[
            str, tuple[CloverCoordinatorBrain, Callable[[dict[str, Any]], None] | None]
        ] = {}

        if self.host_native:
            self._init_host_native_constellation()

    def _init_host_native_constellation(self) -> None:
        """Wire local Host `:8790` Gateway + per-GPU workers (`:8791..8793`) + `:8794` Sense Daemon directly!"""
        gw_port = int(os.environ.get("CLOVER_LOCAL_GATEWAY_PORT") or "8790")
        wk_raw = (os.environ.get("CLOVER_LOCAL_WORKER_PORTS") or "").strip()
        wk_ports = [int(x) for x in wk_raw.split(",") if x.strip().isdigit()]
        model_id = (os.environ.get("CLOVER_SELECTED_MODEL") or "clover-35b-a3b").strip()
        gw_key = _read_secret_file("CLOVER_GATEWAY_KEY_FILE")
        m_low = model_id.lower()
        supports_vis = any(tag in m_low for tag in ("27b", "vl", "omni", "vision"))
        enable_openui = any(tag in m_low for tag in ("27b", "35b", "32b", "120b"))

        gw_fn = make_http_hg_brain_callable(
            f"http://127.0.0.1:{gw_port}/v1/chat/completions",
            model_id=model_id,
            api_key=gw_key,
            timeout_sec=300.0,
            supports_vision=supports_vis,
            enable_openui_hint=enable_openui,
        )
        worker_fns: list[Callable[[BrainStepRequest], BrainStepResponse]] = []
        worker_mids: list[str] = []
        hdrs_probe = {"Authorization": f"Bearer {gw_key}"} if gw_key else {}
        for idx, wp in enumerate(wk_ports):
            w_model = model_id
            try:
                req_m = urllib.request.Request(f"http://127.0.0.1:{wp}/v1/models", headers=hdrs_probe)
                with urllib.request.urlopen(req_m, timeout=2.0) as rm:
                    m_data = json.loads(rm.read().decode("utf-8"))
                    m_list = [str(it.get("id")) for it in (m_data.get("data") or []) if isinstance(it, dict) and it.get("id")]
                    # Prefer explicit specialist (e.g. Qwen3-Coder / Qwen2.5-Coder) if served on this worker port!
                    coder_cand = next((m for m in m_list if "coder" in m.lower()), "")
                    if coder_cand:
                        w_model = coder_cand
                    elif m_list and model_id not in m_list:
                        w_model = m_list[0]
            except Exception:
                pass
            worker_mids.append(w_model)
            worker_fns.append(
                make_http_hg_brain_callable(
                    f"http://127.0.0.1:{wp}/v1/chat/completions",
                    model_id=w_model,
                    api_key=gw_key,
                    timeout_sec=300.0,
                    supports_vision=supports_vis,
                    enable_openui_hint=enable_openui,
                    pinned_gpu_worker=idx,
                )
            )
        # Auto-detect Fast-Apply 7B SLM on `:8796` if warm!
        fa_port = int(os.environ.get("CLOVER_FAST_APPLY_PORT") or "8796")
        if not os.environ.get("CLOVER_FAST_APPLY_ENDPOINT"):
            try:
                req_fa = urllib.request.Request(f"http://127.0.0.1:{fa_port}/v1/models", headers=hdrs_probe)
                with urllib.request.urlopen(req_fa, timeout=1.5) as rfa:
                    fa_d = json.loads(rfa.read().decode("utf-8"))
                    fa_ids = [str(it.get("id")) for it in (fa_d.get("data") or []) if isinstance(it, dict) and it.get("id")]
                    if fa_ids:
                        os.environ["CLOVER_FAST_APPLY_ENDPOINT"] = f"http://127.0.0.1:{fa_port}/v1/chat/completions"
                        os.environ["CLOVER_FAST_APPLY_MODEL"] = fa_ids[0]
            except Exception:
                pass
        with self._brain_fn_lock:
            self._active_brain_fn = gw_fn
            self._worker_brain_fns = worker_fns
            self._worker_model_ids = worker_mids
            self._active_model_supports_vision = supports_vis

    @property
    def active_relay_config(self) -> tuple[str, str, str] | None:
        """Return `(upstream_url, daemon_token, human_token)` when Pure Host Relay Mode is active."""
        with self._relay_lock:
            if self._relay_upstream_url:
                return (self._relay_upstream_url, self._relay_daemon_token, self._relay_human_token)
        if self.ssh_mgr.check_tunnel_health() and self.ssh_mgr.local_studio_port > 0:
            return (
                f"http://127.0.0.1:{self.ssh_mgr.local_studio_port}",
                self.ssh_mgr.remote_daemon_token,
                self.ssh_mgr.remote_human_token,
            )
        return None

    def get_project_sandbox(self, project_id: str = "project") -> AgentSandboxRunner:
        """Shared project workspace on the Host (features are isolated under `features/<feature_slug>/`, NOT per-conversation silos!)."""
        safe_pid = re.sub(r"[^A-Za-z0-9_.-]+", "_", project_id).strip("._") or "project"
        with self._conv_lock:
            sb = self._sandboxes.get(safe_pid)
            if sb is None:
                sb = AgentSandboxRunner(
                    self.workspace_root / safe_pid,
                    state_root=self.state_root / safe_pid,
                    secret_values_to_redact=(self.daemon_token, self.human_token, self._local_sense_key),
                )
                self._sandboxes[safe_pid] = sb
            return sb

    def get_conversation_sandbox(self, conv_id: str = "") -> AgentSandboxRunner:
        return self.get_project_sandbox("project")

    def list_feature_slugs(self) -> list[str]:
        sb = self.get_project_sandbox("project")
        feat_root = sb.state_root / "features"
        if not feat_root.is_dir():
            return []
        return sorted(p.name for p in feat_root.iterdir() if p.is_dir())

    def _collect_git_decorations(self, sb: AgentSandboxRunner) -> tuple[dict[str, str], dict[str, int]]:
        """Collect `{rel_path: 'M'|'U'|'A'|'D'}` and `{files_changed, insertions, deletions}` across workspace/subrepos."""
        git_bin = shutil.which("git")
        if not git_bin or not sb.workspace_root.is_dir():
            return {}, {"files_changed": 0, "insertions": 0, "deletions": 0}
        repos: list[tuple[str, Path]] = []
        if (sb.workspace_root / ".git").exists():
            repos.append(("", sb.workspace_root))
        for child in sorted(sb.workspace_root.iterdir()):
            if child.is_dir() and not child.name.startswith(".") and (child / ".git").exists():
                repos.append((child.name + "/", child))

        badges: dict[str, str] = {}
        ins_tot = 0
        del_tot = 0
        changed_files: set[str] = set()
        for prefix, rpath in repos[:6]:
            st = sb.run_command([git_bin, "-c", "safe.directory=*", "status", "--porcelain"], cwd=rpath, timeout_sec=5.0)
            if st.ok:
                for ln in st.stdout.splitlines():
                    if len(ln) < 4:
                        continue
                    xy = ln[:2]
                    rel_f = ln[3:].strip().strip('"').split(" -> ")[-1]
                    if any(seg in rel_f.split("/") for seg in (".clover", ".venv", ".home", ".tmp", "__pycache__")):
                        continue
                    badge = "U" if "?" in xy else ("A" if "A" in xy else ("D" if "D" in xy else "M"))
                    full_rel = f"{prefix}{rel_f}"
                    badges[full_rel] = badge
                    changed_files.add(full_rel)
            ns = sb.run_command([git_bin, "-c", "safe.directory=*", "diff", "--numstat"], cwd=rpath, timeout_sec=5.0)
            if ns.ok:
                for ln in ns.stdout.splitlines():
                    ps = ln.split("\t")
                    if len(ps) >= 3 and ps[0].isdigit() and ps[1].isdigit():
                        ins_tot += int(ps[0])
                        del_tot += int(ps[1])
        return badges, {"files_changed": len(changed_files), "insertions": ins_tot, "deletions": del_tot}

    def get_workspace_tree(self, rel_dir: str = "") -> dict[str, Any]:
        """Lazy VS Code Explorer directory listing (`Opus #15`: folders first, git badges, zero `.git`/`node_modules` bloat)."""
        sb = self.get_project_sandbox("project")
        clean_rel = rel_dir.strip().strip("/")
        base = sb.guard.resolve_inside_workspace(clean_rel or ".")
        if not base.is_dir():
            return {"ok": False, "error": f"Directory not found: {rel_dir}"}
        badges, diff_sum = self._collect_git_decorations(sb)
        skip_names = {".venv", ".home", ".tmp", ".clover", "__pycache__", ".pytest_cache", ".git", "node_modules", ".ruff_cache"}
        items: list[dict[str, Any]] = []
        for entry in sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:300]:
            if entry.name in skip_names or entry.is_symlink():
                continue
            rp = entry.relative_to(sb.workspace_root).as_posix()
            is_d = entry.is_dir()
            badge = badges.get(rp, "")
            if is_d and not badge:
                dir_pref = rp + "/"
                if any(k.startswith(dir_pref) for k in badges):
                    badge = "•"
            items.append(
                {
                    "name": entry.name,
                    "path": rp,
                    "type": "dir" if is_d else "file",
                    "size_bytes": 0 if is_d else entry.lstat().st_size,
                    "git_badge": badge,
                    "git_status": badge,
                }
            )
        return {"ok": True, "dir": clean_rel, "items": items, "diff_summary": diff_sum, "summary": diff_sum}

    def get_workspace_file(self, rel_path: str) -> dict[str, Any]:
        sb = self.get_project_sandbox("project")
        target = sb.guard.resolve_inside_workspace(rel_path)
        if not target.is_file():
            return {"ok": False, "error": f"File not found: {rel_path}"}
        size_b = target.lstat().st_size
        raw = target.read_bytes()[: 512 * 1024]
        text = raw.decode("utf-8", errors="replace")
        return {
            "ok": True,
            "path": target.relative_to(sb.workspace_root).as_posix(),
            "size_bytes": size_b,
            "truncated": size_b > 512 * 1024,
            "total_lines": len(text.splitlines()),
            "content": text,
        }

    def get_workspace_diff(self, rel_path: str = "") -> dict[str, Any]:
        sb = self.get_project_sandbox("project")
        git_bin = shutil.which("git")
        if not git_bin:
            return {"ok": True, "diff": "", "diff_summary": {"files_changed": 0, "insertions": 0, "deletions": 0}}
        badges, diff_sum = self._collect_git_decorations(sb)
        chunks: list[str] = []
        repos: list[tuple[str, Path]] = []
        if (sb.workspace_root / ".git").exists():
            repos.append(("", sb.workspace_root))
        for child in sorted(sb.workspace_root.iterdir()):
            if child.is_dir() and not child.name.startswith(".") and (child / ".git").exists():
                repos.append((child.name + "/", child))

        clean_filter = rel_path.strip().strip("/")
        for prefix, rpath in repos[:6]:
            prefix_dir = prefix.rstrip("/")
            if clean_filter and prefix_dir and clean_filter != prefix_dir and not clean_filter.startswith(prefix):
                continue
            if clean_filter == prefix_dir:
                sub_filter = ""
            else:
                sub_filter = clean_filter[len(prefix) :] if (clean_filter and prefix) else clean_filter
            cmd = [git_bin, "-c", "safe.directory=*", "--no-pager", "diff", "HEAD"]
            if sub_filter:
                cmd.extend(["--", sub_filter])
            res = sb.run_command(cmd, cwd=rpath, timeout_sec=10.0)
            if res.stdout.strip():
                chunks.append(res.stdout)
            elif not badges:
                # If changes were already committed onto a feature branch, show branch diff against upstream/parent!
                br = sb.run_command([git_bin, "-c", "safe.directory=*", "rev-parse", "--abbrev-ref", "HEAD"], cwd=rpath, timeout_sec=5.0).stdout.strip()
                if br and br not in ("main", "master", "HEAD"):
                    b_cmd = [git_bin, "-c", "safe.directory=*", "--no-pager", "diff", "origin/HEAD...HEAD"]
                    if sub_filter:
                        b_cmd.extend(["--", sub_filter])
                    b_res = sb.run_command(b_cmd, cwd=rpath, timeout_sec=10.0)
                    if not b_res.stdout.strip():
                        b_cmd2 = [git_bin, "-c", "safe.directory=*", "--no-pager", "diff", "HEAD~1..HEAD"]
                        if sub_filter:
                            b_cmd2.extend(["--", sub_filter])
                        b_res = sb.run_command(b_cmd2, cwd=rpath, timeout_sec=10.0)
                    if b_res.stdout.strip():
                        chunks.append(b_res.stdout)
            # Also preview newly created untracked files (`U`) so the Diff tab shows new test/source files too!
            for b_path, b_kind in sorted(badges.items()):
                if b_kind != "U":
                    continue
                if clean_filter and b_path != clean_filter:
                    continue
                if prefix and not b_path.startswith(prefix):
                    continue
                f_abs = sb.workspace_root / b_path
                if f_abs.is_file() and f_abs.lstat().st_size <= 128 * 1024:
                    u_lines = f_abs.read_text(encoding="utf-8", errors="replace").splitlines()[:250]
                    plus_body = "\n".join(f"+{ln}" for ln in u_lines)
                    chunks.append(f"diff --git a/{b_path} b/{b_path}\nnew file\n--- /dev/null\n+++ b/{b_path}\n@@ -0,0 +1,{len(u_lines)} @@\n{plus_body}")
        full_diff = "\n".join(chunks)[: 384 * 1024]
        rich_sum = {
            **diff_sum,
            "files": [{"path": bp, "status": bk} for bp, bk in sorted(badges.items())],
        }
        return {"ok": True, "path": clean_filter, "diff": full_diff, "diff_summary": rich_sum, "summary": rich_sum}

    def get_workspace_snapshot(self, conversation_id: str = "", *, feature: str = "") -> dict[str, Any]:
        conv = self.get_or_create_conversation(conversation_id)
        sb = self.get_project_sandbox("project")
        features = self.list_feature_slugs()
        active_feat = feature if (feature and feature in features) else (features[-1] if features else "")

        ctx_md = ""
        todo_md = ""
        if active_feat:
            f_dir = sb.state_root / "features" / active_feat
            if (f_dir / "context.md").is_file():
                ctx_md = (f_dir / "context.md").read_text(encoding="utf-8", errors="replace")
            if (f_dir / "todo.md").is_file():
                todo_md = (f_dir / "todo.md").read_text(encoding="utf-8", errors="replace")

        badges, diff_sum = self._collect_git_decorations(sb)
        files: list[dict[str, Any]] = []
        skip_dirs = {".venv", ".home", ".tmp", ".clover", "__pycache__", ".pytest_cache", ".git", "node_modules"}
        for dirpath, dirnames, filenames in os.walk(sb.workspace_root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                if fp.is_symlink():
                    continue
                rel = fp.relative_to(sb.workspace_root).as_posix()
                try:
                    files.append({"path": rel, "size_bytes": fp.lstat().st_size, "git_badge": badges.get(rel, "")})
                except OSError:
                    continue
                if len(files) >= 250:
                    break
            if len(files) >= 250:
                break

        with self._brain_fn_lock:
            n_workers = len(self._worker_brain_fns) or (1 if self._active_brain_fn is not _local_0b_fallback_brain else 0)
            w_models = list(self._worker_model_ids)
        custom_specs = [
            {"name": s.name, "description": s.description}
            for s in self.custom_tools.get_scoped_specs(conv.conversation_id)
        ]
        return {
            "ok": True,
            "conversation_id": conv.conversation_id,
            "workspace_root": str(sb.workspace_root),
            "host_native": self.host_native,
            "gpu_constellation_workers": n_workers,
            "worker_models": w_models,
            "fast_apply_active": bool(os.environ.get("CLOVER_FAST_APPLY_ENDPOINT")),
            "features": features,
            "active_feature": active_feat,
            "context_md": ctx_md,
            "todo_md": todo_md,
            "files": files,
            "git_badges": badges,
            "diff_summary": diff_sum,
            "custom_tools": custom_specs,
        }

    def _dispatch_brain_fn(self, req: BrainStepRequest) -> BrainStepResponse:
        tail = req.encoded_goal.split("User Request:")[-1].strip().lower()
        if any(tail.startswith(p) for p in ("/math ", "/forecast ", "/pi", "/ast ")):
            return _local_0b_fallback_brain(req)
        with self._brain_fn_lock:
            primary_fn = self._active_brain_fn
            sec_fn = self._secondary_brain_fn
            self._rr_counter += 1
            idx = self._rr_counter
        if not self.host_native and bool(self.ssh_mgr._tunnel_argv):
            if not self.ssh_mgr.check_tunnel_health():
                raise RuntimeError(
                    "SSH tunnel to remote GPU host is reconnecting — check network or click Host Status to reconnect."
                )
        if sec_fn is not None and primary_fn is not _local_0b_fallback_brain and self.secondary_ssh_mgr.check_tunnel_health():
            chosen = primary_fn if (idx % 2 == 1) else sec_fn
            resp = chosen(req)
            return BrainStepResponse(
                model_id=resp.model_id,
                tool_calls=resp.tool_calls,
                final_answer=resp.final_answer,
                decode_tok_s=resp.decode_tok_s,
                parallel_instances=2,
                parse_errors=resp.parse_errors,
            )
        return primary_fn(req)

    def _preferred_sense_mgr(self) -> SSHHostManager | None:
        """Route See/Hear/Speak senses to Secondary GPU Host first for zero stream contention on Primary Brain!"""
        if self.secondary_ssh_mgr.check_tunnel_health():
            return self.secondary_ssh_mgr
        if self.ssh_mgr.check_tunnel_health():
            return self.ssh_mgr
        return None

    def _invoke_sense(self, sense_op: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Invoke warm local Host Sense Daemon (`:8794`) when Host-Native, else SSH sense tunnel."""
        if self._local_sense_port > 0:
            hdrs = {"Content-Type": "application/json"}
            if self._local_sense_key:
                hdrs["X-Clover-Sense-Key"] = self._local_sense_key
            req = urllib.request.Request(
                f"http://127.0.0.1:{self._local_sense_port}/sense",
                data=json.dumps({"op": sense_op, "payload": payload}).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                out = json.loads(resp.read().decode("utf-8"))
                if out.get("ok"):
                    return out
        mgr = self._preferred_sense_mgr()
        if mgr is not None:
            return mgr.invoke_remote_sense(sense_op, payload)
        return None

    def get_combined_host_status(self) -> dict[str, Any]:
        if self.host_native:
            with self._brain_fn_lock:
                n_w = len(self._worker_brain_fns) or 1
            return {
                "phase": "ready",
                "step_index": 4,
                "steps_total": 4,
                "progress_pct": 100,
                "connected": True,
                "host_native": True,
                "selected_brain_model": os.environ.get("CLOVER_SELECTED_MODEL", "clover-35b-a3b"),
                "constellation_workers": n_w,
                "message": f"Host-Native Clover Engine Active ({n_w} GPU Brain Worker(s))",
                "hardware": {
                    "hostname": os.uname().nodename if hasattr(os, "uname") else "clover-host",
                    "cpu_cores": os.cpu_count() or 1,
                },
            }
        prim = self.ssh_mgr.get_status_snapshot()
        sec = self.secondary_ssh_mgr.get_status_snapshot()
        prim["secondary_host"] = sec if sec.get("connected") or sec.get("phase") == "provisioning" else None
        prim["federated_gpu_hosts"] = int(bool(prim.get("connected"))) + int(bool(sec.get("connected")))
        prim["relay_mode_active"] = bool(self.active_relay_config is not None)
        return prim

    def close(self) -> None:
        with self._conv_lock:
            pending_paused = list(self._paused_brains.values())
            self._paused_brains.clear()
        for p_brain, p_cleanup in pending_paused:
            if p_cleanup is not None:
                try:
                    p_cleanup({"status": "CLOSED"})
                except Exception:
                    pass
            try:
                p_brain.close()
            except Exception:
                pass
        for mp in self._mounted_procs:
            try:
                mp.terminate()
            except Exception:
                pass
        self._mounted_procs.clear()
        self.ssh_mgr.close()
        self.secondary_ssh_mgr.close()
        self.brain.close()
        self.metrics.close()

    # --- Conversation management ---
    def get_or_create_conversation(self, conversation_id: str = "") -> ConversationThread:
        with self._conv_lock:
            if conversation_id and conversation_id in self._conversations:
                self._active_conv_id = conversation_id
                return self._conversations[conversation_id]
            if not conversation_id and self._active_conv_id in self._conversations:
                return self._conversations[self._active_conv_id]
            cid = conversation_id or f"conv_{secrets.token_hex(6)}"
            if len(self._conversations) >= MAX_CONVERSATIONS:
                oldest = min(self._conversations.values(), key=lambda c: c.updated_at)
                del self._conversations[oldest.conversation_id]
            conv = ConversationThread(conversation_id=cid)
            self._conversations[cid] = conv
            self._active_conv_id = cid
            return conv

    def create_new_conversation(self, title: str = "New Conversation") -> dict[str, Any]:
        with self._conv_lock:
            cid = f"conv_{secrets.token_hex(6)}"
            if len(self._conversations) >= MAX_CONVERSATIONS:
                oldest = min(self._conversations.values(), key=lambda c: c.updated_at)
                del self._conversations[oldest.conversation_id]
            conv = ConversationThread(conversation_id=cid, title=title[:80] or "New Conversation")
            self._conversations[cid] = conv
            self._active_conv_id = cid
            return conv.full_dict()

    def list_conversations(self) -> dict[str, Any]:
        with self._conv_lock:
            items = sorted(self._conversations.values(), key=lambda c: -c.updated_at)
            active = self._conversations.get(self._active_conv_id)
            return {
                "active_conversation_id": self._active_conv_id,
                "conversations": [c.summary_dict() for c in items],
                "active_conversation": active.full_dict() if active else None,
            }

    def clear_conversation(self, conversation_id: str = "") -> dict[str, Any]:
        with self._conv_lock:
            cid = conversation_id or self._active_conv_id
            conv = ConversationThread(conversation_id=cid)
            self._conversations[cid] = conv
            self._active_conv_id = cid
            return conv.full_dict()

    # --- SSH Host Connection ---
    def connect_ssh_host(
        self,
        raw_ssh: str,
        *,
        key_name: str = "",
        event_cb: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        with self._brain_fn_lock:
            self._active_brain_fn = _local_0b_fallback_brain
            self._active_model_supports_vision = False

        def _forward_ev(ev: dict[str, Any]) -> None:
            if event_cb is not None:
                event_cb(ev)
            else:
                self.jobs.publish(ev)

        res = self.ssh_mgr.provision_and_connect_sync(
            raw_ssh, key_name=key_name, event_cb=_forward_ev, cancel_event=cancel_event
        )
        snap = res["status"]
        endpoint = str(snap["local_tunnel_endpoint"])
        model_id = str(snap.get("selected_brain_model") or "clover-35b-a3b")
        api_key = self.ssh_mgr.remote_api_key
        m_low = model_id.lower()
        supports_vis = any(tag in m_low for tag in ("27b", "vl", "omni", "vision"))
        enable_openui = any(tag in m_low for tag in ("27b", "35b", "32b", "120b"))
        new_fn = make_http_hg_brain_callable(
            endpoint,
            model_id=model_id,
            api_key=api_key,
            timeout_sec=300.0,
            supports_vision=supports_vis,
            enable_openui_hint=enable_openui,
        )
        worker_eps = list(snap.get("local_worker_endpoints") or [])
        w_fns = [
            make_http_hg_brain_callable(
                wep,
                model_id=model_id,
                api_key=api_key,
                timeout_sec=300.0,
                supports_vision=supports_vis,
                enable_openui_hint=enable_openui,
                pinned_gpu_worker=idx,
            )
            for idx, wep in enumerate(worker_eps)
        ]
        with self._brain_fn_lock:
            self._active_brain_fn = new_fn
            self._worker_brain_fns = w_fns
            self._active_model_supports_vision = supports_vis
        telemetry = self.metrics.summary()
        combined = self.get_combined_host_status()
        self.jobs.publish({"type": "HOST_STATUS", "status": combined})
        return {**res, "status": combined, "telemetry": telemetry}

    def connect_secondary_ssh_host(
        self,
        raw_ssh: str,
        *,
        key_name: str = "",
        event_cb: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        with self._brain_fn_lock:
            self._secondary_brain_fn = None

        def _forward_ev(ev: dict[str, Any]) -> None:
            if event_cb is not None:
                event_cb(ev)
            else:
                self.jobs.publish(ev)

        res = self.secondary_ssh_mgr.provision_and_connect_sync(
            raw_ssh, key_name=key_name, event_cb=_forward_ev, cancel_event=cancel_event
        )
        snap = res["status"]
        endpoint = str(snap["local_tunnel_endpoint"])
        model_id = str(snap.get("selected_brain_model") or "clover-35b-a3b")
        api_key = self.secondary_ssh_mgr.remote_api_key
        m_low = model_id.lower()
        supports_vis = any(tag in m_low for tag in ("27b", "vl", "omni", "vision"))
        enable_openui = any(tag in m_low for tag in ("27b", "35b", "32b", "120b"))
        sec_fn = make_http_hg_brain_callable(
            endpoint,
            model_id=model_id,
            api_key=api_key,
            timeout_sec=120.0,
            supports_vision=supports_vis,
            enable_openui_hint=enable_openui,
        )
        with self._brain_fn_lock:
            self._secondary_brain_fn = sec_fn
        telemetry = self.metrics.summary()
        combined = self.get_combined_host_status()
        self.jobs.publish({"type": "HOST_STATUS", "status": combined})
        return {**res, "status": combined, "telemetry": telemetry}

    def _port_and_mount_hf_model(self, hf_repo_id: str, role: str = "coder", gpu_index: int = 2) -> dict[str, Any]:
        """Convert an open Hugging Face model to Clover HG4 and mount a live CUDA worker on `gpu_index`."""
        clean_repo = hf_repo_id.strip()
        if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", clean_repo):
            return {"ok": False, "error": f"Invalid Hugging Face repo_id: {hf_repo_id!r}"}
        serve_script = Path(__file__).resolve().parents[1] / "src" / "tools" / "clover_hg_serve.py"
        if not serve_script.is_file():
            return {"ok": False, "error": f"clover_hg_serve.py not found at {serve_script}"}
        import socket as _sock
        with _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = int(s.getsockname()[1])

        cache_dir = os.environ.get("CLOVER_HG_CACHE") or ("/workspace/hg-cache" if Path("/workspace/hg-cache").is_dir() else str(self.state_root / "hg-cache"))
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": str(max(0, int(gpu_index))),
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
        proc = subprocess.Popen(
            [sys.executable, "-u", str(serve_script), "--model", clean_repo, "--cache-dir", cache_dir, "--host", "127.0.0.1", "--port", str(free_port)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        self._mounted_procs.append(proc)
        for _ in range(180):
            if proc.poll() is not None:
                return {"ok": False, "error": f"Worker exited with code {proc.returncode} while mounting {clean_repo}"}
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{free_port}/v1/models", timeout=2.0) as rm:
                    if rm.status == 200:
                        break
            except Exception:
                time.sleep(1.0)
        else:
            return {"ok": False, "error": f"Timed out waiting for {clean_repo} HG4 worker on port {free_port}"}

        endpoint = f"http://127.0.0.1:{free_port}/v1/chat/completions"
        if role == "fast_apply":
            os.environ["CLOVER_FAST_APPLY_ENDPOINT"] = endpoint
            os.environ["CLOVER_FAST_APPLY_MODEL"] = clean_repo
        else:
            new_fn = make_http_hg_brain_callable(
                endpoint,
                model_id=clean_repo,
                timeout_sec=300.0,
                pinned_gpu_worker=int(gpu_index),
            )
            with self._brain_fn_lock:
                if int(gpu_index) < len(self._worker_brain_fns):
                    self._worker_brain_fns[int(gpu_index)] = new_fn
                    if int(gpu_index) < len(self._worker_model_ids):
                        self._worker_model_ids[int(gpu_index)] = clean_repo
                else:
                    self._worker_brain_fns.append(new_fn)
                    self._worker_model_ids.append(clean_repo)
        return {
            "ok": True,
            "hf_repo_id": clean_repo,
            "role": role,
            "gpu_index": int(gpu_index),
            "port": free_port,
            "status": "mounted_hg4_ready",
        }

    def _run_subagent(self, role: str, prompt: str, sandbox: AgentSandboxRunner) -> dict[str, Any]:
        """Run an isolated subagent (`research`, `coder` on GPU 2, or independent `critic_debate` on GPU 1 / external API)."""
        with self._brain_fn_lock:
            workers = list(self._worker_brain_fns)
            w_mids = list(self._worker_model_ids)
            prim = self._active_brain_fn

        if role == "critic_debate":
            # Independent Peer Critic (`Opus #5`): receives ONLY prompt + current git diff (zero executor CoT!).
            diff_snap = self.get_workspace_diff().get("diff", "")[:12000]
            critic_prompt = (
                "You are an independent adversarial code & logic reviewer (Opus-style peer critic).\n"
                "Inspect the objective and workspace git diff below. List ONLY concrete bugs, edge-case failures, "
                "or missing requirements; if everything is sound and complete, reply 'LGTM: verified clean.'\n\n"
                f"Objective / Context:\n{prompt}\n\n"
                f"Current Workspace Git Diff:\n```diff\n{diff_snap or '(no git diff yet)'}\n```"
            )
            # Use external Anthropic/OpenAI frontier reviewer if configured, else independent GPU 1 worker!
            ext_url = os.environ.get("CLOVER_CRITIC_API_URL", "").strip()
            ext_key = os.environ.get("CLOVER_CRITIC_API_KEY", "").strip()
            ext_mod = os.environ.get("CLOVER_CRITIC_MODEL", "").strip()
            if ext_url and ext_key and ext_mod:
                chosen_fn = make_http_hg_brain_callable(ext_url, model_id=ext_mod, api_key=ext_key, timeout_sec=90.0)
                used_lbl = ext_mod
            elif len(workers) >= 2:
                chosen_fn = workers[1]
                used_lbl = w_mids[1] if len(w_mids) > 1 else "gpu1-peer-critic"
            else:
                chosen_fn = prim
                used_lbl = "peer-critic"
            sub_b = CloverCoordinatorBrain(brain_fn=chosen_fn, metrics=self.metrics, max_cycles=2, scoped_tape_per_task=True)
            try:
                r = sub_b.run_task(f"critic_{secrets.token_hex(3)}", critic_prompt)
                return {"ok": True, "role": role, "reviewer_model": used_lbl, "verdict": r.get("final_answer", "")}
            finally:
                sub_b.close()

        # Select specialist worker (`GPU 2` Coder Specialist for `role == 'coder'`, `GPU 0` for `research`)
        if role == "coder" and len(workers) >= 3:
            chosen_fn = workers[2]
            used_lbl = w_mids[2] if len(w_mids) > 2 else "gpu2-coder-specialist"
        elif workers:
            chosen_fn = workers[0]
            used_lbl = w_mids[0] if w_mids else "gpu0-brain"
        else:
            chosen_fn = prim
            used_lbl = "local-brain"

        sub_b = CloverCoordinatorBrain(
            brain_fn=chosen_fn,
            metrics=self.metrics,
            max_cycles=8 if role == "coder" else 4,
            workspace_mirror_dir=sandbox.workspace_root,
            scoped_tape_per_task=True,
        )
        for sp in build_workspace_tool_specs(sandbox, custom_tools=self.custom_tools, builder_writes_preauthorized=True):
            if role == "research" and sp.name not in ("web_search_live", "web_fetch_live", "workspace_read_file", "workspace_search", "workspace_list_files", "clover_model_search_hf"):
                continue
            if sp.name == "clover_spawn_subagent":
                continue
            sub_b.register_tool(sp)
        try:
            r = sub_b.run_task(f"sub_{role}_{secrets.token_hex(3)}", prompt, human_approved=True)
            return {
                "ok": r.get("status") == "VERIFIED",
                "role": role,
                "specialist_model": used_lbl,
                "cycles": r.get("cycles", 1),
                "summary": r.get("final_answer", ""),
            }
        finally:
            sub_b.close()

    # --- Stateful Multi-Turn Solve & Resume ---
    def solve(
        self,
        goal: str,
        *,
        conversation_id: str = "",
        attachment_ids: list[str] | None = None,
        origin: str = "user",
        execution_mode: str = "ask",
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        conv = self.get_or_create_conversation(conversation_id)
        att_ids = [str(a) for a in (attachment_ids or []) if a]
        turn_attachments: list[AttachmentRecord] = []

        with self._conv_lock:
            for aid in att_ids:
                rec = conv.media_vault.get(aid) or self._staging_media.pop(aid, None)
                if rec is not None:
                    if len(conv.media_vault) >= MAX_MEDIA_PER_CONV and aid not in conv.media_vault:
                        oldest_aid = next(iter(conv.media_vault))
                        del conv.media_vault[oldest_aid]
                    conv.media_vault[aid] = rec
                    turn_attachments.append(rec)

            history_msgs: list[dict[str, str]] = []
            prior_turns = conv.turns[-16:]
            if len(conv.turns) > 16:
                older = conv.turns[:-16]
                summary_bits = [
                    f"{t['role']}: {str(t.get('text', ''))[:120]}" for t in older[-10:] if t.get("text")
                ]
                if summary_bits:
                    history_msgs.append(
                        {"role": "user", "content": "[Earlier conversation summary]:\n" + "\n".join(summary_bits)}
                    )
            for pt in prior_turns:
                role = pt.get("role", "user")
                txt = str(pt.get("prompt_context") or pt.get("text") or "").strip()
                if role in ("user", "assistant") and txt:
                    history_msgs.append({"role": role, "content": txt})

            grounding_sources: list[str] = [
                rec.build_prompt_context() for rec in conv.media_vault.values()
            ]
            for pt in prior_turns:
                if pt.get("text"):
                    grounding_sources.append(str(pt["text"]))

        clean_goal = goal.strip()
        if not clean_goal and turn_attachments:
            clean_goal = "Analyze the attached file(s) and summarize the key facts and figures."

        if turn_attachments:
            att_ctx = "\n\n".join(r.build_prompt_context() for r in turn_attachments)
            effective_goal = f"{att_ctx}\n\nUser Request: {clean_goal}"
        else:
            effective_goal = clean_goal

        multimodal_imgs: list[dict[str, str]] = [
            {"mime": r.mime, "data_base64": r.preview_b64, "label": r.filename}
            for r in turn_attachments
            if r.kind == "image" and r.preview_b64
        ]

        task_id = f"ui-{int(time.time() * 1000)}-{secrets.token_hex(3)}"

        def _bridge_ev(ev: dict[str, Any]) -> None:
            if event_cb is not None:
                event_cb({"conversation_id": conv.conversation_id, **ev})
            else:
                self.jobs.publish({"conversation_id": conv.conversation_id, **ev})

        is_auto = str(execution_mode or "ask").strip().lower() == "auto"
        pr_grant_from_user = bool(
            is_auto
            and re.search(
                r"(?i)\b(?:raise|open|create|submit)\s+(?:a\s+|the\s+)?(?:draft\s+)?(?:pr|pull\s+request)\b",
                clean_goal,
            )
        )
        sandbox = self.get_project_sandbox("project")
        sandbox.guard.allow_cloned_repo_tests = is_auto
        sandbox.guard.allow_new_tests = is_auto or bool(
            re.search(
                r"(?i)\b(?:add|create|write|include)\b[^\n.;]{0,90}\b(?:regression\s+|unit\s+|new\s+)?tests?\b",
                clean_goal,
            )
        )
        has_ws_files = any(
            (p.is_file() or p.is_dir())
            and p.relative_to(sandbox.workspace_root).parts[0] not in (".clover", ".venv", ".home", ".tmp", ".git")
            for p in sandbox.workspace_root.iterdir()
        )
        has_media_sources = bool(turn_attachments or conv.media_vault)
        turn_intent = classify_turn_intent_0b(
            effective_goal,
            has_grounding_sources=has_media_sources,
            has_active_rule=False,
            has_workspace_files=has_ws_files,
        )
        prev_feat = next((str(t.get("feature_slug") or "") for t in reversed(conv.turns) if t.get("feature_slug")), "")
        is_short_followup = bool(
            prev_feat
            and re.search(
                r"(?i)^\s*(?:continue|proceed|go\s+ahead|keep\s+going|finish|resume|do\s+it|looks\s+(?:good|great)|yes|ok|okay)\b"
                r"|(?i:\b(?:raise|open|submit|create)\s+(?:a\s+|the\s+)?(?:pr|pull\s+request)\b)",
                clean_goal,
            )
        )
        if is_short_followup and turn_intent == "direct_conversational":
            turn_intent = "real_work_agentic"

        # Feature-scoped context.md & todo.md ONLY for real feature work (`real_work_agentic`);
        # pass-by conversations (`primes under 50?`, `/math`, Q&A) create ZERO context/todo files!
        if turn_intent == "real_work_agentic":
            feature_slug = prev_feat if is_short_followup else derive_feature_slug_0b(clean_goal, self.list_feature_slugs())
        else:
            feature_slug = ""

        with self._brain_fn_lock:
            worker_fns = list(self._worker_brain_fns)
            worker_mids = list(self._worker_model_ids)
            primary_fn = self._active_brain_fn

        # Choose-Once Specialist Routing (`Opus #5`): pin coding/repo tasks to GPU 2 Specialist when available!
        is_coding_swe = bool(
            turn_intent == "real_work_agentic"
            and (
                is_short_followup
                or re.search(
                    r"(?i)(?:github\.com/|\b(?:clone|git|issue|pr|pull\s+request|pytest|bug|fix|build|app|website|script|code|function|class)\b|\.[A-Za-z]{1,5}\b)",
                    clean_goal,
                )
            )
        )
        pref_worker = 0
        if is_coding_swe and len(worker_fns) >= 3:
            # Prefer GPU 2 if it hosts a dedicated Coder model (or distribute to GPU 2 SWE slot)
            pref_worker = 2

        sub_cb = lambda r_role, r_prompt: self._run_subagent(r_role, r_prompt, sandbox)
        mount_cb = lambda repo_id, m_role, g_idx: self._port_and_mount_hf_model(repo_id, m_role, g_idx)

        paused_entry: tuple[CloverCoordinatorBrain, Callable[[dict[str, Any]], None] | None] | None = None
        if len(worker_fns) >= 2 and primary_fn is not _local_0b_fallback_brain and turn_intent == "real_work_agentic":
            constellation = MultiAgentConstellation(
                primary_brain_fn=self._dispatch_brain_fn,
                worker_brain_fns=worker_fns,
                metrics=self.metrics,
                state_root=sandbox.state_root,
                max_cycles_per_worker=48 if is_auto else 16,
            )
            keep_open_for_pause = False
            try:
                result = constellation.run_constellation_task(
                    feature_slug or task_id,
                    effective_goal,
                    sandbox=sandbox,
                    custom_tools=self.custom_tools,
                    scope_id=conv.conversation_id,
                    feature_slug=feature_slug,
                    persist_task_files=bool(feature_slug),
                    conversation_history=history_msgs,
                    grounding_sources=grounding_sources if has_media_sources else (),
                    multimodal_images=multimodal_imgs,
                    preferred_worker_idx=pref_worker,
                    human_approved=is_auto,
                    pr_auto_approved=pr_grant_from_user,
                    subagent_runner_cb=sub_cb,
                    model_mount_cb=mount_cb,
                    event_cb=_bridge_ev,
                )
                p_id = str(result.get("pause_id") or "")
                if p_id and p_id in constellation.paused_brains:
                    keep_open_for_pause = True
                    orig_brain, orig_cleanup = constellation.paused_brains[p_id]

                    def _cleanup_and_close(
                        resumed: dict[str, Any],
                        _cb: Callable[[dict[str, Any]], None] | None = orig_cleanup,
                        _c: MultiAgentConstellation = constellation,
                    ) -> None:
                        try:
                            if _cb is not None:
                                _cb(resumed)
                        finally:
                            _c.todo_store.close()
                            _c.todo_meta.close()

                    paused_entry = (orig_brain, _cleanup_and_close)
            finally:
                if not keep_open_for_pause:
                    constellation.todo_store.close()
                    constellation.todo_meta.close()
        else:
            solve_brain = CloverCoordinatorBrain(
                brain_fn=self._dispatch_brain_fn,
                metrics=self.metrics,
                max_cycles=48 if is_auto else 16,
                context_dir=sandbox.state_root,
                workspace_mirror_dir=sandbox.workspace_root,
                scoped_tape_per_task=True,
            )
            for spec in build_workspace_tool_specs(
                sandbox,
                custom_tools=self.custom_tools,
                scope_id=conv.conversation_id,
                builder_writes_preauthorized=True,
                pr_auto_approved=pr_grant_from_user,
                subagent_runner_cb=sub_cb,
                model_mount_cb=mount_cb,
            ):
                solve_brain.register_tool(spec)
            try:
                result = solve_brain.run_task(
                    task_id,
                    effective_goal,
                    scope=conv.conversation_id,
                    human_approved=is_auto,
                    feature_slug=feature_slug,
                    persist_task_files=bool(feature_slug),
                    conversation_history=history_msgs,
                    grounding_sources=grounding_sources if has_media_sources else (),
                    multimodal_images=multimodal_imgs,
                    event_cb=_bridge_ev,
                )
                if result.get("pause_id"):
                    paused_entry = (solve_brain, lambda _r, _sb=solve_brain: _sb.close())
            finally:
                if paused_entry is None:
                    solve_brain.close()

        if not self.host_native and pr_grant_from_user:
            _fulfill_deferred_github_prs_locally(result)

        doc_summaries = [
            {
                "filename": r.filename,
                "pages": [
                    {
                        "page_index": p["page_index"],
                        "engine": p["engine"],
                        "preview": p["text"][:160],
                    }
                    for p in r.pages
                ]
                if r.pages
                else [
                    {
                        "page_index": 0,
                        "engine": r.engine_summary,
                        "preview": (r.extracted_text or r.visual_summary_0b)[:160],
                    }
                ],
            }
            for r in turn_attachments
            if r.kind != "audio"
        ]
        if doc_summaries:
            doc_surfaces = [s.to_dict() for s in auto_emit_openui_surfaces_0b([], doc_summaries=doc_summaries)]
            result["openui_surfaces"] = [*(result.get("openui_surfaces") or []), *doc_surfaces]

        # Auto-emit OpenUI Audio Prosody & Transcript card for any attached .wav audio file!
        for r in turn_attachments:
            if r.kind == "audio" and r.prosody:
                pr = r.prosody
                audio_surf = {
                    "surface_id": f"openui-audio-{r.attachment_id}",
                    "title": f"Audio Telemetry — {r.filename}",
                    "source": "0b_tool",
                    "root_id": "root",
                    "unresolved_refs": [],
                    "nodes": {
                        "root": {
                            "type": "Card",
                            "props": {
                                "title": f"Hear Sense — {r.filename}",
                                "subtitle": f"0B RAPT Prosody + {r.engine_summary}",
                                "children": ["kpis", "tr"],
                            },
                        },
                        "kpis": {"type": "Grid", "props": {"columns": 3, "children": ["k1", "k2", "k3"]}},
                        "k1": {
                            "type": "StatCard",
                            "props": {
                                "label": "Duration",
                                "value": f"{float(pr.get('duration_sec', 0.0)):.2f}s",
                                "delta": f"{int(pr.get('pause_count', 0))} pause(s)",
                                "tone": "verified",
                            },
                        },
                        "k2": {
                            "type": "StatCard",
                            "props": {
                                "label": "Median Pitch (F0)",
                                "value": f"{float(pr.get('f0_median_hz', 0.0)):.1f} Hz",
                                "delta": f"Voiced {float(pr.get('voiced_fraction', 0.0)) * 100:.0f}%",
                                "tone": "info",
                            },
                        },
                        "k3": {
                            "type": "StatCard",
                            "props": {
                                "label": "Loudness",
                                "value": f"{float(pr.get('rms_dbfs', -60.0)):.1f} dBFS",
                                "delta": "0B DSP",
                                "tone": "neutral",
                            },
                        },
                        "tr": {
                            "type": "Callout",
                            "props": {
                                "title": "Transcript",
                                "text": r.extracted_text or "(Connect SSH host for neural ASR transcript)",
                                "tone": "verified",
                            },
                        },
                    },
                }
                result["openui_surfaces"] = [*(result.get("openui_surfaces") or []), audio_surf]

        # Compute exact active 5-sense leaves (`see`, `hear`, `speak`, `act`, `judge`)
        senses_used: list[str] = ["judge"]
        if any(r.kind in ("image", "pdf", "html") for r in turn_attachments):
            senses_used.append("see")
        if any(r.kind == "audio" for r in turn_attachments):
            senses_used.append("hear")
        comps = set(result.get("components_used") or [])
        if comps & {
            "exact_bigint_math_0b",
            "conformal_forecast_0b",
            "solve_rational_linear_0b",
            "solve_finite_csp_0b",
            "inspect_code_ast_0b",
        }:
            senses_used.append("act")
        if result.get("spoken_summary"):
            senses_used.append("speak")
        result["senses_used"] = senses_used

        citations: list[dict[str, Any]] = []
        for r in turn_attachments:
            if r.kind == "pdf":
                for p in r.pages:
                    citations.append(
                        {
                            "attachment_id": r.attachment_id,
                            "filename": r.filename,
                            "label": f"p.{int(p['page_index']) + 1}",
                            "page_index": int(p["page_index"]),
                            "engine": p["engine"],
                        }
                    )
            elif r.kind == "image":
                citations.append(
                    {
                        "attachment_id": r.attachment_id,
                        "filename": r.filename,
                        "label": f"{r.filename} ({len(r.regions)} boxes)",
                        "page_index": 0,
                        "engine": r.engine_summary,
                    }
                )
        result["citations"] = citations
        result["conversation_id"] = conv.conversation_id

        _, diff_sum_after = self._collect_git_decorations(sandbox) if turn_intent == "real_work_agentic" else ({}, {"files_changed": 0, "insertions": 0, "deletions": 0})
        result["diff_summary"] = diff_sum_after

        with self._conv_lock:
            if conv.title == "New Conversation" and clean_goal:
                conv.title = clean_goal[:52] + ("…" if len(clean_goal) > 52 else "")
            conv.updated_at = time.time()
            conv.turns.append(
                {
                    "turn_id": f"u_{task_id}",
                    "role": "user",
                    "text": clean_goal,
                    "prompt_context": effective_goal,
                    "attachments": [r.to_client_dict(include_preview=True) for r in turn_attachments],
                    "ts": round(time.time(), 3),
                }
            )
            conv.turns.append(
                {
                    "turn_id": f"a_{task_id}",
                    "role": "assistant",
                    "task_id": task_id,
                    "status": result["status"],
                    "text": result.get("final_answer", ""),
                    "cycles": result.get("cycles", 0),
                    "decode_tok_s": result.get("decode_tok_s", 0.0),
                    "model_ms": result.get("model_ms", 0.0),
                    "tool_ms": result.get("tool_ms", 0.0),
                    "wall_ms": result.get("wall_ms", 0.0),
                    "tools_invoked": result.get("tools_invoked", []),
                    "timeline_events": result.get("timeline_events", []),
                    "diff_summary": diff_sum_after,
                    "components_used": result.get("components_used", []),
                    "openui_surfaces": result.get("openui_surfaces", []),
                    "citations": citations,
                    "spoken_summary": result.get("spoken_summary", ""),
                    "pause_id": result.get("pause_id"),
                    "boundary": result.get("boundary"),
                    "feature_slug": result.get("feature_slug", ""),
                    "gpu_workers_used": result.get("gpu_workers_used", []),
                    "topology": result.get("topology", "A"),
                    "context_file": result.get("context_file", ""),
                    "todo_file": result.get("todo_file", ""),
                    "errors": result.get("errors", []),
                    "ts": round(time.time(), 3),
                }
            )
            if result.get("pause_id"):
                pid_str = str(result["pause_id"])
                self._pause_to_conv[pid_str] = conv.conversation_id
                if paused_entry is not None:
                    self._paused_brains[pid_str] = paused_entry

        telemetry = self.metrics.summary()
        return {
            "ok": True,
            "conversation_id": conv.conversation_id,
            "conversation_title": conv.title,
            "result": result,
            "workspace": self.get_workspace_snapshot(
                conv.conversation_id, feature=str(result.get("feature_slug") or "")
            ),
            "telemetry": telemetry,
        }

    def resume(
        self,
        pause_id: str,
        *,
        approved: bool,
        steered_goal: str = "",
        conversation_id: str = "",
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        with self._conv_lock:
            mapped_conv = self._pause_to_conv.get(pause_id)
            if mapped_conv is None:
                conv_id = conversation_id or self._active_conv_id
            else:
                if conversation_id and conversation_id != mapped_conv:
                    raise PermissionError(
                        f"pause_id {pause_id!r} belongs to conversation {mapped_conv!r}, not {conversation_id!r}"
                    )
                conv_id = self._pause_to_conv.pop(pause_id)
            target_brain, cleanup_cb = self._paused_brains.pop(pause_id, (self.brain, None))

        def _bridge_ev(ev: dict[str, Any]) -> None:
            if event_cb is not None:
                event_cb({"conversation_id": conv_id, **ev})
            else:
                self.jobs.publish({"conversation_id": conv_id, **ev})

        result = target_brain.resume_paused_task(
            pause_id,
            approved=approved,
            steered_goal=steered_goal,
            expected_scope=conv_id if mapped_conv is not None else None,
            event_cb=_bridge_ev,
        )
        if result.get("pause_id"):
            with self._conv_lock:
                self._paused_brains[str(result["pause_id"])] = (target_brain, cleanup_cb)
        elif cleanup_cb is not None:
            cleanup_cb(result)
        if not self.host_native and approved:
            _fulfill_deferred_github_prs_locally(result)
        result["conversation_id"] = conv_id

        conv = self.get_or_create_conversation(conv_id)
        with self._conv_lock:
            conv.updated_at = time.time()
            conv.turns.append(
                {
                    "turn_id": f"r_{int(time.time() * 1000)}",
                    "role": "assistant",
                    "task_id": result.get("task_id", ""),
                    "status": result["status"],
                    "text": result.get("final_answer", ""),
                    "cycles": result.get("cycles", 0),
                    "decode_tok_s": result.get("decode_tok_s", 0.0),
                    "model_ms": result.get("model_ms", 0.0),
                    "tool_ms": result.get("tool_ms", 0.0),
                    "wall_ms": result.get("wall_ms", 0.0),
                    "tools_invoked": result.get("tools_invoked", []),
                    "timeline_events": result.get("timeline_events", []),
                    "components_used": result.get("components_used", []),
                    "openui_surfaces": result.get("openui_surfaces", []),
                    "spoken_summary": result.get("spoken_summary", ""),
                    "pause_id": result.get("pause_id"),
                    "boundary": result.get("boundary"),
                    "errors": result.get("errors", []),
                    "ts": round(time.time(), 3),
                }
            )
            if result.get("pause_id"):
                self._pause_to_conv[str(result["pause_id"])] = conv.conversation_id

        telemetry = self.metrics.summary()
        return {"ok": True, "conversation_id": conv.conversation_id, "result": result, "telemetry": telemetry}

    # --- 5-Sense Inspection Endpoints ---
    def inspect_see_upload(
        self,
        filename: str,
        data_base64: str,
        *,
        conversation_id: str = "",
    ) -> dict[str, Any]:
        raw = base64.b64decode(data_base64, validate=True)
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError("Uploaded file exceeds 25 MiB limit")

        att_id = f"att_{int(time.time() * 1000)}_{secrets.token_hex(3)}"
        ext = Path(filename).suffix.lower()
        conv = self.get_or_create_conversation(conversation_id) if conversation_id else None

        def _store(rec: AttachmentRecord) -> dict[str, Any]:
            with self._conv_lock:
                target_conv = conv or self._conversations.get(self._active_conv_id)
                if target_conv is not None:
                    if len(target_conv.media_vault) >= MAX_MEDIA_PER_CONV:
                        oldest_k = next(iter(target_conv.media_vault))
                        del target_conv.media_vault[oldest_k]
                    target_conv.media_vault[rec.attachment_id] = rec
                else:
                    self._staging_media[rec.attachment_id] = rec
            return {"ok": True, **rec.to_client_dict(include_preview=True)}

        if ext == ".wav" or (len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"):
            pcm, sr = read_wav_pcm_0b(raw)
            prosody = extract_neutral_prosody_telemetry_0b(pcm, sr)
            transcript = ""
            eng = "0b_rapt_prosody"
            if self._local_sense_port > 0 or self._preferred_sense_mgr() is not None:
                self.jobs.publish(
                    {
                        "type": "SENSE_PROGRESS",
                        "sense": "hear_wav_asr",
                        "message": f"Transcribing {filename} via warm Ear sense...",
                    }
                )
                rem = self._invoke_sense("hear", {"wav_base64": data_base64})
                if rem:
                    transcript = str(rem.get("transcript", "")).strip()
                    eng = f"0b_rapt+{rem.get('converter_id', 'asr')}"
            summary_txt = (
                transcript
                if transcript
                else f"Audio {prosody.get('duration_sec', 0):.2f}s, median F0={prosody.get('f0_median_hz', 0):.1f} Hz (connect SSH host for ASR transcript)."
            )
            rec = AttachmentRecord(
                attachment_id=att_id,
                filename=filename,
                kind="audio",
                mime="audio/wav",
                engine_summary=eng,
                extracted_text=summary_txt,
                prosody=prosody,
            )
            return _store(rec)

        if ext in (".html", ".htm"):
            nodes = parse_html_interactive_tree_0b(raw.decode("utf-8", errors="replace"))
            summary_lines = [f"[{n['tag']}] {n['label']} bbox={n['bbox']}" for n in nodes[:50]]
            rec = AttachmentRecord(
                attachment_id=att_id,
                filename=filename,
                kind="html",
                mime="text/html",
                engine_summary="dom_0b",
                extracted_text="\n".join(summary_lines),
            )
            return _store(rec)

        if ext == ".pdf" or raw[:4] == b"%PDF":
            pdf_res = extract_pdf_with_mojibake_gate_0b(raw)
            pages_raw = pdf_res["pages"]
            ocr_needed = [int(p["page_index"]) for p in pages_raw if p["quality_status"] != "CLEAN_0B"]
            ocr_map: dict[str, str] = {}
            ocr_conv_id = ""

            if ocr_needed and (self._local_sense_port > 0 or self._preferred_sense_mgr() is not None):
                self.jobs.publish(
                    {
                        "type": "SENSE_PROGRESS",
                        "sense": "see_pdf_ocr",
                        "message": f"Running GPU OCR on {len(ocr_needed)} scanned PDF page(s)...",
                    }
                )
                ocr_out = self._invoke_sense(
                    "see_ocr",
                    {"file_base64": data_base64, "page_indices": ocr_needed},
                ) or {}
                ocr_conv_id = str(ocr_out.get("converter_id", "remote_ocr"))
                if isinstance(ocr_out.get("pages"), dict):
                    ocr_map = {str(k): str(v) for k, v in ocr_out["pages"].items()}
                elif len(ocr_needed) == 1 and "text" in ocr_out:
                    ocr_map[str(ocr_needed[0])] = str(ocr_out["text"])

            pages_structured: list[dict[str, Any]] = []
            texts: list[str] = []
            engines: set[str] = set()
            for p in pages_raw:
                pidx = int(p["page_index"])
                if p["quality_status"] == "CLEAN_0B":
                    txt = str(p["text"])
                    eng = "0B Text (pypdf)"
                    engines.add("pypdf_0b")
                elif str(pidx) in ocr_map:
                    txt = ocr_map[str(pidx)]
                    eng = f"GPU OCR ({ocr_conv_id})"
                    engines.add(ocr_conv_id or "remote_ocr")
                else:
                    txt = f"[Page {pidx + 1} is scanned ({p['quality_reason']}); connect an SSH GPU/CPU host for OCR]"
                    eng = "Needs OCR Host"
                    engines.add("blocked_needs_ocr")
                pages_structured.append(
                    {
                        "page_index": pidx,
                        "page_num": pidx + 1,
                        "engine": eng,
                        "quality_status": p["quality_status"],
                        "text": txt,
                    }
                )
                if txt:
                    texts.append(txt)

            rec = AttachmentRecord(
                attachment_id=att_id,
                filename=filename,
                kind="pdf",
                mime="application/pdf",
                engine_summary="+".join(sorted(engines)),
                extracted_text="\n\n".join(texts),
                pages=pages_structured,
            )
            return _store(rec)

        pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        w, h = pil_img.size
        vis_summary, dom_colors = _describe_image_0b(pil_img)
        reg = detect_visual_regions_0b(pil_img)
        prev_mime, prev_b64 = _make_jpeg_preview_b64(pil_img)

        alpha_letters = "abcdefghijklmnopqrstuvwxyz"
        norm_regions: list[dict[str, Any]] = []
        for r_idx, r in enumerate(reg.get("regions", [])[:24]):
            x1, y1, x2, y2 = r["bbox"]
            bx = max(0, min(w, int(x1)))
            by = max(0, min(h, int(y1)))
            bw = max(1, min(w - bx, int(x2 - x1)))
            bh = max(1, min(h - by, int(y2 - y1)))
            slot = alpha_letters[r_idx] if r_idx < 26 else f"r{r_idx}"
            norm_regions.append(
                {
                    "id": f"box:{slot}",
                    "x": bx,
                    "y": by,
                    "w": bw,
                    "h": bh,
                    "score": float(r.get("peak_score", 0.0)),
                }
            )

        ocr_text = ""
        eng_summary = f"0b_regions(skip={reg['skipped_patch_ratio']:.0%})"
        if self._local_sense_port > 0 or self._preferred_sense_mgr() is not None:
            self.jobs.publish(
                {
                    "type": "SENSE_PROGRESS",
                    "sense": "see_image_ocr",
                    "message": f"Inspecting {filename} via warm Vision/OCR sense...",
                }
            )
            try:
                ocr_out = self._invoke_sense(
                    "see_ocr", {"file_base64": data_base64, "page_index": 0}
                ) or {}
                ocr_text = str(ocr_out.get("text", "")).strip()
                eng_summary = f"0b_regions(skip={reg['skipped_patch_ratio']:.0%})+{ocr_out.get('converter_id')}"
            except Exception as exc:
                eng_summary = f"0b_regions_only(ocr_warn:{str(exc)[:40]})"

        extracted = ocr_text if ocr_text else f"Visual image {vis_summary}, {len(norm_regions)} salient region(s) detected."
        rec = AttachmentRecord(
            attachment_id=att_id,
            filename=filename,
            kind="image",
            mime=prev_mime,
            engine_summary=eng_summary,
            extracted_text=extracted,
            width=w,
            height=h,
            skipped_patch_ratio=float(reg["skipped_patch_ratio"]),
            visual_summary_0b=vis_summary,
            dominant_colors=dom_colors,
            regions=norm_regions,
            preview_b64=prev_b64,
        )
        return _store(rec)

    def inspect_hear_upload(self, wav_base64: str) -> dict[str, Any]:
        raw = base64.b64decode(wav_base64, validate=True)
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError("WAV upload exceeds 25 MiB limit")
        pcm, sr = read_wav_pcm_0b(raw)
        prosody = extract_neutral_prosody_telemetry_0b(pcm, sr)
        rem = self._invoke_sense("hear", {"wav_base64": wav_base64})
        if rem is not None:
            return {
                "ok": True,
                "transcript": rem.get("transcript", ""),
                "converter_id": rem.get("converter_id", ""),
                "prosody": prosody,
            }
        return {
            "ok": True,
            "transcript": "",
            "converter_id": "0b_prosody_only",
            "prosody": prosody,
        }

    def synthesize_speak(self, text: str, *, plan_only: bool = False) -> dict[str, Any]:
        clauses = normalize_tts_text_0b(text, max_chunk_chars=135)
        neural_ready = bool(self._local_sense_port > 0 or self._preferred_sense_mgr() is not None)
        if plan_only:
            return {
                "ok": True,
                "clauses": clauses,
                "neural_tts_ready": neural_ready,
            }
        clean_clause = " ".join(clauses) if clauses else text.strip()
        rem = self._invoke_sense("speak", {"text": clean_clause}) if clean_clause else None
        if rem is not None and rem.get("wav_base64"):
            return {
                **rem,
                "clauses": clauses,
                "fallback_browser_tts": False,
            }
        return {
            "ok": True,
            "wav_base64": "",
            "fallback_browser_tts": True,
            "normalized_text": clean_clause,
            "clauses": clauses,
            "converter_id": "browser_web_speech_fallback",
        }


def _resolve_local_github_credentials() -> tuple[str, str]:
    """Obtain `(github_login, token)` from local Git Credential Manager without ever writing or forwarding secrets."""
    git_bin = shutil.which("git") or "git"
    cwd_dir = str(Path(__file__).resolve().parent)
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not tok:
        for cred_input in (
            "protocol=https\nhost=github.com\n\n",
            "protocol=https\nhost=github.com\npath=santhoshsathish94/clover-framework.git\n\n",
        ):
            p = subprocess.run(
                [git_bin, "-C", cwd_dir, "credential", "fill"],
                input=cred_input,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if p.returncode == 0 and "password=" in p.stdout:
                kv = dict(ln.split("=", 1) for ln in p.stdout.splitlines() if "=" in ln)
                tok = kv.get("password", "").strip()
                if tok:
                    break
    if not tok:
        raise RuntimeError("No local GitHub credential found via Git Credential Manager or GITHUB_TOKEN.")

    req = urllib.request.Request(
        "https://api.github.com/user",
        headers={
            "Authorization": f"Bearer {tok}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "CloverStudioLocalPR/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        user_obj = json.loads(resp.read().decode("utf-8"))
    login = str(user_obj.get("login") or "").strip()
    if not login:
        raise RuntimeError("Could not determine authenticated GitHub username.")
    return login, tok


def _gh_api_json(method: str, url: str, token: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "CloverStudioLocalPR/1.0",
    }
    if data is not None:
        hdrs["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            body = r.read().decode("utf-8")
            return int(r.status), (json.loads(body) if body.strip() else {})
    except urllib.error.HTTPError as he:
        err_body = he.read().decode("utf-8", errors="replace")
        try:
            return int(he.code), json.loads(err_body)
        except Exception:
            return int(he.code), {"message": err_body}


def _fulfill_deferred_github_prs_locally(result_dict: dict[str, Any]) -> None:
    """Publish any human-approved `workspace_github_create_pr` git bundle from `127.0.0.1` so zero tokens touch remote GPU hosts."""
    obs_list = result_dict.get("observations")
    if not isinstance(obs_list, list):
        return
    for obs in obs_list:
        if not isinstance(obs, dict) or obs.get("tool") != "workspace_github_create_pr":
            continue
        out = obs.get("output")
        if not isinstance(out, dict) or not out.get("deferred_local_publish"):
            continue
        bundle_b64 = str(out.pop("_bundle_b64", "") or "")
        if not bundle_b64:
            continue
        try:
            gh_login, gh_tok = _resolve_local_github_credentials()
            upstream_repo = str(out["upstream_repo"])
            up_owner, repo_name = upstream_repo.split("/", 1)
            head_branch = str(out["head_branch"])
            base_branch = str(out.get("base_branch") or "main")
            title = str(out["title"])
            body = str(out["body"])
            draft = bool(out.get("draft", False))

            push_repo = upstream_repo
            pr_head = head_branch
            if up_owner.lower() != gh_login.lower():
                push_repo = f"{gh_login}/{repo_name}"
                pr_head = f"{gh_login}:{head_branch}"
                st_f, _ = _gh_api_json("GET", f"https://api.github.com/repos/{push_repo}", gh_tok)
                if st_f != 200:
                    _gh_api_json("POST", f"https://api.github.com/repos/{upstream_repo}/forks", gh_tok, {})
                    for _ in range(15):
                        time.sleep(1.5)
                        st_chk, _ = _gh_api_json("GET", f"https://api.github.com/repos/{push_repo}", gh_tok)
                        if st_chk == 200:
                            break

            git_bin = shutil.which("git") or "git"
            with tempfile.TemporaryDirectory(prefix="clover_local_pr_") as tmp_s:
                tmp_p = Path(tmp_s)
                bundle_p = tmp_p / "pr.bundle"
                bundle_p.write_bytes(base64.b64decode(bundle_b64))
                bare_dir = tmp_p / "repo.git"

                cl_res = subprocess.run(
                    [
                        git_bin,
                        "clone",
                        "--bare",
                        "--filter=blob:none",
                        "--branch",
                        base_branch,
                        "--single-branch",
                        f"https://github.com/{upstream_repo}.git",
                        str(bare_dir),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                if cl_res.returncode != 0:
                    raise RuntimeError(f"git clone upstream failed: {cl_res.stderr or cl_res.stdout}")

                fe_res = subprocess.run(
                    [git_bin, f"--git-dir={bare_dir}", "fetch", str(bundle_p), f"HEAD:refs/heads/{head_branch}"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if fe_res.returncode != 0:
                    raise RuntimeError(f"git bundle fetch failed: {fe_res.stderr or fe_res.stdout}")

                basic_b64 = base64.b64encode(f"x-access-token:{gh_tok}".encode("utf-8")).decode("ascii")
                prev_cnt = int(os.environ.get("GIT_CONFIG_COUNT") or "0")
                push_env = {
                    **os.environ,
                    "GIT_TERMINAL_PROMPT": "0",
                    "GCM_INTERACTIVE": "never",
                    "GIT_CONFIG_COUNT": str(prev_cnt + 1),
                    f"GIT_CONFIG_KEY_{prev_cnt}": "http.https://github.com/.extraheader",
                    f"GIT_CONFIG_VALUE_{prev_cnt}": f"AUTHORIZATION: basic {basic_b64}",
                }
                pu_res = subprocess.run(
                    [
                        git_bin,
                        f"--git-dir={bare_dir}",
                        "-c",
                        "credential.helper=",
                        "push",
                        f"https://github.com/{push_repo}.git",
                        f"+refs/heads/{head_branch}:refs/heads/{head_branch}",
                    ],
                    env=push_env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if pu_res.returncode != 0:
                    err_clean = (pu_res.stderr or pu_res.stdout).replace(gh_tok, "[REDACTED]")
                    raise RuntimeError(f"git push to {push_repo} failed: {err_clean}")

            st_pr, pr_obj = _gh_api_json(
                "POST",
                f"https://api.github.com/repos/{upstream_repo}/pulls",
                gh_tok,
                {
                    "title": title,
                    "head": pr_head,
                    "base": base_branch,
                    "body": body,
                    "draft": draft,
                },
            )
            if st_pr == 422:
                st_ls, existing_prs = _gh_api_json(
                    "GET",
                    f"https://api.github.com/repos/{upstream_repo}/pulls?state=open&head={pr_head}",
                    gh_tok,
                )
                if st_ls == 200 and isinstance(existing_prs, list) and existing_prs:
                    pr_num_ex = existing_prs[0]["number"]
                    st_pr, pr_obj = _gh_api_json(
                        "PATCH",
                        f"https://api.github.com/repos/{upstream_repo}/pulls/{pr_num_ex}",
                        gh_tok,
                        {"title": title, "body": body},
                    )
            if st_pr not in (200, 201) or not isinstance(pr_obj, dict) or not pr_obj.get("html_url"):
                raise RuntimeError(f"GitHub PR API returned HTTP {st_pr}: {pr_obj}")

            pr_url = str(pr_obj["html_url"])
            out["deferred_local_publish"] = False
            out["pr_url"] = pr_url
            out["pr_number"] = pr_obj.get("number")
            out["fork_branch"] = pr_head
            ans = str(result_dict.get("final_answer") or "")
            if pr_url not in ans:
                result_dict["final_answer"] = (ans + f"\n\n**Pull Request Opened:** {pr_url}").strip()
        except Exception as exc:
            out["ok"] = False
            out["publish_error"] = str(exc)
            ans = str(result_dict.get("final_answer") or "")
            result_dict["final_answer"] = (ans + f"\n\n⚠ **Local PR Publish Error:** {exc}").strip()


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (`NaN`, `Infinity`, `-Infinity`) with `None` for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(x) for x in obj]
    return obj


def _json_safe_dumps(obj: Any) -> str:
    return json.dumps(_sanitize_for_json(obj), ensure_ascii=False, allow_nan=False, default=str)


def _is_loopback_origin(
    origin_or_host: str,
    *,
    allow_empty: bool = False,
    extra_allowed_hosts: frozenset[str] = frozenset(),
) -> bool:
    if not origin_or_host or not origin_or_host.strip():
        return allow_empty
    parsed = urlparse(origin_or_host if "://" in origin_or_host else f"http://{origin_or_host}")
    hostname = (parsed.hostname or "").lower()
    if hostname in ("127.0.0.1", "localhost", "::1"):
        return True
    return hostname in extra_allowed_hosts


class ScryptPasswordGate:
    """Zero-database server-side salted `scrypt` password gate + `HttpOnly` signed session cookie."""

    COOKIE_NAME = "clover_session"
    MAX_FAILED_TRIES = 5
    WINDOW_SECONDS = 600.0
    SESSION_TTL_SECONDS = 86400

    def __init__(
        self,
        *,
        salt: bytes,
        scrypt_digest: bytes,
        cookie_secret: bytes,
        allowed_hosts: frozenset[str] = frozenset(),
    ) -> None:
        self._salt = salt
        self._scrypt_digest = scrypt_digest
        self._cookie_secret = cookie_secret
        self.allowed_hosts = frozenset(h.strip().lower() for h in allowed_hosts if h.strip())
        self.unlock_csrf_nonce = secrets.token_urlsafe(24)
        self._lock = threading.Lock()
        self._failed_by_ip: dict[str, list[float]] = {}

    @staticmethod
    def derive_scrypt(password: str, salt: bytes) -> bytes:
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)

    @classmethod
    def create_config_dict(cls, password: str, allowed_hosts: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
        salt = secrets.token_bytes(16)
        digest = cls.derive_scrypt(password, salt)
        return {
            "kdf": "scrypt-n16384-r8-p1",
            "salt_hex": salt.hex(),
            "scrypt_hex": digest.hex(),
            "cookie_secret_hex": secrets.token_hex(32),
            "allowed_hosts": [h.strip().lower() for h in allowed_hosts if h.strip()],
        }

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> ScryptPasswordGate:
        return cls(
            salt=bytes.fromhex(str(cfg["salt_hex"])),
            scrypt_digest=bytes.fromhex(str(cfg["scrypt_hex"])),
            cookie_secret=bytes.fromhex(str(cfg["cookie_secret_hex"])),
            allowed_hosts=frozenset(str(x).lower() for x in (cfg.get("allowed_hosts") or [])),
        )

    @classmethod
    def from_env(cls) -> ScryptPasswordGate | None:
        cfg_file = os.environ.get("CLOVER_AUTH_CONFIG_FILE", "").strip()
        if not cfg_file:
            return None
        p = Path(cfg_file)
        if not p.is_file():
            raise FileNotFoundError(f"CLOVER_AUTH_CONFIG_FILE not found: {cfg_file}")
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def check_and_verify_password(self, password: str, client_ip: str) -> tuple[bool, str]:
        now = time.monotonic()
        ip_key = (client_ip or "unknown").strip()[:64]
        with self._lock:
            recent = [t for t in self._failed_by_ip.get(ip_key, []) if now - t < self.WINDOW_SECONDS]
            if len(recent) >= self.MAX_FAILED_TRIES:
                self._failed_by_ip[ip_key] = recent
                return False, "Too many failed attempts. Please wait 10 minutes before trying again."
        cand = self.derive_scrypt(password or "", self._salt)
        if hmac.compare_digest(cand, self._scrypt_digest):
            with self._lock:
                self._failed_by_ip.pop(ip_key, None)
            return True, ""
        with self._lock:
            recent2 = [t for t in self._failed_by_ip.get(ip_key, []) if now - t < self.WINDOW_SECONDS]
            recent2.append(now)
            self._failed_by_ip[ip_key] = recent2
        return False, "Incorrect password."

    def mint_session_token(self, *, now_unix: int | None = None) -> str:
        exp = int(time.time() if now_unix is None else now_unix) + self.SESSION_TTL_SECONDS
        sig = hmac.new(self._cookie_secret, f"clover_studio_v1:{exp}".encode("ascii"), hashlib.sha256).hexdigest()
        return f"{exp}.{sig}"

    def has_valid_cookie(self, cookie_header: str) -> bool:
        if not cookie_header:
            return False
        jar = http.cookies.SimpleCookie()
        try:
            jar.load(cookie_header)
        except Exception:
            return False
        morsel = jar.get(self.COOKIE_NAME)
        if morsel is None:
            return False
        raw = morsel.value.strip()
        if "." not in raw:
            return False
        exp_s, sig_s = raw.split(".", 1)
        if not exp_s.isdigit():
            return False
        exp = int(exp_s)
        if exp < int(time.time()):
            return False
        expected = hmac.new(self._cookie_secret, f"clover_studio_v1:{exp}".encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig_s, expected)


def _build_robo_clover_unlock_html(csp_nonce: str, unlock_csrf: str) -> bytes:
    """Botanical password gate page centered on Official Robo Clover (`/assets/robo-clover.png`), zero innerHTML."""
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="clover-unlock-token" content="{unlock_csrf}">
<title>Unlock Clover — 5-Sense AI System</title>
<style>
  :root {{
    --bg: #faf8f2; --surface: #fffefb; --ink: #132018; --muted: #596a5f;
    --line: #dfd8c8; --line-2: #c9c0ad; --accent: #1b5e46; --accent-hover: #124331;
    --serif: "Iowan Old Style", "Palatino Linotype", Georgia, serif;
    --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    min-height: 100dvh; display: grid; place-items: center; padding: 20px;
    background: var(--bg); color: var(--ink); font-family: var(--sans);
    background-image: radial-gradient(ellipse 80% 50% at 50% -10%, rgba(41, 122, 93, 0.08), transparent 70%);
  }}
  .card {{
    width: min(410px, 100%); background: var(--surface); border: 1px solid var(--line-2);
    border-radius: 20px; padding: 32px 28px 26px; display: flex; flex-direction: column;
    align-items: center; text-align: center; gap: 12px;
    box-shadow: 0 20px 48px -12px rgba(18, 32, 24, 0.11);
  }}
  .mascot {{
    width: 112px; height: 112px; object-fit: contain;
    filter: drop-shadow(0 8px 18px rgba(27, 94, 70, 0.14));
  }}
  h1 {{ font-family: var(--serif); font-size: 24px; font-weight: 650; letter-spacing: -0.01em; }}
  p {{ font-size: 13.8px; color: var(--muted); line-height: 1.55; max-width: 34ch; }}
  form {{ width: 100%; display: flex; flex-direction: column; gap: 10px; margin-top: 6px; }}
  input {{
    width: 100%; padding: 11px 14px; border-radius: 11px; border: 1px solid var(--line-2);
    background: var(--bg); color: var(--ink); font-size: 15px; outline: none;
  }}
  input:focus {{ border-color: var(--accent); box-shadow: 0 0 0 3px rgba(27, 94, 70, 0.12); }}
  button {{
    width: 100%; padding: 11px 16px; border-radius: 11px; border: none;
    background: var(--accent); color: #fffefb; font-size: 14.5px; font-weight: 650;
    cursor: pointer; transition: background 0.15s;
  }}
  button:hover {{ background: var(--accent-hover); }}
  button:disabled {{ opacity: 0.6; cursor: default; }}
  .err {{ font-size: 12.6px; color: #b91c1c; min-height: 18px; }}
  .back {{ font-size: 12.5px; color: var(--muted); text-decoration: none; margin-top: 2px; }}
  .back:hover {{ color: var(--accent); }}
</style>
</head>
<body>
  <main class="card">
    <img class="mascot" src="/assets/robo-clover.png" alt="Robo Clover">
    <h1>Try Clover</h1>
    <p>Enter your access password to open Clover AI System Studio.</p>
    <form id="unlock-form">
      <input id="inp-pw" type="password" placeholder="Access password" autocomplete="current-password" autofocus required>
      <button id="btn-go" type="submit">Unlock Clover →</button>
      <div id="err-msg" class="err" role="alert"></div>
    </form>
    <a class="back" href="https://cloverframework.com/">← Back to cloverframework.com</a>
  </main>
<script nonce="{csp_nonce}">
(function() {{
  const form = document.getElementById('unlock-form');
  const inp = document.getElementById('inp-pw');
  const btn = document.getElementById('btn-go');
  const err = document.getElementById('err-msg');
  const tok = document.querySelector('meta[name="clover-unlock-token"]').content;
  form.addEventListener('submit', async (ev) => {{
    ev.preventDefault();
    err.textContent = '';
    btn.disabled = true;
    btn.textContent = 'Verifying…';
    try {{
      const r = await fetch('/api/auth/unlock', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json', 'X-Clover-Unlock-Token': tok }},
        body: JSON.stringify({{ password: inp.value }}),
      }});
      const d = await r.json();
      if (!r.ok || !d.ok) {{
        err.textContent = d.error || 'Access denied.';
        btn.disabled = false;
        btn.textContent = 'Unlock Clover →';
        inp.select();
        return;
      }}
      window.location.reload();
    }} catch (e) {{
      err.textContent = 'Network error — please try again.';
      btn.disabled = false;
      btn.textContent = 'Unlock Clover →';
    }}
  }});
}})();
</script>
</body>
</html>"""
    return html.encode("utf-8")


def create_web_studio_server(
    runtime: CloverStudioRuntime,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    auth_gate: ScryptPasswordGate | None = None,
) -> ThreadingHTTPServer:
    effective_gate = auth_gate if auth_gate is not None else ScryptPasswordGate.from_env()
    extra_hosts = effective_gate.allowed_hosts if effective_gate is not None else frozenset()
    unlock_html_bytes = (
        _build_robo_clover_unlock_html(runtime.csp_nonce, effective_gate.unlock_csrf_nonce)
        if effective_gate is not None
        else b""
    )
    ui_template = UI_HTML_PATH.read_text(encoding="utf-8")
    rendered_html = (
        ui_template.replace("__CLOVER_CSRF_TOKEN__", runtime.csrf_token)
        .replace("__CLOVER_CSP_NONCE__", runtime.csp_nonce)
        .encode("utf-8")
    )
    robo_clover_bytes = b""
    if ROBO_CLOVER_LOCAL_PNG.is_file():
        robo_clover_bytes = ROBO_CLOVER_LOCAL_PNG.read_bytes()
    elif ROBO_CLOVER_MASTER_PNG.is_file():
        robo_clover_bytes = ROBO_CLOVER_MASTER_PNG.read_bytes()
    WORKLET_JS_BYTES = (
        b"class CloverCapture extends AudioWorkletProcessor {\n"
        b"  process(inputs) {\n"
        b"    if (inputs[0] && inputs[0][0]) this.port.postMessage(inputs[0][0].slice(0));\n"
        b"    return true;\n"
        b"  }\n"
        b"}\n"
        b"registerProcessor('clover-capture', CloverCapture);\n"
        b"registerProcessor('clover-live-duplex', CloverCapture);\n"
    )
    csp_header = (
        f"default-src 'self'; "
        f"script-src 'self' 'nonce-{runtime.csp_nonce}'; "
        f"style-src 'self' 'unsafe-inline'; "
        f"img-src 'self' data: blob:; "
        f"media-src 'self' data: blob:; "
        f"connect-src 'self'; "
        f"worker-src 'self' blob:; "
        f"object-src 'none'; "
        f"frame-src 'none'; "
        f"base-uri 'none'; "
        f"form-action 'none'; "
        f"frame-ancestors 'none'"
    )

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_security_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", csp_header)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = _json_safe_dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _client_ip(self) -> str:
            peer = str(self.client_address[0] if self.client_address else "")
            if peer in ("127.0.0.1", "::1"):
                cf_ip = self.headers.get("CF-Connecting-IP", "").strip()
                if cf_ip:
                    return cf_ip
                xff = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
                if xff:
                    return xff
            return peer or "unknown"

        def _is_https_request(self) -> bool:
            if self.headers.get("X-Forwarded-Proto", "").lower() == "https":
                return True
            return self.headers.get("Origin", "").lower().startswith("https://")

        def _has_daemon_bearer(self) -> bool:
            auth_hdr = self.headers.get("Authorization", "")
            return bool(
                auth_hdr.startswith("Bearer ")
                and secrets.compare_digest(auth_hdr[7:].strip(), runtime.daemon_token)
            )

        def _is_gate_unlocked(self) -> bool:
            if effective_gate is None:
                return True
            if self._has_daemon_bearer():
                return True
            return effective_gate.has_valid_cookie(self.headers.get("Cookie", ""))

        def _verify_local_security(self, *, require_csrf: bool, require_human: bool = False) -> bool:
            if not _is_loopback_origin(
                self.headers.get("Origin", ""), allow_empty=True, extra_allowed_hosts=extra_hosts
            ) or not _is_loopback_origin(
                self.headers.get("Host", ""), allow_empty=False, extra_allowed_hosts=extra_hosts
            ):
                self._send_json(403, {"ok": False, "error": "Loopback or authorized Host/Origin required"})
                return False

            has_daemon_bearer = self._has_daemon_bearer()
            csrf_hdr = self.headers.get("X-Clover-Token", "")
            has_valid_csrf = bool(csrf_hdr and secrets.compare_digest(csrf_hdr, runtime.csrf_token))
            human_hdr = self.headers.get("X-Clover-Human-Token", "")
            has_valid_human_hdr = bool(
                human_hdr and secrets.compare_digest(human_hdr, runtime.human_token)
            )

            if require_human:
                # Only an interactive browser session (`has_valid_csrf`) or human-authenticated relay (`has_daemon_bearer and has_valid_human_hdr`) can approve STOP_AND_ASK!
                if not (has_valid_csrf or (has_daemon_bearer and has_valid_human_hdr)):
                    self._send_json(
                        403,
                        {"ok": False, "error": "Human approval credential required for STOP_AND_ASK resume"},
                    )
                    return False
                return True

            if require_csrf and not (has_valid_csrf or has_daemon_bearer):
                self._send_json(403, {"ok": False, "error": "Invalid or missing X-Clover-Token"})
                return False
            return True

        def _relay_to_host(
            self,
            method: str,
            path_and_query: str,
            raw_body: bytes | None,
            relay_cfg: tuple[str, str, str],
            *,
            is_stream: bool = False,
            include_human_token: bool = False,
        ) -> None:
            upstream_base, d_tok, h_tok = relay_cfg
            u_parsed = urlparse(upstream_base)
            u_host = u_parsed.hostname or "127.0.0.1"
            u_port = u_parsed.port or 8080
            conn = http.client.HTTPConnection(u_host, u_port, timeout=75.0 if is_stream else 300.0)
            try:
                hdrs: dict[str, str] = {
                    "Host": f"{u_host}:{u_port}",
                    "Origin": f"http://{u_host}:{u_port}",
                    "Connection": "close",
                }
                if d_tok:
                    hdrs["Authorization"] = f"Bearer {d_tok}"
                if include_human_token and h_tok:
                    hdrs["X-Clover-Human-Token"] = h_tok
                if raw_body is not None:
                    hdrs["Content-Type"] = "application/json; charset=utf-8"
                    hdrs["Content-Length"] = str(len(raw_body))

                conn.request(method, path_and_query, body=raw_body, headers=hdrs)
                resp = conn.getresponse()
                if is_stream:
                    self.send_response(int(resp.status))
                    self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                    self._send_security_headers()
                    self.end_headers()
                    while True:
                        line = resp.readline(2 * 1024 * 1024)
                        if not line:
                            break
                        if b"deferred_local_publish" in line:
                            try:
                                ev_obj = json.loads(line.decode("utf-8"))
                                inner_res = (ev_obj.get("result") or {}).get("result")
                                if isinstance(inner_res, dict):
                                    _fulfill_deferred_github_prs_locally(inner_res)
                                    line = (_json_safe_dumps(ev_obj) + "\n").encode("utf-8")
                            except Exception:
                                pass
                        self.wfile.write(line)
                        self.wfile.flush()
                    return
                resp_bytes = resp.read(MAX_REQUEST_BYTES + 65536)
                if b"deferred_local_publish" in resp_bytes:
                    try:
                        j_obj = json.loads(resp_bytes.decode("utf-8"))
                        if isinstance(j_obj.get("result"), dict):
                            _fulfill_deferred_github_prs_locally(j_obj["result"])
                            resp_bytes = _json_safe_dumps(j_obj).encode("utf-8")
                    except Exception:
                        pass
                self.send_response(int(resp.status))
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(resp_bytes)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return
            finally:
                # Immediately close upstream socket when browser disconnects (`Opus Relay Test #3`)!
                conn.close()

        def _read_raw_checked_body(self) -> bytes | None:
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                self._send_json(413, {"ok": False, "error": "Chunked uploads unsupported; Content-Length required"})
                return None
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                return None
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send_json(413, {"ok": False, "error": "Payload exceeds 25 MiB limit"})
                return None
            return self.rfile.read(length) if length > 0 else b"{}"

        def _read_json_body(self) -> dict[str, Any] | None:
            raw = self._read_raw_checked_body()
            if raw is None:
                return None
            try:
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("JSON root must be an object")
                return obj
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return None

        def do_GET(self) -> None:
            if not self._verify_local_security(require_csrf=False):
                return
            parsed_u = urlparse(self.path)
            path = parsed_u.path

            if path == "/assets/robo-clover.png" and robo_clover_bytes:
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(robo_clover_bytes)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", csp_header)
                self.end_headers()
                self.wfile.write(robo_clover_bytes)
                return

            if not self._is_gate_unlocked():
                if path in ("/", "/index.html", "/try", "/try/", "/studio", "/studio/"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(unlock_html_bytes)))
                    self._send_security_headers()
                    self.end_headers()
                    self.wfile.write(unlock_html_bytes)
                    return
                self._send_json(401, {"ok": False, "error": "Password authentication required"})
                return

            if path in ("/", "/index.html", "/try", "/try/", "/studio", "/studio/"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(rendered_html)))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(rendered_html)
                return

            if path == "/assets/clover-worklet.js":
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(WORKLET_JS_BYTES)))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(WORKLET_JS_BYTES)
                return

            if path == "/api/health":
                if runtime.host_native:
                    auth_hdr = self.headers.get("Authorization", "")
                    if not (
                        auth_hdr.startswith("Bearer ")
                        and secrets.compare_digest(auth_hdr[7:].strip(), runtime.daemon_token)
                    ):
                        self._send_json(401, {"ok": False, "error": "Unauthorized daemon health check"})
                        return
                self._send_json(200, {"ok": True, "host_native": runtime.host_native})
                return

            relay_cfg = runtime.active_relay_config
            if relay_cfg is not None and path in RELAY_ALLOWED_GET_PATHS:
                pq = f"{path}?{parsed_u.query}" if parsed_u.query else path
                self._relay_to_host("GET", pq, None, relay_cfg)
                return

            if path == "/api/bootstrap":
                if relay_cfg is not None:
                    # Fetch conversations + workspace state from Host while attaching local SSH status!
                    upstream_base, d_tok, _h_tok = relay_cfg
                    conv_state: dict[str, Any] = {}
                    telemetry: dict[str, Any] = {}
                    try:
                        req_b = urllib.request.Request(
                            f"{upstream_base}/api/bootstrap",
                            headers={
                                "Host": urlparse(upstream_base).netloc,
                                "Authorization": f"Bearer {d_tok}",
                            }
                            if d_tok
                            else {"Host": urlparse(upstream_base).netloc},
                        )
                        with urllib.request.urlopen(req_b, timeout=5.0) as rb:
                            up_boot = json.loads(rb.read().decode("utf-8"))
                            conv_state = {
                                "active_conversation_id": up_boot.get("active_conversation_id", ""),
                                "conversations": up_boot.get("conversations", []),
                                "active_conversation": up_boot.get("active_conversation"),
                            }
                            telemetry = up_boot.get("telemetry", {})
                    except Exception:
                        conv_state = runtime.list_conversations()
                        telemetry = runtime.metrics.summary()
                else:
                    telemetry = runtime.metrics.summary()
                    conv_state = runtime.list_conversations()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "requirements": get_minimum_and_scaling_requirements_0b(),
                        "ssh_keys": [] if effective_gate is not None else list_local_ssh_keys(runtime.ssh_mgr._ssh_dir),
                        "host_status": runtime.get_combined_host_status(),
                        "telemetry": telemetry,
                        **conv_state,
                    },
                )
                return
            if path == "/api/host/status":
                self._send_json(200, {"ok": True, **runtime.get_combined_host_status()})
                return
            if path == "/api/conversations":
                self._send_json(200, {"ok": True, **runtime.list_conversations()})
                return
            if path == "/api/workspace":
                qs = parse_qs(parsed_u.query)
                cid = str((qs.get("conversation_id") or [""])[0])
                feat = str((qs.get("feature") or [""])[0])
                self._send_json(200, runtime.get_workspace_snapshot(cid, feature=feat))
                return
            if path == "/api/workspace/tree":
                qs = parse_qs(parsed_u.query)
                rel_d = str((qs.get("path") or qs.get("dir") or [""])[0])
                self._send_json(200, runtime.get_workspace_tree(rel_d))
                return
            if path == "/api/workspace/file":
                qs = parse_qs(parsed_u.query)
                rel_f = str((qs.get("path") or [""])[0])
                self._send_json(200, runtime.get_workspace_file(rel_f))
                return
            if path == "/api/workspace/diff":
                qs = parse_qs(parsed_u.query)
                rel_p = str((qs.get("path") or [""])[0])
                self._send_json(200, runtime.get_workspace_diff(rel_p))
                return
            self._send_json(404, {"ok": False, "error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed_u = urlparse(self.path)
            path = parsed_u.path

            if effective_gate is not None and path == "/api/auth/unlock":
                if not self._verify_local_security(require_csrf=False):
                    return
                u_tok = self.headers.get("X-Clover-Unlock-Token", "")
                if not (u_tok and secrets.compare_digest(u_tok, effective_gate.unlock_csrf_nonce)):
                    self._send_json(403, {"ok": False, "error": "Invalid unlock token — refresh page and try again."})
                    return
                body_u = self._read_json_body()
                if body_u is None:
                    return
                ok_pw, err_pw = effective_gate.check_and_verify_password(
                    str(body_u.get("password") or ""), self._client_ip()
                )
                if not ok_pw:
                    code_pw = 429 if "Too many" in err_pw else 401
                    self._send_json(code_pw, {"ok": False, "error": err_pw})
                    return
                sess_tok = effective_gate.mint_session_token()
                sec_flag = "; Secure" if self._is_https_request() else ""
                cookie_val = (
                    f"{effective_gate.COOKIE_NAME}={sess_tok}; Path=/; "
                    f"Max-Age={effective_gate.SESSION_TTL_SECONDS}; HttpOnly; SameSite=Lax{sec_flag}"
                )
                raw_ok = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw_ok)))
                self.send_header("Set-Cookie", cookie_val)
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(raw_ok)
                return

            if effective_gate is not None and path == "/api/auth/logout":
                if not self._verify_local_security(require_csrf=True):
                    return
                raw_bye = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw_bye)))
                self.send_header("Set-Cookie", f"{effective_gate.COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax")
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(raw_bye)
                return

            if not self._is_gate_unlocked():
                self._send_json(401, {"ok": False, "error": "Password authentication required"})
                return

            needs_human = path == "/api/solve/resume"
            if not self._verify_local_security(require_csrf=True, require_human=needs_human):
                return

            raw_body = self._read_raw_checked_body()
            if raw_body is None:
                return
            try:
                body = json.loads(raw_body.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON root must be an object")
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            # On public password-gated deployments, lock SSH host management so visitors use the pre-connected GPU host safely!
            if effective_gate is not None and not self._has_daemon_bearer():
                if path in ("/api/host/probe", "/api/host/connect") or (
                    path == "/api/jobs/start" and str(body.get("kind", "")) in ("host_connect", "host_connect_secondary")
                ):
                    self._send_json(403, {"ok": False, "error": "SSH host configuration is managed by the server administrator."})
                    return

            if path == "/api/jobs/start" and str(body.get("kind", "")) == "resume":
                if not self._verify_local_security(require_csrf=True, require_human=True):
                    return

            # Pure Byte / Streaming Relay to Host `:8080` Daemon (`Opus F12`: zero laptop compute when connected!)
            relay_cfg = runtime.active_relay_config
            is_local_ssh_mgmt = path in ("/api/host/probe", "/api/host/connect") or (
                path == "/api/jobs/start" and str(body.get("kind", "")) in ("host_connect", "host_connect_secondary")
            )
            if relay_cfg is not None and not is_local_ssh_mgmt and path in RELAY_ALLOWED_POST_PATHS:
                inc_human = path == "/api/solve/resume" or (
                    path == "/api/jobs/start" and str(body.get("kind", "")) == "resume"
                )
                self._relay_to_host(
                    "POST",
                    path,
                    raw_body,
                    relay_cfg,
                    is_stream=(path == "/api/events"),
                    include_human_token=inc_human,
                )
                return

            if path == "/api/events":
                after_seq = int(body.get("after_seq", 0))
                max_seconds = min(300.0, float(body.get("max_seconds", 180.0)))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self._send_security_headers()
                self.end_headers()
                deadline = time.monotonic() + max_seconds
                latest_now = runtime.jobs.current_seq
                cur_seq = min(max(0, after_seq), latest_now)
                try:
                    init_line = json.dumps(
                        {"type": "STREAM_OPEN", "after_seq": cur_seq, "latest_seq": latest_now}
                    ) + "\n"
                    self.wfile.write(init_line.encode("utf-8"))
                    self.wfile.flush()
                    while time.monotonic() < deadline:
                        batch = runtime.jobs.wait_for_events(cur_seq, timeout=1.0)
                        if batch:
                            for ev in batch:
                                cur_seq = max(cur_seq, int(ev["seq"]))
                                self.wfile.write((_json_safe_dumps(ev) + "\n").encode("utf-8"))
                            self.wfile.flush()
                        else:
                            if not runtime.host_native and runtime.active_relay_config is not None and not runtime.jobs.has_running_local_connect():
                                # Hand off immediately from local stream to Host Relay stream once `host_connect` finishes!
                                break
                            hb = json.dumps({"type": "HEARTBEAT", "seq": cur_seq, "ts": round(time.time(), 3)}) + "\n"
                            self.wfile.write(hb.encode("utf-8"))
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return
                return

            try:
                if path == "/api/jobs/start":
                    kind = str(body.get("kind", ""))
                    req_jid = str(body.get("job_id", ""))
                    if kind == "host_connect":
                        raw_ssh = str(body.get("ssh", ""))
                        key_name = str(body.get("key_name", ""))
                        jid = runtime.jobs.start_job(
                            "host_connect",
                            lambda _jid, cancel_ev, emit: runtime.connect_ssh_host(
                                raw_ssh, key_name=key_name, event_cb=emit, cancel_event=cancel_ev
                            ),
                            requested_job_id=req_jid,
                        )
                        self._send_json(200, {"ok": True, "job_id": jid})
                    elif kind == "host_connect_secondary":
                        raw_ssh = str(body.get("ssh", ""))
                        key_name = str(body.get("key_name", ""))
                        jid = runtime.jobs.start_job(
                            "host_connect_secondary",
                            lambda _jid, cancel_ev, emit: runtime.connect_secondary_ssh_host(
                                raw_ssh, key_name=key_name, event_cb=emit, cancel_event=cancel_ev
                            ),
                            requested_job_id=req_jid,
                        )
                        self._send_json(200, {"ok": True, "job_id": jid})
                    elif kind == "solve":
                        goal_s = str(body.get("goal", ""))
                        cid_s = str(body.get("conversation_id", ""))
                        aids = list(body.get("attachment_ids") or [])
                        orig = str(body.get("origin", "user"))
                        exec_m = str(body.get("execution_mode", "ask"))
                        jid = runtime.jobs.start_job(
                            "solve",
                            lambda _jid, _cancel, emit: runtime.solve(
                                goal_s,
                                conversation_id=cid_s,
                                attachment_ids=aids,
                                origin=orig,
                                execution_mode=exec_m,
                                event_cb=emit,
                            ),
                            requested_job_id=req_jid,
                        )
                        self._send_json(200, {"ok": True, "job_id": jid})
                    elif kind == "resume":
                        pid = str(body.get("pause_id", ""))
                        appr = bool(body.get("approved", False))
                        steer = str(body.get("steered_goal", ""))
                        cid_r = str(body.get("conversation_id", ""))
                        jid = runtime.jobs.start_job(
                            "resume",
                            lambda _jid, _cancel, emit: runtime.resume(
                                pid, approved=appr, steered_goal=steer, conversation_id=cid_r, event_cb=emit
                            ),
                            requested_job_id=req_jid,
                        )
                        self._send_json(200, {"ok": True, "job_id": jid})
                    else:
                        self._send_json(400, {"ok": False, "error": f"Unknown job kind: {kind}"})
                elif path == "/api/jobs/cancel":
                    ok_c = runtime.jobs.cancel_job(str(body.get("job_id", "")))
                    self._send_json(200, {"ok": ok_c})
                elif path == "/api/conversations/new":
                    out = runtime.create_new_conversation(str(body.get("title", "New Conversation")))
                    self._send_json(200, {"ok": True, "conversation": out, **runtime.list_conversations()})
                elif path == "/api/conversations/select":
                    conv = runtime.get_or_create_conversation(str(body.get("conversation_id", "")))
                    self._send_json(200, {"ok": True, "conversation": conv.full_dict(), **runtime.list_conversations()})
                elif path == "/api/conversations/clear":
                    out = runtime.clear_conversation(str(body.get("conversation_id", "")))
                    self._send_json(200, {"ok": True, "conversation": out, **runtime.list_conversations()})
                elif path == "/api/host/probe":
                    out = runtime.ssh_mgr.probe_host(
                        str(body.get("ssh", "")), key_name=str(body.get("key_name", ""))
                    )
                    self._send_json(200, {"ok": True, **out})
                elif path == "/api/host/connect":
                    out = runtime.connect_ssh_host(
                        str(body.get("ssh", "")), key_name=str(body.get("key_name", ""))
                    )
                    self._send_json(200, {"ok": True, **out})
                elif path == "/api/solve":
                    out = runtime.solve(
                        str(body.get("goal", "")),
                        conversation_id=str(body.get("conversation_id", "")),
                        attachment_ids=list(body.get("attachment_ids") or []),
                        origin=str(body.get("origin", "user")),
                        execution_mode=str(body.get("execution_mode", "ask")),
                    )
                    self._send_json(200, out)
                elif path == "/api/solve/resume":
                    out = runtime.resume(
                        str(body.get("pause_id", "")),
                        approved=bool(body.get("approved", False)),
                        steered_goal=str(body.get("steered_goal", "")),
                        conversation_id=str(body.get("conversation_id", "")),
                    )
                    self._send_json(200, out)
                elif path == "/api/sense/see":
                    out = runtime.inspect_see_upload(
                        str(body.get("filename", "upload.bin")),
                        str(body.get("data_base64", "")),
                        conversation_id=str(body.get("conversation_id", "")),
                    )
                    self._send_json(200, out)
                elif path == "/api/sense/hear":
                    out = runtime.inspect_hear_upload(str(body.get("wav_base64", "")))
                    self._send_json(200, out)
                elif path == "/api/sense/speak":
                    out = runtime.synthesize_speak(
                        str(body.get("text", "")),
                        plan_only=bool(body.get("plan_only", False)),
                    )
                    self._send_json(200, out)
                else:
                    self._send_json(404, {"ok": False, "error": f"Not found: {path}"})
            except PermissionError as pexc:
                self._send_json(403, {"ok": False, "error": str(pexc)})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return ThreadingHTTPServer((host, port), _Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch the 5-Sense Clover AI System Studio (Host-Native or Thin Relay).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--host-native", action="store_true", help="Run full Clover AI System engine natively on this Host.")
    args = ap.parse_args()

    runtime = CloverStudioRuntime(host_native=args.host_native)
    auto_ssh = os.environ.get("CLOVER_AUTO_CONNECT_SSH", "").strip()
    auto_key = os.environ.get("CLOVER_AUTO_CONNECT_KEY", "").strip()
    if auto_ssh and not args.host_native:
        def _bg_connect() -> None:
            try:
                runtime.connect_ssh_host(auto_ssh, key_name=auto_key)
                print(f"[clover-studio] Auto-connected SSH compute host: {auto_ssh}", flush=True)
            except Exception as exc:
                print(f"[clover-studio] Warning: auto-connect to {auto_ssh} failed: {exc}", flush=True)
        threading.Thread(target=_bg_connect, daemon=True).start()

    srv = create_web_studio_server(runtime, host=args.host, port=args.port)
    print(f"Clover AI System Web UI listening on http://{args.host}:{args.port} (host_native={runtime.host_native})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        runtime.close()


if __name__ == "__main__":
    main()
