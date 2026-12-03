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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageOps

from .canary_ratchet import SystemMetricsLedger
from .coordinator_brain import (
    BrainStepRequest,
    BrainStepResponse,
    BrainToolCall,
    CloverCoordinatorBrain,
    make_http_hg_brain_callable,
)
from .host_provisioner import (
    SSHHostManager,
    get_minimum_and_scaling_requirements_0b,
    list_local_ssh_keys,
)
from .openui_engine import auto_emit_openui_surfaces_0b
from .sense_hear_speak import extract_neutral_prosody_telemetry_0b, read_wav_pcm_0b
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


class CloverStudioRuntime:
    """Thread-safe runtime managing `SSHHostManager`, `CloverCoordinatorBrain`, `JobRegistry`, and `ConversationThread`s."""

    def __init__(self, *, ssh_dir: Path | None = None, context_dir: Path | None = None) -> None:
        self.csrf_token: str = secrets.token_hex(16)
        self.csp_nonce: str = secrets.token_hex(16)
        self._brain_fn_lock = threading.Lock()
        self._active_brain_fn: Callable[[BrainStepRequest], BrainStepResponse] = _local_0b_fallback_brain
        self._active_model_supports_vision: bool = False
        self.ssh_mgr = SSHHostManager(ssh_dir=ssh_dir)
        self.metrics = SystemMetricsLedger()
        self.jobs = JobRegistry()
        self.brain = CloverCoordinatorBrain(
            brain_fn=self._dispatch_brain_fn,
            metrics=self.metrics,
            max_cycles=3,
            context_dir=context_dir,
        )

        self._conv_lock = threading.Lock()
        default_conv = ConversationThread(conversation_id=f"conv_{secrets.token_hex(6)}")
        self._conversations: dict[str, ConversationThread] = {default_conv.conversation_id: default_conv}
        self._active_conv_id: str = default_conv.conversation_id
        self._staging_media: dict[str, AttachmentRecord] = {}
        self._pause_to_conv: dict[str, str] = {}

    def _dispatch_brain_fn(self, req: BrainStepRequest) -> BrainStepResponse:
        tail = req.encoded_goal.split("User Request:")[-1].strip().lower()
        if any(tail.startswith(p) for p in ("/math ", "/forecast ", "/pi", "/ast ")):
            return _local_0b_fallback_brain(req)
        with self._brain_fn_lock:
            fn = self._active_brain_fn
        return fn(req)

    def close(self) -> None:
        self.ssh_mgr.close()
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
            timeout_sec=120.0,
            supports_vision=supports_vis,
            enable_openui_hint=enable_openui,
        )
        with self._brain_fn_lock:
            self._active_brain_fn = new_fn
            self._active_model_supports_vision = supports_vis
        telemetry = self.metrics.summary()
        self.jobs.publish({"type": "HOST_STATUS", "status": snap})
        return {**res, "telemetry": telemetry}

    # --- Stateful Multi-Turn Solve & Resume ---
    def solve(
        self,
        goal: str,
        *,
        conversation_id: str = "",
        attachment_ids: list[str] | None = None,
        origin: str = "user",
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

        result = self.brain.run_task(
            task_id,
            effective_goal,
            conversation_history=history_msgs,
            grounding_sources=grounding_sources,
            multimodal_images=multimodal_imgs,
            event_cb=_bridge_ev,
        )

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
                    "components_used": result.get("components_used", []),
                    "openui_surfaces": result.get("openui_surfaces", []),
                    "citations": citations,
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
        return {
            "ok": True,
            "conversation_id": conv.conversation_id,
            "conversation_title": conv.title,
            "result": result,
            "telemetry": telemetry,
        }

    def resume(
        self,
        pause_id: str,
        *,
        approved: bool,
        steered_goal: str = "",
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        with self._conv_lock:
            conv_id = self._pause_to_conv.pop(pause_id, self._active_conv_id)

        def _bridge_ev(ev: dict[str, Any]) -> None:
            if event_cb is not None:
                event_cb({"conversation_id": conv_id, **ev})
            else:
                self.jobs.publish({"conversation_id": conv_id, **ev})

        result = self.brain.resume_paused_task(
            pause_id, approved=approved, steered_goal=steered_goal, event_cb=_bridge_ev
        )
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
            if self.ssh_mgr.check_tunnel_health():
                self.jobs.publish(
                    {
                        "type": "SENSE_PROGRESS",
                        "sense": "hear_wav_asr",
                        "message": f"Transcribing {filename} via warm Ear sense...",
                    }
                )
                rem = self.ssh_mgr.invoke_remote_sense("hear", {"wav_base64": data_base64})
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

            if ocr_needed and self.ssh_mgr.check_tunnel_health():
                self.jobs.publish(
                    {
                        "type": "SENSE_PROGRESS",
                        "sense": "see_pdf_ocr",
                        "message": f"Running GPU OCR on {len(ocr_needed)} scanned PDF page(s)...",
                    }
                )
                ocr_out = self.ssh_mgr.invoke_remote_sense(
                    "see_ocr",
                    {"file_base64": data_base64, "page_indices": ocr_needed},
                )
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
        if self.ssh_mgr.check_tunnel_health():
            self.jobs.publish(
                {
                    "type": "SENSE_PROGRESS",
                    "sense": "see_image_ocr",
                    "message": f"Inspecting {filename} via warm Vision/OCR sense...",
                }
            )
            try:
                ocr_out = self.ssh_mgr.invoke_remote_sense(
                    "see_ocr", {"file_base64": data_base64, "page_index": 0}
                )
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
        if self.ssh_mgr.check_tunnel_health():
            rem = self.ssh_mgr.invoke_remote_sense("hear", {"wav_base64": wav_base64})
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

    def synthesize_speak(self, text: str) -> dict[str, Any]:
        if not self.ssh_mgr.check_tunnel_health():
            raise RuntimeError("Connect an SSH host first to synthesize Kokoro-82M voice audio.")
        return self.ssh_mgr.invoke_remote_sense("speak", {"text": text})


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


def _is_loopback_origin(origin_or_host: str, *, allow_empty: bool = False) -> bool:
    if not origin_or_host or not origin_or_host.strip():
        return allow_empty
    parsed = urlparse(origin_or_host if "://" in origin_or_host else f"http://{origin_or_host}")
    hostname = (parsed.hostname or "").lower()
    return hostname in ("127.0.0.1", "localhost", "::1")


def create_web_studio_server(
    runtime: CloverStudioRuntime,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    ui_template = UI_HTML_PATH.read_text(encoding="utf-8")
    rendered_html = (
        ui_template.replace("__CLOVER_CSRF_TOKEN__", runtime.csrf_token)
        .replace("__CLOVER_CSP_NONCE__", runtime.csp_nonce)
        .encode("utf-8")
    )
    csp_header = (
        f"default-src 'self'; "
        f"script-src 'nonce-{runtime.csp_nonce}'; "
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

        def _verify_local_security(self, *, require_csrf: bool) -> bool:
            if not _is_loopback_origin(
                self.headers.get("Origin", ""), allow_empty=True
            ) or not _is_loopback_origin(self.headers.get("Host", ""), allow_empty=False):
                self._send_json(403, {"ok": False, "error": "Loopback Origin/Host required"})
                return False
            if require_csrf:
                tok = self.headers.get("X-Clover-Token", "")
                if not tok or not secrets.compare_digest(tok, runtime.csrf_token):
                    self._send_json(403, {"ok": False, "error": "Invalid or missing X-Clover-Token"})
                    return False
            return True

        def _read_json_body(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                return None
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send_json(413, {"ok": False, "error": "Payload exceeds 25 MiB limit"})
                return None
            raw = self.rfile.read(length) if length > 0 else b"{}"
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
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(rendered_html)))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(rendered_html)
                return
            if path == "/api/bootstrap":
                telemetry = runtime.metrics.summary()
                conv_state = runtime.list_conversations()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "requirements": get_minimum_and_scaling_requirements_0b(),
                        "ssh_keys": list_local_ssh_keys(runtime.ssh_mgr._ssh_dir),
                        "host_status": runtime.ssh_mgr.get_status_snapshot(),
                        "telemetry": telemetry,
                        **conv_state,
                    },
                )
                return
            if path == "/api/host/status":
                self._send_json(200, {"ok": True, **runtime.ssh_mgr.get_status_snapshot()})
                return
            if path == "/api/conversations":
                self._send_json(200, {"ok": True, **runtime.list_conversations()})
                return
            self._send_json(404, {"ok": False, "error": f"Not found: {path}"})

        def do_POST(self) -> None:
            if not self._verify_local_security(require_csrf=True):
                return
            body = self._read_json_body()
            if body is None:
                return
            path = urlparse(self.path).path

            if path == "/api/events":
                after_seq = int(body.get("after_seq", 0))
                max_seconds = min(300.0, float(body.get("max_seconds", 180.0)))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self._send_security_headers()
                self.end_headers()
                deadline = time.monotonic() + max_seconds
                cur_seq = after_seq
                try:
                    init_line = json.dumps({"type": "STREAM_OPEN", "after_seq": cur_seq}) + "\n"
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
                    elif kind == "solve":
                        goal_s = str(body.get("goal", ""))
                        cid_s = str(body.get("conversation_id", ""))
                        aids = list(body.get("attachment_ids") or [])
                        orig = str(body.get("origin", "user"))
                        jid = runtime.jobs.start_job(
                            "solve",
                            lambda _jid, _cancel, emit: runtime.solve(
                                goal_s,
                                conversation_id=cid_s,
                                attachment_ids=aids,
                                origin=orig,
                                event_cb=emit,
                            ),
                            requested_job_id=req_jid,
                        )
                        self._send_json(200, {"ok": True, "job_id": jid})
                    elif kind == "resume":
                        pid = str(body.get("pause_id", ""))
                        appr = bool(body.get("approved", False))
                        steer = str(body.get("steered_goal", ""))
                        jid = runtime.jobs.start_job(
                            "resume",
                            lambda _jid, _cancel, emit: runtime.resume(
                                pid, approved=appr, steered_goal=steer, event_cb=emit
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
                    )
                    self._send_json(200, out)
                elif path == "/api/solve/resume":
                    out = runtime.resume(
                        str(body.get("pause_id", "")),
                        approved=bool(body.get("approved", False)),
                        steered_goal=str(body.get("steered_goal", "")),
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
                    out = runtime.synthesize_speak(str(body.get("text", "")))
                    self._send_json(200, out)
                else:
                    self._send_json(404, {"ok": False, "error": f"Not found: {path}"})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return ThreadingHTTPServer((host, port), _Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch the 5-Sense Clover AI System Studio v2.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    runtime = CloverStudioRuntime()
    srv = create_web_studio_server(runtime, host=args.host, port=args.port)
    print(f"Clover AI System Web UI listening on http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        runtime.close()


if __name__ == "__main__":
    main()
