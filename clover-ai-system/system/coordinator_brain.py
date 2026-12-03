"""Piece 5 — Single-GPU `HG` Coordinator Brain (`Qwen3.8-27B` / `Qwen3.6-35B`) & `AGENTS.md` Loop.

Unifies all five Clover leaves (`See · Hear · Speak · Act · Judge`) around ONE 24 GB single-GPU
`HG` Coordinator Brain with:
  1. Late-2026 `HG4` Brain profile registry (`Qwen3.8-27B` native-vision 3:1 Gated-DeltaNet,
     `Qwen3.6-35B-A3B` high-tok/s MoE, and `Goedel-Prover-V2-32B` formal-proof specialist)
     with `0B` VRAM + operator-compatibility selector (`select_hg_brain_profile_0b`).
  2. Deterministic 5-Gate `AGENTS.md` execution loop:
       Gate A: `evaluate_boundary_gate` (`STOP_AND_ASK` before destructive actions)
       Gate B: `DefeasibleRuleBook.resolve` (`unless` + specificity, staging quarantined)
       Gate C: `ExactSymbolTape.encode_text` + `TopKToolRouter.select_top_k` (`>90%` schema savings)
       Gate D: Propose -> Execute `0B` components -> Expand handles
       Gate E: `verify_verbatim_quotes_and_numbers` + domain `oracle_fn` with Cycle 2+ repair
               escalation, persistent `<task_id>.md` context ledger, and `SystemMetricsLedger`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any, Callable, Iterable, Sequence
import urllib.request

from .act_components import build_act_tool_specs
from .canary_ratchet import SystemMetricsLedger, TaskRunMetric
from .defeasible_rules import DefeasibleRuleBook, evaluate_boundary_gate
from .openui_engine import (
    auto_emit_openui_surfaces_0b,
    build_spoken_summary_0b,
    extract_and_validate_model_openui_0b,
)
from .sense_hear_speak import build_hear_speak_tool_specs
from .sense_see import build_see_tool_specs
from .symbol_tape import ExactSymbolTape, verify_verbatim_quotes_and_numbers
from .tool_router import ToolSpec, TopKToolRouter


@dataclass(frozen=True)
class HGBrainModelSpec:
    model_id: str
    license_spdx: str
    architecture: str
    layers: int
    total_params_b: float
    active_params_b: float
    hg4_weights_gib: float
    min_kv_reserve_gib: float
    supports_native_vision: bool
    hg_cuda_operators: tuple[str, ...]
    solo_tok_s_24gb_ref: float


HG_CU_SUPPORTED_OPERATORS = frozenset(
    {
        "gated_deltanet",
        "gated_attention",
        "mamba2_ssm",
        "moe_grouped_gemm",
        "dense_swiglu_gemm",
        "rmsnorm_rope",
        "vit_patch_merger",
    }
)


HG_BRAIN_PROFILES: dict[str, HGBrainModelSpec] = {
    "qwen3.8-27b-hg4": HGBrainModelSpec(
        model_id="qwen3.8-27b-hg4",
        license_spdx="Apache-2.0",
        architecture="3:1 Gated-DeltaNet + Gated-Attention + Native ViT",
        layers=64,
        total_params_b=27.0,
        active_params_b=27.0,
        hg4_weights_gib=13.37,
        min_kv_reserve_gib=3.0,
        supports_native_vision=True,
        hg_cuda_operators=("gated_deltanet", "gated_attention", "dense_swiglu_gemm", "rmsnorm_rope", "vit_patch_merger"),
        solo_tok_s_24gb_ref=74.0,
    ),
    "qwen3.6-35b-a3b-hg4": HGBrainModelSpec(
        model_id="qwen3.6-35b-a3b-hg4",
        license_spdx="Apache-2.0",
        architecture="3:1 Gated-DeltaNet + Gated-Attention Sparse MoE",
        layers=40,
        total_params_b=35.0,
        active_params_b=3.0,
        hg4_weights_gib=18.4,
        min_kv_reserve_gib=2.5,
        supports_native_vision=False,
        hg_cuda_operators=("gated_deltanet", "gated_attention", "moe_grouped_gemm", "rmsnorm_rope"),
        solo_tok_s_24gb_ref=153.2,
    ),
    "goedel-prover-v2-32b-hg4": HGBrainModelSpec(
        model_id="goedel-prover-v2-32b-hg4",
        license_spdx="Apache-2.0",
        architecture="Dense Transformer Formal Theorem Prover",
        layers=64,
        total_params_b=32.0,
        active_params_b=32.0,
        hg4_weights_gib=16.8,
        min_kv_reserve_gib=2.8,
        supports_native_vision=False,
        hg_cuda_operators=("gated_attention", "dense_swiglu_gemm", "rmsnorm_rope"),
        solo_tok_s_24gb_ref=61.5,
    ),
}


def select_hg_brain_profile_0b(
    *,
    vram_gib: float = 24.0,
    needs_native_vision: bool = False,
    formal_proof_task: bool = False,
) -> HGBrainModelSpec:
    """Select the optimal single-GPU `HG4` Coordinator Brain under exact VRAM & modality constraints."""
    candidates: list[HGBrainModelSpec] = []
    for spec in HG_BRAIN_PROFILES.values():
        if (spec.hg4_weights_gib + spec.min_kv_reserve_gib) > vram_gib:
            continue
        if not set(spec.hg_cuda_operators).issubset(HG_CU_SUPPORTED_OPERATORS):
            continue
        if needs_native_vision and not spec.supports_native_vision:
            continue
        candidates.append(spec)

    if not candidates:
        raise ValueError(
            f"No registered HG4 Brain fits vram_gib={vram_gib} (needs_native_vision={needs_native_vision})"
        )

    if formal_proof_task:
        for spec in candidates:
            if "goedel" in spec.model_id:
                return spec

    if needs_native_vision:
        for spec in candidates:
            if spec.supports_native_vision:
                return spec

    # Default to highest-throughput single-GPU coordinator (`Qwen3.6-35B-A3B` at 153 tok/s solo)
    candidates.sort(key=lambda s: -s.solo_tok_s_24gb_ref)
    return candidates[0]


@dataclass(frozen=True)
class BrainToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class BrainStepRequest:
    task_id: str
    cycle: int
    encoded_goal: str
    active_rule_conclusion: str | None
    exposed_tools: tuple[dict[str, Any], ...]
    tool_observations: tuple[dict[str, Any], ...]
    prior_verification_errors: tuple[str, ...]
    conversation_history: tuple[dict[str, str], ...] = ()
    multimodal_images: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True)
class BrainStepResponse:
    model_id: str
    tool_calls: tuple[BrainToolCall, ...] = ()
    final_answer: str = ""
    decode_tok_s: float = 0.0
    parallel_instances: int = 1
    parse_errors: tuple[str, ...] = ()


_INLINE_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def make_http_hg_brain_callable(
    endpoint_url: str,
    *,
    model_id: str = "qwen3.8-27b-hg4",
    api_key: str | None = None,
    timeout_sec: float = 60.0,
    supports_vision: bool = False,
    enable_openui_hint: bool = False,
) -> Callable[[BrainStepRequest], BrainStepResponse]:
    """Build an OpenAI-compatible HTTP client hook for a live `hg_cuda_accel` / `gateway.py` server."""

    def _call(req: BrainStepRequest) -> BrainStepResponse:
        tool_list_hint = ", ".join(t["name"] for t in req.exposed_tools)
        sys_prompt = (
            "You are the Clover Coordinator Brain. Use exposed 0B deterministic tools instead of "
            "mental math or guessing. Preserve all ⟦lit:...⟧ and ⟦box:...⟧ handles verbatim. "
            "Use prior conversation turns and attached document/image context accurately. "
            "When calling a tool without native tool_calls, emit <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>."
        )
        if enable_openui_hint:
            sys_prompt += (
                "\nWhen presenting structured comparisons, KPIs, or tables, you may include a ```openui block "
                "using: Card(title, subtitle, [children]), Grid(columns, [children]), "
                "StatCard(label, value, delta, tone), DataTable(title, columns, rows), "
                "BarChart(title, labels, [Series(name, values)]), LineChart(title, labels, [Series(name, values)]), "
                "Callout(title, text, tone), ActionRow([@ToAssistant(label, prompt)]) — with `root = Card(...)`."
            )
        if tool_list_hint:
            sys_prompt += f"\nExposed Tools: {tool_list_hint}"
        if req.active_rule_conclusion:
            sys_prompt += f"\nActive Domain Rule: {req.active_rule_conclusion}"
        if req.prior_verification_errors:
            sys_prompt += "\nFix prior verification failure(s): " + "; ".join(req.prior_verification_errors)

        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for turn in req.conversation_history:
            role = turn.get("role", "user")
            if role in ("user", "assistant") and turn.get("content"):
                messages.append({"role": role, "content": str(turn["content"])})

        if supports_vision and req.multimodal_images:
            user_blocks: list[dict[str, Any]] = [{"type": "text", "text": req.encoded_goal}]
            for im in req.multimodal_images[:4]:
                mime = im.get("mime", "image/png")
                b64 = im.get("data_base64", "")
                if b64:
                    user_blocks.append(
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                    )
            messages.append({"role": "user", "content": user_blocks})
        else:
            messages.append({"role": "user", "content": req.encoded_goal})
        for idx, obs in enumerate(req.tool_observations):
            call_id = f"call_{idx}"
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": obs["tool"],
                                "arguments": json.dumps(
                                    obs.get("arguments", {}), ensure_ascii=False
                                ),
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": obs["tool"],
                    "content": json.dumps(obs["output"], ensure_ascii=False, default=str),
                }
            )

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in req.exposed_tools
        ]
        payload_dict: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": 0.0,
        }
        # Expose tools on initial call or repair cycles; omit on synthesis turn after clean observations
        # so grammar-constrained HG servers synthesize the final grounded answer instead of looping.
        if openai_tools and (not req.tool_observations or req.prior_verification_errors):
            payload_dict["tools"] = openai_tools

        body = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json; charset=utf-8"}
        resolved_key = api_key if api_key is not None else os.environ.get("CLOVER_GATEWAY_API_KEY", "")
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"

        t0 = time.perf_counter()
        http_req = urllib.request.Request(
            endpoint_url,
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = max(1e-6, time.perf_counter() - t0)
        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        comp_toks = int(data.get("usage", {}).get("completion_tokens", max(1, len(content) // 4)))
        raw_calls = list(msg.get("tool_calls") or [])
        parsed_calls: list[BrainToolCall] = []
        parse_errors: list[str] = []

        for tc in raw_calls:
            fn_block = tc.get("function") or {}
            fn_name = str(fn_block.get("name") or "")
            raw_arg_val = fn_block.get("arguments", {})
            try:
                arg_dict = (
                    json.loads(raw_arg_val)
                    if isinstance(raw_arg_val, str)
                    else dict(raw_arg_val)
                )
                if not isinstance(arg_dict, dict):
                    parse_errors.append(f"Tool {fn_name!r} arguments must decode to JSON object")
                else:
                    parsed_calls.append(BrainToolCall(name=fn_name, arguments=arg_dict))
            except Exception as exc:
                parse_errors.append(f"Malformed JSON arguments for tool {fn_name!r}: {exc}")

        # Also support native C11 `<tool_call>{...}</tool_call>` blocks inside `content`
        if not parsed_calls and "<tool_call>" in content:
            for m_tc in _INLINE_TOOL_CALL_RE.finditer(content):
                try:
                    inline_obj = json.loads(m_tc.group(1))
                    fn_name = str(inline_obj.get("name") or "")
                    arg_dict = inline_obj.get("arguments") or {}
                    if fn_name and isinstance(arg_dict, dict):
                        parsed_calls.append(BrainToolCall(name=fn_name, arguments=arg_dict))
                    else:
                        parse_errors.append("Inline <tool_call> missing name or object arguments")
                except Exception as exc:
                    parse_errors.append(f"Malformed inline <tool_call> JSON: {exc}")
            if parsed_calls:
                content = _INLINE_TOOL_CALL_RE.sub("", content).strip()

        return BrainStepResponse(
            model_id=model_id,
            tool_calls=tuple(parsed_calls),
            final_answer=content,
            decode_tok_s=round(comp_toks / dt, 2),
            parallel_instances=1,
            parse_errors=tuple(parse_errors),
        )

    return _call


class _ActiveTapeProxy:
    """Forwards `ExactSymbolTape` operations to the calling thread's active task tape."""

    def __init__(self, owner: "CloverCoordinatorBrain") -> None:
        self._owner = owner
        self._tls = threading.local()

    def set_thread_tape(self, tape: ExactSymbolTape | None) -> None:
        self._tls.tape = tape

    def __getattr__(self, name: str) -> Any:
        active = getattr(self._tls, "tape", None) or self._owner.tape
        return getattr(active, name)


def _collect_raw_text_leaves(
    obj: Any, out: list[str], *, include_float_roundings: bool = False
) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, float) and not isinstance(obj, bool):
        if math.isfinite(obj):
            out.append(str(obj))
            if include_float_roundings:
                for places in (1, 2, 3, 4):
                    out.append(f"{obj:.{places}f}")
    elif isinstance(obj, int) and not isinstance(obj, bool):
        out.append(str(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_raw_text_leaves(v, out, include_float_roundings=include_float_roundings)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_raw_text_leaves(item, out, include_float_roundings=include_float_roundings)


def _safe_task_filename(task_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id).strip("._")
    return cleaned or "task"


@dataclass
class CloverCoordinatorBrain:
    """Unified 5-sense Clover AI System runtime (`0B` Truth Spine + `0B` Components + 1 `HG` Brain)."""

    brain_fn: Callable[[BrainStepRequest], BrainStepResponse]
    metrics: SystemMetricsLedger = field(default_factory=SystemMetricsLedger)
    rule_book: DefeasibleRuleBook = field(default_factory=DefeasibleRuleBook)
    tape: ExactSymbolTape = field(default_factory=lambda: ExactSymbolTape(scoped_nonce=True))
    top_k_tools: int = 5
    max_cycles: int = 3
    context_dir: Path | None = None
    scoped_tape_per_task: bool = True

    def __post_init__(self) -> None:
        self._paused_lock = threading.Lock()
        self._paused_tasks: dict[str, dict[str, Any]] = {}
        self._tape_proxy = _ActiveTapeProxy(self)
        all_specs: list[ToolSpec] = [
            *build_act_tool_specs(),
            *build_see_tool_specs(tape=self._tape_proxy),  # type: ignore[arg-type]
            *build_hear_speak_tool_specs(tape=self._tape_proxy),  # type: ignore[arg-type]
        ]
        self.router = TopKToolRouter(all_specs)
        self.metrics.register_inventory(
            components=[
                "boundary_gate_0b",
                "defeasible_rules_0b",
                "symbol_tape_0b",
                "topk_router_0b",
                "verbatim_quote_gate_0b",
                *[s.name for s in all_specs],
            ],
            models=list(HG_BRAIN_PROFILES.keys()),
        )

    def register_tool(self, spec: ToolSpec) -> None:
        self.router.register(spec)
        if spec.is_0b_component:
            self.metrics.register_inventory(components=[spec.name])
        else:
            self.metrics.register_inventory(models=[spec.name])

    def _reroute_tools_for_cycle(
        self,
        encoded_goal: str,
        exposed_map: dict[str, ToolSpec],
        invoked_tools: set[str],
        prior_errors: list[str],
        observations: list[dict[str, Any]],
        task_tape: ExactSymbolTape,
    ) -> None:
        """Dynamically surface additional un-invoked tools across multi-step cycles."""
        obs_tail = ""
        if observations:
            obs_tail = json.dumps(observations[-1]["output"], ensure_ascii=False, default=str)[:400]
        query = " ".join([encoded_goal, *prior_errors, obs_tail]).strip()
        candidates = self.router.select_top_k(
            query,
            k=max(self.top_k_tools, len(invoked_tools) + self.top_k_tools),
            tape=task_tape,
        )
        added = 0
        for spec in candidates:
            if spec.name not in exposed_map:
                exposed_map[spec.name] = spec
                added += 1
                if added >= self.top_k_tools:
                    break

    def _save_pause_checkpoint(self, payload: dict[str, Any]) -> str:
        with self._paused_lock:
            if len(self._paused_tasks) >= 64:
                oldest_key = next(iter(self._paused_tasks))
                del self._paused_tasks[oldest_key]
            pause_id = f"pause_{secrets.token_hex(8)}"
            self._paused_tasks[pause_id] = payload
            return pause_id

    def resume_paused_task(
        self,
        pause_id: str,
        *,
        approved: bool,
        steered_goal: str = "",
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Consume a one-time `pause_id` checkpoint after human Approve / Steer / Reject."""
        steered_clean = steered_goal.strip()
        if approved and steered_clean:
            raise ValueError(
                "Cannot set approved=True while also supplying a new steered_goal; steered goals must pass safety gates."
            )
        with self._paused_lock:
            ckpt = self._paused_tasks.pop(pause_id, None)
        if ckpt is None:
            raise KeyError(f"Unknown or already-consumed pause_id: {pause_id!r}")

        if steered_clean:
            return self.run_task(
                ckpt["task_id"],
                steered_clean,
                domain_facts=ckpt["domain_facts"],
                scope=ckpt["scope"],
                human_approved=False,
                oracle_fn=ckpt["oracle_fn"],
                conversation_history=ckpt.get("conversation_history", ()),
                grounding_sources=ckpt.get("grounding_sources", ()),
                multimodal_images=ckpt.get("multimodal_images", ()),
                event_cb=event_cb,
            )

        if not approved:
            return {
                "task_id": ckpt["task_id"],
                "status": "REJECTED_BY_HUMAN",
                "final_answer": "Action rejected by human Direction.",
                "cycles": 0,
                "components_used": ["boundary_gate_0b"],
                "tape_entries": [],
                "openui_surfaces": [],
                "spoken_summary": "Action cancelled.",
            }

        if ckpt["stage"] == "gate_a":
            # Only Gate A on this exact goal was approved; model-emitted destructive tool calls still gate!
            return self._execute_task_loop(
                task_id=ckpt["task_id"],
                goal=ckpt["goal"],
                facts_tuple=ckpt["domain_facts"],
                scope=ckpt["scope"],
                gate_a_approved=True,
                all_tools_preapproved=False,
                oracle_fn=ckpt["oracle_fn"],
                resume_state=None,
                conversation_history=ckpt.get("conversation_history", ()),
                grounding_sources=ckpt.get("grounding_sources", ()),
                multimodal_images=ckpt.get("multimodal_images", ()),
                event_cb=event_cb,
            )

        # Choke-point resume: approve ONLY the exact paused tool call and continue from saved state!
        return self._execute_task_loop(
            task_id=ckpt["task_id"],
            goal=ckpt["goal"],
            facts_tuple=ckpt["domain_facts"],
            scope=ckpt["scope"],
            gate_a_approved=True,
            all_tools_preapproved=False,
            oracle_fn=ckpt["oracle_fn"],
            resume_state=ckpt,
            conversation_history=ckpt.get("conversation_history", ()),
            grounding_sources=ckpt.get("grounding_sources", ()),
            multimodal_images=ckpt.get("multimodal_images", ()),
            event_cb=event_cb,
        )

    def run_task(
        self,
        task_id: str,
        goal: str,
        *,
        domain_facts: Iterable[str] = (),
        scope: str = "*",
        human_approved: bool = False,
        oracle_fn: Callable[[str, list[dict[str, Any]]], tuple[bool, str]] | None = None,
        conversation_history: Sequence[dict[str, str]] = (),
        grounding_sources: Sequence[str] = (),
        multimodal_images: Sequence[dict[str, str]] = (),
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        return self._execute_task_loop(
            task_id=task_id,
            goal=goal,
            facts_tuple=tuple(domain_facts),
            scope=scope,
            gate_a_approved=human_approved,
            all_tools_preapproved=human_approved,
            oracle_fn=oracle_fn,
            resume_state=None,
            conversation_history=tuple(conversation_history),
            grounding_sources=tuple(grounding_sources),
            multimodal_images=tuple(multimodal_images),
            event_cb=event_cb,
        )

    def _execute_task_loop(
        self,
        *,
        task_id: str,
        goal: str,
        facts_tuple: tuple[str, ...],
        scope: str,
        gate_a_approved: bool,
        all_tools_preapproved: bool,
        oracle_fn: Callable[[str, list[dict[str, Any]]], tuple[bool, str]] | None,
        resume_state: dict[str, Any] | None,
        conversation_history: tuple[dict[str, str], ...] = (),
        grounding_sources: tuple[str, ...] = (),
        multimodal_images: tuple[dict[str, str], ...] = (),
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        def _emit(ev_type: str, **fields: Any) -> None:
            if event_cb is not None:
                try:
                    event_cb({"type": ev_type, "task_id": task_id, **fields})
                except Exception:
                    pass

        all_grounding_sources: list[str] = [
            goal,
            *grounding_sources,
            *(str(m.get("content", "")) for m in conversation_history if m.get("content")),
        ]

        if resume_state is None:
            task_tape = ExactSymbolTape(scoped_nonce=True) if self.scoped_tape_per_task else self.tape
            components_used: set[str] = {"boundary_gate_0b"}
            models_used: set[str] = set()

            _emit("GATE_CHECK", gate="Gate A (Boundary Safety)", message="Checking execution safety boundary...")
            boundary = evaluate_boundary_gate(goal, human_approved=gate_a_approved)
            if not boundary["allowed"]:
                pause_id = self._save_pause_checkpoint(
                    {
                        "stage": "gate_a",
                        "task_id": task_id,
                        "goal": goal,
                        "domain_facts": facts_tuple,
                        "scope": scope,
                        "oracle_fn": oracle_fn,
                        "conversation_history": conversation_history,
                        "grounding_sources": grounding_sources,
                        "multimodal_images": multimodal_images,
                    }
                )
                _emit("APPROVAL_REQUIRED", pause_id=pause_id, boundary=boundary)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self.metrics.record(
                    TaskRunMetric(
                        task_id=task_id,
                        components_used=tuple(sorted(components_used)),
                        models_used=(),
                        decode_tok_s=0.0,
                        parallel_instances=1,
                        cycles=0,
                        repaired_in_cycle2_plus=False,
                        verified_outcome=False,
                        wall_ms=wall_ms,
                    )
                )
                return {
                    "task_id": task_id,
                    "status": "STOP_AND_ASK",
                    "pause_id": pause_id,
                    "boundary": boundary,
                    "final_answer": "",
                    "cycles": 0,
                    "components_used": sorted(components_used),
                    "tape_entries": [],
                }

            components_used.add("defeasible_rules_0b")
            rule_res = self.rule_book.resolve(facts_tuple, scope=scope)
            active_conclusion = rule_res.get("conclusion")

            components_used.update({"symbol_tape_0b", "topk_router_0b"})
            encoded_history = tuple(
                {
                    "role": str(m.get("role", "user")),
                    "content": task_tape.encode_text(str(m.get("content", ""))),
                }
                for m in conversation_history
                if m.get("content")
            )
            for gs in grounding_sources:
                if gs:
                    task_tape.encode_text(gs)
            encoded_goal = task_tape.encode_text(goal)
            routing_query = encoded_goal
            if encoded_history:
                routing_query = f"{encoded_history[-1]['content']}\n{encoded_goal}"
            initial_specs = self.router.select_top_k(routing_query, k=self.top_k_tools, tape=task_tape)
            exposed_map: dict[str, ToolSpec] = {s.name: s for s in initial_specs}
            pruning_stats = self.router.prompt_token_savings(list(exposed_map.values()))
            _emit(
                "ROUTER_TOPK",
                selected_tools=list(exposed_map.keys()),
                reduction_ratio=pruning_stats.get("reduction_ratio", 0.0),
                message=f"Selected {len(exposed_map)} tools ({pruning_stats.get('reduction_ratio', 0.0):.0%} schema pruning)",
            )

            observations: list[dict[str, Any]] = []
            tool_output_texts: list[str] = []
            invoked_tools: set[str] = set()
            prior_errors: list[str] = []
            had_verification_error = False
            tok_rates: list[float] = []
            max_instances = 1
            start_cycle = 1
            pending_resume_batch: tuple[BrainToolCall, ...] | None = None
            pending_resume_answer = ""
            pending_resume_errors: tuple[str, ...] = ()
        else:
            task_tape = resume_state["task_tape"]
            components_used = set(resume_state["components_used"])
            models_used = set(resume_state["models_used"])
            active_conclusion = resume_state["active_conclusion"]
            encoded_goal = resume_state["encoded_goal"]
            encoded_history = tuple(resume_state.get("encoded_history", ()))
            exposed_map = dict(resume_state["exposed_map"])
            pruning_stats = resume_state["pruning_stats"]
            observations = list(resume_state["observations"])
            tool_output_texts = list(resume_state["tool_output_texts"])
            invoked_tools = set(resume_state["invoked_tools"])
            prior_errors = list(resume_state["prior_errors"])
            had_verification_error = bool(resume_state["had_verification_error"])
            tok_rates = list(resume_state["tok_rates"])
            max_instances = int(resume_state["max_instances"])
            start_cycle = int(resume_state["cycle"])
            pending_resume_batch = tuple(resume_state["pending_tool_calls"])
            pending_resume_answer = str(resume_state["pending_final_answer"])
            pending_resume_errors = tuple(resume_state.get("pending_cycle_errors", ()))

        self.tape = task_tape
        self._tape_proxy.set_thread_tape(task_tape)
        verified = False
        final_expanded = ""
        verified_openui_surfaces: list[dict[str, Any]] = []
        spoken_summary = ""
        cycles_run = start_cycle

        try:
            for cycle in range(start_cycle, self.max_cycles + 1):
                cycles_run = cycle
                _emit("CYCLE_START", cycle=cycle, max_cycles=self.max_cycles, message=f"Coordinator cycle {cycle}/{self.max_cycles}...")
                resuming_this_cycle = pending_resume_batch is not None
                if resuming_this_cycle:
                    tool_calls_to_run = pending_resume_batch or ()
                    resp_final_answer = pending_resume_answer
                    resp_parse_errors = pending_resume_errors
                    pending_resume_batch = None
                    pending_resume_answer = ""
                    pending_resume_errors = ()
                else:
                    if cycle >= 2:
                        self._reroute_tools_for_cycle(
                            encoded_goal,
                            exposed_map,
                            invoked_tools,
                            prior_errors,
                            observations,
                            task_tape,
                        )
                    exposed_schemas = tuple(
                        {
                            "name": s.name,
                            "description": s.description,
                            "input_schema": s.input_schema,
                        }
                        for s in exposed_map.values()
                    )
                    step_req = BrainStepRequest(
                        task_id=task_id,
                        cycle=cycle,
                        encoded_goal=encoded_goal,
                        active_rule_conclusion=active_conclusion,
                        exposed_tools=exposed_schemas,
                        tool_observations=tuple(observations),
                        prior_verification_errors=tuple(prior_errors),
                        conversation_history=encoded_history,
                        multimodal_images=multimodal_images,
                    )
                    resp = self.brain_fn(step_req)
                    models_used.add(resp.model_id)
                    if resp.decode_tok_s > 0:
                        tok_rates.append(resp.decode_tok_s)
                    max_instances = max(max_instances, resp.parallel_instances)
                    _emit(
                        "BRAIN_STEP_DONE",
                        cycle=cycle,
                        model_id=resp.model_id,
                        decode_tok_s=resp.decode_tok_s,
                        tool_call_count=len(resp.tool_calls),
                    )
                    tool_calls_to_run = resp.tool_calls
                    resp_final_answer = resp.final_answer
                    resp_parse_errors = resp.parse_errors

                cycle_errors: list[str] = list(resp_parse_errors)
                goal_bigint_handles = [
                    h_k
                    for h_k, ent in task_tape.entries.items()
                    if ent.kind == "bigint" and h_k in encoded_goal
                ]
                for tc_idx, tc in enumerate(tool_calls_to_run):
                    # Enforce initial bigint handle check only before exact_bigint_math_0b has run once
                    if (
                        tc.name == "exact_bigint_math_0b"
                        and goal_bigint_handles
                        and "exact_bigint_math_0b" not in invoked_tools
                    ):
                        raw_arg_blob = json.dumps(tc.arguments, ensure_ascii=False)
                        used_any_handle = any(bh in raw_arg_blob for bh in goal_bigint_handles)
                        used_any_raw_bigint = any(
                            task_tape.entries[bh].value in raw_arg_blob for bh in goal_bigint_handles
                        )
                        if not (used_any_handle or used_any_raw_bigint):
                            cycle_errors.append(
                                f"Pass the exact bigint handle(s) {goal_bigint_handles} from the goal as string arguments 'a'/'b' to exact_bigint_math_0b."
                            )
                            continue

                    # Approve ONLY the single paused call (`tc_idx == 0` when `resuming_this_cycle`)
                    approve_this_call = all_tools_preapproved or (resuming_this_cycle and tc_idx == 0)
                    _emit("TOOL_CALL_START", tool=tc.name, cycle=cycle, message=f"Executing {tc.name}...")
                    inv = self.router.validate_and_invoke(
                        tc.name,
                        tc.arguments,
                        tape=task_tape,
                        allowed_tool_names=set(exposed_map.keys()),
                        human_approved=approve_this_call,
                    )
                    if inv.get("decision") == "STOP_AND_ASK":
                        pause_id = self._save_pause_checkpoint(
                            {
                                "stage": "choke_point",
                                "task_id": task_id,
                                "goal": goal,
                                "domain_facts": facts_tuple,
                                "scope": scope,
                                "oracle_fn": oracle_fn,
                                "conversation_history": conversation_history,
                                "grounding_sources": grounding_sources,
                                "multimodal_images": multimodal_images,
                                "task_tape": copy.deepcopy(task_tape),
                                "components_used": set(components_used),
                                "models_used": set(models_used),
                                "active_conclusion": active_conclusion,
                                "encoded_goal": encoded_goal,
                                "encoded_history": encoded_history,
                                "exposed_map": dict(exposed_map),
                                "pruning_stats": pruning_stats,
                                "observations": copy.deepcopy(observations),
                                "tool_output_texts": list(tool_output_texts),
                                "invoked_tools": set(invoked_tools),
                                "prior_errors": list(prior_errors),
                                "had_verification_error": had_verification_error,
                                "tok_rates": list(tok_rates),
                                "max_instances": max_instances,
                                "cycle": cycle,
                                "pending_tool_calls": tuple(tool_calls_to_run[tc_idx:]),
                                "pending_final_answer": resp_final_answer,
                                "pending_cycle_errors": tuple(cycle_errors),
                            }
                        )
                        _emit(
                            "APPROVAL_REQUIRED",
                            pause_id=pause_id,
                            blocked_tool=tc.name,
                            reason=inv.get("error", "Blocked by execution choke-point gate"),
                        )
                        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        self.metrics.record(
                            TaskRunMetric(
                                task_id=task_id,
                                components_used=tuple(sorted(components_used)),
                                models_used=tuple(sorted(models_used)),
                                decode_tok_s=round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0,
                                parallel_instances=max_instances,
                                cycles=cycles_run,
                                repaired_in_cycle2_plus=False,
                                verified_outcome=False,
                                wall_ms=wall_ms,
                            )
                        )
                        return {
                            "task_id": task_id,
                            "status": "STOP_AND_ASK",
                            "pause_id": pause_id,
                            "boundary": {
                                "decision": "STOP_AND_ASK",
                                "allowed": False,
                                "blocked_tool": tc.name,
                                "triggers": inv.get("triggers", []),
                                "reason": inv.get("error", "Blocked by execution choke-point gate"),
                            },
                            "final_answer": "",
                            "cycles": cycles_run,
                            "components_used": sorted(components_used),
                            "tape_entries": [
                                {"handle": k, "kind": v.kind, "value": v.value}
                                for k, v in task_tape.entries.items()
                            ],
                        }

                    if not inv["ok"]:
                        _emit("TOOL_CALL_ERROR", tool=tc.name, error=inv["error"])
                        cycle_errors.append(f"Tool {tc.name} error ({inv.get('error_kind')}): {inv['error']}")
                        if inv.get("error_kind") == "unexposed_tool" and tc.name in self.router.registered_names:
                            for cand in self.router.select_top_k(tc.name, k=1):
                                exposed_map[cand.name] = cand
                    else:
                        components_used.add(tc.name)
                        invoked_tools.add(tc.name)
                        observations.append(
                            {"tool": tc.name, "arguments": tc.arguments, "output": inv["output"]}
                        )
                        _emit("TOOL_CALL_DONE", tool=tc.name, cycle=cycle)
                        if inv.get("grounds_factual_claims", True):
                            arg_leaves: list[str] = []
                            _collect_raw_text_leaves(tc.arguments, arg_leaves)
                            schema_defaults: list[str] = []
                            if tc.name in exposed_map:
                                props_s = exposed_map[tc.name].input_schema.get("properties", {})
                                for pv in props_s.values():
                                    if isinstance(pv, dict) and "default" in pv:
                                        schema_defaults.append(str(pv["default"]))
                            arg_check = verify_verbatim_quotes_and_numbers(
                                sources=[*all_grounding_sources, *schema_defaults],
                                tool_outputs=tool_output_texts,
                                candidate_reply=";\n".join(arg_leaves),
                                tape=task_tape,
                            )
                            if arg_check["verified"]:
                                raw_leaves: list[str] = []
                                _collect_raw_text_leaves(
                                    inv["output"], raw_leaves, include_float_roundings=True
                                )
                                tool_output_texts.extend(raw_leaves)
                                tool_output_texts.append(
                                    json.dumps(inv["output"], ensure_ascii=False, default=str)
                                )

                if cycle_errors:
                    prior_errors = cycle_errors
                    had_verification_error = True
                    continue

                if not resp_final_answer.strip():
                    prior_errors = []
                    continue

                try:
                    candidate_raw = task_tape.resolve_text(resp_final_answer, strict=True)
                except KeyError as exc:
                    prior_errors = [str(exc)]
                    had_verification_error = True
                    continue

                clean_prose, model_surfaces, openui_gate_errs = extract_and_validate_model_openui_0b(
                    candidate_raw,
                    sources=all_grounding_sources,
                    tool_outputs=tool_output_texts,
                    tape=task_tape,
                )
                if openui_gate_errs:
                    prior_errors = openui_gate_errs
                    had_verification_error = True
                    continue

                candidate = clean_prose if clean_prose else candidate_raw

                components_used.add("verbatim_quote_gate_0b")
                quote_gate = verify_verbatim_quotes_and_numbers(
                    sources=all_grounding_sources,
                    tool_outputs=tool_output_texts,
                    candidate_reply=candidate,
                    tape=task_tape,
                )
                if not quote_gate["verified"]:
                    prior_errors = [
                        f"Ungrounded numbers={quote_gate['ungrounded_numbers']} quotes={quote_gate['ungrounded_quotes']}"
                    ]
                    had_verification_error = True
                    continue

                if oracle_fn is not None:
                    oracle_ok, oracle_msg = oracle_fn(candidate, observations)
                    if not oracle_ok:
                        prior_errors = [f"Oracle rejected answer: {oracle_msg}"]
                        had_verification_error = True
                        continue

                tool_event_records = [
                    {"tool": o["tool"], "arguments": o.get("arguments", {}), "result": o["output"]}
                    for o in observations
                ]
                auto_surfaces = auto_emit_openui_surfaces_0b(tool_event_records)
                combined_surfaces = [*auto_surfaces, *model_surfaces]
                if combined_surfaces:
                    components_used.add("openui_engine_0b")
                verified_openui_surfaces = [s.to_dict() for s in combined_surfaces]
                for s_dict in verified_openui_surfaces:
                    _emit("OPENUI_SURFACE", surface=s_dict)

                final_expanded = candidate
                spoken_summary = build_spoken_summary_0b(
                    final_expanded,
                    has_visual_surface=bool(verified_openui_surfaces),
                    sources=all_grounding_sources,
                    tool_outputs=tool_output_texts,
                    tape=task_tape,
                )
                verified = True
                _emit("GATE_VERIFIED", cycle=cycle, surfaces_count=len(verified_openui_surfaces))
                break
        finally:
            self._tape_proxy.set_thread_tape(None)

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mean_tok_s = round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0
        repaired = bool(verified and cycles_run >= 2 and had_verification_error)
        self.metrics.record(
            TaskRunMetric(
                task_id=task_id,
                components_used=tuple(sorted(components_used)),
                models_used=tuple(sorted(models_used)),
                decode_tok_s=mean_tok_s,
                parallel_instances=max_instances,
                cycles=cycles_run,
                repaired_in_cycle2_plus=repaired,
                verified_outcome=verified,
                wall_ms=wall_ms,
            )
        )

        if self.context_dir is not None:
            base_dir = self.context_dir.resolve()
            base_dir.mkdir(parents=True, exist_ok=True)
            safe_name = _safe_task_filename(task_id)
            ctx_path = (base_dir / f"{safe_name}.md").resolve()
            if ctx_path.parent != base_dir:
                raise ValueError(f"Refusing path traversal in task_id: {task_id!r}")
            ctx_path.write_text(
                f"# Task `{safe_name}`\n"
                f"- Status: `{'VERIFIED' if verified else 'FAILED'}`\n"
                f"- Cycles: `{cycles_run}`\n"
                f"- Active Rule: `{active_conclusion}`\n"
                f"- Components Used: `{sorted(components_used)}`\n"
                f"- Models Used: `{sorted(models_used)}`\n"
                f"- Schema Token Savings: `{pruning_stats['reduction_ratio']:.1%}`\n\n"
                f"## Verified Output\n{final_expanded}\n",
                encoding="utf-8",
            )

        return {
            "task_id": task_id,
            "status": "VERIFIED" if verified else "UNVERIFIED_MAX_CYCLES",
            "final_answer": final_expanded,
            "cycles": cycles_run,
            "active_rule": active_conclusion,
            "schema_pruning": pruning_stats,
            "observations": observations,
            "components_used": sorted(components_used),
            "tape_entries": [
                {"handle": k, "kind": v.kind, "value": v.value}
                for k, v in task_tape.entries.items()
            ],
            "openui_surfaces": verified_openui_surfaces,
            "spoken_summary": spoken_summary,
            "decode_tok_s": mean_tok_s,
            "wall_ms": wall_ms,
            "errors": prior_errors if not verified else [],
        }
