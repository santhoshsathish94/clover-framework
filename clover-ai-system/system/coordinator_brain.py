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

from concurrent.futures import ThreadPoolExecutor
import contextvars
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Sequence
import urllib.request
import weakref

from .act_components import build_act_tool_specs
from .canary_ratchet import SystemMetricsLedger, TaskRunMetric
from .constitution import build_clover_system_constitution
from .defeasible_rules import DefeasibleRuleBook, evaluate_boundary_gate
from .openui_engine import (
    auto_emit_openui_surfaces_0b,
    build_openui_surface_from_spec_0b,
    build_spoken_summary_0b,
    extract_and_validate_model_openui_0b,
)
from .proprioception import check_embodied_self_consistency_0b
from .sense_hear_speak import build_hear_speak_tool_specs
from .sense_see import build_see_tool_specs
from .symbol_tape import ExactSymbolTape, verify_verbatim_quotes_and_numbers
from .tool_router import ToolSpec, TopKToolRouter

# Reuse audited `CloverContextRecord` & `CloverTodoStore` from `hg4-fusion-gateway` in-place (zero copy drift!)
_HG4_GATEWAY_DIR = Path(__file__).resolve().parents[1] / "src" / "tools" / "hg4-fusion-gateway"
if _HG4_GATEWAY_DIR.is_dir() and str(_HG4_GATEWAY_DIR) not in sys.path:
    sys.path.insert(0, str(_HG4_GATEWAY_DIR))

from clover_cycle_engine import CloverContextRecord  # type: ignore[import-not-found]
from clover_todo_store import CloverTodoStore  # type: ignore[import-not-found]


def resolve_verified_agents_md() -> tuple[Path, str]:
    """Locate repository `AGENTS.md` and return `(path, sha256_hex)` (fails closed if missing)."""
    env_override = (os.environ.get("CLOVER_AGENTS_MD") or "").strip()
    candidates = [
        Path(env_override) if env_override else None,
        Path(__file__).resolve().parents[2] / "AGENTS.md",
        Path("/workspace/clover-framework/AGENTS.md"),
        Path("/mnt/nvme1/clover-system-live/repo/AGENTS.md"),
    ]
    for cand in candidates:
        if cand is not None and cand.is_file():
            raw = cand.read_bytes()
            return cand, hashlib.sha256(raw).hexdigest()
    raise FileNotFoundError("Could not locate authoritative Clover AGENTS.md specification.")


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
    task_id: str = ""
    cycle: int = 1
    encoded_goal: str = ""
    active_rule_conclusion: str | None = None
    exposed_tools: tuple[dict[str, Any], ...] = ()
    tool_observations: tuple[dict[str, Any], ...] = ()
    prior_verification_errors: tuple[str, ...] = ()
    conversation_history: tuple[dict[str, str], ...] = ()
    multimodal_images: tuple[dict[str, str], ...] = ()
    l0_packets: tuple[dict[str, Any], ...] = ()
    reasoning_effort: str = ""
    tail_context_note: str = ""
    tape_legend: tuple[tuple[str, str, str], ...] = ()
    seed: int = 0
    stream_cb: Callable[[str], None] | None = None
    self_state: Any = None
    cancel_event: threading.Event | None = None
    role: str = "primary"
    owner_id: str = ""
    session_id: str = ""


@dataclass(frozen=True)
class BrainStepResponse:
    model_id: str
    tool_calls: tuple[BrainToolCall, ...] = ()
    final_answer: str = ""
    thought_text: str = ""
    decode_tok_s: float = 0.0
    model_ms: float = 0.0
    completion_tokens: int = 0
    parallel_instances: int = 1
    parse_errors: tuple[str, ...] = ()
    gpu_worker: int = -1
    endpoint_used: str = ""
    l39_out_f16_b64: str = ""
    l39_rms: float = 0.0
    l0_soft_tokens_fed: int = 0


_INLINE_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_XML_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([A-Za-z0-9_.-]+)>(.*?)</function>\s*</tool_call>", re.DOTALL
)
_XML_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_.-]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
_DISCERNMENT_TAG_RE = re.compile(
    r"\[\s*CLOVER_STATE\s*:\s*(PROCEED|ASK_CLARIFY|DO_NOT_KNOW|REFUSE)\s*\]", re.IGNORECASE
)
_STRICT_SOURCE_AUDIT_RE = re.compile(
    r"(?i)\b(?:label\s+says|according\s+to\s+the\s+(?:invoice|receipt|document)|ledger\s+settlement|dosage|\d+\s*(?:mg|mcg)\b|verbatim\s+quote|normalize\s+speech)\b"
)
_REAL_WORK_INTENT_RE = re.compile(
    r"(?i)(?:\b(?:"
    r"build|create|make\s+(?:a|an|me|the)\s+\w+|develop|implement|scaffold|set\s*up|install|pip\s+install|npm\s+install|"
    r"clone|git\s+(?:clone|status|diff|commit|checkout|branch|log)|pull\s+request|(?:raise|open|submit)\s+(?:a\s+)?pr\b|github\.com/|"
    r"write\s+(?:a\s+)?(?:file|script|app|tool|cli|server|api|module|package|tests?)|"
    r"save\s+(?:to|in)|edit\s+(?:file|the)|fix\s+(?:the\s+|an?\s+|open\s+)?(?:bug|issue|file|code|import|test)|debug|compile|"
    r"run\s+(?:command|pytest|tests?|the\s+script|the\s+app)|execute|workspace|custom\s+tool|register\s+tool|"
    r"(?:generate|draw|paint|render|sketch|illustrate)\b[^\n.;]{0,40}\b(?:image|picture|photo|art|logo|icon|poster|diagram|video|clip|animation)s?\b|"
    r"(?:look\s+at\s+(?:me|my|this)|can\s+you\s+see\s+(?:me|my|this)|what\s+am\s+i\s+(?:wearing|holding|doing|showing))|"
    r"search\s+(?:the\s+)?(?:web|internet|online)|look\s+up\s+online|fetch\s+https?://|scrape"
    r")\b|\b[A-Za-z0-9_./-]+\.(?:py|js|ts|tsx|rs|go|c|cpp|h|cu|java|sh|html|css|json|yaml|toml|sql|md|stl|png|mp4|webm)\b)"
)
_QUANT_TOOL_INTENT_RE = re.compile(
    r"(?i)(?:^\s*/(?:math|forecast|pi|ast)\b|\b(?:forecast|conformal|bbp|linear\s+system|constraint\s+schedule|factorial)\b|\b\d{7,}\b|\d+\s*(?:\*\*|\^)\s*\d{2,})"
)


_FEATURE_STOPWORDS = frozenset(
    {
        "a", "after", "also", "am", "an", "and", "app", "application", "build", "by", "can",
        "clean", "clip", "clone", "code", "com", "create", "develop", "do", "draw", "edit",
        "execute", "file", "files", "fix", "for", "from", "function", "generate", "git",
        "github", "help", "how", "http", "https", "i", "image", "implement", "in", "into",
        "is", "it", "just", "make", "me", "module", "more", "my", "new", "next", "now", "of",
        "on", "or", "photo", "picture", "please", "project", "python", "render", "repo",
        "repository", "run", "save", "script", "set", "setup", "short", "simple", "small",
        "some", "test", "tests", "that", "the", "then", "this", "to", "up", "update", "use",
        "using", "video", "with", "workspace", "write", "you",
    }
)


def derive_feature_slug_0b(goal: str, existing_features: Sequence[str] = ()) -> str:
    """Derive or match a feature-scoped slug (`e.g. 'url-shortener-cli'`) so unrelated features never mix Context/Todos."""
    tail = goal.split("User Request:")[-1].strip() if "User Request:" in goal else goal.strip()
    raw_words = re.findall(r"[a-z0-9]+", tail.lower())
    domain_tokens = [w for w in raw_words if len(w) >= 2 and w not in _FEATURE_STOPWORDS and not w.isdigit()]
    if not domain_tokens:
        domain_tokens = [w for w in raw_words if len(w) >= 2][:3] or ["feature"]

    tok_set = set(domain_tokens)
    best_existing = ""
    best_overlap = 0
    for feat in existing_features:
        f_toks = {t for t in feat.lower().split("-") if t and t not in _FEATURE_STOPWORDS}
        if not f_toks:
            continue
        overlap = len(tok_set & f_toks)
        # Reuse existing feature when >= 2 domain nouns match, or >= 50% of existing feature nouns match!
        if overlap > best_overlap and (overlap >= 2 or (overlap >= 1 and overlap / len(f_toks) >= 0.5)):
            best_overlap = overlap
            best_existing = feat
    if best_existing:
        return best_existing

    slug = "-".join(domain_tokens[:4])[:48].strip("-")
    return slug or "feature-work"


def classify_turn_intent_0b(
    goal: str,
    *,
    has_grounding_sources: bool = False,
    has_active_rule: bool = False,
    has_workspace_files: bool = False,
) -> str:
    """Classify a natural human turn into `'grounded_audit'`, `'real_work_agentic'`, `'math_or_quant'`, or `'direct_conversational'`."""
    tail = goal.split("User Request:")[-1].strip() if "User Request:" in goal else goal.strip()
    if re.match(r"(?i)^\s*/(?:math|forecast|pi|ast)\b", tail):
        return "math_or_quant"
    if has_grounding_sources or has_active_rule or _STRICT_SOURCE_AUDIT_RE.search(tail):
        return "grounded_audit"
    if _REAL_WORK_INTENT_RE.search(tail):
        return "real_work_agentic"
    if _QUANT_TOOL_INTENT_RE.search(tail):
        return "math_or_quant"
    if has_workspace_files and re.search(
        r"(?i)\b(?:add|update|change|refactor|remove|rename|wire|hook|endpoint|route|feature|test|"
        r"continue|proceed|finish|resume|commit|push|raise|review|status|diff|check|apply|merge|pr)\b"
        r"|(?i:\b(?:go\s+ahead|keep\s+going|do\s+it|open\s+(?:a\s+|the\s+)?pr|pull\s+request|try\s+again)\b)",
        tail,
    ):
        return "real_work_agentic"
    return "direct_conversational"


def strip_code_fences_and_tech_tokens_for_prose_gate(text: str) -> str:
    """Exclude fenced/inline code, semver strings (`v1.2.3`), and `file.py:42` citations from prose number checking (`Opus F8`)."""
    out = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    out = re.sub(r"`[^`\n]+`", " ", out)
    out = re.sub(r"\bv?\d+\.\d+\.\d+(?:[-+][A-Za-z0-9._-]+)?\b", " ", out)
    out = re.sub(r"\b[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,6}:\d+(?::\d+)?\b", " ", out)
    return out


def normalize_stagnation_signature(err_items: Sequence[str]) -> str:
    """Normalize failure messages (`Opus Stagnation #3`: strip timestamps, hex addrs, PIDs, temp paths) into a compact hash."""
    joined = " | ".join(str(e).strip() for e in err_items if str(e).strip())
    cleaned = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", joined)
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b", "TS", cleaned)
    cleaned = re.sub(r"(?i)\bpid[=:\s]+\d+\b", "pid=N", cleaned)
    cleaned = re.sub(r"(?:[A-Za-z]:\\|/tmp/|/var/tmp/|pytest-of-)[^\s'\":]+", "<TMP>", cleaned)
    cleaned = re.sub(r"\b\d+\.\d+\s*(?:ms|s|sec)\b", "<DUR>", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]


def normalize_grounded_url(raw_url: str) -> str:
    """Canonicalize an `http`/`https` URL for non-hallucination verification (`Opus Gate B Fix`)."""
    from urllib.parse import parse_qsl, unquote, urlencode, urlparse, urlunparse

    u = str(raw_url or "").strip()
    if not u:
        return ""
    try:
        parsed = urlparse(u)
    except Exception:
        return ""
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.netloc:
        return ""
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    clean_q = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in ("ref", "fbclid", "gclid")
    ]
    norm_path = unquote(parsed.path or "").rstrip("/") or "/"
    return urlunparse((scheme, host, norm_path, "", urlencode(sorted(clean_q)), ""))


def extract_web_sources_from_observations(
    observations: Sequence[dict[str, Any]],
    *,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Extract deduplicated, numbered web citations (`[1]..[limit]`) from `web_search_live` / `web_fetch_live` / subagent observations."""
    from urllib.parse import urlparse

    sources: list[dict[str, Any]] = []
    seen_norm: set[str] = set()

    def _add_url(url_s: str, title_s: str = "", snippet_s: str = "") -> None:
        if len(sources) >= limit:
            return
        norm_u = normalize_grounded_url(url_s)
        if not norm_u or norm_u in seen_norm:
            return
        seen_norm.add(norm_u)
        try:
            dom = urlparse(url_s).netloc.lower()
            if dom.startswith("www."):
                dom = dom[4:]
        except Exception:
            dom = "web"
        clean_title = " ".join(re.sub(r"<[^>]+>", " ", str(title_s or dom)).split()).strip() or dom
        clean_snip = " ".join(re.sub(r"<[^>]+>", " ", str(snippet_s or "")).split()).strip()[:220]
        sources.append(
            {
                "kind": "web",
                "index": len(sources) + 1,
                "url": str(url_s).strip(),
                "norm_url": norm_u,
                "domain": dom,
                "label": f"[{len(sources) + 1}] {dom}",
                "title": clean_title[:120],
                "snippet": clean_snip,
            }
        )

    for obs in observations or []:
        if not isinstance(obs, dict):
            continue
        t_name = str(obs.get("tool") or "")
        out = obs.get("output")
        if t_name == "web_search_live" and isinstance(out, dict):
            for hit in out.get("results") or []:
                if isinstance(hit, dict) and hit.get("url"):
                    _add_url(
                        str(hit["url"]),
                        str(hit.get("title") or ""),
                        str(hit.get("snippet") or hit.get("page_excerpt") or ""),
                    )
        elif t_name == "web_fetch_live" and isinstance(out, dict) and out.get("url"):
            _add_url(
                str(out["url"]),
                str(out.get("title") or ""),
                str(out.get("text") or out.get("content") or "")[:220],
            )
        elif t_name == "weather_forecast_live" and isinstance(out, dict) and out.get("ok") and out.get("source_url"):
            loc_nm = str(out.get("location_name") or "Live Weather")
            cur_w = out.get("current") if isinstance(out.get("current"), dict) else {}
            cond_s = str(cur_w.get("condition") or "").strip()
            temp_v = cur_w.get("temperature_c")
            snip_w = f"{loc_nm}: {temp_v}°C, {cond_s}".strip(" ,:") if temp_v is not None else loc_nm
            _add_url(
                str(out["source_url"]),
                f"Open-Meteo Weather & Air Quality — {loc_nm}",
                snip_w,
            )
        elif t_name == "clover_spawn_subagent" and isinstance(out, dict):
            sub_sum = str(out.get("summary") or "")
            for m_u in re.finditer(r"https?://[^\s)\]>\"']+", sub_sum):
                _add_url(m_u.group(0).rstrip(".,;:"))

    return sources


_PLACE_QUERY_INTENT_RE = re.compile(
    r"\b(?:restaurants?|cafes?|coffee\s+shops?|hotels?|resorts?|places?\s+to\s+(?:eat|visit|stay)|"
    r"eateries|street\s+food|bakeries|bars?|pubs?|gyms?|hospitals?|clinics?| malls?|attractions?|"
    r"tourist\s+spots?|things\s+to\s+do\s+in|nearby|near\s+me)\b",
    re.IGNORECASE,
)


def enrich_grounded_links_places_and_followups(
    *,
    goal_text: str,
    answer_text: str,
    spoken_summary: str,
    observations: Sequence[dict[str, Any]],
    origin_coords: tuple[float, float] | None = None,
    default_locality_hint: str = "",
) -> dict[str, Any]:
    """Verify/sanitize URLs against tool outputs, expand `{{maps:...}}`, build zero-latency `places_deck`, and extract `follow_ups`."""
    from urllib.parse import quote_plus

    valid_origin: tuple[float, float] | None = None
    if (
        origin_coords is not None
        and len(origin_coords) == 2
        and isinstance(origin_coords[0], (int, float))
        and isinstance(origin_coords[1], (int, float))
        and not isinstance(origin_coords[0], bool)
        and not isinstance(origin_coords[1], bool)
        and math.isfinite(float(origin_coords[0]))
        and math.isfinite(float(origin_coords[1]))
        and -90.0 <= float(origin_coords[0]) <= 90.0
        and -180.0 <= float(origin_coords[1]) <= 180.0
    ):
        valid_origin = (float(origin_coords[0]), float(origin_coords[1]))

    def _build_maps_url(q_dest: str) -> str:
        if valid_origin is not None:
            return f"https://www.google.com/maps/dir/?api=1&destination={quote_plus(q_dest)}"
        return f"https://www.google.com/maps/search/?api=1&query={quote_plus(q_dest)}"

    web_sources = extract_web_sources_from_observations(observations, limit=8)
    allowed_norm_urls = {s["norm_url"] for s in web_sources}
    allowed_domains_to_src: dict[str, dict[str, Any]] = {}
    for s in web_sources:
        allowed_domains_to_src.setdefault(s["domain"], s)

    text = str(answer_text or "")

    # 1. Extract & remove [[followups: A | B | C]] from prose before rendering / speaking
    follow_ups: list[str] = []
    def _pull_followups(m_f: re.Match[str]) -> str:
        for part in m_f.group(1).split("|"):
            clean_p = part.strip(" -•*\t\r\n")
            if 3 <= len(clean_p) <= 72 and clean_p not in follow_ups:
                follow_ups.append(clean_p)
        return ""

    text = re.sub(r"\[\[followups?:\s*([^\]]+)\]\]", _pull_followups, text, flags=re.IGNORECASE).strip()

    # 2. Sanitize Markdown links `[Label](url)` against grounded web_sources (strip invented URLs, keep Label!)
    def _sanitize_md_link(m_l: re.Match[str]) -> str:
        lbl, raw_u = m_l.group(1), m_l.group(2).strip()
        if raw_u.startswith(("https://www.google.com/maps/search/", "https://www.google.com/maps/dir/")):
            return f"[{lbl}]({raw_u})"
        norm_u = normalize_grounded_url(raw_u)
        if norm_u and norm_u in allowed_norm_urls:
            return f"[{lbl}]({raw_u})"
        # Allow domain-root match if exact domain came from web_sources
        try:
            from urllib.parse import urlparse
            dom_c = urlparse(raw_u).netloc.lower()
            if dom_c.startswith("www."):
                dom_c = dom_c[4:]
            if dom_c in allowed_domains_to_src:
                return f"[{lbl}]({allowed_domains_to_src[dom_c]['url']})"
        except Exception:
            pass
        return lbl

    text = re.sub(r"\[([^\]]+)\]\(\s*(https?://[^)\s]+)\s*\)", _sanitize_md_link, text)

    # 3. Extract `{{maps:Place, Locality}}` tokens and expand to verified Google Maps search/route URLs!
    explicit_places: list[str] = []

    def _expand_maps_tok(m_m: re.Match[str]) -> str:
        q_place = " ".join(m_m.group(1).split()).strip(" ,")
        if not q_place:
            return ""
        if q_place not in explicit_places:
            explicit_places.append(q_place)
        maps_u = _build_maps_url(q_place)
        return f"[📍 Maps]({maps_u})"

    text = re.sub(r"\{\{maps:\s*([^}]+)\}\}", _expand_maps_tok, text, flags=re.IGNORECASE)

    # 4. Build zero-latency interactive `places_deck` when local places/restaurants were queried or {{maps:...}} used!
    places_deck: list[dict[str, Any]] = []
    is_place_query = bool(explicit_places) or (bool(web_sources) and bool(_PLACE_QUERY_INTENT_RE.search(goal_text or "")))
    if is_place_query:
        # Try to extract locality hint from goal or web_search_live query, falling back to `default_locality_hint`
        locality_hint = ""
        for obs in observations or []:
            if isinstance(obs, dict) and obs.get("tool") == "web_search_live":
                q_obs = str((obs.get("arguments") or {}).get("query") or "")
                m_loc = re.search(r"\b(?:in|near|around)\s+([A-Za-z][A-Za-z\s,]{2,40})", q_obs, re.IGNORECASE)
                if m_loc:
                    cand_loc = m_loc.group(1).strip(" ,.?")
                    if cand_loc.lower() not in ("me", "my location", "here", "current location"):
                        locality_hint = cand_loc
                        break
        if not locality_hint and default_locality_hint:
            locality_hint = str(default_locality_hint).strip(" ,")

        def _match_best_source(p_name_s: str) -> dict[str, Any] | None:
            p_tok = p_name_s.split(",")[0].split("(")[0].strip().lower()
            for ws in web_sources:
                hay = f"{ws['title']} {ws['snippet']}".lower()
                if p_tok and len(p_tok) >= 3 and p_tok in hay:
                    return ws
            return web_sources[0] if web_sources else None

        # Priority 1: Use exact `{{maps:Place Name, Locality}}` entities emitted by the model!
        lines_all = text.splitlines()
        if explicit_places:
            seen_exp: set[str] = set()
            for q_raw in explicit_places[:8]:
                disp_name = q_raw.split(",")[0].strip() or q_raw
                if disp_name.lower() in seen_exp:
                    continue
                seen_exp.add(disp_name.lower())
                q_dest_exp = (
                    f"{q_raw}, {locality_hint}"
                    if ("," not in q_raw and locality_hint and locality_hint.lower() not in q_raw.lower())
                    else q_raw
                )
                maps_url = _build_maps_url(q_dest_exp if valid_origin is None else q_raw)
                summary_bits: list[str] = []
                for idx_l, ln_s in enumerate(lines_all):
                    if _build_maps_url(q_raw) in ln_s or disp_name.lower() in ln_s.lower():
                        cleaned_same = re.sub(r"\[📍 Maps\]\([^)]+\)", "", ln_s)
                        cleaned_same = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned_same)
                        cleaned_same = re.sub(r"\[\d{1,2}\]", "", cleaned_same)
                        cleaned_same = re.sub(r"^(?:#{1,4}|\d+\.|[-*])\s*", "", cleaned_same.strip())
                        cleaned_same = re.sub(r"^\*{1,2}[^*]+\*{1,2}\s*[:\-–—]?\s*", "", cleaned_same).strip()
                        if len(cleaned_same) >= 12:
                            summary_bits.append(cleaned_same)
                        for nxt in lines_all[idx_l + 1 : idx_l + 4]:
                            ns = nxt.strip()
                            if not ns or re.match(r"^(?:#{1,4}|\d+\.)\s", ns) or "[📍 Maps](" in ns:
                                break
                            ns_c = re.sub(r"^[-*]\s*", "", ns)
                            ns_c = re.sub(r"\*\*([^*]+)\*\*", r"\1", ns_c)
                            ns_c = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", ns_c)
                            ns_c = re.sub(r"\[\d{1,2}\]", "", ns_c).strip()
                            if ns_c:
                                summary_bits.append(ns_c)
                        break
                sum_txt = " · ".join(summary_bits)[:165]
                best_src = _match_best_source(disp_name)
                places_deck.append(
                    {
                        "name": disp_name,
                        "category": locality_hint[:28] if locality_hint else "Local Pick",
                        "summary": (sum_txt + ("…" if len(sum_txt) >= 165 else "")) if sum_txt else q_raw,
                        "maps_url": maps_url,
                        "source_url": best_src["url"] if best_src else "",
                        "source_domain": best_src["domain"] if best_src else "",
                        "source_index": best_src["index"] if best_src else 0,
                    }
                )

        # Priority 2 (Fallback when model omitted {{maps:...}}): parse top-level place bullets while skipping sub-attributes!
        cur_category = "Recommended"
        seen_place_names: set[str] = {p["name"].lower() for p in places_deck}
        for raw_ln in ([] if len(places_deck) >= 2 else lines_all):
            s_ln = raw_ln.strip()
            m_cat = re.match(r"^(?:#{1,3}|\d+\.)\s+\*{0,2}([^*:]{3,60})\*{0,2}$", s_ln)
            if m_cat and not s_ln.startswith(("-", "*")):
                cur_category = re.sub(r"\([^)]*\)", "", m_cat.group(1)).strip() or cur_category
                continue
            m_item = re.match(r"^(?:[-*]|\d+\.)\s+\*\*([^*]{2,70})\*\*\s*[:\-–—]?\s*(.*)$", s_ln)
            if not m_item:
                m_item = re.match(r"^(?:[-*]|\d+\.)\s+\[\*\*?([^\]*]{2,70})\*\*?\]\([^)]+\)\s*[:\-–—]?\s*(.*)$", s_ln)
            if m_item and len(places_deck) < 8:
                p_name = m_item.group(1).strip(" :-–—")
                if re.search(
                    r"^(?:brand|manufacturer|context|note|pros|cons|summary|key\s+ingredients|overview|tips|budget|delivery|"
                    r"best\s+for|must[- ]try|vibe|ambiance|ambience|location|address|price(?:\s+range)?|timings?|hours|"
                    r"specialty|specialties|rating|highlights?|why\s+visit|known\s+for|what\s+to\s+order)$"
                    r"|\b(?:options?|plans?|cuisine|platforms?|apps?|guides?|directories)\s*$",
                    p_name,
                    flags=re.IGNORECASE,
                ):
                    continue
                norm_p = p_name.lower()
                if norm_p in seen_place_names:
                    continue
                seen_place_names.add(norm_p)
                desc_raw = re.sub(r"\[📍 Maps\]\([^)]+\)", "", m_item.group(2)).strip()
                desc_clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", desc_raw)
                desc_clean = re.sub(r"\[\d{1,2}\]", "", desc_clean).strip(" :-–—.")
                q_maps = f"{p_name}, {locality_hint}" if (locality_hint and locality_hint.lower() not in p_name.lower()) else p_name
                maps_url = _build_maps_url(q_maps)
                best_src = _match_best_source(p_name)
                places_deck.append(
                    {
                        "name": p_name,
                        "category": cur_category[:32],
                        "summary": (desc_clean[:160] + ("…" if len(desc_clean) > 160 else "")) if desc_clean else cur_category,
                        "maps_url": maps_url,
                        "source_url": best_src["url"] if best_src else "",
                        "source_domain": best_src["domain"] if best_src else "",
                        "source_index": best_src["index"] if best_src else 0,
                    }
                )
        # If the model forgot {{maps:...}} on a place query, append [📍 Maps](...) to bullet items automatically!
        if places_deck and "[📍 Maps](" not in text:
            for pd in places_deck:
                esc_n = re.escape(pd["name"])
                text = re.sub(
                    rf"(\*\*{esc_n}\*\*)",
                    rf"\1 ([📍 Maps]({pd['maps_url']}))",
                    text,
                    count=1,
                )
        if len(places_deck) < 2:
            places_deck = []

    # 5. Smart deterministic fallback follow-ups ONLY when web sources or places exist (never noise on 'Hi'!)
    if not follow_ups:
        if places_deck:
            follow_ups = [
                "Pure vegetarian options nearby",
                "Best family-friendly spots with parking",
                "Budget-friendly options under ₹300",
            ]
        elif len(web_sources) >= 2:
            follow_ups = [
                "Compare the top options in a table",
                "What are the main pros, cons, and risks?",
                "Summarize key takeaways in 3 bullets",
            ]

    clean_spoken = re.sub(r"\[\[followups?:[^\]]+\]\]", "", str(spoken_summary or ""), flags=re.IGNORECASE)
    clean_spoken = re.sub(r"\{\{maps:[^}]+\}\}", "", clean_spoken, flags=re.IGNORECASE)
    clean_spoken = re.sub(r"\[📍 Maps\]\([^)]+\)", "", clean_spoken)
    clean_spoken = re.sub(r"\[([^\]]+)\]\(https?://[^)\s]+\)", r"\1", clean_spoken)
    clean_spoken = " ".join(clean_spoken.split()).strip()

    public_web_citations = [
        {
            "kind": "web",
            "index": s["index"],
            "url": s["url"],
            "domain": s["domain"],
            "label": s["label"],
            "title": s["title"],
            "snippet": s["snippet"],
        }
        for s in web_sources
    ]
    return {
        "final_answer": text,
        "spoken_summary": clean_spoken,
        "web_citations": public_web_citations,
        "places_deck": places_deck,
        "follow_ups": follow_ups[:3],
    }


def make_http_hg_brain_callable(
    endpoint_url: str,
    *,
    model_id: str = "qwen3.8-27b-hg4",
    api_key: str | None = None,
    timeout_sec: float = 60.0,
    max_tokens: int = 4096,
    supports_vision: bool = False,
    enable_openui_hint: bool = True,
    pinned_gpu_worker: int = -1,
) -> Callable[[BrainStepRequest], BrainStepResponse]:
    """Build an OpenAI-compatible HTTP client hook with 100% prefix-stable `messages[0]` & deterministic JSON (`Manus` + `Clover S7`)."""
    # Static byte-identical system prompt across ALL cycles (`Opus Section 2`) -> preserves 100% GPU LCP KV/GDN snapshot!
    base_sys_prompt = build_clover_system_constitution(enable_openui_hint=enable_openui_hint)

    def _call(req: BrainStepRequest) -> BrainStepResponse:
        def _humanize_handles(txt: str) -> str:
            if not req.tape_legend or "⟦" not in txt:
                return txt
            out_t = txt
            for h_tok, h_kind, h_val in req.tape_legend:
                if h_kind in ("url", "win_path", "unix_path") and len(h_val) <= 240:
                    out_t = out_t.replace(h_tok, h_val)
            return out_t

        messages: list[dict[str, Any]] = [{"role": "system", "content": base_sys_prompt}]
        for turn in req.conversation_history:
            role = turn.get("role", "user")
            if role in ("user", "assistant") and turn.get("content"):
                messages.append({"role": role, "content": _humanize_handles(str(turn["content"]))})

        goal_text = _humanize_handles(req.encoded_goal)
        if req.self_state is not None and hasattr(req.self_state, "render_header"):
            hdr_text = str(req.self_state.render_header() or "").strip()
            if hdr_text:
                goal_text = f"{hdr_text}\n\n{goal_text}"
        opaque_legend = [
            f"{h_tok} = {h_val}"
            for h_tok, h_kind, h_val in req.tape_legend
            if h_tok in goal_text and h_kind not in ("url", "win_path", "unix_path")
        ]
        if opaque_legend:
            goal_text = (
                f"{goal_text}\n\n[Exact Symbol Handles — copy handle or exact value verbatim, never guess: "
                + "; ".join(opaque_legend[:12])
                + "]"
            )
        if req.active_rule_conclusion:
            goal_text = f"{goal_text}\n\n[Active Domain Rule: {req.active_rule_conclusion}]"

        if supports_vision and req.multimodal_images:
            user_blocks: list[dict[str, Any]] = [{"type": "text", "text": goal_text}]
            for im in req.multimodal_images[:4]:
                mime = im.get("mime", "image/png")
                b64 = im.get("data_base64", "")
                if b64:
                    user_blocks.append(
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                    )
            messages.append({"role": "user", "content": user_blocks})
        else:
            messages.append({"role": "user", "content": goal_text})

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
                                    obs.get("arguments", {}),
                                    ensure_ascii=False,
                                    sort_keys=True,
                                    separators=(",", ":"),
                                ),
                            },
                        }
                    ],
                }
            )
            raw_obs_out = obs["output"]
            llm_obs_out = (
                {k: v for k, v in raw_obs_out.items() if not str(k).startswith("_")}
                if isinstance(raw_obs_out, dict)
                else raw_obs_out
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": obs["tool"],
                    "content": json.dumps(
                        llm_obs_out,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        default=str,
                    ),
                }
            )

        # Append Grounded Web Sources Index when web_search_live / web_fetch_live observations exist so the model
        # links named items to exact real URLs, emits {{maps:...}} for places, and preserves 100% of messages[0] GPU snapshot!
        web_src_rows = extract_web_sources_from_observations(list(req.tool_observations), limit=8)
        tail_notes: list[str] = []
        if web_src_rows and not req.prior_verification_errors:
            idx_lines = [f"[{s['index']}] {s['title']} — {s['url']}" for s in web_src_rows]
            tail_notes.append(
                "[Grounded Web Sources — MUST link & cite]:\n"
                + "\n".join(idx_lines)
                + "\nRules: "
                "(1) Link every named website, article, repo, product, or place as `[Name](exact_url_from_list_above)` and add `[1]`, `[2]` after claims — NEVER invent URLs! "
                "(2) If recommending physical places/restaurants/hotels/cafes/shops, append `{{maps:Exact Place Name, Area/City}}` right after each place name so Clover renders 1-click Google Maps directions & an interactive Place Explorer card! "
                "(3) End with 2–3 short, genuinely helpful follow-up options on one final line: `[[followups: Option 1 | Option 2 | Option 3]]`."
            )
        if req.prior_verification_errors:
            if req.tail_context_note:
                tail_notes.append(req.tail_context_note)
            tail_notes.append(
                "[Clover Outcome Gate Diagnostic — fix before answering]: "
                + "; ".join(req.prior_verification_errors)
            )
        if tail_notes:
            messages.append({"role": "user", "content": "\n\n".join(tail_notes)})

        sorted_exposed = sorted(req.exposed_tools, key=lambda t: str(t["name"]))
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in sorted_exposed
        ]
        payload_dict: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        if req.seed:
            payload_dict["seed"] = int(req.seed)
        if openai_tools:
            payload_dict["tools"] = openai_tools
        if req.l0_packets:
            payload_dict["x_clover_l0_packets"] = [dict(p) for p in req.l0_packets if isinstance(p, dict)]
        if req.reasoning_effort:
            payload_dict["reasoning_effort"] = str(req.reasoning_effort)

        headers = {"Content-Type": "application/json; charset=utf-8"}
        resolved_key = api_key if api_key is not None else os.environ.get("CLOVER_GATEWAY_API_KEY", "")
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"
        if req.role == "background":
            headers["X-Clover-Priority"] = "background"
        else:
            raw_sid = (req.session_id or (req.task_id if req.owner_id else "") or "").strip()
            eff_sid = re.sub(r"[^A-Za-z0-9._:-]", "_", raw_sid)[:128]
            if eff_sid:
                headers["X-Clover-Session"] = eff_sid
            if req.owner_id:
                headers["X-Clover-Owner"] = str(req.owner_id).strip()[:128]

        def _extract_visible_stream_prefix(raw_acc: str) -> str:
            s = _THINK_BLOCK_RE.sub("", raw_acc)
            if "<think>" in s:
                s = s.split("<think>", 1)[0]
            if "<tool_call>" in s:
                s = s.split("<tool_call>", 1)[0]
            s = _DISCERNMENT_TAG_RE.sub("", s)
            return s.lstrip()

        def _open_completion_req(use_stream: bool):
            p_copy = dict(payload_dict)
            if use_stream:
                p_copy["stream"] = True
                p_copy["stream_options"] = {"include_usage": True}
            else:
                p_copy.pop("stream", None)
                p_copy.pop("stream_options", None)
            b_bytes = json.dumps(p_copy, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            return urllib.request.urlopen(
                urllib.request.Request(endpoint_url, data=b_bytes, headers=headers, method="POST"),
                timeout=timeout_sec,
            )

        try:
            resp_ctx = _open_completion_req(req.stream_cb is not None)
        except urllib.error.HTTPError:
            if req.stream_cb is None:
                raise
            resp_ctx = _open_completion_req(False)

        with resp_ctx as resp:
            resp_hdrs = getattr(resp, "headers", None)
            ctype = (resp_hdrs.get("Content-Type") or "").lower() if resp_hdrs is not None else ""
            if req.stream_cb is not None and "text/event-stream" in ctype:
                content_chunks: list[str] = []
                reasoning_chunks: list[str] = []
                tc_acc: dict[int, dict[str, Any]] = {}
                tel: dict[str, Any] = {}
                timings: dict[str, Any] = {}
                usage_d: dict[str, Any] = {}
                data: dict[str, Any] = {}
                last_emit_t = 0.0
                emitted_first = False
                while True:
                    if req.cancel_event is not None and req.cancel_event.is_set():
                        break
                    raw_ln = resp.readline()
                    if not raw_ln:
                        break
                    ln_s = raw_ln.decode("utf-8", errors="replace").strip()
                    if not ln_s.startswith("data:"):
                        continue
                    data_s = ln_s[5:].strip()
                    if not data_s or data_s == "[DONE]":
                        if data_s == "[DONE]":
                            break
                        continue
                    try:
                        ev_j = json.loads(data_s)
                    except Exception:
                        continue
                    if isinstance(ev_j.get("x_clover_telemetry"), dict):
                        tel = ev_j["x_clover_telemetry"]
                    if isinstance(ev_j.get("timings"), dict):
                        timings = ev_j["timings"]
                    if isinstance(ev_j.get("usage"), dict):
                        usage_d = ev_j["usage"]
                    choices = ev_j.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                    if r_piece:
                        reasoning_chunks.append(str(r_piece))
                    c_piece = delta.get("content")
                    if c_piece:
                        content_chunks.append(str(c_piece))
                        now_m = time.monotonic()
                        if not emitted_first or (now_m - last_emit_t) >= 0.030:
                            vis = _extract_visible_stream_prefix("".join(content_chunks))
                            if vis:
                                emitted_first = True
                                last_emit_t = now_m
                                try:
                                    req.stream_cb(vis)
                                except Exception:
                                    pass
                    for tc_d in delta.get("tool_calls") or []:
                        idx_tc = int(tc_d.get("index", 0))
                        slot = tc_acc.setdefault(idx_tc, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        if tc_d.get("id"):
                            slot["id"] = str(tc_d["id"])
                        fn_d = tc_d.get("function") or {}
                        if fn_d.get("name"):
                            slot["function"]["name"] += str(fn_d["name"])
                        if fn_d.get("arguments"):
                            slot["function"]["arguments"] += str(fn_d["arguments"])
                content = "".join(content_chunks)
                if emitted_first:
                    vis_final = _extract_visible_stream_prefix(content)
                    if vis_final:
                        try:
                            req.stream_cb(vis_final)
                        except Exception:
                            pass
                comp_toks = int(usage_d.get("completion_tokens") or 0)
                raw_calls = [tc_acc[k] for k in sorted(tc_acc)]
                msg = {"reasoning_content": "".join(reasoning_chunks)}
            else:
                data = json.loads(resp.read().decode("utf-8"))
                msg = data["choices"][0]["message"]
                content = msg.get("content") or ""
                comp_toks = int(data.get("usage", {}).get("completion_tokens") or 0)
                tel = data.get("x_clover_telemetry") or {}
                timings = data.get("timings") or {}
                raw_calls = list(msg.get("tool_calls") or [])

        # Read ONLY true engine-measured GPU decode tok/s & model_ms (`x_clover_telemetry` / `timings`);
        # NEVER divide completion_tokens by client HTTP round-trip + queue wait time!
        engine_tok_s = float(
            tel.get("decode_tokens_per_sec")
            or tel.get("decode_tok_per_s")
            or timings.get("predicted_per_second")
            or 0.0
        )
        steps_list = tel.get("steps") or []
        if steps_list:
            engine_model_ms = sum(
                float(s.get("prefill_ms") or 0.0) + float(s.get("decode_ms") or 0.0)
                for s in steps_list
            )
        else:
            engine_model_ms = float(tel.get("wall_ms") or timings.get("predicted_ms") or 0.0)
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

        # Qwen3-Coder XML tool-call format (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`)
        if not parsed_calls and "<function=" in content:
            for m_xml in _XML_TOOL_CALL_RE.finditer(content):
                fn_name = m_xml.group(1).strip()
                raw_params = m_xml.group(2)
                arg_dict = {}
                for m_p in _XML_PARAM_RE.finditer(raw_params):
                    pk = m_p.group(1).strip()
                    pv_raw = m_p.group(2)
                    pv_trim = pv_raw.strip()
                    if pv_trim in ("true", "false") or re.fullmatch(r"-?\d+(?:\.\d+)?", pv_trim) or (
                        (pv_trim.startswith("{") and pv_trim.endswith("}"))
                        or (pv_trim.startswith("[") and pv_trim.endswith("]"))
                    ):
                        try:
                            arg_dict[pk] = json.loads(pv_trim)
                            continue
                        except Exception:
                            pass
                    arg_dict[pk] = pv_raw
                if fn_name:
                    parsed_calls.append(BrainToolCall(name=fn_name, arguments=arg_dict))
            if parsed_calls:
                content = _XML_TOOL_CALL_RE.sub("", content).strip()

        if not parsed_calls and not parse_errors and ("<tool_call" in content or "<function=" in content):
            parse_errors.append("Unparsed <tool_call> / <function=> markup detected; emit valid JSON tool arguments.")

        thought_parts: list[str] = []
        raw_reasoning = msg.get("reasoning_content") or msg.get("reasoning") or tel.get("reasoning_content") or ""
        if isinstance(raw_reasoning, str) and raw_reasoning.strip():
            thought_parts.append(raw_reasoning.strip())
        for m_th in _THINK_BLOCK_RE.finditer(content):
            if m_th.group(1).strip():
                thought_parts.append(m_th.group(1).strip())
        clean_content = _THINK_BLOCK_RE.sub("", content).strip()
        if parsed_calls and clean_content:
            thought_parts.append(clean_content)
        thought_combined = "\n\n".join(thought_parts).strip()[:2000]

        gpu_w = int(data.get("x_clover_gpu_worker", pinned_gpu_worker))
        return BrainStepResponse(
            model_id=model_id,
            tool_calls=tuple(parsed_calls),
            final_answer="" if (parsed_calls or parse_errors) else clean_content,
            thought_text=thought_combined,
            decode_tok_s=round(engine_tok_s, 2),
            model_ms=round(engine_model_ms, 2),
            completion_tokens=comp_toks,
            parallel_instances=max(1, int(data.get("x_clover_parallel_instances", 1))),
            parse_errors=tuple(parse_errors),
            gpu_worker=gpu_w,
            endpoint_used=endpoint_url,
            l39_out_f16_b64=str(tel.get("x_clover_l39_f16_b64") or ""),
            l39_rms=float(tel.get("x_clover_l39_rms") or 0.0),
            l0_soft_tokens_fed=int(tel.get("x_clover_l0_soft_tokens") or 0),
        )

    return _call


_ACTIVE_TAPE_CVAR: contextvars.ContextVar[ExactSymbolTape | None] = contextvars.ContextVar(
    "clover_active_symbol_tape", default=None
)


class _ActiveTapeProxy:
    """ContextVar-isolated `ExactSymbolTape` proxy (`Opus F9`: zero cross-thread bleed across `ThreadPoolExecutor` workers!)."""

    def __init__(self, owner: "CloverCoordinatorBrain") -> None:
        self._owner = owner

    def set_thread_tape(self, tape: ExactSymbolTape | None) -> contextvars.Token[ExactSymbolTape | None]:
        return _ACTIVE_TAPE_CVAR.set(tape)

    @staticmethod
    def reset_thread_tape(token: contextvars.Token[ExactSymbolTape | None]) -> None:
        _ACTIVE_TAPE_CVAR.reset(token)

    def __getattr__(self, name: str) -> Any:
        active = _ACTIVE_TAPE_CVAR.get() or self._owner.tape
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


_PARALLEL_SAFE_READ_TOOLS: frozenset[str] = frozenset(
    {
        "memory_recall",
        "web_search_live",
        "web_fetch_live",
        "weather_forecast_live",
        "workspace_read_file",
        "workspace_search",
        "workspace_list_files",
        "exact_bigint_math_0b",
        "conformal_forecast_0b",
        "inspect_code_ast_0b",
        "clover_model_search_hf",
        "clover_tool_search",
    }
)


def _detect_direct_media_tool_0b(goal_text: str) -> str:
    """Deterministic `0B` detector for unambiguous media-generation prompts (including noun-phrase follow-ups like 'a video of him walking')."""
    user_part = goal_text.rsplit("User Request:", 1)[-1].strip().lower()
    if re.search(
        r"\b(?:generate|make|create|render)\s+(?:a\s+|an\s+|me\s+a\s+|the\s+)?(?:[\w-]+\s+){0,4}(?:video|clip|mp4)\b"
        r"|^(?:now\s+|and\s+|please\s+)?(?:a|an)\s+(?:[\w-]+\s+){0,4}(?:video|clip)\s+(?:of|showing|where|with)\b",
        user_part,
    ):
        return "workspace_generate_video"
    if re.search(
        r"\b(?:sing|compose)\s+(?:a\s+|me\s+a\s+)?(?:[\w-]+\s+){0,4}(?:song|melody|tune|lullaby|rap)\b"
        r"|\b(?:generate|make|create)\s+(?:a\s+|me\s+a\s+)?(?:[\w-]+\s+){0,4}song\b",
        user_part,
    ):
        return "workspace_generate_song"
    if re.search(
        r"\b(?:generate|make|create|draw|render)\s+(?:a\s+|an\s+|me\s+a\s+|the\s+)?(?:(?:[\w-]+\s+){0,4}(?:image|picture|photo|illustration)|view\s+of)\b"
        r"|^(?:now\s+|and\s+|please\s+)?(?:a|an)\s+(?:[\w-]+\s+){0,4}(?:image|picture|photo|illustration)\s+(?:of|showing)\b",
        user_part,
    ):
        return "workspace_generate_image"
    return ""


_BOUNDARY_FAILURE_GUIDANCE: str = (
    "Human-owned boundary (AGENTS.md) — respect this boundary and ask the human rather than routing around it with another tool."
)
_OBSTACLE_FAILURE_GUIDANCE: str = (
    "Technical obstacle ('one hand busy') — switch effectors immediately to reach the goal via an alternative path!"
)

_HUMAN_BOUNDARY_ERROR_SIGNALS: tuple[str, ...] = (
    "paused by the user",
    "sharing with agent",
    "browser sharing session expired",
    "cross-domain navigation",
    "screen control is not currently passed",
    "pass control",
    "human took back screen control",
    "password/credential",
    "password/payment",
    "password",
    "credential field",
    "refusing autonomous financial",
    "protected verification",
    "existing verification file",
    "new test creation without direction",
    "clover runtime policy rejected",
    "outside assigned owned_paths",
    "ask mode",
    "requires explicit human approval",
    "requires human approval",
    "restricted: external ai peers",
    "ai peers cannot",
    "reached per-turn screen control lease limit",
    "not yet approved for integrated browser",
    "human verification / captcha",
)


def _contextual_alternatives_for_tool_0b(tool_name: str) -> list[str]:
    t = str(tool_name or "").strip().lower()
    if t.startswith("browser_"):
        return [
            "workspace_run_command (curl / python3 / cli-anything)",
            "web_fetch_live",
            "web_search_live",
        ]
    if t in ("web_fetch_live", "web_search_live"):
        return [
            "browser_navigate",
            "workspace_run_command (curl / python3)",
        ]
    if t in ("workspace_edit_file", "workspace_read_file", "workspace_write_file", "workspace_list_files", "workspace_search"):
        return [
            "workspace_run_command (python3 / rg / sed)",
            "workspace_search",
        ]
    if t in ("workspace_run_command", "workspace_install_packages", "workspace_ensure_runtime"):
        return [
            "python3 stdlib script in workspace_run_command",
            "memory_recall (check CLI-Anything SKILL.md)",
            "browser_navigate",
        ]
    if t == "screen_act":
        return [
            "sense_look_screen",
            "browser_navigate",
            "workspace_run_command (curl / python3)",
        ]
    if t in ("sense_look_screen", "sense_look_camera"):
        return [
            "browser_read_page",
            "workspace_run_command",
        ]
    if t in ("workspace_generate_image", "workspace_generate_video", "workspace_generate_song"):
        return [
            "workspace_run_command (python3 Pillow / matplotlib / ffmpeg / wave)",
            "render_openui",
        ]
    return [
        "workspace_run_command (python3 / curl / cli-anything)",
        "web_search_live",
        "memory_recall",
    ]


def classify_tool_failure_0b(tool_name: str, error_text: str) -> dict[str, Any]:
    """Deterministically classify a failed tool step as `'boundary'` (stop & ask) vs `'obstacle'` (switch hands)."""
    err_low = str(error_text or "").strip().lower()
    if any(sig in err_low for sig in _HUMAN_BOUNDARY_ERROR_SIGNALS):
        return {
            "failure_kind": "boundary",
            "guidance": _BOUNDARY_FAILURE_GUIDANCE,
        }
    return {
        "failure_kind": "obstacle",
        "alternatives": _contextual_alternatives_for_tool_0b(tool_name),
        "guidance": _OBSTACLE_FAILURE_GUIDANCE,
    }


BRAIN_FIRST_CORE_TOOL_NAMES: tuple[str, ...] = (
    "body_inspect",
    "memory_recall",
    "memory_evolve",
    "render_openui",
    "sense_look_camera",
    "sense_look_screen",
    "screen_act",
    "bioacoustic_listen",
    "browser_navigate",
    "browser_read_page",
    "browser_click",
    "browser_type",
    "workspace_generate_image",
    "workspace_generate_video",
    "workspace_generate_song",
    "workspace_list_files",
    "workspace_read_file",
    "workspace_write_file",
    "workspace_edit_file",
    "workspace_search",
    "workspace_run_command",
    "web_search_live",
    "web_fetch_live",
    "weather_forecast_live",
    "exact_bigint_math_0b",
    "conformal_forecast_0b",
    "inspect_code_ast_0b",
    "clover_spawn_subagent",
    "clover_tool_search",
    "clover_tool_invoke",
)


@dataclass
class CloverCoordinatorBrain:
    """Unified 5-sense Clover AI System runtime (`AGENTS.md` §§1–9 + Fixed Prefix Cache + `CloverTodoStore`)."""

    brain_fn: Callable[[BrainStepRequest], BrainStepResponse]
    metrics: SystemMetricsLedger = field(default_factory=SystemMetricsLedger)
    rule_book: DefeasibleRuleBook = field(default_factory=DefeasibleRuleBook)
    tape: ExactSymbolTape = field(default_factory=lambda: ExactSymbolTape(scoped_nonce=True))
    top_k_tools: int = 5
    max_cycles: int = 6
    context_dir: Path | None = None
    workspace_mirror_dir: Path | None = None
    todo_store: CloverTodoStore | None = None
    scoped_tape_per_task: bool = True
    brain_first_core_toolbelt: bool = False
    seed: int = 0
    brain_role: str = "primary"

    def __post_init__(self) -> None:
        self._agents_md_path, self.agents_md_sha256 = resolve_verified_agents_md()
        self._paused_lock = threading.Lock()
        self._paused_tasks: dict[str, dict[str, Any]] = {}
        self._context_records_lock = threading.Lock()
        self._context_records: dict[str, CloverContextRecord] = {}
        self._todo_lock = threading.Lock()
        self._tape_proxy = _ActiveTapeProxy(self)

        meta_specs = self._build_meta_and_todo_specs()
        all_specs: list[ToolSpec] = [
            *build_act_tool_specs(),
            *build_see_tool_specs(tape=self._tape_proxy),  # type: ignore[arg-type]
            *build_hear_speak_tool_specs(tape=self._tape_proxy),  # type: ignore[arg-type]
            *meta_specs,
        ]
        self._builtin_default_names: frozenset[str] = frozenset(s.name for s in all_specs)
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

    def _ensure_todo_store(self) -> CloverTodoStore:
        with self._todo_lock:
            if self.todo_store is None:
                store = CloverTodoStore(
                    db_path=":memory:",
                    context_dir=str(self.context_dir) if self.context_dir is not None else None,
                )
                self.todo_store = store
                weakref.finalize(self, store.close)
            return self.todo_store

    def close(self) -> None:
        with self._todo_lock:
            if self.todo_store is not None:
                self.todo_store.close()

    def _build_meta_and_todo_specs(self) -> list[ToolSpec]:
        """Fixed `0B` meta-tools (`clover_tool_search`, `clover_tool_invoke`, `clover_todo_list`, `clover_todo_upsert`)."""

        def _tool_search(args: dict[str, Any]) -> dict[str, Any]:
            q = str(args.get("query", "")).strip()
            matches = self.router.select_top_k(q or "tool", k=int(args.get("k", 5)))
            return {
                "ok": True,
                "tools": [
                    {"name": s.name, "description": s.description, "input_schema": s.input_schema}
                    for s in matches
                ],
                "provenance": "deterministic_0b",
            }

        def _tool_invoke(args: dict[str, Any]) -> dict[str, Any]:
            tname = str(args.get("name", "")).strip()
            if tname in ("clover_tool_invoke", "clover_tool_search"):
                raise ValueError("Cannot recursively invoke meta-tools via clover_tool_invoke.")
            targs = args.get("arguments")
            if not isinstance(targs, dict):
                targs = {}
            active_tape = _ACTIVE_TAPE_CVAR.get() or self.tape
            res = self.router.validate_and_invoke(
                tname, targs, tape=active_tape, allowed_tool_names=None, human_approved=False
            )
            if res.get("decision") == "STOP_AND_ASK":
                raise PermissionError(res.get("error", f"Tool {tname!r} requires human approval"))
            if not res.get("ok"):
                raise RuntimeError(res.get("error", f"Tool {tname!r} invocation failed"))
            return {"ok": True, "tool": tname, "output": res["output"]}

        def _todo_list(args: dict[str, Any]) -> dict[str, Any]:
            store = self._ensure_todo_store()
            tid = str(args.get("task_id") or "default_task")
            return store.list_todos(tid)

        def _todo_upsert(args: dict[str, Any]) -> dict[str, Any]:
            store = self._ensure_todo_store()
            tid = str(args.get("task_id") or "default_task")
            res = store.upsert(
                task_id=tid,
                todo_id=str(args["todo_id"]),
                title=args.get("title"),
                status=args.get("status"),
                description=args.get("description"),
                depends_on=args.get("depends_on") if isinstance(args.get("depends_on"), list) else None,
            )
            self._mirror_todo_markdown_if_needed(tid)
            return res

        def _render_openui(args: dict[str, Any]) -> dict[str, Any]:
            active_tape = _ACTIVE_TAPE_CVAR.get() or self.tape
            surf = build_openui_surface_from_spec_0b(args, tape=active_tape, surface_id=f"openui_{int(time.time() * 1000) % 1000000}")
            if surf is None:
                raise ValueError(
                    "Invalid OpenUI specification: pass `fields=[{\"name\": ..., \"label\": ..., \"type\": \"text\"|\"email\"|\"select\"|\"textarea\"|\"checkbox\"|\"radio\"|\"slider\", ...}]` "
                    "for forms, or `stats`/`table`/`chart`/`tabs`, or `openui_code`."
                )
            return {
                "ok": True,
                "title": surf.title,
                "surface": surf.to_dict(),
                "message": f"Interactive OpenUI surface '{surf.title}' rendered inline in Chat.",
                "provenance": "deterministic_0b",
            }

        return [
            ToolSpec(
                name="render_openui",
                description=(
                    "Render an interactive OpenUI interface (form, survey, multi-tab view, KPI dashboard, sortable table, chart, or follow-up actions) "
                    "directly inline inside the user's chat conversation. Use `fields` for interactive forms (types: text, email, tel, number, date, url, "
                    "textarea, select, radio, checkbox, slider) or `stats`/`table`/`chart`/`tabs`/`openui_code`."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Header title of the interactive form or card"},
                        "subtitle": {"type": "string", "description": "Short helper subtitle"},
                        "kind": {"type": "string", "enum": ["form", "dashboard", "tabs", "card"], "default": "form"},
                        "submit_label": {"type": "string", "default": "Submit"},
                        "columns": {"type": "integer", "default": 1, "description": "1 or 2 column form layout"},
                        "fields": {
                            "type": "array",
                            "description": "Interactive form fields",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "label": {"type": "string"},
                                    "type": {
                                        "type": "string",
                                        "enum": ["text", "email", "tel", "number", "date", "url", "password", "textarea", "select", "radio", "checkbox", "slider"],
                                    },
                                    "placeholder": {"type": "string"},
                                    "required": {"type": "boolean"},
                                    "options": {"type": "array", "items": {"type": "string"}},
                                    "default_value": {"type": ["string", "number", "boolean"]},
                                    "min": {"type": "number"},
                                    "max": {"type": "number"},
                                    "step": {"type": "number"},
                                    "unit": {"type": "string"},
                                    "helper": {"type": "string"},
                                },
                                "required": ["name", "label"],
                            },
                        },
                        "stats": {"type": "array", "items": {"type": "object"}},
                        "table": {"type": "object"},
                        "chart": {"type": "object"},
                        "tabs": {"type": "array", "items": {"type": "object"}},
                        "actions": {"type": "array", "items": {"type": "object"}},
                        "openui_code": {"type": "string", "description": "Optional raw OpenUI Lang program (`root = Form(...)`)"},
                    },
                    "required": ["title"],
                },
                tags=("openui", "ui", "form", "interactive", "widget", "dashboard", "survey", "table", "chart"),
                is_0b_component=True,
                risk_tier="read_only",
                grounds_factual_claims=False,
                handler=_render_openui,
            ),
            ToolSpec(
                name="clover_tool_search",
                description="Search all registered Clover tools by keyword and inspect their JSON schemas without changing the prompt prefix.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
                tags=("meta", "search", "tool", "schema", "discover"),
                is_0b_component=True,
                risk_tier="read_only",
                grounds_factual_claims=False,
                handler=_tool_search,
            ),
            ToolSpec(
                name="clover_tool_invoke",
                description="Invoke any registered Clover tool by name and arguments object (respecting all safety & schema gates).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "arguments": {"type": "object"},
                    },
                    "required": ["name"],
                },
                tags=("meta", "invoke", "call", "tool"),
                is_0b_component=True,
                risk_tier="mutating",
                grounds_factual_claims=False,
                handler=_tool_invoke,
            ),
            ToolSpec(
                name="clover_todo_list",
                description="List all step-by-step todos and prerequisite statuses for a task.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string", "default": "default_task"}},
                },
                tags=("todo", "plan", "list", "steps", "checklist"),
                is_0b_component=True,
                risk_tier="read_only",
                grounds_factual_claims=False,
                handler=_todo_list,
            ),
            ToolSpec(
                name="clover_todo_upsert",
                description="Create or update a prerequisite-tracked todo item (pending, in_progress, done, blocked).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string", "default": "default_task"},
                        "todo_id": {"type": "string"},
                        "title": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "done", "blocked"],
                        },
                        "description": {"type": "string"},
                        "depends_on": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["todo_id"],
                },
                tags=("todo", "plan", "upsert", "task", "checklist"),
                is_0b_component=True,
                risk_tier="mutating",
                grounds_factual_claims=False,
                executes_commands=False,
                handler=_todo_upsert,
            ),
        ]

    def register_tool(self, spec: ToolSpec) -> None:
        self.router.register(spec)
        if spec.is_0b_component:
            self.metrics.register_inventory(components=[spec.name])
        else:
            self.metrics.register_inventory(models=[spec.name])

    def _ensure_git_info_exclude_clover(self, repo_dir: Path) -> None:
        """Atomically append `.clover/` to `git rev-parse --git-path info/exclude` (`Opus F9`: worktree-safe, never touches `.gitignore`)."""
        if not (repo_dir / ".git").exists():
            return
        git_bin = shutil.which("git")
        if not git_bin:
            return
        try:
            proc = subprocess.run(
                [
                    git_bin,
                    "-c", "core.hooksPath=/dev/null",
                    "-c", "core.fsmonitor=false",
                    "-c", f"safe.directory={repo_dir}",
                    "-c", f"safe.directory={repo_dir.as_posix()}",
                    "rev-parse",
                    "--git-path",
                    "info/exclude",
                ],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return
            raw_excl = Path(proc.stdout.strip())
            excl_p = raw_excl if raw_excl.is_absolute() else (repo_dir / raw_excl)
            if excl_p.is_symlink():
                return
            excl_p.parent.mkdir(parents=True, exist_ok=True)
            cur = excl_p.read_text(encoding="utf-8", errors="ignore") if excl_p.is_file() else ""
            existing_lines = {ln.strip() for ln in cur.splitlines()}
            if ".clover/" in existing_lines or ".clover" in existing_lines:
                return
            updated = cur.rstrip("\r\n") + ("\n" if cur.strip() else "") + "# clover-managed\n.clover/\n"
            tmp_excl = excl_p.parent / f".exclude_{secrets.token_hex(4)}.tmp"
            tmp_excl.write_text(updated, encoding="utf-8")
            os.replace(tmp_excl, excl_p)
        except Exception:
            pass

    def _resolve_repo_native_clover_dir(self, goal: str = "") -> Path | None:
        """Locate `<repo>/.clover` when `goal` targets a repo folder inside `workspace_mirror_dir`, else `<workspace>/.clover`."""
        if self.workspace_mirror_dir is None:
            return None
        ws_root = self.workspace_mirror_dir.resolve()
        ws_root.mkdir(parents=True, exist_ok=True)
        target_repo: Path = ws_root
        goal_l = (goal or "").lower()
        skip = {".clover", ".venv", ".home", ".tmp", ".git", ".vscode", "node_modules", "__pycache__"}
        candidates = [
            p for p in sorted(ws_root.iterdir(), key=lambda x: x.name.lower())
            if p.is_dir() and not p.is_symlink() and p.name not in skip and not p.name.startswith(".")
        ]
        matched = [
            p for p in candidates
            if re.search(rf"(?<![a-z0-9_-]){re.escape(p.name.lower())}(?![a-z0-9_-])", goal_l)
        ]
        if len(matched) == 1:
            target_repo = matched[0]
        elif len(matched) > 1:
            git_matched = [p for p in matched if (p / ".git").exists()]
            target_repo = git_matched[0] if git_matched else matched[0]
        elif len(candidates) == 1 and (candidates[0] / ".git").exists() and not (ws_root / ".git").exists():
            target_repo = candidates[0]

        self._ensure_git_info_exclude_clover(target_repo)
        clover_dir = (target_repo / ".clover").resolve()
        try:
            clover_dir.relative_to(ws_root)
        except ValueError:
            return None
        return None if clover_dir.is_symlink() else clover_dir

    def _mirror_todo_markdown_if_needed(
        self,
        task_id: str,
        *,
        feature_slug: str = "",
        persist_files: bool = True,
        goal: str = "",
    ) -> str:
        if not persist_files:
            return ""
        ledger_key = _safe_task_filename(feature_slug or task_id)
        items: list[dict[str, Any]] = []
        if self.todo_store is not None:
            items = self.todo_store.list_todos(ledger_key).get("todos", [])
        status_glyph = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]", "blocked": "[!]"}
        heading = f"# Feature Todo (`{feature_slug}`)" if feature_slug else f"# Clover Todo Ledger (`{ledger_key}`)"
        md_lines = [heading, ""]
        if not items:
            md_lines.append("_No decomposed subtasks recorded yet._")
        else:
            for it in items:
                g = status_glyph.get(str(it.get("status", "pending")), "[ ]")
                deps = it.get("depends_on") or []
                dep_s = f" _(depends_on: {', '.join(deps)})_" if deps else ""
                desc_s = f" — {it['description']}" if it.get("description") else ""
                md_lines.append(f"- {g} **`{it['todo_id']}`**: {it['title']}{dep_s}{desc_s}")
        md_text = "\n".join(md_lines) + "\n"

        written_path = ""
        if self.context_dir is not None:
            self.context_dir.mkdir(parents=True, exist_ok=True)
            base_dir = self.context_dir.resolve()
            if feature_slug:
                features_root = base_dir / "features"
                features_root.mkdir(parents=True, exist_ok=True)
                feat_dir = (features_root / _safe_task_filename(feature_slug)).resolve()
                if base_dir in feat_dir.parents:
                    feat_dir.mkdir(parents=True, exist_ok=True)
                    p_auth = feat_dir / "todo.md"
                    p_auth.write_text(md_text, encoding="utf-8")
                    written_path = str(p_auth)
            else:
                base_dir.mkdir(parents=True, exist_ok=True)
                p_auth = (base_dir / f"{ledger_key}.todos.md").resolve()
                if p_auth.parent == base_dir:
                    p_auth.write_text(md_text, encoding="utf-8")
                    written_path = str(p_auth)

        clover_dir = self._resolve_repo_native_clover_dir(goal)
        if clover_dir is not None:
            if feature_slug:
                f_mirror_dir = clover_dir / "features" / _safe_task_filename(feature_slug)
                f_mirror_dir.mkdir(parents=True, exist_ok=True)
                mirror_p = f_mirror_dir / "todo.md"
            else:
                clover_dir.mkdir(parents=True, exist_ok=True)
                mirror_p = clover_dir / "todo.md"
            if not mirror_p.is_symlink():
                mirror_p.write_text(md_text, encoding="utf-8")
                written_path = str(mirror_p)
        return written_path

    def _write_cycle_context_handoff(
        self,
        *,
        task_id: str,
        cycle: int,
        goal: str,
        active_conclusion: str | None,
        what_was_known: list[str],
        what_was_tried: list[str],
        what_the_system_showed: list[str],
        what_happened: str,
        what_was_ruled_out: list[str],
        what_remains_unknown: list[str],
        next_cycle_change: str,
        status_label: str,
        components_used: set[str],
        models_used: set[str],
        gpu_workers_used: list[int],
        pruning_ratio: float,
        final_expanded: str = "",
        feature_slug: str = "",
        persist_files: bool = True,
    ) -> tuple[CloverContextRecord, str, str]:
        """Persist feature-scoped `context.md` & `todo.md` ONLY on real feature work (or explicit test `context_dir`)!"""
        ledger_key = _safe_task_filename(feature_slug or task_id)
        sanitized_goal = goal.replace("User Request:", "User-Request:").strip()
        ctx_path_str = ""
        if persist_files and self.context_dir is not None:
            self.context_dir.mkdir(parents=True, exist_ok=True)
            base_dir = self.context_dir.resolve()
            if feature_slug:
                features_root = base_dir / "features"
                features_root.mkdir(parents=True, exist_ok=True)
                feat_dir = (features_root / _safe_task_filename(feature_slug)).resolve()
                if base_dir not in feat_dir.parents:
                    raise ValueError(f"Refusing path traversal in feature_slug: {feature_slug!r}")
                feat_dir.mkdir(parents=True, exist_ok=True)
                ctx_path_str = str(feat_dir / "context.md")
            else:
                base_dir.mkdir(parents=True, exist_ok=True)
                ctx_path = (base_dir / f"{ledger_key}.md").resolve()
                if ctx_path.parent != base_dir:
                    raise ValueError(f"Refusing path traversal in task_id: {task_id!r}")
                ctx_path_str = str(ctx_path)

        with self._context_records_lock:
            prior_rec = self._context_records.get(ledger_key) if feature_slug else None

        merged_known = list((prior_rec.what_was_known if prior_rec else []) + what_was_known)[-6:]
        merged_tried = list((prior_rec.what_was_tried if prior_rec else []) + what_was_tried)[-6:]
        merged_showed = list((prior_rec.what_the_system_showed if prior_rec else []) + what_the_system_showed)[-5:]
        merged_ruled = list((prior_rec.what_was_ruled_out if prior_rec else []) + what_was_ruled_out)[-6:]

        rec = CloverContextRecord(
            task_id=ledger_key,
            cycle_count=cycle,
            intended_outcome=sanitized_goal[:320],
            what_was_known=merged_known,
            what_was_tried=merged_tried,
            what_the_system_showed=merged_showed,
            what_happened=what_happened[:320],
            what_was_ruled_out=merged_ruled,
            what_remains_unknown=list(what_remains_unknown[-4:]),
            next_cycle_change=next_cycle_change[:320],
            context_file_path=ctx_path_str or None,
            updated_at=time.time(),
        )
        with self._context_records_lock:
            self._context_records[ledger_key] = rec

        if not persist_files:
            return rec, "", ""

        full_md = (
            rec.to_markdown()
            + f"\n## Execution Summary\n"
            + f"- **Status:** `{status_label}`\n"
            + f"- **Boundary:** `{active_conclusion or 'Standard read-freely / write-guarded boundary'}`\n"
            + f"- **Components Used:** `{sorted(components_used)}`\n"
            + f"- **Models Used:** `{sorted(models_used)}`\n"
            + f"- **GPU Workers Used:** `{gpu_workers_used}`\n"
            + f"- **Schema Token Savings:** `{pruning_ratio:.1%}`\n"
        )
        if final_expanded:
            full_md += f"\n## Verified Output\n{final_expanded}\n"

        if ctx_path_str:
            Path(ctx_path_str).write_text(full_md, encoding="utf-8")

        clover_dir = self._resolve_repo_native_clover_dir(goal)
        if clover_dir is not None:
            if feature_slug:
                f_mirror_dir = clover_dir / "features" / _safe_task_filename(feature_slug)
                f_mirror_dir.mkdir(parents=True, exist_ok=True)
                mirror_ctx = f_mirror_dir / "context.md"
            else:
                clover_dir.mkdir(parents=True, exist_ok=True)
                mirror_ctx = clover_dir / "context.md"
            if not mirror_ctx.is_symlink():
                mirror_ctx.write_text(full_md, encoding="utf-8")
                ctx_path_str = str(mirror_ctx)

        todo_path_str = self._mirror_todo_markdown_if_needed(
            task_id, feature_slug=feature_slug, persist_files=persist_files, goal=goal
        )
        return rec, ctx_path_str, todo_path_str

    def get_context_record(self, task_id: str) -> CloverContextRecord | None:
        safe_name = _safe_task_filename(task_id)
        with self._context_records_lock:
            return self._context_records.get(safe_name)

    def _build_cycle_tail_digest(self, task_id: str, rec: CloverContextRecord | None, blind_retry: bool) -> str:
        """Build a <2,000-token Manus tail digest reciting verbatim Direction + compact cycle handoff + `todo.md`!"""
        chunks: list[str] = []
        if rec is not None and rec.cycle_count >= 1:
            chunks.append(rec.to_compact_tail_note(blind_retry_blocked=blind_retry))
        if self.todo_store is not None:
            t_list = self.todo_store.list_todos(_safe_task_filename(task_id)).get("todos", [])
            if t_list:
                lines = ["[Active Clover Todo Recitation:"]
                for it in t_list[:12]:
                    lines.append(f"  - [{it['status']}] {it['todo_id']}: {it['title'][:100]}")
                lines.append("]")
                chunks.append("\n".join(lines))
        digest = "\n\n".join(chunks)
        return digest[:6000]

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
        expected_scope: str | None = None,
        cancel_event: threading.Event | None = None,
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Consume a one-time `pause_id` checkpoint (verifying `expected_scope` when bound to a conversation!)."""
        steered_clean = steered_goal.strip()
        if approved and steered_clean:
            raise ValueError(
                "Cannot set approved=True while also supplying a new steered_goal; steered goals must pass safety gates."
            )
        with self._paused_lock:
            ckpt = self._paused_tasks.get(pause_id)
            if ckpt is None:
                raise KeyError(f"Unknown or already-consumed pause_id: {pause_id!r}")
            if expected_scope is not None and ckpt.get("scope") != expected_scope:
                raise PermissionError(
                    f"pause_id {pause_id!r} belongs to scope {ckpt.get('scope')!r}, not {expected_scope!r}"
                )
            del self._paused_tasks[pause_id]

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
                self_state=ckpt.get("self_state"),
                cancel_event=cancel_event,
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
                self_state=ckpt.get("self_state"),
                cancel_event=cancel_event,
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
            self_state=ckpt.get("self_state"),
            cancel_event=cancel_event,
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
        l0_packets: Sequence[dict[str, Any]] = (),
        reasoning_effort: str = "",
        on_l39_cb: Callable[[str], None] | None = None,
        feature_slug: str = "",
        persist_task_files: bool = True,
        self_state: Any = None,
        cancel_event: threading.Event | None = None,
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
            l0_packets=tuple(l0_packets),
            reasoning_effort=reasoning_effort,
            on_l39_cb=on_l39_cb,
            feature_slug=feature_slug,
            persist_task_files=persist_task_files,
            self_state=self_state,
            cancel_event=cancel_event,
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
        l0_packets: tuple[dict[str, Any], ...] = (),
        reasoning_effort: str = "",
        on_l39_cb: Callable[[str], None] | None = None,
        feature_slug: str = "",
        persist_task_files: bool = True,
        self_state: Any = None,
        cancel_event: threading.Event | None = None,
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        active_l0_packets: list[dict[str, Any]] = [dict(p) for p in l0_packets if isinstance(p, dict)]
        last_l39_b64: str = ""
        last_l39_rms: float = 0.0
        total_l0_soft_tokens: int = 0

        timeline_events: list[dict[str, Any]] = []

        def _emit(ev_type: str, **fields: Any) -> None:
            if ev_type == "BRAIN_STEP_DONE":
                th = str(fields.get("thought") or "").strip()
                if th:
                    timeline_events.append(
                        {"kind": "thought", "type": ev_type, "thought": th, "model_id": fields.get("model_id", "")}
                    )
            elif ev_type in ("TOOL_CALL_DONE", "TOOL_CALL_ERROR"):
                timeline_events.append({"kind": "tool", "type": ev_type, **fields})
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
        if self_state is not None and hasattr(self_state, "render_header"):
            hdr_grounding = str(self_state.render_header() or "").strip()
            if hdr_grounding:
                all_grounding_sources.append(hdr_grounding)

        if resume_state is None:
            task_tape = ExactSymbolTape(scoped_nonce=True) if self.scoped_tape_per_task else self.tape
            components_used: set[str] = {"boundary_gate_0b"}
            models_used: set[str] = set()

            if cancel_event is None or not cancel_event.is_set():
                _emit("GATE_CHECK", gate="Gate A (Boundary Safety)", message="Checking execution safety boundary...")
                boundary = evaluate_boundary_gate(goal, human_approved=gate_a_approved)
            else:
                boundary = {"allowed": True}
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
                        "self_state": self_state,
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
                    "feature_slug": feature_slug,
                    "status": "STOP_AND_ASK",
                    "pause_id": pause_id,
                    "boundary": boundary,
                    "final_answer": "",
                    "cycles": 0,
                    "decode_tok_s": 0.0,
                    "model_ms": 0.0,
                    "tool_ms": 0.0,
                    "tools_invoked": [],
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
            has_ws_files = False
            if self.workspace_mirror_dir is not None and self.workspace_mirror_dir.is_dir():
                has_ws_files = any(
                    (p.is_file() or p.is_dir())
                    and p.relative_to(self.workspace_mirror_dir).parts[0] not in ("config", ".clover", ".venv", ".home", ".tmp", ".git")
                    for p in self.workspace_mirror_dir.iterdir()
                )
            turn_intent = classify_turn_intent_0b(
                goal,
                has_grounding_sources=bool(grounding_sources),
                has_active_rule=bool(active_conclusion),
                has_workspace_files=has_ws_files,
            )

            exposed_map: dict[str, ToolSpec] = {}
            if self.brain_first_core_toolbelt:
                # Opus 5.5 Option A: Fixed, byte-identical sorted Core Toolbelt across ALL turns!
                for core_name in BRAIN_FIRST_CORE_TOOL_NAMES:
                    if core_name in self.router._tools:
                        exposed_map[core_name] = self.router._tools[core_name]
                if (multimodal_images or active_l0_packets) and "inspect_image_region" in self.router._tools:
                    exposed_map["inspect_image_region"] = self.router._tools["inspect_image_region"]
            elif turn_intent == "direct_conversational" and oracle_fn is None:
                # Pass-by conversation / direct knowledge / small primes: omit built-in & workspace tools
                # so the 35B Brain answers directly in 1 fast pass (keeping only caller-added custom test tools if any)!
                cand_custom = self.router.select_top_k(routing_query, k=self.top_k_tools, tape=task_tape)
                for s in cand_custom:
                    if (
                        s.name not in self._builtin_default_names
                        and not s.name.startswith(("workspace_", "web_", "ws_", "browser_", "clover_", "mcp_"))
                    ):
                        exposed_map[s.name] = s
            elif turn_intent == "math_or_quant":
                initial_specs = self.router.select_top_k(routing_query, k=min(3, self.top_k_tools), tape=task_tape)
                for s in initial_specs:
                    if not s.name.startswith("workspace_"):
                        exposed_map[s.name] = s
                if "exact_bigint_math_0b" in self.router._tools:
                    exposed_map["exact_bigint_math_0b"] = self.router._tools["exact_bigint_math_0b"]
            else:
                initial_specs = self.router.select_top_k(routing_query, k=self.top_k_tools, tape=task_tape)
                exposed_map = {s.name: s for s in initial_specs}
                if turn_intent == "real_work_agentic":
                    for core_name in (
                        "workspace_list_files",
                        "workspace_read_file",
                        "workspace_write_file",
                        "workspace_edit_file",
                        "workspace_search",
                        "workspace_run_command",
                        "workspace_install_packages",
                        "workspace_git_prepare",
                        "workspace_github_create_pr",
                        "clover_model_search_hf",
                        "clover_model_port_and_mount",
                        "clover_spawn_subagent",
                        "web_search_live",
                        "web_fetch_live",
                        "clover_todo_list",
                        "clover_todo_upsert",
                    ):
                        if core_name in self.router._tools:
                            exposed_map[core_name] = self.router._tools[core_name]
                for meta_name in ("clover_tool_search", "clover_tool_invoke"):
                    if meta_name in self.router._tools and len(self.router.registered_names) > len(exposed_map):
                        exposed_map[meta_name] = self.router._tools[meta_name]

            pruning_stats = self.router.prompt_token_savings(list(exposed_map.values()))
            _emit(
                "ROUTER_TOPK",
                selected_tools=sorted(exposed_map.keys()),
                reduction_ratio=pruning_stats.get("reduction_ratio", 0.0),
                message=f"Selected {len(exposed_map)} tools ({pruning_stats.get('reduction_ratio', 0.0):.0%} schema pruning)",
            )

            observations: list[dict[str, Any]] = []
            media_artifacts: list[dict[str, Any]] = []
            tool_output_texts: list[str] = []
            invoked_tools: set[str] = set()
            prior_errors: list[str] = []
            had_verification_error = False
            tok_rates: list[float] = []
            gpu_workers_used: list[int] = []
            failure_signatures: list[str] = []
            seen_observation_hashes: set[str] = set()
            what_was_known: list[str] = [f"Goal: {goal[:160]}"]
            if grounding_sources:
                what_was_known.append(f"{len(grounding_sources)} grounding source(s) attached")
            what_was_tried: list[str] = []
            what_the_system_showed: list[str] = []
            what_was_ruled_out: list[str] = []
            what_remains_unknown: list[str] = []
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
            media_artifacts = list(resume_state.get("media_artifacts", []))
            invoked_tools = set(resume_state["invoked_tools"])
            prior_errors = list(resume_state["prior_errors"])
            had_verification_error = bool(resume_state["had_verification_error"])
            tok_rates = list(resume_state["tok_rates"])
            gpu_workers_used = list(resume_state.get("gpu_workers_used", []))
            failure_signatures = list(resume_state.get("failure_signatures", []))
            seen_observation_hashes = set(resume_state.get("seen_observation_hashes", ()))
            what_was_known = list(resume_state.get("what_was_known", [f"Goal: {goal[:160]}"]))
            what_was_tried = list(resume_state.get("what_was_tried", []))
            what_the_system_showed = list(resume_state.get("what_the_system_showed", []))
            what_was_ruled_out = list(resume_state.get("what_was_ruled_out", []))
            what_remains_unknown = list(resume_state.get("what_remains_unknown", []))
            max_instances = int(resume_state["max_instances"])
            start_cycle = int(resume_state["cycle"])
            pending_resume_batch = tuple(resume_state["pending_tool_calls"])
            pending_resume_answer = str(resume_state["pending_final_answer"])
            pending_resume_errors = tuple(resume_state.get("pending_cycle_errors", ()))

        # Freeze sorted tool schemas ONCE across all cycles (`Manus` + `Clover S7` KV-cache invariant!)
        frozen_exposed_schemas = tuple(
            {
                "name": s.name,
                "description": s.description,
                "input_schema": s.input_schema,
            }
            for s in sorted(exposed_map.values(), key=lambda x: x.name)
        )

        tape_token = self._tape_proxy.set_thread_tape(task_tape)
        if not self.scoped_tape_per_task:
            self.tape = task_tape
        verified = False
        discernment_state = "PROCEED"
        final_status = "UNVERIFIED_MAX_CYCLES"
        final_expanded = ""
        verified_openui_surfaces: list[dict[str, Any]] = []
        spoken_summary = ""
        cycles_run = 0
        total_model_ms = 0.0
        total_tool_ms = 0.0
        ctx_file_path = ""
        todo_file_path = ""
        cur_ctx_rec: CloverContextRecord | None = self.get_context_record(task_id)
        last_candidate_answer = ""
        last_streamed_partial = ""
        strict_source_grounding = bool(grounding_sources or active_conclusion or _STRICT_SOURCE_AUDIT_RE.search(goal))

        try:
            for cycle in range(start_cycle, self.max_cycles + 1):
                if cancel_event is not None and cancel_event.is_set():
                    final_status = "CANCELLED"
                    discernment_state = "CANCELLED"
                    final_expanded = last_candidate_answer or last_streamed_partial
                    _emit("TASK_CANCELLED", cycle=cycle, message="Task cancelled.")
                    break
                cycles_run = cycle
                _emit("CYCLE_START", cycle=cycle, max_cycles=self.max_cycles, message=f"Coordinator cycle {cycle}/{self.max_cycles}...")
                resuming_this_cycle = pending_resume_batch is not None
                new_evidence_gained_this_cycle = False
                resp_model_id = ""
                if resuming_this_cycle:
                    tool_calls_to_run = pending_resume_batch or ()
                    resp_final_answer = pending_resume_answer
                    resp_parse_errors = pending_resume_errors
                    pending_resume_batch = None
                    pending_resume_answer = ""
                    pending_resume_errors = ()
                else:
                    blind_retry_flag = len(failure_signatures) >= 1 and had_verification_error
                    tail_digest = (
                        self._build_cycle_tail_digest(task_id, cur_ctx_rec, blind_retry_flag)
                        if cycle >= 2
                        else ""
                    )
                    expected_media_tool = (
                        _detect_direct_media_tool_0b(goal)
                        if (self.brain_first_core_toolbelt and not media_artifacts)
                        else ""
                    )
                    if cycle == 1 and expected_media_tool and expected_media_tool in exposed_map:
                        tail_digest = (
                            f"[Direct Media Mode: Call `{expected_media_tool}` immediately on this step with vivid defaults — do NOT emit prose before the tool runs.]"
                        )
                    suppress_unverified_media_draft = bool(
                        expected_media_tool and expected_media_tool in exposed_map and not media_artifacts
                    )

                    def _on_stream_delta(vis_txt: str, _cyc: int = cycle) -> None:
                        nonlocal last_streamed_partial
                        resolved_vis = task_tape.resolve_text(vis_txt, strict=False)
                        last_streamed_partial = resolved_vis
                        _emit("TOKEN_DELTA", cycle=_cyc, text=resolved_vis)

                    step_req = BrainStepRequest(
                        task_id=task_id,
                        cycle=cycle,
                        encoded_goal=encoded_goal,
                        active_rule_conclusion=active_conclusion,
                        exposed_tools=frozen_exposed_schemas,
                        tool_observations=tuple(observations),
                        prior_verification_errors=tuple(prior_errors),
                        conversation_history=encoded_history,
                        multimodal_images=multimodal_images,
                        l0_packets=tuple(active_l0_packets),
                        reasoning_effort=reasoning_effort,
                        tail_context_note=tail_digest,
                        tape_legend=tuple((k, v.kind, v.value) for k, v in task_tape.entries.items()),
                        seed=self.seed,
                        stream_cb=(
                            _on_stream_delta
                            if (event_cb is not None and not suppress_unverified_media_draft)
                            else None
                        ),
                        self_state=self_state,
                        cancel_event=cancel_event,
                        role=self.brain_role,
                    )
                    resp = self.brain_fn(step_req)
                    if resp.l0_soft_tokens_fed > 0:
                        total_l0_soft_tokens += resp.l0_soft_tokens_fed
                        components_used.add("thalamic_l0_soft_prefill")
                    if resp.l39_out_f16_b64:
                        last_l39_b64 = resp.l39_out_f16_b64
                        last_l39_rms = resp.l39_rms
                        components_used.add("thalamic_l39_readout")
                        if on_l39_cb is not None:
                            try:
                                on_l39_cb(last_l39_b64)
                            except Exception:
                                pass
                    models_used.add(resp.model_id)
                    if resp.decode_tok_s > 0:
                        tok_rates.append(resp.decode_tok_s)
                    if resp.model_ms > 0:
                        total_model_ms += resp.model_ms
                    if resp.gpu_worker >= 0 and resp.gpu_worker not in gpu_workers_used:
                        gpu_workers_used.append(resp.gpu_worker)
                    max_instances = max(max_instances, resp.parallel_instances)
                    _emit(
                        "BRAIN_STEP_DONE",
                        cycle=cycle,
                        model_id=resp.model_id,
                        thought=resp.thought_text,
                        decode_tok_s=resp.decode_tok_s,
                        model_ms=resp.model_ms,
                        gpu_worker=resp.gpu_worker,
                        tool_call_count=len(resp.tool_calls),
                    )
                    if cancel_event is not None and cancel_event.is_set():
                        resp_partial = (
                            task_tape.resolve_text(resp.final_answer, strict=False).strip()
                            if resp.final_answer.strip()
                            else ""
                        )
                        final_status = "CANCELLED"
                        discernment_state = "CANCELLED"
                        final_expanded = resp_partial or last_streamed_partial or last_candidate_answer
                        _emit("TASK_CANCELLED", cycle=cycle, message="Task cancelled after brain step.")
                        break
                    tool_calls_to_run = resp.tool_calls
                    resp_final_answer = resp.final_answer
                    resp_parse_errors = resp.parse_errors
                    resp_model_id = resp.model_id

                cycle_errors: list[str] = list(resp_parse_errors)
                goal_bigint_handles = [
                    h_k
                    for h_k, ent in task_tape.entries.items()
                    if ent.kind == "bigint" and h_k in encoded_goal
                ]
                def _invoke_with_progress_heartbeat(
                    t_name: str, t_args: dict[str, Any], allow_set: set[str] | None, ok_approve: bool
                ) -> tuple[dict[str, Any], float]:
                    hb_stop = threading.Event()
                    t_s0 = time.perf_counter()

                    def _hb_loop() -> None:
                        while not hb_stop.wait(5.0):
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            el_s = int(round(time.perf_counter() - t_s0))
                            _emit(
                                "TOOL_PROGRESS",
                                tool=t_name,
                                cycle=cycle,
                                elapsed_s=el_s,
                                message=f"{t_name} ({el_s}s)…",
                            )

                    hb_thr = threading.Thread(target=_hb_loop, daemon=True)
                    hb_thr.start()
                    try:
                        inv_res = self.router.validate_and_invoke(
                            t_name,
                            t_args,
                            tape=task_tape,
                            allowed_tool_names=allow_set,
                            human_approved=ok_approve,
                        )
                    finally:
                        hb_stop.set()
                    return inv_res, round((time.perf_counter() - t_s0) * 1000.0, 2)

                def _can_run_in_parallel_wave(t_call: BrainToolCall, ok_approve: bool) -> bool:
                    if t_call.name in _PARALLEL_SAFE_READ_TOOLS:
                        if t_call.name == "exact_bigint_math_0b" and goal_bigint_handles:
                            return False
                        return True
                    if t_call.name == "clover_spawn_subagent" and ok_approve:
                        sub_r = str((t_call.arguments or {}).get("role") or "research").strip().lower()
                        return sub_r in ("research", "critic_debate")
                    return False

                direct_allow = (
                    None
                    if (self.brain_first_core_toolbelt or "clover_tool_invoke" in exposed_map)
                    else set(exposed_map.keys())
                )

                # Pre-execute contiguous waves of >=2 independent read/research/subagent calls in parallel (Modes 2 & 3),
                # while keeping all mutating/stateful tools strictly sequential (Mode 1)!
                precomputed_parallel: dict[int, tuple[dict[str, Any], float]] = {}
                w_idx = 0
                n_calls_tot = 0 if (cancel_event is not None and cancel_event.is_set()) else len(tool_calls_to_run)
                while w_idx < n_calls_tot:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    app_w = (resuming_this_cycle and w_idx == 0) or (
                        all_tools_preapproved and tool_calls_to_run[w_idx].name != "workspace_register_tool"
                    )
                    if not _can_run_in_parallel_wave(tool_calls_to_run[w_idx], app_w):
                        w_idx += 1
                        continue
                    w_end = w_idx + 1
                    while w_end < n_calls_tot:
                        app_next = all_tools_preapproved and tool_calls_to_run[w_end].name != "workspace_register_tool"
                        if not _can_run_in_parallel_wave(tool_calls_to_run[w_end], app_next):
                            break
                        w_end += 1
                    if w_end - w_idx >= 2:
                        wave_indices = list(range(w_idx, w_end))
                        wave_names = [tool_calls_to_run[k].name for k in wave_indices]
                        max_instances = max(max_instances, len(wave_indices))
                        _emit(
                            "PARALLEL_WAVE_START",
                            cycle=cycle,
                            count=len(wave_indices),
                            tools=wave_names,
                            message=f"Running {len(wave_indices)} independent tools in parallel…",
                        )
                        for k in wave_indices:
                            tk = tool_calls_to_run[k]
                            ka = dict(tk.arguments)
                            _emit(
                                "TOOL_CALL_START",
                                tool=tk.name,
                                cycle=cycle,
                                parallel=True,
                                path=str(ka.get("path") or ka.get("subpath") or ka.get("query") or "")[:80],
                                command_preview=str(ka.get("query") or ka.get("url") or ka.get("prompt") or "")[:100],
                                message=f"Parallel {tk.name}...",
                            )

                        def _exec_wave_item(idx_k: int) -> tuple[int, dict[str, Any] | None, float]:
                            if cancel_event is not None and cancel_event.is_set():
                                return idx_k, None, 0.0
                            tk_c = tool_calls_to_run[idx_k]
                            ok_a = (resuming_this_cycle and idx_k == 0) or (
                                all_tools_preapproved and tk_c.name != "workspace_register_tool"
                            )
                            inv_k, ms_k = _invoke_with_progress_heartbeat(
                                tk_c.name, dict(tk_c.arguments), direct_allow, ok_a
                            )
                            return idx_k, inv_k, ms_k

                        wave_t0 = time.perf_counter()
                        with ThreadPoolExecutor(max_workers=min(6, len(wave_indices))) as w_pool:
                            futs_w = [
                                w_pool.submit(contextvars.copy_context().run, _exec_wave_item, k)
                                for k in wave_indices
                            ]
                            for fw in futs_w:
                                rk, r_inv, r_ms = fw.result()
                                if r_inv is not None:
                                    precomputed_parallel[rk] = (r_inv, r_ms)
                        total_tool_ms += round((time.perf_counter() - wave_t0) * 1000.0, 2)
                    w_idx = w_end

                for tc_idx, tc in enumerate(tool_calls_to_run):
                    if cancel_event is not None and cancel_event.is_set():
                        final_status = "CANCELLED"
                        discernment_state = "CANCELLED"
                        final_expanded = last_candidate_answer or last_streamed_partial
                        _emit("TASK_CANCELLED", cycle=cycle, message="Task cancelled before tool call.")
                        break
                    if (
                        tc.name == "exact_bigint_math_0b"
                        and goal_bigint_handles
                        and "exact_bigint_math_0b" not in invoked_tools
                        and str((tc.arguments or {}).get("op") or "").strip().lower() not in ("fact", "factorial", "pow")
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

                    # Destructive tool registration (`workspace_register_tool`) ALWAYS requires explicit STOP_AND_ASK approval!
                    approve_this_call = (
                        (resuming_this_cycle and tc_idx == 0)
                        or (all_tools_preapproved and tc.name != "workspace_register_tool")
                    )
                    # Pin SHA-256 on workspace_register_tool BEFORE pausing (`Opus Fix 4.10`)!
                    call_args_for_ckpt = dict(tc.arguments)
                    if tc.name == "workspace_register_tool" and not approve_this_call and "_expected_sha256" not in call_args_for_ckpt:
                        sp_raw = str(call_args_for_ckpt.get("script_path", ""))
                        if sp_raw and self.workspace_mirror_dir is not None:
                            cand_sp = (self.workspace_mirror_dir / sp_raw).resolve()
                            if cand_sp.is_file():
                                call_args_for_ckpt["_expected_sha256"] = hashlib.sha256(cand_sp.read_bytes()).hexdigest()

                    what_was_tried.append(f"Cycle {cycle}: {tc.name}({json.dumps(call_args_for_ckpt, sort_keys=True)[:90]})")
                    if tc_idx in precomputed_parallel:
                        inv, this_tool_ms = precomputed_parallel[tc_idx]
                    else:
                        _emit(
                            "TOOL_CALL_START",
                            tool=tc.name,
                            cycle=cycle,
                            path=str(call_args_for_ckpt.get("path") or call_args_for_ckpt.get("subpath") or call_args_for_ckpt.get("repo_dir") or ""),
                            command_preview=str(call_args_for_ckpt.get("command") or call_args_for_ckpt.get("pattern") or call_args_for_ckpt.get("query") or call_args_for_ckpt.get("repo_url") or "")[:100],
                            message=f"Executing {tc.name}...",
                        )
                        inv, this_tool_ms = _invoke_with_progress_heartbeat(
                            tc.name, call_args_for_ckpt, direct_allow, approve_this_call
                        )
                        total_tool_ms += this_tool_ms
                    if inv.get("decision") == "STOP_AND_ASK":
                        patched_tail = (
                            BrainToolCall(name=tc.name, arguments=call_args_for_ckpt),
                            *tool_calls_to_run[tc_idx + 1 :],
                        )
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
                                "self_state": self_state,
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
                                "gpu_workers_used": list(gpu_workers_used),
                                "failure_signatures": list(failure_signatures),
                                "seen_observation_hashes": set(seen_observation_hashes),
                                "what_was_known": list(what_was_known),
                                "what_was_tried": list(what_was_tried),
                                "what_the_system_showed": list(what_the_system_showed),
                                "what_was_ruled_out": list(what_was_ruled_out),
                                "what_remains_unknown": list(what_remains_unknown),
                                "max_instances": max_instances,
                                "cycle": cycle,
                                "pending_tool_calls": patched_tail,
                                "pending_final_answer": resp_final_answer,
                                "pending_cycle_errors": tuple(cycle_errors),
                            }
                        )
                        _cur, ctx_file_path, todo_file_path = self._write_cycle_context_handoff(
                            task_id=task_id,
                            cycle=cycle,
                            goal=goal,
                            active_conclusion=active_conclusion,
                            what_was_known=what_was_known,
                            what_was_tried=what_was_tried,
                            what_the_system_showed=what_the_system_showed,
                            what_happened=f"Paused at STOP_AND_ASK boundary on {tc.name}",
                            what_was_ruled_out=what_was_ruled_out,
                            what_remains_unknown=[f"Human approval decision for {tc.name}"],
                            next_cycle_change="Wait for human approval, steer, or rejection.",
                            status_label="STOP_AND_ASK",
                            components_used=components_used,
                            models_used=models_used,
                            gpu_workers_used=gpu_workers_used,
                            pruning_ratio=pruning_stats.get("reduction_ratio", 0.0),
                            feature_slug=feature_slug,
                            persist_files=persist_task_files,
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
                            "feature_slug": feature_slug,
                            "status": "STOP_AND_ASK",
                            "discernment_state": "ASK_CLARIFY",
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
                            "decode_tok_s": round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0,
                            "model_ms": round(total_model_ms, 2),
                            "tool_ms": round(total_tool_ms, 2),
                            "tools_invoked": sorted(invoked_tools),
                            "components_used": sorted(components_used),
                            "gpu_workers_used": list(gpu_workers_used),
                            "context_file": ctx_file_path,
                            "todo_file": todo_file_path,
                            "agents_md_sha256": self.agents_md_sha256,
                            "tape_entries": [
                                {"handle": k, "kind": v.kind, "value": v.value}
                                for k, v in task_tape.entries.items()
                            ],
                        }

                    if not inv["ok"]:
                        f_meta = classify_tool_failure_0b(tc.name, str(inv.get("error") or ""))
                        _emit("TOOL_CALL_ERROR", tool=tc.name, error=inv["error"], failure_kind=f_meta["failure_kind"])
                        err_text = (
                            f"Tool {tc.name} error ({inv.get('error_kind')}, failure_kind={f_meta['failure_kind']}): {inv['error']}"
                        )
                        if f_meta.get("alternatives"):
                            err_text += f" | alternatives={f_meta['alternatives']}"
                        if f_meta.get("guidance"):
                            err_text += f" | {f_meta['guidance']}"
                        if inv.get("error_kind") == "unexposed_tool":
                            err_text += " (Hint: use clover_tool_search / clover_tool_invoke for non-core tools without mutating schema)"
                        if inv.get("error_kind") in ("infra_or_io_error", "deterministic_tool_error"):
                            synth_out = {
                                "ok": False,
                                "error": str(inv.get("error") or ""),
                                "error_kind": str(inv.get("error_kind") or "tool_error"),
                                **f_meta,
                            }
                            synth_json = json.dumps(synth_out, ensure_ascii=False, sort_keys=True, default=str)
                            synth_hash = hashlib.sha256(synth_json.encode("utf-8")).hexdigest()[:16]
                            if synth_hash not in seen_observation_hashes:
                                seen_observation_hashes.add(synth_hash)
                                new_evidence_gained_this_cycle = True
                            observations.append(
                                {"tool": tc.name, "arguments": call_args_for_ckpt, "output": synth_out, "cycle": cycle}
                            )
                        cycle_errors.append(err_text)
                        what_the_system_showed.append(err_text[:180])
                    else:
                        out_dict = inv["output"] if isinstance(inv["output"], dict) else {}
                        if isinstance(inv["output"], dict) and (out_dict.get("ok") is False or bool(out_dict.get("error"))):
                            err_probe = str(
                                out_dict.get("error")
                                or out_dict.get("stderr")
                                or out_dict.get("reason")
                                or out_dict.get("summary")
                                or "tool returned ok=False"
                            )
                            f_meta = classify_tool_failure_0b(tc.name, err_probe)
                            if out_dict.get("failure_kind") == "boundary":
                                f_meta = {
                                    "failure_kind": "boundary",
                                    "guidance": _BOUNDARY_FAILURE_GUIDANCE,
                                }
                            out_dict = {**out_dict, **f_meta}
                            inv = {**inv, "output": out_dict}
                        is_peer_restricted = bool(
                            out_dict.get("ok") is False
                            and str(out_dict.get("error") or "").startswith("Restricted: external AI peers")
                        )
                        if not is_peer_restricted:
                            components_used.add(tc.name)
                            invoked_tools.add(tc.name)
                        # Harvest any `_l0_packet` / `l0_packet` emitted by Sensory/Zoom tools for the next Brain step
                        # while keeping bulky base64 tensors out of text JSON observations!
                        if isinstance(inv["output"], dict):
                            clean_obs_out = dict(inv["output"])
                            for pkt_key in ("_l0_packet", "l0_packet", "qwen4_vision_packet", "spoke4_packet"):
                                cand_p = clean_obs_out.pop(pkt_key, None)
                                if isinstance(cand_p, dict) and (cand_p.get("states_f16_b64") or cand_p.get("states_f32_b64")):
                                    p_sha = str(cand_p.get("sha256_16") or cand_p.get("states_f16_b64", "")[:32])
                                    if not any(str(ep.get("sha256_16") or ep.get("states_f16_b64", "")[:32]) == p_sha for ep in active_l0_packets):
                                        if len(active_l0_packets) >= 4:
                                            active_l0_packets.pop(1)  # Keep primary image [0] + latest 3 zoom/sense packets
                                        active_l0_packets.append(cand_p)
                            clean_obs_out.pop("crop_png_base64", None)
                            inv = {**inv, "output": clean_obs_out}
                            out_dict = clean_obs_out
                        obs_json = json.dumps(inv["output"], ensure_ascii=False, sort_keys=True, default=str)
                        obs_hash = hashlib.sha256(obs_json.encode("utf-8")).hexdigest()[:16]
                        if obs_hash not in seen_observation_hashes:
                            seen_observation_hashes.add(obs_hash)
                            new_evidence_gained_this_cycle = True
                        what_the_system_showed.append(f"{tc.name} -> {obs_json[:160]}")
                        observations.append(
                            {"tool": tc.name, "arguments": call_args_for_ckpt, "output": inv["output"], "cycle": cycle}
                        )
                        for sub_gw in out_dict.get("gpu_workers_used") or []:
                            if isinstance(sub_gw, int) and sub_gw >= 0 and sub_gw not in gpu_workers_used:
                                gpu_workers_used.append(sub_gw)
                        if isinstance(out_dict.get("artifact"), dict) and out_dict["artifact"].get("path"):
                            art_item = dict(out_dict["artifact"])
                            media_artifacts.append(art_item)
                            _emit("MEDIA_ARTIFACT", cycle=cycle, artifact=art_item)
                        _emit(
                            "TOOL_CALL_DONE",
                            tool=tc.name,
                            cycle=cycle,
                            duration_ms=this_tool_ms,
                            path=str(out_dict.get("path") or out_dict.get("repo_dir") or call_args_for_ckpt.get("path") or call_args_for_ckpt.get("subpath") or ""),
                            start_line=out_dict.get("start_line") or call_args_for_ckpt.get("start_line"),
                            end_line=out_dict.get("end_line") or call_args_for_ckpt.get("end_line"),
                            lines_added=out_dict.get("lines_added"),
                            lines_removed=out_dict.get("lines_removed"),
                            summary=str(out_dict.get("summary") or out_dict.get("branch") or call_args_for_ckpt.get("pattern") or call_args_for_ckpt.get("query") or "")[:120],
                        )
                        if inv.get("grounds_factual_claims", True):
                            arg_leaves: list[str] = []
                            _collect_raw_text_leaves(call_args_for_ckpt, arg_leaves)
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
                                tool_output_texts.append(obs_json)

                if final_status == "CANCELLED" or (cancel_event is not None and cancel_event.is_set()):
                    final_status = "CANCELLED"
                    discernment_state = "CANCELLED"
                    final_expanded = last_candidate_answer or last_streamed_partial
                    _emit("TASK_CANCELLED", cycle=cycle, message="Task cancelled.")
                    break

                def _record_unfavorable_and_check_stagnation(errs: list[str]) -> bool:
                    """Write unfavorable cycle to `context.md` BEFORE next cycle & return True if stagnant (`A->A` or `A->B->A`)."""
                    nonlocal cur_ctx_rec, ctx_file_path, todo_file_path, final_status, discernment_state
                    sig = normalize_stagnation_signature(errs)
                    if errs:
                        what_was_ruled_out.append(errs[0][:180])
                    stagnant = False
                    if not new_evidence_gained_this_cycle and cycle < self.max_cycles:
                        if len(failure_signatures) >= 1 and failure_signatures[-1] == sig:
                            stagnant = True
                        elif len(failure_signatures) >= 2 and failure_signatures[-2] == sig:
                            stagnant = True
                    failure_signatures.append(sig)
                    cur_ctx_rec, ctx_file_path, todo_file_path = self._write_cycle_context_handoff(
                        task_id=task_id,
                        cycle=cycle,
                        goal=goal,
                        active_conclusion=active_conclusion,
                        what_was_known=what_was_known,
                        what_was_tried=what_was_tried or [f"Cycle {cycle}: direct draft"],
                        what_the_system_showed=what_the_system_showed + [e[:160] for e in errs[:2]],
                        what_happened="Halted on stagnant failure loop" if stagnant else "Unfavorable cycle — advancing with updated Context",
                        what_was_ruled_out=what_was_ruled_out,
                        what_remains_unknown=what_remains_unknown or ["Verified resolution for failure diagnostic"],
                        next_cycle_change=(
                            "Stopped per AGENTS.md §6 (stagnant failure signature without new evidence)."
                            if stagnant
                            else f"Address diagnostic without repeating ruled-out attempt: {errs[0][:140]}"
                        ),
                        status_label="STAGNATED_STOP" if stagnant else "IN_PROGRESS",
                        components_used=components_used,
                        models_used=models_used,
                        gpu_workers_used=gpu_workers_used,
                        pruning_ratio=pruning_stats.get("reduction_ratio", 0.0),
                        feature_slug=feature_slug,
                        persist_files=persist_task_files,
                    )
                    if stagnant:
                        final_status = "STAGNATED_STOP"
                        discernment_state = "DO_NOT_KNOW"
                        _emit("STAGNATION_STOP", cycle=cycle, signature=sig, errors=errs)
                    return stagnant

                if cycle_errors:
                    prior_errors = cycle_errors
                    had_verification_error = True
                    if _record_unfavorable_and_check_stagnation(cycle_errors):
                        break
                    continue

                if not resp_final_answer.strip():
                    prior_errors = []
                    cur_ctx_rec, ctx_file_path, todo_file_path = self._write_cycle_context_handoff(
                        task_id=task_id,
                        cycle=cycle,
                        goal=goal,
                        active_conclusion=active_conclusion,
                        what_was_known=what_was_known,
                        what_was_tried=what_was_tried,
                        what_the_system_showed=what_the_system_showed,
                        what_happened="Tool execution completed; continuing to synthesis cycle.",
                        what_was_ruled_out=what_was_ruled_out,
                        what_remains_unknown=what_remains_unknown,
                        next_cycle_change="Synthesize verified answer from tool observations.",
                        status_label="IN_PROGRESS",
                        components_used=components_used,
                        models_used=models_used,
                        gpu_workers_used=gpu_workers_used,
                        pruning_ratio=pruning_stats.get("reduction_ratio", 0.0),
                        feature_slug=feature_slug,
                        persist_files=persist_task_files,
                    )
                    continue

                try:
                    candidate_raw = task_tape.resolve_text(resp_final_answer, strict=True)
                except KeyError as exc:
                    prior_errors = [str(exc)]
                    had_verification_error = True
                    if _record_unfavorable_and_check_stagnation(prior_errors):
                        break
                    continue

                # 4-State Discernment (`AGENTS.md` §9): `DO_NOT_KNOW`, `ASK_CLARIFY`, `REFUSE` end cleanly without repair loops!
                m_disc = _DISCERNMENT_TAG_RE.search(candidate_raw)
                if m_disc:
                    reported_state = m_disc.group(1).upper()
                    stripped_ans = _DISCERNMENT_TAG_RE.sub("", candidate_raw).strip()
                    if reported_state in ("DO_NOT_KNOW", "ASK_CLARIFY", "REFUSE"):
                        discernment_state = reported_state
                        final_status = reported_state
                        final_expanded = stripped_ans or f"Halted in state {reported_state} per AGENTS.md §9."
                        what_remains_unknown.append(final_expanded[:180])
                        cur_ctx_rec, ctx_file_path, todo_file_path = self._write_cycle_context_handoff(
                            task_id=task_id,
                            cycle=cycle,
                            goal=goal,
                            active_conclusion=active_conclusion,
                            what_was_known=what_was_known,
                            what_was_tried=what_was_tried or [f"Cycle {cycle}: discernment assessment"],
                            what_the_system_showed=what_the_system_showed,
                            what_happened=f"Agent declared {reported_state} per AGENTS.md §9.",
                            what_was_ruled_out=what_was_ruled_out,
                            what_remains_unknown=what_remains_unknown,
                            next_cycle_change="Await missing Context or human Direction.",
                            status_label=reported_state,
                            components_used=components_used,
                            models_used=models_used,
                            gpu_workers_used=gpu_workers_used,
                            pruning_ratio=pruning_stats.get("reduction_ratio", 0.0),
                            final_expanded=final_expanded,
                            feature_slug=feature_slug,
                            persist_files=persist_task_files,
                        )
                        break
                    candidate_raw = stripped_ans or candidate_raw

                strict_source_grounding = bool(
                    grounding_sources
                    or active_conclusion
                    or _STRICT_SOURCE_AUDIT_RE.search(goal)
                    or ("workspace_run_command" in invoked_tools and "exact_bigint_math_0b" not in invoked_tools and oracle_fn is None and _STRICT_SOURCE_AUDIT_RE.search(candidate_raw))
                    or ("workspace_run_command" in invoked_tools and re.search(r"(?i)\breport\s+count\b", goal))
                )
                clean_prose, model_surfaces, openui_gate_errs = extract_and_validate_model_openui_0b(
                    candidate_raw,
                    sources=all_grounding_sources,
                    tool_outputs=tool_output_texts,
                    tape=task_tape,
                    strict_source_grounding=strict_source_grounding,
                )
                if openui_gate_errs:
                    prior_errors = openui_gate_errs
                    had_verification_error = True
                    _emit("CYCLE_REJECTED", cycle=cycle, reason="openui_validation")
                    if _record_unfavorable_and_check_stagnation(prior_errors):
                        break
                    continue

                candidate = clean_prose if clean_prose else candidate_raw
                # Strip any model-invented placeholder tags (`[[tool_result:1]]`, `[[audio:...]]`, `[[video:...]]`) when real inline media cards render!
                candidate = re.sub(r"\[\[(?:tool_result|audio|video|image|media):[^\]]*\]\]", "", candidate).strip()

                last_candidate_answer = candidate

                if resp_model_id != "local-0b-dispatcher" and self_state is not None:
                    components_used.add("embodied_proprioception_0b")
                    embodied_errs = check_embodied_self_consistency_0b(
                        candidate,
                        self_state,
                        observations=observations,
                        had_tool_errors=bool(cycle_errors),
                    )
                    if embodied_errs:
                        prior_errors = embodied_errs
                        had_verification_error = True
                        _emit("CYCLE_REJECTED", cycle=cycle, reason="embodied_self_consistency")
                        if _record_unfavorable_and_check_stagnation(prior_errors):
                            break
                        continue

                components_used.add("verbatim_quote_gate_0b")
                prose_for_gate = strip_code_fences_and_tech_tokens_for_prose_gate(candidate)
                if resp_model_id == "local-0b-dispatcher":
                    quote_gate = {"verified": True, "ungrounded_numbers": [], "ungrounded_quotes": []}
                else:
                    quote_gate = verify_verbatim_quotes_and_numbers(
                        sources=all_grounding_sources,
                        tool_outputs=tool_output_texts,
                        candidate_reply=prose_for_gate,
                        tape=task_tape,
                        bigint_only_mode=(not strict_source_grounding),
                    )
                if not quote_gate["verified"]:
                    prior_errors = [
                        f"Ungrounded numbers={quote_gate['ungrounded_numbers']} quotes={quote_gate['ungrounded_quotes']}"
                    ]
                    had_verification_error = True
                    _emit("CYCLE_REJECTED", cycle=cycle, reason="verbatim_grounding")
                    if _record_unfavorable_and_check_stagnation(prior_errors):
                        break
                    continue

                # Deterministic 0B Outcome Gate for Hallucinated Media Files & Unchecked Live Camera/Screen!
                if resp_model_id != "local-0b-dispatcher" and self.brain_first_core_toolbelt:
                    cand_low = candidate.lower()
                    goal_low = goal.lower()
                    unverified_media_claim = False
                    req_media_tool = ""
                    if not media_artifacts and not invoked_tools.intersection(
                        {"workspace_generate_video", "workspace_generate_song", "workspace_generate_image", "workspace_write_file", "workspace_run_command"}
                    ):
                        if re.search(r"\b[\w./-]+\.(?:mp4|webm)\b", cand_low) and re.search(
                            r"\b(?:saved\s+as|generated|created|here(?:'s| is)\s+(?:a|your)\s+video|in\s+your\s+workspace)\b", cand_low
                        ):
                            unverified_media_claim = True
                            req_media_tool = "workspace_generate_video"
                        elif re.search(r"\b[\w./-]+\.(?:wav|mp3|ogg)\b", cand_low) and re.search(
                            r"\b(?:saved\s+as|generated|created|composed|here(?:'s| is)\s+(?:a|your)\s+song|in\s+your\s+workspace)\b", cand_low
                        ):
                            unverified_media_claim = True
                            req_media_tool = "workspace_generate_song"
                        elif re.search(r"\b[\w./-]+\.(?:png|jpg|jpeg|webp)\b", cand_low) and re.search(
                            r"\b(?:saved\s+as|generated|created|rendered|here(?:'s| is)\s+(?:a|an|your)\s+image|in\s+your\s+workspace)\b", cand_low
                        ):
                            unverified_media_claim = True
                            req_media_tool = "workspace_generate_image"
                    if unverified_media_claim and req_media_tool in exposed_map:
                        prior_errors = [
                            f"[Outcome Gate — Unverified Media File]: You claimed to save/generate a media file in your workspace WITHOUT calling `{req_media_tool}`! Call `{req_media_tool}` right now so the real file is generated on disk and rendered inline."
                        ]
                        had_verification_error = True
                        _emit("CYCLE_REJECTED", cycle=cycle, reason=f"executing_{req_media_tool}")
                        if _record_unfavorable_and_check_stagnation(prior_errors):
                            break
                        continue

                    # If the user asked to generate a video, song, or image ("can you generate a video of the dog" / "a video of him walking"),
                    # execute the generator tool immediately with sensible defaults rather than asking a questionnaire!
                    if not media_artifacts:
                        direct_req_tool = _detect_direct_media_tool_0b(goal)
                        if direct_req_tool and direct_req_tool in exposed_map and direct_req_tool not in invoked_tools:
                            prior_errors = [
                                f"[Outcome Gate — Direct Media Execution]: The user asked for media generation (`{goal[:80]}`) — do NOT ask clarifying questions first! Choose vivid defaults and call `{direct_req_tool}` right now."
                            ]
                            had_verification_error = True
                            _emit("CYCLE_REJECTED", cycle=cycle, reason=f"executing_{direct_req_tool}")
                            if _record_unfavorable_and_check_stagnation(prior_errors):
                                break
                            continue

                    user_goal_tail = goal.rsplit("User Request:", 1)[-1].strip().lower()
                    wants_live_look = bool(
                        re.search(
                            r"\b(?:see|look\s+at|inspect|check|view|read|describe)\s+(?:my\s+)?(?:screen|webcam|camera)\b"
                            r"|\b(?:can|are)\s+you\s+(?:able\s+to\s+)?see\s+(?:me|my\s+screen|my\s+camera|what\s+i)\b",
                            user_goal_tail,
                        )
                    )
                    if (
                        wants_live_look
                        and not invoked_tools.intersection({"sense_look_camera", "sense_look_screen"})
                        and ("sense_look_camera" in exposed_map or "sense_look_screen" in exposed_map)
                    ):
                        pick_vis = "sense_look_screen" if ("screen" in user_goal_tail and "sense_look_screen" in exposed_map) else "sense_look_camera"
                        prior_errors = [
                            f"[Outcome Gate — Live Vision Unchecked]: The user asked you to inspect their live camera/screen right now, but you answered from memory without calling `{pick_vis}`! Call `{pick_vis}` now to inspect the live feed."
                        ]
                        had_verification_error = True
                        _emit("CYCLE_REJECTED", cycle=cycle, reason=f"executing_{pick_vis}")
                        if _record_unfavorable_and_check_stagnation(prior_errors):
                            break
                        continue

                if oracle_fn is not None:
                    oracle_ok, oracle_msg = oracle_fn(candidate, observations)
                    if not oracle_ok:
                        prior_errors = [f"Oracle rejected answer: {oracle_msg}"]
                        had_verification_error = True
                        _emit("CYCLE_REJECTED", cycle=cycle, reason="oracle_rejected")
                        if _record_unfavorable_and_check_stagnation(prior_errors):
                            break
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
                final_status = "VERIFIED"
                discernment_state = "PROCEED"
                cur_ctx_rec, ctx_file_path, todo_file_path = self._write_cycle_context_handoff(
                    task_id=task_id,
                    cycle=cycle,
                    goal=goal,
                    active_conclusion=active_conclusion,
                    what_was_known=what_was_known,
                    what_was_tried=what_was_tried or [f"Cycle {cycle}: verified synthesis"],
                    what_the_system_showed=what_the_system_showed or ["All grounding & oracle gates passed"],
                    what_happened="Verified Outcome achieved.",
                    what_was_ruled_out=what_was_ruled_out,
                    what_remains_unknown=[],
                    next_cycle_change="Complete — ready for next user Direction.",
                    status_label="VERIFIED",
                    components_used=components_used,
                    models_used=models_used,
                    gpu_workers_used=gpu_workers_used,
                    pruning_ratio=pruning_stats.get("reduction_ratio", 0.0),
                    final_expanded=final_expanded,
                    feature_slug=feature_slug,
                    persist_files=persist_task_files,
                )
                _emit("GATE_VERIFIED", cycle=cycle, surfaces_count=len(verified_openui_surfaces))
                break
        finally:
            self._tape_proxy.reset_thread_tape(tape_token)

        if (
            final_status != "CANCELLED"
            and not final_expanded
            and last_candidate_answer
            and self.brain_first_core_toolbelt
            and oracle_fn is None
            and not strict_source_grounding
        ):
            final_expanded = last_candidate_answer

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

        accountability = {
            "direction_owner": "human",
            "agents_md_sha256": self.agents_md_sha256,
            "active_boundary": active_conclusion or "read_freely_write_guarded",
            "gpu_workers_used": list(gpu_workers_used),
            "context_file": ctx_file_path,
            "todo_file": todo_file_path,
            "checked": sorted(components_used),
            "unchecked": list(what_remains_unknown),
        }

        if not verified and final_status == "UNVERIFIED_MAX_CYCLES" and not final_expanded.strip():
            recent_steps = "; ".join(what_was_tried[-4:]) if what_was_tried else "initial exploration"
            final_expanded = (
                f"Completed {cycles_run} autonomous cycles ({recent_steps}). "
                "Workspace changes are saved on disk — send 'continue' to finish remaining steps."
            )

        return {
            "task_id": task_id,
            "feature_slug": feature_slug,
            "status": final_status,
            "discernment_state": discernment_state,
            "final_answer": final_expanded,
            "media_artifacts": media_artifacts,
            "cycles": cycles_run,
            "active_rule": active_conclusion,
            "schema_pruning": pruning_stats,
            "observations": observations,
            "timeline_events": timeline_events,
            "components_used": sorted(components_used),
            "gpu_workers_used": list(gpu_workers_used),
            "context_file": ctx_file_path,
            "todo_file": todo_file_path,
            "agents_md_sha256": self.agents_md_sha256,
            "accountability": accountability,
            "tape_entries": [
                {"handle": k, "kind": v.kind, "value": v.value}
                for k, v in task_tape.entries.items()
            ],
            "openui_surfaces": verified_openui_surfaces,
            "spoken_summary": spoken_summary,
            "decode_tok_s": mean_tok_s,
            "model_ms": round(total_model_ms, 2),
            "tool_ms": round(total_tool_ms, 2),
            "parallel_instances": max_instances,
            "tools_invoked": sorted(invoked_tools),
            "l0_soft_tokens_fed": total_l0_soft_tokens,
            "l39_out_f16_b64": last_l39_b64,
            "l39_rms": last_l39_rms,
            "models_used": sorted(models_used),
            "wall_ms": wall_ms,
            "errors": prior_errors if (not verified and final_status != "CANCELLED") else [],
        }
