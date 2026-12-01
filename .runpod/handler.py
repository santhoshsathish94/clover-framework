#!/usr/bin/env python3
"""Optional RunPod Serverless Worker Handler (`handler.py`) for Clover HG Engine.

For standard RunPod GPU Pods & Vast.ai GPU Pods, `clover_docker_entry.py` is the default
container entrypoint (serving OpenAI `/v1` + the `:8000` Web Console directly).
When deployed on RunPod Serverless (`RUNPOD_ENDPOINT_ID` set), this handler initializes
Clover's native C11 + CUDA HG Engine once and serves OpenAI-compatible serverless jobs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

SRC_ROOT = Path("/app/clover-ai-system/src")
if not SRC_ROOT.is_dir():
    SRC_ROOT = Path(__file__).resolve().parents[1] / "clover-ai-system" / "src"
TOOLS_DIR = SRC_ROOT / "tools"
GW_DIR = TOOLS_DIR / "hg4-fusion-gateway"
for p in (str(TOOLS_DIR), str(GW_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

_ROUTER = None
_QUEUE = None


def _ensure_engine() -> tuple[Any, Any]:
    global _ROUTER, _QUEUE
    if _ROUTER is not None and _QUEUE is not None:
        return _ROUTER, _QUEUE

    import clover_hg_serve as chs
    from backends import build_backends
    from cluster_scheduler_mcp2 import ClusterBatchQueue
    from fusion_router import FusionRouter

    model_spec = (os.environ.get("MODEL_NAME") or "lfm3-omni-2b").strip()
    cache_dir = Path(os.environ.get("CLOVER_HG_CACHE", "/workspace/hg-cache"))
    chs.main_args = ["--model", model_spec, "--cache-dir", str(cache_dir), "--download-only"]
    old_argv = sys.argv[:]
    try:
        sys.argv = ["clover_hg_serve.py", *chs.main_args]
        chs.main()
    finally:
        sys.argv = old_argv

    backends = build_backends("real", log=lambda s: print(s, flush=True))
    _ROUTER = FusionRouter(backends)
    _QUEUE = ClusterBatchQueue(_ROUTER.complete)
    return _ROUTER, _QUEUE


def handler(job: dict[str, Any]) -> dict[str, Any]:
    router, queue = _ensure_engine()
    inp = job.get("input") or {}
    if inp.get("openai_route") == "/v1/models":
        return {"object": "list", "data": router.list_models()}

    req_body = inp.get("openai_input") if isinstance(inp.get("openai_input"), dict) else inp
    if "messages" not in req_body and "prompt" in req_body:
        req_body = {**req_body, "messages": [{"role": "user", "content": str(req_body["prompt"])}]}
    comp, q_meta = queue.submit(req_body)
    comp.telemetry["queue"] = q_meta
    return {
        "id": f"chatcmpl-{job.get('id', 'serverless')}",
        "object": "chat.completion",
        "model": comp.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": comp.content}, "finish_reason": comp.finish_reason}],
        "usage": comp.usage,
        "x_clover_telemetry": comp.telemetry,
    }


if __name__ == "__main__":
    import runpod  # type: ignore[import-not-found]

    runpod.serverless.start({"handler": handler})
