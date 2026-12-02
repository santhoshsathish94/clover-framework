"""Built-in Pod Web Console & Universal HG Model Porter (`clover_pod_console.py`).

Gives RunPod & Vast.ai GPU renters a vLLM-compatible `/v1` server PLUS a zero-dependency
interactive Web Console at `GET /` to:
  1. Launch ready Clover `HG4-16R` / `K31H` models in 1 click (saved to the Pod's `/workspace`).
  2. Port ANY Hugging Face `safetensors` model (`Llama`, `Qwen`, `Mistral`, `DeepSeek`, `Gemma`,
     `Phi`, `Mixtral`, etc.) into Clover `HG4-16R` / `K31H` and serve it immediately on Clover's
     own pure C11 + CUDA `libhg_cuda_accel.so` engine (ZERO `llama.cpp`, ZERO `vLLM`, ZERO `PyTorch`).
  3. Run live `batch=1` decode `tok/s` + 4-way `T=0` Request Clubbing benchmarks & test chat.
  4. Optionally export a ported model to the renter's OWN Hugging Face namespace (hard-blocking
     `Santhoshsathish94/*` so nothing can ever be pushed to Clover's maintainer account).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
TOOLS_DIR = HERE.parent
SRC_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import backends as B
import hg_universal_backend as hub

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

READY_HG_PRESETS: list[dict[str, Any]] = [
    {
        "id": "lfm3-omni-2b",
        "title": "LFM3-Omni-2B (HG4-16R)",
        "hf_repo": "Santhoshsathish94/LFM3-Omni-2B-HG4-16R",
        "engine_type": "bespoke_c11_cuda",
        "hg_gib": 0.83,
        "min_vram_gb": 2,
        "badge": "Fits Any GPU / CPU · 200+ tok/s on RTX 3090",
    },
    {
        "id": "qwen3.6-35b-a3b",
        "title": "Qwen3.6-35B-A3B MoE (HG4-16R-OP)",
        "hf_repo": "Santhoshsathish94/Qwen3.6-35B-A3B-HG4-16R-OP",
        "engine_type": "bespoke_c11_cuda",
        "hg_gib": 17.24,
        "min_vram_gb": 22,
        "badge": "70 GB BF16 → 17.2 GiB · Fits 1× 24 GB RTX 3090 / 4090",
    },
    {
        "id": "Santhoshsathish94/Goedel-Prover-V2-32B-HG4-16R",
        "title": "Goedel-Prover-V2-32B (HG4-16R)",
        "hf_repo": "Santhoshsathish94/Goedel-Prover-V2-32B-HG4-16R",
        "engine_type": "universal_c11_cuda",
        "hg_gib": 15.42,
        "min_vram_gb": 20,
        "badge": "64 GB BF16 → 15.4 GiB · Lean 4 Prover · Fits 1× 24 GB GPU",
    },
    {
        "id": "nemotron-3.5-super-vl",
        "title": "Nemotron-3.5-Super-VL-120B (HG4-16R-OP)",
        "hf_repo": "Santhoshsathish94/Nemotron-3.5-Super-VL-120B-HG4-16R-OP",
        "engine_type": "bespoke_c11_cuda",
        "hg_gib": 58.23,
        "min_vram_gb": 72,
        "badge": "240 GB BF16 → 58.2 GiB · Fits 4× 24 GB RTX 3090/4090 or 1× 80 GB",
    },
]


def query_gpu_inventory() -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    rocm_smi = shutil.which("rocm-smi") or shutil.which("amd-smi")
    gpus: list[dict[str, Any]] = []
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=index,name,memory.total,memory.used,memory.free,compute_cap", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            )
            for ln in out.splitlines():
                parts = [x.strip() for x in ln.split(",")]
                if len(parts) >= 6:
                    gpus.append({
                        "index": int(parts[0]),
                        "vendor": "NVIDIA",
                        "name": parts[1],
                        "total_mib": int(float(parts[2])),
                        "used_mib": int(float(parts[3])),
                        "free_mib": int(float(parts[4])),
                        "compute_cap": parts[5],
                    })
        except Exception:
            pass
    elif rocm_smi:
        try:
            out = subprocess.check_output([rocm_smi, "--showproductname", "--showmeminfo", "vram", "--json"], text=True, timeout=5)
            rj = json.loads(out)
            for idx, (_, card) in enumerate(rj.items()):
                if isinstance(card, dict):
                    tot_b = int(card.get("VRAM Total Memory (B)") or 0)
                    used_b = int(card.get("VRAM Total Used Memory (B)") or 0)
                    gpus.append({
                        "index": idx,
                        "vendor": "AMD",
                        "name": str(card.get("Card series") or card.get("Card model") or "AMD Radeon/Instinct"),
                        "total_mib": tot_b // (1024 * 1024),
                        "used_mib": used_b // (1024 * 1024),
                        "free_mib": max(0, (tot_b - used_b) // (1024 * 1024)),
                        "compute_cap": "rocm",
                    })
        except Exception:
            pass
    total_vram_gib = round(sum(g["total_mib"] for g in gpus) / 1024.0, 2)
    cloud_provider = (
        "RunPod" if os.environ.get("RUNPOD_POD_ID")
        else ("Vast.ai" if (os.environ.get("VAST_CONTAINERLABEL") or os.environ.get("OPEN_BUTTON_TOKEN"))
              else ("Hugging Face Endpoint" if Path("/repository").is_dir() else "Universal Local / Cloud"))
    )
    return {
        "provider": cloud_provider,
        "gpu_count": len(gpus),
        "total_vram_gib": total_vram_gib,
        "gpus": gpus,
        "engine": "Clover Universal C11 (x86 AVX-512/AVX2 + ARM64 NEON) + GPU (NVIDIA CUDA + AMD ROCm)",
    }


class PodConsoleController:
    """Manages async model downloads, HG conversions, live benchmarks, and BYO-HF exports on a Pod."""

    def __init__(self, router: Any, batch_queue: Any, metrics_ledger: Any, cache_dir: Path | None = None) -> None:
        self.router = router
        self.batch_queue = batch_queue
        self.metrics_ledger = metrics_ledger
        default_cache = os.environ.get("CLOVER_HG_CACHE") or ("/workspace/hg-cache" if Path("/workspace").is_dir() else str(Path.home() / ".cache" / "clover-hg"))
        self.cache_dir = Path(cache_dir or default_cache).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._ported_registry: dict[str, dict[str, Any]] = {}

    def _new_job(self, kind: str, target: str) -> str:
        jid = "job_" + uuid.uuid4().hex[:10]
        with self._lock:
            self._jobs[jid] = {
                "id": jid,
                "kind": kind,
                "target": target,
                "status": "running",
                "step": "queued",
                "started_at": round(time.time(), 2),
                "elapsed_s": 0.0,
                "result": None,
                "error": None,
            }
        return jid

    def _update_job(self, jid: str, **fields: Any) -> None:
        with self._lock:
            if jid in self._jobs:
                self._jobs[jid].update(fields)
                self._jobs[jid]["elapsed_s"] = round(time.time() - self._jobs[jid]["started_at"], 2)

    def status_snapshot(self) -> dict[str, Any]:
        hw = query_gpu_inventory()
        loaded = []
        for mid, be in list(self.router.backends.items()):
            hg_dir = getattr(be, "hg_dir", None)
            arch = getattr(be, "arch_info", None)
            loaded.append({
                "id": mid,
                "kind": be.kind,
                "family": be.family,
                "hg_dir": str(hg_dir) if hg_dir else None,
                "arch": arch,
            })
        with self._lock:
            jobs = list(self._jobs.values())[-12:]
            for j in jobs:
                if j["status"] == "running":
                    j["elapsed_s"] = round(time.time() - j["started_at"], 2)
            ported = dict(self._ported_registry)
        return {
            "hardware": hw,
            "cache_dir": str(self.cache_dir),
            "loaded_models": loaded,
            "presets": READY_HG_PRESETS,
            "ported_models": ported,
            "jobs": list(reversed(jobs)),
            "metrics": self.metrics_ledger.snapshot(registered_models=[m["id"] for m in loaded]),
        }

    def start_load_preset(self, preset_id: str) -> dict[str, Any]:
        preset = next((p for p in READY_HG_PRESETS if p["id"] == preset_id or p["hf_repo"] == preset_id), None)
        if not preset:
            raise ValueError(f"Unknown preset `{preset_id}`")
        jid = self._new_job("load_preset", preset["id"])

        def _worker() -> None:
            try:
                if preset["engine_type"] == "bespoke_c11_cuda":
                    import clover_hg_serve as chs

                    canon = chs.ALIASES.get(preset["id"], preset["id"])
                    lib_dir = self.cache_dir / "bin"
                    self._update_job(jid, step=f"Compiling C11/CUDA engine for {canon}...")
                    chs.ensure_compiled(SRC_ROOT, lib_dir, [canon], os.environ.get("CLOVER_CUDA_GPUS", "auto"))
                    os.environ["CLOVER_NATIVE_LIB_DIR"] = str(lib_dir)
                    self._update_job(jid, step=f"Downloading {preset['hf_repo']} to {self.cache_dir}...")
                    mdir = chs.ensure_weights(canon, self.cache_dir)
                    env_key = str(chs.MODEL_REGISTRY[canon]["env_var"])
                    os.environ[env_key] = str(mdir)
                    gw_id = "clover-35b-a3b" if canon == "qwen3.6-35b-a3b" else canon
                    with B.ENGINE_LOCK:
                        paths = B.discover_paths()
                        be = B.make_native_backend(gw_id, paths[gw_id])
                        self.router.register_backend(gw_id, be)
                        if canon == "qwen3.6-35b-a3b":
                            self.router.register_backend("qwen3.6-35b-a3b", be)
                    self._update_job(jid, status="completed", step="ready", result={"model_id": canon, "hg_dir": str(mdir)})
                else:
                    self._update_job(jid, step=f"Downloading {preset['hf_repo']} & building index...")
                    hg_dir, meta = hub.ensure_any_model_hg(preset["hf_repo"], self.cache_dir, verify=False)
                    with B.ENGINE_LOCK:
                        be = hub.make_universal_hg_backend(preset["hf_repo"], hg_dir, lib_dir=self.cache_dir / "bin")
                        self.router.register_backend(preset["hf_repo"], be)
                    self._update_job(jid, status="completed", step="ready", result={"model_id": preset["hf_repo"], "meta": meta})
            except Exception as exc:
                self._update_job(jid, status="failed", step="error", error=f"{type(exc).__name__}: {exc}")

        threading.Thread(target=_worker, name=f"pod-preset-{jid}", daemon=True).start()
        return {"ok": True, "job_id": jid, "target": preset["id"]}

    def start_port_hf_model(self, body: dict[str, Any]) -> dict[str, Any]:
        repo_id = str(body.get("repo_id") or body.get("model") or "").strip()
        if not _HF_REPO_ID_RE.match(repo_id):
            raise ValueError("Enter a valid Hugging Face repository ID `<org>/<model>` (e.g. `Qwen/Qwen3-0.6B` or `Qwen/Qwen3-8B`).")
        bits = int(body.get("bits") or 4)
        if bits not in (2, 4):
            raise ValueError("`bits` must be 4 (`HG4-16R`) or 2 (`HG2-16R`).")
        moe_cold = int(body.get("moe_cold_bits") or bits)
        if moe_cold not in (2, 4):
            moe_cold = bits
        hot_exp = max(1, min(int(body.get("hot_experts") or 42), 256))
        use_ldlq = bool(body.get("ldlq", False))
        verify = bool(body.get("verify", True))
        cleanup_raw = bool(body.get("cleanup_raw", True))
        hf_token = str(body.get("hf_token") or "").strip() or None

        jid = self._new_job("port_hf_model", repo_id)

        def _worker() -> None:
            try:
                self._update_job(jid, step=f"Downloading & porting `{repo_id}` -> HG{bits}-16R on Pod...")
                hg_dir, meta = hub.ensure_any_model_hg(
                    repo_id,
                    self.cache_dir,
                    bits=bits,
                    moe_cold_bits=moe_cold,
                    hot_experts=hot_exp,
                    use_ldlq=use_ldlq,
                    verify=verify,
                    hf_token=hf_token,
                    cleanup_raw_download=cleanup_raw,
                )
                self._update_job(jid, step=f"Loading `{repo_id}` onto Clover Native C11 + CUDA HG Engine...")
                with B.ENGINE_LOCK:
                    be = hub.make_universal_hg_backend(repo_id, hg_dir, lib_dir=self.cache_dir / "bin")
                    self.router.register_backend(repo_id, be)
                with self._lock:
                    self._ported_registry[repo_id] = {
                        "repo_id": repo_id,
                        "hg_dir": str(hg_dir),
                        "bits": bits,
                        "moe_cold_bits": moe_cold,
                        "meta": meta,
                    }
                self._update_job(jid, status="completed", step="serving", result={"model_id": repo_id, **meta})
            except Exception as exc:
                self._update_job(jid, status="failed", step="error", error=f"{type(exc).__name__}: {exc}")

        threading.Thread(target=_worker, name=f"pod-port-{jid}", daemon=True).start()
        return {"ok": True, "job_id": jid, "repo_id": repo_id}

    def run_live_benchmark(self, body: dict[str, Any]) -> dict[str, Any]:
        loaded_ids = list(self.router.backends.keys())
        if not loaded_ids:
            raise ValueError("No model is currently loaded. Load a preset or port a Hugging Face model first.")
        model_id = str(body.get("model") or loaded_ids[0]).strip()
        max_tokens = max(8, min(int(body.get("max_tokens") or 48), 128))
        prompt = str(body.get("prompt") or "Explain in two crisp sentences why memory bandwidth limits LLM decoding speed.").strip()

        # 1. Single-stream batch=1 decode benchmark (reset cache first for honest prefill + decode measurement)
        be = self.router.backends.get(model_id)
        if be and hasattr(be, "reset_cache"):
            be.reset_cache()

        t0 = time.perf_counter()
        comp, q_meta = self.batch_queue.submit(
            {
                "model": model_id,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
                "x_clover_clubbing": False,
            },
            priority=0,
        )
        wall_single_ms = (time.perf_counter() - t0) * 1000.0
        steps = comp.telemetry.get("steps") or [{}]
        st0 = steps[-1] if steps else {}
        decode_ms = float(st0.get("decode_ms") or wall_single_ms)
        prefill_ms = float(st0.get("prefill_ms") or 0.0)
        comp_toks = int(comp.usage.get("completion_tokens") or 0)
        prompt_toks = int(comp.usage.get("prompt_tokens") or 0)
        pure_decode_tok_s = round((comp_toks * 1000.0) / max(decode_ms, 0.1), 2)
        e2e_tok_s = round((comp_toks * 1000.0) / max(wall_single_ms, 0.1), 2)
        self.metrics_ledger.record_completion(
            model=model_id,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            wall_ms=wall_single_ms,
            instance_id=f"{model_id}@pod-gpu",
            benchmark_tag="pod_console_bench",
        )

        # 2. 4-Way Concurrent T=0 Request Clubbing Proof
        bar = threading.Barrier(4)
        club_outs: list[tuple[Any, dict[str, Any]]] = [(None, {})] * 4
        club_prompt = f"{prompt} [club-id={uuid.uuid4().hex[:6]}]"

        def _club_caller(idx: int) -> None:
            bar.wait(timeout=10.0)
            club_outs[idx] = self.batch_queue.submit(
                {
                    "model": model_id,
                    "temperature": 0.0,
                    "max_tokens": min(max_tokens, 32),
                    "messages": [{"role": "user", "content": club_prompt}],
                },
                priority=1,
            )

        t_c0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_club_caller, i) for i in range(4)]
            for f in futs:
                f.result(timeout=120.0)
        club_wall_ms = (time.perf_counter() - t_c0) * 1000.0
        coalesced = sum(1 for _, qm in club_outs if qm.get("clubbed_coalesced"))
        club_toks_total = sum(int((c.usage or {}).get("completion_tokens") or 0) for c, _ in club_outs if c is not None)
        club_agg_tok_s = round((club_toks_total * 1000.0) / max(club_wall_ms, 0.1), 2)

        eng_obj = getattr(be, "engine", None)
        gpu_res = getattr(eng_obj, "gpu_resident", None)
        isa_nm = getattr(eng_obj, "isa_name", None)
        return {
            "model": model_id,
            "gpu_resident": gpu_res,
            "engine_mode": isa_nm,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "single_stream_decode_tok_s": pure_decode_tok_s,
            "end_to_end_tok_s": e2e_tok_s,
            "clubbed_4way_coalesced": coalesced,
            "clubbed_4way_aggregate_tok_s": club_agg_tok_s,
            "sample_output": comp.content[:600],
        }

    def export_ported_model(self, body: dict[str, Any]) -> dict[str, Any]:
        source_model = str(body.get("source_model") or "").strip()
        target_repo = str(body.get("target_repo") or "").strip()
        hf_token = str(body.get("hf_token") or "").strip()
        private = bool(body.get("private", False))

        with self._lock:
            entry = self._ported_registry.get(source_model)
        if not entry:
            be = self.router.backends.get(source_model)
            hg_dir = getattr(be, "hg_dir", None) if be else None
            if not hg_dir:
                raise ValueError(f"Model `{source_model}` is not a locally ported HG model on this Pod.")
        else:
            hg_dir = Path(entry["hg_dir"])

        return hub.export_hg_to_user_hf(Path(hg_dir), target_repo, hf_token, private=private)


CONSOLE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HG — Model-Independent GPU/CPU Engine &amp; Pod Console</title>
<style>
  :root {
    --bg: #0c1412;
    --panel: #13201c;
    --panel-2: #182924;
    --border: #263e37;
    --text: #ecf4f1;
    --muted: #98b0a8;
    --teal: #149683;
    --teal-hi: #1bb39d;
    --gold: #f5b841;
    --danger: #ef5350;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .wrap { max-width: 1240px; margin: 0 auto; padding: 22px 20px 48px; }
  .topbar {
    display: flex; flex-wrap: wrap; gap: 14px; justify-content: space-between; align-items: center;
    padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 40px; height: 40px; border-radius: 10px; background: var(--teal);
    display: flex; align-items: center; justify-content: center; font-size: 21px; font-weight: 800;
  }
  h1 { margin: 0; font-size: 20px; letter-spacing: -0.02em; }
  .sub { font-size: 12.5px; color: var(--muted); margin-top: 2px; }
  .hw-pill {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 999px;
    padding: 7px 14px; font-size: 12.5px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    color: #86efac;
  }
  .auth-bar {
    display: none; margin-bottom: 16px; background: #261e12; border: 1px solid #6b4e1b;
    padding: 10px 14px; border-radius: 10px; align-items: center; gap: 10px;
  }
  .auth-bar.show { display: flex; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px;
  }
  .card h2 {
    margin: 0 0 6px; font-size: 14px; text-transform: uppercase; letter-spacing: 0.05em; color: #6ee7b7;
  }
  .card p.hint { margin: 0 0 14px; font-size: 12.5px; color: var(--muted); }
  label { display: block; font-size: 12px; color: var(--muted); margin: 10px 0 4px; font-weight: 600; }
  input, select, textarea {
    width: 100%; background: #09100e; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 11px; font-size: 13px; font-family: inherit;
  }
  input.mono, textarea.mono, pre { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
  .row { display: flex; gap: 10px; align-items: center; }
  .row > * { flex: 1; }
  button {
    background: var(--teal); color: #fff; border: none; border-radius: 8px;
    padding: 9px 14px; font-size: 13px; font-weight: 700; cursor: pointer;
  }
  button:hover { background: var(--teal-hi); }
  button.sec { background: var(--panel-2); border: 1px solid var(--border); color: var(--text); }
  button.sec:hover { background: #213831; }
  .preset {
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
    padding: 10px 12px; border: 1px solid var(--border); border-radius: 10px;
    background: #0f1a17; margin-bottom: 8px;
  }
  .preset-title { font-weight: 700; font-size: 13.5px; }
  .preset-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .active-tag {
    background: rgba(20,150,131,0.22); border: 1px solid var(--teal); color: #6ee7b7;
    font-size: 11px; font-weight: 700; padding: 4px 9px; border-radius: 999px; white-space: nowrap;
  }
  .kv {
    display: flex; justify-content: space-between; padding: 6px 0;
    border-bottom: 1px solid #1e312b; font-size: 12.5px;
  }
  .kv:last-child { border-bottom: none; }
  .gold { color: var(--gold); font-weight: 700; }
  pre {
    background: #080e0c; border: 1px solid var(--border); border-radius: 9px;
    padding: 11px; font-size: 12px; overflow-x: auto; white-space: pre-wrap; word-break: break-word;
  }
  .job-box {
    margin-top: 12px; padding: 10px 12px; border-radius: 9px; background: #0d1714;
    border: 1px solid var(--border); font-size: 12px;
  }
  details { margin-top: 14px; border-top: 1px solid var(--border); padding-top: 10px; }
  summary { cursor: pointer; font-size: 12.5px; font-weight: 700; color: var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <div class="logo">&#9752;</div>
      <div>
        <h1>HG &mdash; Model-Independent GPU/CPU Engine &amp; Pod Console</h1>
        <div class="sub">100% Native C11 + CUDA <code>HG</code> Engine (<code>HG4-16R</code> / <code>K31H</code>) &middot; OpenAI <code>/v1</code> Compatible &middot; Zero <code>llama.cpp</code> / Zero <code>vLLM</code></div>
      </div>
    </div>
    <div class="hw-pill" id="hw-pill">Detecting GPU &amp; Engine...</div>
  </div>

  <div class="auth-bar" id="auth-bar">
    <span style="font-size:12.5px;color:#fcd34d;font-weight:700">API Key Required on This Pod:</span>
    <input type="password" id="api-key-input" class="mono" placeholder="Paste OPENAI_API_KEY / CLOVER_GATEWAY_API_KEY" style="max-width:340px">
    <button onclick="saveApiKey()">Unlock Console</button>
  </div>

  <div class="grid">
    <div class="card">
      <h2>1. Ready Clover HG Models (1-Click Serve)</h2>
      <p class="hint">Pre-converted Hadamard-Grouped checkpoints downloaded directly to your Pod's <code>/workspace</code>.</p>
      <div id="presets-list"></div>
      <div class="job-box" id="jobs-box">No active background jobs.</div>
    </div>

    <div class="card">
      <h2>2. Port ANY Hugging Face Model to HG Format</h2>
      <p class="hint">Convert any public or private <code>safetensors</code> model (<code>Qwen</code>, <code>Llama</code>, <code>Mistral</code>, <code>DeepSeek</code>, <code>Gemma</code>, <code>Phi</code>, <code>Mixtral</code>) into 4-bit <code>HG4-16R</code> on this Pod &amp; serve immediately.</p>
      <label for="hf-repo">Hugging Face Model Repo ID</label>
      <input id="hf-repo" class="mono" placeholder="e.g. Qwen/Qwen3-8B or meta-llama/Llama-3.2-3B-Instruct" value="Qwen/Qwen3-0.6B">
      <div class="row" style="margin-top:6px">
        <div>
          <label for="hg-mode">HG Quantization Mode</label>
          <select id="hg-mode">
            <option value="hg4">HG4-16R (4.125 bpw &middot; ~4x smaller)</option>
            <option value="k31h">K31H MoE (4b Hot + 2b Cold Experts)</option>
          </select>
        </div>
        <div>
          <label for="hf-read-tok">Optional HF Read Token (gated models)</label>
          <input id="hf-read-tok" type="password" class="mono" placeholder="hf_... (stays on your Pod)">
        </div>
      </div>
      <div style="margin-top:12px;display:flex;gap:10px">
        <button onclick="portHfModel()">Port to HG &amp; Serve on /v1</button>
      </div>

      <details>
        <summary>Optional: Export Ported HG Model to YOUR Hugging Face Account</summary>
        <p class="hint" style="margin-top:6px">Ported models stay locally on your Pod by default. To publish to your own HF account, enter <code>&lt;your-hf-username&gt;/&lt;repo-hg4&gt;</code> and your write token.</p>
        <label for="exp-target">Your Target HF Repo (<code>&lt;your-username&gt;/&lt;model-hg4&gt;</code>)</label>
        <input id="exp-target" class="mono" placeholder="your-username/Qwen3-8B-HG4-16R">
        <label for="exp-tok">Your Personal HF Write Token</label>
        <input id="exp-tok" type="password" class="mono" placeholder="hf_...">
        <button class="sec" style="margin-top:10px" onclick="exportToUserHf()">Upload to My Hugging Face</button>
        <div id="exp-msg" style="font-size:12px;margin-top:6px;color:var(--muted)"></div>
      </details>
    </div>

    <div class="card">
      <h2>3. Live Speed Benchmark &amp; OpenAI Playground</h2>
      <p class="hint">Measure real single-stream <code>batch=1</code> decode <code>tok/s</code> and 4-way <code>T=0</code> Request Clubbing on your GPU.</p>
      <label for="active-model">Active Loaded Model</label>
      <select id="active-model"></select>
      <label for="bench-prompt">Prompt</label>
      <textarea id="bench-prompt" rows="2">Explain in two crisp sentences why memory bandwidth limits LLM decoding speed.</textarea>
      <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap">
        <button onclick="runChat()">Send Chat (/v1)</button>
        <button class="sec" onclick="runBenchmark()">Run Decode tok/s Benchmark</button>
      </div>
      <div id="bench-stats" style="margin-top:12px"></div>
      <pre id="chat-out">Ready. Select or port a model to test live inference.</pre>
      <label>OpenAI SDK / cURL Endpoint</label>
      <pre id="curl-snip"></pre>
    </div>
  </div>
</div>

<script>
let apiKey = localStorage.getItem('clover_pod_api_key') || '';
let lastLoadedKey = '';

function hdrs() {
  const h = {'Content-Type': 'application/json'};
  if (apiKey) h['Authorization'] = 'Bearer ' + apiKey;
  return h;
}

function saveApiKey() {
  apiKey = document.getElementById('api-key-input').value.trim();
  localStorage.setItem('clover_pod_api_key', apiKey);
  refreshStatus();
}

function updateCurl() {
  const sel = document.getElementById('active-model').value || 'lfm3-omni-2b';
  const base = window.location.origin + '/v1';
  const authLine = apiKey ? `  -H "Authorization: Bearer ${apiKey}" \\\n` : '';
  document.getElementById('curl-snip').textContent =
`curl ${base}/chat/completions \\
  -H "Content-Type: application/json" \\
${authLine}  -d '{"model":"${sel}","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'`;
}

async function refreshStatus() {
  try {
    const r = await fetch('/v1/clover/pod/status', {headers: hdrs()});
    if (r.status === 401) {
      document.getElementById('auth-bar').classList.add('show');
      return;
    }
    document.getElementById('auth-bar').classList.remove('show');
    const d = await r.json();
    const hw = d.hardware || {};
    if (hw.gpu_count > 0) {
      const g0 = hw.gpus[0];
      document.getElementById('hw-pill').textContent = `${hw.provider} · ${hw.gpu_count}x ${g0.name} (${hw.total_vram_gib} GiB VRAM · sm_${g0.compute_cap.replace('.','')})`;
    } else {
      document.getElementById('hw-pill').textContent = `${hw.provider} · Pure C11 CPU SIMD Mode (0 GPUs)`;
    }

    const loadedIds = (d.loaded_models || []).map(m => m.id + ':' + m.kind);
    const curKey = JSON.stringify(loadedIds);
    if (curKey !== lastLoadedKey) {
      lastLoadedKey = curKey;
      const loadedSet = new Set((d.loaded_models || []).map(m => m.id));
      const pEl = document.getElementById('presets-list');
      pEl.innerHTML = '';
      for (const p of (d.presets || [])) {
        const isLoaded = loadedSet.has(p.id) || (p.id === 'qwen3.6-35b-a3b' && loadedSet.has('clover-35b-a3b'));
        const row = document.createElement('div');
        row.className = 'preset';
        row.innerHTML = `<div><div class="preset-title">${p.title}</div><div class="preset-sub">${p.badge}</div></div>` +
          (isLoaded ? `<span class="active-tag">Serving</span>` : `<button class="sec" data-pid="${p.id}">Load</button>`);
        const btn = row.querySelector('button');
        if (btn) btn.onclick = () => loadPreset(p.id);
        pEl.appendChild(row);
      }

      const sel = document.getElementById('active-model');
      const prev = sel.value;
      sel.innerHTML = '';
      for (const m of (d.loaded_models || [])) {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = `${m.id} (${m.kind})`;
        sel.appendChild(opt);
      }
      if (prev && [...sel.options].some(o => o.value === prev)) sel.value = prev;
      sel.onchange = updateCurl;
      updateCurl();
    }

    const jobs = d.jobs || [];
    const jb = document.getElementById('jobs-box');
    if (!jobs.length) {
      jb.textContent = 'No conversion or download jobs yet.';
    } else {
      const j = jobs[0];
      let extra = '';
      if (j.result && j.result.conversion) {
        const c = j.result.conversion;
        extra = ` · ${c.orig_total_gib || '?'} GiB -> ${c.hg_total_gib || '?'} GiB (${c.compression_ratio_x || '?'}x smaller, cos=${c.mean_verify_cosine || 'n/a'})`;
      }
      jb.textContent = `[${j.status.toUpperCase()}] ${j.target} — ${j.step} (${j.elapsed_s}s)${extra}${j.error ? ' — ' + j.error : ''}`;
    }
  } catch (e) {
    console.error(e);
  }
}

async function loadPreset(pid) {
  await fetch('/v1/clover/pod/load-preset', {method: 'POST', headers: hdrs(), body: JSON.stringify({preset_id: pid})});
  refreshStatus();
}

async function portHfModel() {
  const repo_id = document.getElementById('hf-repo').value.trim();
  const mode = document.getElementById('hg-mode').value;
  const hf_token = document.getElementById('hf-read-tok').value.trim();
  const body = {repo_id, bits: 4, moe_cold_bits: mode === 'k31h' ? 2 : 4, verify: true, hf_token};
  const r = await fetch('/v1/clover/pod/port-model', {method: 'POST', headers: hdrs(), body: JSON.stringify(body)});
  const d = await r.json();
  if (!r.ok) alert(d.error ? d.error.message || d.error : JSON.stringify(d));
  refreshStatus();
}

async function exportToUserHf() {
  const source_model = document.getElementById('active-model').value || document.getElementById('hf-repo').value.trim();
  const target_repo = document.getElementById('exp-target').value.trim();
  const hf_token = document.getElementById('exp-tok').value.trim();
  const msgEl = document.getElementById('exp-msg');
  msgEl.textContent = 'Uploading to your Hugging Face account...';
  const r = await fetch('/v1/clover/pod/export-hf', {
    method: 'POST', headers: hdrs(), body: JSON.stringify({source_model, target_repo, hf_token})
  });
  const d = await r.json();
  msgEl.textContent = r.ok ? `Uploaded: ${d.url}` : `Blocked / Error: ${(d.error && d.error.message) || d.error || JSON.stringify(d)}`;
}

async function runChat() {
  const model = document.getElementById('active-model').value;
  const prompt = document.getElementById('bench-prompt').value.trim();
  const out = document.getElementById('chat-out');
  if (!model) { out.textContent = 'Load or port a model first.'; return; }
  out.textContent = 'Generating on Clover HG Engine...';
  const t0 = performance.now();
  const r = await fetch('/v1/chat/completions', {
    method: 'POST', headers: hdrs(),
    body: JSON.stringify({model, messages: [{role: 'user', content: prompt}], max_tokens: 160, temperature: 0.0})
  });
  const d = await r.json();
  if (!r.ok) { out.textContent = JSON.stringify(d, null, 2); return; }
  const tel = d.x_clover_telemetry || {};
  out.textContent = d.choices[0].message.content + `\n\n[decode: ${tel.decode_tok_per_s || '?'} tok/s · tokens: ${(d.usage||{}).completion_tokens || 0} · wall: ${Math.round(performance.now()-t0)} ms]`;
}

async function runBenchmark() {
  const model = document.getElementById('active-model').value;
  const prompt = document.getElementById('bench-prompt').value.trim();
  const st = document.getElementById('bench-stats');
  if (!model) { st.textContent = 'Load or port a model first.'; return; }
  st.textContent = 'Running single-stream (batch=1) + 4-way T=0 clubbing benchmark...';
  const r = await fetch('/v1/clover/pod/benchmark', {
    method: 'POST', headers: hdrs(), body: JSON.stringify({model, prompt, max_tokens: 48})
  });
  const d = await r.json();
  if (!r.ok) { st.textContent = JSON.stringify(d); return; }
  st.innerHTML =
    `<div class="kv"><span>Single-Stream Decode (<code>batch = 1</code>)</span><span class="gold">${Number(d.single_stream_decode_tok_s)} tok/s</span></div>` +
    `<div class="kv"><span>4-Way <code>T = 0</code> Clubbed Throughput (${Number(d.clubbed_4way_coalesced)}/3 coalesced)</span><span class="gold">${Number(d.clubbed_4way_aggregate_tok_s)} tok/s</span></div>` +
    `<div class="kv"><span>Prefill / Decode Wall</span><span>${Number(d.prefill_ms)} ms / ${Number(d.decode_ms)} ms (${Number(d.completion_tokens)} tok)</span></div>`;
  document.getElementById('chat-out').textContent = d.sample_output || '';
}

refreshStatus();
setInterval(refreshStatus, 5000);
</script>
</body>
</html>
"""
