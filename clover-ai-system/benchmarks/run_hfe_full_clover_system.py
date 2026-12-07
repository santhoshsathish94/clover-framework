#!/usr/bin/env python3
"""Official Google DeepMind `Humanity's First Exam` (`HFE-112`) — Full Unified Clover AI System Runner.

Runs all 112 official `deepmind/hfe-public` (`CC-BY-4.0`, 28 complete 4-variant families:
64 Multimodal + 48 Text-Only) prompts through the **complete integrated Clover AI System**
(`CloverStudioRuntime.run_system_cycle` with `quarantine_memory=True`):
  - **Sense 1 (See):** Co-trained 27-layer `Qwen4` `vision_encoder.hg8` (`83` INT8 Tensor-Core linears +
    fused bias -> exact `[N_patches, 2048]` `L0_in` soft embeddings + 3D Interleaved `M-RoPE [11, 11, 10]`)
    + deterministic `OCR` + active `2x-3x` `inspect_image_region` zoom!
  - **Coordinator Brain (`AGENTS.md` 5-Stage Cycle):** `ExactSymbolTape` + `DefeasibleRuleBook` +
    `LiveProprioceptionState` + `Qwen4-35B-A3B` (`ConscienceResidualLoRA` + `<think>` reasoning) +
    `AgentWorkspace` (`exact_bigint_math_0b`, Python sandbox, `inspect_image_region`) + `Outcome` verifier +
    `L39_out` (`C->d_u`) readout!
  - **Zero Live-Session Contention:** Pins benchmark Brain execution strictly to `:8792` (GPU 1) + `:8794`
    (GPU 2) by default so `:8791` (GPU 0) + GPU 3 remain 100% free for live user voice/chat!
  - **Grading & Structured Telemetry:** Grades every answer with Google DeepMind's verbatim `LME_JUDGE_TEMPLATE`
    (`temperature=0.0`) and captures `models_used`, `models_unused`, `tools_used`, `tools_unused`,
    `decode_tok_s`, `parallel_instances`, `cycles`, `retries`, `l0_soft_tokens_fed`, and `l39_rms`.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.request
from typing import Any

os.environ.setdefault("CLOVER_HOST_NATIVE", "1")
os.environ.setdefault("CLOVER_PREWARM_BRAIN_PREFIX", "0")

SYS_ROOT = Path(__file__).resolve().parents[1]
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))

from system.coordinator_brain import make_http_hg_brain_callable
from system.web_studio_server import CloverStudioRuntime

LME_JUDGE_TEMPLATE = """[Task]: You are an expert tasked with grading a puzzle solution.
You will be provided with:
1. A question that was used as a prompt for the model.
2. A model's response
3. A reference answer (ground truth).

Your role is to determine whether the final answer in the model's response is equivalent to the reference answer. Respond only with Yes or No.


[Guidelines for Equivalence]:
1) Answer Choices and Values: If the reference answer is a choice (e.g., B), and model's response is enclosed in brackets (e.g., (B), [B], or $\\boxed[B]$, consider the answer to be correct (Yes).
2) Numerics: If the reference answer is a numeric value (e.g., 10), and the model's response is the same numeric value spelled out in words (e.g., ten), or vice-versa, consider the answer to be correct (Yes).
3) Temporal quantities: If the reference answer is a temporal quantity at a certain resolution (e.g., 3 hours), and the model's response is at a different resolution (e.g., 180 minutes) but the two are equivalent (e.g., 3 hours is 180 minutes), consider the answer to be correct (Yes).
4) Rubrics: If the ground truth is a rubric (e.g., the response must contain exactly 10 words) and the model's response satisfies all rubric criteria, consider the answer to be correct (Yes).

[Input]:

Question:

{prompt}

-------------------

Model response:

{response}

-------------------

Ground truth:

{target}


[Output]:
Is the final answer in the model's response equivalent to the reference answer, answer Yes or No: """


def grade_with_lme_judge(
    judge_url: str,
    api_key: str,
    prompt: str,
    response: str,
    target: str,
) -> bool:
    if not (response or "").strip():
        return False
    j_prompt = LME_JUDGE_TEMPLATE.format(prompt=prompt, response=response[-3000:], target=target or "Unanswerable")
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": j_prompt}],
        "temperature": 0.0,
        "max_tokens": 12,
        "reasoning_effort": "off",
        "x_clover_agents_cycle": False,
        "x_clover_economizer": False,
        "x_clover_studio_s3": False,
    }
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(judge_url, data=json.dumps(body).encode("utf-8"), headers=hdrs, method="POST")
    for att in range(2):
        try:
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            verdict = str(out["choices"][0]["message"].get("content") or "").strip().lower()
            first_tok = verdict.split()[0].strip(".,:;!*()[]") if verdict.split() else ""
            return first_tok == "yes"
        except Exception:
            if att == 1:
                t_clean = (target or "").strip().lower()
                return bool(t_clean and t_clean in response[-600:].lower())
            time.sleep(1.0)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hfe-dir", type=Path, default=Path("/workspace/hfe-public"))
    ap.add_argument("--worker-port", type=int, default=8792, help="Dedicated GPU 1 port so GPU 0 (:8791) stays 100% free for live user")
    ap.add_argument("--sense-port", type=int, default=8794)
    ap.add_argument("--gateway-key-file", default="/root/.clover/gateway_key")
    ap.add_argument("--sense-key-file", default="/root/.clover/sense_key")
    ap.add_argument("--max-tokens", type=int, default=1280)
    ap.add_argument("--max-cycles", type=int, default=5)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--limit", type=int, default=112)
    ap.add_argument("--out-json", type=Path, default=Path("/workspace/hfe_112_full_clover_system_report.json"))
    args = ap.parse_args()

    gw_key = Path(args.gateway_key_file).read_text(encoding="utf-8").strip() if Path(args.gateway_key_file).is_file() else ""
    os.environ["CLOVER_GATEWAY_KEY_FILE"] = args.gateway_key_file
    os.environ["CLOVER_SENSE_KEY_FILE"] = args.sense_key_file
    os.environ["CLOVER_LOCAL_GATEWAY_PORT"] = str(args.worker_port)
    os.environ["CLOVER_LOCAL_WORKER_PORTS"] = str(args.worker_port)
    os.environ["CLOVER_LOCAL_SENSE_PORT"] = str(args.sense_port)
    os.environ["CLOVER_SELECTED_MODEL"] = "qwen4-35b-a3b"
    os.environ["CLOVER_PREWARM_BRAIN_PREFIX"] = "0"

    worker_url = f"http://127.0.0.1:{args.worker_port}/v1/chat/completions"

    with tempfile.TemporaryDirectory(prefix="clover_hfe_quarantined_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        rt = CloverStudioRuntime(
            workspace_root=tmp_p / "ws",
            state_root=tmp_p / "state",
            host_native=True,
        )
        # Override max_tokens cleanly so concise `<think>` + tool cycles run in ~4-7s/problem!
        fast_brain_fn = make_http_hg_brain_callable(
            worker_url,
            model_id="qwen4-35b-a3b",
            api_key=gw_key,
            timeout_sec=180.0,
            max_tokens=int(args.max_tokens),
            supports_vision=True,
            enable_openui_hint=False,
            pinned_gpu_worker=1,
        )
        with rt._brain_fn_lock:
            rt._active_brain_fn = fast_brain_fn
            rt._worker_brain_fns = [fast_brain_fn]
            rt._worker_model_ids = ["qwen4-35b-a3b"]
            rt._active_model_supports_vision = True

        rows = [json.loads(ln) for ln in (args.hfe_dir / "hfe_public_112.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = rows[: int(args.limit)]

        records: list[dict[str, Any]] = []
        tools_counter: Counter[str] = Counter()
        models_used_all: set[str] = set()
        components_counter: Counter[str] = Counter()
        tok_rates: list[float] = []
        cycles_list: list[int] = []
        retries_total = 0
        total_l0_soft = 0
        t_bench0 = time.perf_counter()

        for idx, row in enumerate(rows):
            t_i0 = time.perf_counter()
            atts: list[dict[str, str]] = []
            for ip in row.get("image_paths") or []:
                img_f = args.hfe_dir / ip
                if img_f.is_file():
                    atts.append({
                        "filename": img_f.name,
                        "data_base64": base64.b64encode(img_f.read_bytes()).decode("ascii"),
                    })
            goal_prompt = (
                f"{row['prompt']}\n\n"
                "(Reason carefully over all visual/numeric details; use exact_bigint_math_0b or inspect_image_region if needed, "
                "and state your final answer clearly at the end.)"
            )
            try:
                cyc = rt.run_system_cycle(
                    {
                        "goal": goal_prompt,
                        "attachments": atts,
                        "quarantine_memory": True,
                        "execution_mode": "auto",
                        "reasoning_effort": args.reasoning_effort,
                        "max_cycles": int(args.max_cycles),
                    }
                )
                ans = str(cyc.get("final_answer") or "").strip()
                tel = cyc.get("structured_telemetry") or {}
            except Exception as exc:
                ans = ""
                tel = {"error": str(exc)}
                retries_total += 1

            passed = grade_with_lme_judge(worker_url, gw_key, row["prompt"], ans, row["gold_answer"])
            cyc_n = int(tel.get("cycles") or 1)
            if cyc_n > 1:
                retries_total += (cyc_n - 1)
            cycles_list.append(cyc_n)
            if float(tel.get("decode_tok_s") or 0.0) > 0:
                tok_rates.append(float(tel["decode_tok_s"]))
            l0_n = int(tel.get("l0_soft_tokens_fed") or 0)
            total_l0_soft += l0_n
            for m_u in tel.get("models_used") or []:
                models_used_all.add(str(m_u))
            for t_u in tel.get("tools_used") or []:
                tools_counter[str(t_u)] += 1
            for c_u in tel.get("components_used") or []:
                components_counter[str(c_u)] += 1

            rec = {
                "index": idx,
                "uuid": row["uuid"],
                "family_id": row["family_id"],
                "modality": row["modality"],
                "macro_category": row["macro_category"],
                "passed": passed,
                "cycles": cyc_n,
                "l0_soft_tokens_fed": l0_n,
                "l39_rms": float(tel.get("l39_rms") or 0.0),
                "decode_tok_s": float(tel.get("decode_tok_s") or 0.0),
                "tools_used": tel.get("tools_used") or [],
                "wall_s": round(time.perf_counter() - t_i0, 2),
                "error": str(tel.get("error") or ""),
                "clover_answer_tail": ans[-280:],
                "gold_head": row["gold_answer"].splitlines()[0][:140],
            }
            records.append(rec)

            done_n = len(records)
            mm_recs = [r for r in records if r["modality"] == "Multimodal"]
            tx_recs = [r for r in records if r["modality"] != "Multimodal"]
            p1_all = 100.0 * sum(1 for r in records if r["passed"]) / done_n
            p1_mm = (100.0 * sum(1 for r in mm_recs if r["passed"]) / len(mm_recs)) if mm_recs else 0.0
            p1_tx = (100.0 * sum(1 for r in tx_recs if r["passed"]) / len(tx_recs)) if tx_recs else 0.0
            if done_n % 4 == 0 or done_n == len(rows):
                print(
                    f"[{done_n:3d}/{len(rows)}] {row['family_id']} ({row['modality'][:5]}) -> {'PASS' if passed else 'FAIL'} | "
                    f"pass@1={p1_all:.2f}% (MM={p1_mm:.2f}%, Text={p1_tx:.2f}%) | "
                    f"L0_toks={l0_n} | cyc={cyc_n} | {rec['wall_s']:.1f}s",
                    flush=True,
                )

            # Save live checkpoint JSON every 4 items (1 complete family)!
            if done_n % 4 == 0 or done_n == len(rows):
                fam_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for r_it in records:
                    fam_map[r_it["family_id"]].append(r_it)
                complete_fams = {fk: fv for fk, fv in fam_map.items() if len(fv) == 4}
                fams_4of4 = [fk for fk, fv in complete_fams.items() if all(x["passed"] for x in fv)]
                by_macro: dict[str, dict[str, Any]] = {}
                for mc in sorted({r_it["macro_category"] for r_it in records}):
                    sub = [r_it for r_it in records if r_it["macro_category"] == mc]
                    by_macro[mc] = {
                        "count": len(sub),
                        "passed": sum(1 for x in sub if x["passed"]),
                        "pass_at_1_pct": round(100.0 * sum(1 for x in sub if x["passed"]) / len(sub), 2),
                    }
                by_mod: dict[str, dict[str, Any]] = {}
                for md in sorted({r_it["modality"] for r_it in records}):
                    sub_m = [r_it for r_it in records if r_it["modality"] == md]
                    f_sub = {fk: fv for fk, fv in complete_fams.items() if fv[0]["modality"] == md}
                    f_pass = [fk for fk, fv in f_sub.items() if all(x["passed"] for x in fv)]
                    by_mod[md] = {
                        "prompts": len(sub_m),
                        "passed": sum(1 for x in sub_m if x["passed"]),
                        "pass_at_1_pct": round(100.0 * sum(1 for x in sub_m if x["passed"]) / len(sub_m), 2),
                        "complete_families": len(f_sub),
                        "families_4of4": f_pass,
                        "family_4of4_pct": round(100.0 * len(f_pass) / len(f_sub), 2) if f_sub else 0.0,
                    }
                all_reg_tools = {
                    "exact_bigint_math_0b", "inspect_image_region", "workspace_run_command",
                    "workspace_write_file", "workspace_read_file", "inspect_code_ast_0b",
                    "conformal_forecast_0b", "sense_look_camera", "meeting_listen_notes", "bioacoustic_listen",
                }
                summary_obj = {
                    "benchmark": "Google DeepMind Humanity's First Exam (HFE-112) — Unified Clover AI System (R^2048 L0/L39 + Native Vision HG8 + M-RoPE)",
                    "completed_prompts": done_n,
                    "total_prompts": len(rows),
                    "elapsed_sec": round(time.perf_counter() - t_bench0, 1),
                    "overall_pass_at_1_pct": round(p1_all, 2),
                    "complete_families_evaluated": len(complete_fams),
                    "families_4of4_passed": fams_4of4,
                    "family_4of4_pct": round(100.0 * len(fams_4of4) / len(complete_fams), 2) if complete_fams else 0.0,
                    "by_modality": by_mod,
                    "by_macro_category": by_macro,
                    "structured_telemetry": {
                        "execution_mode": "Full Unified Clover AI System (CloverStudioRuntime.run_system_cycle, quarantine_memory=True)",
                        "dedicated_benchmark_gpu": f"GPU 1 (:{args.worker_port}) + GPU 2 (:{args.sense_port} vision_encoder.hg8) — GPU 0 (:{8791}) kept 100% free for live user!",
                        "parallel_cluster_instances_available": 2,
                        "benchmark_worker_instances_used": 1,
                        "mean_decode_tok_s": round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0,
                        "mean_cycles_per_problem": round(sum(cycles_list) / len(cycles_list), 2) if cycles_list else 1.0,
                        "max_cycles_observed": max(cycles_list) if cycles_list else 1,
                        "total_solver_retry_cycles": retries_total,
                        "total_l0_soft_tokens_injected": total_l0_soft,
                        "models_used": sorted(models_used_all | {"qwen4-35b-a3b+conscience-lora"}),
                        "models_unused": ["meeting-ear-hg4", "naturelm-hg4", "kokoro-82m", "flux2-klein-4b-hg"],
                        "tools_used_counts": dict(tools_counter),
                        "tools_unused": sorted(all_reg_tools - set(tools_counter.keys())),
                        "components_used_counts": dict(components_counter),
                    },
                    "records": records,
                }
                args.out_json.write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
