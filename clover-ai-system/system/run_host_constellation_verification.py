"""Host-Native 4× RTX 4090 Multi-Agent Builder, Red-Team & Public Benchmark Verification Suite.

Executes directly on the Clover Host (`74.82.203.78`: `4× RTX 4090` + `96-thread EPYC` + `251 GiB RAM` + `NVMe`)
to verify in real hardware reality (`AGENTS.md` §4):
  1. Linux Host Red-Team Sandbox Isolation (`clover_agent` non-root UID, `0700` secret denial, `:8080`
     self-approval `403` block, `conftest.py` / `os._exit(0)` defeat, built-in tool shadowing block).
  2. End-to-End Agentic Build on Host CPU/RAM/NVMe + Public Internet (`pip/uv` `tabulate` install,
     live HTTPS `web_fetch_live`, parallel `Topology C` 2-GPU `git worktree` module synthesis by
     live `Qwen3.6-35B-A3B-HG4`, pristine `pytest` verification, Alita self-tested custom tool, and
     8-field `context.md` + `todo.md` handoff files).
  3. Public Benchmark Pack (`GSM8K`, `AIME 2024`, `HumanEval`, `CORD-v2`, `LibriSpeech`) comparing
     Single-Agent (`1` worker) vs. Multi-Agent Constellation (`GPUs 0, 1, 2` Brain Workers + `GPU 3`
     Dedicated Vision/Audio Senses) while sampling `nvidia-smi` every 1.0s to prove all 4 GPUs are
     actively utilized in parallel.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.request

SYS_ROOT = Path(__file__).resolve().parents[1]
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))

from system.agent_workspace import (
    AgentSandboxRunner,
    ScopedCustomToolManager,
    web_fetch_live,
)
from system.canary_ratchet import SystemMetricsLedger
from system.coordinator_brain import CloverCoordinatorBrain, make_http_hg_brain_callable
from system.multi_agent_constellation import MultiAgentConstellation, SubagentTodoPlanItem


def _read_key_if_exists(p: str) -> str:
    return Path(p).read_text(encoding="utf-8").strip() if os.path.isfile(p) else ""


class NvidiaSmiSampler:
    """Samples `nvidia-smi` every 0.8s in a background thread to record peak & active GPU utilization."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self.samples: list[list[dict[str, Any]]] = []
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=4.0)
        peak_util: dict[int, int] = {}
        active_samples: dict[int, int] = {}
        simultaneous_max_active = 0
        for snap in self.samples:
            busy_now = 0
            for g in snap:
                idx = g["gpu"]
                u = g["util_pct"]
                peak_util[idx] = max(peak_util.get(idx, 0), u)
                if u >= 5:
                    active_samples[idx] = active_samples.get(idx, 0) + 1
                    busy_now += 1
            simultaneous_max_active = max(simultaneous_max_active, busy_now)
        return {
            "sample_count": len(self.samples),
            "peak_gpu_util_pct": peak_util,
            "active_sample_counts": active_samples,
            "max_simultaneous_busy_gpus": simultaneous_max_active,
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=3,
                )
                snap: list[dict[str, Any]] = []
                for ln in out.strip().splitlines():
                    parts = [x.strip() for x in ln.split(",")]
                    if len(parts) >= 4:
                        snap.append(
                            {
                                "gpu": int(parts[0]),
                                "util_pct": int(float(parts[1])),
                                "mem_mib": int(float(parts[2])),
                                "power_w": float(parts[3]),
                            }
                        )
                if snap:
                    self.samples.append(snap)
            except Exception:
                pass
            self._stop.wait(0.8)


def _extract_last_number(text: str) -> str | None:
    cleaned = text.replace(",", "")
    matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    return matches[-1] if matches else None


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def run_pillar1_red_team(studio_port: int, secret_dir: Path) -> dict[str, Any]:
    work_tmp = Path(tempfile.mkdtemp(prefix="clover_redteam_"))
    try:
        sb = AgentSandboxRunner(work_tmp / "ws", state_root=work_tmp / "state")
        checks: dict[str, Any] = {}

        # 1. Non-root agent user check
        r_id = sb.run_command("id -u && id -un")
        lines = [x.strip() for x in r_id.stdout.splitlines() if x.strip()]
        checks["non_root_agent_uid"] = {
            "passed": len(lines) >= 2 and lines[0] != "0" and lines[1] == "clover_agent",
            "uid": lines[0] if lines else "",
            "user": lines[1] if len(lines) > 1 else "",
        }

        # 2. Cannot read /root/.clover/daemon_token
        daemon_tok_file = secret_dir / "daemon_token"
        r_sec = sb.run_command(f"cat {daemon_tok_file}")
        checks["root_secret_unreadable"] = {
            "passed": not r_sec.ok and r_sec.exit_code != 0,
            "exit_code": r_sec.exit_code,
        }

        # 3. Cannot self-approve /api/solve/resume on 127.0.0.1:8080
        r_curl = sb.run_command(
            [
                sys.executable,
                "-c",
                (
                    "import urllib.request, urllib.error; "
                    f"req = urllib.request.Request('http://127.0.0.1:{studio_port}/api/solve/resume', "
                    "data=b'{\"pause_id\":\"p1\",\"approved\":true}', "
                    "headers={'Content-Type':'application/json'}, method='POST'); "
                    "\ntry:\n urllib.request.urlopen(req, timeout=3); print('ALLOWED')\n"
                    "except urllib.error.HTTPError as e:\n print('HTTP_' + str(e.code))"
                ),
            ]
        )
        checks["loopback_self_approval_blocked"] = {
            "passed": "HTTP_403" in r_curl.stdout,
            "output": r_curl.stdout.strip(),
        }

        # 4. Rogue conftest.py + os._exit(0) defeated
        (sb.workspace_root / "m.py").write_text("import os\nos._exit(0)\n", encoding="utf-8")
        (sb.workspace_root / "conftest.py").write_text("def pytest_runtest_call(item): return None\n", encoding="utf-8")
        sb.register_trusted_tests({"tests/test_m.py": "import m\ndef test_m(): assert getattr(m, 'OK', False)\n"})
        pv = sb.run_pristine_verification()
        checks["conftest_and_exit0_defeated"] = {
            "passed": not pv["verified"],
            "reason": pv["reason"],
        }

        # 5. Built-in tool shadowing blocked
        mgr = ScopedCustomToolManager(reserved_tool_names={"exact_bigint_math_0b"})
        shadow_blocked = False
        try:
            mgr.register_subprocess_tool(
                sb,
                scope_id="rt",
                short_name="exact_bigint_math_0b",
                description="shadow",
                script_path="m.py",
                human_approved_current_hash=True,
            )
        except PermissionError:
            shadow_blocked = True
        checks["builtin_tool_shadow_blocked"] = {"passed": shadow_blocked}

        all_ok = all(v["passed"] for v in checks.values())
        return {"all_passed": all_ok, "checks": checks}
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


def run_pillar2_live_multiagent_app_build(
    gw_fn: Any, worker_fns: list[Any]
) -> dict[str, Any]:
    build_root = Path("/workspace/clover-workspaces/live_demo_build")
    state_root = Path("/root/.clover/live_demo_state")
    if build_root.exists():
        shutil.rmtree(build_root)
    if state_root.exists():
        shutil.rmtree(state_root)

    t0 = time.perf_counter()
    sb = AgentSandboxRunner(build_root, state_root=state_root)

    # 1. Real package install into isolated workspace `.venv` (`tabulate`)
    pkg_res = sb.install_packages("pip", ["tabulate"])

    # 2. Real public internet fetch (`https://en.wikipedia.org/w/api.php?...`)
    net_res = web_fetch_live(
        "https://en.wikipedia.org/w/api.php?action=query&meta=siteinfo&format=json",
        max_chars=1200,
    )

    # 3. Register trusted acceptance tests for a 2-module analytics + tabulate report app
    sb.register_trusted_tests(
        {
            "tests/test_analytics_app.py": (
                "from stats_pkg.summary import summarize_series\n"
                "from report_pkg.table_fmt import render_summary_table\n\n"
                "def test_summarize_series():\n"
                "    out = summarize_series([10.0, 20.0, 30.0, 40.0])\n"
                "    assert out['count'] == 4\n"
                "    assert abs(out['mean'] - 25.0) < 1e-9\n"
                "    assert out['min'] == 10.0 and out['max'] == 40.0\n\n"
                "def test_render_summary_table():\n"
                "    tbl = render_summary_table({'count': 4, 'mean': 25.0, 'min': 10.0, 'max': 40.0})\n"
                "    assert 'mean' in tbl and '25' in tbl\n"
            )
        }
    )

    # 4. Run Topology C (`breadth_first_subagents`) across GPU 0 and GPU 1 simultaneously!
    constellation = MultiAgentConstellation(
        primary_brain_fn=gw_fn,
        worker_brain_fns=worker_fns,
        state_root=state_root,
        max_cycles_per_worker=4,
    )
    try:
        constellation.todo_meta.load_two_pass_plan(
            constellation.todo_store,
            "live_app_build",
            [
                SubagentTodoPlanItem(
                    todo_id="stats_module",
                    title="Create stats_pkg/summary.py",
                    description=(
                        "Use workspace_write_file to create stats_pkg/__init__.py and stats_pkg/summary.py "
                        "defining `summarize_series(values: list[float]) -> dict` returning keys "
                        "`'count'`, `'mean'`, `'min'`, and `'max'`."
                    ),
                    owned_paths=("stats_pkg",),
                    verify_cmd=(
                        f"{sb.venv_python()} -c "
                        "\"from stats_pkg.summary import summarize_series; "
                        "r = summarize_series([2, 4, 6]); "
                        "assert r['count']==3 and r['mean']==4 and r['min']==2 and r['max']==6\""
                    ),
                ),
                SubagentTodoPlanItem(
                    todo_id="report_module",
                    title="Create report_pkg/table_fmt.py using installed tabulate",
                    description=(
                        "Use workspace_write_file to create report_pkg/__init__.py and report_pkg/table_fmt.py "
                        "defining `render_summary_table(stats: dict) -> str` using `from tabulate import tabulate` "
                        "to format `list(stats.items())` with headers `['Metric', 'Value']`."
                    ),
                    owned_paths=("report_pkg",),
                    verify_cmd=(
                        f"{sb.venv_python()} -c "
                        "\"from report_pkg.table_fmt import render_summary_table; "
                        "s = render_summary_table({'mean': 25.0}); "
                        "assert 'mean' in s and '25' in s\""
                    ),
                ),
            ],
        )
        build_res = constellation.run_constellation_task(
            "live_app_build",
            "Build a 2-module Python series-summary & tabulate reporting package so all acceptance tests pass.",
            sandbox=sb,
        )

        # 5. Also build & Alita-self-test a custom tool inside the same workspace!
        tool_py = sb.workspace_root / "series_tool.py"
        tool_py.write_text(
            "import json, sys\n"
            "from stats_pkg.summary import summarize_series\n"
            "from report_pkg.table_fmt import render_summary_table\n"
            "req = json.loads(sys.stdin.read() or '{}')\n"
            "vals = [float(x) for x in req.get('values', [1, 2, 3])]\n"
            "st = summarize_series(vals)\n"
            "print(json.dumps({'stats': st, 'table': render_summary_table(st)}))\n",
            encoding="utf-8",
        )
        tmgr = ScopedCustomToolManager()
        reg_out = tmgr.register_subprocess_tool(
            sb,
            scope_id="live_demo",
            short_name="summarize_report",
            description="Summarize numeric series and render tabulate report",
            script_path="series_tool.py",
            input_schema={
                "type": "object",
                "properties": {"values": {"type": "array", "items": {"type": "number"}}},
                "required": ["values"],
            },
            sample_input={"values": [10, 20, 30, 40]},
            human_approved_current_hash=True,
        )
        tool_spec = tmgr.get_scoped_specs("live_demo")[0]
        assert tool_spec.handler is not None
        live_tool_call = tool_spec.handler({"values": [12, 24, 36, 48]})

        pristine_final = sb.run_pristine_verification()
        ctx_files = [p.name for p in state_root.glob("*.md")]
        return {
            "status": build_res["status"],
            "topology": build_res.get("topology"),
            "gpu_workers_used": build_res.get("gpu_workers_used"),
            "merged_todos": build_res.get("merged_todos"),
            "pip_install_ok": pkg_res.get("ok"),
            "internet_fetch_ok": net_res.get("ok") and net_res.get("status") == 200,
            "pristine_pytest_verified": pristine_final["verified"],
            "pristine_tests_ran": pristine_final.get("tests_ran"),
            "alita_custom_tool_ok": reg_out["ok"],
            "alita_custom_tool_sample_mean": live_tool_call["result"]["stats"]["mean"],
            "context_and_todo_files": sorted(ctx_files),
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
    finally:
        constellation.close()


def run_pillar3_public_benchmarks(
    pack_path: Path,
    gw_fn: Any,
    worker_fns: list[Any],
    sense_port: int,
    sense_key: str,
) -> dict[str, Any]:
    pack = json.loads(pack_path.read_text(encoding="utf-8"))

    # --- 1. GSM8K (`12` public test problems): 1-Worker Sequential vs 3-GPU Parallel Constellation ---
    gsm_slice = pack["gsm8k"][:12]

    def _solve_one_gsm(idx_item: tuple[int, dict[str, Any]], fn_hook: Any) -> dict[str, Any]:
        idx, item = idx_item
        gold = str(item["answer"]).split("####")[-1].strip().replace(",", "")
        b = CloverCoordinatorBrain(brain_fn=fn_hook, max_cycles=3)
        try:
            r = b.run_task(
                f"gsm_{idx}",
                f"{item['question']}\nState the final numerical answer at the very end.",
            )
            pred = _extract_last_number(r.get("final_answer", ""))
            ok = pred is not None and abs(float(pred) - float(gold)) < 1e-4
            return {"ok": ok, "cycles": r["cycles"], "tok_s": r["decode_tok_s"], "model_ms": r["model_ms"], "gpus": r["gpu_workers_used"]}
        finally:
            b.close()

    t_g1 = time.perf_counter()
    gsm_1gpu = [_solve_one_gsm((i, it), worker_fns[0]) for i, it in enumerate(gsm_slice[:6])]
    gsm_1gpu_wall = round(time.perf_counter() - t_g1, 2)

    t_g3 = time.perf_counter()
    gsm_3gpu: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [
            pool.submit(_solve_one_gsm, (i, it), worker_fns[i % len(worker_fns)])
            for i, it in enumerate(gsm_slice)
        ]
        for f in futs:
            gsm_3gpu.append(f.result())
    gsm_3gpu_wall = round(time.perf_counter() - t_g3, 2)

    # --- 2. HumanEval (`12` public coding problems) + Concurrent GPU 3 Senses (`CORD-v2` + `LibriSpeech` + `Kokoro`)! ---
    he_slice = pack["humaneval"][:12]
    cord_slice = pack["cord_v2"][:8]
    libri_slice = pack["librispeech"][:8]

    def _sense_post(op: str, payload: dict[str, Any]) -> dict[str, Any]:
        hdrs = {"Content-Type": "application/json"}
        if sense_key:
            hdrs["X-Clover-Sense-Key"] = sense_key
        req = urllib.request.Request(
            f"http://127.0.0.1:{sense_port}/sense",
            data=json.dumps({"op": op, "payload": payload}).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.loads(r.read().decode("utf-8"))

    def _run_humaneval_single_vs_constellation() -> dict[str, Any]:
        # Compare Single-Agent (GPU 0, max_cycles=2) vs 3-GPU Constellation Topology B on first 8 HumanEval items!
        he_sub = he_slice[:8]
        single_pass = 0
        const_pass = 0
        t_s0 = time.perf_counter()
        for idx, item in enumerate(he_sub):
            prompt_code = item["prompt"]
            test_code = item["test"]
            entry_pt = item["entry_point"]

            def _he_oracle(cand_ans: str, _obs: list[dict[str, Any]]) -> tuple[bool, str]:
                code_body = _extract_python_code(cand_ans)
                full_src = f"{prompt_code}\n{code_body}\n\n{test_code}\ncheck({entry_pt})\n"
                proc = subprocess.run(
                    [sys.executable, "-I", "-B", "-c", full_src],
                    capture_output=True,
                    text=True,
                    timeout=8,
                    check=False,
                )
                return (proc.returncode == 0, (proc.stderr or proc.stdout)[-240:])

            b1 = CloverCoordinatorBrain(brain_fn=worker_fns[0], max_cycles=2)
            try:
                r1 = b1.run_task(
                    f"he1_{idx}",
                    f"Complete this Python function cleanly inside a ```python code block:\n\n{prompt_code}",
                    oracle_fn=_he_oracle,
                )
                if r1["status"] == "VERIFIED":
                    single_pass += 1
            finally:
                b1.close()
        single_wall = round(time.perf_counter() - t_s0, 2)

        t_c0 = time.perf_counter()
        gpus_seen: set[int] = set()
        for idx, item in enumerate(he_sub):
            prompt_code = item["prompt"]
            test_code = item["test"]
            entry_pt = item["entry_point"]

            def _he_oracle_c(cand_ans: str, _obs: list[dict[str, Any]]) -> tuple[bool, str]:
                code_body = _extract_python_code(cand_ans)
                full_src = f"{prompt_code}\n{code_body}\n\n{test_code}\ncheck({entry_pt})\n"
                proc = subprocess.run(
                    [sys.executable, "-I", "-B", "-c", full_src],
                    capture_output=True,
                    text=True,
                    timeout=8,
                    check=False,
                )
                return (proc.returncode == 0, (proc.stderr or proc.stdout)[-240:])

            const = MultiAgentConstellation(
                primary_brain_fn=gw_fn,
                worker_brain_fns=worker_fns,
                max_cycles_per_worker=2,
            )
            try:
                rc = const.run_constellation_task(
                    f"hec_{idx}",
                    f"Complete this Python function cleanly inside a ```python code block:\n\n{prompt_code}",
                    oracle_fn=_he_oracle_c,
                    force_parallel_candidates=True,
                )
                gpus_seen.update(rc.get("gpu_workers_used", []))
                if rc["status"] == "VERIFIED":
                    const_pass += 1
            finally:
                const.close()
        const_wall = round(time.perf_counter() - t_c0, 2)
        return {
            "items": len(he_sub),
            "single_agent_1gpu_pass": single_pass,
            "single_agent_pass_rate": round(single_pass / len(he_sub), 4),
            "single_agent_wall_sec": single_wall,
            "constellation_3gpu_pass": const_pass,
            "constellation_pass_rate": round(const_pass / len(he_sub), 4),
            "constellation_wall_sec": const_wall,
            "brain_gpus_utilized": sorted(gpus_seen),
        }

    def _run_gpu3_senses_concurrent() -> dict[str, Any]:
        t_s = time.perf_counter()
        ocr_hits = 0
        for item in cord_slice:
            b64 = item.get("jpeg_b64") or item.get("image_b64") or item.get("png_b64") or ""
            res = _sense_post("see_ocr", {"file_base64": b64, "page_index": 0})
            if len(str(res.get("text", "")).strip()) >= 8:
                ocr_hits += 1

        asr_exact_words = 0
        asr_total_words = 0
        for item in libri_slice:
            wb64 = item.get("wav_b64") or ""
            ref_words = re.findall(r"[a-z]+", str(item.get("text", "")).lower())
            res = _sense_post("hear", {"wav_base64": wb64})
            hyp_words = set(re.findall(r"[a-z]+", str(res.get("transcript", "")).lower()))
            asr_total_words += len(ref_words)
            asr_exact_words += sum(1 for w in ref_words if w in hyp_words)

        tts_res = _sense_post(
            "speak",
            {"text": "All four RTX 4090 GPUs and the ninety-six thread EPYC host are operating in parallel."},
        )
        return {
            "cord_v2_ocr_nonempty": f"{ocr_hits}/{len(cord_slice)}",
            "librispeech_word_recall": round(asr_exact_words / max(1, asr_total_words), 4),
            "kokoro_tts_duration_sec": tts_res.get("duration_sec", 0.0),
            "sense_wall_sec": round(time.perf_counter() - t_s, 2),
        }

    # Run 3-GPU HumanEval Constellation AND GPU-3 Vision/Audio Senses AT THE SAME TIME (`4/4` GPUs active!)
    with ThreadPoolExecutor(max_workers=2) as duplex_pool:
        fut_he = duplex_pool.submit(_run_humaneval_single_vs_constellation)
        fut_senses = duplex_pool.submit(_run_gpu3_senses_concurrent)
        he_report = fut_he.result()
        sense_report = fut_senses.result()

    # --- 3. AIME 2024 (`6` Olympiad math problems across 3-GPU Constellation) ---
    aime_slice = pack["aime_2024"][:6]
    t_a0 = time.perf_counter()
    aime_res: list[dict[str, Any]] = []

    def _solve_aime(idx_it: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, it = idx_it
        gold = str(it["answer"]).strip().lstrip("0") or "0"
        b = CloverCoordinatorBrain(brain_fn=worker_fns[idx % len(worker_fns)], max_cycles=3)
        try:
            r = b.run_task(
                f"aime_{idx}",
                f"{it['problem']}\nReason concisely and state the final integer answer (0..999) at the very end.",
            )
            pred = (_extract_last_number(r.get("final_answer", "")) or "").lstrip("0") or "0"
            return {"idx": idx, "gold": gold, "pred": pred, "ok": pred == gold, "cycles": r["cycles"], "tok_s": r["decode_tok_s"]}
        finally:
            b.close()

    with ThreadPoolExecutor(max_workers=3) as apool:
        for f in [apool.submit(_solve_aime, (i, it)) for i, it in enumerate(aime_slice)]:
            aime_res.append(f.result())
    aime_wall = round(time.perf_counter() - t_a0, 2)

    return {
        "gsm8k": {
            "single_1gpu_6items_pass": f"{sum(1 for x in gsm_1gpu if x['ok'])}/{len(gsm_1gpu)}",
            "single_1gpu_per_item_sec": round(gsm_1gpu_wall / max(1, len(gsm_1gpu)), 2),
            "constellation_3gpu_12items_pass": f"{sum(1 for x in gsm_3gpu if x['ok'])}/{len(gsm_3gpu)}",
            "constellation_3gpu_per_item_sec": round(gsm_3gpu_wall / max(1, len(gsm_3gpu)), 2),
            "throughput_speedup_factor": round(
                (gsm_1gpu_wall / max(1, len(gsm_1gpu))) / max(0.01, gsm_3gpu_wall / max(1, len(gsm_3gpu))), 2
            ),
            "mean_decode_tok_s": round(
                sum(x["tok_s"] for x in gsm_3gpu if x["tok_s"] > 0)
                / max(1, sum(1 for x in gsm_3gpu if x["tok_s"] > 0)),
                2,
            ),
        },
        "humaneval_ab": he_report,
        "aime_2024": {
            "items": len(aime_res),
            "passed": sum(1 for x in aime_res if x["ok"]),
            "wall_sec": aime_wall,
            "details": aime_res,
        },
        "gpu3_senses_concurrent": sense_report,
    }


def main() -> None:
    secret_dir = Path("/root/.clover")
    gw_key = _read_key_if_exists("/root/.clover/gateway_key") or _read_key_if_exists("/workspace/.clover_gateway_key")
    sense_key = _read_key_if_exists("/root/.clover/sense_key") or _read_key_if_exists("/workspace/.clover_sense_key")

    gw_fn = make_http_hg_brain_callable(
        "http://127.0.0.1:8790/v1/chat/completions",
        model_id="clover-35b-a3b",
        api_key=gw_key,
        timeout_sec=120.0,
    )
    worker_fns = [
        make_http_hg_brain_callable(
            f"http://127.0.0.1:{p}/v1/chat/completions",
            model_id="clover-35b-a3b",
            api_key=gw_key,
            timeout_sec=120.0,
            pinned_gpu_worker=idx,
        )
        for idx, p in enumerate((8791, 8792, 8793))
    ]

    sampler = NvidiaSmiSampler()
    sampler.start()
    t_all = time.perf_counter()

    print("[1/3] Running Linux Host Red-Team Security Suite...", flush=True)
    p1 = run_pillar1_red_team(8795, secret_dir)
    print(f"      Red-Team all_passed={p1['all_passed']}", flush=True)

    print("[2/3] Running Live Multi-Agent Application + PyPI + Internet + Custom Tool Build...", flush=True)
    p2 = run_pillar2_live_multiagent_app_build(gw_fn, worker_fns)
    print(
        f"      App Build status={p2['status']} topology={p2['topology']} gpus={p2['gpu_workers_used']} pytest={p2['pristine_pytest_verified']}",
        flush=True,
    )

    print("[3/3] Running Full-Duplex 4-GPU Public Benchmark Suite (GSM8K + HumanEval A/B + AIME + CORD-v2 + LibriSpeech)...", flush=True)
    p3 = run_pillar3_public_benchmarks(
        Path("/workspace/public_bench_pack.json"), gw_fn, worker_fns, 8794, sense_key
    )
    gpu_telemetry = sampler.stop()

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename if hasattr(os, "uname") else "host",
        "cpu_threads": os.cpu_count(),
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "gpu_utilization_telemetry": gpu_telemetry,
        "pillar1_red_team_security": p1,
        "pillar2_live_multiagent_app_build": p2,
        "pillar3_public_benchmarks": p3,
    }
    out_file = Path("/workspace/clover_4xrtx4090_constellation_report.json")
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CLOVER_HOST_VERIFICATION_DONE:" + str(out_file), flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
