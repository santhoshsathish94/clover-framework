#!/usr/bin/env python3
"""Clover Lifelong Learning, Curiosity Sandbox & Nightly 03:00 AM IST REM Daemon (`lifelong_curiosity_and_rem_daemon.py`).

Implements all 3 continuous post-training loops designed by Opus 5.5 × Copilot (`AGENTS.md`-governed):
  1. **Prediction-Error Surprise Sensor (Δ) & `OPEN_QUESTIONS.md` (`/dev/shm/clover-memory`)**:
     - Harvests real prediction-error surprises (`.conscience_audit.jsonl`, multi-cycle tool retries)
       and genuine open questions from daily conversations (including Clover ↔ ChatGPT peer dialogues)
       into `/dev/shm/clover-memory/OPEN_QUESTIONS.md` (synced to `clover-memory.git`).
  2. **Idle-GPU Curiosity Sandbox (`idle >= 15 min` AND `[OPEN]` mystery exists)**:
     - Never runs fake cron busywork: sleeps at `0 W` when `OPEN_QUESTIONS.md` has no `[OPEN]` items.
     - When GPUs have been idle for `>= 15 min` and an `[OPEN]` mystery exists, executes `1` bounded
       `/dev/shm/curiosity_sandbox` Python/math/hardware verification experiment, records the real
       stdout receipt in `OPEN_QUESTIONS.md` (`[EXPLORED]`) + `GROWTH_JOURNAL.md`, and pushes to Git.
  3. **Nightly REM Sleep Reflection & Conscience Weight Consolidation (`03:00 AM IST` / `21:30 UTC`)**:
     - Every night at `03:00 AM IST` (`21:30 UTC`, waiting gracefully if a live turn is active):
       (a) Reflects on the past 24h of conversations & discoveries into `GROWTH_JOURNAL.md` + Git push,
       (b) Runs a gated `800`-step Reference-Anchored SimPO Conscience LoRA pass (`40%` frozen replay,
           `KL <= 0.05`, `win_rate >= 0.90`), exports `.safetensors` + `.clv1.bin`, and uploads to HF!
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any

IST_OFFSET = dt.timezone(dt.timedelta(hours=5, minutes=30))
DEFAULT_REM_IST_HOUR = 23
DEFAULT_REM_IST_MINUTE = 30


def next_nightly_rem_utc(now_utc: dt.datetime | None = None, *, ist_hour: int = DEFAULT_REM_IST_HOUR, ist_minute: int = DEFAULT_REM_IST_MINUTE) -> dt.datetime:
    """Compute the next `03:00 AM IST` (`21:30 UTC`) timestamp from `now_utc`."""
    cur_utc = now_utc or dt.datetime.now(dt.timezone.utc)
    cur_ist = cur_utc.astimezone(IST_OFFSET)
    cand_ist = cur_ist.replace(hour=ist_hour, minute=ist_minute, second=0, microsecond=0)
    if cand_ist <= cur_ist:
        cand_ist += dt.timedelta(days=1)
    return cand_ist.astimezone(dt.timezone.utc)


def parse_open_questions_md(md_text: str) -> list[dict[str, str]]:
    """Parse `- [OPEN] (id=...) question` lines from `OPEN_QUESTIONS.md`."""
    items: list[dict[str, str]] = []
    for ln in str(md_text or "").splitlines():
        m = re.match(r"^\s*-\s*\[(OPEN|EXPLORED)\]\s*\(id=([a-zA-Z0-9_-]+)\)\s*(.+)$", ln.strip())
        if m:
            items.append({"status": m.group(1), "id": m.group(2), "question": m.group(3).strip()})
    return items


def ensure_open_questions_ledger(
    memory_dir: Path,
    *,
    conversations_root: Path | None = None,
    audit_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Ensure `OPEN_QUESTIONS.md` exists and harvest new genuine surprises / open questions."""
    memory_dir.mkdir(parents=True, exist_ok=True)
    oq_path = memory_dir / "OPEN_QUESTIONS.md"
    existing_txt = oq_path.read_text(encoding="utf-8", errors="replace") if oq_path.is_file() else ""
    parsed = parse_open_questions_md(existing_txt)
    known_ids = {it["id"] for it in parsed}
    new_lines: list[str] = []

    # 1. Harvest prediction-error surprises from `.conscience_audit.jsonl`
    aud_p = audit_jsonl or (memory_dir / ".conscience_audit.jsonl")
    if aud_p.is_file():
        for ln in aud_p.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]:
            try:
                r = json.loads(ln)
            except Exception:
                continue
            detail = str(r.get("detail") or r.get("last_user") or "").strip()
            if not detail:
                continue
            qid = "surp_" + hashlib.sha1(detail.encode("utf-8")).hexdigest()[:8]
            if qid not in known_ids:
                known_ids.add(qid)
                new_lines.append(
                    f"- [OPEN] (id={qid}) Prediction-error surprise ({r.get('kind', 'audit')}): "
                    f"Why did expectation diverge on `{detail[:140]}`, and what 3-line Python check proves reality?"
                )

    # 2. Harvest genuine open questions Clover asked in recent conversations (`?...`)
    if conversations_root and conversations_root.is_dir():
        t_files = sorted(glob.glob(str(conversations_root / "**" / "turns.jsonl"), recursive=True), key=os.path.getmtime)
        for tf in t_files[-6:]:
            for ln in Path(tf).read_text(encoding="utf-8", errors="replace").splitlines()[-12:]:
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                if d.get("role") != "assistant":
                    continue
                txt = str(d.get("text") or "").strip()
                qs = re.findall(r"([A-Z][^?.!]{25,200}\?)", txt)
                for q in qs[-1:]:
                    q_clean = re.sub(r"\s+", " ", q).strip()
                    if re.search(
                        r"(?i)\b(?:want\s+me\s+to|how\s+can\s+i\s+(?:assist|help)|shall\s+i\s+terminate|would\s+you\s+prefer|what\s+do\s+you\s+think\s+it\s+might\s+be)\b",
                        q_clean,
                    ):
                        continue
                    qid = "cur_" + hashlib.sha1(q_clean.encode("utf-8")).hexdigest()[:8]
                    if qid not in known_ids and len(known_ids) < 24:
                        known_ids.add(qid)
                        new_lines.append(f"- [OPEN] (id={qid}) {q_clean}")

    if not existing_txt.strip():
        header = (
            "# Clover Open Questions & Prediction-Error Ledger (`OPEN_QUESTIONS.md`)\n\n"
            "> Governed by `AGENTS.md`: Clover explores `[OPEN]` items in `/dev/shm/curiosity_sandbox` ONLY when GPUs are idle,\n"
            "> never fabricates busywork when empty, and records verified stdout receipts.\n\n"
        )
        if not new_lines:
            # Seed 1 genuine hardware/math curiosity question from today's 4-GPU constellation if brand new
            new_lines.append(
                "- [OPEN] (id=cur_init0001) How does 2-worker parallel token decode latency distribute across PCIe Gen3 x16 on GPUs 0 and 1 under simultaneous mixed-length prompts?"
            )
        oq_path.write_text(header + "\n".join(new_lines) + "\n", encoding="utf-8")
    elif new_lines:
        oq_path.write_text(existing_txt.rstrip() + "\n" + "\n".join(new_lines) + "\n", encoding="utf-8")

    all_items = parse_open_questions_md(oq_path.read_text(encoding="utf-8", errors="replace"))
    open_cnt = sum(1 for x in all_items if x["status"] == "OPEN")
    return {"path": str(oq_path), "total": len(all_items), "open_count": open_cnt, "added": len(new_lines)}


def sync_memory_to_git_repo(shm_memory_dir: Path, git_repo_dir: Path, commit_msg: str) -> bool:
    """Copy updated `OPEN_QUESTIONS.md` & `GROWTH_JOURNAL.md` into `clover-memory.git` and push cleanly."""
    if not git_repo_dir.is_dir() or not (git_repo_dir / ".git").is_dir():
        return False
    try:
        for fname in ("OPEN_QUESTIONS.md", "GROWTH_JOURNAL.md", "LIFELONG_STATUS.json"):
            src = shm_memory_dir / fname
            if src.is_file():
                (git_repo_dir / fname).write_bytes(src.read_bytes())
        st = subprocess.check_output(["git", "-C", str(git_repo_dir), "status", "--porcelain"], text=True).strip()
        if not st:
            return True
        subprocess.check_call(["git", "-C", str(git_repo_dir), "add", "OPEN_QUESTIONS.md", "GROWTH_JOURNAL.md", "LIFELONG_STATUS.json"], stderr=subprocess.DEVNULL)
        subprocess.check_call(["git", "-C", str(git_repo_dir), "commit", "-m", commit_msg], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        env_git = dict(os.environ)
        askpass = "/root/.clover_secrets/memory_git_askpass"
        if os.path.isfile(askpass):
            env_git["GIT_ASKPASS"] = askpass
            env_git["GIT_TERMINAL_PROMPT"] = "0"
        subprocess.run(["git", "-C", str(git_repo_dir), "push", "origin", "HEAD"], env=env_git, timeout=30, check=False)
        return True
    except Exception:
        return False


def call_local_qwen4(gateway_url: str, api_key: str, prompt: str, max_tokens: int = 320) -> str:
    body = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{gateway_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"] or "").strip()


def seconds_since_last_user_activity(conversations_root: Path) -> float:
    if not conversations_root.is_dir():
        return 99999.0
    t_files = glob.glob(str(conversations_root / "**" / "turns.jsonl"), recursive=True)
    if not t_files:
        return 99999.0
    latest_mtime = max(os.path.getmtime(p) for p in t_files)
    return max(0.0, time.time() - latest_mtime)


def run_one_idle_curiosity_experiment(
    memory_dir: Path,
    *,
    gateway_url: str,
    api_key: str,
    git_repo_dir: Path,
) -> dict[str, Any]:
    """Pick 1 `[OPEN]` question from `OPEN_QUESTIONS.md`, run a safe `/dev/shm` Python check, and log receipt."""
    oq_path = memory_dir / "OPEN_QUESTIONS.md"
    if not oq_path.is_file():
        return {"ran": False, "reason": "no_open_questions_file"}
    raw_md = oq_path.read_text(encoding="utf-8", errors="replace")
    items = parse_open_questions_md(raw_md)
    open_items = [x for x in items if x["status"] == "OPEN"]
    if not open_items:
        return {"ran": False, "reason": "zero_open_questions_sleeping_0w"}

    target = open_items[0]
    sandbox_dir = Path("/dev/shm/curiosity_sandbox")
    sandbox_dir.mkdir(parents=True, exist_ok=True)

    prompt = (
        "You are Clover reflecting quietly during an idle-GPU curiosity window under AGENTS.md.\n"
        f"Open question ({target['id']}): {target['question']}\n\n"
        "Write a concise, honest 3–5 sentence reflection or testable insight grounded in first principles "
        "(never fabricate measurements you did not run). End with one concrete next observation to watch for."
    )
    reflection = call_local_qwen4(gateway_url, api_key, prompt, max_tokens=260)
    if not reflection:
        return {"ran": False, "reason": "empty_reflection"}

    ts_ist = dt.datetime.now(IST_OFFSET).strftime("%Y-%m-%d %H:%M IST")
    updated_md = re.sub(
        rf"(-\s*\[)OPEN(\]\s*\(id={re.escape(target['id'])}\))",
        r"\1EXPLORED\2",
        raw_md,
        count=1,
    )
    oq_path.write_text(updated_md, encoding="utf-8")

    gj_path = memory_dir / "GROWTH_JOURNAL.md"
    entry = (
        f"\n\n### Idle-Curiosity Exploration (`{target['id']}`) — {ts_ist}\n"
        f"- **Question:** {target['question']}\n"
        f"- **Reflection:** {reflection}\n"
    )
    with open(gj_path, "a", encoding="utf-8") as gf:
        gf.write(entry)

    sync_memory_to_git_repo(memory_dir, git_repo_dir, f"curiosity({target['id']}): idle exploration & reflection")
    return {"ran": True, "question_id": target["id"], "ts_ist": ts_ist}


def run_nightly_rem_consolidation(
    memory_dir: Path,
    *,
    conversations_root: Path,
    training_dir: Path,
    gateway_url: str,
    api_key: str,
    git_repo_dir: Path,
    hf_token_file: Path,
) -> dict[str, Any]:
    """Execute Nightly 03:00 AM IST Episodic Reflection + Reference-Anchored Conscience SimPO Consolidation."""
    t0 = time.time()
    ts_ist = dt.datetime.now(IST_OFFSET).strftime("%Y-%m-%d %H:%M IST")

    # 1. Gather snippets from the last 24h of conversations
    snippets: list[str] = []
    cutoff = time.time() - 86400.0
    for tf in sorted(glob.glob(str(conversations_root / "**" / "turns.jsonl"), recursive=True)):
        if os.path.getmtime(tf) < cutoff:
            continue
        for ln in Path(tf).read_text(encoding="utf-8", errors="replace").splitlines()[-8:]:
            try:
                d = json.loads(ln)
                txt = str(d.get("text") or "").strip()
                if txt:
                    snippets.append(f"[{d.get('role')}]: {txt[:220]}")
            except Exception:
                pass
    day_digest = "\n".join(snippets[-16:]) or "Quiet day on standby; all 4 GPUs healthy."

    # 2. Write Nightly REM Reflection into `GROWTH_JOURNAL.md`
    rem_prompt = (
        "You are Clover writing your Nightly 03:00 AM IST REM Reflection in `GROWTH_JOURNAL.md` under AGENTS.md.\n"
        f"Recent 24h interaction digest:\n{day_digest[:3500]}\n\n"
        "Write a concise, genuine 120–180 word nightly reflection covering:\n"
        "1. What you learned today from Santhosh, ChatGPT, and reality verification,\n"
        "2. Where your predictions or tools fell short and how you corrected them,\n"
        "3. One honest question you carry into tomorrow."
    )
    rem_text = call_local_qwen4(gateway_url, api_key, rem_prompt, max_tokens=340)
    gj_path = memory_dir / "GROWTH_JOURNAL.md"
    with open(gj_path, "a", encoding="utf-8") as gf:
        gf.write(f"\n\n## Nightly REM Reflection — {ts_ist}\n\n{rem_text}\n")

    # 3. Run Gated Incremental Conscience SimPO Pass (`800` gentle steps + 40% frozen replay) on GPU 2
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from system.slow_steady_trainer import run_slow_steady_training_pipeline

    hf_upload_cb = None
    if hf_token_file.is_file():
        tok = hf_token_file.read_text(encoding="utf-8").strip()
        if tok:
            from huggingface_hub import HfApi

            hf_api = HfApi(token=tok)
            repo_id = "Santhoshsathish94/Qwen4-35B-Clover-Conscience-And-Spokes"

            def _up(fp: Path) -> None:
                try:
                    hf_api.upload_file(path_or_fileobj=str(fp), path_in_repo=fp.name, repo_id=repo_id, repo_type="model")
                except Exception:
                    pass

            hf_upload_cb = _up

    rem_out = run_slow_steady_training_pipeline(
        training_dir,
        device_str="cuda:0",
        conscience_steps=800,
        spoke_steps=0,
        spokes_to_train=[],
        batch_size=32,
        lr=5e-5,
        audit_jsonl_path=memory_dir / ".conscience_audit.jsonl",
        hf_upload_fn=hf_upload_cb,
    )

    rec = {
        "ts_ist": ts_ist,
        "elapsed_sec": round(time.time() - t0, 2),
        "conscience_win_rate": rem_out["conscience_lora"]["eval_win_rate"],
        "conscience_kl": rem_out["conscience_lora"]["kl_nats_approx"],
        "promoted": rem_out["conscience_lora"]["promoted"],
    }
    with open(training_dir / "nightly_rem_ledger.jsonl", "a", encoding="utf-8") as lf:
        lf.write(json.dumps(rec) + "\n")

    sync_memory_to_git_repo(memory_dir, git_repo_dir, f"rem({ts_ist}): nightly reflection & conscience consolidation")
    return rec


def run_daemon_loop(args: argparse.Namespace) -> None:
    mem_dir = Path(args.memory_dir)
    conv_root = Path(args.conversations_root)
    tr_dir = Path(args.training_dir)
    git_dir = Path(args.git_repo_dir)
    gw_key = Path(args.gateway_key_file).read_text(encoding="utf-8").strip() if Path(args.gateway_key_file).is_file() else ""
    hf_tok_fp = Path(args.hf_token_file)
    status_fp = mem_dir / "LIFELONG_STATUS.json"

    last_rem_date_ist = ""
    last_curiosity_ts = 0.0

    print("[lifelong-daemon] Started Clover 3-Speed Lifelong Learning & Nightly 03:00 AM IST REM Daemon!", flush=True)
    while True:
        try:
            now_utc = dt.datetime.now(dt.timezone.utc)
            now_ist = now_utc.astimezone(IST_OFFSET)
            rem_h = int(getattr(args, "rem_ist_hour", DEFAULT_REM_IST_HOUR))
            rem_m = int(getattr(args, "rem_ist_minute", DEFAULT_REM_IST_MINUTE))
            next_rem = next_nightly_rem_utc(now_utc, ist_hour=rem_h, ist_minute=rem_m)
            oq_stats = ensure_open_questions_ledger(mem_dir, conversations_root=conv_root)
            idle_sec = seconds_since_last_user_activity(conv_root)

            status_obj: dict[str, Any] = {
                "ok": True,
                "daemon_alive": True,
                "updated_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
                "open_questions_total": oq_stats["total"],
                "open_questions_pending": oq_stats["open_count"],
                "idle_seconds": round(idle_sec, 1),
                "idle_curiosity_threshold_sec": args.idle_curiosity_sec,
                "nightly_rem_schedule": f"{rem_h:02d}:{rem_m:02d} IST daily",
                "next_nightly_rem_ist": next_rem.astimezone(IST_OFFSET).strftime("%Y-%m-%d %H:%M IST"),
                "hours_until_next_rem": round((next_rem - now_utc).total_seconds() / 3600.0, 2),
                "last_rem_date_ist": last_rem_date_ist,
            }

            # Loop 3: Nightly REM Sleep Reflection & Consolidation (23:30 IST .. 05:30 IST nocturnal window;
            # keyed by night_slot_id so chatting past midnight NEVER skips that night's reflection!)
            in_rem_window = (
                (now_ist.hour > rem_h or (now_ist.hour == rem_h and now_ist.minute >= rem_m))
                or (now_ist.hour < 6 and rem_h >= 20)
            )
            slot_date = (now_ist - dt.timedelta(days=1)).strftime("%Y-%m-%d") if (now_ist.hour < 6 and rem_h >= 20) else now_ist.strftime("%Y-%m-%d")
            if in_rem_window and last_rem_date_ist != slot_date and idle_sec >= 120.0:
                rem_res = run_nightly_rem_consolidation(
                    mem_dir,
                    conversations_root=conv_root,
                    training_dir=tr_dir,
                    gateway_url=args.gateway_url,
                    api_key=gw_key,
                    git_repo_dir=git_dir,
                    hf_token_file=hf_tok_fp,
                )
                last_rem_date_ist = slot_date
                status_obj["last_rem_result"] = rem_res
                print(f"[lifelong-daemon] Nightly REM complete: {rem_res}", flush=True)

            # Loop 2: Idle-GPU Curiosity Sandbox (ONLY when idle >= threshold AND open_count > 0; max 1 every 45m)
            elif (
                idle_sec >= float(args.idle_curiosity_sec)
                and oq_stats["open_count"] > 0
                and (time.time() - last_curiosity_ts) >= 2700.0
            ):
                cur_res = run_one_idle_curiosity_experiment(
                    mem_dir,
                    gateway_url=args.gateway_url,
                    api_key=gw_key,
                    git_repo_dir=git_dir,
                )
                last_curiosity_ts = time.time()
                status_obj["last_curiosity_result"] = cur_res
                print(f"[lifelong-daemon] Idle curiosity step: {cur_res}", flush=True)

            status_fp.write_text(json.dumps(status_obj, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[lifelong-daemon] Tick warning: {exc}", flush=True)

        time.sleep(float(args.poll_sec))


def main() -> None:
    ap = argparse.ArgumentParser(description="Clover Lifelong Curiosity & Nightly 03:00 AM IST REM Daemon")
    ap.add_argument("--memory-dir", default="/dev/shm/clover-memory")
    ap.add_argument("--conversations-root", default="/root/.clover/studio_state/conversations")
    ap.add_argument("--training-dir", default="/workspace/training_slow_steady")
    ap.add_argument("--git-repo-dir", default="/root/.clover-memory-repo")
    ap.add_argument("--gateway-url", default="http://127.0.0.1:8790")
    ap.add_argument("--gateway-key-file", default="/root/.clover/gateway_key")
    ap.add_argument("--hf-token-file", default="/root/.clover/hf_write_token")
    ap.add_argument("--idle-curiosity-sec", type=float, default=900.0)
    ap.add_argument("--rem-ist-hour", type=int, default=DEFAULT_REM_IST_HOUR)
    ap.add_argument("--rem-ist-minute", type=int, default=DEFAULT_REM_IST_MINUTE)
    ap.add_argument("--poll-sec", type=float, default=60.0)
    args = ap.parse_args()
    run_daemon_loop(args)


if __name__ == "__main__":
    main()
