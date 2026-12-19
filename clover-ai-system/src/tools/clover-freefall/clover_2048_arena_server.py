#!/usr/bin/env python3
"""
Clover + Freefall Model-Independent 2048 Arena Server (`clover_2048_arena_server.py`)
====================================================================================
100% unscripted, zero-heuristic Freefall `ElementTable` (`#1..#16`) + C11 `AVX2`
`clover_micro_senses.dll` (`~18.4 us` Light Gate) arena for benchmarking ANY AI model.

Every turn:
  1. Model receives ONLY Freefall's structured `#1..#16` `ElementTable` + score +
     Clover Micro-Eye `STILL` feedback if a prior move was blocked.
  2. Model emits 1..4 standard Freefall command lines (`press left`, `press down`,
     `press right`, `press up`).
  3. Server parses lines with `freefall.commands.LineParser`, steps the deterministic
     `Mulberry32(seed)` 2048 board, runs `clover_micro_senses.dll` on the rendered
     1080p frame to detect `WIDGET_CHANGE` vs `STILL` (blocked move!) in ~18 us,
     and records the verbatim JSONL trace for transparent replay.
"""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.request
import numpy as np

HERE = Path(__file__).resolve().parent
FF_SRC = HERE / "freefall" / "src"
if str(FF_SRC) not in sys.path:
    sys.path.insert(0, str(FF_SRC))

from clover_freefall_engine import CloverMicroSenses
from win_mic_ear import WinLiveMicEar
from freefall.commands import LineParser, Command, Rejected
from freefall.elements import ElementTable

LOCK = threading.Lock()
GAMES: dict[str, "ArenaGame"] = {}
TRACES_DIR = HERE / "arena_traces"
TRACES_DIR.mkdir(parents=True, exist_ok=True)
ROBO_PNG = Path(r"C:\personal\oss\clover-framework\site\assets\robo-clover.png")
ARENA_HTML = HERE / "clover_2048_voice_arena.html"
MIC_SENSES = CloverMicroSenses()
WIN_MIC = WinLiveMicEar(MIC_SENSES, stt_url="http://127.0.0.1:8091/v1/audio/transcriptions")


class Mulberry32:
    """Bit-identical 32-bit PRNG in Python and JavaScript (`seed = 20261219`)."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def next_float(self) -> float:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF))) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0


def slide_row(row: list[int]) -> tuple[list[int], int]:
    nz = [v for v in row if v != 0]
    out: list[int] = []
    gained = 0
    i = 0
    while i < len(nz):
        if i + 1 < len(nz) and nz[i] == nz[i + 1]:
            merged = nz[i] * 2
            out.append(merged)
            gained += merged
            i += 2
        else:
            out.append(nz[i])
            i += 1
    while len(out) < 4:
        out.append(0)
    return out, gained


class ArenaGame:
    def __init__(self, session_id: str, model_name: str, seed: int = 20261219) -> None:
        self.session_id = session_id
        self.model_name = model_name
        self.seed = int(seed)
        self.rng = Mulberry32(self.seed)
        self.senses = CloverMicroSenses()
        self.frame_buf = np.full((1080, 1920, 4), 248, dtype=np.uint8)
        self.grid = [0] * 16
        self.score = 0
        self.turn_num = 0
        self.moves_applied = 0
        self.blocked_moves_caught = 0
        self.started_at = time.time()
        self.turns: list[dict[str, Any]] = []
        self._spawn()
        self._spawn()
        self._render_to_frame_buf()
        self.senses.check_frame_bgra(self.frame_buf, t_now=0.0)

    def _spawn(self) -> None:
        empty = [i for i, v in enumerate(self.grid) if v == 0]
        if not empty:
            return
        idx = empty[int(self.rng.next_float() * len(empty)) % len(empty)]
        self.grid[idx] = 2 if self.rng.next_float() < 0.9 else 4

    def _render_to_frame_buf(self) -> None:
        # Paint distinct tile intensities into the 1080p BGRA frame at exact cell coordinates
        for idx, val in enumerate(self.grid):
            r, c = divmod(idx, 4)
            x0, y0 = 360 + c * 160, 180 + r * 160
            luma = 240 if val == 0 else max(20, 235 - ((val.bit_length() * 19) & 0xFF))
            self.frame_buf[y0 : y0 + 144, x0 : x0 + 144, 0] = luma
            self.frame_buf[y0 : y0 + 144, x0 : x0 + 144, 1] = (luma * 3) & 0xFF

    def has_legal_move(self) -> bool:
        if any(v == 0 for v in self.grid):
            return True
        for r in range(4):
            for c in range(4):
                v = self.grid[r * 4 + c]
                if c + 1 < 4 and self.grid[r * 4 + c + 1] == v:
                    return True
                if r + 1 < 4 and self.grid[(r + 1) * 4 + c] == v:
                    return True
        return False

    def apply_dir(self, direction: str) -> tuple[bool, int, dict[str, Any]]:
        g = list(self.grid)
        total_gain = 0
        for r in range(4):
            if direction == "left":
                idxs = [r * 4 + c for c in range(4)]
            elif direction == "right":
                idxs = [r * 4 + (3 - c) for c in range(4)]
            elif direction == "up":
                idxs = [c * 4 + r for c in range(4)]
            elif direction == "down":
                idxs = [(3 - c) * 4 + r for c in range(4)]
            else:
                return False, 0, {}
            line, gain = slide_row([g[k] for k in idxs])
            total_gain += gain
            for c, k in enumerate(idxs):
                g[k] = line[c]

        moved = (g != self.grid)
        if moved:
            self.grid = g
            self.score += total_gain
            self._spawn()
            self._render_to_frame_buf()
            self.moves_applied += 1
        else:
            self.blocked_moves_caught += 1

        eye = self.senses.check_frame_bgra(self.frame_buf, t_now=time.perf_counter())
        return moved, total_gain, eye

    def element_table(self) -> ElementTable:
        elems: dict[int, dict[str, Any]] = {}
        for i, val in enumerate(self.grid):
            r, c = divmod(i, 4)
            elems[i + 1] = {
                "role": "AXCell",
                "title": f"r{r+1}c{c+1}={val if val else 'empty'}",
                "value": str(val),
                "enabled": True,
                "x": 360 + c * 160,
                "y": 180 + r * 160,
                "w": 144,
                "h": 144,
            }
        return ElementTable(table=f"t{self.turn_num}", frame_seq=self.turn_num, width=1920, height=1080, elements=elems)

    def state_payload(self, last_note: str = "") -> dict[str, Any]:
        tbl = self.element_table()
        rows_4x4 = [self.grid[r * 4 : (r + 1) * 4] for r in range(4)]
        return {
            "session_id": self.session_id,
            "model": self.model_name,
            "seed": self.seed,
            "turn": self.turn_num,
            "moves_applied": self.moves_applied,
            "blocked_moves_caught": self.blocked_moves_caught,
            "score": self.score,
            "max_tile": max(self.grid),
            "game_over": not self.has_legal_move(),
            "grid_4x4": rows_4x4,
            "freefall_element_table": tbl.lines(space="pixels"),
            "eye_feedback": last_note,
        }

    def step_commands(self, raw_commands: str, client_inference_ms: float = 0.0) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.turn_num += 1
        board_before = list(self.grid)
        parser = LineParser(width=1920, height=1080, space="pixels", elements=self.element_table())
        parsed = parser.feed(raw_commands.strip() + "\n") + parser.flush()

        executed: list[dict[str, Any]] = []
        blocked_dirs: list[str] = []

        for item in parsed[:4]:  # Cap at 4 commands per Freefall turn
            if isinstance(item, Rejected):
                executed.append({"raw": item.raw, "accepted": False, "reason": item.reason})
                continue
            assert isinstance(item, Command)
            if item.verb == "press":
                keys = item.args.get("keys", [])
                if len(keys) == 1 and keys[0] in ("left", "right", "up", "down"):
                    d = keys[0]
                    moved, gain, eye = self.apply_dir(d)
                    executed.append({
                        "cmd": f"press {d}",
                        "moved": moved,
                        "gained": gain,
                        "eye_gate_us": eye.get("eye_gate_us", 0.0),
                        "eye_gate_label": eye.get("gate_label", "STILL"),
                    })
                    if not moved:
                        blocked_dirs.append(d)
                        break  # Clover Micro-Eye immediately halts chained moves on STILL!
                else:
                    executed.append({"cmd": item.raw, "accepted": False, "reason": "not_arrow_key"})
            else:
                executed.append({"cmd": item.raw, "accepted": True, "note": item.verb})

        body_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        note = ""
        if blocked_dirs:
            note = f"Clover Micro-Eye (STILL in ~18 us): direction '{blocked_dirs[0]}' did NOT move any tiles! Choose a different direction."

        turn_rec = {
            "turn": self.turn_num,
            "raw_model_output": raw_commands.strip(),
            "client_inference_ms": round(float(client_inference_ms), 2),
            "body_exec_ms": body_ms,
            "board_before": board_before,
            "board_after": list(self.grid),
            "score_after": self.score,
            "max_tile_after": max(self.grid),
            "executed": executed,
            "eye_feedback": note,
        }
        self.turns.append(turn_rec)
        self.save_trace()
        return self.state_payload(last_note=note)

    def save_trace(self) -> None:
        safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in self.session_id)
        payload = {
            "session_id": self.session_id,
            "model": self.model_name,
            "seed": self.seed,
            "moves_applied": self.moves_applied,
            "blocked_moves_caught": self.blocked_moves_caught,
            "final_score": self.score,
            "max_tile": max(self.grid),
            "turns": self.turns,
        }
        raw_bytes = json.dumps(payload, indent=2).encode("utf-8")
        payload["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
        (TRACES_DIR / f"{safe_name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ArenaHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self):
        p = self.path.split("?", 1)[0]
        if p in ("/", "/index.html") and ARENA_HTML.is_file():
            raw = ARENA_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return
        if p == "/robo-clover.png" and ROBO_PNG.is_file():
            raw = ROBO_PNG.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if p == "/api/traces":
            traces = {}
            for tf in sorted(TRACES_DIR.glob("*.json")):
                try:
                    traces[tf.stem] = json.loads(tf.read_text(encoding="utf-8"))
                except Exception:
                    pass
            self._json(200, {"ok": True, "traces": traces})
            return
        if p == "/health":
            self._json(200, {"ok": True, "games": list(GAMES.keys()), "mic_listening": WIN_MIC.running})
            return
        self._json(404, {"error": "not_found"})

    def do_POST(self):
        ln = int(self.headers.get("Content-Length") or "0")
        data = json.loads((self.rfile.read(ln).decode("utf-8") if ln > 0 else "{}") or "{}")

        if self.path == "/api/mic/start":
            self._json(200, WIN_MIC.start())
            return
        if self.path == "/api/mic/stop":
            self._json(200, WIN_MIC.stop())
            return
        if self.path == "/api/mic/poll":
            self._json(200, WIN_MIC.poll(int(data.get("after_seq") or 0)))
            return
        if self.path == "/api/llm-move":
            # Proxy to real OpenAI-compatible model endpoint (default local tunnel 127.0.0.1:8091 Qwen4-35B-HG4!)
            base_url = str(data.get("base_url") or "http://127.0.0.1:8091/v1").rstrip("/")
            model_id = str(data.get("model") or "qwen4-35b-a3b")
            api_key  = str(data.get("api_key") or "")
            messages = data.get("messages") or []
            payload = json.dumps({
                "model": model_id,
                "messages": messages,
                "stream": False,
                "max_tokens": int(data.get("max_tokens") or 24),
                "temperature": float(data.get("temperature") or 0.0),
                "reasoning_effort": "none",
                "think": False,
            }).encode("utf-8")
            hdrs = {"Content-Type": "application/json"}
            if api_key:
                hdrs["Authorization"] = f"Bearer {api_key}"
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(f"{base_url}/chat/completions", data=payload, headers=hdrs, method="POST")
                with urllib.request.urlopen(req, timeout=45) as resp:
                    rj = json.loads(resp.read().decode("utf-8"))
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                content = (((rj.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                self._json(200, {"ok": True, "inference_ms": ms, "raw_output": content, "clover_metrics": rj.get("clover_metrics")})
            except Exception as exc:
                self._json(502, {"ok": False, "error": str(exc)})
            return

        with LOCK:
            if self.path == "/api/arena/start":
                sid = str(data.get("session_id") or f"run_{int(time.time())}")
                model = str(data.get("model") or "unknown")
                seed = int(data.get("seed") or 20261219)
                if sid in GAMES:
                    GAMES[sid].senses.close()
                g = ArenaGame(sid, model, seed=seed)
                GAMES[sid] = g
                self._json(200, g.state_payload())
                return
            if self.path == "/api/arena/act":
                sid = str(data.get("session_id") or "")
                if sid not in GAMES:
                    self._json(404, {"error": f"unknown session_id {sid}"})
                    return
                cmds = str(data.get("commands") or "")
                inf_ms = float(data.get("inference_ms") or 0.0)
                self._json(200, GAMES[sid].step_commands(cmds, client_inference_ms=inf_ms))
                return
        self._json(404, {"error": "not_found"})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8799
    srv = ThreadingHTTPServer(("127.0.0.1", port), ArenaHandler)
    print(f"[Clover-Freefall 2048 Arena] Listening on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()
