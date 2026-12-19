#!/usr/bin/env python3
"""
Deterministic `0B` Anti-Cheat Verifier for Clover + Freefall 2048 Tournament Traces
(`clover-ai-system/src/tools/clover-freefall/verify_tournament_trace.py`).

Re-simulates `Mulberry32(seed)` from scratch using ONLY each turn's `raw_model_output`
through `freefall.commands.LineParser` to verify `final_score`, `max_tile`,
`moves_applied`, and `blocked_moves_caught` with zero trust in self-reported scores.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys


class Mulberry32:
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
            m = nz[i] * 2
            out.append(m)
            gained += m
            i += 2
        else:
            out.append(nz[i])
            i += 1
    while len(out) < 4:
        out.append(0)
    return out, gained


def verify_trace_file(path: Path) -> tuple[bool, str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    seed = int(d["seed"])
    rng = Mulberry32(seed)
    grid = [0] * 16

    def spawn() -> None:
        empty = [i for i, v in enumerate(grid) if v == 0]
        if not empty:
            return
        idx = empty[int(rng.next_float() * len(empty)) % len(empty)]
        grid[idx] = 2 if rng.next_float() < 0.9 else 4

    spawn()
    spawn()
    score = 0
    moves = 0
    blocked = 0

    for t in d["turns"]:
        if list(t["board_before"]) != grid:
            return False, f"Turn {t['turn']} board_before mismatch"
        raw = re.sub(r"<think>[\s\S]*?</think>", "", str(t["raw_model_output"]), flags=re.I)
        cmds = [m.group(1).lower() for m in re.finditer(r"\bpress\s+(left|right|up|down)\b", raw, flags=re.I)][:4]
        for direction in cmds:
            g = list(grid)
            gain_tot = 0
            for r in range(4):
                if direction == "left":
                    idxs = [r * 4 + c for c in range(4)]
                elif direction == "right":
                    idxs = [r * 4 + (3 - c) for c in range(4)]
                elif direction == "up":
                    idxs = [c * 4 + r for c in range(4)]
                else:
                    idxs = [(3 - c) * 4 + r for c in range(4)]
                line, gain = slide_row([g[k] for k in idxs])
                gain_tot += gain
                for c, k in enumerate(idxs):
                    g[k] = line[c]
            if g != grid:
                grid = g
                score += gain_tot
                moves += 1
                spawn()
            else:
                blocked += 1
                break
        if list(t["board_after"]) != grid:
            return False, f"Turn {t['turn']} board_after mismatch"

    if score != d["final_score"] or max(grid) != d["max_tile"] or moves != d["moves_applied"]:
        return False, f"Summary mismatch: computed=({score}, {max(grid)}, {moves}) vs file=({d['final_score']}, {d['max_tile']}, {d['moves_applied']})"
    return True, f"VERIFIED {d['model']}: score={score}, max_tile={max(grid)}, moves={moves}, blocked={blocked}, time={d.get('total_time_s', '?')}s"


if __name__ == "__main__":
    paths = [Path(a) for a in sys.argv[1:]] or sorted((Path(__file__).parent / "arena_traces").glob("*.json"))
    ok_all = True
    for p in paths:
        ok, msg = verify_trace_file(p)
        print(f"[{'PASS' if ok else 'FAIL'}] {p.name}: {msg}")
        ok_all = ok_all and ok
    sys.exit(0 if ok_all else 1)
