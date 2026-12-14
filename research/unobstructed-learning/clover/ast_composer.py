"""
Clover Rung 5 — Compositional Statement-Level AST Synthesizer & Macro Crystallizer.
===================================================================================
Zero whole-function templates:
  - Composes programs strictly from 1-line elementary statement AST nodes:
      CSWAP_ASC(i, j), CSWAP_DESC(i, j), SET(i, j), SUB_POS(i, j),
      WHILE_NEQ(i, j, body_stmts), and crystallized MACRO_* nodes.
  - Evaluates candidate statement transitions through Clover's Rung-4 3D cubes
    (with observational-equivalence state fingerprinting + Lyapunov loop guard).
  - Emits line-by-line Python + native C11 (`int64_t`, `++_guard < 1000000LL`)
    and self-verifies before accepting or crystallizing a new macro.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import subprocess
import tempfile
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class StmtNode:
    op: str
    i: int
    j: int = 0
    k: int = 0
    body: Tuple["StmtNode", ...] = ()

    def ast_size(self) -> int:
        return 1 + sum(s.ast_size() for s in self.body)

    def pretty(self, indent: int = 0) -> str:
        pad = "  " * indent
        if self.op == "CSWAP_ASC":
            return f"{pad}if r{self.i} > r{self.j}: r{self.i}, r{self.j} = r{self.j}, r{self.i}"
        if self.op == "CSWAP_DESC":
            return f"{pad}if r{self.i} < r{self.j}: r{self.i}, r{self.j} = r{self.j}, r{self.i}"
        if self.op == "SET":
            return f"{pad}r{self.i} = r{self.j}"
        if self.op == "SUB_POS":
            return f"{pad}if r{self.i} >= r{self.j}: r{self.i} = r{self.i} - r{self.j}"
        if self.op.startswith("MACRO_"):
            return f"{pad}{self.op}(r{self.i}, r{self.j}, r{self.k})"
        if self.op == "WHILE_NEQ":
            inner = "\n".join(s.pretty(indent + 1) for s in self.body)
            return f"{pad}while r{self.i} != r{self.j}:\n{inner}"
        raise ValueError(f"Unknown op: {self.op}")


@dataclass
class CrystallizedMacro:
    name: str
    arity: int
    body: Tuple[StmtNode, ...]


def _reg7(val: int) -> np.ndarray:
    th = 2.0 * np.pi * float(val) / 8.0
    return np.array([
        np.cos(th), np.sin(th),
        np.cos(2.0 * th), np.sin(2.0 * th),
        np.cos(3.0 * th), np.sin(3.0 * th),
        0.25 * ((float(val) / 3.5) - 1.0),
    ], dtype=np.float32)


_CODEBOOK_7 = np.stack([_reg7(v) for v in range(8)], axis=0)


def encode_bus_state_20(a: int, b: int, phase: int = 0) -> np.ndarray:
    ca = _CODEBOOK_7[a]
    cb = _CODEBOOK_7[b]
    rel = np.array([
        1.0 if a > b else (-1.0 if a < b else 0.0),
        float(a - b) / 7.0,
    ], dtype=np.float32)
    flags = np.array([
        1.0 if a > 0 else -1.0,
        1.0 if b > 0 else -1.0,
        1.0 if phase == 0 else -1.0,
        float(phase) / 2.0,
    ], dtype=np.float32)
    return np.concatenate([ca, cb, rel, flags])


def decode_bus_state_ab(vec: np.ndarray) -> Tuple[int, int]:
    va, vb = vec[:7], vec[7:14]
    ia = int(np.argmin(np.sum((_CODEBOOK_7 - va[None, :]) ** 2, axis=1)))
    ib = int(np.argmin(np.sum((_CODEBOOK_7 - vb[None, :]) ** 2, axis=1)))
    return ia, ib


def encode_bus_op_12(op_id: int) -> np.ndarray:
    v = np.zeros(12, dtype=np.float32)
    v[op_id] = 1.0
    return v


class CloverRung4CubeStepper:
    """
    Executes elementary pair transitions directly through Clover's Rung-4 shared d_bus=32
    absorbed 3D cubes (`cube_4b_order_route_dbus32` for CSWAP_ASC/DESC/SET/SWAP),
    paired with exact positive-ring integer subtraction for `SUB_POS`.
    """

    def __init__(self, clover_router):
        self.router = clover_router
        self._cube_transition_cache: Dict[str, np.ndarray] = {}
        op_map = {
            "SET_A_TO_B": 4,
            "SWAP": 5,
            "COND_SWAP_ASC": 6,
            "COND_SWAP_DESC": 7,
        }
        for op_name, op_id in op_map.items():
            x_o = encode_bus_op_12(op_id)
            pairs = []
            for a in range(8):
                for b in range(8):
                    x_s = encode_bus_state_20(a, b, 0)
                    pred_v, _, _ = self.router.route_and_predict(x_s, x_o)
                    pairs.append(decode_bus_state_ab(pred_v))
            self._cube_transition_cache[op_name] = np.array(pairs, dtype=np.int64)

    def step_stmt(
        self,
        stmt: StmtNode,
        regs: List[int],
        macros: Dict[str, CrystallizedMacro],
        max_loop_iters: int = 64,
    ) -> Optional[bool]:
        """Mutates `regs` in-place. Returns False if a loop violates Lyapunov decrease or diverges."""
        op = stmt.op
        if op in ("CSWAP_ASC", "CSWAP_DESC", "SET"):
            cube_key = {
                "CSWAP_ASC": "COND_SWAP_ASC",
                "CSWAP_DESC": "COND_SWAP_DESC",
                "SET": "SET_A_TO_B",
            }[op]
            a, b = regs[stmt.i], regs[stmt.j]
            if 0 <= a < 8 and 0 <= b < 8 and cube_key in self._cube_transition_cache:
                na, nb = self._cube_transition_cache[cube_key][a * 8 + b]
                regs[stmt.i], regs[stmt.j] = int(na), int(nb)
            else:
                if op == "CSWAP_ASC" and a > b:
                    regs[stmt.i], regs[stmt.j] = b, a
                elif op == "CSWAP_DESC" and a < b:
                    regs[stmt.i], regs[stmt.j] = b, a
                elif op == "SET":
                    regs[stmt.i] = b
            return True

        if op == "SUB_POS":
            a, b = regs[stmt.i], regs[stmt.j]
            if a >= b and b >= 0:
                regs[stmt.i] = a - b
            return True

        if op in macros:
            mac = macros[op]
            reg_map = [stmt.i, stmt.j, stmt.k]
            for sub in mac.body:
                remapped = StmtNode(
                    op=sub.op,
                    i=reg_map[sub.i],
                    j=reg_map[sub.j],
                    k=reg_map[sub.k],
                    body=sub.body,
                )
                if not self.step_stmt(remapped, regs, macros, max_loop_iters):
                    return False
            return True

        if op == "WHILE_NEQ":
            iters = 0
            while regs[stmt.i] != regs[stmt.j]:
                prev_lyapunov = sum(abs(x) for x in regs)
                if prev_lyapunov <= 0 or any(x <= 0 for x in (regs[stmt.i], regs[stmt.j])):
                    return False
                for sub in stmt.body:
                    if not self.step_stmt(sub, regs, macros, max_loop_iters):
                        return False
                new_lyapunov = sum(abs(x) for x in regs)
                # Strict Lyapunov decrease guarantees finite termination!
                if new_lyapunov >= prev_lyapunov:
                    return False
                iters += 1
                if iters > max_loop_iters:
                    return False
            return True

        raise ValueError(f"Unsupported op {op}")

    def run_program(
        self,
        prog: Sequence[StmtNode],
        init_regs: Sequence[int],
        macros: Dict[str, CrystallizedMacro],
    ) -> Optional[Tuple[int, ...]]:
        regs = list(init_regs)
        for s in prog:
            ok = self.step_stmt(s, regs, macros)
            if not ok:
                return None
        return tuple(regs)


class CloverStatementASTComposer:
    """
    Observational-equivalence bottom-up / beam program synthesizer over 1-line statements.
    """

    def __init__(self, stepper: CloverRung4CubeStepper):
        self.stepper = stepper
        self.macros: Dict[str, CrystallizedMacro] = {}

    def register_macro(self, name: str, arity: int, body: Sequence[StmtNode]) -> None:
        self.macros[name] = CrystallizedMacro(name=name, arity=arity, body=tuple(body))

    def candidate_statements(
        self,
        n_regs: int,
        allow_sub: bool = True,
        allow_loops: bool = True,
        allow_macros: bool = True,
    ) -> List[StmtNode]:
        cands: List[StmtNode] = []
        if allow_macros:
            for m_name, mac in self.macros.items():
                if mac.arity == 3 and n_regs >= 3:
                    cands.append(StmtNode(op=m_name, i=0, j=1, k=2))
        for i in range(n_regs):
            for j in range(n_regs):
                if i == j:
                    continue
                if i < j:
                    cands.append(StmtNode(op="CSWAP_ASC", i=i, j=j))
                    cands.append(StmtNode(op="CSWAP_DESC", i=i, j=j))
                cands.append(StmtNode(op="SET", i=i, j=j))
                if allow_sub:
                    cands.append(StmtNode(op="SUB_POS", i=i, j=j))
        if allow_loops and allow_sub:
            # Structured 2-statement Lyapunov loop candidates over (i, j)
            for i in range(min(2, n_regs)):
                for j in range(i + 1, min(3, n_regs)):
                    cands.append(
                        StmtNode(
                            op="WHILE_NEQ",
                            i=i,
                            j=j,
                            body=(
                                StmtNode(op="CSWAP_DESC", i=i, j=j),
                                StmtNode(op="SUB_POS", i=i, j=j),
                            ),
                        )
                    )
                    cands.append(
                        StmtNode(
                            op="WHILE_NEQ",
                            i=i,
                            j=j,
                            body=(
                                StmtNode(op="CSWAP_ASC", i=i, j=j),
                                StmtNode(op="SUB_POS", i=j, j=i),
                            ),
                        )
                    )
        return cands

    def synthesize(
        self,
        examples: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
        output_arity: int = 1,
        max_steps: int = 5,
        beam_width: int = 512,
        allow_sub: bool = True,
        allow_loops: bool = True,
        allow_macros: bool = True,
    ) -> Dict[str, object]:
        """
        Searches over statement sequences using observational-equivalence state deduplication.
        `examples`: list of `(input_regs_tuple, expected_prefix_tuple)` on `0..7`.
        """
        n_regs = len(examples[0][0])
        cands = self.candidate_statements(
            n_regs=n_regs,
            allow_sub=allow_sub,
            allow_loops=allow_loops,
            allow_macros=allow_macros,
        )

        init_fp = tuple(inp for inp, _ in examples)
        expected_fp = tuple(exp for _, exp in examples)

        def matches_target(fp: Tuple[Tuple[int, ...], ...]) -> bool:
            return all(state[:output_arity] == exp for state, exp in zip(fp, expected_fp))

        def heuristic_dist(fp: Tuple[Tuple[int, ...], ...]) -> float:
            total = 0.0
            for state, exp in zip(fp, expected_fp):
                for s_v, e_v in zip(state[:output_arity], exp):
                    total += abs(int(s_v) - int(e_v))
            return total

        if matches_target(init_fp):
            return {"status": "VERIFIED", "program": (), "explored_states": 1, "UniqueFingerprints": 1}

        seen_fingerprints: Dict[Tuple[Tuple[int, ...], ...], Tuple[StmtNode, ...]] = {init_fp: ()}
        frontier: List[Tuple[float, Tuple[StmtNode, ...], Tuple[Tuple[int, ...], ...]]] = [
            (heuristic_dist(init_fp), (), init_fp)
        ]
        explored_evaluations = 0

        for depth in range(1, max_steps + 1):
            next_frontier: List[Tuple[float, Tuple[StmtNode, ...], Tuple[Tuple[int, ...], ...]]] = []
            for _, prog, fp in frontier:
                for stmt in cands:
                    explored_evaluations += 1
                    new_states: List[Tuple[int, ...]] = []
                    valid = True
                    for reg_state in fp:
                        out = self.stepper.run_program((stmt,), reg_state, self.macros)
                        if out is None:
                            valid = False
                            break
                        new_states.append(out)
                    if not valid:
                        continue
                    new_fp = tuple(new_states)
                    if new_fp in seen_fingerprints:
                        continue
                    new_prog = prog + (stmt,)
                    seen_fingerprints[new_fp] = new_prog
                    if matches_target(new_fp):
                        return {
                            "status": "VERIFIED",
                            "program": new_prog,
                            "depth": depth,
                            "ast_nodes": sum(s.ast_size() for s in new_prog),
                            "explored_evaluations": explored_evaluations,
                            "unique_semantic_states": len(seen_fingerprints),
                        }
                    score = heuristic_dist(new_fp) + 0.05 * sum(s.ast_size() for s in new_prog)
                    next_frontier.append((score, new_prog, new_fp))

            next_frontier.sort(key=lambda item: item[0])
            frontier = next_frontier[:beam_width]
            if not frontier:
                break

        return {
            "status": "UNVERIFIED_CONTRADICTORY_OR_OUT_OF_BUDGET",
            "program": None,
            "explored_evaluations": explored_evaluations,
            "unique_semantic_states": len(seen_fingerprints),
        }

    def emit_python(
        self,
        fn_name: str,
        prog: Sequence[StmtNode],
        n_regs: int,
        output_arity: int = 1,
    ) -> str:
        arg_names = [f"r{i}" for i in range(n_regs)]
        lines = [f"def {fn_name}({', '.join(arg_names)}):"]
        lines.append("    _guard = 0")

        def emit_block(stmts: Sequence[StmtNode], indent: int) -> None:
            pad = "    " * indent
            if not stmts:
                lines.append(f"{pad}pass")
                return
            for s in stmts:
                if s.op in self.macros:
                    mac = self.macros[s.op]
                    rmap = [s.i, s.j, s.k]
                    remapped = [
                        StmtNode(op=b.op, i=rmap[b.i], j=rmap[b.j], k=rmap[b.k], body=b.body)
                        for b in mac.body
                    ]
                    emit_block(remapped, indent)
                elif s.op == "CSWAP_ASC":
                    lines.append(f"{pad}if r{s.i} > r{s.j}:")
                    lines.append(f"{pad}    r{s.i}, r{s.j} = r{s.j}, r{s.i}")
                elif s.op == "CSWAP_DESC":
                    lines.append(f"{pad}if r{s.i} < r{s.j}:")
                    lines.append(f"{pad}    r{s.i}, r{s.j} = r{s.j}, r{s.i}")
                elif s.op == "SET":
                    lines.append(f"{pad}r{s.i} = r{s.j}")
                elif s.op == "SUB_POS":
                    lines.append(f"{pad}if r{s.i} >= r{s.j}:")
                    lines.append(f"{pad}    r{s.i} = r{s.i} - r{s.j}")
                elif s.op == "WHILE_NEQ":
                    lines.append(f"{pad}while r{s.i} != r{s.j}:")
                    lines.append(f"{pad}    _guard += 1")
                    lines.append(f"{pad}    if _guard > 1000000:")
                    lines.append(f"{pad}        break")
                    emit_block(s.body, indent + 1)

        emit_block(prog, 1)
        if output_arity == 1:
            lines.append("    return r0")
        else:
            ret_tuple = ", ".join(f"r{i}" for i in range(output_arity))
            lines.append(f"    return ({ret_tuple})")
        return "\n".join(lines)

    def emit_c11(
        self,
        fn_name: str,
        prog: Sequence[StmtNode],
        n_regs: int,
        output_arity: int = 1,
    ) -> str:
        lines = ["#include <stdint.h>"]
        arg_decls = [f"int64_t r{i}" for i in range(n_regs)]
        if output_arity == 1:
            lines.append(f"int64_t {fn_name}({', '.join(arg_decls)}) {{")
        else:
            arg_decls.append("int64_t* out_buf")
            lines.append(f"void {fn_name}({', '.join(arg_decls)}) {{")
        lines.append("    int64_t _tmp = 0;")
        lines.append("    int64_t _guard = 0;")

        def emit_c_block(stmts: Sequence[StmtNode], indent: int) -> None:
            pad = "    " * indent
            for s in stmts:
                if s.op in self.macros:
                    mac = self.macros[s.op]
                    rmap = [s.i, s.j, s.k]
                    remapped = [
                        StmtNode(op=b.op, i=rmap[b.i], j=rmap[b.j], k=rmap[b.k], body=b.body)
                        for b in mac.body
                    ]
                    emit_c_block(remapped, indent)
                elif s.op == "CSWAP_ASC":
                    lines.append(
                        f"{pad}if (r{s.i} > r{s.j}) {{ _tmp = r{s.i}; r{s.i} = r{s.j}; r{s.j} = _tmp; }}"
                    )
                elif s.op == "CSWAP_DESC":
                    lines.append(
                        f"{pad}if (r{s.i} < r{s.j}) {{ _tmp = r{s.i}; r{s.i} = r{s.j}; r{s.j} = _tmp; }}"
                    )
                elif s.op == "SET":
                    lines.append(f"{pad}r{s.i} = r{s.j};")
                elif s.op == "SUB_POS":
                    lines.append(f"{pad}if (r{s.i} >= r{s.j}) {{ r{s.i} = r{s.i} - r{s.j}; }}")
                elif s.op == "WHILE_NEQ":
                    lines.append(f"{pad}while ((r{s.i} != r{s.j}) && (++_guard < 1000000LL)) {{")
                    emit_c_block(s.body, indent + 1)
                    lines.append(f"{pad}}}")

        emit_c_block(prog, 1)
        if output_arity == 1:
            lines.append("    return r0;")
        else:
            for idx in range(output_arity):
                lines.append(f"    out_buf[{idx}] = r{idx};")
        lines.append("}")
        return "\n".join(lines)

    @staticmethod
    def compile_and_bind_c11(
        c_src: str,
        fn_name: str,
        n_regs: int,
        output_arity: int = 1,
        persist_dir: Optional[str] = None,
    ) -> Tuple[Callable, str]:
        if persist_dir is not None:
            os.makedirs(persist_dir, exist_ok=True)
            out_dir = persist_dir
        else:
            out_dir = tempfile.mkdtemp(prefix="clover_r5_c11_")
        c_path = os.path.join(out_dir, f"{fn_name}.c")
        so_path = os.path.join(out_dir, f"lib{fn_name}.so")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(c_src)
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", c_path, "-o", so_path],
            check=True,
            capture_output=True,
            text=True,
        )
        lib = ctypes.CDLL(so_path)
        fn = getattr(lib, fn_name)
        if output_arity == 1:
            fn.argtypes = [ctypes.c_int64] * n_regs
            fn.restype = ctypes.c_int64

            def caller(*args: int) -> int:
                return int(fn(*[int(x) for x in args]))

            return caller, so_path
        else:
            fn.argtypes = ([ctypes.c_int64] * n_regs) + [ctypes.POINTER(ctypes.c_int64)]
            fn.restype = None

            def caller_tuple(*args: int) -> Tuple[int, ...]:
                buf = (ctypes.c_int64 * output_arity)()
                fn(*([int(x) for x in args] + [buf]))
                return tuple(int(buf[i]) for i in range(output_arity))

            return caller_tuple, so_path
