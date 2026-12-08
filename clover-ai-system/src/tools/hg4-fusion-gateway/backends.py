"""Thread-safe serialized CPU runners for the four native C11 `HG4-16R` engines (+ deterministic mock mode).

Every stateful backend keeps `last_cached_ids` mirroring the native KV / recurrent cache and applies
Longest-Common-Prefix (LCP) state reuse:

* `lfm3-omni-2b` (`liblfm3_hg4_engine`): `lfm3_hg4_cache_truncate(lcp)` then feeds only `prompt_ids[lcp:]`.
* `clover-35b-a3b` / `nemotron-3.5-super-vl`: their Gated-DeltaNet / Mamba recurrent state cannot be rolled back,
  so the suffix is fed via `*_cache_feed` only when the new prompt strictly extends `last_cached_ids`
  (next OpenCode turn, appended tool result); otherwise `*_cache_reset()` + full prefill.

Prompts are encoded segment-by-segment (each segment starts at a special token, so concatenation is lossless) and
assistant turns produced by the gateway are spliced back with the exact token ids the model generated, so the
next request is a strict token-level extension of the cache => zero re-prefill of the system/repo prefix.

A single process-wide `ENGINE_LOCK` (`threading.RLock`) serializes all engine work so concurrent subagents
(Elephant + Goldfish) never thrash the 16-core OpenMP pool / DDR5 bandwidth.
"""
from __future__ import annotations

import collections
import ctypes
import hashlib
import json
import os
import platform
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

import tool_grammar as tg

HERE = Path(__file__).resolve().parent
SYSTEM_ROOT = HERE.parents[2]  # clover-ai-system/
STUDIO_CLOVER = SYSTEM_ROOT / "studio" / "clover"

ENGINE_LOCK = threading.RLock()

_IS_WIN = platform.system() == "Windows"
_SO = ".dll" if _IS_WIN else (".dylib" if platform.system() == "Darwin" else ".so")


# --------------------------------------------------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------------------------------------------------

@dataclass
class GenParams:
    max_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 1.0
    stop: list[str] = field(default_factory=list)
    seed: int = 0
    reasoning_effort: str | None = None
    l0_packets: list[dict[str, Any]] | None = None
    session_scope: str | None = None


@dataclass
class GenResult:
    model: str
    text: str = ""
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    cached_tokens: int = 0
    prefill_tokens: int = 0
    completion_tokens: int = 0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    backend_kind: str = "native"
    gen_ids: list[int] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def cache_hit_pct(self) -> float:
        return 100.0 * self.cached_tokens / self.prompt_tokens if self.prompt_tokens else 0.0


# --------------------------------------------------------------------------------------------------------------------
# Tokenizers
# --------------------------------------------------------------------------------------------------------------------

class HFTokenizer:
    """Rust `tokenizers` (fast) with fallback to the pure-Python `omni_c2_c3.Lfm3PureBpeTokenizer`."""

    def __init__(self, tok_json: Path, vocab_size: int | None = None):
        self.path = Path(tok_json)
        self._fast = None
        self._pure = None
        try:
            from tokenizers import Tokenizer
            self._fast = Tokenizer.from_file(str(self.path))
        except Exception:
            if str(STUDIO_CLOVER) not in sys.path:
                sys.path.append(str(STUDIO_CLOVER))
            import omni_c2_c3  # type: ignore[import-not-found]
            self._pure = omni_c2_c3.Lfm3PureBpeTokenizer(self.path, vocab_size=vocab_size)

    def token_to_id(self, s: str) -> int | None:
        if self._fast is not None:
            return self._fast.token_to_id(s)
        return self._pure.vocab.get(s)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        if self._fast is not None:
            return list(self._fast.encode(text, add_special_tokens=False).ids)
        return self._pure.encode(text, allow_special=True)

    def decode(self, ids: list[int]) -> str:
        if self._fast is not None:
            return self._fast.decode(list(ids), skip_special_tokens=False)
        return self._pure.decode(list(ids), skip_special_tokens=False)


_KIMI_K3_PAT_STR = "|".join([
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])


class TiktokenFallbackTokenizer:
    """Kimi K3.1 Pro `tiktoken.model` via official `tiktoken` (when installed) or `PureTiktokenTokenizer`."""

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self._enc = None
        self._t = None
        self.special_tokens: dict[str, int] = {}
        cfg_path = self.model_path.parent / "tokenizer_config.json"
        special_map: dict[int, str] = {}
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                for k_id, info in (cfg.get("added_tokens_decoder") or {}).items():
                    c_str = str(info.get("content") or "")
                    if c_str:
                        special_map[int(k_id)] = c_str
            except Exception:
                pass
        try:
            import tiktoken  # type: ignore[import-not-found]
            from tiktoken.load import load_tiktoken_bpe  # type: ignore[import-not-found]
            mergeable = load_tiktoken_bpe(str(self.model_path))
            num_base = len(mergeable)
            self.special_tokens = {
                special_map.get(i, f"<|reserved_token_{i}|>"): i
                for i in range(num_base, num_base + 256)
            }
            self._enc = tiktoken.Encoding(
                name="kimi_k31", pat_str=_KIMI_K3_PAT_STR,
                mergeable_ranks=mergeable, special_tokens=self.special_tokens,
            )
        except Exception:
            if str(STUDIO_CLOVER) not in sys.path:
                sys.path.append(str(STUDIO_CLOVER))
            import omni_c2_c3  # type: ignore[import-not-found]
            self._t = omni_c2_c3.PureTiktokenTokenizer(self.model_path)
            self.special_tokens = dict(self._t.added_tokens_map)
        self._sp_re = (
            re.compile("(" + "|".join(re.escape(s) for s in sorted(self.special_tokens, key=len, reverse=True)) + ")")
            if self.special_tokens else None
        )

    def token_to_id(self, s: str) -> int | None:
        return self.special_tokens.get(s)

    def encode_piece(self, text: str, allow_special: bool = True) -> list[int]:
        if not text:
            return []
        if self._enc is not None:
            if allow_special:
                return list(self._enc.encode(text, allowed_special="all"))
            return list(self._enc.encode(text, disallowed_special=()))
        assert self._t is not None
        if not allow_special or self._sp_re is None:
            return self._t.encode(text, allow_special=False)
        out: list[int] = []
        for part in self._sp_re.split(text):
            if not part:
                continue
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
            else:
                out.extend(self._t.encode(part, allow_special=False))
        return out

    def encode(self, text: str) -> list[int]:
        return self.encode_piece(text, allow_special=True)

    def decode(self, ids: list[int]) -> str:
        if not ids:
            return ""
        if self._enc is not None:
            return self._enc.decode(list(ids))
        assert self._t is not None
        return self._t.decode(list(ids), skip_special_tokens=False)


_QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class Qwen4TiktokenTokenizer:
    """Official Qwen4 `tiktoken.model` (`248,044` base + `276` special tokens = `248,320`) implementing `TokenizerProtocol`."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        cfg = json.loads((self.model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        known = {int(k): str(v.get("content") or "") for k, v in (cfg.get("added_tokens_decoder") or {}).items()}
        import tiktoken  # type: ignore[import-not-found]
        from tiktoken.load import load_tiktoken_bpe  # type: ignore[import-not-found]

        ranks = load_tiktoken_bpe(str(self.model_dir / "tiktoken.model"))
        base_n = len(ranks)
        self.special_tokens: dict[str, int] = {
            known.get(i, f"<|reserved_token_{i}|>"): i for i in range(base_n, base_n + 276)
        }
        self._enc = tiktoken.Encoding(
            name="qwen4_bpe", pat_str=_QWEN4_PAT_STR, mergeable_ranks=ranks, special_tokens=self.special_tokens
        )
        self.chat_encoder: Any = None
        if (self.model_dir / "encoding_qwen4.py").is_file():
            if str(self.model_dir) not in sys.path:
                sys.path.insert(0, str(self.model_dir))
            import encoding_qwen4  # type: ignore[import-not-found]

            self.chat_encoder = encoding_qwen4.Qwen4ChatEncoder(self)

    def token_to_id(self, s: str) -> int | None:
        return self.special_tokens.get(s)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not text:
            return []
        if allow_special:
            return list(self._enc.encode(text, allowed_special="all"))
        return list(self._enc.encode(text, disallowed_special=()))

    def encode(self, text: str) -> list[int]:
        return self.tokenize_segment(text, allow_special=True)

    def decode(self, ids: int | list[int], **kwargs: Any) -> str:
        del kwargs
        arr = [ids] if isinstance(ids, int) else list(ids)
        return self._enc.decode(arr) if arr else ""


MOCK_SPECIALS = (
    "<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
)


class MockTokenizer:
    """Deterministic char-level tokenizer with atomic special tokens (prefix-stable => exact LCP semantics)."""

    vocab_size = 70000
    _OFF = 64

    def __init__(self):
        self.specials = {s: i + 1 for i, s in enumerate(MOCK_SPECIALS)}
        self.inv = {v: k for k, v in self.specials.items()}
        self._re = re.compile("(" + "|".join(re.escape(s) for s in sorted(MOCK_SPECIALS, key=len, reverse=True)) + ")")
        self.unk = self._OFF + ord("?")

    def token_to_id(self, s: str) -> int | None:
        return self.specials.get(s)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for part in self._re.split(text or ""):
            if not part:
                continue
            if part in self.specials:
                out.append(self.specials[part])
            else:
                for ch in part:
                    o = ord(ch) + self._OFF
                    out.append(o if o < self.vocab_size else self.unk)
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(self.inv[i] if i in self.inv else chr(i - self._OFF) for i in ids if i >= self._OFF or i in self.inv)


# --------------------------------------------------------------------------------------------------------------------
# Chat templates (segment-based)
# --------------------------------------------------------------------------------------------------------------------

def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                if p.get("type") in ("text", "input_text"):
                    parts.append(str(p.get("text") or ""))
            elif isinstance(p, str):
                parts.append(p)
        return "".join(parts)
    if isinstance(content, dict):
        return str(content.get("text") or "")
    return str(content)


def _tool_call_args(tc: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = str(fn.get("name") or "")
    a = fn.get("arguments")
    if isinstance(a, str):
        try:
            a = tg.repair_json(a) if a.strip() else {}
        except tg.JsonRepairError:
            a = {}
    return name, a if isinstance(a, dict) else {}


def assistant_signature(content: Any, tool_calls: Any, prefix_messages: list[dict[str, Any]] | None = None) -> str:
    """Conversation-prefix-scoped canonical key of an assistant message for exact-token splicing."""
    calls = []
    for tc in tool_calls or ():
        if isinstance(tc, dict):
            calls.append(list(_tool_call_args(tc)))
    pfx: list[tuple[str, str]] = []
    for m in prefix_messages or ():
        if isinstance(m, dict):
            role = str(m.get("role") or "user")
            if role in ("system", "developer"):
                continue
            pfx.append((role, _content_text(m.get("content")).strip()))
    blob = json.dumps({"p": pfx, "c": _content_text(content).strip(), "t": calls}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _render_arg_val(v: Any) -> str:
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False)


@dataclass
class ChatTemplate:
    name: str
    bos: str
    sys_open: str
    user_open: str
    asst_open: str  # generation prompt (also prefix of every assistant history turn)
    tool_open: str
    end: str
    tool_style: str = "json"
    wrap_tool_response: bool = True
    stop_markers: tuple[str, ...] = ()

    def render_tool_calls(self, tool_calls: Any) -> str:
        out = []
        for tc in tool_calls or ():
            if not isinstance(tc, dict):
                continue
            name, args = _tool_call_args(tc)
            if self.tool_style == "xml":
                body = "".join(f"<parameter={k}>\n{_render_arg_val(v)}\n</parameter>\n" for k, v in args.items())
                out.append(f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
            else:
                out.append("<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
                           + "\n</tool_call>")
        return "\n".join(out)

    def segments(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, tool_choice: Any,
    ) -> list[tuple[str, str | None]]:
        """Return `[(text, splice_key_or_None), ...]` for the full prompt incl. the generation prompt."""
        msgs = [m for m in (messages or []) if isinstance(m, dict)]
        sys_parts: list[str] = []
        while msgs and msgs[0].get("role") in ("system", "developer"):
            t = _content_text(msgs[0].get("content"))
            if t:
                sys_parts.append(t)
            msgs = msgs[1:]
        tool_prompt = tg.render_tool_system_prompt(tools, tool_choice, style=self.tool_style)
        if tool_prompt:
            sys_parts.append(tool_prompt)
        segs: list[tuple[str, str | None]] = []
        head = self.bos
        if sys_parts:
            head += self.sys_open + "\n\n".join(sys_parts) + self.end
        if head:
            segs.append((head, None))
        seen_msgs: list[dict[str, Any]] = []
        for m in msgs:
            role = str(m.get("role") or "user")
            if role == "assistant":
                body = _content_text(m.get("content"))
                if "</think>" in body:
                    body = body.split("</think>")[-1].lstrip()
                calls = self.render_tool_calls(m.get("tool_calls"))
                if calls:
                    body = (body.rstrip() + "\n" if body.strip() else "") + calls
                segs.append((self.asst_open + body + self.end,
                             assistant_signature(m.get("content"), m.get("tool_calls"), seen_msgs)
                             + "|" + assistant_signature(m.get("content"), m.get("tool_calls"), None)))
            elif role in ("tool", "function"):
                c = _content_text(m.get("content"))
                if self.wrap_tool_response and "<tool_response>" not in c:
                    c = f"<tool_response>\n{c}\n</tool_response>"
                segs.append((self.tool_open + c + self.end, None))
            elif role in ("system", "developer"):
                segs.append((self.sys_open + _content_text(m.get("content")) + self.end, None))
            else:
                segs.append((self.user_open + _content_text(m.get("content")) + self.end, None))
            seen_msgs.append(m)
        segs.append((self.asst_open, None))
        return segs


TEMPLATES: dict[str, ChatTemplate] = {
    "lfm3": ChatTemplate(
        name="lfm3", bos="<|startoftext|>", sys_open="<|im_start|>system\n", user_open="<|im_start|>user\n",
        asst_open="<|im_start|>assistant\n<think></think>", tool_open="<|im_start|>tool\n", end="<|im_end|>\n",
        tool_style="xml", stop_markers=("<|im_end|>", "<|endoftext|>", "<tool_response>"),
    ),
    "qwen4": ChatTemplate(
        name="qwen4", bos="", sys_open="<|im_start|>system\n", user_open="<|im_start|>user\n",
        asst_open="<|im_start|>assistant\n<think></think>", tool_open="<|im_start|>tool\n",
        end="<|im_end|>\n", tool_style="xml", wrap_tool_response=False,
        stop_markers=("<|im_end|>", "<|endoftext|>"),
    ),
    "qwen-chatml": ChatTemplate(
        name="qwen-chatml", bos="", sys_open="<|im_start|>system\n", user_open="<|im_start|>user\n",
        asst_open="<|im_start|>assistant\n<think>\n\n</think>\n\n", tool_open="<|im_start|>user\n",
        end="<|im_end|>\n", tool_style="xml", stop_markers=("<|im_end|>", "<|endoftext|>", "<tool_response>"),
    ),
    "nemotron-chatml": ChatTemplate(
        name="nemotron-chatml", bos="", sys_open="<|im_start|>system\n", user_open="<|im_start|>user\n",
        asst_open="<|im_start|>assistant\n<think></think>", tool_open="<|im_start|>user\n", end="<|im_end|>\n",
        tool_style="json", stop_markers=("<|im_end|>", "<|endoftext|>", "<tool_response>"),
    ),
    "kimi": ChatTemplate(
        name="kimi", bos="", sys_open="<|im_system|>system<|im_middle|>", user_open="<|im_user|>user<|im_middle|>",
        asst_open="<|im_assistant|>assistant<|im_middle|>", tool_open="<|im_system|>tool<|im_middle|>",
        end="<|im_end|>", tool_style="json", stop_markers=("<|im_end|>", "[EOS]"),
    ),
}


# --------------------------------------------------------------------------------------------------------------------
# Native engine adapters
# --------------------------------------------------------------------------------------------------------------------

_c_int_p = ctypes.POINTER(ctypes.c_int)
_c_flt_p = ctypes.POINTER(ctypes.c_float)
_c_dbl_p = ctypes.POINTER(ctypes.c_double)


def _load_cdll(path: Path) -> ctypes.CDLL:
    if _IS_WIN and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(path.parent))
    return ctypes.CDLL(str(path))


class EngineAdapter:
    """Minimal stateful engine contract: `reset`, optional `truncate`, `feed(ids) -> last-token logits`."""

    name = "engine"
    vocab = 0
    hidden = 0
    max_seq = 16384
    supports_truncate = False

    def reset(self) -> None:
        raise NotImplementedError

    def truncate(self, n: int) -> None:
        raise NotImplementedError

    def feed(self, ids: list[int]) -> np.ndarray:
        raise NotImplementedError


class _FeedEngine(EngineAdapter):
    def __init__(self, vocab: int, hidden: int):
        self.vocab = vocab
        self.hidden = hidden
        self._logits = np.zeros(vocab, dtype=np.float32)
        self._hidden = np.zeros(hidden, dtype=np.float32)
        self._slotted_fn: Any = None
        self.gpu_resident: bool = False
        self.max_slots: int = 32

    def _call_feed(self, fn: Any, ids: list[int]) -> np.ndarray:
        arr = (ctypes.c_int * len(ids))(*ids)
        rc = fn(arr, len(ids), self._hidden.ctypes.data_as(_c_flt_p), self._logits.ctypes.data_as(_c_flt_p))
        if rc < 0:
            raise RuntimeError(f"{self.name} cache_feed failed rc={rc}")
        return self._logits.copy()

    def _bind_multi_slot(self, lib: Any, step_sym: str, gpu_sym: str, max_slots: int = 32) -> None:
        self.max_slots = max_slots
        if hasattr(lib, gpu_sym):
            fn_g = getattr(lib, gpu_sym)
            fn_g.argtypes = []
            fn_g.restype = ctypes.c_int
            self.gpu_resident = bool(fn_g())
        if hasattr(lib, step_sym) and self.gpu_resident:
            fn_s = getattr(lib, step_sym)
            fn_s.argtypes = [
                _c_int_p, _c_int_p, _c_int_p, ctypes.c_int, ctypes.c_int,
                _c_int_p, ctypes.c_int, _c_int_p, _c_flt_p,
            ]
            fn_s.restype = ctypes.c_int
            self._slotted_fn = fn_s

    def multi_slot_step(
        self,
        ids: list[int],
        slots: list[int],
        pos: list[int],
        slot_stride: int,
        out_rows: list[int],
    ) -> list[int]:
        if self._slotted_fn is None:
            raise RuntimeError(f"{self.name} multi_slot_step requires GPU-resident HG engine")
        T = len(ids)
        n_out = len(out_rows)
        c_ids = (ctypes.c_int * T)(*ids)
        c_slots = (ctypes.c_int * T)(*slots)
        c_pos = (ctypes.c_int * T)(*pos)
        c_rows = (ctypes.c_int * max(1, n_out))(*out_rows) if n_out > 0 else _c_int_p()
        c_arg = (ctypes.c_int * max(1, n_out))()
        rc = self._slotted_fn(
            c_ids, c_slots, c_pos, int(T), int(slot_stride),
            c_rows, int(n_out), c_arg if n_out > 0 else _c_int_p(), _c_flt_p(),
        )
        if rc < 0:
            raise RuntimeError(f"{self.name} multi_slot_step failed rc={rc}")
        return [int(c_arg[i]) for i in range(n_out)]

    def generate_multi_slot(
        self,
        prompt_ids_list: list[list[int]],
        max_new_list: int | list[int],
        eos_ids: set[int] | None = None,
    ) -> tuple[list[list[int]], dict[str, Any]]:
        if self._slotted_fn is None:
            # CPU fallback: sequential solo execution preserving exact per-user semantics
            eos = set(eos_ids or ())
            budgets = [max_new_list] * len(prompt_ids_list) if isinstance(max_new_list, int) else list(max_new_list)
            outs: list[list[int]] = []
            t0 = time.perf_counter()
            for p_ids, b_max in zip(prompt_ids_list, budgets):
                self.reset()
                tk = self.feed_argmax(p_ids)  # type: ignore[attr-defined]
                seq: list[int] = []
                for _ in range(max(1, int(b_max))):
                    if tk in eos:
                        break
                    seq.append(tk)
                    if len(seq) >= int(b_max):
                        break
                    tk = self.feed_argmax([tk])  # type: ignore[attr-defined]
                outs.append(seq)
            ms = (time.perf_counter() - t0) * 1000.0
            tot_g = sum(len(g) for g in outs)
            return outs, {"n_users": len(prompt_ids_list), "prefill_ms": 0.0, "decode_ms": round(ms, 2), "decode_agg_tok_s": round(tot_g / max(ms / 1000.0, 1e-9), 2)}

        B_users = len(prompt_ids_list)
        if B_users == 0:
            return [], {"n_users": 0}
        if B_users > self.max_slots:
            # Sub-batch cleanly across `self.max_slots`
            all_outs: list[list[int]] = []
            tot_pf = tot_dc = 0.0
            tot_p_tok = tot_d_tok = tot_g_tok = 0
            b_arr = [max_new_list] * B_users if isinstance(max_new_list, int) else list(max_new_list)
            for off in range(0, B_users, self.max_slots):
                so, sm = self.generate_multi_slot(prompt_ids_list[off : off + self.max_slots], b_arr[off : off + self.max_slots], eos_ids)
                all_outs.extend(so)
                tot_pf += float(sm.get("prefill_ms", 0.0))
                tot_dc += float(sm.get("decode_ms", 0.0))
                tot_p_tok += int(sm.get("prefill_tokens_total", 0))
                tot_d_tok += int(sm.get("decode_step_tokens", 0))
                tot_g_tok += int(sm.get("completion_tokens_total", 0))
            return all_outs, {
                "n_users": B_users,
                "prefill_tokens_total": tot_p_tok,
                "prefill_ms": round(tot_pf, 3),
                "prefill_tok_s": round(tot_p_tok / max(tot_pf / 1000.0, 1e-9), 2),
                "decode_step_tokens": tot_d_tok,
                "completion_tokens_total": tot_g_tok,
                "decode_ms": round(tot_dc, 3),
                "decode_agg_tok_s": round(tot_d_tok / max(tot_dc / 1000.0, 1e-9), 2),
                "e2e_gen_agg_tok_s": round(tot_g_tok / max((tot_pf + tot_dc) / 1000.0, 1e-9), 2),
            }

        eos = set(eos_ids or ())
        budgets = [max(1, int(max_new_list))] * B_users if isinstance(max_new_list, int) else [max(1, int(m)) for m in max_new_list]
        eff_max_seq = min(int(getattr(self, "max_seq", 32768)), 32768)
        slot_stride = max(4, eff_max_seq // max(1, B_users))
        clipped: list[list[int]] = []
        for p, b in zip(prompt_ids_list, budgets):
            src = list(p) if p else [1]
            max_p = max(1, slot_stride - b - 1)
            clipped.append(src[-max_p:] if len(src) > max_p else src)

        flat_ids: list[int] = []
        flat_slots: list[int] = []
        flat_pos: list[int] = []
        out_rows: list[int] = []
        for u, p_ids in enumerate(clipped):
            flat_ids.extend(p_ids)
            flat_slots.extend([u] * len(p_ids))
            flat_pos.extend(range(len(p_ids)))
            out_rows.append(len(flat_ids) - 1)

        t0 = time.perf_counter()
        first_toks = self.multi_slot_step(flat_ids, flat_slots, flat_pos, slot_stride, out_rows)
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        gen_out: list[list[int]] = [[] for _ in range(B_users)]
        cur_pos = [len(p) for p in clipped]
        cur_tok = [0] * B_users
        done = [False] * B_users
        for u, tok in enumerate(first_toks):
            if tok in eos:
                done[u] = True
            else:
                gen_out[u].append(tok)
                cur_tok[u] = tok
                if len(gen_out[u]) >= budgets[u] or cur_pos[u] >= slot_stride:
                    done[u] = True

        t1 = time.perf_counter()
        decode_steps = 0
        decode_fwd_toks = 0
        while not all(done):
            act = [u for u in range(B_users) if not done[u]]
            nxt_toks = self.multi_slot_step([cur_tok[u] for u in act], act, [cur_pos[u] for u in act], slot_stride, list(range(len(act))))
            decode_steps += 1
            decode_fwd_toks += len(act)
            for idx, u in enumerate(act):
                cur_pos[u] += 1
                nt = nxt_toks[idx]
                if nt in eos:
                    done[u] = True
                else:
                    gen_out[u].append(nt)
                    cur_tok[u] = nt
                    if len(gen_out[u]) >= budgets[u] or cur_pos[u] >= slot_stride:
                        done[u] = True
        decode_ms = (time.perf_counter() - t1) * 1000.0
        tot_gen = sum(len(g) for g in gen_out)
        return gen_out, {
            "n_users": B_users,
            "slot_stride": slot_stride,
            "prefill_tokens_total": len(flat_ids),
            "prefill_ms": round(prefill_ms, 3),
            "prefill_tok_s": round(len(flat_ids) / max(prefill_ms / 1000.0, 1e-9), 2),
            "decode_steps": decode_steps,
            "decode_step_tokens": decode_fwd_toks,
            "completion_tokens_total": tot_gen,
            "decode_ms": round(decode_ms, 3),
            "decode_agg_tok_s": round(decode_fwd_toks / max(decode_ms / 1000.0, 1e-9), 2) if decode_fwd_toks > 0 else 0.0,
            "e2e_gen_agg_tok_s": round(tot_gen / max((prefill_ms + decode_ms) / 1000.0, 1e-9), 2),
        }


class Lfm3Engine(_FeedEngine):
    name = "liblfm3_hg4_engine"
    supports_truncate = True

    def __init__(self, lib_path: Path, hg4_dir: Path, max_seq: int = 16384, threads: int | None = None):
        super().__init__(128000, 2048)
        lib = _load_cdll(lib_path)
        lib.lfm3_hg4_init.argtypes = [ctypes.c_char_p]
        lib.lfm3_hg4_init.restype = ctypes.c_int
        lib.lfm3_hg4_cache_init.argtypes = [ctypes.c_int]
        lib.lfm3_hg4_cache_init.restype = ctypes.c_int
        lib.lfm3_hg4_cache_truncate.argtypes = [ctypes.c_int]
        lib.lfm3_hg4_cache_truncate.restype = None
        lib.lfm3_hg4_cache_get_len.argtypes = []
        lib.lfm3_hg4_cache_get_len.restype = ctypes.c_int
        lib.lfm3_hg4_cache_feed.argtypes = [_c_int_p, ctypes.c_int, _c_flt_p, _c_flt_p]
        lib.lfm3_hg4_cache_feed.restype = ctypes.c_int
        if hasattr(lib, "lfm3_hg4_set_num_threads"):
            lib.lfm3_hg4_set_num_threads.argtypes = [ctypes.c_int]
            lib.lfm3_hg4_set_num_threads.restype = None
            lib.lfm3_hg4_set_num_threads(int(threads or max(2, min(16, os.cpu_count() or 8))))
        rc = lib.lfm3_hg4_init(str(hg4_dir).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"lfm3_hg4_init({hg4_dir}) rc={rc}")
        rc = lib.lfm3_hg4_cache_init(int(max_seq))
        if rc != 0:
            raise RuntimeError(f"lfm3_hg4_cache_init({max_seq}) rc={rc}")
        self.lib = lib
        self.max_seq = int(max_seq)

    def reset(self) -> None:
        self.lib.lfm3_hg4_cache_truncate(0)

    def truncate(self, n: int) -> None:
        self.lib.lfm3_hg4_cache_truncate(int(n))

    def cache_len(self) -> int:
        return int(self.lib.lfm3_hg4_cache_get_len())

    def feed(self, ids: list[int]) -> np.ndarray:
        return self._call_feed(self.lib.lfm3_hg4_cache_feed, ids)


class Qwen4_35bEngine(_FeedEngine):
    name = "libqwen4_35b_hg4_engine"
    supports_prefix_snapshot = True

    def __init__(self, lib_path: Path, hg4_dir: Path, max_seq: int = 32768):
        super().__init__(248320, 2048)
        os.environ.setdefault("CLOVER_QWEN4_CTX", str(int(max_seq)))
        lib = _load_cdll(lib_path)
        lib.qwen4_hg4_init.argtypes = [ctypes.c_char_p]
        lib.qwen4_hg4_init.restype = ctypes.c_int
        lib.qwen4_hg4_cache_reset.argtypes = []
        lib.qwen4_hg4_cache_reset.restype = None
        lib.qwen4_hg4_cache_feed.argtypes = [_c_int_p, ctypes.c_int, _c_flt_p, _c_flt_p]
        lib.qwen4_hg4_cache_feed.restype = ctypes.c_int
        lib.qwen4_hg4_cache_feed_argmax.argtypes = [_c_int_p, ctypes.c_int, _c_int_p]
        lib.qwen4_hg4_cache_feed_argmax.restype = ctypes.c_int
        self._has_argmax = True
        self._has_feed_sample = False
        if hasattr(lib, "qwen4_hg4_cache_feed_sample"):
            lib.qwen4_hg4_cache_feed_sample.argtypes = [
                _c_int_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_uint64, _c_int_p
            ]
            lib.qwen4_hg4_cache_feed_sample.restype = ctypes.c_int
            self._has_feed_sample = True
        self._has_mtp_fn = False
        if hasattr(lib, "qwen4_hg4_has_mtp"):
            lib.qwen4_hg4_has_mtp.argtypes = []
            lib.qwen4_hg4_has_mtp.restype = ctypes.c_int
            self._has_mtp_fn = True
        self._has_decode_mtp = False
        if hasattr(lib, "qwen4_hg4_decode_step_mtp"):
            lib.qwen4_hg4_decode_step_mtp.argtypes = [
                ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
                _c_int_p, _c_int_p, _c_int_p,
            ]
            lib.qwen4_hg4_decode_step_mtp.restype = ctypes.c_int
            self._has_decode_mtp = True
        self._has_rollback_mtp = False
        if hasattr(lib, "qwen4_hg4_rollback_mtp_bonus"):
            lib.qwen4_hg4_rollback_mtp_bonus.argtypes = []
            lib.qwen4_hg4_rollback_mtp_bonus.restype = ctypes.c_int
            self._has_rollback_mtp = True
        self._has_prefix_snap = False
        if hasattr(lib, "qwen4_hg4_save_prefix") and hasattr(lib, "qwen4_hg4_restore_prefix"):
            lib.qwen4_hg4_save_prefix.argtypes = []
            lib.qwen4_hg4_save_prefix.restype = ctypes.c_int
            lib.qwen4_hg4_restore_prefix.argtypes = [ctypes.c_int]
            lib.qwen4_hg4_restore_prefix.restype = ctypes.c_int
            self._has_prefix_snap = True
        self._has_session_snap = False
        if hasattr(lib, "qwen4_hg4_save_session") and hasattr(lib, "qwen4_hg4_restore_session"):
            lib.qwen4_hg4_save_session.argtypes = []
            lib.qwen4_hg4_save_session.restype = ctypes.c_int
            lib.qwen4_hg4_restore_session.argtypes = [ctypes.c_int]
            lib.qwen4_hg4_restore_session.restype = ctypes.c_int
            self._has_session_snap = True
        self._has_mixed_mrope = False
        if hasattr(lib, "qwen4_hg4_cache_feed_mixed_mrope"):
            lib.qwen4_hg4_cache_feed_mixed_mrope.argtypes = [
                _c_int_p, _c_flt_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,
                _c_int_p, ctypes.c_int, ctypes.c_int, _c_int_p, _c_flt_p, _c_flt_p,
            ]
            lib.qwen4_hg4_cache_feed_mixed_mrope.restype = ctypes.c_int
            self._has_mixed_mrope = True
        self._has_mixed_sample = False
        if hasattr(lib, "qwen4_hg4_cache_feed_mixed_sample"):
            lib.qwen4_hg4_cache_feed_mixed_sample.argtypes = [
                _c_int_p, _c_flt_p, ctypes.c_int, _c_int_p, ctypes.c_int,
                ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_uint64, _c_int_p,
            ]
            lib.qwen4_hg4_cache_feed_mixed_sample.restype = ctypes.c_int
            self._has_mixed_sample = True
        self._has_get_l39 = False
        if hasattr(lib, "qwen4_hg4_get_last_hidden"):
            lib.qwen4_hg4_get_last_hidden.argtypes = [_c_flt_p]
            lib.qwen4_hg4_get_last_hidden.restype = ctypes.c_int
            self._has_get_l39 = True
        self._has_reload_lora = False
        if hasattr(lib, "qwen4_hg4_reload_conscience_lora"):
            lib.qwen4_hg4_reload_conscience_lora.argtypes = [ctypes.c_char_p, _c_flt_p]
            lib.qwen4_hg4_reload_conscience_lora.restype = ctypes.c_int
            self._has_reload_lora = True
        lib.qwen4_hg4_generate.argtypes = [
            _c_int_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, _c_int_p, _c_dbl_p, _c_dbl_p
        ]
        lib.qwen4_hg4_generate.restype = ctypes.c_int
        rc = lib.qwen4_hg4_init(str(hg4_dir).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"qwen4_hg4_init({hg4_dir}) rc={rc}")
        self.lib = lib
        self.max_seq = int(max_seq)
        self._bind_multi_slot(lib, "qwen4_hg4_multi_slot_step", "qwen4_hg4_is_gpu_resident", max_slots=32)

    def reset(self) -> None:
        self.lib.qwen4_hg4_cache_reset()

    def save_prefix(self) -> int:
        if not self._has_prefix_snap:
            return 0
        return int(self.lib.qwen4_hg4_save_prefix())

    def restore_prefix(self, prefix_len: int) -> int:
        if not self._has_prefix_snap or prefix_len <= 0:
            return 0
        return int(self.lib.qwen4_hg4_restore_prefix(int(prefix_len)))

    @property
    def supports_session_snapshot(self) -> bool:
        return bool(self._has_session_snap)

    def save_session(self) -> int:
        if not self._has_session_snap:
            return 0
        return int(self.lib.qwen4_hg4_save_session())

    def restore_session(self, session_len: int) -> int:
        if not self._has_session_snap or session_len <= 0:
            return 0
        return int(self.lib.qwen4_hg4_restore_session(int(session_len)))

    def feed_state_only(self, ids: list[int]) -> int:
        if not ids:
            return 0
        arr = (ctypes.c_int * len(ids))(*ids)
        rc = self.lib.qwen4_hg4_cache_feed(arr, len(ids), None, None)
        if rc < 0:
            raise RuntimeError(f"qwen4_hg4_cache_feed(state_only) rc={rc}")
        return int(rc)

    def feed(self, ids: list[int]) -> np.ndarray:
        return self._call_feed(self.lib.qwen4_hg4_cache_feed, ids)

    def feed_argmax(self, ids: list[int]) -> int:
        arr = (ctypes.c_int * len(ids))(*ids)
        best = ctypes.c_int(0)
        rc = self.lib.qwen4_hg4_cache_feed_argmax(arr, len(ids), ctypes.byref(best))
        if rc < 0:
            raise RuntimeError(f"qwen4_hg4_cache_feed_argmax rc={rc}")
        return int(best.value)

    def feed_sample(self, ids: list[int], temperature: float, top_p: float, seed: int = 0) -> int:
        if temperature <= 1e-5 or top_p <= 0.0:
            return self.feed_argmax(ids)
        if self._has_feed_sample:
            arr = (ctypes.c_int * len(ids))(*ids)
            chosen = ctypes.c_int(0)
            rc = self.lib.qwen4_hg4_cache_feed_sample(
                arr, len(ids), ctypes.c_float(float(temperature)), ctypes.c_float(float(top_p)),
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF), ctypes.byref(chosen),
            )
            if rc < 0:
                raise RuntimeError(f"qwen4_hg4_cache_feed_sample rc={rc}")
            return int(chosen.value)
        logits = self.feed(ids)
        return _sample(logits, temperature, top_p, np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF))

    def feed_mixed_sample(
        self,
        ids: list[int],
        soft_embeds_f32: np.ndarray,
        mrope_pos3: np.ndarray | None,
        post_rope_delta: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
    ) -> int:
        soft_c = np.ascontiguousarray(soft_embeds_f32, dtype=np.float32)
        n_soft = int(soft_c.shape[0]) if soft_c.ndim == 2 else 0
        arr_ids = (ctypes.c_int * len(ids))(*ids)
        p_soft = soft_c.ctypes.data_as(_c_flt_p) if n_soft > 0 else _c_flt_p()
        p_pos3 = _c_int_p()
        pos3_c: np.ndarray | None = None
        if mrope_pos3 is not None and mrope_pos3.size == len(ids) * 3:
            pos3_c = np.ascontiguousarray(mrope_pos3, dtype=np.int32)
            p_pos3 = pos3_c.ctypes.data_as(_c_int_p)
        chosen = ctypes.c_int(0)
        if self._has_mixed_sample:
            rc = self.lib.qwen4_hg4_cache_feed_mixed_sample(
                arr_ids, p_soft, ctypes.c_int(n_soft), p_pos3, ctypes.c_int(int(post_rope_delta)),
                ctypes.c_int(len(ids)),
                ctypes.c_float(float(temperature)), ctypes.c_float(float(top_p)),
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                ctypes.byref(chosen),
            )
            if rc < 0:
                raise RuntimeError(f"qwen4_hg4_cache_feed_mixed_sample rc={rc}")
            return int(chosen.value)
        if self._has_mixed_mrope:
            logits = np.zeros(self.vocab, dtype=np.float32)
            rc = self.lib.qwen4_hg4_cache_feed_mixed_mrope(
                arr_ids, p_soft, None, ctypes.c_int(n_soft), p_pos3, ctypes.c_int(int(post_rope_delta)),
                ctypes.c_int(len(ids)), None, None, logits.ctypes.data_as(_c_flt_p),
            )
            if rc < 0:
                raise RuntimeError(f"qwen4_hg4_cache_feed_mixed_mrope rc={rc}")
            return _sample(logits, temperature, top_p, np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF))
        safe_ids = [max(0, int(x)) for x in ids]
        return self.feed_sample(safe_ids, temperature, top_p, seed)

    def get_last_hidden(self) -> np.ndarray | None:
        if not self._has_get_l39:
            return None
        out = np.zeros(self.hidden, dtype=np.float32)
        rc = self.lib.qwen4_hg4_get_last_hidden(out.ctypes.data_as(_c_flt_p))
        if rc <= 0:
            return None
        return out

    def reload_conscience_lora(self, clv_bin_path: str) -> dict[str, Any]:
        if not self._has_reload_lora:
            return {"ok": False, "error": "qwen4_hg4_reload_conscience_lora symbol unavailable"}
        out_sc = ctypes.c_float(0.0)
        rc = int(self.lib.qwen4_hg4_reload_conscience_lora(str(clv_bin_path).encode("utf-8"), ctypes.byref(out_sc)))
        return {"ok": rc > 0, "scale": round(float(out_sc.value), 6), "path": str(clv_bin_path)}

    def has_mtp(self) -> bool:
        mtp_env = (os.environ.get("CLOVER_QWEN4_MTP") or "1").strip().lower()
        if mtp_env in ("0", "off", "false", "no", "none"):
            return False
        return bool(self._has_mtp_fn and self._has_decode_mtp and self.lib.qwen4_hg4_has_mtp())

    def decode_step_mtp(
        self, cur_tok: int, temperature: float = 0.0, top_p: float = 1.0, seed: int = 0
    ) -> list[int]:
        if self._has_decode_mtp and self.has_mtp():
            t0 = ctypes.c_int(0)
            t1 = ctypes.c_int(-1)
            n_out = ctypes.c_int(0)
            rc = self.lib.qwen4_hg4_decode_step_mtp(
                int(cur_tok),
                ctypes.c_float(float(temperature)),
                ctypes.c_float(float(top_p)),
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                ctypes.byref(t0),
                ctypes.byref(t1),
                ctypes.byref(n_out),
            )
            if rc < 0:
                raise RuntimeError(f"qwen4_hg4_decode_step_mtp rc={rc}")
            if int(n_out.value) >= 2:
                return [int(t0.value), int(t1.value)]
            return [int(t0.value)]
        return [self.feed_sample([int(cur_tok)], temperature, top_p, seed)]

    def rollback_mtp_bonus(self) -> int:
        if not self._has_rollback_mtp:
            return 0
        return int(self.lib.qwen4_hg4_rollback_mtp_bonus())


class Clover35bEngine(_FeedEngine):
    name = "libclover35b_hg4_engine"

    def __init__(self, lib_path: Path, hg4_dir: Path, max_seq: int = 32768):
        super().__init__(248320, 2048)
        lib = _load_cdll(lib_path)
        lib.clover35b_hg4_init.argtypes = [ctypes.c_char_p]
        lib.clover35b_hg4_init.restype = ctypes.c_int
        lib.clover35b_hg4_cache_reset.argtypes = []
        lib.clover35b_hg4_cache_reset.restype = None
        lib.clover35b_hg4_cache_feed.argtypes = [_c_int_p, ctypes.c_int, _c_flt_p, _c_flt_p]
        lib.clover35b_hg4_cache_feed.restype = ctypes.c_int
        if hasattr(lib, "clover35b_hg4_cache_feed_argmax"):
            lib.clover35b_hg4_cache_feed_argmax.argtypes = [_c_int_p, ctypes.c_int, _c_int_p]
            lib.clover35b_hg4_cache_feed_argmax.restype = ctypes.c_int
            self._has_argmax = True
        else:
            self._has_argmax = False
        lib.clover35b_hg4_generate.argtypes = [_c_int_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                               _c_int_p, _c_dbl_p, _c_dbl_p]
        lib.clover35b_hg4_generate.restype = ctypes.c_int
        rc = lib.clover35b_hg4_init(str(hg4_dir).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"clover35b_hg4_init({hg4_dir}) rc={rc}")
        self.lib = lib
        self.max_seq = int(max_seq)
        self._bind_multi_slot(lib, "clover35b_hg4_multi_slot_step", "clover35b_hg4_is_gpu_resident", max_slots=32)

    def reset(self) -> None:
        self.lib.clover35b_hg4_cache_reset()

    def feed(self, ids: list[int]) -> np.ndarray:
        return self._call_feed(self.lib.clover35b_hg4_cache_feed, ids)

    def feed_argmax(self, ids: list[int]) -> int:
        if self._has_argmax:
            arr = (ctypes.c_int * len(ids))(*ids)
            best = ctypes.c_int(0)
            rc = self.lib.clover35b_hg4_cache_feed_argmax(arr, len(ids), ctypes.byref(best))
            if rc < 0:
                raise RuntimeError(f"clover35b_hg4_cache_feed_argmax rc={rc}")
            return int(best.value)
        return int(np.argmax(self.feed(ids)))


class NemotronEngine(_FeedEngine):
    name = "libnemotron_hg4_engine"

    def __init__(self, lib_path: Path, hg4_dir: Path, max_seq: int = 32768):
        super().__init__(131072, 4096)
        lib = _load_cdll(lib_path)
        lib.nemo_engine_init.argtypes = [ctypes.c_char_p]
        lib.nemo_engine_init.restype = ctypes.c_int
        lib.nemo_cache_reset.argtypes = []
        lib.nemo_cache_reset.restype = None
        lib.nemo_cache_feed.argtypes = [_c_int_p, ctypes.c_int, _c_flt_p, _c_flt_p]
        lib.nemo_cache_feed.restype = ctypes.c_int
        if hasattr(lib, "nemo_cache_feed_argmax"):
            lib.nemo_cache_feed_argmax.argtypes = [_c_int_p, ctypes.c_int, _c_int_p]
            lib.nemo_cache_feed_argmax.restype = ctypes.c_int
            self._has_argmax = True
        else:
            self._has_argmax = False
        lib.nemo_generate_speculative.argtypes = [
            _c_int_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _c_int_p, _c_dbl_p, _c_dbl_p, _c_int_p, _c_int_p,
        ]
        lib.nemo_generate_speculative.restype = ctypes.c_int
        rc = lib.nemo_engine_init(str(hg4_dir).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"nemo_engine_init({hg4_dir}) rc={rc}")
        self.lib = lib
        self.max_seq = int(max_seq)
        self._bind_multi_slot(lib, "nemo_multi_slot_step", "nemo_is_gpu_resident", max_slots=16)

    def reset(self) -> None:
        self.lib.nemo_cache_reset()

    def feed(self, ids: list[int]) -> np.ndarray:
        return self._call_feed(self.lib.nemo_cache_feed, ids)

    def feed_argmax(self, ids: list[int]) -> int:
        if self._has_argmax:
            arr = (ctypes.c_int * len(ids))(*ids)
            best = ctypes.c_int(0)
            rc = self.lib.nemo_cache_feed_argmax(arr, len(ids), ctypes.byref(best))
            if rc < 0:
                raise RuntimeError(f"nemo_cache_feed_argmax rc={rc}")
            return int(best.value)
        return int(np.argmax(self.feed(ids)))

    def generate_speculative(self, prompt_ids: list[int], max_new: int, eos_id: int, draft_k: int = 2):
        """Stateless 2L-MTP lossless speculative greedy decode (resets the cache)."""
        arr = (ctypes.c_int * len(prompt_ids))(*prompt_ids)
        out = (ctypes.c_int * (max_new + 8))()
        pf, dc = ctypes.c_double(0), ctypes.c_double(0)
        acc, tot = ctypes.c_int(0), ctypes.c_int(0)
        n = self.lib.nemo_generate_speculative(arr, len(prompt_ids), int(max_new), int(eos_id), int(draft_k), out,
                                               ctypes.byref(pf), ctypes.byref(dc), ctypes.byref(acc), ctypes.byref(tot))
        if n < 0:
            raise RuntimeError(f"nemo_generate_speculative rc={n}")
        return list(out[:n]), pf.value, dc.value, acc.value, tot.value


# --------------------------------------------------------------------------------------------------------------------
# Mock engine (deterministic offline testing)
# --------------------------------------------------------------------------------------------------------------------

Responder = Callable[[str, str], str]


def _last_block(prompt_text: str) -> tuple[str, str]:
    """Return (role, text) of the last message before the generation prompt in a ChatML-like prompt."""
    body = prompt_text
    idx = body.rfind("<|im_start|>assistant")
    if idx >= 0:
        body = body[:idx]
    blocks = body.split("<|im_start|>")
    for blk in reversed(blocks):
        blk = blk.replace("<|im_end|>", "").strip()
        if not blk:
            continue
        role, _, text = blk.partition("\n")
        return role.strip(), text.strip()
    return "", ""


def default_mock_responder(model_id: str, prompt_text: str) -> str:
    """Deterministic scripted behaviour used by the offline test-suite and `--mock` mode."""
    role, text = _last_block(prompt_text)
    sys_text = prompt_text.split("<|im_end|>")[0]
    if "CLOVER_AUDITOR" in sys_text:
        return "FLAW: off-by-one in the loop bound (range(n) skips n)." if "BUG" in prompt_text else "NO_ISSUES"
    if "CLOVER_REVISE" in prompt_text and role == "user":
        return f"[{model_id}] revised answer with the flagged flaw fixed."
    if "MOCK_TOOL_RAW:" in text:
        return text.split("MOCK_TOOL_RAW:", 1)[1].strip()
    if "MOCK_LONG" in text:
        return " ".join(f"w{i}" for i in range(1500))
    if "Your previous tool call was invalid" in text:
        if "MOCK_BAD_TOOL_STUBBORN" in prompt_text and not model_id.startswith("nemotron"):
            return '<tool_call>\n{"name": "bash", "arguments": {"timeout": 5}}\n</tool_call>'
        return '<tool_call>\n{"name": "bash", "arguments": {"command": "lake build"}}\n</tool_call>'
    if "MOCK_BAD_TOOL" in text:
        if model_id.startswith("nemotron"):
            return '<tool_call>\n{"name": "bash", "arguments": {"command": "lake build"}}\n</tool_call>'
        return '<tool_call>\n{"name": "bash", "arguments": {}}\n</tool_call>'
    if "<tool_response>" in text:
        snippet = text.replace("<tool_response>", "").replace("</tool_response>", "").strip()[:60]
        return f"[{model_id}] observed tool result: {snippet}"
    if role == "user" and "MOCK_CALL_BASH" in text:
        return '<tool_call>\n{"name": "bash", "arguments": {"command": "lake build"}}\n</tool_call>'
    if "[Native C11 x-cruncher verified exact values" in text:
        return f"[{model_id}] " + text.split("[Native C11 x-cruncher verified exact values", 1)[1]
    return f"[{model_id}] {text[:80]}"


class MockEngine(EngineAdapter):
    """Char-level scripted engine with a real cache model (counts every fed token)."""

    def __init__(self, model_id: str, tokenizer: MockTokenizer, template: ChatTemplate, eos_id: int,
                 responder: Responder | None = None, supports_truncate: bool = False, max_seq: int = 1 << 20):
        self.name = f"mock:{model_id}"
        self.model_id = model_id
        self.tok = tokenizer
        self.template = template
        self.eos_id = eos_id
        self.responder = responder or default_mock_responder
        self.supports_truncate = supports_truncate
        self.vocab = tokenizer.vocab_size
        self.max_seq = max_seq
        self.state: list[int] = []
        self.total_fed = 0
        self.feed_calls = 0
        self.resets = 0
        self._plans: dict[str, list[int]] = {}

    def reset(self) -> None:
        self.state = []
        self.resets += 1

    def truncate(self, n: int) -> None:
        del self.state[n:]

    def feed(self, ids: list[int]) -> np.ndarray:
        self.state.extend(ids)
        self.total_fed += len(ids)
        self.feed_calls += 1
        marker = self.tok.encode(self.template.asst_open)
        m = len(marker)
        pos = -1
        for k in range(len(self.state) - m, -1, -1):
            if self.state[k:k + m] == marker:
                pos = k
                break
        logits = np.full(self.vocab, -10.0, dtype=np.float32)
        if pos < 0:
            logits[self.eos_id] = 10.0
            return logits
        prompt_ids = self.state[:pos + m]
        key = hashlib.sha1(np.asarray(prompt_ids, dtype=np.int64).tobytes()).hexdigest()
        plan = self._plans.get(key)
        if plan is None:
            plan = self.tok.encode(self.responder(self.model_id, self.tok.decode(prompt_ids))) + [self.eos_id]
            self._plans[key] = plan
        k = len(self.state) - (pos + m)
        nxt = plan[k] if k < len(plan) else self.eos_id
        logits[nxt] = 10.0
        return logits


# --------------------------------------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------------------------------------

def _sample(logits: np.ndarray, temperature: float, top_p: float, rng: np.random.Generator) -> int:
    if temperature <= 1e-5 or top_p <= 0.0:
        return int(np.argmax(logits))
    n = int(logits.shape[0])
    # Exact 2-stage SIMD block-max + `np.argpartition` Top-64/256 selector (<0.15 ms on 248,320 float32s vs 15 ms argsort)
    if n > 2048:
        k = 64
        bsz = 128
        n_full = (n // bsz) * bsz
        grid = logits[:n_full].reshape(-1, bsz)
        bmax = grid.max(axis=1)
        kb = min(k, bmax.shape[0])
        top_b = np.argpartition(bmax, -kb)[-kb:]
        cand_flat = grid[top_b].ravel()
        if n > n_full:
            cand_flat = np.concatenate((cand_flat, logits[n_full:]))
        sub = np.argpartition(cand_flat, -k)[-k:]
        vals = cand_flat[sub]
        body_sz = kb * bsz
        if n > n_full:
            safe_blk = np.minimum(sub // bsz, kb - 1)
            orig_idx = np.where(sub >= body_sz, n_full + (sub - body_sz), top_b[safe_blk] * bsz + (sub % bsz))
        else:
            orig_idx = top_b[sub // bsz] * bsz + (sub % bsz)
    else:
        kk = min(256, n)
        if kk < n:
            orig_idx = np.argpartition(logits, -kk)[-kk:]
            vals = logits[orig_idx]
        else:
            orig_idx = np.arange(n)
            vals = logits
    order = np.argsort(-vals)
    vals_f = vals[order].astype(np.float64)
    orig_idx = orig_idx[order]
    vals_f = (vals_f - vals_f[0]) / max(float(temperature), 1e-5)
    p = np.exp(vals_f)
    p /= p.sum()
    if 0.0 < top_p < 1.0:
        cum = np.cumsum(p)
        cut = int(np.searchsorted(cum, top_p, side="left")) + 1
        if cut < p.shape[0]:
            p = p[:cut]
            orig_idx = orig_idx[:cut]
            p /= p.sum()
    u = float(rng.random())
    pick = int(np.searchsorted(np.cumsum(p), u, side="right"))
    if pick >= orig_idx.shape[0]:
        pick = orig_idx.shape[0] - 1
    return int(orig_idx[pick])


class BackendBase:
    model_id = ""
    kind = "native"
    family = ""

    def __init__(self) -> None:
        self.stats = collections.Counter()

    def describe(self) -> dict[str, Any]:
        return {"id": self.model_id, "kind": self.kind, "family": self.family}

    def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, tool_choice: Any,
               params: GenParams) -> Iterator[tuple[str, Any]]:
        raise NotImplementedError

    def generate(self, messages, tools, tool_choice, params: GenParams) -> GenResult:
        res: GenResult | None = None
        for ev, payload in self.stream(messages, tools, tool_choice, params):
            if ev == "done":
                res = payload
        assert res is not None
        return res

    def remember_assistant(self, content: Any, tool_calls: Any, gen_ids: list[int],
                           prefix_messages: list[dict[str, Any]] | None = None) -> None:
        pass

    def _account(self, r: GenResult) -> None:
        self.stats["requests"] += 1
        self.stats["prompt_tokens"] += r.prompt_tokens
        self.stats["cached_tokens"] += r.cached_tokens
        self.stats["prefill_tokens"] += r.prefill_tokens
        self.stats["completion_tokens"] += r.completion_tokens
        self.stats["prefill_ms"] += r.prefill_ms
        self.stats["decode_ms"] += r.decode_ms


class StatefulBackend(BackendBase):
    """LCP prefix-cached incremental decoder over an `EngineAdapter`."""

    def __init__(self, model_id: str, engine: EngineAdapter, tokenizer: Any, template: ChatTemplate,
                 eos_ids: set[int], family: str, kind: str = "native", splice_capacity: int = 256):
        super().__init__()
        self.model_id = model_id
        self.engine = engine
        self.tok = tokenizer
        self.template = template
        self.eos_ids = {int(e) for e in eos_ids if e is not None and int(e) >= 0}
        self.family = family
        self.kind = kind
        self.last_cached_ids: list[int] = []
        self._saved_sys_prefix_ids: list[int] = []
        self._saved_session_scope: str | None = None
        self._saved_session_ids: list[int] = []
        self._last_logits: np.ndarray | None = None
        self._seg_cache: collections.OrderedDict[str, list[int]] = collections.OrderedDict()
        self._splice: collections.OrderedDict[str, list[int]] = collections.OrderedDict()
        self._splice_cap = splice_capacity
        # On multi-GPU servers (`CLOVER_SHARE_CPU_LOCK=0`), each backend runs on its own dedicated GPU(s)
        # without blocking sibling backends on the same node.
        self._lock = ENGINE_LOCK if os.environ.get("CLOVER_SHARE_CPU_LOCK", "1") != "0" else threading.RLock()

    def _sys_prefix_only_mode(self) -> bool:
        return (
            getattr(self, "system_prefix_cache_only", False)
            or os.environ.get("CLOVER_SYSTEM_PREFIX_CACHE_ONLY", "0") == "1"
        )

    # -- prompt construction ---------------------------------------------------------------------------------------
    def _encode_seg(self, text: str, *, cacheable: bool = True) -> list[int]:
        if not text:
            return []
        if not cacheable and self._sys_prefix_only_mode():
            return self.tok.encode(text)
        ids = self._seg_cache.get(text)
        if ids is None:
            ids = self.tok.encode(text)
            self._seg_cache[text] = ids
            if len(self._seg_cache) > 4096:
                self._seg_cache.popitem(last=False)
        else:
            self._seg_cache.move_to_end(text)
        return ids

    def build_sys_prefix_ids(self, messages, tools, tool_choice) -> list[int]:
        msgs = list(messages or [])
        n_sys = 0
        while n_sys < len(msgs) and isinstance(msgs[n_sys], dict) and msgs[n_sys].get("role") in ("system", "developer"):
            n_sys += 1
        effective_tools = None if tool_choice == "none" else tools
        if n_sys == 0 and not effective_tools:
            return []
        sys_ids: list[int] = []
        for text, _ in self.template.segments(msgs[:n_sys], tools, tool_choice):
            sys_ids.extend(self._encode_seg(text, cacheable=True))
        asst_ids = self._encode_seg(self.template.asst_open, cacheable=True)
        if asst_ids and len(sys_ids) >= len(asst_ids) and sys_ids[-len(asst_ids):] == asst_ids:
            del sys_ids[-len(asst_ids):]
        return sys_ids

    def build_prompt_ids(self, messages, tools, tool_choice) -> list[int]:
        ids: list[int] = []
        sys_only = self._sys_prefix_only_mode()
        asst_ids = self._encode_seg(self.template.asst_open, cacheable=True)
        end_ids = self._encode_seg(self.template.end, cacheable=True)
        msgs = list(messages or [])
        n_sys = 0
        while n_sys < len(msgs) and isinstance(msgs[n_sys], dict) and msgs[n_sys].get("role") in ("system", "developer"):
            n_sys += 1
        for seg_idx, (text, key) in enumerate(self.template.segments(msgs, tools, tool_choice)):
            cand = None
            if not sys_only and key is not None:
                k_scoped, _, k_plain = key.partition("|")
                cand = self._splice.get(k_scoped)
                if cand is None and k_plain:
                    cand = self._splice.get(k_plain)
            if cand is not None:
                ids.extend(asst_ids)
                ids.extend(cand)
                ids.extend(end_ids)
            else:
                ids.extend(self._encode_seg(text, cacheable=(seg_idx < n_sys)))
        return ids

    def remember_assistant(self, content: Any, tool_calls: Any, gen_ids: list[int],
                           prefix_messages: list[dict[str, Any]] | None = None) -> None:
        if not gen_ids or self._sys_prefix_only_mode():
            return
        key = assistant_signature(content, tool_calls, prefix_messages)
        with self._lock:
            self._splice[key] = list(gen_ids)
            self._splice.move_to_end(key)
            while len(self._splice) > self._splice_cap:
                self._splice.popitem(last=False)

    def _fit_context(self, messages, tools, tool_choice, max_new: int) -> list[int]:
        msgs = list(messages or [])
        while True:
            ids = self.build_prompt_ids(msgs, tools, tool_choice)
            budget = self.engine.max_seq - min(max_new, 1024) - 8
            if len(ids) <= budget:
                return ids
            n_sys = 0
            while n_sys < len(msgs) and msgs[n_sys].get("role") in ("system", "developer"):
                n_sys += 1
            if len(msgs) - n_sys <= 1:
                return ids[-budget:]
            del msgs[n_sys]

    # -- LCP prefill ------------------------------------------------------------------------------------------------
    def reset_cache(self) -> None:
        with self._lock:
            self.engine.reset()
            self.last_cached_ids = []
            self._saved_sys_prefix_ids = []
            self._saved_session_scope = None
            self._saved_session_ids = []
            self._last_logits = None
            self._splice.clear()

    def _try_restore_session_prefix(self, ids: list[int], session_scope: str | None) -> int:
        """Restore prompt-end session snapshot ONLY when `session_scope` matches & `ids` strictly extends it."""
        if not session_scope or not getattr(self.engine, "supports_session_snapshot", False):
            return 0
        s_ids = self._saved_session_ids
        s_len = len(s_ids)
        if self._saved_session_scope == session_scope and 0 < s_len < len(ids) and ids[:s_len] == s_ids:
            if self.engine.restore_session(s_len) == s_len:  # type: ignore[attr-defined]
                return s_len
        return 0

    def _finish_sys_or_session_prefill(self, ids: list[int], session_scope: str | None, start_pos: int) -> None:
        """Advance prompt-end snapshot for authenticated sessions; invalidate stale session state on overwrite."""
        if start_pos < len(self._saved_session_ids):
            self._saved_session_scope = None
            self._saved_session_ids = []
        if session_scope and getattr(self.engine, "supports_session_snapshot", False):
            if self.engine.save_session() == len(ids):  # type: ignore[attr-defined]
                self._saved_session_scope = session_scope
                self._saved_session_ids = list(ids)
        self.last_cached_ids = []
        self._last_logits = None

    def _prefill(
        self, ids: list[int], sys_prefix_ids: list[int] | None = None, session_scope: str | None = None
    ) -> tuple[np.ndarray, int, int]:
        if self._sys_prefix_only_mode():
            sess_hit = self._try_restore_session_prefix(ids, session_scope)
            if sess_hit > 0:
                suffix = ids[sess_hit:]
                logits = self.engine.feed(suffix)
                self._finish_sys_or_session_prefill(ids, session_scope, sess_hit)
                return logits, sess_hit, len(suffix)
            sys_p = sys_prefix_ids or []
            sys_len = len(sys_p) if (0 < len(sys_p) < len(ids) and ids[:len(sys_p)] == sys_p) else 0
            if getattr(self.engine, "supports_prefix_snapshot", False):
                if sys_len > 0:
                    if self._saved_sys_prefix_ids == sys_p and self.engine.restore_prefix(sys_len) == sys_len:  # type: ignore[attr-defined]
                        suffix = ids[sys_len:]
                        logits = self.engine.feed(suffix)
                        self._finish_sys_or_session_prefill(ids, session_scope, sys_len)
                        return logits, sys_len, len(suffix)
                    self.engine.reset()
                    if hasattr(self.engine, "feed_state_only"):
                        self.engine.feed_state_only(sys_p)  # type: ignore[attr-defined]
                    else:
                        self.engine.feed(sys_p)
                    if self.engine.save_prefix() == sys_len:  # type: ignore[attr-defined]
                        self._saved_sys_prefix_ids = list(sys_p)
                    suffix = ids[sys_len:]
                    logits = self.engine.feed(suffix)
                    self._finish_sys_or_session_prefill(ids, session_scope, 0)
                    return logits, 0, len(ids)
                self.engine.reset()
                logits = self.engine.feed(ids)
                self._finish_sys_or_session_prefill(ids, session_scope, 0)
                return logits, 0, len(ids)
            if self.engine.supports_truncate and sys_len > 0:
                if self.last_cached_ids == sys_p:
                    self.engine.truncate(sys_len)
                    logits = self.engine.feed(ids[sys_len:])
                    self.engine.truncate(sys_len)
                    return logits, sys_len, len(ids) - sys_len
                self.engine.reset()
                self.engine.feed(sys_p)
                self.last_cached_ids = list(sys_p)
                logits = self.engine.feed(ids[sys_len:])
                self.engine.truncate(sys_len)
                return logits, 0, len(ids)
            self.engine.reset()
            self.last_cached_ids = []
            self._last_logits = None
            return self.engine.feed(ids), 0, len(ids)

        cached = self.last_cached_ids
        if cached and cached == ids and self._last_logits is not None:
            return self._last_logits.copy(), len(ids), 0
        lcp = 0
        lim = min(len(cached), len(ids) - 1)
        while lcp < lim and cached[lcp] == ids[lcp]:
            lcp += 1
        if self.engine.supports_truncate:
            if lcp < len(cached):
                self.engine.truncate(lcp)
                del cached[lcp:]
        elif lcp < len(cached) or not cached:
            # recurrent GDN / Mamba state cannot roll back: only strict extensions reuse the cache
            self.engine.reset()
            cached.clear()
            lcp = 0
        suffix = ids[lcp:]
        logits = self.engine.feed(suffix)
        cached.extend(suffix)
        self._last_logits = logits
        return logits, lcp, len(suffix)

    def _prefill_greedy(
        self, ids: list[int], sys_prefix_ids: list[int] | None = None, session_scope: str | None = None
    ) -> tuple[int, int, int]:
        if self._sys_prefix_only_mode():
            sess_hit = self._try_restore_session_prefix(ids, session_scope)
            if sess_hit > 0:
                suffix = ids[sess_hit:]
                tok0 = int(self.engine.feed_argmax(suffix))  # type: ignore[attr-defined]
                self._finish_sys_or_session_prefill(ids, session_scope, sess_hit)
                return tok0, sess_hit, len(suffix)
            sys_p = sys_prefix_ids or []
            sys_len = len(sys_p) if (0 < len(sys_p) < len(ids) and ids[:len(sys_p)] == sys_p) else 0
            if getattr(self.engine, "supports_prefix_snapshot", False):
                if sys_len > 0:
                    if self._saved_sys_prefix_ids == sys_p and self.engine.restore_prefix(sys_len) == sys_len:  # type: ignore[attr-defined]
                        suffix = ids[sys_len:]
                        tok0 = int(self.engine.feed_argmax(suffix))  # type: ignore[attr-defined]
                        self._finish_sys_or_session_prefill(ids, session_scope, sys_len)
                        return tok0, sys_len, len(suffix)
                    self.engine.reset()
                    if hasattr(self.engine, "feed_state_only"):
                        self.engine.feed_state_only(sys_p)  # type: ignore[attr-defined]
                    else:
                        self.engine.feed(sys_p)
                    if self.engine.save_prefix() == sys_len:  # type: ignore[attr-defined]
                        self._saved_sys_prefix_ids = list(sys_p)
                    suffix = ids[sys_len:]
                    tok0 = int(self.engine.feed_argmax(suffix))  # type: ignore[attr-defined]
                    self._finish_sys_or_session_prefill(ids, session_scope, 0)
                    return tok0, 0, len(ids)
                self.engine.reset()
                tok0 = int(self.engine.feed_argmax(ids))  # type: ignore[attr-defined]
                self._finish_sys_or_session_prefill(ids, session_scope, 0)
                return tok0, 0, len(ids)
            if self.engine.supports_truncate and sys_len > 0:
                if self.last_cached_ids == sys_p:
                    self.engine.truncate(sys_len)
                    tok0 = int(self.engine.feed_argmax(ids[sys_len:]))  # type: ignore[attr-defined]
                    return tok0, sys_len, len(ids) - sys_len
                self.engine.reset()
                self.engine.feed(sys_p)
                self.last_cached_ids = list(sys_p)
                tok0 = int(self.engine.feed_argmax(ids[sys_len:]))  # type: ignore[attr-defined]
                return tok0, 0, len(ids)
            self.engine.reset()
            self.last_cached_ids = []
            self._last_logits = None
            return int(self.engine.feed_argmax(ids)), 0, len(ids)  # type: ignore[attr-defined]

        cached = self.last_cached_ids
        if cached and cached == ids and self._last_logits is not None:
            return int(np.argmax(self._last_logits)), len(ids), 0
        lcp = 0
        lim = min(len(cached), len(ids) - 1)
        while lcp < lim and cached[lcp] == ids[lcp]:
            lcp += 1
        if self.engine.supports_truncate:
            if lcp < len(cached):
                self.engine.truncate(lcp)
                del cached[lcp:]
        elif lcp < len(cached) or not cached:
            self.engine.reset()
            cached.clear()
            lcp = 0
        suffix = ids[lcp:]
        tok0 = int(self.engine.feed_argmax(suffix))  # type: ignore[attr-defined]
        cached.extend(suffix)
        self._last_logits = None
        return tok0, lcp, len(suffix)

    def _prefill_sample(
        self, ids: list[int], temperature: float, top_p: float, seed: int,
        sys_prefix_ids: list[int] | None = None, session_scope: str | None = None,
    ) -> tuple[int, int, int]:
        if self._sys_prefix_only_mode():
            sess_hit = self._try_restore_session_prefix(ids, session_scope)
            if sess_hit > 0:
                suffix = ids[sess_hit:]
                tok0 = int(self.engine.feed_sample(suffix, temperature, top_p, seed))  # type: ignore[attr-defined]
                self._finish_sys_or_session_prefill(ids, session_scope, sess_hit)
                return tok0, sess_hit, len(suffix)
            sys_p = sys_prefix_ids or []
            sys_len = len(sys_p) if (0 < len(sys_p) < len(ids) and ids[:len(sys_p)] == sys_p) else 0
            if getattr(self.engine, "supports_prefix_snapshot", False):
                if sys_len > 0:
                    if self._saved_sys_prefix_ids == sys_p and self.engine.restore_prefix(sys_len) == sys_len:  # type: ignore[attr-defined]
                        suffix = ids[sys_len:]
                        tok0 = int(self.engine.feed_sample(suffix, temperature, top_p, seed))  # type: ignore[attr-defined]
                        self._finish_sys_or_session_prefill(ids, session_scope, sys_len)
                        return tok0, sys_len, len(suffix)
                    self.engine.reset()
                    if hasattr(self.engine, "feed_state_only"):
                        self.engine.feed_state_only(sys_p)  # type: ignore[attr-defined]
                    else:
                        self.engine.feed(sys_p)
                    if self.engine.save_prefix() == sys_len:  # type: ignore[attr-defined]
                        self._saved_sys_prefix_ids = list(sys_p)
                    suffix = ids[sys_len:]
                    tok0 = int(self.engine.feed_sample(suffix, temperature, top_p, seed))  # type: ignore[attr-defined]
                    self._finish_sys_or_session_prefill(ids, session_scope, 0)
                    return tok0, 0, len(ids)
                self.engine.reset()
                tok0 = int(self.engine.feed_sample(ids, temperature, top_p, seed))  # type: ignore[attr-defined]
                self._finish_sys_or_session_prefill(ids, session_scope, 0)
                return tok0, 0, len(ids)
            if self.engine.supports_truncate and sys_len > 0:
                if self.last_cached_ids == sys_p:
                    self.engine.truncate(sys_len)
                    tok0 = int(self.engine.feed_sample(ids[sys_len:], temperature, top_p, seed))  # type: ignore[attr-defined]
                    return tok0, sys_len, len(ids) - sys_len
                self.engine.reset()
                self.engine.feed(sys_p)
                self.last_cached_ids = list(sys_p)
                tok0 = int(self.engine.feed_sample(ids[sys_len:], temperature, top_p, seed))  # type: ignore[attr-defined]
                return tok0, 0, len(ids)
            self.engine.reset()
            self.last_cached_ids = []
            self._last_logits = None
            return int(self.engine.feed_sample(ids, temperature, top_p, seed)), 0, len(ids)  # type: ignore[attr-defined]

        cached = self.last_cached_ids
        if cached and cached == ids and self._last_logits is not None:
            return _sample(self._last_logits, temperature, top_p, np.random.default_rng(seed)), len(ids), 0
        lcp = 0
        lim = min(len(cached), len(ids) - 1)
        while lcp < lim and cached[lcp] == ids[lcp]:
            lcp += 1
        if self.engine.supports_truncate:
            if lcp < len(cached):
                self.engine.truncate(lcp)
                del cached[lcp:]
        elif lcp < len(cached) or not cached:
            self.engine.reset()
            cached.clear()
            lcp = 0
        suffix = ids[lcp:]
        tok0 = int(self.engine.feed_sample(suffix, temperature, top_p, seed))  # type: ignore[attr-defined]
        cached.extend(suffix)
        self._last_logits = None
        return tok0, lcp, len(suffix)

    @staticmethod
    def _needs_host_logits(params: GenParams) -> bool:
        return bool(
            getattr(params, "logit_processor", None) is not None
            or getattr(params, "logit_bias", None)
            or float(getattr(params, "repetition_penalty", 1.0) or 1.0) != 1.0
            or float(getattr(params, "frequency_penalty", 0.0) or 0.0) != 0.0
            or float(getattr(params, "presence_penalty", 0.0) or 0.0) != 0.0
        )

    def stream(self, messages, tools, tool_choice, params: GenParams) -> Iterator[tuple[str, Any]]:
        with self._lock:
            ids = self._fit_context(messages, tools, tool_choice, params.max_tokens)
            sys_only = self._sys_prefix_only_mode()
            sys_prefix_ids = self.build_sys_prefix_ids(messages, tools, tool_choice) if sys_only else None
            max_new = max(1, min(int(params.max_tokens), self.engine.max_seq - len(ids) - 1))
            needs_host = self._needs_host_logits(params)
            is_greedy = (params.temperature <= 1e-5 or params.top_p <= 0.0)
            use_fast_argmax = (not needs_host and is_greedy and hasattr(self.engine, "feed_argmax"))
            use_gpu_sample = (not needs_host and not is_greedy and hasattr(self.engine, "feed_sample"))
            base_seed = int(params.seed) if params.seed else (time.time_ns() & 0x7FFFFFFFFFFFFFFF)
            mtp_max_temp = float(os.environ.get("CLOVER_QWEN4_MTP_MAX_TEMP", "0.75"))
            use_mtp_decode = bool(
                (use_fast_argmax or (use_gpu_sample and params.temperature <= mtp_max_temp))
                and hasattr(self.engine, "has_mtp")
                and self.engine.has_mtp()  # type: ignore[attr-defined]
                and hasattr(self.engine, "decode_step_mtp")
            )
            t0 = time.perf_counter()
            pending_toks: collections.deque[int] = collections.deque()
            try:
                if use_fast_argmax:
                    tok0, lcp, n_fed = self._prefill_greedy(ids, sys_prefix_ids, params.session_scope)
                    pending_toks.append(tok0)
                    logits = None
                elif use_gpu_sample:
                    tok0, lcp, n_fed = self._prefill_sample(
                        ids, params.temperature, params.top_p, base_seed, sys_prefix_ids, params.session_scope
                    )
                    pending_toks.append(tok0)
                    logits = None
                else:
                    logits, lcp, n_fed = self._prefill(ids, sys_prefix_ids, params.session_scope)
            except Exception:
                self.last_cached_ids = []
                self._saved_session_scope = None
                self._saved_session_ids = []
                self._last_logits = None
                raise
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            res = GenResult(model=self.model_id, prompt_tokens=len(ids), cached_tokens=lcp, prefill_tokens=n_fed,
                            prefill_ms=prefill_ms, backend_kind=self.kind)
            rng = np.random.default_rng(int(params.seed or 0))
            stops = [s for s in (params.stop or []) if s]
            markers = list(self.template.stop_markers)
            hold = max([len(s) for s in stops + markers] + [1]) - 1
            gen: list[int] = []
            text = ""
            confirmed_text = ""
            confirmed_tok_idx = 0
            emitted = 0
            finish = "length"
            splice_ok = True
            mtp_drafted = 0
            mtp_accepted = 0
            t1 = time.perf_counter()
            while len(gen) < max_new:
                if use_fast_argmax or use_gpu_sample:
                    tok = pending_toks.popleft()
                else:
                    tok = _sample(logits, params.temperature, params.top_p, rng)  # type: ignore[arg-type]
                if tok in self.eos_ids:
                    if pending_toks and hasattr(self.engine, "rollback_mtp_bonus"):
                        self.engine.rollback_mtp_bonus()  # type: ignore[attr-defined]
                        if not sys_only and self.last_cached_ids:
                            self.last_cached_ids.pop()
                        pending_toks.clear()
                    finish = "stop"
                    break
                gen.append(tok)
                if len(gen) - confirmed_tok_idx >= 24:
                    head_s = self.tok.decode(gen[confirmed_tok_idx:-8])
                    if not head_s.endswith("\ufffd"):
                        confirmed_text += head_s
                        confirmed_tok_idx = len(gen) - 8
                text = confirmed_text + self.tok.decode(gen[confirmed_tok_idx:])
                cut = -1
                for s in markers + stops:
                    k = text.find(s, max(0, emitted - len(s)))
                    if k >= 0 and (cut < 0 or k < cut):
                        cut = k
                if cut >= 0:
                    if pending_toks and hasattr(self.engine, "rollback_mtp_bonus"):
                        self.engine.rollback_mtp_bonus()  # type: ignore[attr-defined]
                        if not sys_only and self.last_cached_ids:
                            self.last_cached_ids.pop()
                        pending_toks.clear()
                    if cut > emitted:
                        yield "delta", text[emitted:cut]
                    text = text[:cut]
                    emitted = cut
                    finish = "stop"
                    splice_ok = False
                    break
                safe = len(text) - hold
                if text.endswith("\ufffd"):
                    safe = min(safe, len(text) - 1)
                if safe > emitted:
                    yield "delta", text[emitted:safe]
                    emitted = safe
                if len(gen) >= max_new:
                    if pending_toks and hasattr(self.engine, "rollback_mtp_bonus"):
                        self.engine.rollback_mtp_bonus()  # type: ignore[attr-defined]
                        if not sys_only and self.last_cached_ids:
                            self.last_cached_ids.pop()
                        pending_toks.clear()
                    break
                if pending_toks:
                    # Bonus token from an accepted 2-token MTP step is already verified & ready!
                    continue
                step_seed = (base_seed + len(gen)) & 0xFFFFFFFFFFFFFFFF
                if use_mtp_decode and (max_new - len(gen)) >= 2:
                    step_temp = 0.0 if use_fast_argmax else params.temperature
                    step_out = list(self.engine.decode_step_mtp(tok, step_temp, params.top_p, step_seed))  # type: ignore[attr-defined]
                    mtp_drafted += 1
                    if len(step_out) >= 2:
                        mtp_accepted += 1
                        if not sys_only:
                            self.last_cached_ids.extend([tok, step_out[0]])
                    else:
                        if not sys_only:
                            self.last_cached_ids.append(tok)
                    self._last_logits = None
                    pending_toks.extend(step_out)
                elif use_fast_argmax:
                    nxt_tok = int(self.engine.feed_argmax([tok]))  # type: ignore[attr-defined]
                    if not sys_only:
                        self.last_cached_ids.append(tok)
                    self._last_logits = None
                    pending_toks.append(nxt_tok)
                elif use_gpu_sample:
                    nxt_tok = int(self.engine.feed_sample([tok], params.temperature, params.top_p, step_seed))  # type: ignore[attr-defined]
                    if not sys_only:
                        self.last_cached_ids.append(tok)
                    self._last_logits = None
                    pending_toks.append(nxt_tok)
                else:
                    logits = self.engine.feed([tok])
                    if not sys_only:
                        self.last_cached_ids.append(tok)
                    self._last_logits = logits
            if sys_only and self.engine.supports_truncate and sys_prefix_ids:
                if self.last_cached_ids == sys_prefix_ids and len(sys_prefix_ids) < len(ids):
                    self.engine.truncate(len(sys_prefix_ids))
            if len(text) > emitted:
                tail = text[emitted:].replace("\ufffd", "")
                if tail:
                    yield "delta", tail
            res.text = text
            res.finish_reason = finish
            res.completion_tokens = len(gen)
            res.decode_ms = (time.perf_counter() - t1) * 1000.0
            res.gen_ids = [] if sys_only else (list(gen) if splice_ok else [])
            if mtp_drafted > 0:
                res.extra["mtp_drafted"] = mtp_drafted
                res.extra["mtp_accepted"] = mtp_accepted
            if hasattr(self.engine, "get_last_hidden"):
                try:
                    l39_vec = self.engine.get_last_hidden()  # type: ignore[attr-defined]
                    if isinstance(l39_vec, np.ndarray) and l39_vec.size == 2048 and np.all(np.isfinite(l39_vec)):
                        l39_rms = float(np.sqrt(np.mean(l39_vec.astype(np.float64) ** 2)))
                        if l39_rms > 1e-8:
                            import base64 as _b64
                            res.extra["l39_out_f16_b64"] = _b64.b64encode(
                                l39_vec.astype(np.float16).tobytes()
                            ).decode("ascii")
                            res.extra["l39_rms"] = round(l39_rms, 5)
                except Exception:
                    pass
            self._account(res)
            yield "done", res

    def supports_multi_slot(self) -> bool:
        if getattr(self.engine, "_slotted_fn", "unset") is None:
            return False
        if not getattr(self.engine, "_has_multi_slot", True):
            return False
        return hasattr(self.engine, "generate_multi_slot")

    def generate_batch(
        self,
        items: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None, Any, GenParams]],
    ) -> list[GenResult]:
        """Club `B` independent user requests into ONE slot-isolated shared-weight forward batch."""
        if not items:
            return []
        if len(items) == 1 or not self.supports_multi_slot():
            return [self.generate(m, t, tc, p) for m, t, tc, p in items]

        B_users = len(items)
        with self._lock:
            prompt_ids_list: list[list[int]] = []
            max_new_list: list[int] = []
            for msgs, tools, tc, params in items:
                p_ids = self._fit_context(msgs, tools, tc, params.max_tokens)
                m_new = max(1, min(int(params.max_tokens), self.engine.max_seq - len(p_ids) - 1))
                prompt_ids_list.append(p_ids)
                max_new_list.append(m_new)

            need_stride = max(len(p) + m + 1 for p, m in zip(prompt_ids_list, max_new_list))
            max_slots_fit = self.engine.max_seq // max(1, need_stride)
            if max_slots_fit < 2:
                return [self.generate(m, t, tc, p) for m, t, tc, p in items]

            gen_lists: list[list[int]] = []
            batch_metas: list[dict[str, Any]] = []
            for s_off in range(0, B_users, max_slots_fit):
                sub_p = prompt_ids_list[s_off : s_off + max_slots_fit]
                sub_m = max_new_list[s_off : s_off + max_slots_fit]
                sub_gen, sub_meta = self.engine.generate_multi_slot(  # type: ignore[attr-defined]
                    sub_p, sub_m, self.eos_ids
                )
                gen_lists.extend(sub_gen)
                batch_metas.extend([sub_meta] * len(sub_gen))

            self.last_cached_ids = []
            self._last_logits = None

            markers = list(self.template.stop_markers)
            out_results: list[GenResult] = []
            for u, ((_, _, _, params), p_ids, gen, m_new, bmeta) in enumerate(
                zip(items, prompt_ids_list, gen_lists, max_new_list, batch_metas)
            ):
                n_in_sub = max(1, int(bmeta.get("n_users", 1)))
                pf_share = float(bmeta.get("prefill_ms", 0.0)) / n_in_sub
                dc_share = float(bmeta.get("decode_ms", 0.0)) / n_in_sub
                stops = [s for s in (params.stop or []) if s]
                text = self.tok.decode(gen).replace("\ufffd", "")
                finish = "length" if len(gen) >= m_new else "stop"
                splice_ok = True
                cut = -1
                for s in markers + stops:
                    k = text.find(s)
                    if k >= 0 and (cut < 0 or k < cut):
                        cut = k
                if cut >= 0:
                    text = text[:cut]
                    finish = "stop"
                    splice_ok = False
                r = GenResult(
                    model=self.model_id,
                    text=text,
                    finish_reason=finish,
                    prompt_tokens=len(p_ids),
                    cached_tokens=0,
                    prefill_tokens=len(p_ids),
                    completion_tokens=len(gen),
                    prefill_ms=pf_share,
                    decode_ms=dc_share,
                    gen_ids=list(gen) if splice_ok else [],
                    backend_kind=self.kind,
                    extra={"multi_slot_batch": bmeta, "slot_id": u},
                )
                self._account(r)
                out_results.append(r)
            return out_results


class Qwen4Backend(StatefulBackend):
    """Stateful Qwen4 backend using `encoding_qwen4.Qwen4ChatEncoder` with System+Tools-ONLY GPU prefix snapshot,
    native `vision_encoder.hg8` + Thalamic `L0_in` soft-embedding prefill, 3D Interleaved `M-RoPE`, & 32-slot clubbing."""
    system_prefix_cache_only = True
    _tls = threading.local()

    def _resolve_effort(self, params: GenParams | None = None) -> str:
        raw = ""
        if params is not None and params.reasoning_effort:
            raw = str(params.reasoning_effort).strip().lower()
        if not raw:
            tls_eff = getattr(self._tls, "effort", "")
            if tls_eff:
                raw = str(tls_eff).strip().lower()
        if not raw:
            raw = (os.environ.get("CLOVER_QWEN4_REASONING_EFFORT") or "off").strip().lower()
        if raw in ("medium", "auto", "on", "true", "1"):
            return "low"
        if raw in ("off", "low", "high", "xhigh"):
            return raw
        return "off"

    def reload_conscience_lora(self, clv_bin_path: str) -> dict[str, Any]:
        with self._lock:
            if hasattr(self.engine, "reload_conscience_lora"):
                return self.engine.reload_conscience_lora(clv_bin_path)  # type: ignore[attr-defined]
            return {"ok": False, "error": "engine lacks reload_conscience_lora"}

    @staticmethod
    def _invoke_local_sense_vision_hg8(image_b64: str) -> dict[str, Any] | None:
        """Encode `image_b64` through GPU 2's co-trained `Qwen4` `vision_encoder.hg8` (`:8794`)."""
        import urllib.request
        sense_port = int(os.environ.get("CLOVER_LOCAL_SENSE_PORT") or "8794")
        sense_key = (os.environ.get("CLOVER_SENSE_API_KEY") or "").strip()
        if not sense_key:
            for kp in ("/root/.clover/sense_key", os.path.expanduser("~/.clover/sense_key")):
                if os.path.isfile(kp):
                    try:
                        sense_key = open(kp, "r", encoding="utf-8").read().strip()
                        break
                    except Exception:
                        pass
        body = json.dumps({"op": "encode_qwen4_vision", "payload": {"image_base64": image_b64}}).encode("utf-8")
        hdrs = {"Content-Type": "application/json"}
        if sense_key:
            hdrs["X-Clover-Sense-Key"] = sense_key
            hdrs["Authorization"] = f"Bearer {sense_key}"
        req = urllib.request.Request(f"http://127.0.0.1:{sense_port}/sense", data=body, headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                out = json.loads(resp.read().decode("utf-8"))
                if isinstance(out, dict) and out.get("ok") and out.get("states_f16_b64"):
                    return out
        except Exception:
            return None
        return None

    @staticmethod
    def _decode_packet_states(pkt: dict[str, Any]) -> np.ndarray | None:
        import base64 as _b64
        b64_f16 = pkt.get("states_f16_b64")
        b64_f32 = pkt.get("states_f32_b64")
        if isinstance(b64_f16, str) and b64_f16:
            arr = np.frombuffer(_b64.b64decode(b64_f16), dtype=np.float16).astype(np.float32)
        elif isinstance(b64_f32, str) and b64_f32:
            arr = np.frombuffer(_b64.b64decode(b64_f32), dtype=np.float32).copy()
        else:
            return None
        if arr.size == 0 or arr.size % 2048 != 0 or not np.all(np.isfinite(arr)):
            return None
        return np.ascontiguousarray(arr.reshape(-1, 2048), dtype=np.float32)

    def _prepare_multimodal_and_l0(
        self, messages: list[dict[str, Any]], tools: Any, tool_choice: Any, params: GenParams
    ) -> tuple[list[int], np.ndarray, np.ndarray | None, int, int] | None:
        """Build `(expanded_ids, soft_embeds_f32, mrope_pos3, post_rope_delta, n_soft)` when images or L0 packets exist."""
        enc = getattr(self.tok, "chat_encoder", None)
        if enc is None:
            return None

        raw_img_b64s: list[str] = []
        norm_msgs: list[dict[str, Any]] = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user")
            if role == "developer":
                role = "system"
            elif role == "function":
                role = "tool"
            raw_c = m.get("content")
            if role == "user" and isinstance(raw_c, list):
                parts_out: list[dict[str, Any]] = []
                for p in raw_c:
                    if isinstance(p, dict):
                        ptype = str(p.get("type") or "")
                        if ptype in ("text", "input_text"):
                            parts_out.append({"type": "text", "text": str(p.get("text") or "")})
                        elif ptype in ("image_url", "image"):
                            url_s = ""
                            if isinstance(p.get("image_url"), dict):
                                url_s = str(p["image_url"].get("url") or "")
                            elif isinstance(p.get("image"), str):
                                url_s = str(p["image"])
                            b64_s = url_s.split("base64,", 1)[1].strip() if "base64," in url_s else url_s.strip()
                            if b64_s:
                                raw_img_b64s.append(b64_s)
                                parts_out.append({"type": "image", "image": f"img_{len(raw_img_b64s) - 1}"})
                    elif isinstance(p, str):
                        parts_out.append({"type": "text", "text": p})
                cm: dict[str, Any] = {"role": role, "content": parts_out if parts_out else ""}
            else:
                cm = {"role": role, "content": _content_text(raw_c)}
            if role == "assistant" and m.get("tool_calls"):
                cm["tool_calls"] = m["tool_calls"]
            if role == "tool" and m.get("tool_call_id"):
                cm["tool_call_id"] = str(m["tool_call_id"])
            norm_msgs.append(cm)

        l0_pkts = [p for p in (params.l0_packets or []) if isinstance(p, dict)]
        if not raw_img_b64s and not l0_pkts:
            return None

        # Partition `l0_pkts` into pre-encoded `qwen4_vision_hg8` packets (matched to `<|image_pad|>`)
        # vs auxiliary Thalamic `L0_in` packets (`spoke1`, `spoke3`, `spoke4` focal zoom)!
        pre_vis_pkts: list[dict[str, Any]] = []
        aux_pkts: list[dict[str, Any]] = []
        for pkt in l0_pkts:
            mod_id = str(pkt.get("modality_id") or "")
            if mod_id == "qwen4_vision_hg8" and raw_img_b64s and len(pre_vis_pkts) < len(raw_img_b64s):
                pre_vis_pkts.append(pkt)
            else:
                aux_pkts.append(pkt)

        vis_encoded: list[tuple[np.ndarray, tuple[int, int, int]]] = []
        for idx_im, b64_im in enumerate(raw_img_b64s):
            pkt_use = pre_vis_pkts[idx_im] if idx_im < len(pre_vis_pkts) else self._invoke_local_sense_vision_hg8(b64_im)
            if pkt_use is None:
                continue
            st_arr = self._decode_packet_states(pkt_use)
            if st_arr is None:
                continue
            g_raw = pkt_use.get("grid_thw") or [1, int(round(np.sqrt(st_arr.shape[0]))) * 2, int(round(np.sqrt(st_arr.shape[0]))) * 2]
            gt, gh, gw = int(g_raw[0]), int(g_raw[1]), int(g_raw[2])
            vis_encoded.append((st_arr, (gt, max(2, gh), max(2, gw))))

        # If `qwen4_vision_hg8` packets were passed WITHOUT `image_url` blocks in `messages`, inject `<|vision_start|><|image_pad|><|vision_end|>`
        extra_vis_pkts = [p for p in aux_pkts if str(p.get("modality_id") or "") == "qwen4_vision_hg8"]
        if extra_vis_pkts:
            aux_pkts = [p for p in aux_pkts if str(p.get("modality_id") or "") != "qwen4_vision_hg8"]
            for ep in extra_vis_pkts:
                st_arr = self._decode_packet_states(ep)
                if st_arr is not None:
                    g_raw = ep.get("grid_thw") or [1, int(round(np.sqrt(st_arr.shape[0]))) * 2, int(round(np.sqrt(st_arr.shape[0]))) * 2]
                    vis_encoded.append((st_arr, (int(g_raw[0]), max(2, int(g_raw[1])), max(2, int(g_raw[2])))))
                    # Prepend image placeholder to last user message
                    for nm in reversed(norm_msgs):
                        if nm.get("role") == "user":
                            cur_c = nm.get("content")
                            if isinstance(cur_c, list):
                                cur_c.insert(0, {"type": "image", "image": f"ext_{len(vis_encoded)}"})
                            else:
                                nm["content"] = [{"type": "image", "image": f"ext_{len(vis_encoded)}"}, {"type": "text", "text": str(cur_c or "")}]
                            break

        if not vis_encoded and not aux_pkts:
            return None

        effort = self._resolve_effort(params)
        effective_tools = None if tool_choice == "none" else tools
        base_ids = list(
            enc.render_tokens(
                norm_msgs,
                tools=effective_tools,
                add_generation_prompt=True,
                reasoning_effort=effort,
            )
        )

        img_pad_id = int(self.tok.token_to_id("<|image_pad|>") or 248056)
        vis_start_id = int(self.tok.token_to_id("<|vision_start|>") or 248053)
        vis_end_id = int(self.tok.token_to_id("<|vision_end|>") or 248054)
        aud_start_id = int(self.tok.token_to_id("<|audio_start|>") or vis_start_id)
        aud_end_id = int(self.tok.token_to_id("<|audio_end|>") or vis_end_id)
        im_end_id = int(self.tok.token_to_id("<|im_end|>") or 248046)

        # Locate the last user `<|im_end|>` so auxiliary Thalamic `L0_in` packets splice cleanly inside the user turn
        last_user_end = -1
        for k in range(len(base_ids) - 1, -1, -1):
            if base_ids[k] == im_end_id:
                last_user_end = k
                break

        soft_rows: list[np.ndarray] = []
        total_soft = 0
        out_ids: list[int] = []
        pos3_rows: list[tuple[int, int, int]] = []
        rope_cur = 0
        vis_cursor = 0

        def _append_1d_tok(tid: int) -> None:
            nonlocal rope_cur
            out_ids.append(int(tid))
            pos3_rows.append((rope_cur, rope_cur, rope_cur))
            rope_cur += 1

        def _append_aux_packets() -> None:
            nonlocal rope_cur, total_soft
            for apkt in aux_pkts:
                st_a = self._decode_packet_states(apkt)
                if st_a is None:
                    continue
                if st_a.shape[0] > 256:
                    st_a = st_a[:256]
                if total_soft + st_a.shape[0] > 4096:
                    break
                mod_a = str(apkt.get("modality_id") or "")
                is_vis_spoke = ("vl" in mod_a or "vision" in mod_a or "spoke4" in mod_a)
                _append_1d_tok(vis_start_id if is_vis_spoke else aud_start_id)
                g_a = apkt.get("grid_thw")
                if is_vis_spoke and isinstance(g_a, (list, tuple)) and len(g_a) == 3 and (int(g_a[1]) // 2) * (int(g_a[2]) // 2) == st_a.shape[0]:
                    hm, wm = int(g_a[1]) // 2, int(g_a[2]) // 2
                    for r_i in range(hm):
                        for c_i in range(wm):
                            out_ids.append(-1 - total_soft)
                            pos3_rows.append((rope_cur, rope_cur + r_i, rope_cur + c_i))
                            total_soft += 1
                    soft_rows.append(st_a)
                    rope_cur += max(hm, wm)
                else:
                    for _ in range(st_a.shape[0]):
                        out_ids.append(-1 - total_soft)
                        pos3_rows.append((rope_cur, rope_cur, rope_cur))
                        total_soft += 1
                        rope_cur += 1
                    soft_rows.append(st_a)
                _append_1d_tok(vis_end_id if is_vis_spoke else aud_end_id)

        for idx_t, tid in enumerate(base_ids):
            if idx_t == last_user_end and aux_pkts:
                _append_aux_packets()
            if tid == img_pad_id and vis_cursor < len(vis_encoded):
                st_v, (gt, gh, gw) = vis_encoded[vis_cursor]
                vis_cursor += 1
                hm, wm = max(1, gh // 2), max(1, gw // 2)
                n_v = st_v.shape[0]
                if total_soft + n_v <= 4096:
                    if gt * hm * wm == n_v:
                        for t_f in range(gt):
                            for r_i in range(hm):
                                for c_i in range(wm):
                                    out_ids.append(-1 - total_soft)
                                    pos3_rows.append((rope_cur + t_f, rope_cur + r_i, rope_cur + c_i))
                                    total_soft += 1
                        rope_cur += max(gt, hm, wm)
                    else:
                        for _ in range(n_v):
                            out_ids.append(-1 - total_soft)
                            pos3_rows.append((rope_cur, rope_cur, rope_cur))
                            total_soft += 1
                            rope_cur += 1
                    soft_rows.append(st_v)
                    continue
            _append_1d_tok(tid)

        if total_soft == 0 or not soft_rows:
            return None
        soft_cat = np.concatenate(soft_rows, axis=0).astype(np.float32, copy=False)
        pos3_arr = np.asarray(pos3_rows, dtype=np.int32)
        post_rope_delta = int(rope_cur - len(out_ids))
        return out_ids, soft_cat, pos3_arr, post_rope_delta, total_soft

    def build_sys_prefix_ids(self, messages, tools, tool_choice, effort_override: str | None = None) -> list[int]:
        enc = getattr(self.tok, "chat_encoder", None)
        if enc is None:
            return super().build_sys_prefix_ids(messages, tools, tool_choice)
        msgs = list(messages or [])
        n_sys = 0
        while n_sys < len(msgs) and isinstance(msgs[n_sys], dict) and msgs[n_sys].get("role") in ("system", "developer"):
            n_sys += 1
        effective_tools = None if tool_choice == "none" else tools
        if n_sys == 0 and not effective_tools:
            return []
        norm_sys: list[dict[str, Any]] = []
        for m in msgs[:n_sys]:
            norm_sys.append({"role": "system", "content": _content_text(m.get("content"))})
        effort = effort_override or self._resolve_effort(None)
        try:
            return list(
                enc.render_tokens(
                    norm_sys,
                    tools=effective_tools,
                    add_generation_prompt=False,
                    reasoning_effort=effort,
                )
            )
        except Exception:
            return super().build_sys_prefix_ids(messages, tools, tool_choice)

    def build_prompt_ids(self, messages, tools, tool_choice, effort_override: str | None = None) -> list[int]:
        enc = getattr(self.tok, "chat_encoder", None)
        if enc is None:
            return super().build_prompt_ids(messages, tools, tool_choice)
        effort = effort_override or self._resolve_effort(None)
        norm_msgs: list[dict[str, Any]] = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user")
            if role == "developer":
                role = "system"
            elif role == "function":
                role = "tool"
            cm: dict[str, Any] = {"role": role, "content": _content_text(m.get("content"))}
            if role == "assistant" and m.get("tool_calls"):
                cm["tool_calls"] = m["tool_calls"]
            if role == "tool" and m.get("tool_call_id"):
                cm["tool_call_id"] = str(m["tool_call_id"])
            norm_msgs.append(cm)
        effective_tools = None if tool_choice == "none" else tools
        try:
            return list(
                enc.render_tokens(
                    norm_msgs,
                    tools=effective_tools,
                    add_generation_prompt=True,
                    reasoning_effort=effort,
                )
            )
        except Exception:
            return super().build_prompt_ids(messages, tools, tool_choice)

    def _stream_multimodal_l0(
        self,
        mm_pack: tuple[list[int], np.ndarray, np.ndarray | None, int, int],
        params: GenParams,
    ) -> Iterator[tuple[str, Any]]:
        ids, soft_cat, pos3_arr, post_rope_delta, n_soft = mm_pack
        with self._lock:
            max_new = max(1, min(int(params.max_tokens), self.engine.max_seq - len(ids) - 1))
            base_seed = int(params.seed) if params.seed else (time.time_ns() & 0x7FFFFFFFFFFFFFFF)
            is_greedy = (params.temperature <= 1e-5 or params.top_p <= 0.0)
            mtp_max_temp = float(os.environ.get("CLOVER_QWEN4_MTP_MAX_TEMP", "0.75"))
            use_mtp_decode = bool(
                (is_greedy or params.temperature <= mtp_max_temp)
                and hasattr(self.engine, "has_mtp")
                and self.engine.has_mtp()  # type: ignore[attr-defined]
                and hasattr(self.engine, "decode_step_mtp")
            )
            # Reset cache so multi-stream GDN + QSA + M-RoPE delta start from clean state
            self.engine.reset()
            self.last_cached_ids = []
            self._saved_sys_prefix_ids = []
            self._saved_session_scope = None
            self._saved_session_ids = []
            self._last_logits = None

            t0 = time.perf_counter()
            tok0 = int(
                self.engine.feed_mixed_sample(  # type: ignore[attr-defined]
                    ids, soft_cat, pos3_arr, post_rope_delta,
                    0.0 if is_greedy else params.temperature,
                    1.0 if is_greedy else params.top_p,
                    base_seed,
                )
            )
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            res = GenResult(
                model=self.model_id,
                prompt_tokens=len(ids),
                cached_tokens=0,
                prefill_tokens=len(ids),
                prefill_ms=prefill_ms,
                backend_kind=self.kind,
                extra={"l0_soft_tokens_fed": int(n_soft), "mrope_delta": int(post_rope_delta)},
            )
            pending_toks: collections.deque[int] = collections.deque([tok0])
            stops = [s for s in (params.stop or []) if s]
            markers = list(self.template.stop_markers)
            hold = max([len(s) for s in stops + markers] + [1]) - 1
            gen: list[int] = []
            text = ""
            confirmed_text = ""
            confirmed_tok_idx = 0
            emitted = 0
            finish = "length"
            mtp_drafted = 0
            mtp_accepted = 0
            t1 = time.perf_counter()
            while len(gen) < max_new:
                tok = pending_toks.popleft()
                if tok in self.eos_ids:
                    if pending_toks and hasattr(self.engine, "rollback_mtp_bonus"):
                        self.engine.rollback_mtp_bonus()  # type: ignore[attr-defined]
                        pending_toks.clear()
                    finish = "stop"
                    break
                gen.append(tok)
                if len(gen) - confirmed_tok_idx >= 24:
                    head_s = self.tok.decode(gen[confirmed_tok_idx:-8])
                    if not head_s.endswith("\ufffd"):
                        confirmed_text += head_s
                        confirmed_tok_idx = len(gen) - 8
                text = confirmed_text + self.tok.decode(gen[confirmed_tok_idx:])
                cut = -1
                for s in markers + stops:
                    k = text.find(s, max(0, emitted - len(s)))
                    if k >= 0 and (cut < 0 or k < cut):
                        cut = k
                if cut >= 0:
                    if pending_toks and hasattr(self.engine, "rollback_mtp_bonus"):
                        self.engine.rollback_mtp_bonus()  # type: ignore[attr-defined]
                        pending_toks.clear()
                    if cut > emitted:
                        yield "delta", text[emitted:cut]
                    text = text[:cut]
                    emitted = cut
                    finish = "stop"
                    break
                safe = len(text) - hold
                if text.endswith("\ufffd"):
                    safe = min(safe, len(text) - 1)
                if safe > emitted:
                    yield "delta", text[emitted:safe]
                    emitted = safe
                if len(gen) >= max_new:
                    if pending_toks and hasattr(self.engine, "rollback_mtp_bonus"):
                        self.engine.rollback_mtp_bonus()  # type: ignore[attr-defined]
                        pending_toks.clear()
                    break
                if pending_toks:
                    continue
                step_seed = (base_seed + len(gen)) & 0xFFFFFFFFFFFFFFFF
                if use_mtp_decode and (max_new - len(gen)) >= 2:
                    step_temp = 0.0 if is_greedy else params.temperature
                    step_out = list(self.engine.decode_step_mtp(tok, step_temp, params.top_p, step_seed))  # type: ignore[attr-defined]
                    mtp_drafted += 1
                    if len(step_out) >= 2:
                        mtp_accepted += 1
                    pending_toks.extend(step_out)
                elif is_greedy:
                    pending_toks.append(int(self.engine.feed_argmax([tok])))  # type: ignore[attr-defined]
                else:
                    pending_toks.append(int(self.engine.feed_sample([tok], params.temperature, params.top_p, step_seed)))  # type: ignore[attr-defined]
            # Reset cache after multimodal turn so subsequent pure-text turns start with rope_delta=0
            self.engine.reset()
            self._saved_sys_prefix_ids = []
            self._saved_session_scope = None
            self._saved_session_ids = []
            if len(text) > emitted:
                tail = text[emitted:].replace("\ufffd", "")
                if tail:
                    yield "delta", tail
            res.text = text
            res.finish_reason = finish
            res.completion_tokens = len(gen)
            res.decode_ms = (time.perf_counter() - t1) * 1000.0
            res.gen_ids = []
            if mtp_drafted > 0:
                res.extra["mtp_drafted"] = mtp_drafted
                res.extra["mtp_accepted"] = mtp_accepted
            if hasattr(self.engine, "get_last_hidden"):
                try:
                    l39_vec = self.engine.get_last_hidden()  # type: ignore[attr-defined]
                    if isinstance(l39_vec, np.ndarray) and l39_vec.size == 2048 and np.all(np.isfinite(l39_vec)):
                        l39_rms = float(np.sqrt(np.mean(l39_vec.astype(np.float64) ** 2)))
                        if l39_rms > 1e-8:
                            import base64 as _b64
                            res.extra["l39_out_f16_b64"] = _b64.b64encode(
                                l39_vec.astype(np.float16).tobytes()
                            ).decode("ascii")
                            res.extra["l39_rms"] = round(l39_rms, 5)
                except Exception:
                    pass
            self._account(res)
            yield "done", res

    def stream(self, messages, tools, tool_choice, params: GenParams):
        effort = self._resolve_effort(params)
        mm_pack = None
        if hasattr(self.engine, "feed_mixed_sample"):
            try:
                mm_pack = self._prepare_multimodal_and_l0(messages, tools, tool_choice, params)
            except Exception as exc_mm:
                sys.stderr.write(f"[qwen4-mm] warning: multimodal/L0 prefill prep failed ({type(exc_mm).__name__}: {exc_mm})\n")
                mm_pack = None

        prev_tls_eff = getattr(self._tls, "effort", "")
        self._tls.effort = effort
        try:
            raw_iter = self._stream_multimodal_l0(mm_pack, params) if mm_pack is not None else super().stream(messages, tools, tool_choice, params)
            hold_think = (effort != "off")
            think_buf = ""
            think_closed = not hold_think
            for ev, payload in raw_iter:
                if ev == "delta":
                    if not think_closed:
                        think_buf += str(payload)
                        if "</think>" in think_buf:
                            _, after_t = think_buf.split("</think>", 1)
                            think_closed = True
                            after_s = after_t.lstrip()
                            if after_s:
                                yield "delta", after_s
                        continue
                    yield ev, payload
                else:
                    if isinstance(payload, GenResult) and "</think>" in payload.text:
                        th_txt, body_txt = payload.text.split("</think>", 1)
                        payload.extra["reasoning_content"] = th_txt.replace("<think>", "", 1).strip()
                        payload.text = body_txt.lstrip()
                    yield ev, payload
        finally:
            self._tls.effort = prev_tls_eff


class NemotronBackend(StatefulBackend):
    """Nemotron with optional stateless 2L-MTP speculative path (`CLOVER_NEMO_SPECULATIVE=1`, greedy, no stops)."""

    def stream(self, messages, tools, tool_choice, params: GenParams):
        eng = self.engine
        use_spec = (
            isinstance(eng, NemotronEngine) and os.environ.get("CLOVER_NEMO_SPECULATIVE") == "1"
            and params.temperature <= 0.0 and not params.stop and self.eos_ids
        )
        if not use_spec:
            yield from super().stream(messages, tools, tool_choice, params)
            return
        with self._lock:
            ids = self._fit_context(messages, tools, tool_choice, params.max_tokens)
            im_end_id = self.tok.token_to_id("<|im_end|>")
            eos = int(im_end_id) if im_end_id in self.eos_ids else max(self.eos_ids)
            draft_k = 2
            spec_max_new = max(1, min(int(params.max_tokens), eng.max_seq - len(ids) - draft_k - 3))
            gen, pf, dc, acc, tot = eng.generate_speculative(ids, spec_max_new, eos, draft_k)
            self.last_cached_ids = []  # speculative path resets the native cache
            self._last_logits = None
            gen = [g for g in gen if g not in self.eos_ids]
            text = self.tok.decode(gen)
            for mk in self.template.stop_markers:
                if mk in text:
                    text = text.split(mk)[0]
            res = GenResult(model=self.model_id, text=text, finish_reason="stop", prompt_tokens=len(ids),
                            prefill_tokens=len(ids), completion_tokens=len(gen), prefill_ms=pf, decode_ms=dc,
                            backend_kind=self.kind, extra={"mtp_accepted": acc, "mtp_drafted": tot})
            if text:
                yield "delta", text
            self._account(res)
            yield "done", res


_XTML_CALL_RE = re.compile(
    r'<\|open\|>call\s+tool="([^"]+)"(?:\s+index="[^"]*")?<\|sep\|>(.*?)(?:<\|close\|>call<\|sep\|>|\Z)',
    re.DOTALL,
)
_XTML_ARG_RE = re.compile(
    r'<\|open\|>argument\s+key="([^"]+)"\s+type="([^"]+)"<\|sep\|>(.*?)(?:<\|close\|>argument<\|sep\|>|\Z)',
    re.DOTALL,
)
_XTML_JSON_RE = re.compile(
    r'<\|open\|>json(?:\s+type="[^"]*")?<\|sep\|>(.*?)(?:<\|close\|>json<\|sep\|>|\Z)',
    re.DOTALL,
)


def parse_kimi_xtml_output(raw: str) -> str:
    """Convert Kimi K3.1 Pro XTML assistant output (`<think>`, `<response>`, `<tools>`) into clean text + `<tool_call>`."""
    s = raw or ""
    # 1. Strip `<|open|>think<|sep|>...<|close|>think<|sep|>`; if truncated inside `<think>`, never leak chain-of-thought
    if "<|close|>think<|sep|>" in s:
        s = s.split("<|close|>think<|sep|>", 1)[1]
    elif s.startswith("<|open|>think<|sep|>") and "<|open|>response<|sep|>" not in s and "<|open|>tools<|sep|>" not in s:
        return ""
    elif "<|open|>response<|sep|>" in s:
        s = s[s.index("<|open|>response<|sep|>"):]

    # 2. Extract `<response>` content and `<tools>` block
    tools_part = ""
    if "<|open|>tools<|sep|>" in s:
        s, tools_part = s.split("<|open|>tools<|sep|>", 1)

    if "<|open|>response<|sep|>" in s:
        s = s.split("<|open|>response<|sep|>", 1)[1]
    for stop_tag in ("<|close|>response<|sep|>", "<|close|>message<|sep|>", "<|end_of_msg|>", "[EOS]"):
        if stop_tag in s:
            s = s.split(stop_tag, 1)[0]
    content = s.strip()

    tc_blocks: list[str] = []
    if tools_part:
        if "<|close|>tools<|sep|>" in tools_part:
            tools_part = tools_part.split("<|close|>tools<|sep|>", 1)[0]
        for m in _XTML_CALL_RE.finditer(tools_part):
            fn_name = m.group(1).replace("&quot;", '"').replace("&amp;", "&")
            body = m.group(2)
            jm = _XTML_JSON_RE.search(body)
            args: dict[str, Any] = {}
            if jm:
                try:
                    parsed = tg.repair_json(jm.group(1))
                    if isinstance(parsed, dict):
                        args = parsed
                except tg.JsonRepairError:
                    args = {}
            else:
                for am in _XTML_ARG_RE.finditer(body):
                    akey = am.group(1).replace("&quot;", '"').replace("&amp;", "&")
                    atype = am.group(2).strip().lower()
                    aval = am.group(3)
                    if atype == "string":
                        args[akey] = aval
                    elif atype == "boolean":
                        args[akey] = aval.strip().lower() == "true"
                    elif atype == "null":
                        args[akey] = None
                    elif atype == "number":
                        try:
                            args[akey] = int(aval.strip()) if re.fullmatch(r"-?\d+", aval.strip()) else float(aval.strip())
                        except ValueError:
                            args[akey] = aval
                    else:
                        try:
                            args[akey] = json.loads(aval)
                        except ValueError:
                            try:
                                args[akey] = tg.repair_json(aval)
                            except tg.JsonRepairError:
                                args[akey] = aval
            tc_blocks.append("<tool_call>\n" + json.dumps({"name": fn_name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>")

    if tc_blocks:
        return (content + "\n" if content else "") + "\n".join(tc_blocks)
    return content


class KimiBackend(BackendBase):
    """Kimi K3 / K3.1 Pro: proxies to `clover-k3-chat.service` (`/api/chat`) or the native `libkimi_k31_hg4_engine`."""

    family = "kimi"

    def __init__(self, model_id: str, url: str, hg4_dir: Path | None = None, lib_path: Path | None = None,
                 timeout_s: float = 900.0, splice_capacity: int = 256):
        super().__init__()
        self.model_id = model_id
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.hg4_dir = hg4_dir
        self.lib_path = lib_path
        self._lib = None
        self._tok: Any = None
        self._enc_k3: Any = None
        self._n_layers = 0
        self.kind = "proxy"
        self.template = TEMPLATES["kimi"]
        self._splice: collections.OrderedDict[str, list[int]] = collections.OrderedDict()
        self._splice_cap = splice_capacity

    @staticmethod
    def reachable(url: str, timeout: float = 0.5) -> bool:
        base = url.rstrip("/")
        for path in ("/api/health", "/health", "/"):
            try:
                with urllib.request.urlopen(base + path, timeout=timeout) as r:
                    if r.status < 500:
                        return True
            except urllib.error.HTTPError as e:
                if e.code < 500:
                    return True
            except Exception:
                continue
        return False

    def native_available(self) -> bool:
        return bool(self.lib_path and self.lib_path.is_file() and self.hg4_dir and (self.hg4_dir / "meta.bin").is_file())

    def remember_assistant(self, content: Any, tool_calls: Any, gen_ids: list[int],
                           prefix_messages: list[dict[str, Any]] | None = None) -> None:
        if not gen_ids:
            return
        key = assistant_signature(content, tool_calls, prefix_messages)
        with ENGINE_LOCK:
            self._splice[key] = list(gen_ids)
            self._splice.move_to_end(key)
            while len(self._splice) > self._splice_cap:
                self._splice.popitem(last=False)

    def _transcript(self, messages, tools, tool_choice) -> tuple[str, list[dict[str, str]]]:
        segs = self.template.segments(messages, tools, tool_choice)
        flat = "".join(t for t, _ in segs)
        hist = []
        for m in messages or []:
            if m.get("role") in ("user", "assistant"):
                hist.append({"role": m["role"], "content": _content_text(m.get("content"))})
        return flat, hist

    def _proxy(self, messages, tools, tool_choice, params: GenParams) -> str:
        body: dict[str, Any] = {
            "model": "kimi-k3",
            "cands": 1,
            "session_id": f"hg4-fusion-{uuid.uuid4().hex[:12]}",
            "messages": messages,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "stream": False,
        }
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        hdrs = {"Content-Type": "application/json"}
        api_key = (os.environ.get("CLOVER_GATEWAY_API_KEY") or "").strip()
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers=hdrs, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            data = json.loads(r.read().decode("utf-8") or "{}")
        ch = data.get("choices")
        if isinstance(ch, list) and ch:
            msg = ch[0].get("message") or {}
            tcs = msg.get("tool_calls") or []
            content = str(msg.get("content") or ch[0].get("text") or "")
            if tcs:
                tc_blocks = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments") or "{}"
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    tc_blocks.append("<tool_call>\n" + json.dumps({"name": fn.get("name", ""), "arguments": args}) + "\n</tool_call>")
                return (content + "\n" if content else "") + "\n".join(tc_blocks)
            return content
        for k in ("reply", "response", "text", "content", "answer"):
            if isinstance(data.get(k), str):
                return data[k]
        return ""

    def _ensure_native(self) -> None:
        if self._lib is not None:
            return
        assert self.lib_path is not None and self.hg4_dir is not None
        lib = _load_cdll(self.lib_path)
        lib.kimi_k31_hg4_init.argtypes = [ctypes.c_char_p]
        lib.kimi_k31_hg4_init.restype = ctypes.c_int
        lib.kimi_k31_hg4_num_layers.argtypes = []
        lib.kimi_k31_hg4_num_layers.restype = ctypes.c_int
        lib.kimi_k31_generate_speculative.argtypes = [
            _c_int_p, ctypes.c_int, _c_int_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _c_int_p, _c_dbl_p, _c_dbl_p, _c_int_p, _c_int_p,
        ]
        lib.kimi_k31_generate_speculative.restype = ctypes.c_int
        if hasattr(lib, "kimi_k31_cache_reset"):
            lib.kimi_k31_cache_reset.argtypes = []
            lib.kimi_k31_cache_reset.restype = None
        if hasattr(lib, "kimi_k31_last_lcp_tokens"):
            lib.kimi_k31_last_lcp_tokens.argtypes = []
            lib.kimi_k31_last_lcp_tokens.restype = ctypes.c_int
        if hasattr(lib, "kimi_k31_multi_slot_reset"):
            lib.kimi_k31_multi_slot_reset.argtypes = [ctypes.c_int]
            lib.kimi_k31_multi_slot_reset.restype = None
        if hasattr(lib, "kimi_k31_multi_slot_step"):
            lib.kimi_k31_multi_slot_step.argtypes = [
                _c_int_p, _c_int_p, _c_int_p, ctypes.c_int,
                _c_int_p, ctypes.c_int,
                _c_int_p, ctypes.c_int, _c_int_p, _c_dbl_p,
            ]
            lib.kimi_k31_multi_slot_step.restype = ctypes.c_int
        rc = lib.kimi_k31_hg4_init(str(self.hg4_dir).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"kimi_k31_hg4_init rc={rc}")
        self._n_layers = int(lib.kimi_k31_hg4_num_layers())
        tj = self.hg4_dir / "tokenizer.json"
        self._tok = HFTokenizer(tj) if tj.is_file() else TiktokenFallbackTokenizer(self.hg4_dir / "tiktoken.model")
        ek3 = self.hg4_dir / "encoding_k3.py"
        if ek3.is_file():
            if str(self.hg4_dir) not in sys.path:
                sys.path.insert(0, str(self.hg4_dir))
            import encoding_k3  # type: ignore[import-not-found]
            self._enc_k3 = encoding_k3
        self._lib = lib

    def reset_cache(self) -> None:
        with ENGINE_LOCK:
            self._splice.clear()
            if self._lib is not None and hasattr(self._lib, "kimi_k31_cache_reset"):
                self._lib.kimi_k31_cache_reset()

    def _encode_xtml_segments(self, segs: list[Any]) -> list[int]:
        out: list[int] = []
        has_piece = hasattr(self._tok, "encode_piece")
        for seg in segs:
            if has_piece:
                out.extend(self._tok.encode_piece(seg.text, allow_special=bool(seg.allow_special)))
            else:
                out.extend(self._tok.encode(seg.text))
        return out

    def _normalize_k31_messages(self, messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        norm: list[dict[str, Any]] = []
        last_tool_names: dict[str, str] = {}
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user")
            if role == "developer":
                role = "system"
            elif role == "function":
                role = "tool"
            cm: dict[str, Any] = {"role": role, "content": _content_text(m.get("content"))}
            if m.get("name"):
                cm["name"] = str(m["name"])
            if role == "assistant":
                last_tool_names = {}
                if m.get("reasoning_content"):
                    cm["reasoning_content"] = str(m["reasoning_content"])
                if m.get("tool_calls"):
                    cm["tool_calls"] = m["tool_calls"]
                    for tc in m["tool_calls"]:
                        if isinstance(tc, dict) and tc.get("id"):
                            fn = tc.get("function") or tc
                            last_tool_names[str(tc["id"])] = str(fn.get("name") or "tool")
            elif role == "tool":
                cid = str(m.get("tool_call_id") or m.get("id") or "")
                if cid:
                    cm["tool_call_id"] = cid
                tname = m.get("tool") or m.get("name") or last_tool_names.get(cid) or "tool"
                cm["name"] = str(tname)
                cm["tool"] = str(tname)
            norm.append(cm)
        return norm

    def _build_k31_prompt_ids(self, messages, tools, tool_choice, think_mode: str) -> list[int]:
        if self._enc_k3 is None:
            flat, _ = self._transcript(messages, tools, tool_choice)
            return self._tok.encode(flat)

        norm_msgs = self._normalize_k31_messages(messages)
        use_thinking = think_mode != "off"
        kw: dict[str, Any] = {}
        if use_thinking:
            if think_mode == "bounded":
                kw["thinking_effort"] = "low"
            elif think_mode in ("low", "medium", "high", "max"):
                kw["thinking_effort"] = think_mode
        if tool_choice in ("required", "none"):
            kw["tool_choice"] = tool_choice

        # Check if the latest prior assistant message has exact prefix-scoped spliced token IDs ending in `<|end_of_msg|>`
        eos_tok = self._tok.token_to_id("<|end_of_msg|>") or 163586
        last_asst_idx = -1
        spliced_gen: list[int] | None = None
        for idx in range(len(norm_msgs) - 1, -1, -1):
            if norm_msgs[idx]["role"] == "assistant":
                sig = assistant_signature(
                    norm_msgs[idx].get("content"), norm_msgs[idx].get("tool_calls"), norm_msgs[:idx]
                )
                cand = self._splice.get(sig)
                if cand and cand[-1] == eos_tok:
                    last_asst_idx = idx
                    spliced_gen = cand
                    break

        if last_asst_idx >= 0 and spliced_gen is not None:
            # `prefix_segs` omits `tool_choice` only because `encoding_k3` appends `tool-choice` at the end of the prompt
            prefix_kw = {k: v for k, v in kw.items() if k != "tool_choice"}
            prefix_segs = self._enc_k3.build_chat_segments(
                norm_msgs[:last_asst_idx], tools=tools, add_generation_prompt=True, thinking=use_thinking, **prefix_kw
            )
            non_gen_through_asst = self._enc_k3.build_chat_segments(
                norm_msgs[:last_asst_idx + 1], tools=tools, add_generation_prompt=False, thinking=use_thinking, **prefix_kw
            )
            full_segs = self._enc_k3.build_chat_segments(
                norm_msgs, tools=tools, add_generation_prompt=True, thinking=use_thinking, **kw
            )
            cut = len(non_gen_through_asst)
            if cut <= len(full_segs) and full_segs[:cut] == non_gen_through_asst:
                tail_segs = full_segs[cut:]
                return self._encode_xtml_segments(prefix_segs) + list(spliced_gen) + self._encode_xtml_segments(tail_segs)

        segs = self._enc_k3.build_chat_segments(
            norm_msgs, tools=tools, add_generation_prompt=True, thinking=use_thinking, **kw
        )
        return self._encode_xtml_segments(segs)

    def _native(self, messages, tools, tool_choice, params: GenParams) -> tuple[str, GenResult]:
        self._ensure_native()
        think_mode = os.environ.get("CLOVER_KIMI_THINKING", "bounded").strip().lower()
        ids = self._build_k31_prompt_ids(messages, tools, tool_choice, think_mode)
        eos = self._tok.token_to_id("<|end_of_msg|>") or self._tok.token_to_id("<|im_end|>") or 163586
        close_tok = self._tok.token_to_id("<|close|>") or 163588
        layers = (ctypes.c_int * self._n_layers)(*range(self._n_layers))
        draft_k = int(os.environ.get("CLOVER_KIMI_DRAFT_K", "4"))

        if self._enc_k3 is not None and think_mode == "bounded":
            think_cap = max(8, int(os.environ.get("CLOVER_KIMI_THINK_CAP", "48")))
            arr1 = (ctypes.c_int * len(ids))(*ids)
            out1 = (ctypes.c_int * (think_cap + 8))()
            pf1, dc1 = ctypes.c_double(0), ctypes.c_double(0)
            acc1, tot1 = ctypes.c_int(0), ctypes.c_int(0)
            n1 = self._lib.kimi_k31_generate_speculative(
                arr1, len(ids), layers, self._n_layers, think_cap, close_tok,
                draft_k, out1, ctypes.byref(pf1), ctypes.byref(dc1),
                ctypes.byref(acc1), ctypes.byref(tot1),
            )
            if n1 < 0:
                raise RuntimeError(f"kimi_k31_generate_speculative (think) rc={n1}")
            lcp1 = int(self._lib.kimi_k31_last_lcp_tokens()) if hasattr(self._lib, "kimi_k31_last_lcp_tokens") else 0
            raw_think = list(out1[:n1])
            if not raw_think or raw_think[-1] != close_tok:
                raw_think.append(close_tok)

            bridge = self._encode_xtml_segments([
                self._enc_k3.EncodeSegment("think", allow_special=False),
                self._enc_k3.EncodeSegment("<|sep|>", allow_special=True),
                self._enc_k3.EncodeSegment("<|open|>", allow_special=True),
                self._enc_k3.EncodeSegment("response", allow_special=False),
                self._enc_k3.EncodeSegment("<|sep|>", allow_special=True),
            ])
            ids2 = ids + raw_think + bridge
            resp_stop = eos if tools else close_tok
            resp_max = max(16, int(params.max_tokens))
            arr2 = (ctypes.c_int * len(ids2))(*ids2)
            out2 = (ctypes.c_int * (resp_max + 8))()
            pf2, dc2 = ctypes.c_double(0), ctypes.c_double(0)
            acc2, tot2 = ctypes.c_int(0), ctypes.c_int(0)
            n2 = self._lib.kimi_k31_generate_speculative(
                arr2, len(ids2), layers, self._n_layers, resp_max, resp_stop,
                draft_k, out2, ctypes.byref(pf2), ctypes.byref(dc2),
                ctypes.byref(acc2), ctypes.byref(tot2),
            )
            if n2 < 0:
                raise RuntimeError(f"kimi_k31_generate_speculative (response) rc={n2}")
            raw_resp = list(out2[:n2])

            full_gen = raw_think + bridge + raw_resp
            if not tools and raw_resp and raw_resp[-1] == close_tok:
                close_msg = self._encode_xtml_segments([
                    self._enc_k3.EncodeSegment("response", allow_special=False),
                    self._enc_k3.EncodeSegment("<|sep|>", allow_special=True),
                    self._enc_k3.EncodeSegment("<|close|>", allow_special=True),
                    self._enc_k3.EncodeSegment("message", allow_special=False),
                    self._enc_k3.EncodeSegment("<|sep|>", allow_special=True),
                    self._enc_k3.EncodeSegment("<|end_of_msg|>", allow_special=True),
                ])
                full_gen = full_gen + close_msg

            resp_only = [g for g in raw_resp if g != eos and (tools or g != close_tok)]
            raw_text = "<|open|>response<|sep|>" + self._tok.decode(resp_only)
            text = parse_kimi_xtml_output(raw_text)
            tot_comp = len(raw_think) + len(raw_resp)
            hit_stop = bool(raw_resp and raw_resp[-1] == resp_stop)
            return text, GenResult(
                model=self.model_id, finish_reason="stop" if hit_stop else "length",
                prompt_tokens=len(ids), cached_tokens=lcp1,
                prefill_tokens=max(0, len(ids) - lcp1), completion_tokens=tot_comp,
                prefill_ms=pf1.value, decode_ms=dc1.value + pf2.value + dc2.value,
                backend_kind="native", gen_ids=full_gen if hit_stop else [],
                extra={"dspark_accepted": acc1.value + acc2.value, "dspark_drafted": tot1.value + tot2.value},
            )

        think_budget = int(os.environ.get("CLOVER_KIMI_THINK_BUDGET", "128")) if think_mode != "off" else 0
        eng_max_tokens = int(params.max_tokens) + think_budget
        arr = (ctypes.c_int * len(ids))(*ids)
        out = (ctypes.c_int * (eng_max_tokens + 8))()
        pf, dc = ctypes.c_double(0), ctypes.c_double(0)
        acc, tot = ctypes.c_int(0), ctypes.c_int(0)
        n = self._lib.kimi_k31_generate_speculative(arr, len(ids), layers, self._n_layers, eng_max_tokens, eos,
                                                    draft_k, out, ctypes.byref(pf), ctypes.byref(dc),
                                                    ctypes.byref(acc), ctypes.byref(tot))
        if n < 0:
            raise RuntimeError(f"kimi_k31_generate_speculative rc={n}")
        raw_gen = list(out[:n])
        lcp = int(self._lib.kimi_k31_last_lcp_tokens()) if hasattr(self._lib, "kimi_k31_last_lcp_tokens") else 0
        gen = [g for g in raw_gen if g != eos]
        raw_text = self._tok.decode(gen)
        if self._enc_k3 is not None:
            text = parse_kimi_xtml_output(raw_text)
        else:
            text = raw_text
            for mk in self.template.stop_markers:
                text = text.split(mk)[0]
        hit_stop = bool(raw_gen and raw_gen[-1] == eos)
        return text, GenResult(
            model=self.model_id, finish_reason="stop" if hit_stop else "length",
            prompt_tokens=len(ids), cached_tokens=lcp, prefill_tokens=max(0, len(ids) - lcp),
            completion_tokens=len(gen), prefill_ms=pf.value, decode_ms=dc.value,
            backend_kind="native", gen_ids=raw_gen if hit_stop else [],
            extra={"dspark_accepted": acc.value, "dspark_drafted": tot.value},
        )

    def stream(self, messages, tools, tool_choice, params: GenParams):
        with ENGINE_LOCK:
            t0 = time.perf_counter()
            res: GenResult
            prefer_native = os.environ.get("CLOVER_KIMI_PREFER_NATIVE") == "1"
            if prefer_native and self.native_available():
                self.kind = "native"
                text, res = self._native(messages, tools, tool_choice, params)
            elif self.reachable(self.url):
                self.kind = "proxy"
                text = self._proxy(messages, tools, tool_choice, params)
                res = GenResult(model=self.model_id, finish_reason="stop", backend_kind="proxy",
                                prompt_tokens=sum(len(_content_text(m.get("content"))) // 4 for m in messages or []),
                                completion_tokens=max(1, len(text) // 4) if text else 0,
                                decode_ms=(time.perf_counter() - t0) * 1000.0)
            elif self.native_available():
                self.kind = "native"
                text, res = self._native(messages, tools, tool_choice, params)
            else:
                raise RuntimeError(f"kimi backend unavailable: {self.url} unreachable and no native engine")
            stop_cut = False
            for s in params.stop or []:
                if s and s in text:
                    text = text.split(s)[0]
                    stop_cut = True
            if stop_cut:
                res.gen_ids = []
                res.finish_reason = "stop"
            res.text = text
            if text:
                yield "delta", text
            self._account(res)
            yield "done", res

    def supports_multi_slot(self) -> bool:
        if os.environ.get("CLOVER_KIMI_PREFER_NATIVE") != "1" and self.reachable(self.url):
            return False
        if not self.native_available():
            return False
        self._ensure_native()
        return hasattr(self._lib, "kimi_k31_multi_slot_step")

    def generate_multi_slot_ids(
        self,
        prompt_ids_list: list[list[int]],
        max_new_list: list[int],
        eos_ids: set[int] | None = None,
    ) -> tuple[list[list[int]], dict[str, Any]]:
        """Club up to 8 independent Kimi K3.1 Pro user slots into one shared-weight `EP=8` pass."""
        self._ensure_native()
        assert self._lib is not None
        if not prompt_ids_list:
            return [], {"n_users": 0, "prefill_ms": 0.0, "decode_ms": 0.0, "clubbed_decode_tok_s": 0.0}

        eos_set = set(eos_ids or set())
        if not eos_set:
            eos_tok = self._tok.token_to_id("<|end_of_msg|>") or self._tok.token_to_id("<|im_end|>") or 163586
            eos_set = {int(eos_tok)}

        max_slots = 16
        all_gen: list[list[int]] = []
        pf_ms_tot = 0.0
        dc_ms_tot = 0.0
        pf_tok_tot = 0
        layers = (ctypes.c_int * self._n_layers)(*range(self._n_layers))

        for s_off in range(0, len(prompt_ids_list), max_slots):
            sub_p = prompt_ids_list[s_off : s_off + max_slots]
            sub_m = max_new_list[s_off : s_off + max_slots]
            B = len(sub_p)
            self._lib.kimi_k31_multi_slot_reset(-1)

            flat_ids: list[int] = []
            flat_slots: list[int] = []
            flat_pos: list[int] = []
            out_rows: list[int] = []
            cur_pos: list[int] = []
            for u, p_ids in enumerate(sub_p):
                if not p_ids:
                    p_ids = [1]
                start = len(flat_ids)
                flat_ids.extend(p_ids)
                flat_slots.extend([u] * len(p_ids))
                flat_pos.extend(range(len(p_ids)))
                out_rows.append(start + len(p_ids) - 1)
                cur_pos.append(len(p_ids))
            T_pf = len(flat_ids)
            pf_tok_tot += T_pf

            c_ids = (ctypes.c_int * T_pf)(*flat_ids)
            c_sl = (ctypes.c_int * T_pf)(*flat_slots)
            c_ps = (ctypes.c_int * T_pf)(*flat_pos)
            c_or = (ctypes.c_int * B)(*out_rows)
            c_oa = (ctypes.c_int * B)()
            c_ms = ctypes.c_double(0.0)
            rc = int(self._lib.kimi_k31_multi_slot_step(
                c_ids, c_sl, c_ps, T_pf, layers, self._n_layers, c_or, B, c_oa, ctypes.byref(c_ms)
            ))
            if rc != 0:
                raise RuntimeError(f"kimi_k31_multi_slot_step prefill rc={rc}")
            pf_ms_tot += float(c_ms.value)

            sub_gen: list[list[int]] = [[] for _ in range(B)]
            active: list[int] = []
            cur_tok = [0] * B
            for u in range(B):
                tk = int(c_oa[u])
                sub_gen[u].append(tk)
                cur_tok[u] = tk
                if tk not in eos_set and len(sub_gen[u]) < sub_m[u]:
                    active.append(u)

            while active:
                act_n = len(active)
                s_ids = (ctypes.c_int * act_n)(*[cur_tok[u] for u in active])
                s_sl = (ctypes.c_int * act_n)(*active)
                s_ps = (ctypes.c_int * act_n)(*[cur_pos[u] for u in active])
                s_or = (ctypes.c_int * act_n)(*range(act_n))
                s_oa = (ctypes.c_int * act_n)()
                s_ms = ctypes.c_double(0.0)
                rc = int(self._lib.kimi_k31_multi_slot_step(
                    s_ids, s_sl, s_ps, act_n, layers, self._n_layers, s_or, act_n, s_oa, ctypes.byref(s_ms)
                ))
                if rc != 0:
                    raise RuntimeError(f"kimi_k31_multi_slot_step decode rc={rc}")
                dc_ms_tot += float(s_ms.value)

                nxt_active: list[int] = []
                for j, u in enumerate(active):
                    cur_pos[u] += 1
                    tk = int(s_oa[j])
                    sub_gen[u].append(tk)
                    cur_tok[u] = tk
                    if tk not in eos_set and len(sub_gen[u]) < sub_m[u]:
                        nxt_active.append(u)
                active = nxt_active

            all_gen.extend(sub_gen)

        tot_gen = sum(len(g) for g in all_gen)
        dec_only = sum(max(0, len(g) - 1) for g in all_gen)
        return all_gen, {
            "n_users": len(prompt_ids_list),
            "prefill_tokens_total": pf_tok_tot,
            "generated_tokens_total": tot_gen,
            "prefill_ms": pf_ms_tot,
            "decode_ms": dc_ms_tot,
            "clubbed_prefill_tok_s": round(pf_tok_tot / max(pf_ms_tot / 1000.0, 1e-6), 2),
            "clubbed_decode_tok_s": round(dec_only / max(dc_ms_tot / 1000.0, 1e-6), 2),
        }

    def generate_batch(
        self,
        items: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None, Any, GenParams]],
    ) -> list[GenResult]:
        if not items:
            return []
        if len(items) == 1 or not self.supports_multi_slot():
            return [self.generate(m, t, tc, p) for m, t, tc, p in items]

        with ENGINE_LOCK:
            self._ensure_native()
            eos = self._tok.token_to_id("<|end_of_msg|>") or self._tok.token_to_id("<|im_end|>") or 163586
            close_tok = self._tok.token_to_id("<|close|>") or 163588
            eos_set = {int(eos), int(close_tok)}
            prompt_ids_list: list[list[int]] = []
            max_new_list: list[int] = []
            for msgs, tools, tc, params in items:
                p_ids = self._build_k31_prompt_ids(msgs, tools, tc, "off")
                prompt_ids_list.append(p_ids)
                max_new_list.append(max(1, int(params.max_tokens)))

            gen_lists, bmeta = self.generate_multi_slot_ids(prompt_ids_list, max_new_list, eos_set)
            n_u = max(1, len(items))
            pf_share = float(bmeta["prefill_ms"]) / n_u
            dc_share = float(bmeta["decode_ms"]) / n_u

            out_results: list[GenResult] = []
            for u, ((_, _, _, params), p_ids, raw_gen, m_new) in enumerate(
                zip(items, prompt_ids_list, gen_lists, max_new_list)
            ):
                clean = [g for g in raw_gen if g not in eos_set]
                raw_text = self._tok.decode(clean)
                text = parse_kimi_xtml_output(raw_text) if self._enc_k3 is not None else raw_text
                for s in params.stop or []:
                    if s and s in text:
                        text = text.split(s)[0]
                hit_stop = bool(raw_gen and raw_gen[-1] in eos_set)
                r = GenResult(
                    model=self.model_id,
                    text=text,
                    finish_reason="stop" if hit_stop else "length",
                    prompt_tokens=len(p_ids),
                    cached_tokens=0,
                    prefill_tokens=len(p_ids),
                    completion_tokens=len(clean),
                    prefill_ms=pf_share,
                    decode_ms=dc_share,
                    backend_kind="native",
                    extra={"multi_slot_batch": bmeta, "slot_id": u},
                )
                self._account(r)
                out_results.append(r)
            return out_results


# --------------------------------------------------------------------------------------------------------------------
# Generic Remote OpenAI HTTP Backend (<1 MB hop for Specialist Servers & Multi-Node Workers)
# --------------------------------------------------------------------------------------------------------------------

class _KeepAlivePool:
    """Thread-safe HTTP/1.1 Keep-Alive connection pool eliminating repeated TCP/SSH-tunnel handshakes."""

    def __init__(self) -> None:
        self._mu = threading.Lock()
        self._idle: dict[tuple[str, str, int], list[Any]] = collections.defaultdict(list)

    def request_json(
        self, base_url: str, path: str, payload: bytes | None, headers: dict[str, str], timeout_s: float = 600.0
    ) -> tuple[int, dict[str, str], bytes]:
        import http.client
        import urllib.parse

        u = urllib.parse.urlsplit(base_url)
        scheme = u.scheme or "http"
        host = u.hostname or "127.0.0.1"
        port = u.port or (443 if scheme == "https" else 80)
        key = (scheme, host, port)
        full_path = (u.path.rstrip("/") + path) if u.path else path
        req_hdrs = {**headers, "Connection": "keep-alive"}

        for attempt in range(2):
            conn = None
            with self._mu:
                bucket = self._idle.get(key)
                if bucket:
                    conn = bucket.pop()
            if conn is None:
                cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
                conn = cls(host, port, timeout=timeout_s)
            try:
                conn.timeout = timeout_s
                conn.request("POST" if payload is not None else "GET", full_path, body=payload, headers=req_hdrs)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                resp_hdrs = {k: v for k, v in resp.getheaders()}
                conn_hdr = (resp_hdrs.get("Connection") or resp_hdrs.get("connection") or "").lower()
                if conn_hdr != "close" and status < 500:
                    with self._mu:
                        if len(self._idle[key]) < 16:
                            self._idle[key].append(conn)
                        else:
                            conn.close()
                else:
                    conn.close()
                if status >= 400:
                    import io
                    raise urllib.error.HTTPError(base_url + path, status, resp.reason, resp.headers, io.BytesIO(raw))
                return status, resp_hdrs, raw
            except urllib.error.HTTPError:
                raise
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")


HTTP_POOL = _KeepAlivePool()


class RemoteOpenAIBackend(BackendBase):
    """Remote peer client supporting both dedicated binary `tsock://host:port` token sockets & HTTP/1.1 Keep-Alive."""

    def __init__(self, model_id: str, url: str, family: str = "specialist", timeout_s: float = 600.0):
        super().__init__()
        self.model_id = model_id
        self.url = url.rstrip("/")
        self.family = family
        self.kind = "token-socket" if self.url.startswith("tsock://") else "remote-http"
        self.timeout_s = timeout_s

    def stream(self, messages, tools, tool_choice, params: GenParams):
        t0 = time.perf_counter()
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "stream": False,
        }
        if params.stop:
            body["stop"] = params.stop
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

        # Fast-path: Dedicated persistent binary `TCP_NODELAY` Token Socket (`tsock://host:port`, 4 bytes/token!)
        if self.url.startswith("tsock://"):
            import urllib.parse
            from clover_token_socket import TSOCK_POOL

            u = urllib.parse.urlsplit(self.url)
            host = u.hostname or "127.0.0.1"
            port = int(u.port or 10100)
            tok_ids, done_obj = TSOCK_POOL.generate(host, port, body, timeout_s=self.timeout_s)
            content = str(done_obj.get("content") or "")
            tcs = done_obj.get("tool_calls") or []
            if tcs:
                tc_blocks = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments") or "{}"
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    tc_blocks.append(
                        "<tool_call>\n" + json.dumps({"name": fn.get("name", ""), "arguments": args}) + "\n</tool_call>"
                    )
                content = (content + "\n" if content else "") + "\n".join(tc_blocks)
            usage = done_obj.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or len(tok_ids))
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            res = GenResult(
                model=self.model_id,
                text=content,
                finish_reason=str(done_obj.get("finish_reason") or "stop"),
                prompt_tokens=pt,
                cached_tokens=cached,
                prefill_tokens=max(0, pt - cached),
                completion_tokens=ct,
                decode_ms=(time.perf_counter() - t0) * 1000.0,
                backend_kind="token-socket",
                extra={
                    "token_wire_bytes": done_obj.get("token_wire_bytes", len(tok_ids) * 4),
                    "hw_proof": done_obj.get("hw_proof"),
                },
            )
            if content:
                yield "delta", content
            self._account(res)
            yield "done", res
            return

        hdrs: dict[str, str] = {"Content-Type": "application/json", "X-Clover-Hop": "1"}
        api_key = (os.environ.get("CLOVER_GATEWAY_API_KEY") or "").strip()
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        _, _, raw_resp = HTTP_POOL.request_json(
            self.url, "/v1/chat/completions", json.dumps(body).encode("utf-8"), hdrs, timeout_s=self.timeout_s
        )
        data = json.loads(raw_resp.decode("utf-8") or "{}")
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        content = str(msg.get("content") or ch.get("text") or "")
        tcs = msg.get("tool_calls") or []
        if tcs:
            tc_blocks = []
            for tc in tcs:
                fn = tc.get("function") or {}
                args = fn.get("arguments") or "{}"
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                tc_blocks.append(
                    "<tool_call>\n" + json.dumps({"name": fn.get("name", ""), "arguments": args}) + "\n</tool_call>"
                )
            content = (content + "\n" if content else "") + "\n".join(tc_blocks)
        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or sum(len(_content_text(m.get("content"))) // 4 for m in messages or []))
        ct = int(usage.get("completion_tokens") or (max(1, len(content) // 4) if content else 0))
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        res = GenResult(
            model=self.model_id,
            text=content,
            finish_reason=str(ch.get("finish_reason") or "stop"),
            prompt_tokens=pt,
            cached_tokens=cached,
            prefill_tokens=max(0, pt - cached),
            completion_tokens=ct,
            decode_ms=(time.perf_counter() - t0) * 1000.0,
            backend_kind=self.kind,
        )
        if content:
            yield "delta", content
        self._account(res)
        yield "done", res


# --------------------------------------------------------------------------------------------------------------------
# Registry / discovery
# --------------------------------------------------------------------------------------------------------------------

DIRECT_MODELS = ("lfm3-omni-2b", "qwen4-35b-a3b", "clover-35b-a3b", "nemotron-3.5-super-vl", "kimi-k3")
SPECIALIST_MODELS = ("goedel-prover-v2-32b", "boltz-2", "vjepa-2.1", "chronos-2")
MODEL_ALIASES = {
    "kimi-k3.1-pro": "kimi-k3",
    "lfm3-omni": "lfm3-omni-2b",
    "qwen4": "qwen4-35b-a3b",
    "qwen4-35b": "qwen4-35b-a3b",
    "35b": "qwen4-35b-a3b",
    "qwen3.6-35b-a3b": "clover-35b-a3b",
    "clover-35b": "clover-35b-a3b",
    "nemotron-120b": "nemotron-3.5-super-vl",
    "nemotron": "nemotron-3.5-super-vl",
    "goedel-prover": "goedel-prover-v2-32b",
    "goedel-prover-32b": "goedel-prover-v2-32b",
    "vjepa-2": "vjepa-2.1",
}

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "lfm3-omni-2b": {"template": "lfm3", "family": "lfm3", "truncate": True, "eos": ("<|im_end|>", "<|endoftext|>")},
    "qwen4-35b-a3b": {"template": "qwen4", "family": "qwen4", "truncate": False,
                      "eos": ("<|im_end|>", "<|endoftext|>"), "eos_fallback": 248046},
    "clover-35b-a3b": {"template": "qwen-chatml", "family": "clover35b", "truncate": False,
                       "eos": ("<|im_end|>", "<|endoftext|>"), "eos_fallback": 248046},
    "nemotron-3.5-super-vl": {"template": "nemotron-chatml", "family": "nemotron", "truncate": False,
                              "eos": ("<|im_end|>", "</s>", "<|endoftext|>")},
    "kimi-k3": {"template": "nemotron-chatml", "family": "kimi", "truncate": False, "eos": ("<|im_end|>",)},
    "goedel-prover-v2-32b": {"template": "qwen-chatml", "family": "goedel32b", "truncate": True,
                             "eos": ("<|im_end|>", "<|endoftext|>")},
    "boltz-2": {"template": "qwen-chatml", "family": "boltz2", "truncate": True,
                "eos": ("<|im_end|>", "<|endoftext|>")},
    "vjepa-2.1": {"template": "qwen-chatml", "family": "vjepa2", "truncate": True,
                  "eos": ("<|im_end|>", "<|endoftext|>")},
    "chronos-2": {"template": "qwen-chatml", "family": "chronos2", "truncate": True,
                  "eos": ("<|im_end|>", "<|endoftext|>")},
}


def _first_dir(cands: list[Path], need: str = "meta.bin") -> Path | None:
    for c in cands:
        if c and (c / need).is_file():
            return c
    return None


def _first_file(cands: list[Path]) -> Path | None:
    for c in cands:
        if c and c.is_file():
            return c
    return None


def _env_path(name: str) -> list[Path]:
    v = (os.environ.get(name) or "").strip()
    return [Path(v)] if v else []


def discover_paths() -> dict[str, dict[str, Path | None]]:
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    lib_dirs = [Path(d) for d in (os.environ.get("CLOVER_NATIVE_LIB_DIR") or "").split(os.pathsep) if d.strip()]

    def lib(name: str, dirs: list[Path]) -> Path | None:
        fn = f"lib{name}{_SO}"
        return _first_file([d / fn for d in lib_dirs + dirs])

    omni_dir = _first_dir(_env_path("CLOVER_OMNI_HG4_DIR") + [
        home / "CloverAI" / "data" / "omni" / "hg4", Path("/opt/clover-k3/lfm3-omni-hg4"),
        Path("/opt/clover-k3/web-studio/data/omni/hg4")])
    q4_dir = _first_dir(_env_path("CLOVER_QWEN4_35B_HG4_DIR") + [
        Path("/workspace/models/qwen4-35b-a3b-hg4-16r-op"),
        Path("/opt/clover-k3/qwen4-35b-a3b-hg4-16r-op"),
    ])
    c35_dir = _first_dir(_env_path("CLOVER35B_HG4_DIR") + [
        Path("/opt/clover-k3/clover35b-full-hg4"),
    ])
    nemo_dir = _first_dir(_env_path("CLOVER_NEMO_HG4_DIR") + [Path("/opt/clover-k3/nemotron-full-hg4")])
    kimi_dir = _first_dir(_env_path("CLOVER_KIMI_HG4_DIR") + [Path("/opt/clover-k3/kimi-k31-hg4")])
    return {
        "lfm3-omni-2b": {"dir": omni_dir, "lib": lib("lfm3_hg4_engine", [
            STUDIO_CLOVER / "fused", *( [omni_dir] if omni_dir else [] ), Path("/opt/clover-k3/lfm3-omni-hg4")])},
        "qwen4-35b-a3b": {"dir": q4_dir, "lib": lib("qwen4_35b_hg4_engine", [
            *([q4_dir] if q4_dir else []), Path("/workspace/native_libs"),
            Path("/opt/clover-k3/qwen4-src"),
            SYSTEM_ROOT / "src" / "models" / "qwen4-35b-a3b"])},
        "clover-35b-a3b": {"dir": c35_dir, "lib": lib("clover35b_hg4_engine", [
            *([c35_dir] if c35_dir else []), Path("/opt/clover-k3/clover35b-full-hg4"),
            SYSTEM_ROOT / "src" / "models" / "clover-35b-a3b"])},
        "nemotron-3.5-super-vl": {"dir": nemo_dir, "lib": lib("nemotron_hg4_engine", [
            *([nemo_dir] if nemo_dir else []), Path("/opt/clover-k3/nemotron-full-hg4"),
            SYSTEM_ROOT / "src" / "models" / "nemotron-3.5-super-vl"])},
        "kimi-k3": {"dir": kimi_dir, "lib": lib("kimi_k31_hg4_engine", [
            *([kimi_dir] if kimi_dir else []), Path("/opt/clover-k3/kimi-k31-hg4")])},
    }


def _eos_ids(tok: Any, names: tuple[str, ...], fallback: int | None = None) -> set[int]:
    out = set()
    for n in names:
        i = tok.token_to_id(n)
        if i is not None:
            out.add(int(i))
    if not out and fallback is not None:
        out.add(int(fallback))
    return out


def make_mock_backend(model_id: str, responder: Responder | None = None) -> StatefulBackend:
    spec = MODEL_SPECS[model_id]
    tpl = TEMPLATES[spec["template"]]
    tok = MockTokenizer()
    eos = tok.specials["<|im_end|>"]
    eng = MockEngine(model_id, tok, tpl, eos, responder=responder, supports_truncate=spec["truncate"])
    cls = Qwen4Backend if model_id == "qwen4-35b-a3b" else StatefulBackend
    return cls(model_id, eng, tok, tpl, {eos, tok.specials["<|endoftext|>"]}, spec["family"], kind="mock")


def make_native_backend(model_id: str, paths: dict[str, Path | None]) -> BackendBase:
    d, lp = paths.get("dir"), paths.get("lib")
    if model_id == "kimi-k3":
        return KimiBackend(model_id, os.environ.get("CLOVER_KIMI_URL", "http://127.0.0.1:8765"), d, lp)
    if d is None or lp is None:
        raise FileNotFoundError(f"{model_id}: hg4 dir or native library not found")
    spec = MODEL_SPECS[model_id]
    tpl = TEMPLATES[spec["template"]]
    if model_id == "lfm3-omni-2b":
        ctx = int(os.environ.get("CLOVER_OMNI_CTX", "16384"))
        eng: EngineAdapter = Lfm3Engine(lp, d, max_seq=ctx)
        tok = HFTokenizer(d / "tokenizer.json", vocab_size=128000)
        return StatefulBackend(model_id, eng, tok, tpl, _eos_ids(tok, spec["eos"], 7), spec["family"])
    if model_id == "qwen4-35b-a3b":
        eng = Qwen4_35bEngine(lp, d, max_seq=int(os.environ.get("CLOVER_QWEN4_CTX", "32768")))
        tok_q4 = Qwen4TiktokenTokenizer(d)
        return Qwen4Backend(model_id, eng, tok_q4, tpl, _eos_ids(tok_q4, spec["eos"], 248046), spec["family"])
    if model_id == "clover-35b-a3b":
        eng = Clover35bEngine(lp, d, max_seq=int(os.environ.get("CLOVER35B_CTX", "32768")))
        tok = HFTokenizer(d / "tokenizer.json")
        return StatefulBackend(model_id, eng, tok, tpl, _eos_ids(tok, spec["eos"], 248046), spec["family"])
    if model_id == "nemotron-3.5-super-vl":
        eng = NemotronEngine(lp, d, max_seq=int(os.environ.get("CLOVER_NEMO_CTX", "32768")))
        tok = HFTokenizer(d / "tokenizer.json")
        return NemotronBackend(model_id, eng, tok, tpl, _eos_ids(tok, spec["eos"], 11), spec["family"])
    raise KeyError(model_id)


def _parse_specialist_urls(raw: str) -> dict[str, str]:
    """Parse `CLOVER_SPECIALIST_URLS` as JSON dict or `model=http://host:port,model2=http://...`."""
    s = (raw or "").strip()
    if not s:
        return {}
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return {MODEL_ALIASES.get(str(k).strip(), str(k).strip()): str(v).strip() for k, v in obj.items() if v}
        except ValueError:
            return {}
    out: dict[str, str] = {}
    for item in s.split(","):
        if "=" in item:
            k, _, v = item.partition("=")
            mk = MODEL_ALIASES.get(k.strip(), k.strip())
            if mk and v.strip():
                out[mk] = v.strip()
    return out


def build_backends(mode: str = "auto", responders: dict[str, Responder] | None = None,
                   log: Callable[[str], None] | None = None,
                   include_specialists: bool = False) -> dict[str, BackendBase]:
    """`mode`: `mock` (all mock), `real` (native only; unavailable models omitted), `auto` (native else mock)."""
    log = log or (lambda s: None)
    responders = responders or {}
    out: dict[str, BackendBase] = {}
    paths = discover_paths() if mode != "mock" else {}
    active_env = (os.environ.get("CLOVER_ACTIVE_MODELS") or "").strip()
    allowed = {m.strip() for m in active_env.split(",") if m.strip()} if active_env else set(DIRECT_MODELS)
    for mid in DIRECT_MODELS:
        if mid not in allowed:
            continue
        if mode == "mock":
            out[mid] = make_mock_backend(mid, responders.get(mid))
            continue
        try:
            be = make_native_backend(mid, paths.get(mid, {}))
            explicit_kimi = bool((os.environ.get("CLOVER_KIMI_URL") or "").strip())
            if isinstance(be, KimiBackend) and not explicit_kimi and not (KimiBackend.reachable(be.url) or be.native_available()):
                raise FileNotFoundError(f"kimi: {be.url} unreachable and no native engine")
            out[mid] = be
            log(f"[backends] {mid}: {be.kind} ready")
        except Exception as exc:
            if mode == "auto":
                out[mid] = make_mock_backend(mid, responders.get(mid))
                log(f"[backends] {mid}: native unavailable ({exc}); using mock")
            else:
                log(f"[backends] {mid}: unavailable ({exc})")

    spec_urls = _parse_specialist_urls(os.environ.get("CLOVER_SPECIALIST_URLS", ""))
    if include_specialists or spec_urls:
        for smid in SPECIALIST_MODELS:
            if smid in spec_urls and mode != "mock":
                out[smid] = RemoteOpenAIBackend(smid, spec_urls[smid], family=MODEL_SPECS[smid]["family"])
                log(f"[backends] specialist {smid}: remote-http -> {spec_urls[smid]}")
            elif include_specialists and mode in ("mock", "auto"):
                out[smid] = make_mock_backend(smid, responders.get(smid))
                log(f"[backends] specialist {smid}: mock ready")

    # Universal Native C11 + CUDA HG4/HG2 Models (`CLOVER_UNIVERSAL_HG_MODELS` JSON: `{"Qwen/Qwen3-8B": "/models/ported/..."}`)
    univ_raw = (os.environ.get("CLOVER_UNIVERSAL_HG_MODELS") or "").strip()
    if univ_raw and mode != "mock":
        try:
            univ_map = json.loads(univ_raw) if univ_raw.startswith("{") else dict(
                item.split("=", 1) for item in univ_raw.split(",") if "=" in item
            )
        except ValueError:
            univ_map = {}
        if isinstance(univ_map, dict) and univ_map:
            import hg_universal_backend as hub

            for umid, udir in univ_map.items():
                umid_s, udir_s = str(umid).strip(), str(udir).strip()
                if umid_s and udir_s and Path(udir_s).is_dir():
                    try:
                        be_u = hub.make_universal_hg_backend(umid_s, Path(udir_s))
                        out[umid_s] = be_u
                        log(f"[backends] universal {umid_s}: {be_u.kind} ready ({udir_s})")
                    except Exception as exc:
                        log(f"[backends] universal {umid_s}: failed to load ({exc})")

    # Distributed Multi-Node Replica Mesh (`CLOVER_MODEL_PEERS` JSON: `{"clover-35b-a3b": ["local", "http://node3:8080"]}`)
    peers_raw = (os.environ.get("CLOVER_MODEL_PEERS") or "").strip()
    if peers_raw.startswith("{") and mode != "mock":
        try:
            peers_cfg = json.loads(peers_raw)
        except ValueError:
            peers_cfg = {}
        if isinstance(peers_cfg, dict):
            from cluster_scheduler_mcp2 import ReplicaPoolBackend

            for raw_mid, endpoints in peers_cfg.items():
                mid = MODEL_ALIASES.get(str(raw_mid).strip(), str(raw_mid).strip())
                if not isinstance(endpoints, list) or not endpoints:
                    continue
                fam = MODEL_SPECS.get(mid, {}).get("family", "remote")
                replicas: list[tuple[str, BackendBase]] = []
                for ep in endpoints:
                    ep_s = str(ep).strip()
                    if ep_s == "local" and mid in out:
                        replicas.append(("local", out[mid]))
                    elif ep_s.startswith(("http://", "https://", "tsock://")):
                        replicas.append((ep_s, RemoteOpenAIBackend(mid, ep_s, family=fam)))
                if replicas:
                    out[mid] = ReplicaPoolBackend(mid, replicas) if len(replicas) > 1 else replicas[0][1]
                    log(f"[backends] mesh {mid}: {len(replicas)} replica(s) -> {[lbl for lbl, _ in replicas]}")
    return out
