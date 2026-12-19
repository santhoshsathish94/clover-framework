#!/usr/bin/env python3
"""
Clover OpenAI-Compatible SSE Server for Freefall + Qwen4-35B-A3B-HG4 (`clover_qwen4_freefall_server.py`)
========================================================================================================
Connects `walidboulanouar/freefall` (`v0.3.0`) directly to Clover's 3-Tier C11 `Qwen4-35B-A3B-HG4` engine
+ `Qwen4NativeVisionHG8Organ` (`vision_encoder.hg8` co-trained 27-layer ViT -> `[N_patches, 2048]` + 3D `M-RoPE`):

  1. Static System-Prompt Prefix Caching (`qwen4_hg4_save_prefix` / `restore_prefix` = `3.4 ms` restore!):
     Caches `messages[0]` (`Freefall`'s ~400-token system prompt) so subsequent turns skip 100% of system prefill.
  2. Native Co-Trained Vision (`vision_encoder.hg8`) + Exact CPU/GPU 3D `M-RoPE` (`NORM1000` `[0..1000]` grid!):
     Decodes `image_url` data URLs, downscales cleanly to `max_edge` (default `640` on CPU -> `~220` merged patches
     for crisp UI button text at `< 1.2s` CPU ViT latency, or `1024` on GPU), and feeds exact `(pt, ph, pw)` `M-RoPE`.
  3. Instant `thinking=off` (`<think>\\n\\n</think>\\n`) Token-by-Token SSE Streaming:
     Streams each decoded token immediately over SSE so `Freefall`'s `LineParser` executes `click X Y` on the
     first `\\n` while `Qwen4` continues writing `type "..."`!
"""
from __future__ import annotations

import asyncio
import base64
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
from PIL import Image
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route
import uvicorn


MODEL_DIR = Path(os.environ.get("CLOVER_QWEN4_DIR", "/srv/clover_reviews/cache/qwen4-35b"))
ENGINE_SO = Path(os.environ.get("CLOVER_QWEN4_SO", "/srv/qwen4_3tier/libqwen4_35b_hg4_engine.so"))
REPO_ROOT = Path(os.environ.get("CLOVER_REPO_ROOT", "/srv/clover_reviews/repo"))
MAX_IMG_EDGE = int(os.environ.get("CLOVER_VISION_MAX_EDGE", "640"))

for p in (
    "/srv/clover_freefall",
    str(Path(__file__).resolve().parent),
    str(REPO_ROOT / "clover-ai-system" / "system"),
    str(REPO_ROOT / "clover-ai-system" / "src" / "models" / "qwen4-35b-a3b"),
    str(REPO_ROOT / "clover-ai-system" / "src" / "models" / "media"),
):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)


class Qwen4FreefallRuntime:
    def __init__(self) -> None:
        from transformers import AutoTokenizer
        from qwen4_native_vision import Qwen4NativeVisionHG8Organ

        self.lock = threading.Lock()
        print(f"[Clover-Qwen4] Loading tokenizer from {MODEL_DIR}...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
        self.im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.vis_start = self.tok.convert_tokens_to_ids("<|vision_start|>")
        self.vis_end = self.tok.convert_tokens_to_ids("<|vision_end|>")
        self.img_pad = self.tok.convert_tokens_to_ids("<|image_pad|>")
        self.nl_ids = self.tok.encode("\n", add_special_tokens=False)
        self.eos_ids = {self.im_end, 248044, 248046}

        print(f"[Clover-Qwen4] Loading 3-tier C11 engine {ENGINE_SO}...", flush=True)
        self.lib = ctypes.CDLL(str(ENGINE_SO))
        self._bind_ctypes()
        rc = self.lib.qwen4_hg4_init(str(MODEL_DIR).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"qwen4_hg4_init failed: rc={rc}")
        self.isa_name = self.lib.qwen4_hg4_isa_name().decode()
        self.is_gpu = bool(self.lib.qwen4_hg4_is_gpu_resident())
        print(f"[Clover-Qwen4] Engine ready | GPU={self.is_gpu} | ISA={self.isa_name}", flush=True)

        print(f"[Clover-Qwen4] Loading native vision_encoder.hg8 (max_edge={MAX_IMG_EDGE})...", flush=True)
        self.vision = Qwen4NativeVisionHG8Organ(model_dir=MODEL_DIR, dev=0)
        self.vision_cache: dict[str, tuple[np.ndarray, list[int], float]] = {}

        self.cached_sys_hash: str | None = None
        self.cached_sys_len: int = 0
        self.metrics: list[dict[str, Any]] = []
        self._stt_model = None
        self._cms = None
        for cand in ("/srv/qwen4_3tier/libclover_micro_senses.so", r"C:\personal\qwen4-hg4-3tier\clover_micro_senses.dll"):
            if os.path.isfile(cand):
                try:
                    L = ctypes.CDLL(cand)
                    L.clover_ear_pcm16_metrics.argtypes = [
                        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
                    ]
                    self._cms = L
                    break
                except Exception:
                    pass

    def transcribe_wav(self, wav_bytes: bytes, language: str | None = None) -> dict[str, Any]:
        import wave
        t0 = time.perf_counter()
        ear_us = 0.0
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            rate = wf.getframerate()
            nch = wf.getnchannels()
            pcm = wf.readframes(wf.getnframes())
        arr = np.frombuffer(pcm[: (len(pcm) // 2) * 2], dtype=np.int16)
        if nch > 1:
            arr = arr[::nch]
        if self._cms and arr.size >= 2:
            te0 = time.perf_counter()
            db = ctypes.c_float(); zcr = ctypes.c_float(); sbit = ctypes.c_int()
            self._cms.clover_ear_pcm16_metrics(
                arr.ctypes.data_as(ctypes.c_void_p), int(arr.size),
                ctypes.byref(db), ctypes.byref(zcr), ctypes.byref(sbit)
            )
            ear_us = (time.perf_counter() - te0) * 1e6
            if db.value < -48.0:
                return {"text": "", "ear_gate_us": round(ear_us, 2), "stt_ms": 0.0, "gated_silence": True}

        audio_f32 = arr.astype(np.float32) * (1.0 / 32768.0)
        if rate != 16000 and audio_f32.size > 0:
            n_out = max(1, int(round(audio_f32.size * 16000.0 / float(rate))))
            audio_f32 = np.interp(
                np.linspace(0.0, audio_f32.size - 1, n_out, dtype=np.float32),
                np.arange(audio_f32.size, dtype=np.float32),
                audio_f32,
            ).astype(np.float32)

        if self._stt_model is None:
            from faster_whisper import WhisperModel
            stt_id = os.environ.get("CLOVER_WHISPER_MODEL", "base.en")
            self._stt_model = WhisperModel(stt_id, device="cpu", compute_type="int8", cpu_threads=4)

        segs, _ = self._stt_model.transcribe(audio_f32, language=language or None, beam_size=1, vad_filter=False)
        txt = " ".join(s.text.strip() for s in segs).strip()
        stt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[Clover-Ear STT] ear_gate={ear_us:.2f} us | stt={stt_ms:.1f} ms | text={txt!r}", flush=True)
        return {"text": txt, "ear_gate_us": round(ear_us, 2), "stt_ms": round(stt_ms, 2)}

    def _bind_ctypes(self) -> None:
        L = self.lib
        L.qwen4_hg4_init.argtypes = [ctypes.c_char_p]
        L.qwen4_hg4_init.restype = ctypes.c_int
        L.qwen4_hg4_isa_name.argtypes = []
        L.qwen4_hg4_isa_name.restype = ctypes.c_char_p
        L.qwen4_hg4_is_gpu_resident.argtypes = []
        L.qwen4_hg4_is_gpu_resident.restype = ctypes.c_int
        L.qwen4_hg4_cache_reset.argtypes = []
        L.qwen4_hg4_save_prefix.argtypes = []
        L.qwen4_hg4_save_prefix.restype = ctypes.c_int
        L.qwen4_hg4_restore_prefix.argtypes = [ctypes.c_int]
        L.qwen4_hg4_restore_prefix.restype = ctypes.c_int
        L.qwen4_hg4_cache_feed.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
        ]
        L.qwen4_hg4_cache_feed.restype = ctypes.c_int
        L.qwen4_hg4_cache_feed_argmax.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)
        ]
        L.qwen4_hg4_cache_feed_argmax.restype = ctypes.c_int
        L.qwen4_hg4_cache_feed_sample.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)
        ]
        L.qwen4_hg4_cache_feed_sample.restype = ctypes.c_int
        L.qwen4_hg4_cache_feed_mixed_mrope.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.qwen4_hg4_cache_feed_mixed_mrope.restype = ctypes.c_int

    def _encode_image_data_url(self, url: str) -> tuple[np.ndarray, list[int], float]:
        if url.startswith("data:"):
            _, b64 = url.split(",", 1)
            raw = base64.b64decode(b64)
        else:
            raw = base64.b64decode(url)
        digest = hashlib.sha1(raw).hexdigest()
        if digest in self.vision_cache:
            st, gthw, _ = self.vision_cache[digest]
            return st, gthw, 0.0

        t0 = time.perf_counter()
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = pil.size
        long_e = max(w, h)
        if long_e > MAX_IMG_EDGE:
            sc = MAX_IMG_EDGE / float(long_e)
            nw = max(32, int(round(w * sc / 32.0)) * 32)
            nh = max(32, int(round(h * sc / 32.0)) * 32)
            pil = pil.resize((nw, nh), Image.Resampling.BILINEAR)
        pkt = self.vision.encode_image(pil)
        f16 = np.frombuffer(base64.b64decode(pkt["states_f16_b64"]), dtype=np.float16)
        f32 = np.ascontiguousarray(f16.astype(np.float32).reshape(pkt["n_patches"], pkt["dim"]))
        ms = (time.perf_counter() - t0) * 1000.0
        if len(self.vision_cache) > 16:
            self.vision_cache.clear()
        self.vision_cache[digest] = (f32, pkt["grid_thw"], ms)
        return f32, pkt["grid_thw"], ms

    def _encode_role_header(self, role: str) -> list[int]:
        return [self.im_start] + self.tok.encode(f"{role}\n", add_special_tokens=False)

    def _encode_role_footer(self) -> list[int]:
        return [self.im_end] + self.nl_ids

    def stream_completion(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 96,
        temperature: float = 0.0,
        think_off: bool = True,
    ):
        with self.lock:
            t_req0 = time.perf_counter()
            prefix_ms = 0.0
            vision_ms = 0.0
            prefill_ms = 0.0

            # 1. Cache or restore static system message (`messages[0]`)!
            msg_start_idx = 0
            rope_cur = 0
            cache_len_base = 0
            if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
                sys_txt = messages[0]["content"]
                # Reinforce Qwen4 [0..1000] coordinate convention cleanly inside system prompt
                if "0..1000" not in sys_txt and "1000" not in sys_txt:
                    sys_txt = sys_txt + "\nNote: Coordinates X and Y use normalized 0..1000 screen coordinates (0,0 top-left; 1000,1000 bottom-right).\n"
                sys_hash = hashlib.sha256(sys_txt.encode("utf-8")).hexdigest()[:24]
                tp0 = time.perf_counter()
                if self.cached_sys_hash == sys_hash and self.cached_sys_len > 0:
                    rest = self.lib.qwen4_hg4_restore_prefix(self.cached_sys_len)
                    if rest == self.cached_sys_len:
                        msg_start_idx = 1
                        rope_cur = self.cached_sys_len
                        cache_len_base = self.cached_sys_len
                if msg_start_idx == 0:
                    self.lib.qwen4_hg4_cache_reset()
                    sys_ids = (
                        self._encode_role_header("system")
                        + self.tok.encode(sys_txt, add_special_tokens=False)
                        + self._encode_role_footer()
                    )
                    c_sys = (ctypes.c_int * len(sys_ids))(*sys_ids)
                    self.lib.qwen4_hg4_cache_feed(c_sys, len(sys_ids), None, None)
                    snap = self.lib.qwen4_hg4_save_prefix()
                    if snap > 0:
                        self.cached_sys_hash = sys_hash
                        self.cached_sys_len = snap
                    msg_start_idx = 1
                    rope_cur = len(sys_ids)
                    cache_len_base = len(sys_ids)
                prefix_ms = (time.perf_counter() - tp0) * 1000.0
            else:
                self.lib.qwen4_hg4_cache_reset()

            # 2. Build dynamic turn tokens + optional Vision soft embeddings + exact 3D M-RoPE `(pt, ph, pw)`!
            out_ids: list[int] = []
            pos3_rows: list[tuple[int, int, int]] = []
            soft_blocks: list[np.ndarray] = []
            total_soft = 0

            def add_1d(tids: list[int]) -> None:
                nonlocal rope_cur
                for tid in tids:
                    out_ids.append(int(tid))
                    pos3_rows.append((rope_cur, rope_cur, rope_cur))
                    rope_cur += 1

            for m in messages[msg_start_idx:]:
                role = str(m.get("role") or "user")
                add_1d(self._encode_role_header(role))
                content = m.get("content", "")
                if isinstance(content, str):
                    if content:
                        add_1d(self.tok.encode(content, add_special_tokens=False))
                elif isinstance(content, list):
                    for part in content:
                        ptype = part.get("type")
                        if ptype == "image_url":
                            iurl = (part.get("image_url") or {}).get("url", "")
                            if iurl:
                                st_f32, gthw, v_ms = self._encode_image_data_url(iurl)
                                vision_ms += v_ms
                                gt, gh, gw = int(gthw[0]), int(gthw[1]), int(gthw[2])
                                hm, wm = max(1, gh // 2), max(1, gw // 2)
                                add_1d([self.vis_start])
                                for _tf in range(gt):
                                    for r_i in range(hm):
                                        for c_i in range(wm):
                                            out_ids.append(-1 - total_soft)
                                            pos3_rows.append((rope_cur, rope_cur + r_i, rope_cur + c_i))
                                            total_soft += 1
                                soft_blocks.append(st_f32)
                                rope_cur += max(hm, wm)
                                add_1d([self.vis_end])
                        elif ptype == "text":
                            txt = part.get("text") or ""
                            if txt:
                                add_1d(self.tok.encode(txt, add_special_tokens=False))
                add_1d(self._encode_role_footer())

            # Assistant generation prompt (`<think>\n\n</think>\n` when `think_off=True`!)
            gen_hdr = self._encode_role_header("assistant")
            if think_off:
                gen_hdr += self.tok.encode("<think>\n\n</think>\n", add_special_tokens=False)
            add_1d(gen_hdr)

            # 3. Execute prefill (`mixed_mrope` if image patches present, else fast `cache_feed_argmax`)
            t_pf0 = time.perf_counter()
            best_tok = ctypes.c_int(0)
            c_ids = (ctypes.c_int * len(out_ids))(*out_ids)
            if total_soft > 0:
                soft_cat = np.ascontiguousarray(np.vstack(soft_blocks), dtype=np.float32)
                pos3_arr = np.ascontiguousarray(pos3_rows, dtype=np.int32)
                post_delta = int(rope_cur - (cache_len_base + len(out_ids)))
                rc = self.lib.qwen4_hg4_cache_feed_mixed_mrope(
                    c_ids,
                    soft_cat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    None,
                    ctypes.c_int(total_soft),
                    pos3_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    ctypes.c_int(post_delta),
                    ctypes.c_int(len(out_ids)),
                    ctypes.byref(best_tok),
                    None,
                    None,
                )
            else:
                rc = self.lib.qwen4_hg4_cache_feed_argmax(c_ids, len(out_ids), ctypes.byref(best_tok))
            if rc < 0:
                raise RuntimeError(f"Prefill failed: rc={rc}")
            prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

            # 4. Stream decoded tokens one by one so Freefall acts on the first `\n`!
            t_dec0 = time.perf_counter()
            first_line_ms: float | None = None
            gen_ids: list[int] = []
            cur_id = int(best_tok.value)
            accum_txt = ""

            for step in range(max_tokens):
                if cur_id in self.eos_ids:
                    break
                gen_ids.append(cur_id)
                piece = self.tok.decode([cur_id], skip_special_tokens=False)
                accum_txt += piece
                if first_line_ms is None and "\n" in accum_txt:
                    first_line_ms = (time.perf_counter() - t_req0) * 1000.0
                yield piece, None

                if step + 1 >= max_tokens:
                    break
                nxt = ctypes.c_int(0)
                in1 = (ctypes.c_int * 1)(cur_id)
                if temperature > 1e-4:
                    rc = self.lib.qwen4_hg4_cache_feed_sample(
                        in1, 1, ctypes.c_float(temperature), ctypes.c_float(0.9),
                        ctypes.c_uint64(int(time.time_ns()) & 0xFFFFFFFFFFFFFFFF), ctypes.byref(nxt)
                    )
                else:
                    rc = self.lib.qwen4_hg4_cache_feed_argmax(in1, 1, ctypes.byref(nxt))
                if rc < 0:
                    break
                cur_id = int(nxt.value)

            dec_ms = (time.perf_counter() - t_dec0) * 1000.0
            dec_steps = max(1, len(gen_ids) - 1)
            rec = {
                "ts": round(time.time(), 3),
                "prefix_cached": self.cached_sys_len if msg_start_idx == 1 else 0,
                "delta_tokens": len(out_ids),
                "soft_vis_patches": total_soft,
                "gen_tokens": len(gen_ids),
                "prefix_ms": round(prefix_ms, 2),
                "vision_ms": round(vision_ms, 2),
                "prefill_ms": round(prefill_ms, 2),
                "first_action_line_ms": round(first_line_ms or ((time.perf_counter() - t_req0) * 1000.0), 2),
                "decode_ms": round(dec_ms, 2),
                "decode_tok_s": round(dec_steps / (dec_ms / 1000.0), 2) if dec_ms > 0.5 else 0.0,
                "output": accum_txt,
            }
            self.metrics.append(rec)
            print(f"[Clover-Qwen4 Turn] {json.dumps(rec)}", flush=True)
            yield "", rec


RUNTIME: Qwen4FreefallRuntime | None = None


def get_rt() -> Qwen4FreefallRuntime:
    global RUNTIME
    if RUNTIME is None:
        RUNTIME = Qwen4FreefallRuntime()
    return RUNTIME


async def health(request: Request) -> JSONResponse:
    rt = get_rt()
    return JSONResponse({
        "ok": True,
        "model": "qwen4-35b-a3b-hg4",
        "isa": rt.isa_name,
        "gpu_resident": rt.is_gpu,
        "cached_sys_tokens": rt.cached_sys_len,
        "turns": len(rt.metrics),
        "recent_metrics": rt.metrics[-5:],
    })


async def list_models(request: Request) -> JSONResponse:
    return JSONResponse({
        "object": "list",
        "data": [{"id": "qwen4-35b-a3b", "object": "model", "owned_by": "clover"}],
    })


async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages") or []
    max_tokens = min(int(body.get("max_tokens") or 96), 256)
    temperature = float(body.get("temperature") or 0.0)
    stream = bool(body.get("stream", True))
    # Default thinking OFF for interactive real-time GUI actions unless explicitly requested
    re_eff = str(body.get("reasoning_effort") or "none").lower()
    think_flag = body.get("think", False)
    think_off = (re_eff in ("none", "off", "")) and not bool(think_flag)

    rt = get_rt()
    model_id = str(body.get("model") or "qwen4-35b-a3b")
    cid = f"chatcmpl-{int(time.time() * 1000)}"

    if not stream:
        loop = asyncio.get_running_loop()
        def _run_sync():
            parts = []
            meta = {}
            for p, m in rt.stream_completion(messages, max_tokens=max_tokens, temperature=temperature, think_off=think_off):
                if p:
                    parts.append(p)
                if m:
                    meta = m
            return "".join(parts), meta
        full_text, meta = await loop.run_in_executor(None, _run_sync)
        return JSONResponse({
            "id": cid,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": meta.get("delta_tokens", 0) + meta.get("prefix_cached", 0),
                "completion_tokens": meta.get("gen_tokens", 0),
                "total_tokens": meta.get("delta_tokens", 0) + meta.get("prefix_cached", 0) + meta.get("gen_tokens", 0),
            },
            "clover_metrics": meta,
        })

    q: asyncio.Queue[str | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _producer():
        try:
            for piece, meta in rt.stream_completion(messages, max_tokens=max_tokens, temperature=temperature, think_off=think_off):
                if piece:
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                    loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(chunk)}\n\n")
                if meta is not None:
                    end_chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": meta.get("delta_tokens", 0) + meta.get("prefix_cached", 0),
                            "completion_tokens": meta.get("gen_tokens", 0),
                            "total_tokens": meta.get("delta_tokens", 0) + meta.get("prefix_cached", 0) + meta.get("gen_tokens", 0),
                        },
                    }
                    loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(end_chunk)}\n\n")
        finally:
            loop.call_soon_threadsafe(q.put_nowait, "data: [DONE]\n\n")
            loop.call_soon_threadsafe(q.put_nowait, None)

    threading.Thread(target=_producer, daemon=True).start()

    async def _sse_gen():
        while True:
            item = await q.get()
            if item is None:
                break
            yield item

    return StreamingResponse(_sse_gen(), media_type="text/event-stream")


async def audio_transcriptions(request: Request) -> JSONResponse:
    form = await request.form()
    fobj = form.get("file")
    lang = str(form.get("language") or "").strip() or None
    wav_bytes = await fobj.read() if fobj is not None else b""
    rt = get_rt()
    loop = asyncio.get_running_loop()
    res = await loop.run_in_executor(None, lambda: rt.transcribe_wav(wav_bytes, lang))
    return JSONResponse(res)


app = Starlette(routes=[
    Route("/health", health, methods=["GET"]),
    Route("/v1/models", list_models, methods=["GET"]),
    Route("/v1/chat/completions", chat_completions, methods=["POST"]),
    Route("/v1/audio/transcriptions", audio_transcriptions, methods=["POST"]),
])


if __name__ == "__main__":
    get_rt()
    port = int(os.environ.get("PORT", "8091"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
