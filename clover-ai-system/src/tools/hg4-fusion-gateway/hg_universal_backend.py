"""Universal Native C11 + CUDA `HG4-16R` / `HG2-16R` Backend (`hg_universal_backend.py`).

100% Clover-owned runtime — ZERO `llama.cpp`, ZERO `vLLM`, ZERO `PyTorch`, ZERO `transformers`.
Connects any Hugging Face checkpoint converted via `convert_to_hg.py` directly to
`libuniversal_hg4_engine` (`.so` / `.dll`) + `libhg_cuda_accel` (`sm_80/86/89/90`).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS_DIR = HERE.parent
SRC_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import backends as B
import convert_to_hg as cth

_IS_WIN = platform.system() == "Windows"
_SO = ".dll" if _IS_WIN else (".dylib" if platform.system() == "Darwin" else ".so")
UHG_INDEX_MAGIC = b"UHG1"

FORBIDDEN_EXPORT_OWNERS = frozenset({"santhoshsathish94", "clover-framework", "cloverai"})


def compile_universal_engine(lib_dir: Path | None = None, force: bool = False) -> Path:
    """Compile `universal_hg4_engine.c` -> `libuniversal_hg4_engine.{so,dll}` with plain gcc/clang."""
    c_src = SRC_ROOT / "models" / "universal" / "universal_hg4_engine.c"
    if not c_src.is_file():
        raise FileNotFoundError(f"Missing C11 universal engine source: {c_src}")
    if lib_dir is None:
        env_d = (os.environ.get("CLOVER_NATIVE_LIB_DIR") or "").split(os.pathsep)[0].strip()
        lib_dir = Path(env_d) if env_d else (Path.home() / ".cache" / "clover-hg" / "bin")
    lib_dir.mkdir(parents=True, exist_ok=True)
    so_out = lib_dir / f"libuniversal_hg4_engine{_SO}"
    if not force and so_out.is_file() and so_out.stat().st_mtime >= c_src.stat().st_mtime:
        return so_out
    prebuilt = Path(os.environ.get("CLOVER_PREBUILT_BIN", "/app/bin")) / f"libuniversal_hg4_engine{_SO}"
    if not force and prebuilt.is_file() and prebuilt.resolve() != so_out.resolve():
        shutil.copy2(prebuilt, so_out)
        return so_out

    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
    if not cc and _IS_WIN:
        mingw_gcc = Path(r"C:\msys64\mingw64\bin\gcc.exe")
        if mingw_gcc.is_file():
            cc = str(mingw_gcc)
            os.environ["PATH"] = f"{mingw_gcc.parent};{os.environ.get('PATH', '')}"
    if not cc:
        raise RuntimeError("C11 compiler (`gcc` or `clang`) not found to compile `libuniversal_hg4_engine`.")

    cmd = [cc, "-O3", "-fopenmp", "-ffp-contract=off", "-shared"]
    if not _IS_WIN:
        cmd.append("-fPIC")
    cmd.extend([str(c_src), "-o", str(so_out), "-lm"])
    if not _IS_WIN:
        cmd.append("-ldl")
    subprocess.check_call(cmd)
    return so_out


def _compute_rope_inv_freq(cfg: dict[str, Any], rot_dim: int) -> np.ndarray:
    theta = float(cfg.get("rope_theta") or (cfg.get("rope_parameters") or {}).get("rope_theta") or 10000.0)
    half = rot_dim // 2
    idx = np.arange(0, rot_dim, 2, dtype=np.float64)[:half]
    inv = 1.0 / (theta ** (idx / float(rot_dim)))

    rscale = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    if isinstance(rscale, dict):
        rtype = str(rscale.get("rope_type") or rscale.get("type") or "default").lower()
        factor = float(rscale.get("factor") or 1.0)
        if rtype == "linear" and factor > 0.0:
            inv = inv / factor
        elif rtype == "llama3" and factor > 0.0:
            low_f = float(rscale.get("low_freq_factor") or 1.0)
            high_f = float(rscale.get("high_freq_factor") or 4.0)
            orig_ctx = float(rscale.get("original_max_position_embeddings") or 8192.0)
            low_wavelen = orig_ctx / low_f
            high_wavelen = orig_ctx / high_f
            wavelens = (2.0 * math.pi) / inv
            scaled = np.where(wavelens > low_wavelen, inv / factor, inv)
            smooth = (orig_ctx / wavelens - low_f) / max(high_f - low_f, 1e-6)
            mid = (1.0 - smooth) * (inv / factor) + smooth * inv
            inv = np.where((wavelens >= high_wavelen) & (wavelens <= low_wavelen), mid, scaled)
    return inv.astype(np.float32)


def build_uhg_binary_index(hg_dir: Path, force: bool = False) -> dict[str, Any]:
    """Build zero-copy `uhg_index.bin` + `uhg_1d_weights.bin` from `config.json` + `hg_manifest.json`."""
    hg_dir = Path(hg_dir).resolve()
    idx_path = hg_dir / "uhg_index.bin"
    w1d_path = hg_dir / "uhg_1d_weights.bin"
    meta_json_path = hg_dir / "uhg_arch.json"
    if not force and idx_path.is_file() and w1d_path.is_file() and meta_json_path.is_file():
        return json.loads(meta_json_path.read_text(encoding="utf-8"))

    raw_cfg = json.loads((hg_dir / "config.json").read_text(encoding="utf-8"))
    cfg = dict(raw_cfg.get("text_config") or raw_cfg)
    if "tie_word_embeddings" not in cfg and "tie_word_embeddings" in raw_cfg:
        cfg["tie_word_embeddings"] = raw_cfg["tie_word_embeddings"]

    manifest = json.loads((hg_dir / "hg_manifest.json").read_text(encoding="utf-8"))
    q_map: dict[str, dict[str, Any]] = {
        e["name"]: e for e in manifest.get("tensors", []) if isinstance(e, dict) and "file" in e
    }
    pt_map: dict[str, np.ndarray] = {}
    pt_file = hg_dir / "passthrough.safetensors"
    if pt_file.is_file():
        for name, arr, _ in cth.iter_safetensor_file(pt_file):
            pt_map[name] = np.ascontiguousarray(arr.astype(np.float32, copy=False))

    def _find_q(*cands: str) -> str:
        for c in cands:
            if c in q_map:
                return str(q_map[c]["file"])
        return ""

    def _find_pt(*cands: str) -> np.ndarray | None:
        for c in cands:
            if c in pt_map:
                return pt_map[c]
            # Rarely a tiny matrix might have been quantized if numel >= min_numel; unpack to FP32 if needed
            if c in q_map:
                blob = (hg_dir / q_map[c]["file"]).read_bytes()
                w_rot, pd, ro, ko, _, _, _ = cth.unpack_matrix_hg_rotated(blob)
                return np.ascontiguousarray((cth.fwht128_np(w_rot) * pd[None, :])[:ro, :ko], dtype=np.float32)
        return None

    mtype = str(cfg.get("model_type") or "").lower()
    n_layers = int(cfg["num_hidden_layers"])
    d_model = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads") or n_heads)
    head_dim = int(cfg.get("head_dim") or (d_model // n_heads))
    p_rot = float(cfg.get("partial_rotary_factor") or (cfg.get("rope_parameters") or {}).get("partial_rotary_factor") or 1.0)
    rot_dim = max(2, (int(round(head_dim * p_rot)) // 2) * 2)

    ffn_dim = int(cfg.get("intermediate_size") or (d_model * 4))
    vocab_size = int(cfg["vocab_size"])
    rms_eps = float(cfg.get("rms_norm_eps") or cfg.get("layer_norm_epsilon") or 1e-6)

    is_gemma = mtype in ("gemma", "gemma2", "gemma3", "gemma3_text")
    act_str = str(cfg.get("hidden_act") or cfg.get("hidden_activation") or "silu").lower()
    act_kind = 1 if ("gelu" in act_str) else 0
    norm_add_one = 1 if is_gemma else 0
    embed_scale = math.sqrt(float(d_model)) if is_gemma else float(cfg.get("embedding_multiplier") or 1.0)
    attn_softcap = float(cfg.get("attn_logit_softcapping") or 0.0)
    final_softcap = float(cfg.get("final_logit_softcapping") or 0.0)
    q_pre_attn = cfg.get("query_pre_attn_scalar")
    attn_scale = (1.0 / math.sqrt(float(q_pre_attn))) if q_pre_attn else (1.0 / math.sqrt(float(head_dim)))

    n_experts = int(cfg.get("num_local_experts") or cfg.get("num_experts") or cfg.get("n_routed_experts") or 0)
    moe_top_k = int(cfg.get("num_experts_per_tok") or cfg.get("moe_top_k") or (2 if n_experts > 0 else 0))
    moe_ffn_dim = int(cfg.get("moe_intermediate_size") or ffn_dim)
    norm_topk_prob = 1 if bool(cfg.get("norm_topk_prob", True)) else 0
    routed_scaling = float(cfg.get("routed_scaling_factor") or 1.0)
    shared_ffn_dim = int(cfg.get("shared_expert_intermediate_size") or moe_ffn_dim)

    emb_rel = _find_q(
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "transformer.wte.weight",
        "embed_tokens.weight",
    )
    if not emb_rel:
        raise ValueError(f"Unsupported architecture (`{mtype}`): could not locate `embed_tokens.weight` in {hg_dir}")
    # Infer true padded/unpadded vocab size from embedding matrix if config differs
    emb_meta = next(e for e in manifest["tensors"] if e.get("file") == emb_rel)
    vocab_size = int(emb_meta["orig_shape"][0])

    lm_rel = _find_q("lm_head.weight", "language_model.lm_head.weight", "model.lm_head.weight")
    tie_emb = 1 if (bool(cfg.get("tie_word_embeddings", False)) or not lm_rel) else 0

    w1d_chunks: list[bytes] = []
    w1d_off = 0
    NULL_OFF = 0xFFFFFFFFFFFFFFFF

    def _pack_1d(arr: np.ndarray | None) -> int:
        nonlocal w1d_off
        if arr is None:
            return NULL_OFF
        b = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        cur = w1d_off
        w1d_chunks.append(b)
        w1d_off += len(b)
        return cur

    def _pack_str(s: str) -> bytes:
        sb = s.encode("utf-8")
        return struct_pack("<H", len(sb)) + sb

    import struct
    struct_pack = struct.pack

    inv_freq_off = _pack_1d(_compute_rope_inv_freq(cfg, rot_dim))
    final_norm_arr = _find_pt(
        "model.norm.weight", "language_model.model.norm.weight", "transformer.ln_f.weight", "norm.weight"
    )
    if final_norm_arr is None:
        raise ValueError(f"Could not locate final RMSNorm weight in {hg_dir}")
    final_norm_off = _pack_1d(final_norm_arr)
    lm_bias_off = _pack_1d(_find_pt("lm_head.bias", "language_model.lm_head.bias"))

    # Detect prefix & Gemma2 4-norm layout from Layer 0
    lpfx = "model.layers"
    for cand_p in ("model.layers", "language_model.model.layers", "transformer.h"):
        if any(k.startswith(f"{cand_p}.0.") for k in list(q_map) + list(pt_map)):
            lpfx = cand_p
            break

    has_gemma2_4norms = 1 if _find_pt(f"{lpfx}.0.pre_feedforward_layernorm.weight") is not None else 0
    has_shared_exp = 1 if (
        n_experts > 0 and bool(_find_q(
            f"{lpfx}.0.mlp.shared_expert.gate_proj.weight",
            f"{lpfx}.0.mlp.shared_experts.gate_proj.weight",
            f"{lpfx}.0.mlp.shared_expert.gate_up_proj.weight",
        ))
    ) else 0

    layer_blobs: list[bytes] = []
    for l in range(n_layers):
        p = f"{lpfx}.{l}"
        in_ln = _find_pt(f"{p}.input_layernorm.weight", f"{p}.ln_1.weight", f"{p}.attention_norm.weight")
        pa_ln = _find_pt(f"{p}.post_attention_layernorm.weight", f"{p}.ln_2.weight", f"{p}.ffn_norm.weight")
        pre_ffn_ln = _find_pt(f"{p}.pre_feedforward_layernorm.weight")
        post_ffn_ln = _find_pt(f"{p}.post_feedforward_layernorm.weight")

        qb = _find_pt(f"{p}.self_attn.q_proj.bias", f"{p}.attention.wq.bias")
        kb = _find_pt(f"{p}.self_attn.k_proj.bias", f"{p}.attention.wk.bias")
        vb = _find_pt(f"{p}.self_attn.v_proj.bias", f"{p}.attention.wv.bias")
        ob = _find_pt(f"{p}.self_attn.o_proj.bias", f"{p}.attention.wo.bias")

        qn = _find_pt(f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.q_layernorm.weight")
        kn = _find_pt(f"{p}.self_attn.k_norm.weight", f"{p}.self_attn.k_layernorm.weight")
        qn_per_head = 1 if (qn is None or qn.size == head_dim) else 0

        rw = _find_pt(f"{p}.mlp.gate.weight", f"{p}.block_sparse_moe.gate.weight") if n_experts > 0 else None
        rb = _find_pt(f"{p}.mlp.gate.bias", f"{p}.block_sparse_moe.gate.bias") if n_experts > 0 else None
        sgw = _find_pt(f"{p}.mlp.shared_expert_gate.weight") if has_shared_exp else None

        offs_13 = [
            _pack_1d(in_ln), _pack_1d(pa_ln), _pack_1d(pre_ffn_ln), _pack_1d(post_ffn_ln),
            _pack_1d(qb), _pack_1d(kb), _pack_1d(vb), _pack_1d(ob),
            _pack_1d(qn), _pack_1d(kn), _pack_1d(rw), _pack_1d(rb), _pack_1d(sgw),
        ]
        rec = bytearray(struct_pack("<13QI", *offs_13, qn_per_head))

        q_rel = _find_q(f"{p}.self_attn.q_proj.weight", f"{p}.attention.wq.weight")
        k_rel = _find_q(f"{p}.self_attn.k_proj.weight", f"{p}.attention.wk.weight")
        v_rel = _find_q(f"{p}.self_attn.v_proj.weight", f"{p}.attention.wv.weight")
        qkv_rel = _find_q(f"{p}.self_attn.qkv_proj.weight")
        o_rel = _find_q(f"{p}.self_attn.o_proj.weight", f"{p}.self_attn.dense.weight", f"{p}.attention.wo.weight")

        gp_rel = _find_q(f"{p}.mlp.gate_proj.weight", f"{p}.feed_forward.w1.weight") if n_experts == 0 else ""
        up_rel = _find_q(f"{p}.mlp.up_proj.weight", f"{p}.feed_forward.w3.weight") if n_experts == 0 else ""
        gup_rel = _find_q(f"{p}.mlp.gate_up_proj.weight") if n_experts == 0 else ""
        dn_rel = _find_q(f"{p}.mlp.down_proj.weight", f"{p}.feed_forward.w2.weight") if n_experts == 0 else ""

        for s_rel in (q_rel, k_rel, v_rel, qkv_rel, o_rel, gp_rel, up_rel, gup_rel, dn_rel):
            rec.extend(_pack_str(s_rel))

        if n_experts > 0:
            for e in range(n_experts):
                eg = _find_q(f"{p}.mlp.experts.{e}.gate_proj.weight", f"{p}.block_sparse_moe.experts.{e}.w1.weight")
                eu = _find_q(f"{p}.mlp.experts.{e}.up_proj.weight", f"{p}.block_sparse_moe.experts.{e}.w3.weight")
                ed = _find_q(f"{p}.mlp.experts.{e}.down_proj.weight", f"{p}.block_sparse_moe.experts.{e}.w2.weight")
                egu = _find_q(f"{p}.mlp.experts.{e}.gate_up_proj.weight")
                for s_rel in (eg, eu, ed, egu):
                    rec.extend(_pack_str(s_rel))
            if has_shared_exp:
                sg = _find_q(f"{p}.mlp.shared_expert.gate_proj.weight", f"{p}.mlp.shared_experts.gate_proj.weight")
                su = _find_q(f"{p}.mlp.shared_expert.up_proj.weight", f"{p}.mlp.shared_experts.up_proj.weight")
                sd = _find_q(f"{p}.mlp.shared_expert.down_proj.weight", f"{p}.mlp.shared_experts.down_proj.weight")
                sgu = _find_q(f"{p}.mlp.shared_expert.gate_up_proj.weight", f"{p}.mlp.shared_experts.gate_up_proj.weight")
                for s_rel in (sg, su, sd, sgu):
                    rec.extend(_pack_str(s_rel))

        layer_blobs.append(bytes(rec))

    max_pos = min(int(cfg.get("max_position_embeddings") or 8192), 16384)
    u_hdr = [
        n_layers, d_model, ffn_dim, vocab_size,
        n_heads, n_kv_heads, head_dim, rot_dim,
        0, act_kind, norm_add_one, tie_emb,
        n_experts, moe_top_k, moe_ffn_dim, norm_topk_prob,
        has_shared_exp, shared_ffn_dim, has_gemma2_4norms, max_pos,
        0, 0, 0, 0,
    ]
    f_hdr = [rms_eps, embed_scale, routed_scaling, attn_softcap, final_softcap, attn_scale]

    idx_buf = bytearray()
    idx_buf.extend(UHG_INDEX_MAGIC)
    idx_buf.extend(struct_pack("<24I6f", *u_hdr, *f_hdr))
    idx_buf.extend(struct_pack("<3Q", inv_freq_off, final_norm_off, lm_bias_off))
    idx_buf.extend(_pack_str(emb_rel))
    idx_buf.extend(_pack_str("" if tie_emb else lm_rel))
    for lb in layer_blobs:
        idx_buf.extend(lb)

    tmp_idx = hg_dir / "uhg_index.bin.tmp"
    tmp_w1d = hg_dir / "uhg_1d_weights.bin.tmp"
    tmp_idx.write_bytes(bytes(idx_buf))
    tmp_w1d.write_bytes(b"".join(w1d_chunks))
    tmp_w1d.replace(w1d_path)
    tmp_idx.replace(idx_path)

    arch_info = {
        "model_type": mtype or "transformer",
        "n_layers": n_layers,
        "hidden_size": d_model,
        "ffn_dim": ffn_dim,
        "vocab_size": vocab_size,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "n_experts": n_experts,
        "moe_top_k": moe_top_k,
        "tie_word_embeddings": bool(tie_emb),
        "max_seq": max_pos,
        "summary": manifest.get("summary") or {},
    }
    meta_json_path.write_text(json.dumps(arch_info, indent=2), encoding="utf-8")
    return arch_info


class UniversalHGEngine(B.EngineAdapter):
    """Native C11 + CUDA `libuniversal_hg4_engine` adapter with exact O(1) KV cache truncation."""

    name = "libuniversal_hg4_engine"
    supports_truncate = True

    def __init__(self, lib_path: Path, hg_dir: Path, arch_info: dict[str, Any], max_seq: int = 8192):
        self.vocab = int(arch_info["vocab_size"])
        self.hidden = int(arch_info["hidden_size"])
        self.max_seq = int(max_seq)
        self._logits = np.zeros(self.vocab, dtype=np.float32)

        # Copy `.so`/`.dll` to a distinct inode per model directory (`shutil.copy2`, NOT `os.link`,
        # because glibc `dlopen` deduplicates by `(st_dev, st_ino)`!) so multiple Universal models never share C globals.
        slug = hashlib.sha1(str(hg_dir.resolve()).encode("utf-8")).hexdigest()[:10]
        inst_lib = lib_path.parent / f"libuniversal_hg4_{slug}{_SO}"
        if not inst_lib.is_file() or inst_lib.stat().st_mtime < lib_path.stat().st_mtime:
            shutil.copy2(lib_path, inst_lib)

        if _IS_WIN and hasattr(os, "add_dll_directory"):
            mingw_bin = Path(r"C:\msys64\mingw64\bin")
            if mingw_bin.is_dir():
                os.add_dll_directory(str(mingw_bin))
        lib = B._load_cdll(inst_lib)
        lib.uhg_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.uhg_init.restype = ctypes.c_int
        lib.uhg_cache_reset.argtypes = []
        lib.uhg_cache_reset.restype = None
        lib.uhg_cache_truncate.argtypes = [ctypes.c_int]
        lib.uhg_cache_truncate.restype = ctypes.c_int
        lib.uhg_cache_len.argtypes = []
        lib.uhg_cache_len.restype = ctypes.c_int
        lib.uhg_cache_feed.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        lib.uhg_cache_feed.restype = ctypes.c_int
        if hasattr(lib, "uhg_cache_feed_argmax"):
            lib.uhg_cache_feed_argmax.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            lib.uhg_cache_feed_argmax.restype = ctypes.c_int
            self._has_argmax = True
        else:
            self._has_argmax = False
        if hasattr(lib, "uhg_multi_slot_step"):
            lib.uhg_multi_slot_step.argtypes = [
                ctypes.POINTER(ctypes.c_int),  # h_ids
                ctypes.POINTER(ctypes.c_int),  # h_slots
                ctypes.POINTER(ctypes.c_int),  # h_pos
                ctypes.c_int,                  # T
                ctypes.c_int,                  # slot_stride
                ctypes.POINTER(ctypes.c_int),  # h_out_rows
                ctypes.c_int,                  # n_out
                ctypes.POINTER(ctypes.c_int),  # h_out_argmax
                ctypes.POINTER(ctypes.c_float),  # h_out_logits
            ]
            lib.uhg_multi_slot_step.restype = ctypes.c_int
            self._has_multi_slot = True
        else:
            self._has_multi_slot = False
        if hasattr(lib, "uhg_is_gpu_resident"):
            lib.uhg_is_gpu_resident.argtypes = []
            lib.uhg_is_gpu_resident.restype = ctypes.c_int
        lib.uhg_isa_name.argtypes = []
        lib.uhg_isa_name.restype = ctypes.c_char_p

        rc = lib.uhg_init(str(hg_dir).encode("utf-8"), int(max_seq))
        if rc != 0:
            raise RuntimeError(f"uhg_init({hg_dir}) failed with rc={rc}")
        self.lib = lib
        self.gpu_resident = bool(lib.uhg_is_gpu_resident()) if hasattr(lib, "uhg_is_gpu_resident") else False
        self.isa_name = (lib.uhg_isa_name() or b"").decode("utf-8", errors="replace")

    def reset(self) -> None:
        self.lib.uhg_cache_reset()

    def truncate(self, n: int) -> None:
        self.lib.uhg_cache_truncate(int(n))

    def cache_len(self) -> int:
        return int(self.lib.uhg_cache_len())

    def feed(self, ids: list[int]) -> np.ndarray:
        arr = (ctypes.c_int * len(ids))(*ids)
        rc = self.lib.uhg_cache_feed(arr, len(ids), self._logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc < 0:
            raise RuntimeError(f"uhg_cache_feed failed rc={rc}")
        return self._logits.copy()

    def feed_argmax(self, ids: list[int]) -> int:
        if self._has_argmax:
            arr = (ctypes.c_int * len(ids))(*ids)
            best = ctypes.c_int(0)
            rc = self.lib.uhg_cache_feed_argmax(arr, len(ids), ctypes.byref(best))
            if rc < 0:
                raise RuntimeError(f"uhg_cache_feed_argmax failed rc={rc}")
            return int(best.value)
        return int(np.argmax(self.feed(ids)))

    def multi_slot_step(
        self,
        ids: list[int],
        slots: list[int],
        pos: list[int],
        slot_stride: int,
        out_rows: list[int],
        want_logits: bool = False,
    ) -> tuple[list[int], np.ndarray | None]:
        """Run one shared-weight, wall-isolated multi-user forward step across `len(ids)` stacked tokens."""
        if not self._has_multi_slot:
            raise RuntimeError("libuniversal_hg4_engine was compiled without uhg_multi_slot_step")
        T = len(ids)
        n_out = len(out_rows)
        c_ids = (ctypes.c_int * T)(*ids)
        c_slots = (ctypes.c_int * T)(*slots)
        c_pos = (ctypes.c_int * T)(*pos)
        c_rows = (ctypes.c_int * max(1, n_out))(*out_rows) if n_out > 0 else ctypes.POINTER(ctypes.c_int)()
        c_arg = (ctypes.c_int * max(1, n_out))()
        lg_arr = np.zeros((n_out, self.vocab), dtype=np.float32) if (want_logits and n_out > 0) else None
        c_lg = (
            lg_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if lg_arr is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        rc = self.lib.uhg_multi_slot_step(
            c_ids, c_slots, c_pos, int(T), int(slot_stride),
            c_rows, int(n_out), c_arg if n_out > 0 else ctypes.POINTER(ctypes.c_int)(), c_lg,
        )
        if rc < 0:
            raise RuntimeError(f"uhg_multi_slot_step failed rc={rc} (T={T}, n_out={n_out}, stride={slot_stride})")
        return [int(c_arg[i]) for i in range(n_out)], lg_arr

    def generate_multi_slot(
        self,
        prompt_ids_list: list[list[int]],
        max_new_list: int | list[int],
        eos_ids: set[int] | None = None,
    ) -> tuple[list[list[int]], dict[str, Any]]:
        """
        Slot-Isolated Multi-User Token Clubbing Generator:
        Stacks `B` completely distinct user prompts into ONE weight-shared prefill matrix `[M_prefill, D]`
        and steps all active users in lockstep multi-slot decode (`[B_active, D]`), guaranteeing that
        User `u`'s output tokens depend strictly on User `u`'s own prompt (`batched[u] == solo[u]`).
        """
        B_users = len(prompt_ids_list)
        if B_users == 0:
            return [], {"n_users": 0}
        eos = set(eos_ids or ())
        if isinstance(max_new_list, int):
            budgets = [max(1, int(max_new_list))] * B_users
        else:
            budgets = [max(1, int(m)) for m in max_new_list]

        slot_stride = self.max_seq // max(1, B_users)
        if slot_stride < 4:
            raise ValueError(f"Too many concurrent slots ({B_users}) for max_seq={self.max_seq}")

        clipped_prompts: list[list[int]] = []
        for u, p_ids in enumerate(prompt_ids_list):
            if not p_ids:
                raise ValueError(f"User slot {u} prompt_ids must be non-empty")
            max_p = max(1, slot_stride - budgets[u] - 1)
            clipped_prompts.append(list(p_ids[-max_p:]) if len(p_ids) > max_p else list(p_ids))

        # 1. Clubbed Prefill across all `B_users` independent prompts in ONE pass
        flat_ids: list[int] = []
        flat_slots: list[int] = []
        flat_pos: list[int] = []
        out_rows: list[int] = []
        for u, p_ids in enumerate(clipped_prompts):
            flat_ids.extend(p_ids)
            flat_slots.extend([u] * len(p_ids))
            flat_pos.extend(range(len(p_ids)))
            out_rows.append(len(flat_ids) - 1)

        t0 = time.perf_counter()
        first_toks, _ = self.multi_slot_step(flat_ids, flat_slots, flat_pos, slot_stride, out_rows)
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        gen_out: list[list[int]] = [[] for _ in range(B_users)]
        cur_pos = [len(p) for p in clipped_prompts]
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

        # 2. Continuous Multi-User Lockstep Decode (`weights read ONCE across all active users!`)
        t1 = time.perf_counter()
        decode_steps = 0
        decode_fwd_toks = 0
        while not all(done):
            act = [u for u in range(B_users) if not done[u]]
            step_ids = [cur_tok[u] for u in act]
            step_pos = [cur_pos[u] for u in act]
            step_rows = list(range(len(act)))
            nxt_toks, _ = self.multi_slot_step(step_ids, act, step_pos, slot_stride, step_rows)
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

        total_gen = sum(len(g) for g in gen_out)
        total_pf = len(flat_ids)
        total_ms = prefill_ms + decode_ms
        meta = {
            "n_users": B_users,
            "slot_stride": slot_stride,
            "prefill_tokens_total": total_pf,
            "prefill_ms": round(prefill_ms, 3),
            "prefill_tok_s": round(total_pf / max(prefill_ms / 1000.0, 1e-9), 2),
            "decode_steps": decode_steps,
            "decode_step_tokens": decode_fwd_toks,
            "completion_tokens_total": total_gen,
            "decode_ms": round(decode_ms, 3),
            "decode_agg_tok_s": round(decode_fwd_toks / max(decode_ms / 1000.0, 1e-9), 2) if decode_fwd_toks > 0 else 0.0,
            "e2e_gen_agg_tok_s": round(total_gen / max(total_ms / 1000.0, 1e-9), 2),
        }
        return gen_out, meta


def detect_universal_template_and_eos(hg_dir: Path, mtype: str, tok: B.HFTokenizer) -> tuple[B.ChatTemplate, set[int]]:
    """Auto-detect ChatML / Qwen3 / Llama-3 / Gemma / Mistral / DeepSeek / Phi chat template & EOS token IDs."""
    cfg = json.loads((hg_dir / "config.json").read_text(encoding="utf-8"))
    tcfg_path = hg_dir / "tokenizer_config.json"
    tcfg = json.loads(tcfg_path.read_text(encoding="utf-8")) if tcfg_path.is_file() else {}
    tmpl_raw = str(tcfg.get("chat_template") or "")

    eos_ids: set[int] = set()
    for raw_eos in (cfg.get("eos_token_id"), (cfg.get("text_config") or {}).get("eos_token_id")):
        if isinstance(raw_eos, int):
            eos_ids.add(raw_eos)
        elif isinstance(raw_eos, list):
            eos_ids.update(int(x) for x in raw_eos if isinstance(x, int))

    for cand_tok in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "<|endoftext|>", "</s>", "<｜end▁of▁sentence｜>"):
        tid = tok.token_to_id(cand_tok)
        if tid is not None:
            eos_ids.add(int(tid))

    if "<|start_header_id|>" in tmpl_raw or tok.token_to_id("<|eot_id|>") is not None:
        tpl = B.ChatTemplate(
            name="llama3",
            bos="<|begin_of_text|>" if tok.token_to_id("<|begin_of_text|>") is not None else "",
            sys_open="<|start_header_id|>system<|end_header_id|>\n\n",
            user_open="<|start_header_id|>user<|end_header_id|>\n\n",
            asst_open="<|start_header_id|>assistant<|end_header_id|>\n\n",
            tool_open="<|start_header_id|>ipython<|end_header_id|>\n\n",
            end="<|eot_id|>",
            tool_style="json",
            stop_markers=("<|eot_id|>", "<|end_of_text|>"),
        )
    elif "<start_of_turn>" in tmpl_raw or mtype in ("gemma", "gemma2", "gemma3", "gemma3_text"):
        bos_s = "<bos>" if tok.token_to_id("<bos>") is not None else ""
        tpl = B.ChatTemplate(
            name="gemma",
            bos=bos_s,
            sys_open="<start_of_turn>user\n[System Instructions]\n",
            user_open="<start_of_turn>user\n",
            asst_open="<start_of_turn>model\n",
            tool_open="<start_of_turn>user\n",
            end="<end_of_turn>\n",
            tool_style="json",
            stop_markers=("<end_of_turn>", "<eos>"),
        )
    elif "<｜User｜>" in tmpl_raw or tok.token_to_id("<｜User｜>") is not None:
        tpl = B.ChatTemplate(
            name="deepseek",
            bos="<｜begin▁of▁sentence｜>" if tok.token_to_id("<｜begin▁of▁sentence｜>") is not None else "",
            sys_open="",
            user_open="<｜User｜>",
            asst_open="<｜Assistant｜>",
            tool_open="<｜User｜>",
            end="<｜end▁of▁sentence｜>",
            tool_style="json",
            stop_markers=("<｜end▁of▁sentence｜>",),
        )
    elif "<|user|>" in tmpl_raw and tok.token_to_id("<|end|>") is not None:
        tpl = B.ChatTemplate(
            name="phi3",
            bos="",
            sys_open="<|system|>\n",
            user_open="<|user|>\n",
            asst_open="<|assistant|>\n",
            tool_open="<|user|>\n",
            end="<|end|>\n",
            tool_style="json",
            stop_markers=("<|end|>", "<|endoftext|>"),
        )
    elif "[INST]" in tmpl_raw and mtype in ("mistral", "mixtral"):
        tpl = B.ChatTemplate(
            name="mistral",
            bos="<s>" if tok.token_to_id("<s>") is not None else "",
            sys_open="[INST] ",
            user_open="[INST] ",
            asst_open="",
            tool_open="[INST] ",
            end=" [/INST]",
            tool_style="json",
            stop_markers=("</s>",),
        )
    elif mtype in ("qwen3", "qwen3_moe"):
        tpl = B.TEMPLATES["qwen-chatml"]
    else:
        tpl = B.ChatTemplate(
            name="chatml-universal",
            bos="",
            sys_open="<|im_start|>system\n",
            user_open="<|im_start|>user\n",
            asst_open="<|im_start|>assistant\n",
            tool_open="<|im_start|>user\n",
            end="<|im_end|>\n",
            tool_style="json",
            stop_markers=("<|im_end|>", "<|endoftext|>", "<tool_response>"),
        )
    return tpl, (eos_ids or {2})


def make_universal_hg_backend(
    model_id: str,
    hg_dir: Path,
    lib_dir: Path | None = None,
    max_seq: int | None = None,
) -> B.StatefulBackend:
    """Create a live `StatefulBackend` running `hg_dir` on Clover's native C11 + CUDA `HG4/HG2` engine."""
    hg_dir = Path(hg_dir).resolve()
    arch_info = build_uhg_binary_index(hg_dir)
    so_path = compile_universal_engine(lib_dir=lib_dir)
    ctx_len = int(max_seq or os.environ.get("CLOVER_UNIVERSAL_CTX") or min(int(arch_info.get("max_seq", 16384)), 16384))
    eng = UniversalHGEngine(so_path, hg_dir, arch_info, max_seq=ctx_len)
    tok = B.HFTokenizer(hg_dir / "tokenizer.json", vocab_size=eng.vocab)
    tpl, eos_ids = detect_universal_template_and_eos(hg_dir, str(arch_info.get("model_type", "")), tok)
    be = B.StatefulBackend(
        model_id,
        eng,
        tok,
        tpl,
        eos_ids,
        family=str(arch_info.get("model_type") or "hg-universal"),
        kind="hg-native-c11-cuda",
    )
    be.hg_dir = hg_dir  # type: ignore[attr-defined]
    be.arch_info = arch_info  # type: ignore[attr-defined]
    return be


HGEngine = UniversalHGEngine
make_hg_backend = make_universal_hg_backend


def slugify_model_id(model_spec: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_spec.strip().strip("/")).strip("-").lower()
    return clean or "custom-model"


def ensure_any_model_hg(
    model_spec: str,
    cache_dir: Path,
    *,
    bits: int = 4,
    moe_cold_bits: int = 4,
    hot_experts: int = 42,
    use_ldlq: bool = False,
    verify: bool = True,
    hf_token: str | None = None,
    cleanup_raw_download: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Resolve a local folder, pre-converted HG Hub repo, OR raw Hugging Face repo (auto-converting to HG!)."""
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    p_cand = Path(model_spec)
    if p_cand.is_dir():
        if (p_cand / "hg_manifest.json").is_file():
            info = build_uhg_binary_index(p_cand)
            return p_cand.resolve(), {"status": "ready_local_hg", "hg_dir": str(p_cand.resolve()), "arch": info}
        out_dir = cache_dir / "ported" / f"{slugify_model_id(p_cand.name)}-hg{bits}"
        if not (out_dir / "hg_manifest.json").is_file():
            summary = cth.convert_checkpoint(
                str(p_cand),
                out_dir,
                bits=bits,
                moe_cold_bits=moe_cold_bits,
                hot_experts=hot_experts,
                use_ldlq=use_ldlq,
                verify=verify,
            )
        else:
            summary = json.loads((out_dir / "hg_manifest.json").read_text(encoding="utf-8")).get("summary", {})
        info = build_uhg_binary_index(out_dir)
        return out_dir, {"status": "converted_local", "hg_dir": str(out_dir), "conversion": summary, "arch": info}

    # Remote Hugging Face repository (`org/model`)
    slug = slugify_model_id(model_spec)
    out_dir = cache_dir / "ported" / f"{slug}-hg{bits}"
    if (out_dir / "hg_manifest.json").is_file():
        info = build_uhg_binary_index(out_dir)
        summary = json.loads((out_dir / "hg_manifest.json").read_text(encoding="utf-8")).get("summary", {})
        return out_dir, {"status": "cached_hg", "hg_dir": str(out_dir), "conversion": summary, "arch": info}

    from huggingface_hub import HfApi, snapshot_download

    tok = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    api = HfApi(token=tok)
    repo_files = set(api.list_repo_files(repo_id=model_spec))

    if "hg_manifest.json" in repo_files:
        out_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=model_spec, local_dir=str(out_dir), token=tok, max_workers=8)
        info = build_uhg_binary_index(out_dir)
        summary = json.loads((out_dir / "hg_manifest.json").read_text(encoding="utf-8")).get("summary", {})
        return out_dir, {"status": "downloaded_hg", "hg_dir": str(out_dir), "conversion": summary, "arch": info}

    raw_dir = cache_dir / "raw-hf" / slug
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    snapshot_download(
        repo_id=model_spec,
        local_dir=str(raw_dir),
        token=tok,
        allow_patterns=["*.safetensors", "*.json", "tokenizer*", "*.model", "*.tiktoken"],
        max_workers=8,
    )
    summary = cth.convert_checkpoint(
        str(raw_dir),
        out_dir,
        bits=bits,
        moe_cold_bits=moe_cold_bits,
        hot_experts=hot_experts,
        use_ldlq=use_ldlq,
        verify=verify,
    )
    summary["total_port_wall_s"] = round(time.perf_counter() - t0, 2)
    info = build_uhg_binary_index(out_dir)
    if cleanup_raw_download and raw_dir.is_dir():
        shutil.rmtree(raw_dir, ignore_errors=True)
    return out_dir, {"status": "ported_from_hf", "hg_dir": str(out_dir), "conversion": summary, "arch": info}


def export_hg_to_user_hf(hg_dir: Path, target_repo: str, hf_token: str, private: bool = False) -> dict[str, Any]:
    """Upload a user-ported HG model ONLY to the user's own Hugging Face account (never Santhoshsathish94/*)."""
    repo = (target_repo or "").strip().strip("/")
    token = (hf_token or "").strip()
    if not token:
        raise ValueError("Your personal Hugging Face write token (`hf_...`) is required to export a ported model.")
    if "/" not in repo or len(repo.split("/")) != 2:
        raise ValueError("Target repository must be `<your-hf-username>/<model-name>-HG4` (e.g. `alice/Qwen3-8B-HG4`).")
    owner, _ = repo.split("/", 1)
    if owner.strip().lower() in FORBIDDEN_EXPORT_OWNERS:
        raise PermissionError(
            f"Pushing to `{owner}/*` is blocked. Ported models are stored locally on your Pod (`/workspace`) "
            "or can be uploaded to your own Hugging Face namespace (`<your-username>/<repo>`)."
        )

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    who = api.whoami()
    authed_user = str(who.get("name") or "").strip().lower()
    authed_orgs = {str(o.get("name") or "").strip().lower() for o in (who.get("orgs") or []) if isinstance(o, dict)}
    if authed_user in FORBIDDEN_EXPORT_OWNERS:
        raise PermissionError("Refusing public pod export using maintainer namespace.")
    if owner.lower() != authed_user and owner.lower() not in authed_orgs:
        raise PermissionError(
            f"Provided HF token belongs to `{authed_user}`, which cannot write to `{repo}`. Use `{authed_user}/<repo>`."
        )

    api.create_repo(repo_id=repo, repo_type="model", private=bool(private), exist_ok=True)
    api.upload_folder(
        repo_id=repo,
        folder_path=str(Path(hg_dir).resolve()),
        ignore_patterns=["uhg_index.bin*", "uhg_1d_weights.bin*", "*.tmp"],
        commit_message="Upload Clover HG4-16R model converted via Clover HG Engine",
    )
    return {"ok": True, "repo_id": repo, "url": f"https://huggingface.co/{repo}"}
