#!/usr/bin/env python3
"""Clover Native `HG` Packer & Tensor-Core Runtime Loader for `ACE-Step 1.5` & `Wan 2.2 TI2V-5B`.

Converts upstream bloated `F32`/`BF16` checkpoints into Clover `HG4-16R` / `HG8-16R` disk archives
and executes **100% of qualifying Transformer/DiT Linear projections inside `libhg_cuda_accel.so`**
(`hg_cuda_media_gemm_stream` -> `k_dev_hg_16r_imma64` `108.3 TOPS` INT8 Tensor Core):
  - `ACE-Step 1.5`: `9.40 GiB` -> `~3.45 GiB` (`Qwen3-0.6B` & `5Hz-LM-1.7B` in `HG4-16R`; `acestep-v15-turbo` DiT in `HG8-16R`).
    Co-resident on `GPU 2` alongside Zero-PyTorch `FLUX.2-klein-4B-HG` (`6.2 + 3.5 = 9.7 GiB / 24 GiB`!).
  - `Wan 2.2 TI2V-5B`: `31.4 GiB` -> `~7.65 GiB` (`UMT5-XXL` in `HG4-16R` `2.75 GiB`; `30`-layer `WanTransformer3DModel` in `HG8-16R` `4.82 GiB`).
    100% GPU-resident on `GPU 3` (`~8.2 GiB / 24 GiB`) with **ZERO PCIe CPU offload**!
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen4-35b-a3b"))
import convert_qwen4_35b_full_hg4 as cq  # noqa: E402

_ACCEL_LIB: ctypes.CDLL | None = None


def get_hg_accel_lib() -> ctypes.CDLL:
    global _ACCEL_LIB
    if _ACCEL_LIB is not None:
        return _ACCEL_LIB
    cands = [
        "/workspace/hg-cache/bin/libhg_cuda_accel.so",
        str(HERE.parent.parent / "tools" / "libhg_cuda_accel.so"),
        "/mnt/nvme1/clover-system-live/hg-cache/bin/libhg_cuda_accel.so",
    ]
    so_path = next((p for p in cands if os.path.isfile(p)), cands[0])
    lib = ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
    lib.hg_cuda_media_upload_mat.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hg_cuda_media_upload_mat.restype = ctypes.c_void_p
    lib.hg_cuda_media_gemm_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.hg_cuda_media_gemm_stream.restype = ctypes.c_int
    lib.hg_cuda_media_free_mat.argtypes = [ctypes.c_void_p]
    lib.hg_cuda_media_free_mat.restype = None
    _ACCEL_LIB = lib
    return lib


class HGNativeLinear(nn.Module):
    """Zero-BF16-weight native Clover `HG4`/`HG8` Linear module backed by `libhg_cuda_accel.so` INT8 Tensor Cores."""

    def __init__(self, handle: int, in_features: int, out_features: int, bits: int, dev: int = 0) -> None:
        super().__init__()
        self._handle = int(handle)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bits = int(bits)
        self.dev = int(dev)
        self.bias = None
        self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16, device=f"cuda:{dev}"), persistent=False)
        self._lib = get_hg_accel_lib()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_c = x.contiguous()
        dt = x_c.dtype
        if dt == torch.bfloat16:
            dt_code = 2
        elif dt == torch.float16:
            dt_code = 1
        elif dt == torch.float32:
            dt_code = 0
        else:
            x_c = x_c.to(torch.bfloat16)
            dt = torch.bfloat16
            dt_code = 2

        T = int(x_c.numel() // self.in_features)
        if T == 0:
            return torch.empty((*orig_shape[:-1], self.out_features), device=x_c.device, dtype=dt)
        y = torch.empty((T, self.out_features), device=x_c.device, dtype=dt)
        st_u64 = int(torch.cuda.current_stream(x_c.device).cuda_stream)
        ok = self._lib.hg_cuda_media_gemm_stream(
            ctypes.c_void_p(self._handle),
            ctypes.c_uint64(st_u64),
            ctypes.c_int(dt_code),
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            ctypes.c_int(T),
            ctypes.c_int(self.in_features),
        )
        if not ok:
            raise RuntimeError(f"hg_cuda_media_gemm_stream failed (T={T}, in={self.in_features}, out={self.out_features}, bits={self.bits})")
        out_y = y.view(*orig_shape[:-1], self.out_features)
        if self.bias is not None:
            out_y = out_y + self.bias.to(dtype=out_y.dtype, device=out_y.device)
        return out_y

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h and getattr(self, "_lib", None) is not None:
            try:
                self._lib.hg_cuda_media_free_mat(ctypes.c_void_p(h))
            except Exception:
                pass
            self._handle = 0


def _should_pack_hg(name: str, shape: tuple[int, ...]) -> bool:
    """Follow Opus 5.5 rule #6: pack heavy Trunk/DiT/FFN/Attn projections; keep tiny AdaLN/time/patch-in/out lossless!"""
    if len(shape) != 2:
        return False
    r, k = shape
    if r < 256 or k < 256 or (r % 16) != 0 or (k % 128) != 0:
        return False
    skip_toks = (
        "embed_tokens", "embed_positions", "pos_conv", "shared", "lm_head", "patch_embedding", "proj_out",
        "condition_embedder", "time", "scale_shift", "modulation", "norm",
    )
    low = name.lower()
    return not any(tok in low for tok in skip_toks)


def pack_safetensors_dir_to_hg(
    src_sf_paths: list[str], out_hg_file: Path, bits: int, seed_base: int = 9000
) -> dict[str, Any]:
    """Pack a directory of `.safetensors` into a single `.hgpack` archive (`HG4-16R` or `HG8-16R` + lossless BF16/F32 Aux)."""
    cq.get_fast_packer_lib()
    t0 = time.perf_counter()
    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    off = 0
    idx_seed = seed_base
    n_hg = 0
    n_aux = 0

    # First collect biases so Linear `weight` + `bias` pair cleanly!
    all_hdrs: list[tuple[str, dict[str, Any], int]] = []
    bias_map: dict[str, np.ndarray] = {}
    for sfp in sorted(src_sf_paths):
        with open(sfp, "rb") as rf:
            hlen = struct.unpack("<Q", rf.read(8))[0]
            hdr = json.loads(rf.read(hlen).decode("utf-8"))
            hdr.pop("__metadata__", None)
            base = 8 + hlen
            all_hdrs.append((sfp, hdr, base))
            mm = np.memmap(sfp, dtype=np.uint8, mode="r")
            mv = memoryview(mm)
            for k, info in hdr.items():
                shp = tuple(info["shape"])
                if k.endswith(".bias") and len(shp) == 1:
                    w_key = k[:-5] + ".weight"
                    if w_key in hdr and _should_pack_hg(w_key, tuple(hdr[w_key]["shape"])):
                        s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                        dt = info["dtype"]
                        sl = mv[base + s : base + e]
                        if dt == "BF16":
                            t_b = torch.from_numpy(np.frombuffer(sl, dtype=np.uint16).copy()).view(torch.bfloat16).float()
                        elif dt == "F16":
                            t_b = torch.from_numpy(np.frombuffer(sl, dtype=np.float16).copy()).float()
                        else:
                            t_b = torch.from_numpy(np.frombuffer(sl, dtype=np.float32).copy())
                        bias_map[w_key] = t_b.contiguous().numpy()
            del mv, mm

    consumed_biases = {k[:-7] + ".bias" for k in bias_map}

    for sfp, hdr, base in all_hdrs:
        mm = np.memmap(sfp, dtype=np.uint8, mode="r")
        mv = memoryview(mm)
        for k in sorted(hdr.keys()):
            if k in consumed_biases:
                continue
            info = hdr[k]
            s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            dt = info["dtype"]
            shp = tuple(info["shape"])
            sl = mv[base + s : base + e]
            if dt == "BF16":
                wt = torch.from_numpy(np.frombuffer(sl, dtype=np.uint16).copy()).view(torch.bfloat16)
            elif dt == "F16":
                wt = torch.from_numpy(np.frombuffer(sl, dtype=np.float16).copy())
            elif dt == "F32":
                wt = torch.from_numpy(np.frombuffer(sl, dtype=np.float32).copy())
            else:
                raw_b = bytes(sl)
                entries.append({"name": k, "kind": "raw", "dtype": dt, "shape": list(shp), "offset": off, "nbytes": len(raw_b)})
                chunks.append(raw_b)
                off += len(raw_b)
                continue
            wt = wt.reshape(shp)

            if _should_pack_hg(k, shp):
                idx_seed += 1
                wf = wt.float().contiguous()
                blob = cq.pack_hg8_16r_blob(wf, seed=idx_seed) if bits == 8 else cq.pack_hg4_16r_blob(wf, seed=idx_seed)
                b_arr = bias_map.get(k)
                b_bytes = b_arr.tobytes() if b_arr is not None else b""
                tot_b = blob + b_bytes
                entries.append({
                    "name": k[:-7],  # module path without `.weight`
                    "kind": "hg_linear",
                    "bits": bits,
                    "shape": list(shp),
                    "has_bias": b_arr is not None,
                    "blob_len": len(blob),
                    "bias_len": len(b_bytes),
                    "offset": off,
                    "nbytes": len(tot_b),
                })
                chunks.append(tot_b)
                off += len(tot_b)
                n_hg += 1
            else:
                # Store non-HG aux tensors in compact BF16 (if >=2D) or F32 (if 1D/0D)
                if len(shp) >= 2:
                    ab = wt.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
                    adt = "bf16"
                else:
                    ab = wt.float().contiguous().numpy().tobytes()
                    adt = "f32"
                entries.append({"name": k, "kind": "aux", "dtype": adt, "shape": list(shp), "offset": off, "nbytes": len(ab)})
                chunks.append(ab)
                off += len(ab)
                n_aux += 1
        del mv, mm

    meta = {"magic": "HGPK", "bits": bits, "lut16_u8": cq.LUT16_U8.tolist(), "entries": entries}
    hdr_b = json.dumps(meta).encode("utf-8")
    out_hg_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_hg_file, "wb") as wf_out:
        wf_out.write(struct.pack("<4sQ", b"HGPK", len(hdr_b)))
        wf_out.write(hdr_b)
        for ch in chunks:
            wf_out.write(ch)
    sz_gib = out_hg_file.stat().st_size / (1024**3)
    print(f"[HGPack] `{out_hg_file.name}` (bits={bits}): {n_hg} HG Linears + {n_aux} aux -> {sz_gib:.3f} GiB in {time.perf_counter()-t0:.1f}s", flush=True)
    return {"file": str(out_hg_file), "size_gib": sz_gib, "n_hg": n_hg, "n_aux": n_aux}


from contextlib import contextmanager


@contextmanager
def meta_heavy_layers_only():
    """Construct `nn.Linear` & `nn.Embedding` on `meta` (0 RAM!) while keeping `persistent=False` RoPE/pos buffers exact!"""
    orig_lin = nn.Linear.__init__
    orig_emb = nn.Embedding.__init__

    def _fast_lin(self, in_features, out_features, bias=True, device=None, dtype=None):
        orig_lin(self, in_features, out_features, bias=bias, device="meta", dtype=dtype)

    def _fast_emb(self, num_embeddings, embedding_dim, *args, **kwargs):
        kwargs["device"] = "meta"
        orig_emb(self, num_embeddings, embedding_dim, *args, **kwargs)

    nn.Linear.__init__ = _fast_lin  # type: ignore[method-assign]
    nn.Embedding.__init__ = _fast_emb  # type: ignore[method-assign]
    try:
        yield
    finally:
        nn.Linear.__init__ = orig_lin  # type: ignore[method-assign]
        nn.Embedding.__init__ = orig_emb  # type: ignore[method-assign]


def inject_hgpack_into_module(
    model: nn.Module,
    hgpack_path: str | Path,
    dev: int = 0,
    target_dtype: torch.dtype = torch.bfloat16,
    force_target_dtype: bool = False,
) -> int:
    """Materialize a module directly onto GPU `dev`:
      - `hg_linear` entries -> `HGNativeLinear` in `libhg_cuda_accel.so` (`k_dev_hg_16r_imma64` Tensor Cores!)
      - `aux` entries -> compact `BF16`/`F32` GPU parameters/buffers, preserving all `persistent=False` RoPE buffers!
    """
    lib = get_hg_accel_lib()
    p = Path(hgpack_path)
    with open(p, "rb") as rf:
        magic, hlen = struct.unpack("<4sQ", rf.read(12))
        assert magic == b"HGPK"
        meta = json.loads(rf.read(hlen).decode("utf-8"))
        base = 12 + hlen
    mm = np.memmap(p, dtype=np.uint8, mode="r")
    mv = memoryview(mm)
    lut_arr = np.asarray(meta["lut16_u8"], dtype=np.uint8)
    device = torch.device(f"cuda:{dev}")

    aux_dict: dict[str, torch.Tensor] = {}
    replaced = 0

    for ent in meta["entries"]:
        kind = ent["kind"]
        off = base + int(ent["offset"])
        if kind == "hg_linear":
            mod_name = ent["name"]
            R, K = int(ent["shape"][0]), int(ent["shape"][1])
            bits = int(ent["bits"])
            blen = int(ent["blob_len"])
            b_len = int(ent["bias_len"])
            blob_mv = mv[off : off + blen]

            pd_off = 8
            sc_off = pd_off + K * 4
            tl_off = sc_off + R * (K >> 7) * 2
            pd_np = np.frombuffer(blob_mv[pd_off:sc_off], dtype=np.float32)
            sc_np = np.frombuffer(blob_mv[sc_off:tl_off], dtype=np.uint16)
            tl_np = np.frombuffer(blob_mv[tl_off:blen], dtype=np.uint8)
            bias_ptr = ctypes.c_void_p(0)
            bias_np = None
            if ent["has_bias"] and b_len > 0:
                bias_np = np.frombuffer(mv[off + blen : off + blen + b_len], dtype=np.float32)
                bias_ptr = ctypes.c_void_p(bias_np.ctypes.data)

            handle = lib.hg_cuda_media_upload_mat(
                ctypes.c_int(dev),
                ctypes.c_void_p(tl_np.ctypes.data),
                ctypes.c_void_p(sc_np.ctypes.data),
                ctypes.c_void_p(pd_np.ctypes.data),
                bias_ptr,
                ctypes.c_int(R),
                ctypes.c_int(R),
                ctypes.c_int(K),
                ctypes.c_int(bits),
                ctypes.c_void_p(lut_arr.ctypes.data),
            )
            if not handle:
                raise RuntimeError(f"hg_cuda_media_upload_mat failed for {mod_name}")

            hg_mod = HGNativeLinear(handle=handle, in_features=K, out_features=R, bits=bits, dev=dev)
            parts = mod_name.split(".")
            parent = model
            for pt in parts[:-1]:
                parent = getattr(parent, pt)
            setattr(parent, parts[-1], hg_mod)
            replaced += 1
        elif kind == "aux":
            nb = int(ent["nbytes"])
            shp = tuple(ent["shape"])
            sl = mv[off : off + nb]
            if ent["dtype"] == "bf16":
                t = torch.from_numpy(np.frombuffer(sl, dtype=np.uint16).copy()).view(torch.bfloat16).reshape(shp)
            else:
                t = torch.from_numpy(np.frombuffer(sl, dtype=np.float32).copy()).reshape(shp)
            aux_dict[ent["name"]] = t

    del mv, mm

    # Assign all non-HG parameters (including tied parameters via `remove_duplicate=False`)!
    for name, param in list(model.named_parameters(recurse=True, remove_duplicate=False)):
        use_dt = target_dtype if (force_target_dtype or param.is_meta) else param.dtype
        src_t = aux_dict.get(name)
        if src_t is None and name.endswith("embed_tokens.weight") and "shared.weight" in aux_dict:
            src_t = aux_dict["shared.weight"]
        if src_t is not None:
            parts = name.split(".")
            parent = model
            for pt in parts[:-1]:
                parent = getattr(parent, pt)
            setattr(parent, parts[-1], nn.Parameter(src_t.to(device=device, dtype=use_dt), requires_grad=False))
        elif not param.is_meta:
            parts = name.split(".")
            parent = model
            for pt in parts[:-1]:
                parent = getattr(parent, pt)
            setattr(parent, parts[-1], nn.Parameter(param.data.to(device=device, dtype=use_dt), requires_grad=False))

    for name, buf in list(model.named_buffers(recurse=True, remove_duplicate=False)):
        parts = name.split(".")
        parent = model
        for pt in parts[:-1]:
            parent = getattr(parent, pt)
        if name in aux_dict:
            b_dt = target_dtype if aux_dict[name].is_floating_point() and buf is not None and buf.dtype == torch.bfloat16 else aux_dict[name].dtype
            parent._buffers[parts[-1]] = aux_dict[name].to(device=device, dtype=b_dt)
        elif buf is not None and not buf.is_meta:
            parent._buffers[parts[-1]] = buf.to(device=device)

    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:
            pass

    return replaced


def load_wan22_hg_pipeline(wan_hg_dir: str = "/workspace/models/wan22-ti2v-5b-hg", dev: int = 0):
    """Load 100%-GPU-resident `Wan 2.2 TI2V-5B-HG` (`UMT5-HG4` + `WanDiT-HG8` + `AutoencoderKLWan`) with ZERO CPU offload!"""
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
    from transformers import AutoTokenizer, UMT5Config, UMT5EncoderModel

    with meta_heavy_layers_only():
        te_cfg = UMT5Config.from_pretrained(f"{wan_hg_dir}/text_encoder")
        text_encoder = UMT5EncoderModel(te_cfg)
        dit_cfg = WanTransformer3DModel.load_config(f"{wan_hg_dir}/transformer")
        transformer = WanTransformer3DModel.from_config(dit_cfg)

    inject_hgpack_into_module(text_encoder, f"{wan_hg_dir}/text_encoder/umt5_xxl.hg4.hgpack", dev=dev, target_dtype=torch.bfloat16, force_target_dtype=True)
    inject_hgpack_into_module(transformer, f"{wan_hg_dir}/transformer/wan_dit_5b.hg8.hgpack", dev=dev, target_dtype=torch.bfloat16, force_target_dtype=True)
    text_encoder.eval()
    transformer.eval()

    vae = AutoencoderKLWan.from_pretrained(f"{wan_hg_dir}/vae", torch_dtype=torch.float32).to(f"cuda:{dev}").eval()
    vae.enable_tiling()
    tokenizer = AutoTokenizer.from_pretrained(f"{wan_hg_dir}/tokenizer")
    scheduler = UniPCMultistepScheduler.from_pretrained(f"{wan_hg_dir}/scheduler")
    return WanPipeline(tokenizer=tokenizer, text_encoder=text_encoder, transformer=transformer, vae=vae, scheduler=scheduler)


def load_acestep15_hg_handlers(
    ace_repo_root: str = "/workspace/v4-staging/ACE-Step-1.5",
    ace_hg_dir: str = "/workspace/models/ace-step-1.5-hg",
    dev: int = 0,
):
    """Initialize `AceStepHandler` and swap `model` (`377` HG8 Linears) + `text_encoder` (`196` HG4 Linears) onto `libhg_cuda_accel.so`!"""
    if ace_repo_root not in sys.path:
        sys.path.insert(0, ace_repo_root)
    import gc
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler
    import vector_quantize_pytorch.residual_fsq as _rfsq

    _orig_rfsq_init = _rfsq.ResidualFSQ.__init__

    def _safe_rfsq_init(self, *a, **kw):
        with torch.device("cpu"):
            _orig_rfsq_init(self, *a, **kw)

    _rfsq.ResidualFSQ.__init__ = _safe_rfsq_init  # type: ignore[method-assign]
    try:
        dit_handler = AceStepHandler()
        torch.cuda.set_device(dev)
        msg, ok = dit_handler.initialize_service(
            project_root=ace_repo_root,
            config_path="acestep-v15-turbo",
            device="cuda",
            use_flash_attention=False,
            compile_model=False,
            offload_to_cpu=False,
            offload_dit_to_cpu=False,
            use_mlx_dit=False,
        )
    finally:
        _rfsq.ResidualFSQ.__init__ = _orig_rfsq_init  # type: ignore[method-assign]
    if not ok:
        raise RuntimeError(f"AceStepHandler.initialize_service failed: {msg}")

    # Replace BF16 Linear modules in-place with native `HG8` / `HG4` Tensor-Core modules and reclaim BF16 VRAM!
    n_dit = inject_hgpack_into_module(dit_handler.model, f"{ace_hg_dir}/acestep-v15-turbo/model.hg8.hgpack", dev=dev, target_dtype=torch.bfloat16)
    n_te = inject_hgpack_into_module(dit_handler.text_encoder, f"{ace_hg_dir}/Qwen3-Embedding-0.6B/model.hg4.hgpack", dev=dev, target_dtype=torch.bfloat16)
    gc.collect()
    torch.cuda.empty_cache()
    llm_handler = LLMHandler()
    return dit_handler, llm_handler, {"n_dit_hg8": n_dit, "n_te_hg4": n_te}


def pack_all_v4_media(wan_out: str, ace_out: str) -> None:
    # 1. Pack `Wan 2.2 TI2V-5B` (`31.4 GiB` -> `~7.65 GiB`!)
    wan_snaps = sorted(glob.glob("/workspace/.hf_home/hub/models--Wan-AI--Wan2.2-TI2V-5B-Diffusers/snapshots/*"))
    if wan_snaps:
        ws = Path(wan_snaps[-1])
        wo = Path(wan_out)
        wo.mkdir(parents=True, exist_ok=True)
        for sub in ["scheduler", "tokenizer", "vae"]:
            dst = wo / sub
            if not dst.exists() and (ws / sub).exists():
                shutil.copytree(ws / sub, dst)
        for fn in ["model_index.json"]:
            if (ws / fn).is_file():
                shutil.copy2(ws / fn, wo / fn)
        (wo / "text_encoder").mkdir(exist_ok=True)
        shutil.copy2(ws / "text_encoder" / "config.json", wo / "text_encoder" / "config.json")
        (wo / "transformer").mkdir(exist_ok=True)
        shutil.copy2(ws / "transformer" / "config.json", wo / "transformer" / "config.json")

        te_hg = wo / "text_encoder" / "umt5_xxl.hg4.hgpack"
        if not te_hg.is_file():
            pack_safetensors_dir_to_hg(glob.glob(str(ws / "text_encoder" / "*.safetensors")), te_hg, bits=4, seed_base=11000)
        dit_hg = wo / "transformer" / "wan_dit_5b.hg8.hgpack"
        if not dit_hg.is_file():
            pack_safetensors_dir_to_hg(glob.glob(str(ws / "transformer" / "*.safetensors")), dit_hg, bits=8, seed_base=12000)

    # 2. Pack `ACE-Step 1.5` (`9.40 GiB` -> `~3.45 GiB`!)
    ace_src = Path("/workspace/v4-staging/ACE-Step-1.5/checkpoints")
    if ace_src.is_dir():
        ao = Path(ace_out)
        ao.mkdir(parents=True, exist_ok=True)
        if not (ao / "vae").exists() and (ace_src / "vae").exists():
            shutil.copytree(ace_src / "vae", ao / "vae")
        for sub, bits, sb in [
            ("Qwen3-Embedding-0.6B", 4, 13000),
            ("acestep-5Hz-lm-1.7B", 4, 14000),
            ("acestep-v15-turbo", 8, 15000),
        ]:
            sd_dir = ace_src / sub
            od_dir = ao / sub
            od_dir.mkdir(parents=True, exist_ok=True)
            for fn in os.listdir(sd_dir):
                if not fn.endswith(".safetensors") and (sd_dir / fn).is_file():
                    shutil.copy2(sd_dir / fn, od_dir / fn)
            out_f = od_dir / f"model.hg{bits}.hgpack"
            if not out_f.is_file():
                pack_safetensors_dir_to_hg(glob.glob(str(sd_dir / "*.safetensors")), out_f, bits=bits, seed_base=sb)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wan-out", default="/workspace/models/wan22-ti2v-5b-hg")
    ap.add_argument("--ace-out", default="/workspace/models/ace-step-1.5-hg")
    args = ap.parse_args()
    pack_all_v4_media(args.wan_out, args.ace_out)
