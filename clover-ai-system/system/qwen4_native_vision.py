r"""Native `Qwen4-35B-A3B` Co-Trained Vision Encoder (`vision_encoder.hg8`) + Active High-Res Zoom Organ.

Loads `Qwen4-35B-A3B`'s official 27-layer `Qwen3VLVisionModel` (`vision_encoder.hg8`, `561 MiB`,
`83` `HGNativeLinear` INT8 Tensor-Core layers backed by `libhg_cuda_accel.so`) on GPU 2 (`cuda:0`),
producing **exact co-trained $\mathbb{R}^{2048}$ `Qwen4` `L0_in` visual patch tokens** (`~29 ms`/image)
plus `(gt, gh, gw)` 3D `M-RoPE` coordinates so the **35B Brain ITSELF perceives and reasons directly
over visual charts, diagrams, geometry, arrows, and dense scenes** — with zero 3B text-caption bottleneck!
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

LUT16_U8_ARR = (ctypes.c_uint8 * 16)(1, 32, 53, 70, 84, 97, 110, 122, 134, 146, 159, 172, 186, 203, 224, 255)


def _locate_qwen4_model_dir(explicit_dir: str | Path | None = None) -> Path | None:
    cands: list[Path] = []
    if explicit_dir:
        cands.append(Path(explicit_dir))
    env_d = os.environ.get("CLOVER_QWEN4_35B_HG4_DIR", "").strip()
    if env_d:
        cands.append(Path(env_d))
    cands.extend(
        [
            Path("/workspace/models/qwen4-35b-a3b-hg4-16r-op"),
            Path("/opt/clover-k3/qwen4-35b-a3b-hg4-16r-op"),
            Path("/mnt/nvme1/clover-system-live/models/qwen4-35b-a3b-hg4-16r-op"),
        ]
    )
    for c in cands:
        if (c / "vision_encoder.hg8").is_file() and (c / "config.json").is_file():
            return c
    return None


class Qwen4NativeVisionHG8Organ:
    """Executes `Qwen4`'s co-trained `vision_encoder.hg8` (`83` INT8 Tensor-Core linears -> `[N_patches, 2048]`)."""

    def __init__(self, model_dir: str | Path | None = None, dev: int = 0) -> None:
        import torch
        import torch.nn as nn
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

        mdir = _locate_qwen4_model_dir(model_dir)
        if mdir is None:
            raise FileNotFoundError("Could not locate `vision_encoder.hg8` in Qwen4-35B-HG4 directory")
        self.model_dir = mdir
        self.dev = int(dev)
        self.use_cuda = bool(torch.cuda.is_available())
        self.device_str = f"cuda:{self.dev}" if self.use_cuda else "cpu"

        for mp in (
            str(Path(__file__).resolve().parents[1] / "src" / "models" / "media"),
            str(Path(__file__).resolve().parents[1] / "src" / "models" / "qwen4-35b-a3b"),
            "/workspace/clover-framework/clover-ai-system/src/models/media",
            "/workspace/clover-framework/clover-ai-system/src/models/qwen4-35b-a3b",
            "/workspace/clover-ai-system/src/models/media",
            "/workspace/clover-ai-system/src/models/qwen4-35b-a3b",
        ):
            if os.path.isdir(mp) and mp not in sys.path:
                sys.path.insert(0, mp)

        HGNativeLinear = None
        lib = None
        cq_mod = None
        if self.use_cuda:
            from hg_media_pack_and_run import HGNativeLinear as _HGLinear, get_hg_accel_lib  # type: ignore[import-not-found]

            HGNativeLinear = _HGLinear
            torch.cuda.set_device(self.dev)
            lib = get_hg_accel_lib()
        else:
            import convert_qwen4_35b_full_hg4 as _cq_mod  # type: ignore[import-not-found]

            cq_mod = _cq_mod
            try:
                torch.set_num_threads(min(32, max(4, (os.cpu_count() or 8) // 2)))
            except Exception:
                pass

        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        vcfg_d = dict(cfg.get("vision_config") or {})
        vcfg = Qwen3VLVisionConfig(**{k: v for k, v in vcfg_d.items() if k != "model_type"})
        vcfg._attn_implementation = "sdpa"
        vmod = Qwen3VLVisionModel(vcfg).to(dtype=torch.bfloat16)

        raw = memoryview((mdir / "vision_encoder.hg8").read_bytes())
        magic, hlen = struct.unpack_from("<4sI", raw, 0)
        if magic != b"Q4VI":
            raise ValueError(f"Invalid vision_encoder.hg8 magic {magic!r}")
        hdr = json.loads(bytes(raw[8 : 8 + hlen]))
        base = 8 + hlen
        tmap = {e["name"].replace("model.visual.", "", 1): e for e in hdr["tensors"]}

        def _get_fp16(entry: dict[str, Any]):
            b = raw[base + entry["offset"] : base + entry["offset"] + entry["nbytes"]]
            arr = np.frombuffer(b, dtype=np.float16).reshape(entry["shape"])
            return torch.from_numpy(arr.copy()).to(device=self.device_str, dtype=torch.bfloat16)

        def _dequant_hg8_cpu(entry: dict[str, Any]):
            b = raw[base + entry["offset"] : base + entry["offset"] + entry["nbytes"]]
            r_orig, k_flag = struct.unpack_from("<II", b, 0)
            k_orig = int(k_flag & 0x7FFFFFFF)
            r_pad = ((r_orig + 15) // 16) * 16
            k_pad = ((k_orig + 127) // 128) * 128
            nb = k_pad // 128
            off = 8
            pre_diag = torch.from_numpy(np.frombuffer(b[off : off + k_pad * 4], dtype=np.float32).copy())
            off += k_pad * 4
            sc_bytes = (r_pad // 16) * nb * 16 * 2
            scales = np.frombuffer(b[off : off + sc_bytes], dtype=np.uint16)
            off += sc_bytes
            tiles = np.frombuffer(b[off:], dtype=np.uint8)
            sc_f32 = (
                torch.from_numpy(scales.copy())
                .view(torch.float16)
                .reshape(r_pad // 16, nb, 16)
                .permute(0, 2, 1)
                .reshape(r_pad, nb, 1)
                .float()
            )
            q_s8 = (
                torch.from_numpy(tiles.copy())
                .reshape(r_pad // 16, nb, 32, 16, 4)
                .permute(0, 3, 1, 2, 4)
                .reshape(r_pad, nb, 128)
                .float()
                - 128.0
            )
            w_dq = (cq_mod.fwht128(q_s8 * sc_f32).reshape(r_pad, k_pad) * pre_diag.unsqueeze(0))[:r_orig, :k_orig]
            return w_dq.to(device="cpu", dtype=torch.bfloat16).contiguous()

        def _upload_hg8(entry: dict[str, Any], bias_entry: dict[str, Any] | None = None) -> tuple[int, int, int]:
            b = raw[base + entry["offset"] : base + entry["offset"] + entry["nbytes"]]
            r_orig, k_flag = struct.unpack_from("<II", b, 0)
            is_hg8 = bool(k_flag & 0x80000000)
            k_orig = int(k_flag & 0x7FFFFFFF)
            r_pad = ((r_orig + 15) // 16) * 16
            k_pad = ((k_orig + 127) // 128) * 128
            off = 8
            pre_diag = np.frombuffer(b[off : off + k_pad * 4], dtype=np.float32)
            off += k_pad * 4
            sc_bytes = (r_pad // 16) * (k_pad // 128) * 16 * 2
            scales = np.frombuffer(b[off : off + sc_bytes], dtype=np.uint16)
            off += sc_bytes
            tiles = np.frombuffer(b[off:], dtype=np.uint8)
            bias_f32 = None
            bias_ptr = None
            if bias_entry is not None:
                bb = raw[base + bias_entry["offset"] : base + bias_entry["offset"] + bias_entry["nbytes"]]
                bias_f32 = np.ascontiguousarray(np.frombuffer(bb, dtype=np.float16).astype(np.float32))
                bias_ptr = bias_f32.ctypes.data_as(ctypes.c_void_p)
            h_ptr = lib.hg_cuda_media_upload_mat(
                self.dev,
                tiles.ctypes.data_as(ctypes.c_void_p),
                scales.ctypes.data_as(ctypes.c_void_p),
                pre_diag.ctypes.data_as(ctypes.c_void_p),
                bias_ptr,
                r_orig,
                r_pad,
                k_pad,
                8 if is_hg8 else 4,
                ctypes.cast(LUT16_U8_ARR, ctypes.c_void_p),
            )
            return int(h_ptr), int(r_orig), int(k_orig)

        consumed_keys: set[str] = set()
        self.hg_linear_count = 0
        for name, mod in list(vmod.named_modules()):
            if isinstance(mod, nn.Linear):
                wk, bk = f"{name}.weight", f"{name}.bias"
                parent_name, _, attr = name.rpartition(".")
                parent = vmod.get_submodule(parent_name) if parent_name else vmod
                if wk in tmap and tmap[wk]["format"] == "hg8_16r":
                    b_ent = tmap.get(bk)
                    consumed_keys.add(wk)
                    if b_ent is not None:
                        consumed_keys.add(bk)
                    if self.use_cuda:
                        h_ptr, r_o, k_o = _upload_hg8(tmap[wk], bias_entry=b_ent)
                        hg_lin = HGNativeLinear(h_ptr, k_o, r_o, 8, dev=self.dev)
                        setattr(parent, attr, hg_lin)
                    else:
                        mod.weight = nn.Parameter(_dequant_hg8_cpu(tmap[wk]), requires_grad=False)
                        if b_ent is not None:
                            mod.bias = nn.Parameter(_get_fp16(b_ent), requires_grad=False)
                    self.hg_linear_count += 1
                elif wk in tmap:
                    mod.weight = nn.Parameter(_get_fp16(tmap[wk]), requires_grad=False)
                    consumed_keys.add(wk)
                    if bk in tmap:
                        mod.bias = nn.Parameter(_get_fp16(tmap[bk]), requires_grad=False)
                        consumed_keys.add(bk)
            elif isinstance(mod, nn.Embedding):
                wk = f"{name}.weight"
                if wk in tmap and tmap[wk]["format"] == "hg8_16r":
                    consumed_keys.add(wk)
                    if self.use_cuda:
                        h_ptr, r_o, k_o = _upload_hg8(tmap[wk], bias_entry=None)
                        tmp_lin = HGNativeLinear(h_ptr, k_o, r_o, 8, dev=self.dev)
                        w_deq = tmp_lin(torch.eye(k_o, device=f"cuda:{self.dev}", dtype=torch.bfloat16)).T.contiguous()
                    else:
                        w_deq = _dequant_hg8_cpu(tmap[wk])
                    mod.weight = nn.Parameter(w_deq, requires_grad=False)
            elif isinstance(mod, (nn.LayerNorm, nn.Conv3d)):
                wk, bk = f"{name}.weight", f"{name}.bias"
                if wk in tmap:
                    mod.weight = nn.Parameter(_get_fp16(tmap[wk]), requires_grad=False)
                    consumed_keys.add(wk)
                if bk in tmap:
                    mod.bias = nn.Parameter(_get_fp16(tmap[bk]), requires_grad=False)
                    consumed_keys.add(bk)

        unloaded = sorted(set(tmap.keys()) - consumed_keys)
        if unloaded:
            raise RuntimeError(f"vision_encoder.hg8 had {len(unloaded)} unloaded tensor(s): {unloaded[:5]}")

        self.vmod = vmod.to(self.device_str).eval()
        p_cfg = json.loads((mdir / "preprocessor_config.json").read_text(encoding="utf-8")) if (mdir / "preprocessor_config.json").is_file() else {}
        # Cap longest_edge cleanly at 1024*1024 (~1024 merged tokens max) so multi-image prompts always fit d_soft_in (4096)
        self.iproc = Qwen2VLImageProcessor(
            size={"shortest_edge": 64 * 32 * 32, "longest_edge": 768 * 32 * 32},
            patch_size=int(vcfg_d.get("patch_size", 16)),
            temporal_patch_size=int(vcfg_d.get("temporal_patch_size", 2)),
            merge_size=int(vcfg_d.get("spatial_merge_size", 2)),
            image_mean=p_cfg.get("image_mean", [0.5, 0.5, 0.5]),
            image_std=p_cfg.get("image_std", [0.5, 0.5, 0.5]),
        )

    def encode_image(
        self,
        image_bytes_or_pil: bytes | Image.Image,
        *,
        crop_box_norm: tuple[float, float, float, float] | None = None,
        upscale_crop: float = 1.0,
    ) -> dict[str, Any]:
        """Encode full image or normalized `[x1, y1, x2, y2]` region into `Qwen4` `L0_in` `[N_patches, 2048]` states."""
        import torch

        t0 = time.perf_counter()
        pil = (
            Image.open(io.BytesIO(image_bytes_or_pil)).convert("RGB")
            if isinstance(image_bytes_or_pil, (bytes, bytearray))
            else image_bytes_or_pil.convert("RGB")
        )
        orig_w, orig_h = pil.size
        if crop_box_norm is not None:
            x1, y1, x2, y2 = crop_box_norm
            x1p = max(0, min(orig_w - 4, int(round(float(x1) * orig_w))))
            y1p = max(0, min(orig_h - 4, int(round(float(y1) * orig_h))))
            x2p = max(x1p + 4, min(orig_w, int(round(float(x2) * orig_w))))
            y2p = max(y1p + 4, min(orig_h, int(round(float(y2) * orig_h))))
            pil = pil.crop((x1p, y1p, x2p, y2p))
            if upscale_crop > 1.01 and max(pil.size) * upscale_crop <= 1536:
                pil = pil.resize(
                    (max(32, int(round(pil.width * upscale_crop))), max(32, int(round(pil.height * upscale_crop)))),
                    Image.Resampling.BICUBIC,
                )

        bf = self.iproc(images=pil, return_tensors="pt")
        pv = bf["pixel_values"].to(device=self.device_str, dtype=torch.bfloat16)
        gthw = bf["image_grid_thw"].to(device=self.device_str)
        with torch.inference_mode():
            out = self.vmod(pv, grid_thw=gthw)
        out_t = (
            out.pooler_output
            if hasattr(out, "pooler_output") and out.pooler_output is not None
            else (out[0] if isinstance(out, tuple) else out.last_hidden_state)
        )
        f32 = out_t.detach().float().cpu().numpy()
        f16 = f32.astype(np.float16)
        rms = float(np.sqrt(np.mean(f32.astype(np.float64) ** 2)))
        grid_list = [int(x) for x in gthw[0].detach().cpu().tolist()]
        sha = hashlib.sha256(f16.tobytes()).hexdigest()[:16]
        return {
            "ok": True,
            "modality_id": "qwen4_vision_hg8",
            "port": "L0_in",
            "n_patches": int(f32.shape[0]),
            "dim": int(f32.shape[1]),
            "grid_thw": grid_list,
            "rms": round(rms, 5),
            "sha256_16": sha,
            "states_f16_b64": base64.b64encode(f16.tobytes()).decode("ascii"),
            "image_size": [orig_w, orig_h],
            "encoded_size": list(pil.size),
            "hg8_linear_layers": self.hg_linear_count,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
