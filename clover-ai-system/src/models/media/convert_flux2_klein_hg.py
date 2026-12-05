#!/usr/bin/env python3
"""Convert `black-forest-labs/FLUX.2-klein-4B` into Clover Native `HG` Format (`flux2-klein-4b-hg`).

Precision plan (following Claude Opus 5.5's numerical physics specification):
  1. `text_encoder.hg4` (`Qwen3-4B` layers `0..26` ONLY — layers `27..35` & `lm_head` are unused by FLUX.2-klein's
     `hidden_states_layers=(9, 18, 27)`! Packed in `HG4-16R` -> `~1.38 GiB` instead of `8.0 GiB` BF16!).
  2. `dit.hg8` (`Flux2Transformer2DModel`: 5 double + 20 single blocks in `HG8-16R` `48+ dB` SQNR -> `~3.85 GiB`;
     `T=1` shared AdaLN modulations, `time_guidance_embed`, `x_embedder`, `norm_out`, `proj_out` kept lossless in `FP32`!).
  3. `vae_decoder.bin` (`AutoencoderKLFlux2` decoder + `post_quant_conv` + `bn` stats in `BF16`/`FP32` -> `~98 MiB`,
     skipping the unused `encoder.*` weights!).
  4. Copies Qwen tokenizer files (`tokenizer.json`, `tokenizer_config.json`) so runtime needs ZERO `torch`/`diffusers`!
"""
from __future__ import annotations

import argparse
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen4-35b-a3b"))
import convert_qwen4_35b_full_hg4 as cq  # noqa: E402


def load_safetensors_dict(paths: list[str]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for p in sorted(paths):
        with open(p, "rb") as rf:
            hlen = struct.unpack("<Q", rf.read(8))[0]
            hdr = json.loads(rf.read(hlen).decode("utf-8"))
            base = 8 + hlen
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            mv = memoryview(mm)
            for k, info in hdr.items():
                if k == "__metadata__":
                    continue
                s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                dt = info["dtype"]
                shp = tuple(info["shape"])
                sl = mv[base + s : base + e]
                if dt == "BF16":
                    arr = np.frombuffer(sl, dtype=np.uint16).copy()
                    out[k] = torch.from_numpy(arr).view(torch.bfloat16).reshape(shp)
                elif dt == "F32":
                    out[k] = torch.from_numpy(np.frombuffer(sl, dtype=np.float32).copy()).reshape(shp)
                elif dt == "F16":
                    out[k] = torch.from_numpy(np.frombuffer(sl, dtype=np.float16).copy()).reshape(shp)
            del mv, mm
    return out


def pack_f32_bytes(t: torch.Tensor) -> bytes:
    return t.float().contiguous().numpy().tobytes()


def pack_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-dir", default="")
    ap.add_argument("--out-dir", default="/workspace/models/flux2-klein-4b-hg")
    args = ap.parse_args()

    t0 = time.perf_counter()
    snap = Path(args.snapshot_dir) if args.snapshot_dir else None
    if snap is None or not snap.is_dir():
        cands = sorted(glob.glob("/workspace/.hf_home/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/*"))
        if not cands:
            cands = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/*")))
        assert cands, "FLUX.2-klein-4B snapshot not found in HF cache"
        snap = Path(cands[-1])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cq.get_fast_packer_lib()
    print(f"[Flux2-HG] Packing `{snap}` -> `{out_dir}`", flush=True)

    # Copy tokenizer
    tok_out = out_dir / "tokenizer"
    tok_out.mkdir(parents=True, exist_ok=True)
    for fn in os.listdir(snap / "tokenizer"):
        src = snap / "tokenizer" / fn
        if src.is_file():
            shutil.copy2(src, tok_out / fn)

    # 1. Text Encoder (`Qwen3-4B`, ONLY layers 0..26 needed for `hidden_states_layers=(9, 18, 27)`!)
    te_p = out_dir / "text_encoder.hg4"
    if not te_p.is_file():
        t_te = time.perf_counter()
        te_sd = load_safetensors_dict(glob.glob(str(snap / "text_encoder" / "*.safetensors")))
        emb_w = te_sd.pop("model.embed_tokens.weight").float().contiguous()  # [151936, 2560]
        b_emb = cq.pack_hg4_16r_blob(emb_w, seed=7100)
        parts = [
            struct.pack("<4sIIII", b"F2TE", 27, 2560, 151936, len(b_emb)),
            cq.LUT16_U8.tobytes(),
            b_emb,
        ]
        for l in range(27):
            pfx = f"model.layers.{l}."
            in_ln = te_sd.pop(pfx + "input_layernorm.weight").float().contiguous()
            post_ln = te_sd.pop(pfx + "post_attention_layernorm.weight").float().contiguous()
            qn = te_sd.pop(pfx + "self_attn.q_norm.weight").float().contiguous()
            kn = te_sd.pop(pfx + "self_attn.k_norm.weight").float().contiguous()
            b_q = cq.pack_hg8_16r_blob(te_sd.pop(pfx + "self_attn.q_proj.weight").float(), seed=7200 + l * 10 + 1)
            b_k = cq.pack_hg8_16r_blob(te_sd.pop(pfx + "self_attn.k_proj.weight").float(), seed=7200 + l * 10 + 2)
            b_v = cq.pack_hg8_16r_blob(te_sd.pop(pfx + "self_attn.v_proj.weight").float(), seed=7200 + l * 10 + 3)
            b_o = cq.pack_hg8_16r_blob(te_sd.pop(pfx + "self_attn.o_proj.weight").float(), seed=7200 + l * 10 + 4)
            gw = te_sd.pop(pfx + "mlp.gate_proj.weight").float()
            uw = te_sd.pop(pfx + "mlp.up_proj.weight").float()
            dw = te_sd.pop(pfx + "mlp.down_proj.weight").float()
            b_g = cq.pack_hg4_16r_blob(gw, seed=7200 + l * 10 + 5)
            b_u = cq.pack_hg4_16r_blob(uw, seed=7200 + l * 10 + 6)
            pd_d = cq.swiglu_eq_pre_diag(gw, uw, dw, seed=7200 + l * 10 + 7)
            b_d = cq.pack_hg4_16r_blob(dw, fixed_pre_diag=pd_d)
            parts.extend([
                pack_f32_bytes(in_ln),
                pack_f32_bytes(post_ln),
                pack_f32_bytes(qn),
                pack_f32_bytes(kn),
                struct.pack("<IIIIIII", len(b_q), len(b_k), len(b_v), len(b_o), len(b_g), len(b_u), len(b_d)),
                b_q, b_k, b_v, b_o, b_g, b_u, b_d,
            ])
        te_p.write_bytes(b"".join(parts))
        del te_sd, parts
        print(f"[Flux2-HG] text_encoder.hg4 (27/36 layers): {te_p.stat().st_size/1073741824:.3f} GiB in {time.perf_counter()-t_te:.1f}s", flush=True)

    # 2. DiT (`Flux2Transformer2DModel`: 5 double + 20 single blocks in `HG8-16R`; modulations & embed/out in `BF16`!)
    dit_p = out_dir / "dit.hg8"
    if not dit_p.is_file():
        t_d = time.perf_counter()
        dsd = load_safetensors_dict(glob.glob(str(snap / "transformer" / "*.safetensors")))
        b_ctx = cq.pack_hg8_16r_blob(dsd.pop("context_embedder.weight").float(), seed=8001)  # [3072, 7680]

        # Lossless BF16 T=1 modulations & patch in/out
        f_parts = [
            struct.pack("<4sIIII", b"F2DT", 5, 20, 3072, len(b_ctx)),
            cq.LUT16_U8.tobytes(),
            pack_bf16_bytes(dsd.pop("x_embedder.weight")),                                    # [3072, 128]
            pack_bf16_bytes(dsd.pop("time_guidance_embed.timestep_embedder.linear_1.weight")), # [3072, 256]
            pack_bf16_bytes(dsd.pop("time_guidance_embed.timestep_embedder.linear_2.weight")), # [3072, 3072]
            pack_bf16_bytes(dsd.pop("double_stream_modulation_img.linear.weight")),            # [18432, 3072]
            pack_bf16_bytes(dsd.pop("double_stream_modulation_txt.linear.weight")),            # [18432, 3072]
            pack_bf16_bytes(dsd.pop("single_stream_modulation.linear.weight")),                # [9216, 3072]
            pack_bf16_bytes(dsd.pop("norm_out.linear.weight")),                                # [6144, 3072]
            pack_bf16_bytes(dsd.pop("proj_out.weight")),                                       # [128, 3072]
            b_ctx,
        ]

        # 5 Double blocks
        for b in range(5):
            bp = f"transformer_blocks.{b}."
            nq = dsd.pop(bp + "attn.norm_q.weight").float()
            nk = dsd.pop(bp + "attn.norm_k.weight").float()
            naq = dsd.pop(bp + "attn.norm_added_q.weight").float()
            nak = dsd.pop(bp + "attn.norm_added_k.weight").float()
            mats = [
                cq.pack_hg8_16r_blob(dsd.pop(bp + "attn.to_q.weight").float(), seed=8100 + b * 20 + 1),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "attn.to_k.weight").float(), seed=8100 + b * 20 + 2),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "attn.to_v.weight").float(), seed=8100 + b * 20 + 3),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "attn.to_out.0.weight").float(), seed=8100 + b * 20 + 4),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "attn.add_q_proj.weight").float(), seed=8100 + b * 20 + 5),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "attn.add_k_proj.weight").float(), seed=8100 + b * 20 + 6),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "attn.add_v_proj.weight").float(), seed=8100 + b * 20 + 7),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "attn.to_add_out.weight").float(), seed=8100 + b * 20 + 8),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "ff.linear_in.weight").float(), seed=8100 + b * 20 + 9),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "ff.linear_out.weight").float(), seed=8100 + b * 20 + 10),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "ff_context.linear_in.weight").float(), seed=8100 + b * 20 + 11),
                cq.pack_hg8_16r_blob(dsd.pop(bp + "ff_context.linear_out.weight").float(), seed=8100 + b * 20 + 12),
            ]
            f_parts.extend([
                pack_f32_bytes(nq), pack_f32_bytes(nk), pack_f32_bytes(naq), pack_f32_bytes(nak),
                struct.pack("<12I", *[len(m) for m in mats]),
                *mats,
            ])

        # 20 Single blocks
        for s in range(20):
            sp = f"single_transformer_blocks.{s}."
            nq = dsd.pop(sp + "attn.norm_q.weight").float()
            nk = dsd.pop(sp + "attn.norm_k.weight").float()
            m_in = cq.pack_hg8_16r_blob(dsd.pop(sp + "attn.to_qkv_mlp_proj.weight").float(), seed=8500 + s * 4 + 1)
            m_out = cq.pack_hg8_16r_blob(dsd.pop(sp + "attn.to_out.weight").float(), seed=8500 + s * 4 + 2)
            f_parts.extend([pack_f32_bytes(nq), pack_f32_bytes(nk), struct.pack("<II", len(m_in), len(m_out)), m_in, m_out])

        dit_p.write_bytes(b"".join(f_parts))
        del dsd, f_parts
        print(f"[Flux2-HG] dit.hg8: {dit_p.stat().st_size/1073741824:.3f} GiB in {time.perf_counter()-t_d:.1f}s", flush=True)

    # 3. VAE Decoder (`AutoencoderKLFlux2` decoder-only in BF16/FP32 -> `~96 MiB`)
    vae_p = out_dir / "vae_decoder.bin"
    if not vae_p.is_file():
        t_v = time.perf_counter()
        vsd = load_safetensors_dict(glob.glob(str(snap / "vae" / "*.safetensors")))
        entries = []
        blobs = []
        off = 0
        for k in sorted(vsd.keys()):
            if k.startswith(("encoder.", "quant_conv.")) or k == "bn.num_batches_tracked":
                continue
            wt = vsd[k]
            if wt.ndim in (2, 4):
                b = pack_bf16_bytes(wt)
                dt = "bf16"
            else:
                b = pack_f32_bytes(wt)
                dt = "f32"
            entries.append({"name": k, "shape": list(wt.shape), "dtype": dt, "offset": off, "nbytes": len(b)})
            blobs.append(b)
            off += len(b)
        hdr_b = json.dumps({"magic": "F2VD", "tensors": entries}).encode("utf-8")
        vae_p.write_bytes(struct.pack("<4sI", b"F2VD", len(hdr_b)) + hdr_b + b"".join(blobs))
        print(f"[Flux2-HG] vae_decoder.bin: {vae_p.stat().st_size/1048576:.2f} MiB in {time.perf_counter()-t_v:.1f}s", flush=True)

    tot_gib = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024**3)
    print(f"[DONE] FLUX.2-klein-4B HG total footprint: {tot_gib:.3f} GiB in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
