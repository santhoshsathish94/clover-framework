#!/usr/bin/env python3
"""
Task 3: VibeThinker-1.5B vs Qwen2.5-Math-1.5B Weight & Geometry Tomography
Tests whether the VibeThinker-3B fingerprint (shrink-and-carve, L01 filter,
H>M>L RoPE, k_bias spike, global mean flip, sharpened 0..9 geometry) repeats
across a completely different base model and parameter scale.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import time
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tomography_vt3b as T


class SingleSafetensorStore:
    """Handles either single model.safetensors or sharded index.json."""
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                self.weight_map = json.load(f)["weight_map"]
        else:
            single = os.path.join(model_dir, "model.safetensors")
            fsize = os.path.getsize(single)
            with open(single, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            self.weight_map = {k: "model.safetensors" for k in hdr.keys() if k != "__metadata__"}
        self._headers = {}
        self._mmaps = {}
        for shard in sorted(set(self.weight_map.values())):
            path = os.path.join(model_dir, shard)
            fsize = os.path.getsize(path)
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            self._headers[shard] = (8 + hlen, hdr, fsize)
            self._mmaps[shard] = np.memmap(path, dtype=np.uint8, mode="r")

    def keys(self) -> List[str]:
        return sorted(self.weight_map.keys())

    def dtype_of(self, name: str) -> str:
        shard = self.weight_map[name]
        return self._headers[shard][1][name]["dtype"]

    def shape_of(self, name: str) -> List[int]:
        shard = self.weight_map[name]
        return self._headers[shard][1][name]["shape"]

    def get_bf16_u16(self, name: str) -> np.ndarray:
        shard = self.weight_map[name]
        base_off, hdr, fsize = self._headers[shard]
        entry = hdr[name]
        start, end = entry["data_offsets"]
        dtype = entry["dtype"]
        shape = entry["shape"]
        if dtype != "BF16":
            raise ValueError(f"Expected BF16 for {name}, got {dtype}")
        raw = self._mmaps[shard][base_off + start : base_off + end]
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape)

    def get_f32(self, name: str) -> np.ndarray:
        dt = self.dtype_of(name)
        if dt == "BF16":
            return T.bf16_u16_to_f32(self.get_bf16_u16(name))
        shard = self.weight_map[name]
        base_off, hdr, _ = self._headers[shard]
        start, end = hdr[name]["data_offsets"]
        shape = hdr[name]["shape"]
        raw = self._mmaps[shard][base_off + start : base_off + end]
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        raise ValueError(f"Unsupported dtype {dt} for {name}")


def main():
    t0 = time.time()
    vt_dir = "/root/vibethinker-lab/vt15b"
    base_dir = "/root/vibethinker-lab/base15b"
    base = SingleSafetensorStore(base_dir)
    vt = SingleSafetensorStore(vt_dir)
    rng = np.random.default_rng(2026)

    bk, vk = set(base.keys()), set(vt.keys())
    print("=== 1.5B KEY & DTYPE DIFF ===")
    print(f"  base tensors={len(bk)}, vt tensors={len(vk)}")
    print(f"  only_vt={sorted(vk - bk)}")
    print(f"  only_base={sorted(bk - vk)}")
    dtypes_b = {base.dtype_of(k) for k in bk}
    dtypes_v = {vt.dtype_of(k) for k in vk}
    print(f"  dtypes base={dtypes_b}, vt={dtypes_v}")
    if "lm_head.weight" in vk and "model.embed_tokens.weight" in vk:
        e = vt.get_f32("model.embed_tokens.weight")
        h = vt.get_f32("lm_head.weight")
        print(f"  lm_head vs embed_tokens: shape={list(h.shape)} vs {list(e.shape)}, rel_diff={np.linalg.norm(h-e)/(np.linalg.norm(e)+1e-30):.4e}")

    # Config Check
    cfg_v = json.load(open(f"{vt_dir}/config.json"))
    cfg_b = json.load(open(f"{base_dir}/config.json"))
    n_layers = cfg_v["num_hidden_layers"]
    n_q_heads = cfg_v["num_attention_heads"]
    n_kv_heads = cfg_v["num_key_value_heads"]
    head_dim = cfg_v["hidden_size"] // n_q_heads
    print(f"  layers={n_layers}, q_heads={n_q_heads}, kv_heads={n_kv_heads}, head_dim={head_dim}")
    print(f"  rope_theta: base={cfg_b.get('rope_theta')} -> vt={cfg_v.get('rope_theta')}")

    # All-layer fast profile
    print("\n=== ALL 28 LAYERS FAST PROFILE (1.5B) ===")
    print("L  | q_rel  q_a*  q_b  | k_rel  k_a*  k_b  | v_rel  o_rel | g_rel  g_a*  swiglu(p50) | ln_in  ln_po | q_rope(H/M/L)")
    layers_fast = {}
    for li in range(n_layers):
        pfx = f"model.layers.{li}."
        row = {}
        for pname in ["self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"]:
            wb = base.get_f32(pfx+pname).astype(np.float64)
            wv = vt.get_f32(pfx+pname).astype(np.float64)
            fb2 = float(np.sum(wb*wb)); fv2 = float(np.sum(wv*wv))
            dot = float(np.sum(wb*wv))
            fd = math.sqrt(float(np.sum((wv-wb)**2)))
            row[pname] = {"rel_dw": fd/(math.sqrt(fb2)+1e-30), "alpha_star": dot/(fb2+1e-30), "cos_bv": dot/(math.sqrt(fb2*fv2)+1e-30), "fro_ratio": math.sqrt(fv2/(fb2+1e-30))}
        ln_in_b = base.get_f32(pfx+"input_layernorm.weight").astype(np.float64)
        ln_in_v = vt.get_f32(pfx+"input_layernorm.weight").astype(np.float64)
        ln_po_b = base.get_f32(pfx+"post_attention_layernorm.weight").astype(np.float64)
        ln_po_v = vt.get_f32(pfx+"post_attention_layernorm.weight").astype(np.float64)
        ln_in_rel = float(np.linalg.norm(ln_in_v-ln_in_b)/(np.linalg.norm(ln_in_b)+1e-30))
        ln_po_rel = float(np.linalg.norm(ln_po_v-ln_po_b)/(np.linalg.norm(ln_po_b)+1e-30))

        # Biases
        b_rels = {}
        for bname in ["self_attn.q_proj.bias","self_attn.k_proj.bias","self_attn.v_proj.bias"]:
            bb = base.get_f32(pfx+bname).astype(np.float64)
            bv = vt.get_f32(pfx+bname).astype(np.float64)
            b_rels[bname.split(".")[1]] = float(np.linalg.norm(bv-bb)/(np.linalg.norm(bb)+1e-30))

        # RoPE Q bands (pairs j, j+64)
        qb = base.get_f32(pfx+"self_attn.q_proj.weight").astype(np.float64).reshape(n_q_heads, head_dim, -1)
        qv = vt.get_f32(pfx+"self_attn.q_proj.weight").astype(np.float64).reshape(n_q_heads, head_dim, -1)
        qd = qv - qb
        half = head_dim // 2
        band_rel = [math.sqrt(float(np.sum(qd[:,[j,j+half],:]**2)))/(math.sqrt(float(np.sum(qb[:,[j,j+half],:]**2)))+1e-30) for j in range(half)]
        hml = [float(np.mean(band_rel[:16])), float(np.mean(band_rel[16:48])), float(np.mean(band_rel[48:]))]

        # SwiGLU gauge-invariant product ratio
        up_b = base.get_f32(pfx+"mlp.up_proj.weight").astype(np.float64)
        up_v = vt.get_f32(pfx+"mlp.up_proj.weight").astype(np.float64)
        dn_b = base.get_f32(pfx+"mlp.down_proj.weight").astype(np.float64)
        dn_v = vt.get_f32(pfx+"mlp.down_proj.weight").astype(np.float64)
        pr = (np.linalg.norm(up_v,axis=1)*np.linalg.norm(dn_v,axis=0)) / (np.linalg.norm(up_b,axis=1)*np.linalg.norm(dn_b,axis=0)+1e-30)
        sw = {"mean": float(pr.mean()), "p01": float(np.percentile(pr,1)), "p50": float(np.percentile(pr,50)), "p99": float(np.percentile(pr,99)), "max": float(pr.max())}

        row["ln_in_rel"] = ln_in_rel; row["ln_po_rel"] = ln_po_rel; row["bias_rel"] = b_rels; row["q_rope_hml"] = hml; row["swiglu"] = sw
        layers_fast[str(li)] = row
        q = row["self_attn.q_proj.weight"]; k = row["self_attn.k_proj.weight"]
        v = row["self_attn.v_proj.weight"]; o = row["self_attn.o_proj.weight"]; g = row["mlp.gate_proj.weight"]
        print(f"{li:02d} | {q['rel_dw']:.3f} {q['alpha_star']:.3f} {b_rels['q_proj']:.3f} | {k['rel_dw']:.3f} {k['alpha_star']:.3f} {b_rels['k_proj']:.3f} | {v['rel_dw']:.3f} {o['rel_dw']:.3f} | {g['rel_dw']:.3f} {g['alpha_star']:.3f} {sw['mean']:.3f}({sw['p50']:.3f}) | {ln_in_rel:.3f}  {ln_po_rel:.3f} | {hml[0]:.2f}/{hml[1]:.2f}/{hml[2]:.2f}", flush=True)

    fn_b = base.get_f32("model.norm.weight").astype(np.float64)
    fn_v = vt.get_f32("model.norm.weight").astype(np.float64)
    fn_rel = float(np.linalg.norm(fn_v-fn_b)/(np.linalg.norm(fn_b)+1e-30))
    fn_rmean = float(np.mean(fn_v/(fn_b+1e-30)))
    print(f"final_norm: rel_dw={fn_rel:.4f}  ratio_mean={fn_rmean:.4f}")

    # Mid-layer (L14) detailed spectral + 3-null audit
    print("\n=== LAYER 14 SPECTRAL + NULL AUDIT (1.5B) ===", flush=True)
    l14 = {}
    for pname in ["self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"]:
        nm = f"model.layers.14.{pname}"
        ub = T.f32_to_bf16_u16_rne(base.get_f32(nm))
        uv = T.f32_to_bf16_u16_rne(vt.get_f32(nm))
        r = T.analyze_matrix_pair(nm, ub, uv, rng, do_spectral=True, do_nulls=True)
        l14[pname] = r
        print(f"  {pname:28s} rel_dw={r['rel_dw']:.4f} s-1={r['scale_minus_1']:+.4f} erank/rad={r['coherence_vs_rademacher']['erank_ratio']:.3f} U16r={r['align_dwp_base']['U16_ratio']:.1f} V16r={r['align_dwp_base']['V16_ratio']:.1f} ray64={r['rayleigh_dwp_on_base']['top64_mean_rel']:+.3f}({r['rayleigh_dwp_on_base']['top64_pos_count']}/64) u1={r['align_vt_base']['u1_abs_cos']:.3f}", flush=True)

    # Embedding tomography (fast, no giant Gram)
    print("\n=== EMBEDDING TOMOGRAPHY (1.5B) ===", flush=True)
    tok_vt = json.load(open(f"{vt_dir}/tokenizer.json"))
    tcfg_vt = json.load(open(f"{vt_dir}/tokenizer_config.json"))
    tcfg_bs = json.load(open(f"{base_dir}/tokenizer_config.json"))
    vocab_map = tok_vt["model"]["vocab"]
    id2tok = {v: k for k, v in vocab_map.items()}
    added_vt = tcfg_vt.get("added_tokens_decoder", {})
    added_bs = tcfg_bs.get("added_tokens_decoder", {})
    for sid, info in added_vt.items(): id2tok[int(sid)] = info["content"]
    max_bpe_id = max(vocab_map.values())
    active_end = max(max_bpe_id, max(int(k) for k in added_vt)) + 1

    Eb = base.get_f32("model.embed_tokens.weight").astype(np.float64)
    Ev = vt.get_f32("model.embed_tokens.weight").astype(np.float64)
    dE = Ev - Eb
    nb = np.linalg.norm(Eb, axis=1); nv = np.linalg.norm(Ev, axis=1); nd = np.linalg.norm(dE, axis=1)
    rel = nd/(nb+1e-30); dnorm = nv - nb
    omc = np.maximum(0.0, 1.0 - np.sum(Eb*Ev, axis=1)/(nb*nv+1e-30))
    for lbl, m in [("active_bpe", np.arange(len(Eb))<=max_bpe_id), ("added", (np.arange(len(Eb))>max_bpe_id)&(np.arange(len(Eb))<active_end)), ("unused_pad", np.arange(len(Eb))>=active_end)]:
        print(f"  {lbl:12s} n={int(m.sum()):6d}  ||Eb||={nb[m].mean():.3f}  ||Ev||={nv[m].mean():.3f}  ||dE||={nd[m].mean():.3f}  rel={rel[m].mean():.3f}  1-cos={omc[m].mean():.3f}  dnorm={dnorm[m].mean():+.3f}")

    mb, mv = Eb[:max_bpe_id+1].mean(0), Ev[:max_bpe_id+1].mean(0)
    cos_mu = float(np.dot(mb,mv)/(np.linalg.norm(mb)*np.linalg.norm(mv)+1e-30))
    ab_c = Eb[:max_bpe_id+1] - mb; av_c = Ev[:max_bpe_id+1] - mv
    omc_ctr = float(np.mean(1.0 - np.sum(ab_c*av_c, axis=1)/(np.linalg.norm(ab_c,axis=1)*np.linalg.norm(av_c,axis=1)+1e-30)))
    print(f"  anisotropy: ||mu_b||={np.linalg.norm(mb):.3f} ||mu_v||={np.linalg.norm(mv):.3f} cos(mu_b,mu_v)={cos_mu:+.4f} active_ctr_1-cos={omc_ctr:.4f}")

    for tid in [151643, 151644, 151645, 151659, 151660, 151661, 151665, 151666]:
        print(f"  tok {tid} {id2tok.get(tid,'')!r:20s}: ||Eb||={nb[tid]:.3f} -> ||Ev||={nv[tid]:.3f}  rel={rel[tid]:.3f}  1-cos={omc[tid]:.3f}")

    Ev_u = Ev / (nv[:,None]+1e-30)
    for tid, lbl in [(151665, "<think>"), (151666, "</think>")]:
        sims = Ev_u @ Ev_u[tid]
        top = np.argsort(sims)[::-1][1:11]
        print(f"  NN {lbl}: " + ", ".join(f"{id2tok.get(int(i), str(i))!r}({sims[i]:.2f})" for i in top))

    active_ids = np.arange(max_bpe_id + 1)
    bpe_norms = nb[active_ids]
    def find_ids(ws): return sorted({vocab_map[w] for w in ws if w in vocab_map})
    for gn, gids in {
        "digits_0_9": [vocab_map[str(i)] for i in range(10)],
        "math_ops_bare": find_ids(["+","-","*","/","=","<",">","^","&","|","%"]),
        "math_ops_space": find_ids(["Ġ+","Ġ-","Ġ*","Ġ/","Ġ=","Ġ<","Ġ>","Ġ^","Ġ&","Ġ|","Ġ%"]),
        "code_kw_space": find_ids(["Ġdef","Ġreturn","Ġfor","Ġwhile","Ġif","Ġelse","Ġclass","Ġimport","Ġint","Ġstruct"]),
        "reason_space": find_ids(["ĠWait","ĠTherefore","ĠThus","ĠStep","ĠLet","ĠCheck","ĠVerify","ĠAlternatively","ĠBecause","ĠSuppose","ĠHence","ĠHowever"]),
    }.items():
        g = np.array(gids)
        matched = [int(rng.choice(active_ids[np.abs(bpe_norms - nb[ti]) <= 0.02*nb[ti]])) for ti in gids if np.any(np.abs(bpe_norms - nb[ti]) <= 0.02*nb[ti])]
        cm = np.array(matched)
        print(f"  {gn:16s} 1-cos={omc[g].mean():.3f} (ctrl {omc[cm].mean():.3f}) | dnorm={dnorm[g].mean():+.3f} (ctrl {dnorm[cm].mean():+.3f})")

    for lbl, ids in [("digits_0_9", [vocab_map[str(i)] for i in range(10)]), ("ctrl_a_j", [vocab_map[chr(ord('a')+i)] for i in range(10)]), ("ctrl_A_J", [vocab_map[chr(ord('A')+i)] for i in range(10)])]:
        rb = T.mantel_distance_corr((Eb-mb)[ids], 3000, rng)
        rv = T.mantel_distance_corr((Ev-mv)[ids], 3000, rng)
        rd = T.mantel_distance_corr(dE[ids], 3000, rng)
        print(f"  mantel {lbl:10s}: base={rb['mantel_r']:+.3f}(p={rb['perm_p']:.4f}) -> vt={rv['mantel_r']:+.3f}(p={rv['perm_p']:.4f}) | dE={rd['mantel_r']:+.3f}(p={rd['perm_p']:.4f})")

    out = {"layers_fast": layers_fast, "final_norm_rel": fn_rel, "final_norm_ratio_mean": fn_rmean, "layer_14": l14, "anisotropy": {"cos_mu": cos_mu, "omc_ctr": omc_ctr}, "elapsed_s": time.time()-t0}
    with open("/root/vibethinker-lab/vt15b_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nVT15B_DONE elapsed={out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
