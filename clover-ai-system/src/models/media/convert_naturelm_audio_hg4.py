#!/usr/bin/env python3
"""Clover `HG4-16R` Converter & Runtime Engine for `EarthSpeciesProject/NatureLM-audio`.

Hybrid Native-Acoustic + `HG4` LLM Design (Copilot × Claude Opus 5.5):
  - **Acoustic & Latent Bridge (`Native BF16`, `0.41 GiB`, ZERO quantization loss)**:
    `BEATs` (`90M` 12-layer bioacoustic encoder) + `ln_audio` + `window_level_Qformer` (`0.333s` window)
    + `audio_llama_proj` (`768 -> 4096`).
  - **`8B` LLM Trunk (`Clover HG4-16R`, `16.1 GiB -> ~4.45 GiB` via `libhg_cuda_accel.so` INT8 Tensor Cores)**:
    Folds `NatureLM-audio`'s `rank-32` LoRA (`merging_alpha=0.75`, per Robinson et al. arXiv:2511.05171)
    directly into `Meta-Llama-3.1-8B-Instruct` linear weights (`W_merged = W_base + alpha * (B @ A)`)
    and packs all 224 `LlamaDecoderLayer` projections into `llama_merged_hg4.hgpack` (`HGNativeLinear`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parent / "qwen4-35b-a3b") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "qwen4-35b-a3b"))

import convert_qwen4_35b_full_hg4 as cq  # noqa: E402
from hg_media_pack_and_run import (  # noqa: E402
    _should_pack_hg,
    inject_hgpack_into_module,
    meta_heavy_layers_only,
)


def _read_safetensors_dict(sf_path: str | Path) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    p = Path(sf_path)
    with open(p, "rb") as rf:
        hlen = struct.unpack("<Q", rf.read(8))[0]
        hdr = json.loads(rf.read(hlen).decode("utf-8"))
        hdr.pop("__metadata__", None)
        base = 8 + hlen
    mm = np.memmap(p, dtype=np.uint8, mode="r")
    mv = memoryview(mm)
    for k, info in hdr.items():
        s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        dt = info["dtype"]
        shp = tuple(info["shape"])
        sl = mv[base + s : base + e]
        if dt == "BF16":
            t = torch.from_numpy(np.frombuffer(sl, dtype=np.uint16).copy()).view(torch.bfloat16)
        elif dt == "F16":
            t = torch.from_numpy(np.frombuffer(sl, dtype=np.float16).copy())
        elif dt == "F32":
            t = torch.from_numpy(np.frombuffer(sl, dtype=np.float32).copy())
        elif dt == "I64":
            t = torch.from_numpy(np.frombuffer(sl, dtype=np.int64).copy())
        else:
            continue
        out[k] = t.reshape(shp)
    del mv, mm
    return out


def build_naturelm_hg4_pack(
    out_dir: str | Path = "/workspace/models/naturelm-audio-hg4",
    *,
    naturelm_repo: str = "EarthSpeciesProject/NatureLM-audio",
    llama_repo: str = "NousResearch/Meta-Llama-3.1-8B-Instruct",
    merging_alpha: float = 0.75,
    bits: int = 4,
) -> dict[str, Any]:
    """Download `NatureLM-audio` + ungated `Llama-3.1-8B-Instruct`, fold LoRA, and pack `HG4-16R` + native BF16 audio bridge."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hg_file = out / "llama_merged_hg4.hgpack"
    bridge_file = out / "acoustic_bridge_bf16.pt"
    tok_dir = out / "tokenizer"

    if hg_file.is_file() and bridge_file.is_file() and tok_dir.is_dir():
        print(f"[NatureLM-HG4] Already packed at {out} ({hg_file.stat().st_size / (1024**3):.2f} GiB)", flush=True)
        return {"ok": True, "out_dir": str(out), "hgpack": str(hg_file)}

    t0 = time.perf_counter()
    print(f"[NatureLM-HG4] Pulling `{naturelm_repo}` adapter + BEATs/Q-Former...", flush=True)
    nlm_sf = hf_hub_download(naturelm_repo, "model.safetensors")
    nlm_cfg_p = hf_hub_download(naturelm_repo, "config.json")
    nlm_inf_p = hf_hub_download(naturelm_repo, "inference.yml")
    Path(out / "naturelm_config.json").write_bytes(Path(nlm_cfg_p).read_bytes())
    Path(out / "inference.yml").write_bytes(Path(nlm_inf_p).read_bytes())

    nlm_sd = _read_safetensors_dict(nlm_sf)

    # Separate Native BF16 acoustic bridge (`beats.*`, `ln_audio.*`, `audio_Qformer.*`, `audio_query_tokens`, `audio_llama_proj.*`)
    # from Llama LoRA pairs (`llama_model.base_model.model.<k>.lora_A/B.default.weight`)
    bridge_sd: dict[str, torch.Tensor] = {}
    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    llama_pad_embed: torch.Tensor | None = nlm_sd.get("llama_embed_tokens.weight")

    prefix_lora = "llama_model.base_model.model."
    for k, v in nlm_sd.items():
        if k.startswith(prefix_lora):
            sub = k[len(prefix_lora) :]
            if sub.endswith(".lora_A.default.weight"):
                base_k = sub[: -len(".lora_A.default.weight")] + ".weight"
                lora_a[base_k] = v.float()
            elif sub.endswith(".lora_B.default.weight"):
                base_k = sub[: -len(".lora_B.default.weight")] + ".weight"
                lora_b[base_k] = v.float()
        elif k != "llama_embed_tokens.weight":
            bridge_sd[k] = v.to(torch.bfloat16) if v.is_floating_point() and v.ndim >= 2 else v.float()

    torch.save(bridge_sd, bridge_file)
    print(
        f"[NatureLM-HG4] Saved Native BF16 acoustic bridge ({len(bridge_sd)} tensors, "
        f"{bridge_file.stat().st_size / (1024**2):.1f} MiB) & found {len(lora_a)} LoRA pairs.",
        flush=True,
    )

    print(f"[NatureLM-HG4] Pulling base `{llama_repo}` shards...", flush=True)
    llama_dir = snapshot_download(
        llama_repo,
        allow_patterns=["*.safetensors", "*.json", "tokenizer*"],
    )
    tok = AutoTokenizer.from_pretrained(llama_dir, use_fast=True)
    tok.add_special_tokens({"pad_token": "[PAD]"})
    tok.padding_side = "right"
    tok.save_pretrained(tok_dir)
    for cfg_name in ("config.json", "generation_config.json"):
        src_c = Path(llama_dir) / cfg_name
        if src_c.is_file():
            (out / cfg_name).write_bytes(src_c.read_bytes())

    cq.get_fast_packer_lib()
    sf_shards = sorted(glob.glob(os.path.join(llama_dir, "*.safetensors")))
    assert sf_shards, f"No safetensors found in {llama_dir}"

    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    off = 0
    idx_seed = 9400
    n_hg = 0
    n_aux = 0
    n_lora_folded = 0
    target_vocab = len(tok)

    use_cuda_fold = torch.cuda.is_available()
    fold_dev = torch.device("cuda:0" if use_cuda_fold else "cpu")

    for sfp in sf_shards:
        shard_sd = _read_safetensors_dict(sfp)
        for k in sorted(shard_sd.keys()):
            wt = shard_sd[k]
            # Resize embed_tokens & lm_head by +1 for `[PAD]` using NatureLM's exact trained embedding table!
            if k == "model.embed_tokens.weight" and llama_pad_embed is not None and llama_pad_embed.shape[0] == target_vocab:
                wt = llama_pad_embed.to(torch.bfloat16)
            elif k in ("model.embed_tokens.weight", "lm_head.weight") and wt.shape[0] < target_vocab:
                extra = wt.mean(dim=0, keepdim=True).repeat(target_vocab - wt.shape[0], 1)
                wt = torch.cat([wt, extra], dim=0)

            shp = tuple(wt.shape)
            wf = wt.to(fold_dev, dtype=torch.float32) if (k in lora_a and k in lora_b) else None
            if wf is not None:
                la = lora_a[k].to(fold_dev, dtype=torch.float32)
                lb = lora_b[k].to(fold_dev, dtype=torch.float32)
                # lora_alpha=32, lora_rank=32 -> base scale=1.0, scaled by Robinson et al. merging_alpha (0.75)
                wf = wf + float(merging_alpha) * (lb @ la)
                wt_cpu_f32 = wf.cpu().contiguous()
                del wf, la, lb
                n_lora_folded += 1
            else:
                wt_cpu_f32 = None

            if _should_pack_hg(k, shp):
                idx_seed += 1
                f32_mat = wt_cpu_f32 if wt_cpu_f32 is not None else wt.float().contiguous()
                blob = cq.pack_hg8_16r_blob(f32_mat, seed=idx_seed) if bits == 8 else cq.pack_hg4_16r_blob(f32_mat, seed=idx_seed)
                entries.append({
                    "name": k[:-7],
                    "kind": "hg_linear",
                    "bits": bits,
                    "shape": list(shp),
                    "has_bias": False,
                    "blob_len": len(blob),
                    "bias_len": 0,
                    "offset": off,
                    "nbytes": len(blob),
                })
                chunks.append(blob)
                off += len(blob)
                n_hg += 1
            else:
                src_t = wt_cpu_f32 if wt_cpu_f32 is not None else wt
                if len(shp) >= 2:
                    ab = src_t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
                    adt = "bf16"
                else:
                    ab = src_t.float().contiguous().numpy().tobytes()
                    adt = "f32"
                entries.append({
                    "name": k,
                    "kind": "aux",
                    "dtype": adt,
                    "shape": list(shp),
                    "offset": off,
                    "nbytes": len(ab),
                })
                chunks.append(ab)
                off += len(ab)
                n_aux += 1
        del shard_sd

    meta = {
        "magic": "HGPK",
        "bits": bits,
        "merging_alpha": merging_alpha,
        "lora_folded": n_lora_folded,
        "lut16_u8": cq.LUT16_U8.tolist(),
        "entries": entries,
    }
    hdr_b = json.dumps(meta).encode("utf-8")
    with open(hg_file, "wb") as wf_out:
        wf_out.write(struct.pack("<4sQ", b"HGPK", len(hdr_b)))
        wf_out.write(hdr_b)
        for ch in chunks:
            wf_out.write(ch)
    sz_gib = hg_file.stat().st_size / (1024**3)
    print(
        f"[NatureLM-HG4] Packed `{hg_file.name}`: {n_hg} HG{bits} Linears ({n_lora_folded} LoRA-folded!) "
        f"+ {n_aux} BF16/F32 aux -> {sz_gib:.3f} GiB in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {"ok": True, "out_dir": str(out), "hgpack": str(hg_file), "size_gib": round(sz_gib, 3), "lora_folded": n_lora_folded}


class NatureLMAudioHG4Engine:
    """GPU-resident `NatureLM-audio-HG4` Bioacoustic Foundation Model (`BEATs` BF16 + `Q-Former` BF16 + `Llama-3.1-8B-HG4`)."""

    def __init__(
        self,
        model_dir: str | Path = "/workspace/models/naturelm-audio-hg4",
        *,
        naturelm_code_dir: str | Path = "/workspace/NatureLM-audio",
        dev: int = 0,
    ) -> None:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        import types

        code_p = Path(naturelm_code_dir)
        if code_p.is_dir() and str(code_p) not in sys.path:
            sys.path.insert(0, str(code_p))
        # Pre-seed `NatureLM` and `NatureLM.models` namespace packages without running `NatureLM/models/__init__.py` (`peft`)
        if "NatureLM" not in sys.modules:
            pkg_root = types.ModuleType("NatureLM")
            pkg_root.__path__ = [str(code_p / "NatureLM")]  # type: ignore[attr-defined]
            sys.modules["NatureLM"] = pkg_root
        if "NatureLM.models" not in sys.modules:
            pkg_models = types.ModuleType("NatureLM.models")
            pkg_models.__path__ = [str(code_p / "NatureLM" / "models")]  # type: ignore[attr-defined]
            sys.modules["NatureLM.models"] = pkg_models
        import transformers.modeling_utils as _tmu

        if not hasattr(_tmu, "apply_chunking_to_forward"):
            def _apply_chunking(forward_fn: Any, chunk_size: int, chunk_dim: int, *input_tensors: Any) -> Any:
                if chunk_size > 0:
                    num_chunks = input_tensors[0].shape[chunk_dim] // chunk_size
                    chunks = tuple(t.chunk(num_chunks, dim=chunk_dim) for t in input_tensors)
                    return torch.cat([forward_fn(*c) for c in zip(*chunks)], dim=chunk_dim)
                return forward_fn(*input_tensors)

            _tmu.apply_chunking_to_forward = _apply_chunking  # type: ignore[attr-defined]
        if not hasattr(_tmu, "find_pruneable_heads_and_indices"):
            _tmu.find_pruneable_heads_and_indices = lambda heads, n_heads, head_size, already: (set(), torch.arange(n_heads * head_size))  # type: ignore[attr-defined]
        if not hasattr(_tmu, "prune_linear_layer"):
            _tmu.prune_linear_layer = lambda layer, index, dim=0: layer  # type: ignore[attr-defined]
        from NatureLM.models.beats.BEATs import BEATs, BEATsConfig  # type: ignore[import-not-found]
        from NatureLM.models.Qformer import BertConfig, BertLMHeadModel, BertPreTrainedModel  # type: ignore[import-not-found]

        if not hasattr(BertPreTrainedModel, "all_tied_weights_keys"):
            BertPreTrainedModel.all_tied_weights_keys = {}  # type: ignore[attr-defined]
        if not hasattr(BertPreTrainedModel, "invert_attention_mask"):
            def _invert_attn_mask(self_m: Any, encoder_attention_mask: torch.Tensor) -> torch.Tensor:
                dt = getattr(self_m, "dtype", torch.bfloat16)
                if encoder_attention_mask.dim() == 3:
                    ext = encoder_attention_mask[:, None, :, :]
                elif encoder_attention_mask.dim() == 2:
                    ext = encoder_attention_mask[:, None, None, :]
                else:
                    ext = encoder_attention_mask
                ext = ext.to(dtype=dt)
                return (1.0 - ext) * torch.finfo(dt).min

            BertPreTrainedModel.invert_attention_mask = _invert_attn_mask  # type: ignore[attr-defined]
        if not hasattr(BertPreTrainedModel, "get_extended_attention_mask"):
            def _get_ext_attn_mask(self_m: Any, attention_mask: torch.Tensor, input_shape: Any, device: Any = None, dtype: Any = None) -> torch.Tensor:
                dt = dtype or getattr(self_m, "dtype", torch.bfloat16)
                if attention_mask.dim() == 3:
                    ext = attention_mask[:, None, :, :]
                elif attention_mask.dim() == 2:
                    ext = attention_mask[:, None, None, :]
                else:
                    ext = attention_mask
                ext = ext.to(dtype=dt)
                return (1.0 - ext) * torch.finfo(dt).min

            BertPreTrainedModel.get_extended_attention_mask = _get_ext_attn_mask  # type: ignore[attr-defined]
        if not hasattr(BertPreTrainedModel, "get_head_mask"):
            BertPreTrainedModel.get_head_mask = lambda self_m, head_mask, num_hidden_layers, is_attention_chunked=False: [None] * int(num_hidden_layers)  # type: ignore[attr-defined]

        mdir = Path(model_dir)
        self.device = torch.device(f"cuda:{dev}")
        self.nlm_cfg = json.loads((mdir / "naturelm_config.json").read_text(encoding="utf-8"))
        self.prompt_template = str(
            self.nlm_cfg.get(
                "prompt_template",
                "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
            )
        )
        self.second_per_window = float(self.nlm_cfg.get("second_per_window", 0.333333))
        self.second_stride = float(self.nlm_cfg.get("second_stride", 0.333333))

        self.tokenizer = AutoTokenizer.from_pretrained(mdir / "tokenizer", use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # 1. Materialize 8B Llama directly into Clover `HG4-16R` Tensor-Core Linears (`0` BF16 Linear RAM spike!)
        l_cfg = AutoConfig.from_pretrained(mdir)
        l_cfg.vocab_size = len(self.tokenizer)
        l_cfg._attn_implementation = "sdpa"
        with meta_heavy_layers_only():
            self.llama = AutoModelForCausalLM.from_config(l_cfg, torch_dtype=torch.bfloat16)
        n_rep = inject_hgpack_into_module(
            self.llama,
            mdir / "llama_merged_hg4.hgpack",
            dev=dev,
            target_dtype=torch.bfloat16,
        )
        self.llama.eval()
        self.embed_tokens = self.llama.model.embed_tokens

        # 2. Load Native BF16 `BEATs` + `ln_audio` + `audio_Qformer` + `audio_llama_proj`
        self.beats = BEATs(cfg=BEATsConfig(dict(self.nlm_cfg["beats_cfg"])))
        self.ln_audio = nn.LayerNorm(self.beats.cfg.encoder_embed_dim)

        enc_cfg = BertConfig.from_pretrained("bert-base-uncased")
        enc_cfg.num_hidden_layers = 2
        enc_cfg.encoder_width = self.beats.cfg.encoder_embed_dim
        enc_cfg.add_cross_attention = True
        enc_cfg.cross_attention_freq = 1
        enc_cfg.query_length = int(self.nlm_cfg.get("num_audio_query_token", 1))
        self.audio_Qformer = BertLMHeadModel(config=enc_cfg)
        self.audio_Qformer.bert.embeddings.word_embeddings = None
        self.audio_Qformer.bert.embeddings.position_embeddings = None
        for layer in self.audio_Qformer.bert.encoder.layer:
            layer.output = None
            layer.intermediate = None
        self.audio_Qformer.cls = None
        self.audio_query_tokens = nn.Parameter(torch.zeros(1, enc_cfg.query_length, enc_cfg.hidden_size))
        self.audio_llama_proj = nn.Linear(enc_cfg.hidden_size, l_cfg.hidden_size)

        bridge_sd = torch.load(mdir / "acoustic_bridge_bf16.pt", map_location="cpu", weights_only=True)
        holder = nn.Module()
        holder.beats = self.beats
        holder.ln_audio = self.ln_audio
        holder.audio_Qformer = self.audio_Qformer
        holder.audio_query_tokens = self.audio_query_tokens
        holder.audio_llama_proj = self.audio_llama_proj
        holder.load_state_dict(bridge_sd, strict=False)
        holder.to(device=self.device, dtype=torch.bfloat16).eval()
        self._holder = holder
        print(f"[NatureLM-HG4] Ready on cuda:{dev} ({n_rep} HG4 Tensor-Core Linears + Native BF16 BEATs/Q-Former)", flush=True)

    @torch.inference_mode()
    def _encode_window_16k(self, wav_16k: np.ndarray) -> torch.Tensor:
        # Pad/trim window to [0.5s .. 10.0s] at 16 kHz
        sig = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        if sig.size < 8000:
            sig = np.pad(sig, (0, 8000 - sig.size))
        elif sig.size > 160000:
            sig = sig[:160000]
        pk = float(np.max(np.abs(sig)))
        if pk > 1.5:
            sig = sig / 32768.0
        raw_t = torch.from_numpy(sig).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
        pad_mask = torch.zeros(raw_t.shape, dtype=torch.bool, device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a_emb, _ = self.beats(raw_t, padding_mask=pad_mask)
            a_emb = self.ln_audio(a_emb)
            B, T, C = a_emb.shape
            k_win = max(1, round(1500 * self.second_per_window / 30.0))
            s_win = max(1, round(1500 * self.second_stride / 30.0))
            if T < k_win:
                a_emb = F.pad(a_emb, (0, 0, 0, k_win - T))
                T = k_win
            unfolded = F.unfold(a_emb.transpose(1, 2).unsqueeze(2), kernel_size=(1, k_win), stride=(1, s_win))
            L = unfolded.shape[-1]
            win_emb = unfolded.view(B, C, k_win, L).permute(0, 3, 2, 1).reshape(-1, k_win, C)
            atts = torch.ones(win_emb.shape[:-1], dtype=torch.long, device=self.device)
            q_tok = self.audio_query_tokens.expand(win_emb.shape[0], -1, -1)
            q_out = self.audio_Qformer.bert(
                query_embeds=q_tok,
                encoder_hidden_states=win_emb,
                encoder_attention_mask=atts,
                return_dict=True,
            )
            proj = self.audio_llama_proj(q_out.last_hidden_state).view(B, -1, self.llama.config.hidden_size)
            return proj.contiguous()

    @torch.inference_mode()
    def analyze_animal_audio(
        self,
        pcm: np.ndarray,
        sample_rate: int = 16000,
        query: str = "What species, vocalization type, and behavioral context are in the audio? <AudioHere>",
        max_new_tokens: int = 128,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        sig = np.asarray(pcm, dtype=np.float32).reshape(-1)
        sr = int(sample_rate or 16000)
        if sr != 16000 and sig.size > 16:
            new_len = max(800, int(round(sig.size * 16000.0 / sr)))
            sig = np.interp(
                np.linspace(0.0, 1.0, new_len, endpoint=False),
                np.linspace(0.0, 1.0, sig.size, endpoint=False),
                sig,
            ).astype(np.float32)

        q_clean = query.strip()
        if "<AudioHere>" not in q_clean:
            q_clean = f"<AudioHere> {q_clean}"
        formatted = self.prompt_template.format(q_clean)
        parts = formatted.split("<AudioHere>")

        audio_emb = self._encode_window_16k(sig)[0]  # (N_audio, 4096)
        bos_id = self.tokenizer.bos_token_id
        segs: list[torch.Tensor] = []
        if bos_id is not None:
            segs.append(self.embed_tokens(torch.tensor([[bos_id]], device=self.device))[0])
        for idx, part in enumerate(parts):
            if part:
                ids = self.tokenizer(part, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
                if ids.numel() > 0:
                    segs.append(self.embed_tokens(ids)[0])
            if idx < len(parts) - 1:
                segs.append(audio_emb.to(torch.bfloat16))

        inputs_embeds = torch.cat(segs, dim=0).unsqueeze(0).to(torch.bfloat16)
        attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=self.device)
        eos_ids = [eid for eid in (self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot_id|>")) if isinstance(eid, int) and eid >= 0]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen_ids = self.llama.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                repetition_penalty=1.18,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=eos_ids if eos_ids else self.tokenizer.eos_token_id,
            )
        caption = self.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        for stop_tok in ("<|end_of_text|>", "<|eot_id|>", "\n\n"):
            if stop_tok in caption:
                caption = caption.split(stop_tok, 1)[0].strip()
        return {
            "ok": True,
            "converter_id": "naturelm-audio-hg4-16r",
            "naturelm_interpretation": caption,
            "audio_soft_tokens": int(audio_emb.shape[0]),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/workspace/models/naturelm-audio-hg4")
    ap.add_argument("--merging-alpha", type=float, default=0.75)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    res = build_naturelm_hg4_pack(args.out_dir, merging_alpha=args.merging_alpha)
    print("PACK_RESULT:", json.dumps(res), flush=True)
    if args.smoke_test:
        eng = NatureLMAudioHG4Engine(args.out_dir, dev=0)
        # Synthesize a realistic 2s frequency-modulated songbird chirp (2.4 kHz -> 3.8 kHz sweeps) for smoke test
        sr = 16000
        t = np.linspace(0.0, 2.0, sr * 2, dtype=np.float32)
        chirp = np.zeros_like(t)
        for bout_t in (0.15, 0.55, 0.95, 1.35):
            mask = (t >= bout_t) & (t <= bout_t + 0.22)
            tau = (t[mask] - bout_t) / 0.22
            phase = 2.0 * np.pi * (2200.0 * (t[mask] - bout_t) + 900.0 * tau * tau)
            chirp[mask] = 0.55 * np.sin(phase) * np.hanning(mask.sum())
        out_q1 = eng.analyze_animal_audio(chirp, 16000, "Caption the bioacoustic audio: <AudioHere>")
        out_q2 = eng.analyze_animal_audio(chirp, 16000, "What type of animal vocalization and call type is in this recording? <AudioHere>")
        print("SMOKE_Q1:", json.dumps(out_q1), flush=True)
        print("SMOKE_Q2:", json.dumps(out_q2), flush=True)
