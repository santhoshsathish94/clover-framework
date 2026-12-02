#!/usr/bin/env python3
"""
HG — Model-Independent Native C11 + CUDA/ROCm Inference Engine (`hg`).

Zero PyTorch, zero vLLM, zero llama.cpp, zero hardcoded model names:
  - Runs ANY Hugging Face repo or pre-packed `.hg` / `.hg4` checkpoint on CPU SIMD (`AVX-512/AVX2/NEON`)
    OR 100%-GPU-resident `NVIDIA CUDA` / `AMD ROCm` with CUDA Graph replay & slot-isolated multi-user clubbing.

Usage:
  python hg.py serve Qwen/Qwen3-8B --port 8000
  python hg.py port  meta-llama/Llama-3.2-3B-Instruct --out ./llama3b-hg
  from hg import HG, HGEngine, load_hg_model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_GW_DIR = _THIS_DIR / "hg4-fusion-gateway"
for _p in (str(_THIS_DIR), str(_GW_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import backends as B  # noqa: E402
import clover_hg_serve as _serve  # noqa: E402
import convert_to_hg as _porter  # noqa: E402
import fusion_router as FR  # noqa: E402
import gateway as G  # noqa: E402
import hg_universal_backend as _hub  # noqa: E402

ENGINE_NAME = "HG"
HGEngine = _hub.UniversalHGEngine


def load_hg_model(
    model_spec: str,
    *,
    cache_dir: str | Path = "./hg-cache",
    bits: int = 4,
    max_seq: int = 16384,
    hf_token: str | None = None,
) -> B.StatefulBackend:
    """Load any local `.hg`/`.hg4` folder or Hugging Face model ID into the model-independent `HG` engine."""
    cache_p = Path(cache_dir).resolve()
    hg_dir, _ = _hub.ensure_any_model_hg(
        model_spec, cache_p, bits=bits, verify=False, hf_token=hf_token
    )
    be = _hub.make_universal_hg_backend(model_spec, hg_dir, lib_dir=cache_p / "bin", max_seq=max_seq)
    be.kind = "hg"
    return be


class HG:
    """High-level model-independent Python handle for `HG` single-user & multi-user clubbed generation."""

    def __init__(self, model_spec: str, *, cache_dir: str | Path = "./hg-cache", bits: int = 4, max_seq: int = 16384):
        self.model_id = model_spec
        self.backend = load_hg_model(model_spec, cache_dir=cache_dir, bits=bits, max_seq=max_seq)
        self.router = FR.FusionRouter({model_spec: self.backend})

    @property
    def gpu_resident(self) -> bool:
        return bool(getattr(self.backend.engine, "gpu_resident", False))

    def generate(self, prompt: str, *, max_tokens: int = 128) -> str:
        c = self.router.complete({
            "model": self.model_id,
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
            "messages": [{"role": "user", "content": prompt}],
        })
        return c.content

    def generate_clubbed(self, prompts: list[str], *, max_tokens: int = 128) -> list[str]:
        """Club `N` independent user prompts into one wall-isolated shared-weight `HG` batch."""
        reqs = [
            {
                "model": self.model_id,
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "messages": [{"role": "user", "content": p}],
            }
            for p in prompts
        ]
        outs = self.router.complete_multi_slot(reqs)
        if outs is not None:
            return [c.content for c in outs]
        return [self.router.complete(r).content for r in reqs]


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "port":
        ap = argparse.ArgumentParser(prog="hg port", description="Convert any safetensors checkpoint to HG format.")
        ap.add_argument("src", help="Local checkpoint directory or Hugging Face repo ID")
        ap.add_argument("--out", required=True, type=Path, help="Output HG directory")
        ap.add_argument("--bits", type=int, default=4, choices=[2, 4])
        args = ap.parse_args(raw[1:])
        hg_dir, meta = _hub.ensure_any_model_hg(args.src, args.out, bits=args.bits, verify=True)
        print(json.dumps({"engine": ENGINE_NAME, "hg_dir": str(hg_dir), **meta}, indent=2))
        return 0

    if raw and raw[0] == "serve":
        raw = raw[1:]
        if raw and not raw[0].startswith("-"):
            raw = ["--model", raw[0]] + raw[1:]
    sys.argv = ["hg"] + raw
    return int(_serve.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
