#!/usr/bin/env python3
"""
Task 1 (Phase 2): Live Activation Probing — VibeThinker-3B vs Qwen2.5-Coder-3B
Uses isolated CPU torch (32 threads) single-pass prefill to compare actual
hidden-state geometry, L01 SwiGLU filtering, domain separability, and
<think> -> </think> mode transitions.
"""

from __future__ import annotations

import json
import math
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPTS = {
    "math": [
        "Compute the remainder when 7^5 is divided by 11.",
        "Solve for integer x > 0: x^2 + 3x - 28 = 0.",
        "How many positive divisors does 360 have?",
        "Compute (17 * 23) mod 19 step by step.",
        "If a + b = 10 and ab = 21, find a^3 + b^3.",
        "Find the greatest common divisor of 252 and 198.",
    ],
    "code": [
        "def binary_search(a, x):\n    lo, hi = 0, len(a) - 1\n    while lo <= hi:",
        "int popcount64(uint64_t x) {\n    int c = 0;\n    while (x) { x &= x - 1; c++; }",
        "def merge_sorted(a, b):\n    i = j = 0\n    out = []",
        "for (int i = 0; i < n; i++) {\n    if (arr[i] > best) best = arr[i];\n}",
        "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
        "def is_prime(n):\n    if n < 2: return False\n    for d in range(2, int(n**0.5)+1):",
    ],
    "prose": [
        "The morning market smelled of fresh cardamom, toasted sesame, and warm bread.",
        "After the heavy monsoon rain stopped, children ran outside to sail paper boats.",
        "Please pack two linen shirts, a light jacket, and comfortable walking shoes.",
        "The wooden fishing boat drifted quietly past the old lighthouse at dusk.",
        "To make simple tomato soup, simmer chopped tomatoes, garlic, and basil gently.",
        "My grandmother always kept a brass lamp near the front doorway every evening.",
    ],
}

THINK_PROMPTS = [
    ("open_think", "<|im_start|>user\nCompute (17 * 23) mod 19.<|im_end|>\n<|im_start|>assistant\n<think>\n"),
    ("mid_think", "<|im_start|>user\nCompute (17 * 23) mod 19.<|im_end|>\n<|im_start|>assistant\n<think>\n17 mod 19 is 17, and 23 mod 19 is 4. Wait, 17 * 4 = 68. Now divide 68 by 19: 19 * 3 = 57, remainder 11.\n"),
    ("close_think", "<|im_start|>user\nCompute (17 * 23) mod 19.<|im_end|>\n<|im_start|>assistant\n<think>\n17 * 4 = 68 = 3*19 + 11. Verified.\n</think>\n"),
    ("post_think_ans", "<|im_start|>user\nCompute (17 * 23) mod 19.<|im_end|>\n<|im_start|>assistant\n<think>\n17 * 4 = 68 = 3*19 + 11. Verified.\n</think>\n\nThe remainder is "),
]


def effective_rank(X: np.ndarray) -> float:
    """Effective rank of [N, D] matrix (mean-centered)."""
    if X.shape[0] < 2:
        return 1.0
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    e = s * s
    tot = float(e.sum())
    if tot <= 1e-30:
        return 0.0
    p = e / tot
    nz = p > 0
    return math.exp(-float(np.sum(p[nz] * np.log(p[nz]))))


def mean_pairwise_cos(X: np.ndarray) -> float:
    n = X.shape[0]
    if n < 2:
        return 1.0
    Xu = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-30)
    G = Xu @ Xu.T
    iu = np.triu_indices(n, k=1)
    return float(np.mean(G[iu]))


def domain_sep(vecs_by_dom: dict) -> float:
    """Within-domain mean cosine minus between-domain mean cosine."""
    doms = list(vecs_by_dom.keys())
    within, between = [], []
    normed = {}
    for d in doms:
        M = np.stack(vecs_by_dom[d], axis=0)
        normed[d] = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-30)
    for i, d1 in enumerate(doms):
        M1 = normed[d1]
        G = M1 @ M1.T
        iu = np.triu_indices(M1.shape[0], k=1)
        within.extend(G[iu].tolist())
        for d2 in doms[i + 1 :]:
            M2 = normed[d2]
            between.extend((M1 @ M2.T).ravel().tolist())
    return float(np.mean(within) - np.mean(between))


def probe_model(tag: str, model_dir: str, is_vt: bool):
    t0 = time.time()
    print(f"\n=== PROBING {tag} ({model_dir}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    n_layers = model.config.num_hidden_layers

    # Hook L00, L01, L18 MLP post-SiLU gate activations (before down_proj)
    hook_layers = [0, 1, 18, 22]
    mlp_buf = {}
    handles = []
    for li in hook_layers:
        def make_hook(idx):
            def fn(mod, inp, out):
                # SiLU(gate_proj(x)) * up_proj(x) -> grab input to down_proj!
                mlp_buf[idx] = inp[0].detach().float().cpu().numpy()
            return fn
        handles.append(model.model.layers[li].mlp.down_proj.register_forward_hook(make_hook(li)))

    watch_layers = [0, 1, 6, 12, 18, 22, 28, 33, 35]
    # Collect last-token residual vector per prompt & per layer, plus token-level stats
    last_vecs = {li: {d: [] for d in PROMPTS} for li in watch_layers}
    norm_means = {d: np.zeros(n_layers + 1) for d in PROMPTS}
    cnt_dom = {d: 0 for d in PROMPTS}
    tok_aniso = {li: [] for li in watch_layers}
    tok_erank = {li: [] for li in watch_layers}
    mlp_act = {li: {d: [] for d in PROMPTS} for li in hook_layers}
    prompt_nll = {d: [] for d in PROMPTS}

    with torch.no_grad():
        for dom, plist in PROMPTS.items():
            for text in plist:
                ids = tok(text, return_tensors="pt").input_ids
                out = model(ids, output_hidden_states=True)
                hs = out.hidden_states  # tuple of n_layers+1 tensors [1, T, D]
                logits = out.logits.float()
                if ids.shape[1] > 1:
                    logp = torch.log_softmax(logits[0, :-1], dim=-1)
                    nll = -logp[torch.arange(ids.shape[1] - 1), ids[0, 1:]].mean().item()
                    prompt_nll[dom].append(nll)
                for li in range(n_layers + 1):
                    h = hs[li][0].float().numpy()
                    norm_means[dom][li] += float(np.mean(np.linalg.norm(h, axis=1)))
                    if li in watch_layers:
                        last_vecs[li][dom].append(h[-1])
                        if h.shape[0] >= 4:
                            tok_aniso[li].append(mean_pairwise_cos(h))
                            tok_erank[li].append(effective_rank(h))
                for li in hook_layers:
                    # down_proj input [1, T, 11008] -> mean abs per neuron across prompt tokens
                    a = np.mean(np.abs(mlp_buf[li][0]), axis=0)
                    mlp_act[li][dom].append(a)
                cnt_dom[dom] += 1

    for h in handles:
        h.remove()

    # Summarize
    print(f"  Avg NLL (lower = better fit): math={np.mean(prompt_nll['math']):.3f}  code={np.mean(prompt_nll['code']):.3f}  prose={np.mean(prompt_nll['prose']):.3f}")
    print("  Layer | norm(M/C/P)         | tok_cos | tok_erank | dom_sep(cos) | L01/18/22 mlp_sparsity_ratio")
    layer_summary = {}
    for li in watch_layers:
        nm = norm_means["math"][li] / cnt_dom["math"]
        nc = norm_means["code"][li] / cnt_dom["code"]
        np_ = norm_means["prose"][li] / cnt_dom["prose"]
        tc = float(np.mean(tok_aniso[li]))
        te = float(np.mean(tok_erank[li]))
        ds = domain_sep(last_vecs[li])
        layer_summary[str(li)] = {"norm_m": nm, "norm_c": nc, "norm_p": np_, "tok_cos": tc, "tok_erank": te, "dom_sep": ds}
        print(f"    L{li:02d} | {nm:5.1f}/{nc:5.1f}/{np_:5.1f} |  {tc:.3f}  |   {te:5.2f}   |    {ds:+.3f}")

    # MLP neuron energy concentration (top 1% share + math-vs-prose selectivity)
    mlp_summary = {}
    print("  === MLP DOWN_PROJ INPUT SELECTIVITY (top-1% neuron energy share, math/prose ratio) ===")
    for li in hook_layers:
        am = np.mean(np.stack(mlp_act[li]["math"]), axis=0)
        ac = np.mean(np.stack(mlp_act[li]["code"]), axis=0)
        ap = np.mean(np.stack(mlp_act[li]["prose"]), axis=0)
        # energy concentration
        k = max(1, int(0.01 * am.size))
        def top_share(v):
            e = v * v
            idx = np.argsort(e)[::-1][:k]
            return float(e[idx].sum() / (e.sum() + 1e-30))
        # cosine between mean math and mean prose MLP profiles
        mp_cos = float(np.dot(am, ap) / (np.linalg.norm(am) * np.linalg.norm(ap) + 1e-30))
        mc_cos = float(np.dot(am, ac) / (np.linalg.norm(am) * np.linalg.norm(ac) + 1e-30))
        # mean |act| ratio
        mlp_summary[str(li)] = {
            "mean_abs_m": float(am.mean()), "mean_abs_c": float(ac.mean()), "mean_abs_p": float(ap.mean()),
            "top1pct_m": top_share(am), "top1pct_c": top_share(ac), "top1pct_p": top_share(ap),
            "cos_math_prose": mp_cos, "cos_math_code": mc_cos,
        }
        print(f"    L{li:02d} | |act| m/c/p={am.mean():.3f}/{ac.mean():.3f}/{ap.mean():.3f} | top1% m/c/p={top_share(am):.3f}/{top_share(ac):.3f}/{top_share(ap):.3f} | cos(m,p)={mp_cos:.3f} cos(m,c)={mc_cos:.3f}")

    # <think> -> </think> transition probes
    think_out = {}
    if is_vt:
        print("  === <think> -> </think> TRANSITION PROBES (VibeThinker-3B) ===", flush=True)
        h_last = {}
        with torch.no_grad():
            for name, text in THINK_PROMPTS:
                ids = tok(text, return_tensors="pt").input_ids
                out = model(ids, output_hidden_states=True)
                logits = out.logits[0, -1].float()
                probs = torch.softmax(logits, dim=-1)
                topp, topi = torch.topk(probs, 8)
                top_toks = [(tok.decode([int(i)]), round(float(p), 3)) for p, i in zip(topp, topi)]
                hv = out.hidden_states[-1][0, -1].float().numpy()
                h_last[name] = hv
                think_out[name] = {"norm_final": float(np.linalg.norm(hv)), "top8_next": top_toks}
                print(f"    {name:16s}: ||h_final||={np.linalg.norm(hv):.1f}  top8={top_toks}")
        # Pairwise cosines across the 4 states
        keys = [k for k, _ in THINK_PROMPTS]
        print("    cosines:")
        cos_mat = {}
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                k1, k2 = keys[i], keys[j]
                c = float(np.dot(h_last[k1], h_last[k2]) / (np.linalg.norm(h_last[k1]) * np.linalg.norm(h_last[k2]) + 1e-30))
                cos_mat[f"{k1}__vs__{k2}"] = c
                print(f"      {k1} vs {k2}: {c:+.3f}")
        think_out["cosines"] = cos_mat

    elapsed = time.time() - t0
    print(f"  DONE {tag} in {elapsed:.1f}s", flush=True)
    return {
        "tag": tag,
        "nll": {d: float(np.mean(v)) for d, v in prompt_nll.items()},
        "layers": layer_summary,
        "mlp": mlp_summary,
        "think": think_out,
        "elapsed_s": elapsed,
    }


def main():
    torch.set_num_threads(32)
    res_base = probe_model("Qwen2.5-Coder-3B", "/root/vibethinker-lab/base3b", is_vt=False)
    res_vt = probe_model("VibeThinker-3B", "/root/vibethinker-lab/vt3b", is_vt=True)
    with open("/root/vibethinker-lab/probe_vt3b.json", "w", encoding="utf-8") as f:
        json.dump({"base": res_base, "vt": res_vt}, f, indent=2)
    print("\nPROBE_DONE -> /root/vibethinker-lab/probe_vt3b.json")


if __name__ == "__main__":
    main()
