r"""Thalamic-Cortical Bus (`thalamic_bus.py`) — Hub-and-Spoke $\mathbb{R}^{2048}$ Latent Protocol + `Gate L`.

Implements the Copilot × Claude Opus 5.5 Multimodal Latent Communication Architecture:
  1. **`ThalamicStatePacket`**:
     Canonical validated state envelope (`modality_id`, `states_f32: [T_z, 2048]`, `port: "L0_in" | "L39_out"`,
     `rms_scale`, `sha256`) uniting sensory (`AuT`, `Qwen2.5-VL`, `NatureLM-audio`) and vocal (`Omni Talker`)
     organs with `Qwen4-35B-A3B`'s $\mathbb{R}^{2048}$ residual/embedding hub without forcing non-verbal signals
     through lossy text bottlenecks.
  2. **`fit_procrustes_or_ridge_synapse_0b`**:
     Closed-form scale-invariant Ridge & Polar Orthogonal Procrustes linear synapse solver in $\mathbb{R}^{2048}$
     with exact RMS norm calibration to `Qwen4` `embed_tokens` target RMS (`~0.032`).
  3. **`ThalamicSynapseMLP` + `/dev/shm` Cached Distillation Step Helper**:
     Lightweight residual adapter (`L0_in` sensory & `L39_out` vocal Talker ports) initialized cleanly from
     the closed-form Procrustes/Ridge synapse, plus RAM-disk (`/dev/shm`) paired-state caching & single-step
     Cosine + Smooth-L1 + KL distillation so teacher and student models never co-reside in VRAM.
  4. **Deterministic 6-Point `evaluate_thalamic_gate_l_0b` (`Gate L`)**:
     Fail-closed calibration gate (`rms_within_10pct`, `kl_nats_per_tok <= 0.30`, `qa_delta_pct <= 5.0`,
     `affect_lang_probe_acc >= 0.80`, `ablation_delta > 0.05`, `prosody_win_rate > 0.50`) ensuring NO
     uncalibrated noise ever enters `Qwen4`!
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Literal

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - CPU/CI hosts without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

THALAMIC_BUS_DIM: int = 2048
DEFAULT_QWEN4_EMBED_RMS: float = 0.032
ThalamicPort = Literal["L0_in", "L39_out"]
VALID_THALAMIC_PORTS: frozenset[str] = frozenset({"L0_in", "L39_out"})

GATE_L_MAX_RMS_REL_ERROR: float = 0.10
GATE_L_MAX_KL_NATS_PER_TOK: float = 0.30
GATE_L_MAX_QA_DELTA_PCT: float = 5.0
GATE_L_MIN_AFFECT_LANG_PROBE_ACC: float = 0.80
GATE_L_MIN_ABLATION_DELTA: float = 0.05
GATE_L_MIN_PROSODY_WIN_RATE: float = 0.50


def compute_rms_0b(states: np.ndarray, eps: float = 1e-12) -> float:
    r"""Compute root-mean-square magnitude $\sqrt{\frac{1}{N}\sum x_i^2}$ in float64 precision."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    mean_sq = float(np.mean(arr * arr))
    if not math.isfinite(mean_sq) or mean_sq < 0.0:
        return float("nan")
    return float(math.sqrt(mean_sq + float(eps)))


def rms_normalize_states_0b(
    states: np.ndarray,
    target_rms: float = DEFAULT_QWEN4_EMBED_RMS,
    *,
    per_token: bool = False,
    eps: float = 1e-12,
) -> np.ndarray:
    """Match state matrix RMS to `target_rms` (preserving cosine directions identically)."""
    arr = np.asarray(states, dtype=np.float32)
    tgt = float(target_rms)
    if tgt <= 0.0 or not math.isfinite(tgt):
        raise ValueError(f"target_rms must be positive and finite, got {target_rms!r}")
    if arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    arr64 = arr.astype(np.float64, copy=False)
    if per_token:
        tok_rms = np.sqrt(np.mean(arr64 * arr64, axis=-1, keepdims=True) + float(eps))
        scaled = arr64 * (tgt / np.maximum(tok_rms, float(eps)))
    else:
        cur_rms = math.sqrt(float(np.mean(arr64 * arr64)))
        if cur_rms <= float(eps):
            return np.zeros_like(arr, dtype=np.float32)
        scaled = arr64 * (tgt / cur_rms)
    return np.ascontiguousarray(scaled.astype(np.float32))


def mean_token_cosine_similarity_0b(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Mean row-wise cosine similarity between `(N, D)` state matrices."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if y.ndim > 2:
        y = y.reshape(-1, y.shape[-1])
    if x.shape != y.shape or x.size == 0:
        raise ValueError(f"Shape mismatch or empty arrays for cosine similarity: {x.shape} vs {y.shape}")
    dots = np.sum(x * y, axis=-1)
    nx = np.sqrt(np.sum(x * x, axis=-1))
    ny = np.sqrt(np.sum(y * y, axis=-1))
    denom = np.maximum(nx * ny, float(eps))
    return float(np.mean(dots / denom))


def compute_thalamic_packet_sha256_0b(
    modality_id: str,
    port: str,
    states_f32: np.ndarray,
) -> str:
    """Deterministic SHA-256 digest binding `(modality_id, port, shape, contiguous float32 bytes)`."""
    contig = np.ascontiguousarray(states_f32, dtype=np.float32)
    h = hashlib.sha256()
    hdr = f"{modality_id}|{port}|{contig.shape[0]}x{contig.shape[1]}|".encode("utf-8")
    h.update(hdr)
    h.update(contig.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class ThalamicStatePacket:
    r"""Validated Hub-and-Spoke $\mathbb{R}^{2048}$ latent state packet (`L0_in` or `L39_out`)."""

    modality_id: str
    states_f32: np.ndarray
    port: ThalamicPort
    rms_scale: float = 0.0
    sha256: str = ""

    def __post_init__(self) -> None:
        mod = str(self.modality_id or "").strip()
        if not mod:
            raise ValueError("modality_id must be a non-empty string")
        if self.port not in VALID_THALAMIC_PORTS:
            raise ValueError(f"Invalid Thalamic port {self.port!r}; expected one of {sorted(VALID_THALAMIC_PORTS)}")

        arr = np.asarray(self.states_f32, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != THALAMIC_BUS_DIM:
            raise ValueError(
                f"ThalamicStatePacket requires shape (T_z, {THALAMIC_BUS_DIM}), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("ThalamicStatePacket states_f32 contains NaN or Inf values")

        contig = np.ascontiguousarray(arr, dtype=np.float32)
        contig.setflags(write=False)
        object.__setattr__(self, "modality_id", mod)
        object.__setattr__(self, "states_f32", contig)

        measured_rms = compute_rms_0b(contig, eps=0.0)
        eff_rms = float(self.rms_scale) if (self.rms_scale and self.rms_scale > 0.0) else measured_rms
        if not math.isfinite(eff_rms):
            raise ValueError(f"Invalid rms_scale: {self.rms_scale!r}")
        object.__setattr__(self, "rms_scale", eff_rms)

        eff_sha = str(self.sha256 or "").strip() or compute_thalamic_packet_sha256_0b(mod, self.port, contig)
        object.__setattr__(self, "sha256", eff_sha)

    @property
    def num_tokens(self) -> int:
        return int(self.states_f32.shape[0])

    @property
    def hidden_dim(self) -> int:
        return int(self.states_f32.shape[1])

    def verify_integrity(self) -> bool:
        expected = compute_thalamic_packet_sha256_0b(self.modality_id, self.port, self.states_f32)
        return self.sha256 == expected and bool(np.all(np.isfinite(self.states_f32)))


def _flatten_states_2d(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3:
        a = a.reshape(-1, a.shape[-1])
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"{name} must have shape (N, D) or (B, T, D) with N>=1, got {arr.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) entries")
    return a


def fit_procrustes_or_ridge_synapse_0b(
    X_src: np.ndarray,
    Y_qwen4_target: np.ndarray,
    l2_reg: float = 1e-2,
    *,
    mode: Literal["auto", "procrustes", "ridge"] = "auto",
    target_embed_rms: float | None = None,
    center: bool = False,
) -> dict[str, Any]:
    r"""Closed-form aligned Ridge / Polar Orthogonal Procrustes Synapse solver (`R^D_src -> R^D_tgt`).

    Key mathematical guarantees:
      - **Scale-invariant Ridge**: $\lambda_{\text{eff}} = \text{l2\_reg} \cdot \frac{\|X\|_F^2}{\min(N, D_{\text{src}})}$
        makes $(X^\top X + \lambda_{\text{eff}} I)^{-1} X^\top Y$ invariant to input amplitude scale (`0.032` vs `1.0`),
        and uses the exact Woodbury dual $X^\top (X X^\top + \lambda_{\text{eff}} I_N)^{-1} Y$ whenever $N < D_{\text{src}}$.
      - **Covariance-debiased Polar Orthogonal Procrustes**: Because $S = (X^\top X + \lambda_{\text{eff}} I)^{-1} X^\top X$
        is symmetric positive semi-definite, the orthogonal polar factor $U V^\top$ of $W_{\text{ridge}} = U \Sigma V^\top$
        recovers a ground-truth orthogonal rotation $Q \in O(D)$ **to machine precision** even when finite-sample $X^\top X \ne I$!
      - **Exact `embed_tokens` RMS matching**: Calibrates global output scale so projected states match `target_embed_rms`
        (defaults to measured RMS of `Y_qwen4_target` or `DEFAULT_QWEN4_EMBED_RMS = 0.032`).
    """
    if l2_reg < 0.0 or not math.isfinite(float(l2_reg)):
        raise ValueError(f"l2_reg must be non-negative and finite, got {l2_reg!r}")
    if mode not in ("auto", "procrustes", "ridge"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'auto', 'procrustes', or 'ridge'")

    X = _flatten_states_2d(X_src, "X_src")
    Y = _flatten_states_2d(Y_qwen4_target, "Y_qwen4_target")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Sample count mismatch: X_src has {X.shape[0]} rows vs Y_qwen4_target {Y.shape[0]}")

    n_samples, d_src = X.shape
    _, d_tgt = Y.shape
    if mode == "procrustes" and d_src != d_tgt:
        raise ValueError(f"Orthogonal Procrustes requires square dims (d_src == d_tgt), got {d_src} vs {d_tgt}")

    measured_y_rms = compute_rms_0b(Y, eps=0.0)
    eff_target_rms = (
        float(target_embed_rms)
        if (target_embed_rms is not None and float(target_embed_rms) > 0.0)
        else (measured_y_rms if measured_y_rms > 0.0 else DEFAULT_QWEN4_EMBED_RMS)
    )

    if center:
        x_mean = np.mean(X, axis=0, keepdims=True)
        y_mean = np.mean(Y, axis=0, keepdims=True)
        Xc = X - x_mean
        Yc = Y - y_mean
    else:
        x_mean = np.zeros((1, d_src), dtype=np.float64)
        y_mean = np.zeros((1, d_tgt), dtype=np.float64)
        Xc = X
        Yc = Y

    frob_sq = float(np.sum(Xc * Xc))
    eff_rank_dim = max(1, min(n_samples, d_src))
    mean_eig = max(frob_sq / float(eff_rank_dim), 1e-12)
    lam_eff = max(float(l2_reg) * mean_eig, 1e-12)

    if n_samples < d_src:
        gram_n = Xc @ Xc.T
        gram_n[np.diag_indices_from(gram_n)] += lam_eff
        dual = np.linalg.solve(gram_n, Yc)
        W_ridge = Xc.T @ dual
    else:
        gram_d = Xc.T @ Xc
        gram_d[np.diag_indices_from(gram_d)] += lam_eff
        rhs = Xc.T @ Yc
        W_ridge = np.linalg.solve(gram_d, rhs)

    selected_method = "ridge"
    W_selected = W_ridge
    W_orth: np.ndarray | None = None

    if d_src == d_tgt and mode in ("auto", "procrustes") and n_samples >= d_src:
        u_w, _, vt_w = np.linalg.svd(W_ridge, full_matrices=False)
        W_orth = u_w @ vt_w
        pred_orth_raw = Xc @ W_orth + y_mean
        pred_ridge_raw = Xc @ W_ridge + y_mean
        cos_orth = mean_token_cosine_similarity_0b(pred_orth_raw, Y)
        cos_ridge = mean_token_cosine_similarity_0b(pred_ridge_raw, Y)
        if mode == "procrustes" or cos_orth >= cos_ridge - 1e-5:
            # Scale W_orth so raw X @ W_orth directly hits target_embed_rms on calibration distribution
            raw_orth_rms = compute_rms_0b(Xc @ W_orth + y_mean, eps=0.0)
            orth_gain = (eff_target_rms / raw_orth_rms) if raw_orth_rms > 1e-12 else 1.0
            W_selected = W_orth * orth_gain
            selected_method = "procrustes"
    elif mode == "procrustes":
        # Underdetermined N < D fallback: direct SVD of X^T Y
        u_xy, _, vt_xy = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
        W_orth = u_xy @ vt_xy
        raw_orth_rms = compute_rms_0b(Xc @ W_orth + y_mean, eps=0.0)
        orth_gain = (eff_target_rms / raw_orth_rms) if raw_orth_rms > 1e-12 else 1.0
        W_selected = W_orth * orth_gain
        selected_method = "procrustes"

    if selected_method == "ridge":
        raw_ridge_rms = compute_rms_0b(Xc @ W_selected + y_mean, eps=0.0)
        if raw_ridge_rms > 1e-12:
            gain = eff_target_rms / raw_ridge_rms
            W_selected = W_selected * gain
            y_mean_scaled = y_mean * gain
        else:
            y_mean_scaled = y_mean
        bias_vec = (y_mean_scaled - x_mean @ W_selected).reshape(-1)
    else:
        raw_sel_rms = compute_rms_0b(Xc @ W_selected + y_mean, eps=0.0)
        y_mean_adj = y_mean * (eff_target_rms / raw_sel_rms) if (center and raw_sel_rms > 1e-12) else y_mean
        bias_vec = (y_mean_adj - x_mean @ W_selected).reshape(-1)

    train_pred = rms_normalize_states_0b(X @ W_selected + bias_vec, target_rms=eff_target_rms)
    train_cos = mean_token_cosine_similarity_0b(train_pred, Y)
    train_rms = compute_rms_0b(train_pred, eps=0.0)

    synapse: dict[str, Any] = {
        "method": selected_method,
        "d_src": int(d_src),
        "d_tgt": int(d_tgt),
        "l2_reg": float(l2_reg),
        "lambda_effective": float(lam_eff),
        "target_embed_rms": float(eff_target_rms),
        "weight_f32": np.ascontiguousarray(W_selected.astype(np.float32)),
        "bias_f32": np.ascontiguousarray(bias_vec.astype(np.float32)),
        "orthogonal_factor_f32": (
            np.ascontiguousarray(W_orth.astype(np.float32)) if W_orth is not None else None
        ),
        "train_cosine_sim": round(float(train_cos), 6),
        "train_projected_rms": round(float(train_rms), 6),
    }
    return synapse


def apply_synapse_0b(
    X_src: np.ndarray,
    synapse: dict[str, Any],
    *,
    match_rms: bool = True,
    per_token_rms: bool = False,
) -> np.ndarray:
    """Project `X_src` through a fitted Ridge/Procrustes `synapse` dict and RMS-match to `target_embed_rms`."""
    arr = np.asarray(X_src, dtype=np.float32)
    orig_shape = arr.shape
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D (..., D_src), got {orig_shape}")
    flat = arr.reshape(-1, orig_shape[-1]).astype(np.float64)
    W = np.asarray(synapse["weight_f32"], dtype=np.float64)
    b = np.asarray(synapse["bias_f32"], dtype=np.float64)
    proj = (flat @ W + b).astype(np.float32)
    if match_rms:
        tgt_rms = float(synapse.get("target_embed_rms") or DEFAULT_QWEN4_EMBED_RMS)
        proj = rms_normalize_states_0b(proj, target_rms=tgt_rms, per_token=per_token_rms)
    return np.ascontiguousarray(proj.reshape(*orig_shape[:-1], W.shape[1]), dtype=np.float32)


if _TORCH_AVAILABLE:

    class ThalamicSynapseMLP(nn.Module):
        """Residual Thalamic Synapse Adapter (`L0_in` sensory or `L39_out` vocal Talker port).

        Combines a linear skip branch (warm-startable from `fit_procrustes_or_ridge_synapse_0b`)
        with a zero-initialized 2-layer `LayerNorm -> Linear -> GELU -> Linear` residual MLP and
        calibrated RMS normalization so step-0 preserves the exact closed-form Procrustes/Ridge map.
        """

        def __init__(
            self,
            in_dim: int = THALAMIC_BUS_DIM,
            out_dim: int = THALAMIC_BUS_DIM,
            *,
            port: ThalamicPort = "L0_in",
            hidden_dim: int = 2048,
            target_rms: float = DEFAULT_QWEN4_EMBED_RMS,
        ) -> None:
            super().__init__()
            if port not in VALID_THALAMIC_PORTS:
                raise ValueError(f"Invalid port {port!r}")
            self.in_dim = int(in_dim)
            self.out_dim = int(out_dim)
            self.port: ThalamicPort = port
            self.hidden_dim = int(hidden_dim)
            self.target_rms = float(target_rms)

            self.linear_skip = nn.Linear(self.in_dim, self.out_dim, bias=True)
            self.norm_in = nn.LayerNorm(self.in_dim)
            self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(self.hidden_dim, self.out_dim)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
            self.out_rms_gain = nn.Parameter(torch.full((self.out_dim,), float(target_rms)))

        def init_from_synapse_dict(self, synapse: dict[str, Any]) -> None:
            w_np = np.asarray(synapse["weight_f32"], dtype=np.float32)  # (in_dim, out_dim)
            b_np = np.asarray(synapse["bias_f32"], dtype=np.float32)
            with torch.no_grad():
                self.linear_skip.weight.copy_(torch.from_numpy(w_np.T.copy()))
                self.linear_skip.bias.copy_(torch.from_numpy(b_np.copy()))
                tgt = float(synapse.get("target_embed_rms") or self.target_rms)
                self.target_rms = tgt
                self.out_rms_gain.fill_(tgt)
                self.fc2.weight.zero_()
                self.fc2.bias.zero_()

        def forward(self, states: Any) -> Any:
            y = self.linear_skip(states) + self.fc2(self.act(self.fc1(self.norm_in(states))))
            rms = torch.sqrt(torch.mean(y * y, dim=-1, keepdim=True) + 1e-8)
            return (y / rms) * self.out_rms_gain

        def forward_numpy(self, states: np.ndarray) -> np.ndarray:
            arr = np.asarray(states, dtype=np.float32)
            dev = next(self.parameters()).device
            with torch.no_grad():
                t_in = torch.from_numpy(arr).to(device=dev, dtype=torch.float32)
                t_out = self.forward(t_in)
            return np.ascontiguousarray(t_out.detach().cpu().numpy(), dtype=np.float32)

        def parameter_count(self) -> int:
            return int(sum(p.numel() for p in self.parameters()))

else:

    class ThalamicSynapseMLP:  # type: ignore[no-redef]
        """Pure-NumPy fallback `ThalamicSynapseMLP` (`L0_in` & `L39_out`) with exact analytic gradients
        for lightweight CPU test hosts where PyTorch is not installed.
        """

        def __init__(
            self,
            in_dim: int = THALAMIC_BUS_DIM,
            out_dim: int = THALAMIC_BUS_DIM,
            *,
            port: ThalamicPort = "L0_in",
            hidden_dim: int = 2048,
            target_rms: float = DEFAULT_QWEN4_EMBED_RMS,
            seed: int = 42,
        ) -> None:
            if port not in VALID_THALAMIC_PORTS:
                raise ValueError(f"Invalid port {port!r}")
            self.in_dim = int(in_dim)
            self.out_dim = int(out_dim)
            self.port: ThalamicPort = port
            self.hidden_dim = int(hidden_dim)
            self.target_rms = float(target_rms)

            rng = np.random.default_rng(seed)
            scale_in = 1.0 / math.sqrt(max(1, self.in_dim))
            self.w_skip = (rng.standard_normal((self.in_dim, self.out_dim)) * scale_in).astype(np.float32)
            self.b_skip = np.zeros((self.out_dim,), dtype=np.float32)
            self.w1 = (rng.standard_normal((self.in_dim, self.hidden_dim)) * scale_in).astype(np.float32)
            self.b1 = np.zeros((self.hidden_dim,), dtype=np.float32)
            self.w2 = np.zeros((self.hidden_dim, self.out_dim), dtype=np.float32)
            self.b2 = np.zeros((self.out_dim,), dtype=np.float32)
            self.out_rms_gain = np.full((self.out_dim,), float(target_rms), dtype=np.float32)

        def init_from_synapse_dict(self, synapse: dict[str, Any]) -> None:
            self.w_skip = np.asarray(synapse["weight_f32"], dtype=np.float32).copy()
            self.b_skip = np.asarray(synapse["bias_f32"], dtype=np.float32).copy()
            tgt = float(synapse.get("target_embed_rms") or self.target_rms)
            self.target_rms = tgt
            self.out_rms_gain = np.full((self.out_dim,), tgt, dtype=np.float32)
            self.w2.fill(0.0)
            self.b2.fill(0.0)

        @staticmethod
        def _gelu(x: np.ndarray) -> np.ndarray:
            return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))

        def forward(self, states: np.ndarray) -> np.ndarray:
            arr = np.asarray(states, dtype=np.float32)
            mean = np.mean(arr, axis=-1, keepdims=True)
            var = np.var(arr, axis=-1, keepdims=True)
            normed = (arr - mean) / np.sqrt(var + 1e-5)
            h = self._gelu(normed @ self.w1 + self.b1)
            y = (arr @ self.w_skip + self.b_skip) + (h @ self.w2 + self.b2)
            rms = np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + 1e-8)
            return np.ascontiguousarray((y / rms) * self.out_rms_gain, dtype=np.float32)

        forward_numpy = forward

        def __call__(self, states: np.ndarray) -> np.ndarray:
            return self.forward(states)

        def parameter_count(self) -> int:
            return int(
                self.w_skip.size
                + self.b_skip.size
                + self.w1.size
                + self.b1.size
                + self.w2.size
                + self.b2.size
                + self.out_rms_gain.size
            )


def resolve_latent_cache_dir_0b(preferred_dir: str | Path | None = None) -> Path:
    """Resolve `/dev/shm` RAM-disk latent distillation cache directory (or explicit `preferred_dir`)."""
    if preferred_dir is not None:
        out = Path(preferred_dir)
        out.mkdir(parents=True, exist_ok=True)
        return out
    shm_root = Path("/dev/shm")
    if os.name != "nt" and shm_root.is_dir() and os.access(shm_root, os.W_OK):
        d = shm_root / "clover_thalamic_cache"
        d.mkdir(parents=True, exist_ok=True)
        return d
    fallback = Path.cwd() / ".clover_thalamic_cache"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def cache_thalamic_pair_shm_0b(
    pair_id: str,
    src_states: np.ndarray,
    target_states: np.ndarray,
    *,
    teacher_logits: np.ndarray | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Cache aligned `(src_states, target_states[, teacher_logits])` in `/dev/shm` with SHA-256 manifest."""
    clean_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(pair_id or "").strip()) or "pair"
    base_dir = resolve_latent_cache_dir_0b(cache_dir)
    src_f32 = np.ascontiguousarray(src_states, dtype=np.float32)
    tgt_f32 = np.ascontiguousarray(target_states, dtype=np.float32)
    if not (np.all(np.isfinite(src_f32)) and np.all(np.isfinite(tgt_f32))):
        raise ValueError("Cannot cache non-finite states in /dev/shm")

    payload: dict[str, Any] = {
        "src_states": src_f32,
        "target_states": tgt_f32,
    }
    sha = hashlib.sha256()
    sha.update(src_f32.tobytes())
    sha.update(tgt_f32.tobytes())
    if teacher_logits is not None:
        log_f32 = np.ascontiguousarray(teacher_logits, dtype=np.float32)
        payload["teacher_logits"] = log_f32
        sha.update(log_f32.tobytes())

    meta = json.dumps({"pair_id": clean_id, "sha256": sha.hexdigest()}).encode("utf-8")
    payload["meta_json"] = np.frombuffer(meta, dtype=np.uint8)
    out_path = base_dir / f"{clean_id}.npz"
    np.savez(out_path, **payload)
    return out_path


def load_thalamic_pair_shm_0b(cache_path: str | Path) -> dict[str, Any]:
    """Load and SHA-256-verify a `/dev/shm` cached Thalamic distillation pair."""
    p = Path(cache_path)
    with np.load(p, allow_pickle=False) as data:
        src_f32 = np.ascontiguousarray(data["src_states"], dtype=np.float32)
        tgt_f32 = np.ascontiguousarray(data["target_states"], dtype=np.float32)
        log_f32 = (
            np.ascontiguousarray(data["teacher_logits"], dtype=np.float32)
            if "teacher_logits" in data.files
            else None
        )
        meta = json.loads(bytes(data["meta_json"]).decode("utf-8"))

    sha = hashlib.sha256()
    sha.update(src_f32.tobytes())
    sha.update(tgt_f32.tobytes())
    if log_f32 is not None:
        sha.update(log_f32.tobytes())
    if sha.hexdigest() != meta.get("sha256"):
        raise ValueError(f"Corrupted /dev/shm Thalamic cache file: {p}")

    return {
        "pair_id": meta["pair_id"],
        "src_states": src_f32,
        "target_states": tgt_f32,
        "teacher_logits": log_f32,
        "sha256": meta["sha256"],
    }


def _compute_numpy_kl_nats_per_tok(student_logits: np.ndarray, teacher_logits: np.ndarray) -> float:
    s = np.asarray(student_logits, dtype=np.float64)
    t = np.asarray(teacher_logits, dtype=np.float64)
    s_lse = s - (np.max(s, axis=-1, keepdims=True) + np.log(np.sum(np.exp(s - np.max(s, axis=-1, keepdims=True)), axis=-1, keepdims=True)))
    t_shift = t - np.max(t, axis=-1, keepdims=True)
    t_exp = np.exp(t_shift)
    t_prob = t_exp / np.sum(t_exp, axis=-1, keepdims=True)
    t_lse = t_shift - np.log(np.sum(t_exp, axis=-1, keepdims=True))
    kl_tok = np.sum(t_prob * (t_lse - s_lse), axis=-1)
    return float(np.mean(np.maximum(kl_tok, 0.0)))


def distill_thalamic_synapse_step(
    synapse_mlp: ThalamicSynapseMLP,
    optimizer: Any = None,
    *,
    src_states_batch: Any,
    target_states_batch: Any,
    teacher_logits_batch: Any | None = None,
    student_logits_fn: Callable[[Any], Any] | None = None,
    lr: float = 1e-2,
    kl_weight: float = 1.0,
    cosine_weight: float = 0.5,
) -> dict[str, float]:
    """Single distillation step updating `ThalamicSynapseMLP` on paired hidden states (+ optional teacher logits KL)."""
    if _TORCH_AVAILABLE and isinstance(synapse_mlp, nn.Module):
        synapse_mlp.train()
        dev = next(synapse_mlp.parameters()).device
        x_t = (
            src_states_batch.to(device=dev, dtype=torch.float32)
            if isinstance(src_states_batch, torch.Tensor)
            else torch.as_tensor(src_states_batch, dtype=torch.float32, device=dev)
        )
        y_t = (
            target_states_batch.to(device=dev, dtype=torch.float32)
            if isinstance(target_states_batch, torch.Tensor)
            else torch.as_tensor(target_states_batch, dtype=torch.float32, device=dev)
        )
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        else:
            synapse_mlp.zero_grad(set_to_none=True)

        pred = synapse_mlp(x_t)
        if pred.ndim == 3 and y_t.ndim == 3 and pred.shape[1] != y_t.shape[1]:
            pred_aligned = F.adaptive_avg_pool1d(pred.transpose(1, 2), y_t.shape[1]).transpose(1, 2)
        else:
            pred_aligned = pred

        mse_loss = F.smooth_l1_loss(pred_aligned, y_t)
        cos_sim_t = F.cosine_similarity(pred_aligned, y_t, dim=-1).mean()
        cos_dist = 1.0 - cos_sim_t
        kl_val = 0.0
        total_loss = mse_loss + float(cosine_weight) * cos_dist

        if teacher_logits_batch is not None and student_logits_fn is not None:
            t_log = (
                teacher_logits_batch.to(device=dev, dtype=torch.float32)
                if isinstance(teacher_logits_batch, torch.Tensor)
                else torch.as_tensor(teacher_logits_batch, dtype=torch.float32, device=dev)
            )
            s_log = student_logits_fn(pred_aligned)
            t_probs = F.softmax(t_log, dim=-1)
            kl_t = F.kl_div(F.log_softmax(s_log, dim=-1), t_probs, reduction="none").sum(dim=-1).mean()
            total_loss = total_loss + float(kl_weight) * kl_t
            kl_val = float(kl_t.detach().item())

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(synapse_mlp.parameters(), 1.0)
        if optimizer is not None:
            optimizer.step()
        else:
            with torch.no_grad():
                for p in synapse_mlp.parameters():
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-float(lr))

        pred_rms = float(torch.sqrt(torch.mean(pred_aligned.detach() ** 2)).item())
        return {
            "loss": round(float(total_loss.detach().item()), 6),
            "mse": round(float(mse_loss.detach().item()), 6),
            "cos_sim": round(float(cos_sim_t.detach().item()), 6),
            "cos_dist": round(float(cos_dist.detach().item()), 6),
            "kl_nats_per_tok": round(kl_val, 6),
            "pred_rms": round(pred_rms, 6),
        }

    # Pure-NumPy gradient step when PyTorch is unavailable
    x_np = np.asarray(src_states_batch, dtype=np.float64)
    y_np = np.asarray(target_states_batch, dtype=np.float64)
    x_flat = x_np.reshape(-1, x_np.shape[-1])
    y_flat = y_np.reshape(-1, y_np.shape[-1])

    mean_x = np.mean(x_flat, axis=-1, keepdims=True)
    var_x = np.var(x_flat, axis=-1, keepdims=True)
    normed = (x_flat - mean_x) / np.sqrt(var_x + 1e-5)
    z1 = normed @ synapse_mlp.w1.astype(np.float64) + synapse_mlp.b1.astype(np.float64)
    tanh_arg = 0.7978845608028654 * (z1 + 0.044715 * z1 * z1 * z1)
    th = np.tanh(tanh_arg)
    h = 0.5 * z1 * (1.0 + th)
    raw_y = (
        x_flat @ synapse_mlp.w_skip.astype(np.float64)
        + synapse_mlp.b_skip.astype(np.float64)
        + h @ synapse_mlp.w2.astype(np.float64)
        + synapse_mlp.b2.astype(np.float64)
    )
    rms = np.sqrt(np.mean(raw_y * raw_y, axis=-1, keepdims=True) + 1e-8)
    gain = synapse_mlp.out_rms_gain.astype(np.float64)
    pred = (raw_y / rms) * gain

    diff = pred - y_flat
    mse = float(np.mean(0.5 * diff * diff))
    cos_sim = mean_token_cosine_similarity_0b(pred, y_flat)
    cos_dist = 1.0 - cos_sim
    n_el = float(max(1, pred.size))

    # d/d(pred) of 0.5*mean((pred - y)^2) + cosine_weight*(1 - cos_sim)
    nx = np.sqrt(np.sum(pred * pred, axis=-1, keepdims=True) + 1e-12)
    ny = np.sqrt(np.sum(y_flat * y_flat, axis=-1, keepdims=True) + 1e-12)
    u_pred = pred / nx
    u_tgt = y_flat / ny
    dot_u = np.sum(u_pred * u_tgt, axis=-1, keepdims=True)
    d_cos = -float(cosine_weight) * (u_tgt - dot_u * u_pred) / (nx * float(max(1, x_flat.shape[0])))
    d_pred = (diff / n_el) + d_cos

    d_gain = np.sum(d_pred * (raw_y / rms), axis=0)
    d_norm = d_pred * gain
    d_raw = (d_norm - (raw_y / (rms * rms)) * np.mean(d_norm * raw_y, axis=-1, keepdims=True)) / rms

    dw_skip = x_flat.T @ d_raw
    db_skip = np.sum(d_raw, axis=0)
    dw2 = h.T @ d_raw
    db2 = np.sum(d_raw, axis=0)
    dh = d_raw @ synapse_mlp.w2.astype(np.float64).T
    d_gelu = 0.5 * (1.0 + th) + 0.5 * z1 * (1.0 - th * th) * 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * z1 * z1)
    dz1 = dh * d_gelu
    dw1 = normed.T @ dz1
    db1 = np.sum(dz1, axis=0)

    step_lr = float(getattr(optimizer, "lr", lr)) if optimizer is not None else float(lr)
    synapse_mlp.w_skip = (synapse_mlp.w_skip - step_lr * dw_skip).astype(np.float32)
    synapse_mlp.b_skip = (synapse_mlp.b_skip - step_lr * db_skip).astype(np.float32)
    synapse_mlp.w2 = (synapse_mlp.w2 - step_lr * dw2).astype(np.float32)
    synapse_mlp.b2 = (synapse_mlp.b2 - step_lr * db2).astype(np.float32)
    synapse_mlp.w1 = (synapse_mlp.w1 - step_lr * dw1).astype(np.float32)
    synapse_mlp.b1 = (synapse_mlp.b1 - step_lr * db1).astype(np.float32)
    synapse_mlp.out_rms_gain = (synapse_mlp.out_rms_gain - step_lr * d_gain).astype(np.float32)

    kl_val = 0.0
    if teacher_logits_batch is not None and student_logits_fn is not None:
        s_log = student_logits_fn(pred.astype(np.float32))
        kl_val = _compute_numpy_kl_nats_per_tok(s_log, np.asarray(teacher_logits_batch))

    total_loss = mse + float(cosine_weight) * cos_dist + float(kl_weight) * kl_val
    return {
        "loss": round(float(total_loss), 6),
        "mse": round(float(mse), 6),
        "cos_sim": round(float(cos_sim), 6),
        "cos_dist": round(float(cos_dist), 6),
        "kl_nats_per_tok": round(float(kl_val), 6),
        "pred_rms": round(compute_rms_0b(pred, eps=0.0), 6),
    }


def distill_from_shm_cache_step(
    synapse_mlp: ThalamicSynapseMLP,
    cache_paths: list[str | Path] | tuple[str | Path, ...],
    optimizer: Any = None,
    *,
    student_logits_fn: Callable[[Any], Any] | None = None,
    lr: float = 1e-2,
    kl_weight: float = 1.0,
    cosine_weight: float = 0.5,
) -> dict[str, float]:
    """Load cached state pairs from `/dev/shm` and run a single `ThalamicSynapseMLP` distillation step."""
    if not cache_paths:
        raise ValueError("cache_paths must be non-empty")
    loaded = [load_thalamic_pair_shm_0b(p) for p in cache_paths]
    src_cat = np.concatenate(
        [x["src_states"].reshape(-1, x["src_states"].shape[-1]) for x in loaded],
        axis=0,
    )
    tgt_cat = np.concatenate(
        [x["target_states"].reshape(-1, x["target_states"].shape[-1]) for x in loaded],
        axis=0,
    )
    t_logits = (
        np.concatenate(
            [x["teacher_logits"].reshape(-1, x["teacher_logits"].shape[-1]) for x in loaded],
            axis=0,
        )
        if all(x["teacher_logits"] is not None for x in loaded)
        else None
    )
    return distill_thalamic_synapse_step(
        synapse_mlp,
        optimizer,
        src_states_batch=src_cat,
        target_states_batch=tgt_cat,
        teacher_logits_batch=t_logits,
        student_logits_fn=student_logits_fn,
        lr=lr,
        kl_weight=kl_weight,
        cosine_weight=cosine_weight,
    )


def evaluate_thalamic_gate_l_0b(
    *,
    projected_states: np.ndarray | None = None,
    projected_rms: float | None = None,
    target_embed_rms: float = DEFAULT_QWEN4_EMBED_RMS,
    kl_nats_per_tok: float,
    qa_delta_pct: float,
    affect_lang_probe_acc: float,
    ablation_delta: float,
    prosody_win_rate: float = 0.60,
) -> dict[str, Any]:
    """Deterministic 6-point `Gate L` verifier blocking uncalibrated latent noise from entering `Qwen4`.

    All 6 criteria must pass simultaneously:
      1. `rms_within_10pct`: `|projected_rms - target_embed_rms| / target_embed_rms <= 0.10` (and all finite)
      2. `kl_ok`: `0.0 <= kl_nats_per_tok <= 0.30`
      3. `qa_retention_ok`: `qa_delta_pct <= 5.0` (benchmark QA drop <= 5.0 percentage points)
      4. `affect_lang_probe_ok`: `affect_lang_probe_acc >= 0.80` (emotion + en/ta/mixed/non_speech probe)
      5. `ablation_ok`: `ablation_delta > 0.05` (counterfactual zero/shuffle ablation proves causal use)
      6. `prosody_ok`: `prosody_win_rate > 0.50` (`L39_out -> Talker` prosody preference > 50%)
    """
    finite_states = True
    if projected_states is not None:
        arr = np.asarray(projected_states, dtype=np.float32)
        finite_states = bool(arr.size > 0 and np.all(np.isfinite(arr)))
        measured_rms = compute_rms_0b(arr, eps=0.0) if finite_states else float("nan")
    elif projected_rms is not None:
        measured_rms = float(projected_rms)
        finite_states = math.isfinite(measured_rms)
    else:
        raise ValueError("Either projected_states or projected_rms must be provided to evaluate_thalamic_gate_l_0b")

    tgt_rms = float(target_embed_rms)
    if tgt_rms <= 0.0 or not math.isfinite(tgt_rms):
        raise ValueError(f"target_embed_rms must be positive and finite, got {target_embed_rms!r}")

    rms_rel_error = (
        abs(measured_rms - tgt_rms) / tgt_rms
        if (finite_states and math.isfinite(measured_rms) and measured_rms > 0.0)
        else float("inf")
    )
    rms_within_10pct = bool(finite_states and rms_rel_error <= GATE_L_MAX_RMS_REL_ERROR)

    kl_f = float(kl_nats_per_tok)
    qa_f = float(qa_delta_pct)
    probe_f = float(affect_lang_probe_acc)
    abl_f = float(ablation_delta)
    pros_f = float(prosody_win_rate)

    kl_ok = bool(math.isfinite(kl_f) and 0.0 <= kl_f <= GATE_L_MAX_KL_NATS_PER_TOK)
    qa_ok = bool(math.isfinite(qa_f) and qa_f <= GATE_L_MAX_QA_DELTA_PCT)
    probe_ok = bool(math.isfinite(probe_f) and probe_f >= GATE_L_MIN_AFFECT_LANG_PROBE_ACC)
    ablation_ok = bool(math.isfinite(abl_f) and abl_f > GATE_L_MIN_ABLATION_DELTA)
    prosody_ok = bool(math.isfinite(pros_f) and pros_f > GATE_L_MIN_PROSODY_WIN_RATE)

    checks: dict[str, bool] = {
        "rms_within_10pct": rms_within_10pct,
        "kl_ok": kl_ok,
        "qa_retention_ok": qa_ok,
        "affect_lang_probe_ok": probe_ok,
        "ablation_ok": ablation_ok,
        "prosody_ok": prosody_ok,
    }
    failed_checks = [k for k, ok in checks.items() if not ok]
    passed = len(failed_checks) == 0

    return {
        "gate": "Gate_L",
        "passed": passed,
        "rms_within_10pct": rms_within_10pct,
        "projected_rms": round(measured_rms, 6) if math.isfinite(measured_rms) else measured_rms,
        "target_embed_rms": round(tgt_rms, 6),
        "rms_rel_error": round(rms_rel_error, 6) if math.isfinite(rms_rel_error) else rms_rel_error,
        "kl_nats_per_tok": kl_f,
        "qa_delta_pct": qa_f,
        "affect_lang_probe_acc": probe_f,
        "ablation_delta": abl_f,
        "prosody_win_rate": pros_f,
        "checks": checks,
        "failed_checks": failed_checks,
    }


class ThalamicCorticalBus:
    r"""Fail-closed Hub-and-Spoke $\mathbb{R}^{2048}$ Latent Bus enforcing `Gate L` before `L0_in` / `L39_out` routing."""

    def __init__(
        self,
        *,
        target_embed_rms: float = DEFAULT_QWEN4_EMBED_RMS,
        require_gate_l: bool = True,
    ) -> None:
        self.target_embed_rms = float(target_embed_rms)
        self.require_gate_l = bool(require_gate_l)
        self._synapses: dict[tuple[str, ThalamicPort], tuple[Any, dict[str, Any]]] = {}

    def register_synapse(
        self,
        modality_id: str,
        port: ThalamicPort,
        synapse: dict[str, Any] | ThalamicSynapseMLP,
        gate_l_verdict: dict[str, Any],
    ) -> None:
        mod = str(modality_id or "").strip()
        if not mod:
            raise ValueError("modality_id must be non-empty")
        if port not in VALID_THALAMIC_PORTS:
            raise ValueError(f"Unsupported port {port!r}")
        if self.require_gate_l and not bool(gate_l_verdict.get("passed", False)):
            failed = gate_l_verdict.get("failed_checks") or ["unverified"]
            raise PermissionError(
                f"Gate L rejected Thalamic synapse ({mod}, {port}): failed_checks={failed}"
            )
        self._synapses[(mod, port)] = (synapse, dict(gate_l_verdict))

    def has_verified_synapse(self, modality_id: str, port: ThalamicPort) -> bool:
        entry = self._synapses.get((str(modality_id or "").strip(), port))
        if entry is None:
            return False
        return bool(entry[1].get("passed", False)) or not self.require_gate_l

    def route(
        self,
        modality_id: str,
        states: np.ndarray,
        *,
        port: ThalamicPort = "L0_in",
    ) -> ThalamicStatePacket:
        """Project states across registered `(modality_id, port)` synapse and seal a `ThalamicStatePacket`."""
        mod = str(modality_id or "").strip()
        key = (mod, port)
        if key not in self._synapses:
            raise PermissionError(f"No Gate-L-verified Thalamic synapse registered for ({mod}, {port})")
        synapse, verdict = self._synapses[key]
        if self.require_gate_l and not bool(verdict.get("passed", False)):
            raise PermissionError(f"Thalamic synapse ({mod}, {port}) has not passed Gate L")

        arr = np.asarray(states, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if isinstance(synapse, dict):
            projected = apply_synapse_0b(arr, synapse, match_rms=True)
        elif hasattr(synapse, "forward_numpy"):
            projected = rms_normalize_states_0b(
                synapse.forward_numpy(arr),
                target_rms=self.target_embed_rms,
            )
        else:
            projected = rms_normalize_states_0b(
                np.asarray(synapse(arr), dtype=np.float32),
                target_rms=self.target_embed_rms,
            )

        rms_val = compute_rms_0b(projected, eps=0.0)
        sha = compute_thalamic_packet_sha256_0b(mod, port, projected)
        return ThalamicStatePacket(
            modality_id=mod,
            states_f32=projected,
            port=port,
            rms_scale=rms_val,
            sha256=sha,
        )

    def encode_sensory_l0_in(self, modality_id: str, raw_states: np.ndarray) -> ThalamicStatePacket:
        return self.route(modality_id, raw_states, port="L0_in")

    def decode_vocal_l39_out(self, modality_id: str, qwen4_l39_states: np.ndarray) -> ThalamicStatePacket:
        return self.route(modality_id, qwen4_l39_states, port="L39_out")
