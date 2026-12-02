"""Piece 6 — 3-Signal Foveated `JEPA`, Dual-Channel `Tool-NCM` Benchmark & `Clover-Seed` Gate.

Implements Layer 4 (`Selective Frontier`) with strict falsifiable benchmarks against `0B` baselines:
  1. `FoveatedJEPAFilter`: Retains tokens/patches via the 3-signal union
       `Keep(i) = TopSurprise(i) OR TopQuerySalience(i) OR HasSymbolTapeAnchor(i)`
     preventing the classic single-signal failure where static UI targets (`surprise == 0`) or
     exact numbers (`⟦lit:k⟧`, `⟦box:k⟧`) get pruned.
  2. `DualChannelToolNCM` + `benchmark_ncm_vs_bm25_0b`: Trains a compact dual-channel
     (lexical-char-subword SVD/Ridge projection + structural argument-shape channel) Nearest-Class-Mean
     router and benchmarks it head-to-head against `TopKToolRouter` (`0B` BM25) on held-out
     paraphrases plus a shuffled-label negative control.
  3. `CloverSeedDistiller`: Extracts verified SFT + DPO (`chosen` verified tool trajectory vs.
     `rejected` Cycle-1 hallucinated/invalid attempt) pairs strictly from `verified_outcome=True`
     traces, gated by `SealedCanaryRatchet`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Sequence

import numpy as np

from .canary_ratchet import SealedCanaryRatchet
from .fail_closed_loader import verify_non_degenerate_weights
from .symbol_tape import ExactSymbolTape
from .tool_router import ToolSpec, TopKToolRouter


_HANDLE_RE = re.compile(r"⟦(?:lit|box):\d+⟧")


@dataclass(frozen=True)
class PatchChunk:
    index: int
    embedding: np.ndarray
    prev_embedding: np.ndarray | None = None
    text_or_label: str = ""
    bbox: tuple[int, int, int, int] | None = None


class FoveatedJEPAFilter:
    """3-Signal Foveated Filter (`Surprise ∪ Query-Salience ∪ Exact-Symbol-Tape Anchor`)."""

    def __init__(self, latent_dim: int, *, ridge_lambda: float = 1e-2) -> None:
        self.latent_dim = int(latent_dim)
        self.ridge_lambda = float(ridge_lambda)
        self._predictor_w = np.eye(self.latent_dim, dtype=np.float64)

    def fit_temporal_predictor(
        self, prev_latents: np.ndarray, next_latents: np.ndarray
    ) -> dict[str, float]:
        """Fit linear causal latent predictor `z_hat_t = z_{t-1} @ W` via Ridge regression."""
        x = np.asarray(prev_latents, dtype=np.float64)
        y = np.asarray(next_latents, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape or x.shape[1] != self.latent_dim:
            raise ValueError(f"Expected matching (N, {self.latent_dim}) arrays, got {x.shape} and {y.shape}")

        identity_mse = float(np.mean((y - x) ** 2))
        gram = x.T @ x + self.ridge_lambda * np.eye(self.latent_dim, dtype=np.float64)
        w = np.linalg.solve(gram, x.T @ y)
        verify_non_degenerate_weights(w.ravel().tolist())
        fitted_mse = float(np.mean((y - (x @ w)) ** 2))
        self._predictor_w = w
        return {
            "identity_baseline_mse": round(identity_mse, 6),
            "fitted_predictor_mse": round(fitted_mse, 6),
        }

    def select_foveated_chunks(
        self,
        chunks: Sequence[PatchChunk],
        query_embedding: np.ndarray,
        *,
        tape: ExactSymbolTape | None = None,
        surprise_budget_ratio: float = 0.10,
        query_budget_ratio: float = 0.10,
    ) -> dict[str, Any]:
        """Select chunks via `TopSurprise ∪ TopQuerySalience ∪ SymbolTapeAnchor`."""
        n = len(chunks)
        if n == 0:
            return {
                "kept_indices": [],
                "dropped_ratio": 0.0,
                "kept_by_surprise": [],
                "kept_by_query": [],
                "kept_by_tape": [],
            }

        q = np.asarray(query_embedding, dtype=np.float64).reshape(-1)
        q_norm = float(np.linalg.norm(q)) + 1e-12

        surprise_scores = np.zeros(n, dtype=np.float64)
        query_scores = np.zeros(n, dtype=np.float64)
        tape_anchors: set[int] = set()

        tape_boxes: list[tuple[int, int, int, int]] = []
        if tape is not None:
            for entry in tape.entries.values():
                if entry.kind == "box":
                    bx = int(entry.meta["x"])
                    by = int(entry.meta["y"])
                    bw = int(entry.meta["w"])
                    bh = int(entry.meta["h"])
                    tape_boxes.append((bx, by, bx + bw, by + bh))

        for pos, ch in enumerate(chunks):
            z = np.asarray(ch.embedding, dtype=np.float64).reshape(-1)
            z_norm = float(np.linalg.norm(z)) + 1e-12
            query_scores[pos] = float(np.dot(z, q) / (z_norm * q_norm))

            if ch.prev_embedding is not None:
                z_prev = np.asarray(ch.prev_embedding, dtype=np.float64).reshape(-1)
                z_pred = z_prev @ self._predictor_w
                surprise_scores[pos] = float(np.linalg.norm(z - z_pred))

            if _HANDLE_RE.search(ch.text_or_label):
                tape_anchors.add(pos)
            elif ch.bbox is not None and tape_boxes:
                for tb in tape_boxes:
                    if _boxes_overlap(ch.bbox, tb):
                        tape_anchors.add(pos)
                        break

        k_surp = max(1, int(round(n * surprise_budget_ratio))) if np.max(surprise_scores) > 1e-9 else 0
        k_query = max(1, int(round(n * query_budget_ratio)))

        surp_set = (
            set(int(i) for i in np.argsort(-surprise_scores)[:k_surp] if surprise_scores[i] > 1e-9)
            if k_surp > 0
            else set()
        )
        query_set = set(int(i) for i in np.argsort(-query_scores)[:k_query])
        kept_union = sorted(surp_set | query_set | tape_anchors)

        return {
            "total_chunks": n,
            "kept_indices": [chunks[i].index for i in kept_union],
            "kept_count": len(kept_union),
            "dropped_ratio": round(1.0 - (len(kept_union) / n), 4),
            "kept_by_surprise": [chunks[i].index for i in sorted(surp_set)],
            "kept_by_query": [chunks[i].index for i in sorted(query_set)],
            "kept_by_tape": [chunks[i].index for i in sorted(tape_anchors)],
        }


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _featurize_dual_channel(
    query: str,
    *,
    tape: ExactSymbolTape | None = None,
    hash_dim: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(lexical_ngram_vec, structural_shape_vec)` for Dual-Channel Tool-NCM."""
    cleaned = _HANDLE_RE.sub(" ", query.lower())
    words = re.findall(r"[a-z0-9]+", cleaned)
    lex = np.zeros(hash_dim, dtype=np.float64)
    tokens_and_ngrams: list[str] = list(words)
    joined = " ".join(words)
    for n in (3, 4):
        for i in range(max(0, len(joined) - n + 1)):
            tokens_and_ngrams.append(joined[i : i + n])

    for feat in tokens_and_ngrams:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "little") % hash_dim
        sign = 1.0 if (digest[0] & 1) == 0 else -1.0
        lex[idx] += sign

    norm = float(np.linalg.norm(lex))
    if norm > 1e-12:
        lex /= norm

    # Structural Channel B: shape cues independent of vocabulary
    has_bigint = 1.0 if re.search(r"\d{10,}", query) else 0.0
    has_box = 0.0
    has_path = 1.0 if ("\\" in query or "/" in query or ".py" in query or ".pdf" in query or ".wav" in query) else 0.0
    has_equation = 1.0 if ("=" in query or "matrix" in query or "hilbert" in query) else 0.0
    if tape is not None:
        for h_key, entry in tape.entries.items():
            if h_key in query:
                if entry.kind == "bigint":
                    has_bigint = 1.0
                elif entry.kind == "box":
                    has_box = 1.0
                elif entry.kind in ("win_path", "unix_path"):
                    has_path = 1.0

    struct = np.array([has_bigint, has_box, has_path, has_equation], dtype=np.float64)
    return lex, struct


class DualChannelToolNCM:
    """Trained Ridge-Projected Dual-Channel Nearest-Class-Mean router (`<2M` params)."""

    def __init__(
        self,
        tools: Sequence[ToolSpec],
        *,
        hash_dim: int = 512,
        proj_dim: int = 64,
        ridge_lambda: float = 0.25,
    ) -> None:
        self._tools = {t.name: t for t in tools}
        self._tool_order = [t.name for t in tools]
        self.hash_dim = int(hash_dim)
        self.proj_dim = int(proj_dim)
        self.ridge_lambda = float(ridge_lambda)
        self._w_proj: np.ndarray | None = None
        self._centroids: np.ndarray | None = None
        self.trained = False

    def fit(self, labeled_queries: Sequence[tuple[str, str]]) -> dict[str, float]:
        """Train linear projection `W` + class centroids and verify shuffled-label negative control."""
        if not labeled_queries:
            raise ValueError("Training set for DualChannelToolNCM cannot be empty")

        c_count = len(self._tool_order)
        name_to_idx = {name: i for i, name in enumerate(self._tool_order)}
        feats: list[np.ndarray] = []
        targets: list[int] = []

        # Include canonical tool descriptions + labeled user paraphrases
        for spec in self._tools.values():
            lex, st = _featurize_dual_channel(
                f"{spec.name} {' '.join(spec.tags)} {spec.description}",
                hash_dim=self.hash_dim,
            )
            feats.append(np.concatenate([lex, 0.35 * st]))
            targets.append(name_to_idx[spec.name])

        for q_text, tool_name in labeled_queries:
            if tool_name not in name_to_idx:
                continue
            lex, st = _featurize_dual_channel(q_text, hash_dim=self.hash_dim)
            feats.append(np.concatenate([lex, 0.35 * st]))
            targets.append(name_to_idx[tool_name])

        x = np.vstack(feats)  # (N, D)
        y_idx = np.asarray(targets, dtype=np.int64)
        y_onehot = np.zeros((x.shape[0], c_count), dtype=np.float64)
        y_onehot[np.arange(x.shape[0]), y_idx] = 1.0

        d_in = x.shape[1]
        gram = x.T @ x + self.ridge_lambda * np.eye(d_in, dtype=np.float64)
        gram_inv_xt = np.linalg.solve(gram, x.T)  # (D, N)
        w_full = gram_inv_xt @ y_onehot  # (D, C)
        verify_non_degenerate_weights(w_full.ravel().tolist())

        # Exact Hat-matrix Leave-One-Out (PRESS) residuals on labeled paraphrase rows
        # (prevents D > N memorization from passing training-MSE negative controls!)
        hat_diag = np.sum(x * gram_inv_xt.T, axis=1)  # H_ii in [0, 1)
        denom = np.maximum(1e-6, 1.0 - hat_diag)[:, None]

        logits = x @ w_full
        loo_resid_true = (y_onehot - logits) / denom
        eval_slice = slice(len(self._tools), x.shape[0])
        true_loo_mse = float(np.mean(loo_resid_true[eval_slice] ** 2))

        # Negative control: permute labels and measure Leave-One-Out generalization MSE
        rng = np.random.default_rng(20261127)
        perm_y = y_onehot[rng.permutation(x.shape[0])]
        w_shuf = gram_inv_xt @ perm_y
        loo_resid_shuf = (perm_y - (x @ w_shuf)) / denom
        shuf_loo_mse = float(np.mean(loo_resid_shuf[eval_slice] ** 2))

        # Normalize class prototype columns for cosine NCM scoring
        centroids = np.zeros((c_count, c_count), dtype=np.float64)
        proj = logits
        for cls_i in range(c_count):
            mask = y_idx == cls_i
            proto = np.mean(proj[mask], axis=0) if np.any(mask) else np.zeros(c_count)
            p_norm = float(np.linalg.norm(proto))
            centroids[cls_i] = proto / p_norm if p_norm > 1e-12 else proto

        self._w_proj = w_full
        self._centroids = centroids
        self.trained = True
        return {
            "loo_mse": round(true_loo_mse, 6),
            "shuffled_control_loo_mse": round(shuf_loo_mse, 6),
            "shuffled_spike_ratio": round(shuf_loo_mse / max(1e-9, true_loo_mse), 3),
        }

    def select_top_k(
        self,
        query: str,
        *,
        k: int = 5,
        tape: ExactSymbolTape | None = None,
    ) -> list[ToolSpec]:
        if not self.trained or self._w_proj is None or self._centroids is None:
            raise RuntimeError("DualChannelToolNCM is fail-closed: call .fit() with verified data first")

        lex, st = _featurize_dual_channel(query, tape=tape, hash_dim=self.hash_dim)
        vec = np.concatenate([lex, 0.35 * st])
        z = vec @ self._w_proj
        z_norm = float(np.linalg.norm(z))
        if z_norm > 1e-12:
            z = z / z_norm
        sims = self._centroids @ z
        top_idx = np.argsort(-sims)[: max(1, k)]
        return [self._tools[self._tool_order[int(i)]] for i in top_idx]


def benchmark_ncm_vs_bm25_0b(
    tools: Sequence[ToolSpec],
    train_pairs: Sequence[tuple[str, str]],
    eval_pairs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Head-to-head benchmark: `0B` BM25 `TopKToolRouter` vs. trained `DualChannelToolNCM`.

    Enforces Clover's Component-First Gate: `promote_ncm` is `True` ONLY if `DualChannelToolNCM`
    strictly beats `0B` BM25 on held-out Top-1 accuracy AND passes the shuffled-label control.
    """
    bm25_router = TopKToolRouter(tools)
    ncm_router = DualChannelToolNCM(tools)
    fit_stats = ncm_router.fit(train_pairs)

    bm25_top1 = 0
    bm25_top3 = 0
    ncm_top1 = 0
    ncm_top3 = 0

    for q_text, gold_tool in eval_pairs:
        b_preds = [s.name for s in bm25_router.select_top_k(q_text, k=3)]
        n_preds = [s.name for s in ncm_router.select_top_k(q_text, k=3)]
        if b_preds[:1] == [gold_tool]:
            bm25_top1 += 1
        if gold_tool in b_preds:
            bm25_top3 += 1
        if n_preds[:1] == [gold_tool]:
            ncm_top1 += 1
        if gold_tool in n_preds:
            ncm_top3 += 1

    total = max(1, len(eval_pairs))
    b1 = bm25_top1 / total
    n1 = ncm_top1 / total
    promote = (n1 > b1) and (fit_stats["shuffled_spike_ratio"] >= 1.25)
    return {
        "eval_queries": len(eval_pairs),
        "bm25_0b_top1": round(b1, 4),
        "bm25_0b_top3": round(bm25_top3 / total, 4),
        "ncm_top1": round(n1, 4),
        "ncm_top3": round(ncm_top3 / total, 4),
        "fit_stats": fit_stats,
        "promote_ncm_over_0b": promote,
    }


@dataclass(frozen=True)
class TrajectoryAttempt:
    task_id: str
    goal: str
    verified_outcome: bool
    chosen_step: str
    rejected_cycle1_step: str = ""
    tools_invoked: tuple[str, ...] = ()


class CloverSeedDistiller:
    """`Clover-Seed` curator: admits ONLY `verified_outcome=True` traces and gates via Canary Ratchet."""

    def __init__(self) -> None:
        self._seen_keys: set[str] = set()
        self.sft_records: list[dict[str, Any]] = []
        self.dpo_records: list[dict[str, Any]] = []
        self.rejected_unverified_count: int = 0

    def ingest(self, attempt: TrajectoryAttempt) -> bool:
        if not attempt.verified_outcome or not attempt.chosen_step.strip():
            self.rejected_unverified_count += 1
            return False

        dedup_key = hashlib.sha256(
            f"{attempt.goal.strip()}||{'|'.join(attempt.tools_invoked)}".encode("utf-8")
        ).hexdigest()
        if dedup_key in self._seen_keys:
            return False
        self._seen_keys.add(dedup_key)

        self.sft_records.append(
            {
                "task_id": attempt.task_id,
                "prompt": attempt.goal,
                "completion": attempt.chosen_step,
                "tools": list(attempt.tools_invoked),
            }
        )
        if attempt.rejected_cycle1_step.strip():
            self.dpo_records.append(
                {
                    "task_id": attempt.task_id,
                    "prompt": attempt.goal,
                    "chosen": attempt.chosen_step,
                    "rejected": attempt.rejected_cycle1_step,
                }
            )
        return True

    def export_jsonl_via_ratchet(self, ratchet: SealedCanaryRatchet) -> dict[str, Any]:
        """Promote curated dataset snapshot into `ratchet` only if all sealed canaries stay green."""
        sft_lines = "\n".join(json.dumps(r, sort_keys=True) for r in self.sft_records)
        dpo_lines = "\n".join(json.dumps(r, sort_keys=True) for r in self.dpo_records)

        def _mutate(state: dict[str, Any]) -> dict[str, Any]:
            state["sft_count"] = len(self.sft_records)
            state["dpo_count"] = len(self.dpo_records)
            state["sft_jsonl"] = sft_lines
            state["dpo_jsonl"] = dpo_lines
            return state

        verdict = ratchet.try_promote(_mutate)
        return {
            **verdict,
            "sft_count": len(self.sft_records),
            "dpo_count": len(self.dpo_records),
            "rejected_unverified_count": self.rejected_unverified_count,
        }
