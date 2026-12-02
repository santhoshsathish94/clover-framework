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
import math
import re
from typing import Any, Callable, Sequence

import numpy as np

from .canary_ratchet import SealedCanaryRatchet
from .fail_closed_loader import verify_non_degenerate_weights
from .symbol_tape import HANDLE_RE, ExactSymbolTape
from .tool_router import ToolSpec, TopKToolRouter, _extract_unicode_words

ALLOWED_DPO_REJECT_KINDS = frozenset({"oracle_failed", "schema_error", "deterministic_tool_error"})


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
        query_text: str = "",
        canvas_size: tuple[int, int] | None = None,
        max_anchor_area_ratio: float = 0.25,
        surprise_budget_ratio: float = 0.10,
        query_budget_ratio: float = 0.10,
    ) -> dict[str, Any]:
        """Select chunks via `TopSurprise ∪ TopQuerySalience ∪ ScopedSymbolTapeAnchor`."""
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

        # Infer scene area so full-window container rects never blanket-anchor 100% of background patches
        if canvas_size is not None:
            canvas_area = max(1.0, float(canvas_size[0]) * float(canvas_size[1]))
        else:
            max_x = max((ch.bbox[2] for ch in chunks if ch.bbox is not None), default=1920)
            max_y = max((ch.bbox[3] for ch in chunks if ch.bbox is not None), default=1080)
            canvas_area = max(1.0, float(max_x) * float(max_y))

        explicit_handles = set(m.group(0) for m in HANDLE_RE.finditer(query_text))
        tape_boxes: list[tuple[int, int, int, int]] = []
        if tape is not None:
            for h_key, entry in tape.entries.items():
                if entry.kind != "box":
                    continue
                is_explicit = h_key in explicit_handles
                if not is_explicit and entry.meta.get("is_full_window"):
                    continue
                bx = int(entry.meta["x"])
                by = int(entry.meta["y"])
                bw = int(entry.meta["w"])
                bh = int(entry.meta["h"])
                box_area = float(max(0, bw) * max(0, bh))
                if not is_explicit and (box_area / canvas_area) > max_anchor_area_ratio:
                    continue
                tape_boxes.append((bx, by, bx + bw, by + bh))

        for pos, ch in enumerate(chunks):
            z = np.asarray(ch.embedding, dtype=np.float64).reshape(-1)
            z_norm = float(np.linalg.norm(z)) + 1e-12
            query_scores[pos] = float(np.dot(z, q) / (z_norm * q_norm))

            if ch.prev_embedding is not None:
                z_prev = np.asarray(ch.prev_embedding, dtype=np.float64).reshape(-1)
                z_pred = z_prev @ self._predictor_w
                surprise_scores[pos] = float(np.linalg.norm(z - z_pred))

            if HANDLE_RE.search(ch.text_or_label):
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
    """Build Unicode `L|N|M` `(lexical_ngram_vec, structural_shape_vec)` for Dual-Channel Tool-NCM."""
    words = _extract_unicode_words(query)
    lex = np.zeros(hash_dim, dtype=np.float64)
    tokens_and_ngrams: list[str] = list(words)
    joined = " ".join(words)
    for n_gram in (2, 3, 4):
        if n_gram == 2 and joined.isascii():
            continue
        for i in range(max(0, len(joined) - n_gram + 1)):
            tokens_and_ngrams.append(joined[i : i + n_gram])

    for feat in tokens_and_ngrams:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "little") % hash_dim
        sign = 1.0 if (digest[0] & 1) == 0 else -1.0
        lex[idx] += sign

    norm = float(np.linalg.norm(lex))
    if norm > 1e-12:
        lex /= norm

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
    """Truncated-SVD + Ridge-Projected Dual-Channel (+ Optional Pretrained Embedding) NCM router."""

    def __init__(
        self,
        tools: Sequence[ToolSpec],
        *,
        hash_dim: int = 512,
        proj_dim: int = 48,
        ridge_lambda: float = 0.25,
        embed_fn: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self._tools = {t.name: t for t in tools}
        self._tool_order = [t.name for t in tools]
        self.hash_dim = int(hash_dim)
        self.proj_dim = int(proj_dim)
        self.ridge_lambda = float(ridge_lambda)
        self._embed_fn = embed_fn
        self._v_svd: np.ndarray | None = None
        self._w_proj: np.ndarray | None = None
        self._centroids: np.ndarray | None = None
        self.trained = False

    def _encode_row(self, text: str, *, tape: ExactSymbolTape | None = None) -> np.ndarray:
        lex, st = _featurize_dual_channel(text, tape=tape, hash_dim=self.hash_dim)
        if self._embed_fn is None:
            return np.concatenate([lex, 0.35 * st])
        sem = np.asarray(self._embed_fn(text), dtype=np.float64).reshape(-1)
        s_norm = float(np.linalg.norm(sem))
        if s_norm > 1e-12:
            sem = sem / s_norm
        return np.concatenate([1.5 * sem, 0.45 * lex, 0.35 * st])

    def fit(self, labeled_queries: Sequence[tuple[str, str]]) -> dict[str, float]:
        """Train SVD bottleneck `V_r` + Ridge `W` + NCM centroids with multi-seed LOO negative control."""
        if not labeled_queries:
            raise ValueError("Training set for DualChannelToolNCM cannot be empty")

        c_count = len(self._tool_order)
        name_to_idx = {name: i for i, name in enumerate(self._tool_order)}
        feats: list[np.ndarray] = []
        targets: list[int] = []

        for spec in self._tools.values():
            feats.append(
                self._encode_row(f"{spec.name} {' '.join(spec.tags)} {spec.description}")
            )
            targets.append(name_to_idx[spec.name])

        for q_text, tool_name in labeled_queries:
            if tool_name not in name_to_idx:
                raise ValueError(
                    f"Unknown tool label in DualChannelToolNCM training set: {tool_name!r}"
                )
            feats.append(self._encode_row(q_text))
            targets.append(name_to_idx[tool_name])

        x_raw = np.vstack(feats)  # (N, D)
        y_idx = np.asarray(targets, dtype=np.int64)
        y_onehot = np.zeros((x_raw.shape[0], c_count), dtype=np.float64)
        y_onehot[np.arange(x_raw.shape[0]), y_idx] = 1.0

        # True rank-r SVD bottleneck (`r <= N // 2`) so Ridge PRESS never hits D >= N Leverage->1
        _u, _s, vt = np.linalg.svd(x_raw, full_matrices=False)
        r_eff = min(self.proj_dim, vt.shape[0], max(4, x_raw.shape[0] // 2))
        v_svd = vt[:r_eff].T  # (D, r_eff)
        x = x_raw @ v_svd  # (N, r_eff)

        gram = x.T @ x + self.ridge_lambda * np.eye(r_eff, dtype=np.float64)
        gram_inv_xt = np.linalg.solve(gram, x.T)  # (r_eff, N)
        w_red = gram_inv_xt @ y_onehot  # (r_eff, C)
        verify_non_degenerate_weights(w_red.ravel().tolist())

        hat_diag = np.sum(x * gram_inv_xt.T, axis=1)
        denom = np.maximum(1e-4, 1.0 - hat_diag)[:, None]

        logits = x @ w_red
        loo_resid_true = (y_onehot - logits) / denom
        eval_slice = slice(len(self._tools), x.shape[0])
        true_loo_mse = float(np.mean(loo_resid_true[eval_slice] ** 2))

        rng = np.random.default_rng(20261127)
        shuf_mses: list[float] = []
        for _ in range(5):
            perm_y = y_onehot[rng.permutation(x.shape[0])]
            w_shuf = gram_inv_xt @ perm_y
            loo_resid_shuf = (perm_y - (x @ w_shuf)) / denom
            shuf_mses.append(float(np.mean(loo_resid_shuf[eval_slice] ** 2)))
        shuf_loo_mse = float(np.median(shuf_mses))

        centroids = np.zeros((c_count, c_count), dtype=np.float64)
        for cls_i in range(c_count):
            mask = y_idx == cls_i
            proto = np.mean(logits[mask], axis=0) if np.any(mask) else np.zeros(c_count)
            p_norm = float(np.linalg.norm(proto))
            centroids[cls_i] = proto / p_norm if p_norm > 1e-12 else proto

        self._v_svd = v_svd
        self._w_proj = w_red
        self._centroids = centroids
        self.trained = True
        return {
            "svd_rank": int(r_eff),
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
        if not self.trained or self._v_svd is None or self._w_proj is None or self._centroids is None:
            raise RuntimeError("DualChannelToolNCM is fail-closed: call .fit() with verified data first")

        vec = self._encode_row(query, tape=tape)
        z = (vec @ self._v_svd) @ self._w_proj
        z_norm = float(np.linalg.norm(z))
        if z_norm > 1e-12:
            z = z / z_norm
        sims = self._centroids @ z
        top_idx = np.argsort(-sims)[: max(1, k)]
        return [self._tools[self._tool_order[int(i)]] for i in top_idx]


def _exact_mcnemar_one_sided_pvalue(ncm_only_wins: int, bm25_only_wins: int) -> float:
    """Exact binomial McNemar p-value testing H1: P(NCM correct, BM25 wrong) > 0.5."""
    m = ncm_only_wins + bm25_only_wins
    if m == 0:
        return 1.0
    if ncm_only_wins <= bm25_only_wins:
        return 1.0
    return sum(math.comb(m, k) * (0.5 ** m) for k in range(ncm_only_wins, m + 1))


def benchmark_ncm_vs_bm25_0b(
    tools: Sequence[ToolSpec],
    train_pairs: Sequence[tuple[str, str]],
    eval_pairs: Sequence[tuple[str, str]],
    *,
    alpha: float = 0.05,
    embed_fn: Callable[[str], np.ndarray] | None = None,
) -> dict[str, Any]:
    """3-Way Honest Benchmark (`0B` BM25 vs `DualChannelToolNCM` vs Reciprocal-Rank-Fusion `RRF`).

    Enforces Clover's Component-First Gate: `promote_ncm_over_0b` is `True` ONLY when `NCM`
    strictly beats `0B` BM25 with exact paired McNemar `p < alpha` AND passes the shuffled LOO control.
    """
    known_names = {t.name for t in tools}
    for _q, gold_tool in eval_pairs:
        if gold_tool not in known_names:
            raise ValueError(f"Unknown tool label in benchmark eval_pairs: {gold_tool!r}")

    bm25_router = TopKToolRouter(tools)
    ncm_router = DualChannelToolNCM(tools, embed_fn=embed_fn)
    fit_stats = ncm_router.fit(train_pairs)

    bm25_top1 = 0
    bm25_top3 = 0
    bm25_covered = 0
    ncm_top1 = 0
    ncm_top3 = 0
    rrf_top1 = 0
    rrf_top3 = 0
    ncm_only_wins = 0
    bm25_only_wins = 0

    for q_text, gold_tool in eval_pairs:
        b_preds = [s.name for s in bm25_router.select_top_k(q_text, k=10)]
        n_preds = [s.name for s in ncm_router.select_top_k(q_text, k=10)]
        if b_preds:
            bm25_covered += 1

        # Reciprocal-Rank Fusion (`k_rrf = 60`)
        rrf_scores: dict[str, float] = {}
        for rank_i, name in enumerate(b_preds):
            rrf_scores[name] = rrf_scores.get(name, 0.0) + 1.0 / (60.0 + rank_i + 1.0)
        for rank_i, name in enumerate(n_preds):
            rrf_scores[name] = rrf_scores.get(name, 0.0) + 1.0 / (60.0 + rank_i + 1.0)
        rrf_preds = [name for name, _sc in sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))]

        b_ok = b_preds[:1] == [gold_tool]
        n_ok = n_preds[:1] == [gold_tool]
        if b_ok:
            bm25_top1 += 1
        if n_ok:
            ncm_top1 += 1
        if n_ok and not b_ok:
            ncm_only_wins += 1
        elif b_ok and not n_ok:
            bm25_only_wins += 1

        if gold_tool in b_preds[:3]:
            bm25_top3 += 1
        if gold_tool in n_preds[:3]:
            ncm_top3 += 1
        if rrf_preds[:1] == [gold_tool]:
            rrf_top1 += 1
        if gold_tool in rrf_preds[:3]:
            rrf_top3 += 1

    total = max(1, len(eval_pairs))
    b1 = bm25_top1 / total
    n1 = ncm_top1 / total
    r1 = rrf_top1 / total
    p_mcnemar = _exact_mcnemar_one_sided_pvalue(ncm_only_wins, bm25_only_wins)
    promote = (n1 > b1) and (p_mcnemar < alpha) and (fit_stats["shuffled_spike_ratio"] >= 1.25)
    return {
        "eval_queries": len(eval_pairs),
        "bm25_0b_top1": round(b1, 4),
        "bm25_0b_top3": round(bm25_top3 / total, 4),
        "bm25_coverage": round(bm25_covered / total, 4),
        "ncm_top1": round(n1, 4),
        "ncm_top3": round(ncm_top3 / total, 4),
        "rrf_top1": round(r1, 4),
        "rrf_top3": round(rrf_top3 / total, 4),
        "mcnemar_ncm_wins": ncm_only_wins,
        "mcnemar_bm25_wins": bm25_only_wins,
        "mcnemar_p_value": round(p_mcnemar, 6),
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
    oracle_passed_chosen: bool = True
    rejected_error_kind: str = "oracle_failed"
    chosen_valid_from_initial_prompt: bool = True


class CloverSeedDistiller:
    """`Clover-Seed` curator with Two-Sided Executable Oracle, State-Alignment & Length-Ratio DPO Guards."""

    def __init__(self, *, max_length_ratio: float = 4.0) -> None:
        self.max_length_ratio = float(max_length_ratio)
        self._seen_sft_keys: set[str] = set()
        self._seen_dpo_keys: set[str] = set()
        self.sft_records: list[dict[str, Any]] = []
        self.dpo_records: list[dict[str, Any]] = []
        self.rejected_unverified_count: int = 0
        self.skipped_dpo_guard_count: int = 0

    def ingest(self, attempt: TrajectoryAttempt) -> bool:
        chosen = attempt.chosen_step.strip()
        if (
            not attempt.verified_outcome
            or not attempt.oracle_passed_chosen
            or not attempt.chosen_valid_from_initial_prompt
            or not chosen
        ):
            self.rejected_unverified_count += 1
            return False

        admitted_any = False
        sft_key = hashlib.sha256(
            f"{attempt.goal.strip()}||{'|'.join(attempt.tools_invoked)}||{chosen}".encode("utf-8")
        ).hexdigest()
        if sft_key not in self._seen_sft_keys:
            self._seen_sft_keys.add(sft_key)
            self.sft_records.append(
                {
                    "task_id": attempt.task_id,
                    "prompt": attempt.goal,
                    "completion": chosen,
                    "tools": list(attempt.tools_invoked),
                }
            )
            admitted_any = True

        rejected = attempt.rejected_cycle1_step.strip()
        if rejected:
            min_len = min(len(chosen), len(rejected))
            max_len = max(len(chosen), len(rejected))
            len_ratio = max_len / max(1, min_len)
            if (
                attempt.rejected_error_kind in ALLOWED_DPO_REJECT_KINDS
                and len_ratio <= self.max_length_ratio
                and chosen != rejected
            ):
                dpo_key = hashlib.sha256(
                    f"{attempt.goal.strip()}||{chosen}||{rejected}".encode("utf-8")
                ).hexdigest()
                if dpo_key not in self._seen_dpo_keys:
                    self._seen_dpo_keys.add(dpo_key)
                    self.dpo_records.append(
                        {
                            "task_id": attempt.task_id,
                            "prompt": attempt.goal,
                            "chosen": chosen,
                            "rejected": rejected,
                            "rejected_error_kind": attempt.rejected_error_kind,
                            "length_ratio": round(len_ratio, 3),
                        }
                    )
                    admitted_any = True
            else:
                self.skipped_dpo_guard_count += 1

        return admitted_any

    def export_jsonl_via_ratchet(self, ratchet: SealedCanaryRatchet) -> dict[str, Any]:
        """Promote curated dataset snapshot into `ratchet` only if all sealed canaries stay green."""
        sft_lines = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in self.sft_records)
        dpo_lines = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in self.dpo_records)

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
            "skipped_dpo_guard_count": self.skipped_dpo_guard_count,
        }
