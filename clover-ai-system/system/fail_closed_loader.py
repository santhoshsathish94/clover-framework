"""Piece 1.2 — Fail-Closed Sensory Converter & Adapter Loader (Zero Random Stubs Forever)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


class UntrainedConverterError(RuntimeError):
    """Raised whenever a converter/adapter lacks verified trained weights or fails its gate."""


@dataclasses.dataclass(frozen=True)
class ConverterManifest:
    converter_id: str
    sense: str
    weights_file: str
    sha256: str
    init_loss: float
    final_val_loss: float
    shuffled_pair_loss: float
    beats_zero_training_cascade: bool
    license: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConverterManifest":
        required = (
            "converter_id",
            "sense",
            "weights_file",
            "sha256",
            "init_loss",
            "final_val_loss",
            "shuffled_pair_loss",
            "beats_zero_training_cascade",
            "license",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise UntrainedConverterError(f"Converter manifest missing required fields: {missing}")

        raw_beats = data["beats_zero_training_cascade"]
        if not isinstance(raw_beats, (bool, np.bool_)):
            raise UntrainedConverterError(
                f"beats_zero_training_cascade must be a strict boolean, got {type(raw_beats).__name__}: {raw_beats!r}"
            )

        def _strict_finite_float(field_name: str) -> float:
            raw_v = data[field_name]
            if isinstance(raw_v, (bool, np.bool_)) or not isinstance(raw_v, (int, float, np.integer, np.floating)):
                raise UntrainedConverterError(
                    f"{field_name} must be a finite number, got {type(raw_v).__name__}: {raw_v!r}"
                )
            fval = float(raw_v)
            if not math.isfinite(fval):
                raise UntrainedConverterError(f"{field_name} must be finite, got {fval!r}")
            return fval

        return cls(
            converter_id=str(data["converter_id"]),
            sense=str(data["sense"]),
            weights_file=str(data["weights_file"]),
            sha256=str(data["sha256"]).lower().strip(),
            init_loss=_strict_finite_float("init_loss"),
            final_val_loss=_strict_finite_float("final_val_loss"),
            shuffled_pair_loss=_strict_finite_float("shuffled_pair_loss"),
            beats_zero_training_cascade=bool(raw_beats),
            license=str(data["license"]),
        )


ALLOWED_COMMERCIAL_LICENSES = frozenset({
    "apache-2.0",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc0-1.0",
    "cc-by-4.0",
    "isc",
})


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_non_degenerate_weights(values: Sequence[float]) -> None:
    """Reject all-zero, NaN/Inf, or constant tensors immediately."""
    if not values:
        raise UntrainedConverterError("Weight buffer is empty")
    n = len(values)
    total = 0.0
    for v in values:
        if not math.isfinite(v):
            raise UntrainedConverterError("Weight buffer contains NaN or Inf")
        total += v
    mean = total / n
    var = sum((v - mean) ** 2 for v in values) / n
    if var < 1e-12:
        raise UntrainedConverterError(f"Degenerate near-constant weight tensor (var={var:.3e})")


def validate_converter_gate(
    manifest_path: Path,
    *,
    min_loss_reduction_ratio: float = 0.20,
    min_shuffled_spike_ratio: float = 1.25,
    require_beats_cascade: bool = True,
    require_commercial_license: bool = True,
    weight_sample: Sequence[float] | None = None,
    canary_eval_fn: Callable[[Path], bool] | None = None,
) -> ConverterManifest:
    """Validate fail-closed gate invariants + byte/tensor non-degeneracy + optional live canary."""
    if not manifest_path.is_file():
        raise UntrainedConverterError(f"Missing converter manifest: {manifest_path}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    m = ConverterManifest.from_dict(raw)

    if require_commercial_license and m.license.lower().strip() not in ALLOWED_COMMERCIAL_LICENSES:
        raise UntrainedConverterError(
            f"Converter {m.converter_id!r} has disallowed license {m.license!r}; "
            f"allowed: {sorted(ALLOWED_COMMERCIAL_LICENSES)}"
        )

    weights_path = (manifest_path.parent / m.weights_file).resolve()
    if not weights_path.is_file():
        raise UntrainedConverterError(f"Missing converter weights file: {weights_path}")

    with weights_path.open("rb") as wf:
        head_bytes = wf.read(65536)
    if len(head_bytes) < 16 or len(set(head_bytes)) < 2:
        raise UntrainedConverterError(
            f"Degenerate or constant weight file on disk for {m.converter_id!r} ({len(head_bytes)} bytes)"
        )

    if weight_sample is not None:
        verify_non_degenerate_weights(weight_sample)

    actual_sha = compute_file_sha256(weights_path)
    if actual_sha != m.sha256:
        raise UntrainedConverterError(
            f"SHA-256 mismatch for {m.converter_id!r}: expected {m.sha256}, got {actual_sha}"
        )

    if not (
        math.isfinite(m.init_loss)
        and math.isfinite(m.final_val_loss)
        and math.isfinite(m.shuffled_pair_loss)
        and m.init_loss > 0
        and m.final_val_loss > 0
    ):
        raise UntrainedConverterError(f"Invalid loss values in manifest for {m.converter_id!r}")

    reduction = (m.init_loss - m.final_val_loss) / m.init_loss
    if reduction < min_loss_reduction_ratio:
        raise UntrainedConverterError(
            f"Converter {m.converter_id!r} failed convergence gate: "
            f"init_loss={m.init_loss:.4f} -> final_val_loss={m.final_val_loss:.4f} "
            f"(reduction {reduction:.1%} < {min_loss_reduction_ratio:.1%})"
        )

    spike_ratio = m.shuffled_pair_loss / m.final_val_loss
    if not math.isfinite(spike_ratio) or spike_ratio < min_shuffled_spike_ratio:
        raise UntrainedConverterError(
            f"Converter {m.converter_id!r} failed shuffled-pair negative control: "
            f"shuffled_loss={m.shuffled_pair_loss:.4f} vs val_loss={m.final_val_loss:.4f}"
        )

    if require_beats_cascade and not m.beats_zero_training_cascade:
        raise UntrainedConverterError(
            f"Converter {m.converter_id!r} does not beat the 0-training library/tool cascade; "
            f"use the deterministic cascade instead."
        )

    if canary_eval_fn is not None and not bool(canary_eval_fn(weights_path)):
        raise UntrainedConverterError(
            f"Converter {m.converter_id!r} failed live in-process canary evaluation"
        )

    return m
