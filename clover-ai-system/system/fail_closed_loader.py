"""Piece 1.2 — Fail-Closed Sensory Converter & Adapter Loader (Zero Random Stubs Forever)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence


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
        return cls(
            converter_id=str(data["converter_id"]),
            sense=str(data["sense"]),
            weights_file=str(data["weights_file"]),
            sha256=str(data["sha256"]).lower().strip(),
            init_loss=float(data["init_loss"]),
            final_val_loss=float(data["final_val_loss"]),
            shuffled_pair_loss=float(data["shuffled_pair_loss"]),
            beats_zero_training_cascade=bool(data["beats_zero_training_cascade"]),
            license=str(data["license"]),
        )


ALLOWED_COMMERCIAL_LICENSES = frozenset({
    "apache-2.0",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc0-1.0",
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
) -> ConverterManifest:
    """Validate all 6 fail-closed gate invariants before allowing a neural converter to load."""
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

    actual_sha = compute_file_sha256(weights_path)
    if actual_sha != m.sha256:
        raise UntrainedConverterError(
            f"SHA-256 mismatch for {m.converter_id!r}: expected {m.sha256}, got {actual_sha}"
        )

    if not (math.isfinite(m.init_loss) and math.isfinite(m.final_val_loss) and m.init_loss > 0):
        raise UntrainedConverterError(f"Invalid loss values in manifest for {m.converter_id!r}")

    reduction = (m.init_loss - m.final_val_loss) / m.init_loss
    if reduction < min_loss_reduction_ratio:
        raise UntrainedConverterError(
            f"Converter {m.converter_id!r} failed convergence gate: "
            f"init_loss={m.init_loss:.4f} -> final_val_loss={m.final_val_loss:.4f} "
            f"(reduction {reduction:.1%} < {min_loss_reduction_ratio:.1%})"
        )

    if m.final_val_loss <= 0 or (m.shuffled_pair_loss / m.final_val_loss) < min_shuffled_spike_ratio:
        raise UntrainedConverterError(
            f"Converter {m.converter_id!r} failed shuffled-pair negative control: "
            f"shuffled_loss={m.shuffled_pair_loss:.4f} vs val_loss={m.final_val_loss:.4f}"
        )

    if require_beats_cascade and not m.beats_zero_training_cascade:
        raise UntrainedConverterError(
            f"Converter {m.converter_id!r} does not beat the 0-training library/tool cascade; "
            f"use the deterministic cascade instead."
        )

    return m
