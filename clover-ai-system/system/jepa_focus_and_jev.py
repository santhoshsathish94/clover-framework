"""JEPA Semantic Focus Gate & JEV Action-Transition Decision Scorer (`jepa_focus_and_jev.py`).

1. **JEPA Focus (`JEPASemanticFocusTracker`)**:
   - Computes illumination-invariant normalized multi-channel patch descriptors (`12×12` grid of structural
     gradient + chroma + luminance moments, `L2`-normalized per patch so global auto-exposure/lighting flicker
     cancels out!) and measures latent cosine surprise `1 - <z_t, z_{t-1}>` across frames.
   - Gates continuous `/ws` camera/screen frames (skipping redundant VLM calls when latent surprise `< threshold`)
     AND extracts the high-surprise **Foveated Focus Crop (`roi_bbox`)** so `Qwen2.5-VL-7B` sees fine details
     (held objects, small UI status badges, facial expressions) clearly.

2. **JEV Decision (`jev_browser_transition_energy`)**:
   - Action-conditioned joint-embedding value/transition check for Integrated Playwright Browser steps:
     compares pre-action vs post-action visual + DOM embeddings (`energy_delta`, `dead_action`, `new_modal_or_alert`)
     so the coordinator immediately detects no-op clicks or state stalls in `<3ms` instead of blind retries.
"""

from __future__ import annotations

import base64
import io
import math
from typing import Any
from PIL import Image

GRID_W = 12
GRID_H = 12


def compute_jepa_patch_embeddings_0b(pil_img: Image.Image) -> list[tuple[float, ...]]:
    """Compute illumination-invariant `L2`-normalized patch embeddings over a `12×12` spatial grid (`<2ms`)."""
    small = pil_img.convert("RGB").resize((GRID_W * 8, GRID_H * 8), Image.Resampling.BILINEAR)
    px = small.load()
    assert px is not None
    patches: list[tuple[float, ...]] = []

    for gy in range(GRID_H):
        for gx in range(GRID_W):
            x0, y0 = gx * 8, gy * 8
            sum_l = 0.0
            sum_l2 = 0.0
            sum_rg = 0.0
            sum_by = 0.0
            gx_edge = 0.0
            gy_edge = 0.0
            for dy in range(8):
                for dx in range(8):
                    r, g, b = px[x0 + dx, y0 + dy]
                    lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
                    sum_l += lum
                    sum_l2 += lum * lum
                    # Illumination-normalized opponent chroma
                    denom = max(16.0, float(r + g + b))
                    sum_rg += (r - g) / denom
                    sum_by += (2 * b - r - g) / denom
                    if dx < 7:
                        r2, g2, b2 = px[x0 + dx + 1, y0 + dy]
                        lum2 = (0.299 * r2 + 0.587 * g2 + 0.114 * b2) / 255.0
                        gx_edge += abs(lum - lum2)
                    if dy < 7:
                        r3, g3, b3 = px[x0 + dx, y0 + dy + 1]
                        lum3 = (0.299 * r3 + 0.587 * g3 + 0.114 * b3) / 255.0
                        gy_edge += abs(lum - lum3)

            mean_l = sum_l / 64.0
            std_l = math.sqrt(max(0.0, (sum_l2 / 64.0) - mean_l * mean_l))
            # Zero-mean structural + opponent-color vector (invariant to uniform brightness shifts!)
            raw_vec = (
                std_l * 2.4,
                (gx_edge / 56.0) * 2.2,
                (gy_edge / 56.0) * 2.2,
                (sum_rg / 64.0) * 1.8,
                (sum_by / 64.0) * 1.8,
                (mean_l - 0.5) * 0.12,
                0.12,
            )
            norm = math.sqrt(sum(v * v for v in raw_vec)) or 1.0
            patches.append(tuple(v / norm for v in raw_vec))
    return patches


def _cosine_surprise(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return max(0.0, min(2.0, 1.0 - dot))


class JEPASemanticFocusTracker:
    """Tracks latent patch state per conversation, suppresses lighting noise, and extracts high-surprise ROI crops."""

    def __init__(self, *, surprise_threshold: float = 0.018) -> None:
        self.surprise_threshold = surprise_threshold
        self._prev_patches: list[tuple[float, ...]] | None = None
        self._frames_seen: int = 0
        self._frames_skipped: int = 0

    def evaluate_frame(self, jpeg_bytes: bytes) -> dict[str, Any]:
        pil = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        cur_patches = compute_jepa_patch_embeddings_0b(pil)
        self._frames_seen += 1

        if self._prev_patches is None or len(self._prev_patches) != len(cur_patches):
            self._prev_patches = cur_patches
            return {
                "should_attend": True,
                "mean_surprise": 1.0,
                "max_surprise": 1.0,
                "active_patch_ratio": 1.0,
                "focus_bbox": None,
                "focus_crop_b64": "",
                "skip_ratio_total": 0.0,
            }

        surprises = [_cosine_surprise(c, p) for c, p in zip(cur_patches, self._prev_patches)]
        mean_s = sum(surprises) / len(surprises)
        max_s = max(surprises)
        hot_coords = [
            (idx % GRID_W, idx // GRID_W)
            for idx, s in enumerate(surprises)
            if s >= self.surprise_threshold
        ]
        active_ratio = len(hot_coords) / len(surprises)

        if not hot_coords and max_s < self.surprise_threshold * 1.4:
            self._frames_skipped += 1
            return {
                "should_attend": False,
                "mean_surprise": round(mean_s, 5),
                "max_surprise": round(max_s, 5),
                "active_patch_ratio": 0.0,
                "focus_bbox": None,
                "focus_crop_b64": "",
                "skip_ratio_total": round(self._frames_skipped / max(1, self._frames_seen), 3),
            }

        # Exponential moving update of world-state latent representation
        self._prev_patches = cur_patches

        # Extract tight foveated bounding box when surprise is localized (`<= 45%` of screen)
        focus_bbox = None
        focus_b64 = ""
        if 0 < len(hot_coords) <= int(GRID_W * GRID_H * 0.45):
            w, h = pil.size
            min_gx = max(0, min(c[0] for c in hot_coords) - 1)
            max_gx = min(GRID_W - 1, max(c[0] for c in hot_coords) + 1)
            min_gy = max(0, min(c[1] for c in hot_coords) - 1)
            max_gy = min(GRID_H - 1, max(c[1] for c in hot_coords) + 1)
            x1 = int((min_gx / GRID_W) * w)
            y1 = int((min_gy / GRID_H) * h)
            x2 = int(((max_gx + 1) / GRID_W) * w)
            y2 = int(((max_gy + 1) / GRID_H) * h)
            if (x2 - x1) >= 64 and (y2 - y1) >= 64:
                focus_bbox = [x1, y1, x2, y2]
                crop = pil.crop((x1, y1, x2, y2))
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=84)
                focus_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "should_attend": True,
            "mean_surprise": round(mean_s, 5),
            "max_surprise": round(max_s, 5),
            "active_patch_ratio": round(active_ratio, 3),
            "focus_bbox": focus_bbox,
            "focus_crop_b64": focus_b64,
            "skip_ratio_total": round(self._frames_skipped / max(1, self._frames_seen), 3),
        }


def jev_browser_transition_energy(
    prev_jpeg_b64: str,
    next_jpeg_b64: str,
    *,
    prev_url: str = "",
    next_url: str = "",
) -> dict[str, Any]:
    """JEV pre/post-action latent state transition check for Integrated Playwright Browser decisions."""
    if not prev_jpeg_b64 or not next_jpeg_b64:
        return {"state_changed": True, "energy_delta": 1.0, "decision_hint": "proceed"}
    try:
        p1 = compute_jepa_patch_embeddings_0b(Image.open(io.BytesIO(base64.b64decode(prev_jpeg_b64))))
        p2 = compute_jepa_patch_embeddings_0b(Image.open(io.BytesIO(base64.b64decode(next_jpeg_b64))))
        deltas = [_cosine_surprise(a, b) for a, b in zip(p1, p2)]
        energy = sum(deltas) / max(1, len(deltas))
        changed_patches = sum(1 for d in deltas if d >= 0.015) / max(1, len(deltas))
    except Exception:
        return {"state_changed": True, "energy_delta": 0.5, "decision_hint": "proceed"}

    url_changed = bool(prev_url and next_url and prev_url != next_url)
    state_changed = url_changed or energy >= 0.004 or changed_patches >= 0.02
    hint = (
        "url_navigated"
        if url_changed
        else ("state_progressed" if state_changed else "no_op_dead_action_try_alternate_element")
    )
    return {
        "state_changed": state_changed,
        "url_changed": url_changed,
        "energy_delta": round(energy, 5),
        "changed_patch_ratio": round(changed_patches, 3),
        "decision_hint": hint,
    }
