"""Piece 3 — Sense 1 (`See`): Deterministic Document/UI Components + Fail-Closed OCR Bridge.

Follows Clover's late-2026 Sense-1 boundary:
  1. Digital PDFs -> `0B` deterministic extraction (`pypdf` / optional `PyMuPDF`) guarded by
     a `ToUnicode` CMap mojibake & scanned-page quality gate (`inspect_text_layer_quality_0b`).
     Clean pages cost 0 neural tokens; scanned or corrupt-CMap pages automatically flag
     `NEEDS_OCR_CONVERTER` instead of feeding garbled glyphs to the Coordinator Brain.
  2. Live DOM / Desktop UI -> `0B` HTML interactive parser + Windows `user32` visible-window
     rect enumerator that bind exact `(x1, y1, x2, y2)` targets onto `ExactSymbolTape` (`⟦box:k⟧`).
  3. Raw Screenshots / Scans -> `0B` `PIL` + `numpy` patch-change & ink/edge region detector
     that skips static background tiles before invoking any neural vision converter.
  4. Scanned / Complex Docs -> Pluggable sub-1B/1.2B commercial-safe OCR converter adapter
     (`TeleOCR-1.2B`, `PaddleOCR-VL-1.6`, `MiniCPM-OCR-1.0`) gated via `validate_converter_gate`.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from html.parser import HTMLParser
import io
from pathlib import Path
import re
import sys
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image
from pypdf import PdfReader

from .fail_closed_loader import ConverterManifest, validate_converter_gate
from .symbol_tape import ExactSymbolTape
from .tool_router import ToolSpec


_CID_PATTERN = re.compile(r"\(cid:\d+\)", re.IGNORECASE)
_WORD_PATTERN = re.compile(r"[A-Za-z]{2,}|\d+(?:[.,]\d+)?")


@dataclass(frozen=True)
class PageTextQuality:
    page_index: int
    status: str  # "CLEAN_0B" | "NEEDS_OCR_CONVERTER"
    reason: str
    char_count: int
    mojibake_ratio: float
    word_token_ratio: float


def inspect_text_layer_quality_0b(
    text: str,
    *,
    page_index: int = 0,
    min_chars: int = 24,
    max_mojibake_ratio: float = 0.04,
    min_word_token_ratio: float = 0.30,
) -> PageTextQuality:
    """Audit a PDF page's extracted text layer for scanned emptiness or corrupt `ToUnicode` CMaps."""
    stripped = (text or "").strip()
    if len(stripped) < min_chars:
        return PageTextQuality(
            page_index=page_index,
            status="NEEDS_OCR_CONVERTER",
            reason="empty_or_scanned_page",
            char_count=len(stripped),
            mojibake_ratio=0.0,
            word_token_ratio=0.0,
        )

    cid_hits = sum(len(m.group(0)) for m in _CID_PATTERN.finditer(stripped))
    bad_chars = cid_hits
    non_space = 0
    for ch in stripped:
        if ch.isspace():
            continue
        non_space += 1
        code = ord(ch)
        # Replacement char, Private Use Area (broken font glyph map), or C0/C1 control chars
        if ch == "\ufffd" or (0xE000 <= code <= 0xF8FF) or code < 32 or (0x7F <= code <= 0x9F):
            bad_chars += 1

    mojibake_ratio = bad_chars / max(1, non_space)
    if mojibake_ratio > max_mojibake_ratio:
        return PageTextQuality(
            page_index=page_index,
            status="NEEDS_OCR_CONVERTER",
            reason="corrupt_tounicode_cmap",
            char_count=len(stripped),
            mojibake_ratio=round(mojibake_ratio, 4),
            word_token_ratio=0.0,
        )

    tokens = [tok for tok in stripped.split() if tok]
    valid_words = sum(1 for tok in tokens if _WORD_PATTERN.search(tok))
    word_ratio = valid_words / max(1, len(tokens))
    if len(tokens) >= 8 and word_ratio < min_word_token_ratio:
        return PageTextQuality(
            page_index=page_index,
            status="NEEDS_OCR_CONVERTER",
            reason="garbled_glyph_stream",
            char_count=len(stripped),
            mojibake_ratio=round(mojibake_ratio, 4),
            word_token_ratio=round(word_ratio, 4),
        )

    return PageTextQuality(
        page_index=page_index,
        status="CLEAN_0B",
        reason="verified_digital_text_layer",
        char_count=len(stripped),
        mojibake_ratio=round(mojibake_ratio, 4),
        word_token_ratio=round(word_ratio, 4),
    )


class VisionConverterAdapter:
    """Fail-closed adapter for sub-1B/1.2B OCR converters (`TeleOCR`, `PaddleOCR-VL-1.6`, etc.)."""

    def __init__(
        self,
        manifest_path: str | Path,
        predict_fn: Callable[[bytes | Path, int], str],
    ) -> None:
        self.manifest: ConverterManifest = validate_converter_gate(Path(manifest_path))
        self._predict_fn = predict_fn

    def ocr_page(self, source: bytes | Path, page_index: int) -> str:
        return self._predict_fn(source, page_index)


def extract_pdf_with_mojibake_gate_0b(
    pdf_source: bytes | str | Path,
    *,
    tape: ExactSymbolTape | None = None,
    ocr_converter: VisionConverterAdapter | None = None,
    min_chars_per_page: int = 24,
) -> dict[str, Any]:
    """Extract PDF pages at `0B` cost and route only corrupt/scanned pages to `ocr_converter`."""
    raw_bytes: bytes
    source_ref: bytes | Path
    if isinstance(pdf_source, (str, Path)):
        path = Path(pdf_source)
        raw_bytes = path.read_bytes()
        source_ref = path
    else:
        raw_bytes = pdf_source
        source_ref = raw_bytes

    reader = PdfReader(io.BytesIO(raw_bytes))
    pages_out: list[dict[str, Any]] = []
    clean_count = 0
    ocr_routed_count = 0
    unresolved_ocr_pages: list[int] = []

    for idx, page in enumerate(reader.pages):
        raw_text = page.extract_text() or ""
        quality = inspect_text_layer_quality_0b(
            raw_text, page_index=idx, min_chars=min_chars_per_page
        )
        final_text = raw_text.strip()
        engine_used = "pypdf_0b"

        if quality.status == "CLEAN_0B":
            clean_count += 1
        else:
            if ocr_converter is not None:
                final_text = ocr_converter.ocr_page(source_ref, idx).strip()
                engine_used = f"converter:{ocr_converter.manifest.converter_id}"
                ocr_routed_count += 1
            else:
                unresolved_ocr_pages.append(idx)
                engine_used = "blocked_needs_ocr_converter"

        if tape is not None and final_text:
            final_text = tape.encode_text(final_text)

        pages_out.append(
            {
                "page_index": idx,
                "quality_status": quality.status,
                "quality_reason": quality.reason,
                "mojibake_ratio": quality.mojibake_ratio,
                "engine_used": engine_used,
                "text": final_text,
            }
        )

    return {
        "page_count": len(pages_out),
        "clean_0b_pages": clean_count,
        "ocr_converter_pages": ocr_routed_count,
        "unresolved_ocr_pages": unresolved_ocr_pages,
        "pages": pages_out,
    }


class _InteractiveDOMParser(HTMLParser):
    _INTERACTIVE_TAGS = {"button", "a", "input", "select", "textarea", "summary"}

    def __init__(self) -> None:
        super().__init__()
        self.items: list[dict[str, Any]] = []
        self._active: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        role = attr_map.get("role", "").lower()
        is_interactive = (
            tag.lower() in self._INTERACTIVE_TAGS
            or role in {"button", "link", "menuitem", "tab", "checkbox", "textbox"}
            or "onclick" in attr_map
            or "data-bbox" in attr_map
        )
        if not is_interactive:
            return

        bbox = _parse_bbox_attr(attr_map.get("data-bbox", ""))
        item = {
            "tag": tag.lower(),
            "id": attr_map.get("id", ""),
            "role": role or tag.lower(),
            "aria_label": attr_map.get("aria-label", "") or attr_map.get("placeholder", ""),
            "href": attr_map.get("href", ""),
            "bbox": bbox,
            "text_parts": [],
        }
        if tag.lower() == "input":
            label = item["aria_label"] or attr_map.get("value", "") or attr_map.get("name", "input")
            item["label"] = label.strip()
            del item["text_parts"]
            self.items.append(item)
        else:
            self._active = item

    def handle_data(self, data: str) -> None:
        if self._active is not None:
            self._active["text_parts"].append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._active is not None and tag.lower() == self._active["tag"]:
            joined = " ".join("".join(self._active.pop("text_parts")).split())
            self._active["label"] = joined or self._active["aria_label"] or self._active["id"] or tag.lower()
            self.items.append(self._active)
            self._active = None


def _parse_bbox_attr(raw: str) -> tuple[int, int, int, int] | None:
    if not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        return None
    try:
        x1, y1, x2, y2 = (int(float(p)) for p in parts)
        return (x1, y1, x2, y2)
    except ValueError:
        return None


def parse_html_interactive_tree_0b(
    html_text: str,
    *,
    tape: ExactSymbolTape | None = None,
) -> list[dict[str, Any]]:
    """Extract interactive DOM controls at `0B` cost and bind exact `⟦box:k⟧` handles."""
    parser = _InteractiveDOMParser()
    parser.feed(html_text)
    elements: list[dict[str, Any]] = []
    for idx, item in enumerate(parser.items):
        bbox = item["bbox"]
        box_token: str | None = None
        if bbox is not None and tape is not None:
            x1, y1, x2, y2 = bbox
            box_token = tape.register_box(
                x1,
                y1,
                max(0, x2 - x1),
                max(0, y2 - y1),
                label=item["label"],
                source=f"dom:{item['tag']}#{item['id'] or idx}",
            )
        elements.append(
            {
                "index": idx,
                "tag": item["tag"],
                "id": item["id"],
                "role": item["role"],
                "label": item["label"],
                "href": item["href"],
                "bbox": bbox,
                "box_handle": box_token,
            }
        )
    return elements


def list_windows_desktop_rects_0b(
    *,
    tape: ExactSymbolTape | None = None,
    max_windows: int = 32,
) -> list[dict[str, Any]]:
    """Enumerate visible top-level OS windows + exact screen rects on Windows (`0B` `user32`)."""
    if sys.platform != "win32":
        return []

    user32 = ctypes.windll.user32

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    results: list[dict[str, Any]] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if len(results) >= max_windows:
            return False
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True
        rect = RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
        if width <= 8 or height <= 8:
            return True
        bbox = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
        handle = (
            tape.register_box(
                int(rect.left),
                int(rect.top),
                width,
                height,
                label=title,
                source="win32:user32",
            )
            if tape is not None
            else None
        )
        results.append(
            {
                "hwnd": int(hwnd),
                "title": title,
                "bbox": bbox,
                "width": width,
                "height": height,
                "box_handle": handle,
            }
        )
        return True

    enum_cb = WNDENUMPROC(_callback)
    user32.EnumWindows(enum_cb, 0)
    return results


def detect_visual_regions_0b(
    current_image: Image.Image | np.ndarray,
    *,
    previous_image: Image.Image | np.ndarray | None = None,
    patch_size: int = 16,
    diff_threshold: float = 12.0,
    tape: ExactSymbolTape | None = None,
) -> dict[str, Any]:
    """`0B` patch-grid ink/edge or temporal frame-diff region finder (`PIL` + `numpy`).

    Skips static background patches and merges active cells via 4-connected BFS into
    bounding boxes (`⟦box:k⟧`) so neural vision only crops active regions.
    """
    cur = _to_gray_float(current_image)
    h, w = cur.shape
    gh = max(1, h // patch_size)
    gw = max(1, w // patch_size)
    cropped = cur[: gh * patch_size, : gw * patch_size]
    blocks = cropped.reshape(gh, patch_size, gw, patch_size).transpose(0, 2, 1, 3)

    if previous_image is not None:
        prev = _to_gray_float(previous_image)[: gh * patch_size, : gw * patch_size]
        prev_blocks = prev.reshape(gh, patch_size, gw, patch_size).transpose(0, 2, 1, 3)
        scores = np.mean(np.abs(blocks - prev_blocks), axis=(2, 3))
        mode = "temporal_frame_diff"
    else:
        # Spatial contrast / ink salience inside each patch relative to global median background
        bg_level = float(np.median(cropped))
        contrast = np.std(blocks, axis=(2, 3))
        deviation = np.mean(np.abs(blocks - bg_level), axis=(2, 3))
        scores = np.maximum(contrast, 0.5 * deviation)
        mode = "spatial_ink_salience"

    active_mask = scores >= diff_threshold
    visited = np.zeros_like(active_mask, dtype=bool)
    regions: list[dict[str, Any]] = []

    for r in range(gh):
        for c in range(gw):
            if not active_mask[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            min_r = max_r = r
            min_c = max_c = c
            patch_count = 0
            peak_score = 0.0
            while stack:
                cr, cc = stack.pop()
                patch_count += 1
                peak_score = max(peak_score, float(scores[cr, cc]))
                min_r = min(min_r, cr)
                max_r = max(max_r, cr)
                min_c = min(min_c, cc)
                max_c = max(max_c, cc)
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < gh and 0 <= nc < gw and active_mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        stack.append((nr, nc))

            x1 = int(min_c * patch_size)
            y1 = int(min_r * patch_size)
            x2 = int(min(w, (max_c + 1) * patch_size))
            y2 = int(min(h, (max_r + 1) * patch_size))
            bbox = (x1, y1, x2, y2)
            handle = (
                tape.register_box(
                    x1,
                    y1,
                    x2 - x1,
                    y2 - y1,
                    label=f"visual_region_{len(regions)}",
                    source=f"see:{mode}",
                )
                if tape is not None
                else None
            )
            regions.append(
                {
                    "bbox": bbox,
                    "patch_count": patch_count,
                    "peak_score": round(peak_score, 3),
                    "box_handle": handle,
                }
            )

    total_patches = int(gh * gw)
    active_patches = int(np.sum(active_mask))
    return {
        "mode": mode,
        "image_size": (w, h),
        "total_patches": total_patches,
        "active_patches": active_patches,
        "skipped_patch_ratio": round(1.0 - (active_patches / max(1, total_patches)), 4),
        "regions": regions,
    }


def _to_gray_float(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("L"), dtype=np.float32)
    else:
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
    return arr


def build_see_tool_specs(tape: ExactSymbolTape | None = None) -> list[ToolSpec]:
    """Register Sense-1 (`See`) `0B` components as schema-checked `ToolSpec`s."""
    return [
        ToolSpec(
            name="see_pdf_document_0b",
            description="Extract digital PDF pages deterministically at 0B cost with ToUnicode mojibake and scanned-page detection.",
            input_schema={
                "type": "object",
                "properties": {"pdf_path": {"type": "string"}},
                "required": ["pdf_path"],
                "additionalProperties": False,
            },
            handler=lambda args: extract_pdf_with_mojibake_gate_0b(args["pdf_path"], tape=tape),
            tags=("pdf", "document", "ocr", "read", "page", "extract"),
        ),
        ToolSpec(
            name="see_html_ui_boxes_0b",
            description="Parse HTML DOM interactive buttons, inputs, and links into exact bounding-box handles on the Symbol Tape.",
            input_schema={
                "type": "object",
                "properties": {"html": {"type": "string"}},
                "required": ["html"],
                "additionalProperties": False,
            },
            handler=lambda args: parse_html_interactive_tree_0b(args["html"], tape=tape),
            tags=("html", "dom", "ui", "button", "click", "bbox"),
        ),
        ToolSpec(
            name="see_desktop_windows_0b",
            description="List visible desktop OS windows and exact screen bounding-box coordinates on Windows.",
            input_schema={
                "type": "object",
                "properties": {"max_windows": {"type": "integer"}},
                "required": [],
                "additionalProperties": False,
            },
            handler=lambda args: list_windows_desktop_rects_0b(
                tape=tape, max_windows=int(args.get("max_windows", 16))
            ),
            tags=("desktop", "window", "screen", "gui", "bbox"),
        ),
    ]
