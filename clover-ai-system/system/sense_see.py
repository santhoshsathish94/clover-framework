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
import unicodedata

import numpy as np
from PIL import Image
from pypdf import PdfReader

from .fail_closed_loader import ConverterManifest, validate_converter_gate
from .symbol_tape import ExactSymbolTape
from .tool_router import ToolSpec


_CID_PATTERN = re.compile(r"\(cid:\d+\)", re.IGNORECASE)
_UTF8_LATIN1_MOJIBAKE_RE = re.compile(
    r"(?:Ã[\x80-\xbf©¨ª«¬®¯±²³´µ¶·¸¹º»¼½¾¿]|â€[™œ˜“”–—¦]|Â[\xa0-\xbf]|Ð[\x90-\xbf]|à[\xa4-\xa5])"
)
_ASCII_VOWELS = frozenset("aeiouyAEIOUY")


def _token_has_word_or_number(tok: str) -> bool:
    alnum_count = 0
    for ch in tok:
        cat0 = unicodedata.category(ch)[0]
        if cat0 in ("L", "M", "N"):
            alnum_count += 1
            if cat0 == "L" and ord(ch) >= 0x2E80:
                return True  # Single CJK character is a valid word
    return alnum_count >= 2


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
    utf8_latin1_hits = sum(len(m.group(0)) for m in _UTF8_LATIN1_MOJIBAKE_RE.finditer(stripped))
    bad_chars = cid_hits + utf8_latin1_hits
    non_space = 0
    ascii_letters = 0
    ascii_vowels = 0
    for ch in stripped:
        if ch.isspace():
            continue
        non_space += 1
        code = ord(ch)
        if ch == "\ufffd" or (0xE000 <= code <= 0xF8FF) or code < 32 or (0x7F <= code <= 0x9F):
            bad_chars += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            ascii_letters += 1
            if ch in _ASCII_VOWELS:
                ascii_vowels += 1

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

    # Detect Caesar-shifted / scrambled Latin subset-font CMaps ("Wkh txlfn eurzq...")
    if ascii_letters >= 24 and (ascii_vowels / ascii_letters) < 0.20:
        return PageTextQuality(
            page_index=page_index,
            status="NEEDS_OCR_CONVERTER",
            reason="shifted_or_scrambled_cmap",
            char_count=len(stripped),
            mojibake_ratio=round(mojibake_ratio, 4),
            word_token_ratio=0.0,
        )

    tokens = [tok for tok in stripped.split() if tok]
    valid_words = sum(1 for tok in tokens if _token_has_word_or_number(tok))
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
                # Never feed garbled/corrupt PDF glyph streams to the Coordinator Brain
                final_text = ""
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
    _VOID_TAGS = frozenset(
        {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    )
    _HIDDEN_STYLE_RE = re.compile(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", re.IGNORECASE)

    def __init__(self) -> None:
        super().__init__()
        self.items: list[dict[str, Any]] = []
        self._stack: list[dict[str, Any]] = []
        self._hidden_stack: list[str] = []

    def _is_hidden_attrs(self, tag_l: str, attr_map: dict[str, str]) -> bool:
        if "hidden" in attr_map or attr_map.get("aria-hidden", "").lower() == "true":
            return True
        if tag_l == "input" and attr_map.get("type", "").lower() == "hidden":
            return True
        style = attr_map.get("style", "")
        if style and self._HIDDEN_STYLE_RE.search(style):
            return True
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if self._hidden_stack:
            if tag_l not in self._VOID_TAGS:
                self._hidden_stack.append(tag_l)
            return
        if self._is_hidden_attrs(tag_l, attr_map):
            if tag_l not in self._VOID_TAGS:
                self._hidden_stack.append(tag_l)
            return

        role = attr_map.get("role", "").lower()
        is_interactive = (
            tag_l in self._INTERACTIVE_TAGS
            or role in {"button", "link", "menuitem", "tab", "checkbox", "textbox"}
            or "onclick" in attr_map
            or "data-bbox" in attr_map
        )
        if not is_interactive:
            return

        bbox = _parse_bbox_attr(attr_map.get("data-bbox", ""))
        item = {
            "tag": tag_l,
            "id": attr_map.get("id", ""),
            "role": role or tag_l,
            "aria_label": attr_map.get("aria-label", "") or attr_map.get("placeholder", ""),
            "href": attr_map.get("href", ""),
            "bbox": bbox,
            "text_parts": [],
        }
        if tag_l == "input":
            inp_type = attr_map.get("type", "text").lower()
            val_label = attr_map.get("value", "") if inp_type in ("button", "submit", "reset") else ""
            label = item["aria_label"] or val_label or attr_map.get("name", "") or "input"
            item["label"] = label.strip()
            del item["text_parts"]
            self.items.append(item)
        else:
            self._stack.append(item)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if self._hidden_stack or self._is_hidden_attrs(tag_l, attr_map):
            return
        if tag_l == "input":
            self.handle_starttag(tag, attrs)

    def handle_data(self, data: str) -> None:
        if self._hidden_stack:
            return
        if self._stack:
            self._stack[-1]["text_parts"].append(data)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if self._hidden_stack:
            for pos in range(len(self._hidden_stack) - 1, -1, -1):
                if self._hidden_stack[pos] == tag_l:
                    del self._hidden_stack[pos:]
                    break
            return

        for pos in range(len(self._stack) - 1, -1, -1):
            if self._stack[pos]["tag"] == tag_l:
                closed = self._stack.pop(pos)
                joined = " ".join("".join(closed.pop("text_parts")).split())
                closed["label"] = joined or closed["aria_label"] or closed["id"] or tag_l
                self.items.append(closed)
                break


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
    """Enumerate visible, non-minimized, non-cloaked OS windows in physical pixels (`0B` Win32/DWM)."""
    if sys.platform != "win32":
        return []

    user32 = ctypes.windll.user32
    dwmapi = getattr(ctypes.windll, "dwmapi", None)

    # Request Per-Monitor v2 DPI awareness (-4) so coordinates are unscaled physical screen pixels
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    DWMWA_EXTENDED_FRAME_BOUNDS = 9
    DWMWA_CLOAKED = 14

    results: list[dict[str, Any]] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if len(results) >= max_windows:
            return False
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        if dwmapi is not None:
            cloaked = ctypes.c_int(0)
            hr_c = dwmapi.DwmGetWindowAttribute(
                ctypes.c_void_p(hwnd),
                DWMWA_CLOAKED,
                ctypes.byref(cloaked),
                ctypes.sizeof(cloaked),
            )
            if hr_c == 0 and cloaked.value != 0:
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
        got_dwm = False
        if dwmapi is not None:
            hr_b = dwmapi.DwmGetWindowAttribute(
                ctypes.c_void_p(hwnd),
                DWMWA_EXTENDED_FRAME_BOUNDS,
                ctypes.byref(rect),
                ctypes.sizeof(rect),
            )
            got_dwm = hr_b == 0
        if not got_dwm and not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True

        # Reject off-screen parked windows (e.g. <= -16000)
        if rect.left <= -16000 or rect.top <= -16000:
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
                is_full_window=True,
                source="win32:dwm_physical",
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
    """`0B` patch-grid ink/edge or temporal frame-diff region finder (`PIL` + `numpy`)."""
    if patch_size < 1:
        raise ValueError("patch_size must be >= 1")
    cur = _to_gray_float(current_image)
    h, w = cur.shape
    if h == 0 or w == 0:
        return {
            "mode": "empty",
            "image_size": (w, h),
            "total_patches": 0,
            "active_patches": 0,
            "skipped_patch_ratio": 1.0,
            "regions": [],
        }

    gh = (h + patch_size - 1) // patch_size
    gw = (w + patch_size - 1) // patch_size
    pad_h = gh * patch_size - h
    pad_w = gw * patch_size - w
    padded_cur = np.pad(cur, ((0, pad_h), (0, pad_w)), mode="edge")
    blocks = padded_cur.reshape(gh, patch_size, gw, patch_size).transpose(0, 2, 1, 3)

    if previous_image is not None:
        prev_raw = _to_gray_float(previous_image)
        if prev_raw.shape != (h, w):
            raise ValueError(f"Frame shape mismatch: current={(h, w)} vs previous={prev_raw.shape}")
        padded_prev = np.pad(prev_raw, ((0, pad_h), (0, pad_w)), mode="edge")
        prev_blocks = padded_prev.reshape(gh, patch_size, gw, patch_size).transpose(0, 2, 1, 3)
        scores = np.mean(np.abs(blocks - prev_blocks), axis=(2, 3))
        mode = "temporal_frame_diff"
    else:
        bg_level = float(np.median(cur))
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
