"""Verification & benchmark suite for Piece 3: Sense 1 (`See`) Components + OCR Gate."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

SYS_ROOT = Path(__file__).resolve().parents[2]
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))

from system.sense_see import (
    VisionConverterAdapter,
    detect_visual_regions_0b,
    extract_pdf_with_mojibake_gate_0b,
    inspect_text_layer_quality_0b,
    list_windows_desktop_rects_0b,
    parse_html_interactive_tree_0b,
)
from system.symbol_tape import ExactSymbolTape


def _build_single_page_pdf(text: str | None) -> bytes:
    """Create a real valid PDF in memory with optional `/Contents` text stream."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    if text is not None:
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})}
        )
        page[NameObject("/Resources")] = resources
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1", errors="replace"))
        page[NameObject("/Contents")] = stream

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestPiece3SenseSee(unittest.TestCase):
    def test_tounicode_mojibake_and_scanned_quality_gate(self) -> None:
        clean = inspect_text_layer_quality_0b(
            "Invoice INV-2026-9981 total amount USD 48,120.50 payable within 30 days."
        )
        self.assertEqual(clean.status, "CLEAN_0B")

        scanned = inspect_text_layer_quality_0b("   ")
        self.assertEqual(scanned.status, "NEEDS_OCR_CONVERTER")
        self.assertEqual(scanned.reason, "empty_or_scanned_page")

        corrupt_cid = inspect_text_layer_quality_0b(
            "(cid:12)(cid:44)(cid:89) \ufffd\ufffd\ue012 Invoice total \ue014\ue015"
        )
        self.assertEqual(corrupt_cid.status, "NEEDS_OCR_CONVERTER")
        self.assertEqual(corrupt_cid.reason, "corrupt_tounicode_cmap")

        garbled_single_chars = inspect_text_layer_quality_0b(
            "@ # $ % ^ & * ~ ! ? + = / | ; : , . - _"
        )
        self.assertEqual(garbled_single_chars.status, "NEEDS_OCR_CONVERTER")
        self.assertEqual(garbled_single_chars.reason, "garbled_glyph_stream")

    def test_pdf_0b_extraction_and_fail_closed_ocr_fallback(self) -> None:
        clean_pdf = _build_single_page_pdf(
            "Quarterly Revenue Report: Contract 0x9fa83b12ef0041cc90b1 settled for $12,450.00."
        )
        tape = ExactSymbolTape()
        res_clean = extract_pdf_with_mojibake_gate_0b(clean_pdf, tape=tape)
        self.assertEqual(res_clean["clean_0b_pages"], 1)
        self.assertEqual(res_clean["unresolved_ocr_pages"], [])
        self.assertIn("⟦lit:0⟧", res_clean["pages"][0]["text"])
        self.assertEqual(
            tape.resolve_text(res_clean["pages"][0]["text"]),
            "Quarterly Revenue Report: Contract 0x9fa83b12ef0041cc90b1 settled for $12,450.00.",
        )

        # Blank/scanned PDF without converter -> explicitly flagged unresolved, never silently ignored
        blank_pdf = _build_single_page_pdf(None)
        res_blank_no_ocr = extract_pdf_with_mojibake_gate_0b(blank_pdf)
        self.assertEqual(res_blank_no_ocr["clean_0b_pages"], 0)
        self.assertEqual(res_blank_no_ocr["unresolved_ocr_pages"], [0])

        # With a verified commercial-safe sub-1B OCR converter -> cleanly recovers page 0
        with tempfile.TemporaryDirectory() as tmp:
            import json

            weights = Path(tmp) / "paddleocr_vl_1_6.safetensors"
            payload = b"VERIFIED_PADDLEOCR_VL_1_6_WEIGHTS"
            weights.write_bytes(payload)
            manifest_path = Path(tmp) / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "converter_id": "paddleocr-vl-1.6-0.9b",
                        "sense": "see",
                        "weights_file": "paddleocr_vl_1_6.safetensors",
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "init_loss": 3.20,
                        "final_val_loss": 0.31,
                        "shuffled_pair_loss": 3.45,
                        "beats_zero_training_cascade": True,
                        "license": "Apache-2.0",
                    }
                ),
                encoding="utf-8",
            )
            adapter = VisionConverterAdapter(
                manifest_path,
                predict_fn=lambda _src, page_idx: f"OCR recovered scanned page {page_idx}: PO-88412",
            )
            res_with_ocr = extract_pdf_with_mojibake_gate_0b(blank_pdf, ocr_converter=adapter)
            self.assertEqual(res_with_ocr["ocr_converter_pages"], 1)
            self.assertEqual(res_with_ocr["unresolved_ocr_pages"], [])
            self.assertIn("PO-88412", res_with_ocr["pages"][0]["text"])

    def test_html_dom_tree_and_windows_desktop_boxes_on_symbol_tape(self) -> None:
        tape = ExactSymbolTape()
        html = """
        <div>
          <button id="approve-btn" data-bbox="120,340,260,384">Approve Invoice</button>
          <input name="amount" placeholder="Enter USD amount" data-bbox="120,280,340,316" />
          <a href="/audit" data-bbox="400,340,510,384">View Audit Log</a>
        </div>
        """
        nodes = parse_html_interactive_tree_0b(html, tape=tape)
        self.assertEqual(len(nodes), 3)
        self.assertEqual(nodes[0]["label"], "Approve Invoice")
        self.assertEqual(nodes[0]["box_handle"], "⟦box:0⟧")
        box_entry = tape.entries["⟦box:0⟧"]
        self.assertEqual((box_entry.meta["x"], box_entry.meta["y"], box_entry.meta["w"], box_entry.meta["h"]), (120, 340, 140, 44))

        # Smoke-test live Win32 window enumeration (returns list cleanly on Windows without error)
        win_list = list_windows_desktop_rects_0b(tape=tape, max_windows=5)
        self.assertIsInstance(win_list, list)
        for w in win_list:
            self.assertGreater(w["width"], 8)
            self.assertTrue(w["box_handle"].startswith("⟦box:"))

    def test_visual_frame_diff_skips_95_percent_static_background(self) -> None:
        frame_prev = Image.new("L", (640, 480), color=245)
        frame_curr = frame_prev.copy()
        draw = ImageDraw.Draw(frame_curr)
        # Draw a new modal button notification in a small region (320, 200, 400, 248)
        draw.rectangle([320, 200, 399, 247], fill=30)

        tape = ExactSymbolTape()
        diff = detect_visual_regions_0b(
            frame_curr, previous_image=frame_prev, patch_size=16, diff_threshold=12.0, tape=tape
        )
        self.assertGreater(diff["skipped_patch_ratio"], 0.95)
        self.assertEqual(len(diff["regions"]), 1)
        self.assertEqual(diff["regions"][0]["bbox"], (320, 192, 400, 256))
        self.assertEqual(diff["regions"][0]["box_handle"], "⟦box:0⟧")


if __name__ == "__main__":
    unittest.main()
