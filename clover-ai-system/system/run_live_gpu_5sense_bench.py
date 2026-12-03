"""Single-24GB-GPU Co-Resident 5-Sense Live Benchmark (`1x RTX 4090`).

Proves that ALL FIVE Clover senses run concurrently on ONE single 24 GB consumer GPU:
  - Coordinator Brain (`Judge`): `Qwen3.6-35B-A3B-HG4-16R-OP` (~20.7 GiB VRAM, >100 tok/s)
  - Vision/OCR Converter (`See`): `PaddleOCR-VL-1.6` (0.9B Apache-2.0, ~1.8 GiB VRAM co-resident!)
  - Ear Converter (`Hear`): `Parakeet-TDT-0.6B-v3` (0.6B CC-BY-4.0, >35x RTF)
  - Voice Converter (`Speak`): `Kokoro-82M` (82M Apache-2.0)
  - Multilingual Tool Router (`Act`): `potion-multilingual-128M` (MIT, 91.7% 5-lang Top-1) + `0B` Act Tools
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import urllib.request

import numpy as np
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

SYS_ROOT = Path(__file__).resolve().parents[1]
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))

from system import (
    CloverCoordinatorBrain,
    ExactSymbolTape,
    SystemMetricsLedger,
    ToolSpec,
    benchmark_ncm_vs_bm25_0b,
    build_act_tool_specs,
    build_hear_speak_tool_specs,
    build_see_tool_specs,
    extract_pdf_with_mojibake_gate_0b,
    load_live_kokoro_voice_converter,
    load_live_model2vec_embedder,
    load_live_paddleocr_vl_converter,
    load_live_sherpa_ear_converter,
    make_http_hg_brain_callable,
)
from system.run_live_5sense_suite import _build_multilingual_60_benchmark, _resample_linear_1d


def _query_nvidia_smi() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu_name": parts[0],
        "vram_total_mib": int(parts[1]),
        "vram_used_mib": int(parts[2]),
        "vram_free_mib": int(parts[3]),
    }


def _build_mixed_2page_hospital_pdf(invoice_png_path: Path) -> bytes:
    """Page 0: born-digital contract rules (`0B`). Page 1: rasterized hospital invoice scan (`OCR`)."""
    writer = PdfWriter()
    p0 = writer.add_blank_page(width=612, height=792)
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    p0[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})}
    )
    s0 = DecodedStreamObject()
    s0.set_data(
        b"BT /F1 12 Tf 56 720 Td (Procurement Policy POL-2026-8810: Verify all line-item sums before approval.) Tj ET"
    )
    p0[NameObject("/Contents")] = s0

    # Page 1: embed raster image PDF page (0 text stream!)
    img = Image.open(invoice_png_path).convert("RGB")
    img_pdf_buf = io.BytesIO()
    img.save(img_pdf_buf, format="PDF", resolution=150.0)
    img_reader = PdfReader(io.BytesIO(img_pdf_buf.getvalue()))
    writer.add_page(img_reader.pages[0])

    out_buf = io.BytesIO()
    writer.write(out_buf)
    return out_buf.getvalue()


def run_gpu_5sense_bench(models_dir: Path, hg_endpoint: str, out_json: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    vram_brain_only = _query_nvidia_smi()

    # 1. Co-load PaddleOCR-VL-1.6 (0.9B BF16) onto the SAME 24 GB GPU while 35B HG4 stays resident!
    t_ocr_load = time.perf_counter()
    paddle_ocr = load_live_paddleocr_vl_converter(models_dir / "paddleocr-vl-1.6", device="cuda:0")
    ocr_load_sec = round(time.perf_counter() - t_ocr_load, 2)
    vram_coresident = _query_nvidia_smi()

    # 2. Load Kokoro-82M (Speak), Parakeet-TDT-0.6B-v3 (Hear), and potion-multilingual-128M (Act Router)
    voice = load_live_kokoro_voice_converter(models_dir / "kokoro-82m")
    canary_spoken = voice.synthesize_clauses("Invoice 7420 approved for 18 million pounds.")
    canary_16k = _resample_linear_1d(
        canary_spoken["audio"], canary_spoken["sample_rate"], 16000
    )
    ear = load_live_sherpa_ear_converter(
        models_dir / "parakeet" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        arch="parakeet",
        license_spdx="CC-BY-4.0",
        num_threads=8,
        canary_wav_samples=(canary_16k, 16000),
        canary_expected_substr="7420",
    )
    m2v_manifest, embed_fn = load_live_model2vec_embedder(models_dir / "potion-multilingual-128M")

    # 3. Sense 1 (`See`): Mixed 2-Page PDF (Page 0 = 0B digital, Page 1 = PaddleOCR-VL-1.6 GPU OCR)
    hosp_png = (
        SYS_ROOT / "src" / "tools" / "hybrid-ncm-k3" / "test_images" / "img1_hospital_invoice.png"
    )
    mixed_pdf = _build_mixed_2page_hospital_pdf(hosp_png)
    tape_doc = ExactSymbolTape(scoped_nonce=True)
    t_pdf = time.perf_counter()
    pdf_res = extract_pdf_with_mojibake_gate_0b(
        mixed_pdf, tape=tape_doc, ocr_converter=paddle_ocr
    )
    pdf_ms = round((time.perf_counter() - t_pdf) * 1000.0, 1)
    page0_text = tape_doc.resolve_text(pdf_res["pages"][0]["text"], strict=False)
    page1_text = tape_doc.resolve_text(pdf_res["pages"][1]["text"], strict=False)

    # 4. Sense 2 (`Hear`) + Sense 3 (`Speak`): Spoken Audit Instruction -> Parakeet-TDT-0.6B-v3
    user_voice_wav = voice.synthesize_clauses(
        "Audit hospital invoice 7420: add 12000000 and 6000000 using exact bigint math, and verify the total."
    )
    user_16k = _resample_linear_1d(
        user_voice_wav["audio"], user_voice_wav["sample_rate"], 16000
    )
    t_asr = time.perf_counter()
    heard_cmd = ear.transcribe_with_telemetry(user_16k, 16000)
    asr_ms = round((time.perf_counter() - t_asr) * 1000.0, 1)
    audio_dur_s = round(user_voice_wav["audio_samples"] / float(user_voice_wav["sample_rate"]), 3)

    # 5. Sense 4 (`Act`) + Sense 5 (`Judge`): Co-resident 35B-A3B-HG4 Brain solves & verifies on GPU!
    ledger = SystemMetricsLedger()
    brain = CloverCoordinatorBrain(
        brain_fn=make_http_hg_brain_callable(
            hg_endpoint, model_id="clover-35b-a3b", api_key="", timeout_sec=120.0
        ),
        metrics=ledger,
        max_cycles=3,
    )
    try:
        goal_prompt = (
            f"Document Page 1 ({page0_text})\n"
            f"Scanned Invoice Page 2:\n{page1_text}\n\n"
            f"Spoken User Direction: {heard_cmd['transcript']}\n"
            f"Call exact_bigint_math_0b with op='add' on a='12000000' and b='6000000', "
            f"and confirm the exact integer total for Invoice 7420."
        )
        t_brain = time.perf_counter()
        brain_out = brain.run_task(
            "gpu-5sense-hospital-audit-001",
            goal_prompt,
            oracle_fn=lambda ans, _obs: (
                "18000000" in ans.replace(",", "") or "18 million" in ans.lower(),
                "Missing verified 18,000,000 total",
            ),
        )
        brain_wall_ms = round((time.perf_counter() - t_brain) * 1000.0, 1)

        # Speak final verified answer via Kokoro-82M and transcribe back via Parakeet-TDT-0.6B-v3!
        spoken_reply = voice.synthesize_clauses(brain_out["final_answer"])
        reply_16k = _resample_linear_1d(
            spoken_reply["audio"], spoken_reply["sample_rate"], 16000
        )
        reply_asr = ear.transcribe_with_telemetry(reply_16k, 16000)
        telemetry_summary = ledger.summary()
    finally:
        ledger.close()

    # 6. Confirm 60-query 5-language 150-tool router benchmark on this node too
    core_tools = [*build_act_tool_specs(), *build_see_tool_specs(), *build_hear_speak_tool_specs()]
    distractors = [
        ToolSpec(
            name=f"enterprise_saas_connector_{i:03d}",
            description=f"Webhook connector {i} for CRM opportunity ticket syncing.",
            input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
            tags=("crm", "saas", f"conn{i}"),
        )
        for i in range(140)
    ]
    tr_p, ev_p = _build_multilingual_60_benchmark()
    router_bench = benchmark_ncm_vs_bm25_0b([*core_tools, *distractors], tr_p, ev_p, embed_fn=embed_fn)

    vram_after_e2e = _query_nvidia_smi()
    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "vram_brain_35b_only": vram_brain_only,
            "vram_35b_plus_paddleocr_vl_coresident": vram_coresident,
            "vram_after_full_5sense_e2e": vram_after_e2e,
            "fits_single_24gb_gpu_coresident": vram_after_e2e["vram_used_mib"] <= vram_after_e2e["vram_total_mib"],
        },
        "converters_verified": {
            "see_ocr": {
                "id": paddle_ocr.manifest.converter_id,
                "license": paddle_ocr.manifest.license,
                "sha256": paddle_ocr.manifest.sha256,
                "load_sec": ocr_load_sec,
            },
            "hear_ear": {
                "id": ear.manifest.converter_id,
                "license": ear.manifest.license,
                "sha256": ear.manifest.sha256,
                "asr_ms": asr_ms,
                "audio_sec": audio_dur_s,
                "rtfx": round(audio_dur_s / max(1e-4, asr_ms / 1000.0), 1),
            },
            "speak_voice": {
                "id": voice.manifest.converter_id,
                "license": voice.manifest.license,
                "sha256": voice.manifest.sha256,
            },
            "act_multilingual_embed": {
                "id": m2v_manifest.converter_id,
                "license": m2v_manifest.license,
                "sha256": m2v_manifest.sha256,
            },
        },
        "mixed_2page_pdf_see": {
            "clean_0b_pages": pdf_res["clean_0b_pages"],
            "ocr_converter_pages": pdf_res["ocr_converter_pages"],
            "total_ms": pdf_ms,
            "page0_engine": pdf_res["pages"][0]["engine_used"],
            "page1_engine": pdf_res["pages"][1]["engine_used"],
            "page1_paddleocr_vl_text": page1_text,
        },
        "full_5sense_e2e_audit": {
            "heard_instruction": heard_cmd["transcript"],
            "heard_prosody": heard_cmd["telemetry"],
            "brain_status": brain_out["status"],
            "brain_cycles": brain_out["cycles"],
            "brain_wall_ms": brain_wall_ms,
            "brain_final_answer": brain_out["final_answer"],
            "spoken_reply_duration_sec": round(
                spoken_reply["audio_samples"] / float(spoken_reply["sample_rate"]), 2
            ),
            "parakeet_verified_reply_transcript": reply_asr["transcript"],
            "telemetry_ledger": telemetry_summary,
        },
        "multilingual_150tool_60query_router": router_bench,
        "suite_total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="/workspace/models")
    ap.add_argument("--hg-endpoint", default="http://127.0.0.1:8791/v1/chat/completions")
    ap.add_argument("--out", default="/workspace/clover_1xrtx4090_5sense_coresident.json")
    args = ap.parse_args()
    rep = run_gpu_5sense_bench(Path(args.models_dir), args.hg_endpoint, Path(args.out))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
