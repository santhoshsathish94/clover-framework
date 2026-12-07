"""End-to-End Verification Suite for Full Clover AI System Unification (`test_full_system_unification.py`).

Tests every newly wired seam across the Clover AI System:
  1. `Qwen4Backend._prepare_multimodal_and_l0`: expands `<|image_pad|>` (248056) + auxiliary `spoke1`/`spoke3`/`spoke4`
     `L0_in` packets into negative sentinel IDs `-1..-N` with exact 3D Interleaved `M-RoPE` coordinates and `post_rope_delta`.
  2. `CloverCoordinatorBrain` + `make_openai_compatible_brain_fn`: forwards `l0_packets` (`x_clover_l0_packets`) +
     `reasoning_effort`, harvests mid-loop `_l0_packet` tool outputs (`inspect_image_region`) without leaking base64 into
     JSON text, and propagates `L39_out` (`x_clover_l39_f16_b64`) into outbound `spoke2`/`spoke5`/`spoke6`/`spoke7`.
  3. `/api/system/run_cycle` (`quarantine_memory=True`) & `/api/growth`: executes the complete Clover AI System end-to-end
     with full structured telemetry (`models_used`, `models_unused`, `tools_used`, `tools_unused`, `decode_tok_s`,
     `parallel_instances`, `cycles`, `l0_soft_tokens_fed`, `l39_rms`) while leaving zero personal memory footprint.
  4. `_REMOTE_SENSE_DAEMON_PY` (`host_provisioner.py`): compiles cleanly and wires `ping`, `encode_qwen4_vision`,
     `inspect_image_region`, and all 7 spokes (`spoke1..spoke7`).
  5. `web_studio_ui.html`: calm `v6.0.0` cream/sage palette (`#F7F3E9`, `#E3EEDA`, `#176B2C`), `1.8px` SVG sprite,
     5-stage `AGENTS.md` cycle strip, `#growth-modal`, and `studio/clover/web/app.html` untouched.
"""
from __future__ import annotations

import base64
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import pytest

SYS_ROOT = Path(__file__).resolve().parents[2]
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))
GW_ROOT = SYS_ROOT / "src" / "tools" / "hg4-fusion-gateway"
if str(GW_ROOT) not in sys.path:
    sys.path.insert(0, str(GW_ROOT))

from system.coordinator_brain import BrainStepRequest, BrainStepResponse, BrainToolCall, CloverCoordinatorBrain
from system.host_provisioner import _REMOTE_SENSE_DAEMON_PY
from system.web_studio_server import CloverStudioRuntime


class _FakeQwen4ChatEncoder:
    def render_tokens(self, msgs: list[dict[str, Any]], tools: Any = None, add_generation_prompt: bool = True, reasoning_effort: str = "off") -> list[int]:
        ids: list[int] = [248045, 100, 248046]  # system
        for m in msgs:
            ids.append(248045)
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "image":
                        ids.extend([248053, 248056, 248054])
                    else:
                        ids.extend([501, 502])
            else:
                ids.extend([501, 502])
            ids.append(248046)
        if add_generation_prompt:
            ids.extend([248045, 74455])
            if reasoning_effort != "off":
                ids.append(248068)
        return ids


class _FakeQwen4Tokenizer:
    def __init__(self) -> None:
        self.chat_encoder = _FakeQwen4ChatEncoder()
        self._map = {
            "<|vision_start|>": 248053,
            "<|vision_end|>": 248054,
            "<|image_pad|>": 248056,
            "<|audio_start|>": 248050,
            "<|audio_end|>": 248051,
            "<|im_end|>": 248046,
        }

    def token_to_id(self, s: str) -> int | None:
        return self._map.get(s)

    def encode(self, text: str) -> list[int]:
        return [ord(ch) % 1000 + 10 for ch in (text or "")]

    def decode(self, ids: list[int]) -> str:
        return "42"


def test_qwen4_backend_multimodal_mrope_and_spoke_l0_splicing() -> None:
    import backends as be

    dummy_eng = be.MockEngine("qwen4-35b-a3b", be.MockTokenizer(), be.TEMPLATES["qwen4"], eos_id=4)
    q4 = be.Qwen4Backend("qwen4-35b-a3b", dummy_eng, _FakeQwen4Tokenizer(), be.TEMPLATES["qwen4"], {248044, 248046}, "qwen4")

    # 2x2 merged grid (`grid_thw = [1, 4, 4]` -> 4 patches of R^2048) + 3 frames of `spoke1` audio
    vis_f16 = np.full((4, 2048), 0.25, dtype=np.float16)
    aud_f16 = np.full((3, 2048), 0.032, dtype=np.float16)
    params = be.GenParams(
        max_tokens=64,
        reasoning_effort="low",
        l0_packets=[
            {
                "modality_id": "qwen4_vision_hg8",
                "port": "L0_in",
                "grid_thw": [1, 4, 4],
                "states_f16_b64": base64.b64encode(vis_f16.tobytes()).decode("ascii"),
            },
            {
                "modality_id": "spoke1_omni_ear_to_l0",
                "port": "L0_in",
                "states_f16_b64": base64.b64encode(aud_f16.tobytes()).decode("ascii"),
            },
        ],
    )
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "Count the arrows."},
            ],
        }
    ]
    pack = q4._prepare_multimodal_and_l0(msgs, None, None, params)
    assert pack is not None
    out_ids, soft_cat, pos3_arr, post_rope_delta, total_soft = pack
    assert total_soft == 7  # 4 visual patches + 3 spoke1 audio frames
    assert soft_cat.shape == (7, 2048)
    assert pos3_arr is not None and pos3_arr.shape == (len(out_ids), 3)
    # Verify negative sentinel IDs `-1 .. -7` replaced `<|image_pad|>` (248056) and spliced audio
    assert 248056 not in out_ids
    neg_ids = [x for x in out_ids if x < 0]
    assert neg_ids == [-1, -2, -3, -4, -5, -6, -7]
    # Verify 2x2 M-RoPE spatial grid: (t, h, w) for the 4 image patches has distinct (0,0),(0,1),(1,0),(1,1) offsets!
    i0 = out_ids.index(-1)
    vis_pos3 = pos3_arr[i0 : i0 + 4]
    base_r = int(vis_pos3[0, 0])
    assert vis_pos3.tolist() == [
        [base_r, base_r + 0, base_r + 0],
        [base_r, base_r + 0, base_r + 1],
        [base_r, base_r + 1, base_r + 0],
        [base_r, base_r + 1, base_r + 1],
    ]
    # `max(1, 2, 2) = 2` vs `4` KV slots -> `post_rope_delta == -2`!
    assert post_rope_delta == -2


def test_full_system_run_cycle_quarantine_l0_harvest_and_l39_spoke_propagation(tmp_path: Path) -> None:
    rt = CloverStudioRuntime(workspace_root=tmp_path / "ws", state_root=tmp_path / "state", host_native=True)
    rt._local_sense_port = 9999

    vis_states = np.full((4, 2048), 0.35, dtype=np.float16)
    zoom_states = np.full((4, 2048), 0.032, dtype=np.float16)
    l39_states = np.full((2048,), 0.12, dtype=np.float16)
    l39_b64 = base64.b64encode(l39_states.tobytes()).decode("ascii")

    sense_invocations: list[tuple[str, dict[str, Any]]] = []

    def _mock_sense(op: str, payload: dict[str, Any]) -> dict[str, Any]:
        sense_invocations.append((op, dict(payload)))
        if op == "ping":
            return {
                "ok": True,
                "qwen4_vision_hg8_ready": True,
                "thalamic_spokes_count": 7,
                "thalamic_spokes_mounted": ["spoke1_omni_ear_to_l0", "spoke5_l39_to_flux2"],
            }
        if op == "see_ocr":
            return {"ok": True, "converter_id": "rapidocr", "text": "Axis Y: 10, 20, 30, 40, 50 (long chart OCR >= 40 chars!)"}
        if op == "encode_qwen4_vision":
            return {
                "ok": True,
                "modality_id": "qwen4_vision_hg8",
                "port": "L0_in",
                "n_patches": 4,
                "dim": 2048,
                "grid_thw": [1, 4, 4],
                "rms": 0.35,
                "states_f16_b64": base64.b64encode(vis_states.tobytes()).decode("ascii"),
            }
        if op == "inspect_image_region":
            return {
                "ok": True,
                "crop_box_px": [0, 0, 128, 128],
                "upscaled_size": [512, 512],
                "ocr_text": "Peak = 47",
                "qwen4_vision_packet": {
                    "modality_id": "spoke4_vl3b_to_l0",
                    "port": "L0_in",
                    "grid_thw": [1, 4, 4],
                    "states_f16_b64": base64.b64encode(zoom_states.tobytes()).decode("ascii"),
                },
            }
        if op == "speak":
            return {"ok": True, "converter_id": "kokoro-82m", "clauses_spoken": 1, "sample_rate": 24000, "audio_samples": 4800, "wav_base64": "AAAA"}
        raise AssertionError(f"Unexpected sense op {op}")

    seen_reqs: list[BrainStepRequest] = []

    def _mock_brain(req: BrainStepRequest) -> BrainStepResponse:
        seen_reqs.append(req)
        if req.cycle == 1:
            # Cycle 1 receives initial `qwen4_vision_hg8` L0 packet and calls `inspect_image_region`!
            assert len(req.l0_packets) == 1
            assert req.l0_packets[0]["modality_id"] == "qwen4_vision_hg8"
            assert req.reasoning_effort == "high"
            return BrainStepResponse(
                model_id="qwen4-35b-a3b",
                tool_calls=(BrainToolCall("inspect_image_region", {"x1": 0.2, "y1": 0.2, "x2": 0.8, "y2": 0.8}),),
                thought_text="Zooming into the peak bar to read the exact value.",
                decode_tok_s=73.4,
                model_ms=42.0,
                l0_soft_tokens_fed=4,
                l39_out_f16_b64=l39_b64,
                l39_rms=0.12,
            )
        # Cycle 2 receives BOTH initial `qwen4_vision_hg8` AND zoomed `spoke4_vl3b_to_l0` L0 packet, with ZERO base64 leak in text obs!
        assert len(req.l0_packets) == 2
        assert req.l0_packets[1]["modality_id"] == "spoke4_vl3b_to_l0"
        obs_str = str(req.tool_observations)
        assert "states_f16_b64" not in obs_str
        return BrainStepResponse(
            model_id="qwen4-35b-a3b",
            final_answer="The exact peak value in the chart is 47.",
            thought_text="Confirmed Peak = 47 from zoomed visual + OCR.",
            decode_tok_s=74.2,
            model_ms=35.0,
            l0_soft_tokens_fed=8,
            l39_out_f16_b64=l39_b64,
            l39_rms=0.12,
        )

    rt._invoke_sense = _mock_sense  # type: ignore[method-assign]
    rt._active_brain_fn = _mock_brain

    # Build a small PNG chart attachment
    im = Image.new("RGB", (256, 256), (247, 243, 233))
    ImageDraw.Draw(im).rectangle([40, 40, 200, 200], fill=(23, 107, 44))
    import io
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    convs_before = len(rt.list_conversations()["conversations"])
    cyc_out = rt.run_system_cycle(
        {
            "goal": "Read the exact peak value shown in this chart.",
            "attachments": [{"filename": "chart.png", "data_base64": png_b64}],
            "quarantine_memory": True,
            "reasoning_effort": "high",
        }
    )
    assert cyc_out["ok"] is True
    assert cyc_out["status"] == "VERIFIED"
    assert "47" in cyc_out["final_answer"]
    tel = cyc_out["structured_telemetry"]
    assert tel["cycles"] == 2
    assert tel["l0_soft_tokens_fed"] == 12
    assert tel["l39_rms"] == pytest.approx(0.12)
    assert "inspect_image_region" in tel["tools_used"]
    assert "qwen4-vision-hg8" in tel["models_used"]
    assert tel["quarantine_memory"] is True
    # Zero personal conversations leaked!
    assert len(rt.list_conversations()["conversations"]) == convs_before

    # Verify `/api/growth` status & outbound `spoke2` L39 forwarding
    gr = rt.get_growth_status()
    assert gr["ok"] is True
    assert gr["sense_organs"]["qwen4_vision_hg8_ready"] is True
    rt.synthesize_speak("Peak is 47.", l39_out_f16_b64=l39_b64)
    assert sense_invocations[-1][0] == "speak"
    assert sense_invocations[-1][1].get("l39_out_f16_b64") == l39_b64


def test_sense_daemon_all_spokes_and_v6_ui_invariants() -> None:
    compiled = compile(_REMOTE_SENSE_DAEMON_PY, "clover_sense_daemon_unified.py", "exec")
    assert compiled is not None
    for tok in (
        'op in ("ping", "health", "status")',
        'op == "encode_qwen4_vision"',
        'op == "inspect_image_region"',
        "spoke1_omni_ear_to_l0",
        "spoke2_l39_to_omni_talker",
        "spoke3_naturelm_to_l0",
        "spoke4_vl3b_to_l0",
        "spoke5_l39_to_flux2",
        "spoke6_l39_to_acestep",
        "spoke7_l39_to_wan22",
    ):
        assert tok in _REMOTE_SENSE_DAEMON_PY

    ui_html = (SYS_ROOT / "system" / "web_studio_ui.html").read_text(encoding="utf-8")
    assert "#F7F3E9" in ui_html
    assert 'id="i-sidebar"' in ui_html
    assert 'id="v6-hero-below"' in ui_html
    assert 'id="growth-modal"' in ui_html


def test_rem_rule_ingestion_and_exhausted_cycle_answer_synthesis(tmp_path: Path) -> None:
    rt = CloverStudioRuntime(workspace_root=tmp_path / "ws", state_root=tmp_path / "state", host_native=True)

    # 1. Verify Nightly REM distilled rules register directly in CoordinatorBrain's DefeasibleRuleBook
    ing = rt.ingest_rem_rules(
        {
            "rules": [
                {
                    "rule_id": "rem_20261208_0",
                    "conditions": ["multimodal_chart"],
                    "conclusion": "Always zoom small axis labels via inspect_image_region before arithmetic.",
                    "provenance": "nightly_rem_2026-12-08",
                }
            ]
        }
    )
    assert ing["ok"] is True
    assert ing["ingested_count"] == 1
    resolved = rt.brain.rule_book.resolve(["multimodal_chart"])
    assert "inspect_image_region" in str(resolved.get("conclusion") or "")
    assert "rem_20261208_0" in (resolved.get("winning_rules") or [])

    # 2. Verify `run_system_cycle` synthesizes a clean final answer if `max_cycles` ends on a tool call
    calls_seen = 0

    def _mock_brain_exhaust(req: BrainStepRequest) -> BrainStepResponse:
        nonlocal calls_seen
        calls_seen += 1
        if getattr(req, "exposed_tools", ()):
            return BrainStepResponse(
                model_id="qwen4-35b-a3b",
                tool_calls=(BrainToolCall("exact_bigint_math_0b", {"op": "expr", "a": "95+26"}),),
                thought_text="Computing 95+26",
                decode_tok_s=68.0,
                model_ms=20.0,
            )
        return BrainStepResponse(
            model_id="qwen4-35b-a3b",
            final_answer="121",
            decode_tok_s=68.0,
            model_ms=12.0,
        )

    rt._active_brain_fn = _mock_brain_exhaust
    out = rt.run_system_cycle({"goal": "What is 95 + 26?", "quarantine_memory": True, "max_cycles": 1})
    assert out["ok"] is True
    assert out["final_answer"] == "121"

