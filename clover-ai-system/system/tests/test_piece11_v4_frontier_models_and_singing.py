"""Piece 11 — Clover v4 Frontier Models, 7-Gate Evaluator, Qwen4 HG4 Planner & Singing Tests."""

from __future__ import annotations

import threading
import wave
from pathlib import Path

from system.agent_workspace import AgentSandboxRunner, build_workspace_tool_specs
from system.canary_ratchet import (
    GpuMediaLeaseManager,
    ModelCandidateEval,
    evaluate_model_promotion_gates_0b,
)
from system.v4_frontier_specialists import (
    V4_MODEL_CATALOG,
    plan_qwen4_hg4_conversion_0b,
    route_voice_or_singing_0b,
    verify_v4_catalog_licenses_0b,
)


def test_seven_gate_model_promotion_evaluator_accepts_frontier_and_blocks_license_traps() -> None:
    assert verify_v4_catalog_licenses_0b() == []

    # 1. Qwen4-35B-A3B passes all 7 gates (Apache-2.0, +13 pp task win, 150 tok/s, 19.5+2.3 <= 22.8 GB)
    qwen4_res = evaluate_model_promotion_gates_0b(
        ModelCandidateEval(
            slot="fast_brain",
            candidate_id="Qwen/Qwen4-35B-A3B",
            incumbent_id="Qwen/Qwen3.6-35B-A3B",
            license_spdx="Apache-2.0",
            candidate_score=62.5,
            incumbent_score=49.5,
            tool_schema_valid_rate=0.998,
            p95_ttft_ms=210.0,
            decode_tok_s=148.0,
            weights_gb_hg4=19.5,
            kv_gb_at_10_users=2.3,
            gpu_budget_gb=22.8,
            hg4_drop_pp=0.4,
        )
    )
    assert qwen4_res["promote"] is True
    assert qwen4_res["failed_gates"] == []

    # 2. MiniMax H3 (high Elo, but US/EU/UK/KR territorial ban) fails Gate G5
    h3_res = evaluate_model_promotion_gates_0b(
        ModelCandidateEval(
            slot="video_gen",
            candidate_id="MiniMaxAI/MiniMax-H3",
            incumbent_id="damo-vilab/text-to-video-ms-1.7b",
            license_spdx="MiniMax-Custom",
            candidate_score=1159.0,
            incumbent_score=650.0,
            weights_gb_hg4=18.6,
            kv_gb_at_10_users=3.0,
            gpu_budget_gb=22.8,
            restricted_territories=("US", "EU", "UK", "KR"),
        )
    )
    assert h3_res["promote"] is False
    assert "G5_commercial_license" in h3_res["failed_gates"]

    # 3. YuE2 (CC-BY-NC-4.0) fails Gate G5, while ACE-Step 1.5 XL (MIT) passes all 7 gates
    yue_res = evaluate_model_promotion_gates_0b(
        ModelCandidateEval(
            slot="singing",
            candidate_id="m-a-p/YuE2",
            incumbent_id="none",
            license_spdx="CC-BY-NC-4.0",
            candidate_score=6.96,
            incumbent_score=0.0,
        )
    )
    assert yue_res["promote"] is False
    assert "G5_commercial_license" in yue_res["failed_gates"]

    ace_res = evaluate_model_promotion_gates_0b(
        ModelCandidateEval(
            slot="singing",
            candidate_id="ACE-Step/ACE-Step-1.5",
            incumbent_id="kokoro-flat-f0",
            license_spdx="MIT",
            candidate_score=8.09,
            incumbent_score=3.0,
            weights_gb_hg4=4.5,
            kv_gb_at_10_users=1.1,
            gpu_budget_gb=22.5,
            candidate_gpu_sec=2.6,
            incumbent_gpu_sec=1.0,
        )
    )
    assert ace_res["promote"] is True


def test_qwen4_35b_a3b_hg4_conversion_plan_offloads_20b_ple_to_zero_gpu_vram() -> None:
    real_qwen4_cfg = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "head_dim": 256,
            "num_key_value_heads": 2,
            "hc_count": 4,
            "hc_lowrank": 256,
            "indexer_budget": 2048,
            "max_position_embeddings": 1048576,
            "ngram_vocab_size_base": 10000000,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "mtp_num_hidden_layers": 1,
            "layer_types": (["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10),
        },
        "vision_config": {"depth": 27, "temporal_patch_size": 2},
    }
    plan = plan_qwen4_hg4_conversion_0b(real_qwen4_cfg)
    assert plan["deltanet_layers"] == 30
    assert plan["qsa_sparse_attention_layers"] == 10
    assert plan["qsa_indexer_budget_tokens"] == 2048
    assert plan["ple_ngram_offload"]["gpu_vram_gb"] == 0.0
    assert plan["ple_ngram_offload"]["params_billions"] == 20.48
    assert plan["mtp_drafter"]["enabled"] is True
    assert plan["vision_encoder"]["depth"] == 27


def test_fifo_gpu_media_lease_and_singing_voice_router_and_song_artifact(tmp_path: Path) -> None:
    # 1. Pitch & Singing Router
    r_fast = route_voice_or_singing_0b("The build passed all tests.")
    assert r_fast["mode"] == "fast_tts" and r_fast["engine"] == "kokoro-82m"

    r_exp = route_voice_or_singing_0b("[excited] We just hit 150 tokens per second!")
    assert r_exp["mode"] == "expressive_pitch_tts" and r_exp["engine"] == "qwen3-tts-1.7b"

    r_sing = route_voice_or_singing_0b("[singing] ♪ Clover lights the green horizon tonight ♪")
    assert r_sing["mode"] == "singing" and r_sing["engine"] == "ace-step-1.5-xl+seed-vc"
    assert r_sing["timbre_transfer"] is True

    # 2. FIFO GPU Media Lease serialization prevents OOM
    lease_mgr = GpuMediaLeaseManager(vram_budget_mb=22500)
    evicted: list[set[str]] = []
    res1 = lease_mgr.acquire("flux2-klein-4b", 5800)
    order: list[str] = []

    def _video_worker() -> None:
        r2 = lease_mgr.acquire("wan2.2-a14b", 20500, evict_cb=lambda s: evicted.append(s))
        order.append("video_acquired")
        lease_mgr.release(r2)

    th = threading.Thread(target=_video_worker)
    th.start()
    order.append("releasing_image")
    lease_mgr.release(res1)
    th.join(timeout=5.0)
    assert order == ["releasing_image", "video_acquired"]
    assert evicted == [{"flux2-klein-4b"}]

    # 3. workspace_generate_song produces valid playable WAV + audio MEDIA_ARTIFACT
    sb = AgentSandboxRunner(tmp_path / "song_ws", state_root=tmp_path / "song_state")
    specs = {s.name: s for s in build_workspace_tool_specs(sb, builder_writes_preauthorized=True)}
    assert "workspace_generate_song" in specs
    out = specs["workspace_generate_song"].handler(
        {"lyrics": "Rise like morning clover in the sun", "style": "acoustic folk vocals", "duration_sec": 2.5}
    )
    assert out["ok"] is True
    assert out["artifact"]["kind"] == "audio"
    wav_file = sb.workspace_root / out["path"]
    assert wav_file.is_file()
    with wave.open(str(wav_file), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnframes() >= 48000
    assert V4_MODEL_CATALOG["ace-step-1.5-xl"].license_spdx == "MIT"


def test_qwen4_convert_to_hg_ple_mmap_routing_and_v4_sense_daemon_syntax(tmp_path: Path) -> None:
    import json
    import sys
    import numpy as np

    tools_dir = Path(__file__).resolve().parents[2] / "src" / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import convert_to_hg as cth
    from system.host_provisioner import _REMOTE_SENSE_DAEMON_PY

    # 1. Verify v4 _REMOTE_SENSE_DAEMON_PY compiles cleanly and exposes all v4 specialist ops
    compiled = compile(_REMOTE_SENSE_DAEMON_PY, "clover_sense_daemon_v4.py", "exec")
    assert compiled is not None
    for op_tok in ("generate_song", "generate_video", "generate_image", "live_omni_see", "qwen3_tts"):
        assert op_tok in _REMOTE_SENSE_DAEMON_PY

    # 2. Verify convert_checkpoint routes Qwen4 PLE n-gram table to ple_mmap/ (0 GPU VRAM) & HC/indexer gates to passthrough
    src_dir = tmp_path / "tiny_qwen4"
    out_dir = tmp_path / "tiny_qwen4_hg4"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

    rng = np.random.Generator(np.random.PCG64(123))
    tensors = {
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((64, 128), dtype=np.float32),
        "model.layers.2.ple_embed.weight": rng.standard_normal((128, 128), dtype=np.float32),
        "model.layers.0.hc_in.weight": rng.standard_normal((4, 128), dtype=np.float32),
        "model.layers.3.self_attn.indexer.weight": rng.standard_normal((64, 128), dtype=np.float32),
    }
    cth.write_safetensor_file(src_dir / "model.safetensors", tensors)
    summary = cth.convert_checkpoint(str(src_dir), out_dir, bits=4, verify=True)
    assert summary["format"].startswith("HG4")

    manifest = json.loads((out_dir / "hg_manifest.json").read_text(encoding="utf-8"))
    by_name = {t["name"]: t for t in manifest["tensors"]}
    assert by_name["model.layers.0.self_attn.q_proj.weight"]["file"].startswith("weights/")
    assert by_name["model.layers.0.self_attn.q_proj.weight"]["gpu_resident"] is True
    assert by_name["model.layers.2.ple_embed.weight"]["file"].startswith("ple_mmap/")
    assert by_name["model.layers.2.ple_embed.weight"]["tier"] == "ple_host_mmap"
    assert by_name["model.layers.2.ple_embed.weight"]["gpu_resident"] is False
    assert by_name["model.layers.0.hc_in.weight"]["kind"] == "passthrough_f32"
    assert by_name["model.layers.3.self_attn.indexer.weight"]["kind"] == "passthrough_f32"

