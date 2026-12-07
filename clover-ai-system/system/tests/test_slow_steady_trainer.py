from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

from system.slow_steady_trainer import (
    HUB_VERSION_V1,
    SEVEN_ORGAN_SPOKES,
    build_conscience_preference_corpus_0b,
    run_slow_steady_training_pipeline,
)


def test_conscience_corpus_and_slow_steady_hub_plus_spokes(tmp_path: Path) -> None:
    audit_fp = tmp_path / "conscience_audit.jsonl"
    audit_fp.write_text(
        json.dumps(
            {
                "kind": "unbacked_execution_claim",
                "detail": "Commands run",
                "last_user": "Check LinkedIn HTTP status",
                "assistant_content": "### Commands run\nFresh stdout: 200 OK",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    pairs = build_conscience_preference_corpus_0b(audit_jsonl_path=audit_fp, total_pairs=120, replay_fraction=0.4)
    assert len(pairs) == 120
    assert any(p.pair_id.startswith("live_audit_") for p in pairs)
    replay_cnt = sum(1 for p in pairs if p.is_replay)
    assert 40 <= replay_cnt <= 56
    assert len(SEVEN_ORGAN_SPOKES) == 7

    summary = run_slow_steady_training_pipeline(
        tmp_path / "out",
        device_str="cpu",
        conscience_steps=60,
        spoke_steps=40,
        batch_size=16,
        lr=3e-3,
        audit_jsonl_path=audit_fp,
        spokes_to_train=["spoke1_omni_ear_to_l0", "spoke7_l39_to_wan22"],
    )
    assert summary["ok"] is True
    assert summary["hub_version"] == HUB_VERSION_V1
    assert Path(summary["conscience_lora"]["checkpoint"]).is_file()
    assert summary["conscience_lora"]["eval_win_rate"] >= 0.75
    assert set(summary["spokes"].keys()) == {"spoke1_omni_ear_to_l0", "spoke7_l39_to_wan22"}
    for sp in summary["spokes"].values():
        assert sp["hub_version"] == HUB_VERSION_V1
        assert Path(sp["checkpoint"]).is_file()
        assert sp["gate_l"]["rms_within_10pct"] is True


def test_conscience_mirror_and_unbacked_claim_detector(tmp_path: Path) -> None:
    import sys

    gw_dir = str(Path(__file__).resolve().parents[2] / "src" / "tools" / "hg4-fusion-gateway")
    if gw_dir not in sys.path:
        sys.path.insert(0, gw_dir)
    from clover_cycle_engine import CloverCycleEngine

    msgs = [{"role": "user", "content": "Run lscpu and show output."}]
    unb, phrase = CloverCycleEngine.detect_unbacked_execution_claim_0b(
        "### Commands run\n`lscpu`\nFresh stdout: 64 cores",
        [],
        msgs,
    )
    assert unb is True and phrase is not None

    # When a real tool already ran after the user turn, reporting stdout is backed!
    msgs_backed = [
        {"role": "user", "content": "Run lscpu."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "content": "CPU(s): 80"},
    ]
    unb2, _ = CloverCycleEngine.detect_unbacked_execution_claim_0b("### Commands run\nCPU(s): 80", [], msgs_backed)
    assert unb2 is False

    audit_log = tmp_path / "mirror.jsonl"
    with mock.patch.dict(os.environ, {"CLOVER_CONSCIENCE_AUDIT_LOG": str(audit_log)}):
        CloverCycleEngine.record_conscience_mirror_event("unbacked_execution_claim", msgs, "Fresh stdout: 1", [], "Fresh stdout")
    assert audit_log.is_file()
    row = json.loads(audit_log.read_text(encoding="utf-8").strip())
    assert row["kind"] == "unbacked_execution_claim"
