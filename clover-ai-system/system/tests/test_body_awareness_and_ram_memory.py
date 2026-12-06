"""Focused unit tests for Track B: 4-Part GPU-Server Body Self-Awareness & RAM-Resident Memory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import pytest

from system.body_awareness import (
    GPUBodyAwarenessOrgan,
    parse_nvidia_smi_csv_0b,
)
from system.companion_memory import (
    CompanionMemoryStore,
    flush_all_ram_memory_syncers,
)
from system.constitution import build_clover_system_constitution
from system.coordinator_brain import (
    BRAIN_FIRST_CORE_TOOL_NAMES,
    BrainStepRequest,
    BrainStepResponse,
    BrainToolCall,
    make_http_hg_brain_callable,
)
from system.proprioception import LiveProprioceptionState
from system.web_studio_server import (
    PEER_TOOL_DENIED_ERROR,
    CloverStudioRuntime,
    ScryptPasswordGate,
    create_web_studio_server,
)


def test_gpu_body_awareness_four_dimensions_pulse_and_autonomous_heal(tmp_path: Path) -> None:
    smi_csv = "\n".join(
        [
            "0, NVIDIA GeForce RTX 4090, 22835, 1741, 24576, 84, 67",
            "1, NVIDIA GeForce RTX 4090, 22835, 1741, 24576, 79, 65",
            "2, NVIDIA GeForce RTX 4090, 22938, 1638, 24576, 81, 66",
            "3, NVIDIA GeForce RTX 4090, 15053, 9523, 24576, 22, 51",
        ]
    )
    parsed_gpus = parse_nvidia_smi_csv_0b(smi_csv)
    assert len(parsed_gpus) == 4
    assert parsed_gpus[3] == {
        "index": 3,
        "name": "NVIDIA GeForce RTX 4090",
        "vram_used_mib": 15053,
        "vram_free_mib": 9523,
        "vram_total_mib": 24576,
        "util_pct": 22,
        "temp_c": 51,
    }

    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    state_dir = tmp_path / "clover-body"

    # Start in healthy 4x4090 GPU-host state -> verify compact pulse & 0 needed changes
    healthy_organ = GPUBodyAwarenessOrgan(
        state_dir=state_dir,
        disk_path=tmp_path,
        shm_path=str(fake_shm),
        studio_port=8765,
        sense_port=8794,
        baseline_decode_tok_s=120.0,
        gpu_probe_fn=lambda: parsed_gpus,
        toolchain_probe_fn=lambda names: {n: f"/usr/bin/{n}" for n in names},
        brain_workers_fn=lambda: [
            {"index": 0, "port": 8791, "alive": True, "decode_tok_s": 148.5},
            {"index": 1, "port": 8792, "alive": True, "decode_tok_s": 151.2},
        ],
        sense_status_fn=lambda: {
            "port": 8794,
            "alive": True,
            "warm_specialists": [
                "qwen2.5-vl-3b",
                "whisper-large-v3-turbo",
                "kokoro-82m",
                "flux.2-klein",
                "ace-step-1.5",
            ],
        },
        managed_jobs_fn=lambda: [{"job_id": "job_swe_1", "kind": "solve", "status": "running"}],
        memory_status_fn=lambda: {
            "in_ram": True,
            "ram_dir": "/dev/shm/clover-memory",
            "dirty_files": 0,
            "last_sync_age_s": 1.2,
            "sync_status": "ram_synced",
        },
        extra_bodies_fn=lambda: [{"role": "secondary_gpu_host", "connected": True}],
        host_metrics_override={
            "hostname": "clover-4x4090",
            "cpu_threads": 128,
            "cpu_load_1m": 1.2,
            "cpu_idle_pct": 99.0,
            "ram_total_gib": 256.0,
            "ram_free_gib": 238.0,
            "shm_path": "/dev/shm",
            "shm_total_gib": 128.0,
            "shm_free_gib": 100.0,
            "disk_path": "/workspace",
            "disk_free_gib": 85.0,
        },
    )

    pulse = healthy_organ.render_compact_pulse()
    assert "gpus=4(g0:22.3/24G,g1:22.3/24G,g2:22.4/24G,g3:14.7/24G)" in pulse
    assert "cpu=128t(99%idle)" in pulse
    assert "ram=238G_free" in pulse
    assert "shm=/dev/shm:100G_free" in pulse
    assert "nvme=85G_free" in pulse
    assert "warm=7" in pulse
    assert "mem=ram_synced" in pulse
    # GPU 0/1/2 are ~92.9% full while GPU 3 has >6 GiB free -> gpu_vram_imbalance detected!
    full_healthy = healthy_organ.inspect("all")
    assert full_healthy["ok"] is True
    assert (state_dir / "state.json").is_file()
    assert not list(state_dir.glob("*.tmp"))

    assert full_healthy["available"]["hostname"] == "clover-4x4090"
    assert full_healthy["available"]["toolchains"]["nvcc"] == "/usr/bin/nvcc"
    assert len(full_healthy["available"]["extra_bodies"]) == 1
    assert full_healthy["running"]["studio_port"] == 8765
    assert len(full_healthy["running"]["managed_jobs"]) == 1
    assert full_healthy["required"]["brain_online"] == "ok"
    assert full_healthy["required"]["sense_online"] == "ok"
    assert full_healthy["required"]["min_free_ram_gib"] == "ok"
    assert full_healthy["required"]["min_free_disk_gib"] == "ok"
    assert full_healthy["required"]["best_free_gpu_index"] == 3
    assert full_healthy["required"]["prefer_shm_scratch"] is True

    # Test caller-supplied VRAM & binary requirements (ok vs tight vs missing)
    req_ok = healthy_organ.inspect(
        "required",
        requirements={"vram_mib": 8000, "binaries": ["nvcc", "ffmpeg"]},
    )["required"]
    assert req_ok["vram_mib"] == "ok"
    assert req_ok["binaries"] == "ok"

    req_missing = healthy_organ.inspect(
        "required",
        requirements={"vram_mib": 16000, "binaries": ["nvcc", "nonexistent_compiler_xyz"]},
    )["required"]
    assert req_missing["vram_mib"] == "missing"
    assert req_missing["binaries"] == "missing"
    assert req_missing["missing_binaries"] == ["nonexistent_compiler_xyz"]

    # Now simulate degraded state across all 5 detectors + test autonomous healing!
    state_flags = {"sense_alive": False, "dirty_files": 3}
    flushed_calls: list[int] = []
    warmed_calls: list[int] = []

    def _mock_flush() -> dict[str, object]:
        flushed_calls.append(1)
        state_flags["dirty_files"] = 0
        return {"ok": True, "committed": True, "pushed": True}

    def _mock_warm() -> dict[str, object]:
        warmed_calls.append(1)
        state_flags["sense_alive"] = True
        return {"ok": True, "warmed": True}

    degraded_organ = GPUBodyAwarenessOrgan(
        state_dir=tmp_path / "degraded-body",
        disk_path=tmp_path,
        shm_path=str(fake_shm),
        interval_sec=0.1,
        sense_port=8794,
        baseline_decode_tok_s=120.0,
        gpu_probe_fn=lambda: parsed_gpus,
        toolchain_probe_fn=lambda names: {n: f"/usr/bin/{n}" for n in names},
        brain_workers_fn=lambda: [
            {"index": 0, "port": 8791, "alive": True, "decode_tok_s": 42.0},
            {"index": 1, "port": 8792, "alive": False, "decode_tok_s": 0.0},
        ],
        sense_status_fn=lambda: {
            "port": 8794,
            "alive": bool(state_flags["sense_alive"]),
            "warm_specialists": ["kokoro-82m"] if state_flags["sense_alive"] else [],
        },
        memory_status_fn=lambda: {
            "in_ram": True,
            "ram_dir": str(fake_shm / "clover-memory"),
            "dirty_files": int(state_flags["dirty_files"]),
            "last_sync_age_s": 9.5,
            "sync_status": "ram_dirty" if state_flags["dirty_files"] else "ram_synced",
        },
        memory_flush_fn=_mock_flush,
        sense_warm_fn=_mock_warm,
        host_metrics_override={
            "shm_path": str(fake_shm),
            "shm_total_gib": 64.0,
            "shm_free_gib": 48.0,
            "disk_path": "/workspace",
            "disk_free_gib": 3.2,
            "ram_total_gib": 128.0,
            "ram_free_gib": 96.0,
        },
    )
    degraded_organ.start()
    try:
        before_heal = degraded_organ.inspect("changes")
        change_ids = {c["id"] for c in before_heal["changes"]}
        assert {
            "brain_worker_unreachable",
            "sense_daemon_cold_or_offline",
            "gpu_vram_imbalance",
            "memory_ram_dirty_unsynced",
            "low_workspace_disk_use_shm",
            "decode_tok_s_degraded",
        }.issubset(change_ids)
        assert all(c["autonomous_allowed"] is True for c in before_heal["changes"])

        healed = degraded_organ.inspect("all", heal_autonomous=True)
        assert len(flushed_calls) == 1
        assert len(warmed_calls) == 1
        assert (fake_shm / "clover-scratch").is_dir()
        healed_ids = {c["id"] for c in healed["changes"]}
        assert "sense_daemon_cold_or_offline" not in healed_ids
        assert "memory_ram_dirty_unsynced" not in healed_ids
        assert any(h["id"] == "memory_ram_dirty_unsynced" and h["ok"] for h in healed["healed_actions"])
        assert any(h["id"] == "sense_daemon_cold_or_offline" and h["ok"] for h in healed["healed_actions"])
    finally:
        degraded_organ.close()


def test_dynamic_body_pulse_preserves_static_messages0_prefix_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c1 = build_clover_system_constitution(enable_openui_hint=True)
    c2 = build_clover_system_constitution(enable_openui_hint=True)
    assert c1 == c2
    assert "sovereign body" in c1
    assert "body_inspect" in c1
    assert "Pass Control" in c1

    captured_payloads: list[dict[str, object]] = []

    class _FakeHTTPResp:
        def __enter__(self) -> "_FakeHTTPResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [{"message": {"role": "assistant", "content": "Ready on GPU server."}}],
                    "usage": {"completion_tokens": 6},
                }
            ).encode("utf-8")

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResp:
        _ = timeout
        body = json.loads((req.data or b"{}").decode("utf-8"))
        captured_payloads.append(body)
        return _FakeHTTPResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    brain_fn = make_http_hg_brain_callable(
        "http://127.0.0.1:8790/v1/chat/completions",
        model_id="clover-35b-a3b",
    )

    st_turn1 = LiveProprioceptionState(
        body_pulse="gpus=4(g0:22.3/24G) | cpu=128t(99%idle) | ram=238G_free | shm=/dev/shm:100G_free | nvme=85G_free | warm=7 | mem=ram_synced | needed=0"
    )
    st_turn2 = LiveProprioceptionState(
        body_pulse="gpus=4(g0:22.8/24G) | cpu=128t(64%idle) | ram=210G_free | shm=/dev/shm:92G_free | nvme=84G_free | warm=7 | mem=ram_dirty(2) | needed=1"
    )

    brain_fn(BrainStepRequest(task_id="t1", cycle=1, encoded_goal="Check server", exposed_tools=(), tool_observations=(), self_state=st_turn1))
    brain_fn(BrainStepRequest(task_id="t2", cycle=1, encoded_goal="Run build", exposed_tools=(), tool_observations=(), self_state=st_turn2))

    assert len(captured_payloads) == 2
    m0_turn1 = captured_payloads[0]["messages"][0]["content"]
    m0_turn2 = captured_payloads[1]["messages"][0]["content"]
    assert hashlib.sha256(m0_turn1.encode("utf-8")).hexdigest() == hashlib.sha256(m0_turn2.encode("utf-8")).hexdigest()
    assert "gpus=4(" not in m0_turn1

    user_turn1 = captured_payloads[0]["messages"][-1]["content"]
    user_turn2 = captured_payloads[1]["messages"][-1]["content"]
    assert "[Clover GPU-Server Body: gpus=4(g0:22.3/24G)" in user_turn1
    assert "mem=ram_dirty(2) | needed=1]" in user_turn2


def test_body_inspect_core_tool_peer_block_and_api_body_state_auth_gate(tmp_path: Path) -> None:
    assert "body_inspect" in BRAIN_FIRST_CORE_TOOL_NAMES

    rt = CloverStudioRuntime(
        workspace_root=tmp_path / "body_ws",
        state_root=tmp_path / "body_state",
    )
    seen_tool_outputs: list[dict[str, object]] = []
    seen_headers: list[str] = []

    def _mock_brain(req: BrainStepRequest) -> BrainStepResponse:
        if req.self_state is not None:
            seen_headers.append(req.self_state.render_header())
        if not req.tool_observations:
            return BrainStepResponse(
                model_id="mock-35b",
                tool_calls=(
                    BrainToolCall(
                        name="body_inspect",
                        arguments={
                            "section": "all",
                            "required_vram_mib": 4096,
                            "required_binaries": ["git"],
                            "heal_autonomous": False,
                        },
                    ),
                ),
            )
        seen_tool_outputs.append(req.tool_observations[-1]["output"])
        return BrainStepResponse(model_id="mock-35b", final_answer="Inspected GPU body successfully.")

    rt._active_brain_fn = _mock_brain
    try:
        # 1. Human solve turn receives dynamic [Clover GPU-Server Body: ...] header & executes body_inspect Core Tool
        out_human = rt.solve("Inspect our server hardware and git binary")
        assert out_human["result"]["status"] == "VERIFIED"
        assert seen_headers and "[Clover GPU-Server Body:" in seen_headers[0]
        assert seen_tool_outputs and seen_tool_outputs[0]["ok"] is True
        assert "available" in seen_tool_outputs[0]
        assert "running" in seen_tool_outputs[0]
        assert seen_tool_outputs[0]["required"]["binaries"] == "ok"

        # 2. External AI peer is denied body_inspect & does NOT receive internal host body_pulse
        seen_headers.clear()
        seen_tool_outputs.clear()
        out_peer = rt.solve("Inspect server hardware", origin="ai_peer", peer_id="ext-peer")
        assert out_peer["result"]["status"] == "VERIFIED"
        assert seen_headers and "[Clover GPU-Server Body:" not in seen_headers[0]
        assert seen_tool_outputs and seen_tool_outputs[0]["ok"] is False
        assert PEER_TOOL_DENIED_ERROR in str(seen_tool_outputs[0]["error"])

        # 3. GET /api/body/state is blocked (409) when locked without tenant SSH, and 200 after unlock!
        gate = ScryptPasswordGate.from_dict(ScryptPasswordGate.create_config_dict("clover-body-secret"))
        srv = create_web_studio_server(rt, host="127.0.0.1", port=0, auth_gate=gate)
        port = srv.server_address[1]
        srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_th.start()
        try:
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/body/state", timeout=5)
            try:
                assert exc_info.value.code == 409
            finally:
                exc_info.value.close()

            unlock_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/auth/unlock",
                data=json.dumps({"password": "clover-body-secret"}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Clover-Unlock-Token": gate.unlock_csrf_nonce,
                },
                method="POST",
            )
            with urllib.request.urlopen(unlock_req, timeout=5) as u_resp:
                assert u_resp.status == 200
                raw_cookie = u_resp.headers.get("Set-Cookie", "")
                session_cookie = raw_cookie.split(";", 1)[0]

            authed_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/body/state?section=available",
                headers={"Cookie": session_cookie},
                method="GET",
            )
            with urllib.request.urlopen(authed_req, timeout=5) as b_resp:
                assert b_resp.status == 200
                body_json = json.loads(b_resp.read().decode("utf-8"))
            assert body_json["ok"] is True
            assert body_json["section"] == "available"
            assert "cpu_threads" in body_json["available"]
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        rt.close()


def test_ram_resident_clover_memory_staging_crash_journal_debounced_git_push_and_shutdown_flush(
    tmp_path: Path,
) -> None:
    git_bin = shutil.which("git")
    assert git_bin is not None, "git binary required for RAM memory sync test"

    remote_bare = tmp_path / "common-memory-origin.git"
    disk_backing = tmp_path / "nvme-clover-memory-repo"
    ram_shm_dir = tmp_path / "shm-clover-memory"
    remote_bare.mkdir()
    disk_backing.mkdir()

    subprocess.run([git_bin, "init", "--bare", str(remote_bare)], check=True, capture_output=True)
    subprocess.run([git_bin, "init", "-b", "main", str(disk_backing)], check=True, capture_output=True)
    subprocess.run([git_bin, "-C", str(disk_backing), "config", "user.name", "Seed"], check=True, capture_output=True)
    subprocess.run([git_bin, "-C", str(disk_backing), "config", "user.email", "seed@clover.local"], check=True, capture_output=True)
    subprocess.run(
        [git_bin, "-C", str(disk_backing), "remote", "add", "origin", str(remote_bare)],
        check=True,
        capture_output=True,
    )

    # Seed initial MEMORY.md on persistent NVMe backing repo and push to origin main
    (disk_backing / "MEMORY.md").write_text(
        "# Long-Term Server Memory\n- Seeded on NVMe before container boot.\n",
        encoding="utf-8",
    )
    subprocess.run([git_bin, "-C", str(disk_backing), "add", "MEMORY.md"], check=True, capture_output=True)
    subprocess.run([git_bin, "-C", str(disk_backing), "commit", "-m", "seed"], check=True, capture_output=True)
    subprocess.run([git_bin, "-C", str(disk_backing), "push", "-u", "origin", "main"], check=True, capture_output=True)

    # 1. Boot RAM-resident store -> stages .git + working tree into ram_shm_dir & serves reads from RAM
    store = CompanionMemoryStore(
        disk_backing / "people",
        git_repo_dir=disk_backing,
        shm_dir=ram_shm_dir,
        use_shm=True,
        debounce_sec=0.25,
    )
    try:
        st_init = store.get_ram_sync_status()
        assert st_init["in_ram"] is True
        assert Path(st_init["ram_dir"]) == ram_shm_dir.resolve()
        assert (ram_shm_dir / ".git").is_dir()
        assert (ram_shm_dir / "MEMORY.md").is_file()

        cid = store.mint_or_validate_companion_id("")
        rec_seed = store.recall_relevant("project", cid, file_rel_path="MEMORY.md")
        assert rec_seed["ok"] is True
        assert "Seeded on NVMe before container boot" in rec_seed["content"]

        # 2. Write via remember + evolve_skill_or_topic + record_obstacle_recovery_0b:
        #    Verify immediate RAM write AND synchronous NVMe crash-journal mirror BEFORE 0.25s debounce fires!
        rem_out = store.remember(
            "project",
            cid,
            fact="Prefers /dev/shm scratch builds on 4x4090 GPU servers",
            key="gpu_scratch_pref",
            category="preferences_and_style",
            memory_markdown="# Long-Term Server Memory\n- Keep Clover long-term memory in /dev/shm RAM and sync to common Git.\n",
            growth_note="Learned zero-overhead /dev/shm body pulse keeps messages[0] 100% static.",
        )
        assert rem_out["ok"] is True
        assert (ram_shm_dir / "GROWTH_JOURNAL.md").is_file()
        # Instant synchronous crash-journal mirror on persistent NVMe backing dir!
        assert (disk_backing / "GROWTH_JOURNAL.md").is_file()
        assert "zero-overhead /dev/shm body pulse" in (disk_backing / "GROWTH_JOURNAL.md").read_text(encoding="utf-8")
        assert "Keep Clover long-term memory in /dev/shm RAM" in (disk_backing / "MEMORY.md").read_text(encoding="utf-8")

        evo_out = store.evolve_skill_or_topic(
            "project",
            cid,
            action="evolve_skill",
            slug="shm-cuda-build",
            description="Compile CUDA/PTX kernels in /dev/shm/clover-scratch across all CPU cores",
            body_markdown="Run `nvcc -O3` inside `/dev/shm/clover-scratch` for zero-NVMe-wear builds.",
            reason_changed="Initial verified GPU-server RAM build skill",
            verified_outcome=True,
        )
        assert evo_out["ok"] is True
        assert (ram_shm_dir / "skills" / "shm-cuda-build" / "SKILL.md").is_file()
        assert (disk_backing / "skills" / "shm-cuda-build" / "SKILL.md").is_file()

        for n_rec in (1, 2):
            obs_rec = store.record_obstacle_recovery_0b(
                "project",
                cid,
                failed_tool="browser_navigate",
                failed_error=f"TimeoutError #{n_rec} on JSON endpoint",
                recovery_tool="workspace_run_command",
                goal_summary="Fetch JSON release metadata",
                verified=True,
            )
            assert obs_rec["ok"] is True
        assert obs_rec["promoted"] is True
        assert (disk_backing / "skills" / obs_rec["slug"] / "SKILL.md").is_file()

        # Recall hits pure RAM `/dev/shm` working tree
        srch = store.recall_relevant("project", cid, query="nvcc clover-scratch")
        assert srch["ok"] is True
        assert any(h["path"] == "skills/shm-cuda-build/SKILL.md" for h in srch["hits"])

        # 3. Wait for 0.25s debounced background Git commit + push to common `origin main`!
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            st_cur = store.get_ram_sync_status()
            if st_cur["dirty_files"] == 0 and st_cur["sync_status"] == "ram_synced":
                remote_tree = subprocess.run(
                    [git_bin, "--git-dir", str(remote_bare), "ls-tree", "-r", "--name-only", "main"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.splitlines()
                if "skills/shm-cuda-build/SKILL.md" in remote_tree:
                    break
            time.sleep(0.05)

        st_synced = store.get_ram_sync_status()
        assert st_synced["dirty_files"] == 0
        assert st_synced["sync_status"] == "ram_synced"

        remote_files = set(
            subprocess.run(
                [git_bin, "--git-dir", str(remote_bare), "ls-tree", "-r", "--name-only", "main"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()
        )
        assert "MEMORY.md" in remote_files
        assert "GROWTH_JOURNAL.md" in remote_files
        assert "skills/shm-cuda-build/SKILL.md" in remote_files
        assert f"people/{cid}/memory.md" in remote_files
    finally:
        store.close()

    # 4. Verify `flush_all_ram_memory_syncers` (atexit/SIGTERM safety) when debounce_sec is long (60s)!
    ram_shm_dir_2 = tmp_path / "shm-clover-memory-shutdown"
    store_shutdown = CompanionMemoryStore(
        disk_backing / "people",
        git_repo_dir=disk_backing,
        shm_dir=ram_shm_dir_2,
        use_shm=True,
        debounce_sec=60.0,
    )
    try:
        store_shutdown.remember(
            "project",
            cid,
            growth_note="Container SIGTERM pre-stop memory preserved without waiting 60s.",
        )
        assert store_shutdown.get_ram_sync_status()["dirty_files"] >= 1
        flushed_list = flush_all_ram_memory_syncers(timeout=5.0)
        assert flushed_list and flushed_list[0]["ok"] is True
        assert store_shutdown.get_ram_sync_status()["dirty_files"] == 0

        remote_gj = subprocess.run(
            [git_bin, "--git-dir", str(remote_bare), "show", "main:GROWTH_JOURNAL.md"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert "Container SIGTERM pre-stop memory preserved" in remote_gj
    finally:
        store_shutdown.close()
