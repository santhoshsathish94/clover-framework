from __future__ import annotations

import base64
import http.cookies
import json
import os
import re
import socket
import struct
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from system.coordinator_brain import BrainStepRequest, BrainStepResponse
from system.group_rooms import GROUP_COOKIE_NAME, GroupRoomRegistry, parse_group_invite_input
from system.tests.test_speaker_voice_lock import _synth_klatt_utterance
from system.web_studio_server import (
    _CURRENT_COMPANION_CVAR,
    _CURRENT_TESTER_CVAR,
    CloverStudioRuntime,
    ScryptPasswordGate,
    create_web_studio_server,
)


def _extract_cookie_pair(resp_headers: Any, cookie_name: str) -> str:
    all_sc = resp_headers.get_all("Set-Cookie") or []
    for raw_sc in all_sc:
        jar = http.cookies.SimpleCookie()
        jar.load(raw_sc)
        if cookie_name in jar:
            return f"{cookie_name}={jar[cookie_name].value}"
    return ""


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], Any]:
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return int(resp.status), body, resp.headers
    except urllib.error.HTTPError as exc:
        try:
            raw_err = exc.read().decode("utf-8")
            err_body = json.loads(raw_err) if raw_err else {}
        finally:
            exc.close()
        return int(exc.code), err_body, exc.headers


def test_csrf_refresh_endpoint_leave_group_and_backward_compat_local_mode(tmp_path: Path) -> None:
    rt = CloverStudioRuntime(workspace_root=tmp_path / "loc_ws", state_root=tmp_path / "loc_state")
    rt._active_brain_fn = lambda req: BrainStepResponse(model_id="local-0b", final_answer="Local OK")
    srv = create_web_studio_server(rt, host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Local single-user dev works out of the box (`("project", True)`)
        c_boot, boot, _ = _http_json(f"{base}/api/bootstrap")
        assert c_boot == 200 and boot["ok"] is True
        assert boot["group"]["in_group"] is False

        # 2. Stale X-Clover-Token returns 403 `Invalid or missing X-Clover-Token`, then `/api/csrf` recovers!
        bad_c, bad_b, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Ping"},
            headers={"X-Clover-Token": "stale_cached_token_from_phone"},
        )
        assert bad_c == 403 and "Invalid or missing X-Clover-Token" in bad_b["error"]

        csrf_c, csrf_b, _ = _http_json(f"{base}/api/csrf")
        assert csrf_c == 200 and csrf_b["csrf_token"] == rt.csrf_token
        good_c, good_b, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Ping"},
            headers={"X-Clover-Token": csrf_b["csrf_token"]},
        )
        assert good_c == 200 and good_b["result"]["final_answer"] == "Local OK"

        # 3. Create group -> verify current -> leave group clears cookie cleanly
        gc_code, gc_body, gc_hdrs = _http_json(
            f"{base}/api/groups/create",
            method="POST",
            payload={"name": "Switch Test", "owner_name": "Tester"},
        )
        assert gc_code == 200
        g_ck = _extract_cookie_pair(gc_hdrs, GROUP_COOKIE_NAME)
        cur_c, cur_b, _ = _http_json(f"{base}/api/groups/current", headers={"Cookie": g_ck})
        assert cur_c == 200 and cur_b["in_group"] is True and cur_b["name"] == "Switch Test"

        lv_c, lv_b, lv_hdrs = _http_json(f"{base}/api/groups/leave", method="POST", payload={}, headers={"Cookie": g_ck})
        assert lv_c == 200 and lv_b["in_group"] is False
        assert "Max-Age=0" in "\n".join(lv_hdrs.get_all("Set-Cookie") or [])
    finally:
        srv.shutdown()
        srv.server_close()
        rt.close()


def test_group_room_registry_persistence_rate_limit_rotation_and_revocation(tmp_path: Path) -> None:
    state_dir = tmp_path / "reg_state"
    reg = GroupRoomRegistry(state_dir)

    grp, owner, owner_cookie = reg.create_group("Arun's Lab", "Arun", ssh_target="root@203.0.113.10:2222")
    assert grp["group_id"].startswith("grp_") and len(grp["group_id"]) == 16
    assert grp["invite_secret"].startswith("cap_") and len(grp["invite_secret"]) == 36
    assert len(grp["join_code"]) == 8
    assert owner["member_id"].startswith("mem_") and owner["role"] == "owner"
    assert reg.store_path.is_file()
    assert reg.cookie_secret_path.is_file()

    # Reload from disk into a fresh GroupRoomRegistry instance -> state & cookie remain valid!
    reg2 = GroupRoomRegistry(state_dir)
    v_grp, v_mem, v_status = reg2.verify_cookie(f"{GROUP_COOKIE_NAME}={owner_cookie}")
    assert v_status == "ok" and v_grp is not None and v_mem is not None
    assert v_grp["name"] == "Arun's Lab"
    assert v_mem["name"] == "Arun"

    # Join by capability + parse_group_invite_input
    p_gid, p_cap, p_code = parse_group_invite_input(
        f"https://api.cloverframework.com/g/{grp['group_id']}#{grp['invite_secret']}"
    )
    assert p_gid == grp["group_id"] and p_cap == grp["invite_secret"] and p_code == ""
    _, f1, f1_cookie = reg2.join_group_by_capability(p_gid, p_cap, "Karthik")
    assert f1["role"] == "member" and f1["name"] == "Karthik"

    # Join-code rate limiting: 5 bad attempts -> 6th blocked for that IP, while another IP succeeds!
    for _ in range(5):
        with pytest.raises(PermissionError):
            reg2.join_group_by_code("ZZZZZZZZ", "Attacker", client_ip="198.51.100.44")
    with pytest.raises(RuntimeError, match="Too many failed join code attempts"):
        reg2.join_group_by_code(grp["join_code"], "Attacker", client_ip="198.51.100.44")

    _, f2, f2_cookie = reg2.join_group_by_code(grp["join_code"], "Divya", client_ip="198.51.100.99")
    assert f2["name"] == "Divya"
    assert reg2.verify_cookie(f2_cookie)[2] == "ok"

    # Non-owner cannot rotate or revoke
    with pytest.raises(PermissionError):
        reg2.rotate_invite(grp["group_id"], f1["member_id"])
    with pytest.raises(PermissionError):
        reg2.revoke_member(grp["group_id"], f1["member_id"], f2["member_id"])

    # Owner revokes f2 -> f2 cookie immediately invalid (`member_revoked`), f1 still active!
    assert reg2.revoke_member(grp["group_id"], owner["member_id"], f2["member_id"]) is True
    assert reg2.verify_cookie(f2_cookie)[2] == "member_revoked"
    assert reg2.verify_cookie(f1_cookie)[2] == "ok"

    # Owner rotates invite -> old cap_secret & old join_code rejected, new cap_secret works!
    old_cap = grp["invite_secret"]
    old_code = grp["join_code"]
    rot = reg2.rotate_invite(grp["group_id"], owner["member_id"])
    assert rot["invite_secret"] != old_cap and rot["join_code"] != old_code
    with pytest.raises(PermissionError):
        reg2.join_group_by_capability(grp["group_id"], old_cap, "Latecomer")
    with pytest.raises(PermissionError):
        reg2.join_group_by_code(old_code, "Latecomer", client_ip="198.51.100.55")
    _, f3, f3_cookie = reg2.join_group_by_capability(grp["group_id"], rot["invite_secret"], "Meena")
    assert f3["name"] == "Meena" and reg2.verify_cookie(f3_cookie)[2] == "ok"


def test_group_a_vs_group_b_hard_wall_shared_friends_voice_lock_revoke_and_rotate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLOVER_AUTO_CONNECT_SSH", "root@80.15.7.37:51109")
    monkeypatch.setenv("CLOVER_PREWARM_BRAIN_PREFIX", "0")

    # Spin up 3 distinct GPU upstream hosts: Primary Group #1, Group A, and Group B
    seen_calls: dict[str, list[tuple[str, str, str]]] = {"primary": [], "group_a": [], "group_b": []}

    def _make_upstream(tag: str) -> tuple[CloverStudioRuntime, Any, int]:
        u_rt = CloverStudioRuntime(
            workspace_root=tmp_path / f"{tag}_ws",
            state_root=tmp_path / f"{tag}_state",
        )

        def _brain(req: BrainStepRequest) -> BrainStepResponse:
            cur_t = str(_CURRENT_TESTER_CVAR.get())
            if cur_t != "_sys_warmup" and "Extract durable user profile facts" not in req.encoded_goal:
                seen_calls[tag].append(
                    (
                        cur_t,
                        str(_CURRENT_COMPANION_CVAR.get()),
                        req.encoded_goal[-40:],
                    )
                )
            return BrainStepResponse(model_id=f"{tag}-35b", final_answer=f"Handled by {tag}")

        u_rt._active_brain_fn = _brain
        u_srv = create_web_studio_server(u_rt, host="127.0.0.1", port=0)
        threading.Thread(target=u_srv.serve_forever, daemon=True).start()
        return u_rt, u_srv, int(u_srv.server_address[1])

    prim_rt, prim_srv, prim_port = _make_upstream("primary")
    ga_rt, ga_srv, ga_port = _make_upstream("group_a")
    gb_rt, gb_srv, gb_port = _make_upstream("group_b")

    gate = ScryptPasswordGate.from_dict(
        ScryptPasswordGate.create_config_dict("owner-bootstrap-pass-2026!", allowed_hosts=["api.cloverframework.com"])
    )
    relay_rt = CloverStudioRuntime(
        workspace_root=tmp_path / "relay_ws",
        state_root=tmp_path / "relay_state",
        relay_upstream_url=f"http://127.0.0.1:{prim_port}",
        relay_daemon_token=prim_rt.daemon_token,
        relay_human_token=prim_rt.human_token,
    )
    relay_srv = create_web_studio_server(relay_rt, host="127.0.0.1", port=0, auth_gate=gate)
    r_port = int(relay_srv.server_address[1])
    threading.Thread(target=relay_srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{r_port}"

    try:
        # 1. Verify Group #1 auto-seeded for CLOVER_AUTO_CONNECT_SSH & primary_group_invite.txt written!
        inv_file = relay_rt.state_root / "primary_group_invite.txt"
        assert inv_file.is_file()
        primary_inv_url = inv_file.read_text(encoding="utf-8").strip()
        assert primary_inv_url.startswith("https://api.cloverframework.com/g/grp_")
        prim_gid, prim_cap, _ = parse_group_invite_input(primary_inv_url)
        assert prim_gid.startswith("grp_") and prim_cap.startswith("cap_")

        # 2. Verify GET / and GET /g/<group_id> return Cache-Control: no-store, no-cache, must-revalidate + GET /api/csrf works!
        for check_path in ("/", f"/g/{prim_gid}"):
            with urllib.request.urlopen(f"{base}{check_path}", timeout=5.0) as r_html:
                cc_hdr = r_html.headers.get("Cache-Control", "")
                assert "no-store" in cc_hdr and "no-cache" in cc_hdr and "must-revalidate" in cc_hdr
                html_txt = r_html.read().decode("utf-8")
                assert relay_rt.csrf_token in html_txt

        code_csrf, csrf_out, _ = _http_json(f"{base}/api/csrf")
        assert code_csrf == 200 and csrf_out["csrf_token"] == relay_rt.csrf_token

        # 3. Password bootstrap `/api/auth/unlock` works WITHOUT X-Clover-Token (stale phone HTML fix!) & mints Group #1 Owner cookie!
        u_code, u_body, u_hdrs = _http_json(
            f"{base}/api/auth/unlock",
            method="POST",
            payload={"password": "owner-bootstrap-pass-2026!", "owner_name": "Santhosh"},
        )
        assert u_code == 200 and u_body["ok"] is True
        assert u_body["group"]["group_id"] == prim_gid
        prim_owner_cookie = _extract_cookie_pair(u_hdrs, GROUP_COOKIE_NAME)
        assert prim_owner_cookie.startswith(f"{GROUP_COOKIE_NAME}={prim_gid}.")

        # Friend joins Group #1 via capability link WITHOUT any prior cookie or CSRF header!
        j1_code, j1_body, j1_hdrs = _http_json(
            f"{base}/api/groups/join",
            method="POST",
            payload={"group_id": prim_gid, "capability": prim_cap, "member_name": "Ramesh"},
        )
        assert j1_code == 200 and j1_body["ok"] is True and j1_body["connected"] is True
        prim_friend_cookie = _extract_cookie_pair(j1_hdrs, GROUP_COOKIE_NAME)
        s_p1, sol_p1, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Hello from Ramesh's phone"},
            headers={"Cookie": prim_friend_cookie, "X-Clover-Token": relay_rt.csrf_token},
        )
        assert s_p1 == 200 and sol_p1["result"]["final_answer"] == "Handled by primary"

        # 4. External Team A & Team B create isolated Group A & Group B (NO prior CSRF token needed!)
        ca_code, ca_body, ca_hdrs = _http_json(
            f"{base}/api/groups/create",
            method="POST",
            payload={"name": "Group Alpha", "owner_name": "Alice"},
        )
        cb_code, cb_body, cb_hdrs = _http_json(
            f"{base}/api/groups/create",
            method="POST",
            payload={"name": "Group Beta", "owner_name": "Bob"},
        )
        assert ca_code == 200 and cb_code == 200
        gid_a, cap_a = ca_body["group_id"], ca_body["invite_secret"]
        gid_b = cb_body["group_id"]
        assert gid_a != gid_b and gid_a != prim_gid
        assert ca_body["ssh_public_key"].startswith("ssh-ed25519 ")
        assert cb_body["ssh_public_key"].startswith("ssh-ed25519 ")
        assert ca_body["ssh_public_key"] != cb_body["ssh_public_key"]
        cookie_owner_a = _extract_cookie_pair(ca_hdrs, GROUP_COOKIE_NAME)
        cookie_owner_b = _extract_cookie_pair(cb_hdrs, GROUP_COOKIE_NAME)

        # Before Group A or B connects an SSH host, NEITHER can touch Primary Group #1 (`409` hard wall!)
        s_unconn, _, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Try reaching primary GPU"},
            headers={"Cookie": cookie_owner_a, "X-Clover-Token": relay_rt.csrf_token},
        )
        assert s_unconn == 409
        assert len(seen_calls["primary"]) == 1

        # Connect Group A's isolated SSHHostManager to `ga_port` (Group B still unconnected!)
        mgr_a = relay_rt.get_or_create_tenant_ssh_mgr(gid_a)
        mgr_a.local_studio_port = ga_port
        mgr_a._remote_daemon_token = ga_rt.daemon_token
        mgr_a._remote_human_token = ga_rt.human_token
        mgr_a.status["connected"] = True
        monkeypatch.setattr(mgr_a, "check_tunnel_health", lambda: True)

        # Group B STILL blocked (`409`) — hard wall between Group B and Group A!
        sb_wall, _, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Try reaching Group A"},
            headers={"Cookie": cookie_owner_b, "X-Clover-Token": relay_rt.csrf_token},
        )
        assert sb_wall == 409
        assert len(seen_calls["group_a"]) == 0

        # Connect Group B's isolated SSHHostManager to `gb_port` -> routes strictly to `group_b`!
        mgr_b = relay_rt.get_or_create_tenant_ssh_mgr(gid_b)
        mgr_b.local_studio_port = gb_port
        mgr_b._remote_daemon_token = gb_rt.daemon_token
        mgr_b._remote_human_token = gb_rt.human_token
        mgr_b.status["connected"] = True
        monkeypatch.setattr(mgr_b, "check_tunnel_health", lambda: True)

        sb_ok, sb_res, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Run on Group B"},
            headers={"Cookie": cookie_owner_b, "X-Clover-Token": relay_rt.csrf_token},
        )
        assert sb_ok == 200 and sb_res["result"]["final_answer"] == "Handled by group_b"
        assert len(seen_calls["group_b"]) == 1 and len(seen_calls["group_a"]) == 0

        # 5. Friend 1 & Friend 2 join Group A via capability link (ZERO prior CSRF cookie/header!)
        f1_code, f1_body, f1_hdrs = _http_json(
            f"{base}/api/groups/join",
            method="POST",
            payload={"group_id": gid_a, "capability": cap_a, "member_name": "FriendOne"},
        )
        f2_code, f2_body, f2_hdrs = _http_json(
            f"{base}/api/groups/join",
            method="POST",
            payload={"group_id": gid_a, "capability": cap_a, "member_name": "FriendTwo"},
        )
        assert f1_code == 200 and f2_code == 200
        assert f1_body["connected"] is True and f2_body["connected"] is True
        mid_f1 = f1_body["member_id"]
        mid_f2 = f2_body["member_id"]
        assert mid_f1 != mid_f2
        assert f1_body["companion_id"] == f"{gid_a}_{mid_f1}"
        assert f2_body["companion_id"] == f"{gid_a}_{mid_f2}"
        cookie_f1 = _extract_cookie_pair(f1_hdrs, GROUP_COOKIE_NAME)
        cookie_f2 = _extract_cookie_pair(f2_hdrs, GROUP_COOKIE_NAME)

        # Both Friend 1 and Friend 2 share Group A's GPU server while keeping separate companion identities & profiles!
        s_f1, res_f1, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Hello from Friend 1"},
            headers={"Cookie": cookie_f1, "X-Clover-Token": relay_rt.csrf_token},
        )
        s_f2, res_f2, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Hello from Friend 2"},
            headers={"Cookie": cookie_f2, "X-Clover-Token": relay_rt.csrf_token},
        )
        assert s_f1 == 200 and s_f2 == 200
        assert res_f1["result"]["final_answer"] == "Handled by group_a"
        assert res_f2["result"]["final_answer"] == "Handled by group_a"
        comp_ids_seen = [c[1] for c in seen_calls["group_a"]]
        assert f"{gid_a}_{mid_f1}" in comp_ids_seen
        assert f"{gid_a}_{mid_f2}" in comp_ids_seen

        # Verify CompanionMemoryStore profiles & SpeakerVoiceLockManager keys are isolated per member inside Group A!
        _, mem_prof_f1, _ = _http_json(f"{base}/api/companion/memory?companion_id={gid_a}_{mid_f2}", headers={"Cookie": cookie_f1})
        _, mem_prof_f2, _ = _http_json(f"{base}/api/companion/memory", headers={"Cookie": cookie_f2})
        # Even when Friend 1 tries passing `?companion_id=<Friend 2>`, server enforces Friend 1's own group member ID!
        assert mem_prof_f1["profile"]["name"] == "FriendOne"
        assert mem_prof_f2["profile"]["name"] == "FriendTwo"

        pcm_low = _synth_klatt_utterance(f0_hz=122.0, vtl_scale=0.86, duration_sec=1.6, seed=11)
        pcm_high = _synth_klatt_utterance(f0_hz=215.0, vtl_scale=1.18, duration_sec=1.6, seed=22)
        d1 = ga_rt.speaker_voice_lock.evaluate(pcm_low, 16000, session_key=f"{gid_a}_{mid_f1}", mode="my_voice")
        d2 = ga_rt.speaker_voice_lock.evaluate(pcm_high, 16000, session_key=f"{gid_a}_{mid_f2}", mode="my_voice")
        assert d1.accepted is True and d2.accepted is True
        # Friend 1's voice is rejected under Friend 2's lock while Friend 2's own voice is accepted!
        cross_check = ga_rt.speaker_voice_lock.evaluate(pcm_low, 16000, session_key=f"{gid_a}_{mid_f2}", mode="my_voice")
        assert cross_check.accepted is False and cross_check.reject_reason == "other_speaker"
        # Friend 1 resetting voice lock resets ONLY Friend 1's session_key, leaving Friend 2's voiceprint locked!
        vr_code, vr_out, _ = _http_json(
            f"{base}/api/voice/reset",
            method="POST",
            payload={"session_key": f"{gid_a}_{mid_f2}"},
            headers={"Cookie": cookie_f1, "X-Clover-Token": relay_rt.csrf_token},
        )
        assert vr_code == 200 and vr_out["session_key"] == f"{gid_a}_{mid_f1}"
        assert ga_rt.speaker_voice_lock.get_session_status(f"{gid_a}_{mid_f1}")["centroid_count"] == 0
        assert ga_rt.speaker_voice_lock.get_session_status(f"{gid_a}_{mid_f2}")["centroid_count"] >= 1

        # Non-owner Friend 1 cannot revoke Friend 2, rotate link, or overwrite Group A's SSH server!
        for forbidden_path, forbidden_body in (
            ("/api/groups/revoke-member", {"member_id": mid_f2}),
            ("/api/groups/rotate-invite", {}),
            ("/api/host/connect", {"ssh": "root@198.51.100.200:22"}),
        ):
            f_code, _, _ = _http_json(
                f"{base}{forbidden_path}",
                method="POST",
                payload=forbidden_body,
                headers={"Cookie": cookie_f1, "X-Clover-Token": relay_rt.csrf_token},
            )
            assert f_code == 403

        # 6. Open a live WebSocket for Friend 2 on local server to also test WS revocation, then Owner revokes Friend 2!
        rev_code, rev_body, _ = _http_json(
            f"{base}/api/groups/revoke-member",
            method="POST",
            payload={"member_id": mid_f2},
            headers={"Cookie": cookie_owner_a, "X-Clover-Token": relay_rt.csrf_token},
        )
        assert rev_code == 200 and rev_body["revoked"] is True
        active_mids = [m["member_id"] for m in rev_body["members"]]
        assert mid_f1 in active_mids and mid_f2 not in active_mids

        # Friend 2's cookie is IMMEDIATELY rejected (`401`) on both GET and POST, while Friend 1 keeps working (`200`)!
        f2_cur_code, f2_cur_body, _ = _http_json(f"{base}/api/groups/current", headers={"Cookie": cookie_f2})
        f2_sol_code, _, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Should be rejected"},
            headers={"Cookie": cookie_f2, "X-Clover-Token": relay_rt.csrf_token},
        )
        assert f2_cur_code == 401 and f2_cur_body.get("revoked") is True
        assert f2_sol_code == 401

        f1_ok_code, _, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Friend 1 still active"},
            headers={"Cookie": cookie_f1, "X-Clover-Token": relay_rt.csrf_token},
        )
        assert f1_ok_code == 200

        # 7. Owner rotates Group A invite link -> old cap_a fails (`401`), new cap succeeds (`200`)!
        rot_code, rot_body, _ = _http_json(
            f"{base}/api/groups/rotate-invite",
            method="POST",
            payload={},
            headers={"Cookie": cookie_owner_a, "X-Clover-Token": relay_rt.csrf_token},
        )
        assert rot_code == 200
        new_cap_a = rot_body["invite_secret"]
        assert new_cap_a != cap_a

        old_join_code, _, _ = _http_json(
            f"{base}/api/groups/join",
            method="POST",
            payload={"group_id": gid_a, "capability": cap_a, "member_name": "ExMember"},
        )
        assert old_join_code == 401

        new_join_code, new_join_body, _ = _http_json(
            f"{base}/api/groups/join",
            method="POST",
            payload={"group_id": gid_a, "capability": new_cap_a, "member_name": "FriendThree"},
        )
        assert new_join_code == 200 and new_join_body["member_name"] == "FriendThree"
    finally:
        for s in (relay_srv, prim_srv, ga_srv, gb_srv):
            s.shutdown()
            s.server_close()
        for r in (relay_rt, prim_rt, ga_rt, gb_rt):
            r.close()


def test_selfhost_cloudflared_tunnel_seed_and_ws_member_revocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLOVER_PREWARM_BRAIN_PREFIX", "0")
    rt = CloverStudioRuntime(
        host_native=True,
        workspace_root=tmp_path / "sh_ws",
        state_root=tmp_path / "sh_state",
    )
    rt._active_brain_fn = lambda req: BrainStepResponse(model_id="local-35b", final_answer="Tunnel OK")
    srv = create_web_studio_server(rt, host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. `start_host.sh --tunnel=cloudflared` calls `/api/groups/seed-primary` with daemon bearer token
        sp_code, sp_body, _ = _http_json(
            f"{base}/api/groups/seed-primary",
            method="POST",
            payload={"base_url": "https://bright-clover-gpu.trycloudflare.com", "enable_tunnel": True},
            headers={"Authorization": f"Bearer {rt.daemon_token}"},
        )
        assert sp_code == 200 and sp_body["ok"] is True
        assert sp_body["invite_url"].startswith("https://bright-clover-gpu.trycloudflare.com/g/grp_")
        gid, cap, _ = parse_group_invite_input(sp_body["invite_url"])
        owner_cookie = f"{GROUP_COOKIE_NAME}={sp_body['owner_cookie']}"

        # 2. Unauthenticated visitor arriving via `Host: bright-clover-gpu.trycloudflare.com` is blocked (`409`)!
        unauth_code, _, _ = _http_json(
            f"{base}/api/solve",
            method="POST",
            payload={"goal": "Scanner probe"},
            headers={
                "Host": "bright-clover-gpu.trycloudflare.com",
                "Origin": "https://bright-clover-gpu.trycloudflare.com",
                "X-Clover-Token": rt.csrf_token,
            },
        )
        assert unauth_code == 409

        # Cross-origin from a DIFFERENT trycloudflare subdomain is rejected (`403`)!
        xorig_code, _, _ = _http_json(
            f"{base}/api/groups/join",
            method="POST",
            payload={"group_id": gid, "capability": cap, "member_name": "Evil"},
            headers={
                "Host": "bright-clover-gpu.trycloudflare.com",
                "Origin": "https://evil-other.trycloudflare.com",
            },
        )
        assert xorig_code == 403

        # 3. Phone user joins via trycloudflare Host/Origin + opens WebSocket, then Owner revokes them mid-session!
        pj_code, pj_body, pj_hdrs = _http_json(
            f"{base}/api/groups/join",
            method="POST",
            payload={"group_id": gid, "capability": cap, "member_name": "PhoneFriend"},
            headers={
                "Host": "bright-clover-gpu.trycloudflare.com",
                "Origin": "https://bright-clover-gpu.trycloudflare.com",
            },
        )
        assert pj_code == 200 and pj_body["connected"] is True
        phone_mid = pj_body["member_id"]
        phone_cookie = _extract_cookie_pair(pj_hdrs, GROUP_COOKIE_NAME)

        ws_sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        try:
            ws_key = base64.b64encode(b"abcdef0123456789").decode("ascii")
            ws_req = (
                f"GET /ws?token={rt.csrf_token}&after_seq=0 HTTP/1.1\r\n"
                "Host: bright-clover-gpu.trycloudflare.com\r\n"
                "Origin: https://bright-clover-gpu.trycloudflare.com\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                f"Cookie: {phone_cookie}\r\n\r\n"
            ).encode("ascii")
            ws_sock.sendall(ws_req)
            hdr_buf = bytearray()
            while b"\r\n\r\n" not in hdr_buf:
                hdr_buf.extend(ws_sock.recv(1))
            assert b"101 Switching Protocols" in hdr_buf

            def _recv_ws_frame() -> tuple[int, bytes]:
                b0, b1 = ws_sock.recv(2)
                op = b0 & 0x0F
                ln = b1 & 0x7F
                if ln == 126:
                    ln = struct.unpack("!H", ws_sock.recv(2))[0]
                elif ln == 127:
                    ln = struct.unpack("!Q", ws_sock.recv(8))[0]
                data = bytearray()
                while len(data) < ln:
                    data.extend(ws_sock.recv(ln - len(data)))
                return op, bytes(data)

            op0, payload0 = _recv_ws_frame()
            assert op0 == 0x1 and json.loads(payload0.decode("utf-8"))["type"] == "STREAM_OPEN"

            # Owner revokes PhoneFriend while WebSocket is open!
            rv_code, _, _ = _http_json(
                f"{base}/api/groups/revoke-member",
                method="POST",
                payload={"member_id": phone_mid},
                headers={"Cookie": owner_cookie, "X-Clover-Token": rt.csrf_token},
            )
            assert rv_code == 200

            raw_cmd = json.dumps({"op": "ping", "req_id": "p_after_revoke"}).encode("utf-8")
            mask = b"\xaa\xbb\xcc\xdd"
            masked = bytes(b ^ mask[i % 4] for i, b in enumerate(raw_cmd))
            ws_sock.sendall(struct.pack("!BB", 0x81, 0x80 | len(raw_cmd)) + mask + masked)
            op_err, payload_err = _recv_ws_frame()
            assert op_err == 0x1
            err_msg = json.loads(payload_err.decode("utf-8"))
            assert err_msg["type"] == "error" and err_msg["code"] == 401
        finally:
            ws_sock.close()

        # Verify start_host.sh & web_studio_ui.html clean markers
        sys_root = Path(__file__).resolve().parents[2]
        sh_src = (sys_root / "scripts" / "start_host.sh").read_text(encoding="utf-8")
        assert "--tunnel=cloudflared" in sh_src
        assert "trycloudflare.com" in sh_src
        assert "/api/groups/seed-primary" in sh_src

        ui_src = (sys_root / "system" / "web_studio_ui.html").read_text(encoding="utf-8")
        for marker in (
            'id="group-invite-modal"',
            'id="group-connected-card"',
            'id="group-onboarding-card"',
            'id="btn-copy-group-invite"',
            'id="btn-rotate-group-invite"',
            "/api/groups/join",
            "/api/groups/create",
            "/api/csrf",
        ):
            assert marker in ui_src
        code_only = re.sub(r"/\*.*?\*/", "", ui_src, flags=re.S)
        code_only = re.sub(r"//[^\n]*", "", code_only)
        assert ".innerHTML" not in code_only
        assert "csrfToken" not in code_only
    finally:
        srv.shutdown()
        srv.server_close()
        rt.close()
