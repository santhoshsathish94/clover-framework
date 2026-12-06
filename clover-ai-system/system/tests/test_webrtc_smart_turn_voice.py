"""Tests for Track 1: WebRTC Realtime Voice & Vision + `Silero VAD v5` + `Smart-Turn v3.2` + Sub-`400 ms` Clause-Streamed Voice."""
from __future__ import annotations

import base64
from http.server import ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.request

import numpy as np
import pytest

MEDIA_DIR = Path(__file__).resolve().parents[2] / "src" / "models" / "media"
if str(MEDIA_DIR) not in sys.path:
    sys.path.insert(0, str(MEDIA_DIR))

import convert_omni_audio_hg4 as omni_mod  # noqa: E402
from system.direct_sound_organ import (  # noqa: E402
    DirectSoundSenseOrgan,
    stream_text_clauses_to_voice,
)
import system.host_provisioner as hp_mod  # noqa: E402
from system.sense_hear_speak import read_wav_pcm_0b, write_wav_pcm16_0b  # noqa: E402
from system.webrtc_realtime_voice import (  # noqa: E402
    SILERO_FRAME_SAMPLES,
    WEBRTC_FRAME_SAMPLES,
    WEBRTC_OUT_SAMPLE_RATE,
    CloverWebRTCAudioTrack,
    CloverWebRTCSessionManager,
    SileroSmartTurnDetector,
    aiortc_available,
    compute_whisper_log_mel_80x800_0b,
    resolve_turn_vad_model_dir,
)


def _synth_voice_wave_16k(duration_sec: float, freq_hz: float = 220.0, amp: float = 0.35) -> np.ndarray:
    n = int(round(duration_sec * 16000))
    t = np.arange(n, dtype=np.float32) / 16000.0
    sig = amp * (0.65 * np.sin(2.0 * np.pi * freq_hz * t) + 0.35 * np.sin(4.0 * np.pi * freq_hz * t))
    return sig.astype(np.float32)


def test_whisper_log_mel_80x800_aligns_utterance_end_to_column_799() -> None:
    # 1.0s (16,000 samples = 100 mel frames @ 10 ms hop) -> left-padded so energy lands in columns ~700..799!
    utterance_1s = _synth_voice_wave_16k(1.0, freq_hz=440.0, amp=0.5)
    mel = compute_whisper_log_mel_80x800_0b(utterance_1s)
    assert mel.shape == (1, 80, 800)
    assert mel.dtype == np.float32

    left_pad_mean = float(np.mean(mel[0, :, :650]))
    col_799_max = float(np.max(mel[0, :, 799]))
    tail_col_peaks = float(np.mean(np.max(mel[0, :, 700:800], axis=0)))
    assert float(np.max(mel[0, :, :695])) == pytest.approx(left_pad_mean, abs=1e-5)
    assert col_799_max > left_pad_mean + 1.5
    assert tail_col_peaks > left_pad_mean + 1.5

    # > 8.0s (10.0s = 160,000 samples) -> truncated to last 8.0s (128,000 samples) ending at column 799
    first_2s_low = _synth_voice_wave_16k(2.0, freq_hz=180.0, amp=0.3)
    last_8s_high = _synth_voice_wave_16k(8.0, freq_hz=2600.0, amp=0.5)
    mel_long = compute_whisper_log_mel_80x800_0b(np.concatenate([first_2s_low, last_8s_high]))
    assert mel_long.shape == (1, 80, 800)
    # High-frequency bins at column 799 dominate low-frequency bins
    assert float(np.max(mel_long[0, 50:, 799])) > float(np.max(mel_long[0, :15, 799])) + 0.5


def test_silero_smart_turn_onnx_contracts_fast_commit_vs_patient_hold_and_barge_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLOVER_TURN_VAD_DIR", str(tmp_path))
    assert resolve_turn_vad_model_dir() == tmp_path

    silero_calls: list[dict[str, Any]] = []
    smart_turn_calls: list[np.ndarray] = []
    next_smart_turn_logit = [1.4]  # sigmoid(1.4) ~= 0.802 >= 0.50

    class _MockSileroSession:
        def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert output_names == ["output", "stateN"]
            inp = feed["input"]
            st = feed["state"]
            sr = feed["sr"]
            assert inp.shape == (1, 576) and inp.dtype == np.float32
            assert st.shape == (2, 1, 128) and st.dtype == np.float32
            assert sr.shape == () and sr.dtype == np.int64 and int(sr) == 16000
            rms = float(np.sqrt(np.mean(inp[0, 64:] ** 2)))
            prob = 0.92 if rms > 0.03 else 0.04
            silero_calls.append({"prob": prob, "state_sum": float(np.sum(st)), "ctx_norm": float(np.linalg.norm(inp[0, :64]))})
            new_state = st + 1.0
            return [np.array([[prob]], dtype=np.float32), new_state.astype(np.float32)]

    class _MockSmartTurnSession:
        def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert output_names == ["logits"]
            feats = feed["input_features"]
            assert feats.shape == (1, 80, 800) and feats.dtype == np.float32
            smart_turn_calls.append(feats.copy())
            return [np.array([[next_smart_turn_logit[0]]], dtype=np.float32)]

    det = SileroSmartTurnDetector(
        hear_mode="my_voice",
        silero_session=_MockSileroSession(),
        smart_turn_session=_MockSmartTurnSession(),
    )
    assert det.silero_backend == "onnx"
    assert det.smart_turn_backend == "onnx"

    # 1. Speech while Clover is speaking -> instant `barge_in` at 3 frames = 96 ms (< 160 ms)!
    speech_4_frames = _synth_voice_wave_16k(4 * 0.032, freq_hz=240.0, amp=0.35)
    evs_start = det.process_pcm_16k(speech_4_frames, assistant_speaking=True)
    barge_evs = [e for e in evs_start if e["type"] == "barge_in"]
    assert len(barge_evs) == 1
    assert barge_evs[0]["latency_ms"] == 96.0
    assert barge_evs[0]["latency_ms"] < 160.0
    # Verify Silero state carried forward across frames (`0`, `256`, `512`, `768`) and 64-sample context carried
    assert [c["state_sum"] for c in silero_calls[:4]] == [0.0, 256.0, 512.0, 768.0]
    assert silero_calls[1]["ctx_norm"] > 0.0

    # Continue speech (10 more frames) then 7 frames (224 ms) of silence with `complete_prob >= 0.50` -> FAST COMMIT!
    evs_more = det.process_pcm_16k(_synth_voice_wave_16k(10 * 0.032, freq_hz=240.0, amp=0.35))
    assert evs_more == []
    silence_7_frames = np.zeros(7 * SILERO_FRAME_SAMPLES, dtype=np.float32)
    evs_commit = det.process_pcm_16k(silence_7_frames)
    commits = [e for e in evs_commit if e["type"] == "turn_commit"]
    assert len(commits) == 1
    assert commits[0]["reason"] == "smart_turn_complete"
    assert commits[0]["silence_ms"] == 224.0
    assert commits[0]["complete_prob"] == pytest.approx(1.0 / (1.0 + math.exp(-1.4)), abs=1e-3)
    assert len(smart_turn_calls) == 1
    # Verify utterance end aligned to column 799 (not drowned in silence)
    assert float(np.max(smart_turn_calls[0][0, :, 799])) > float(np.mean(smart_turn_calls[0][0, :, :600])) + 0.8

    # Verify Silero recurrent state was reset to zeros on turn commit!
    silero_calls.clear()
    # 2. Incomplete mid-thought pause ("Let me think..."): `complete_prob < 0.50` holds patiently up to ~1,760 ms!
    next_smart_turn_logit[0] = -1.5  # sigmoid(-1.5) ~= 0.182 < 0.50
    det.process_pcm_16k(_synth_voice_wave_16k(12 * 0.032, freq_hz=220.0, amp=0.35))
    assert silero_calls[0]["state_sum"] == 0.0

    # After 224 ms (7 frames) -> `turn_hold`, NO premature `turn_commit`!
    evs_pause_224 = det.process_pcm_16k(np.zeros(7 * SILERO_FRAME_SAMPLES, dtype=np.float32))
    assert [e["type"] for e in evs_pause_224] == ["turn_hold"]
    assert evs_pause_224[0]["complete_prob"] < 0.50

    # Even after 1,280 ms total silence (33 more frames = 40 frames = 1,280 ms) -> STILL holding patiently!
    evs_pause_1280 = det.process_pcm_16k(np.zeros(33 * SILERO_FRAME_SAMPLES, dtype=np.float32))
    assert [e for e in evs_pause_1280 if e["type"] == "turn_commit"] == []

    # At 55 frames total silence (1,760 ms >= 1,750 ms) -> commits cleanly via `max_silence_timeout`!
    evs_pause_timeout = det.process_pcm_16k(np.zeros(15 * SILERO_FRAME_SAMPLES, dtype=np.float32))
    timeout_commits = [e for e in evs_pause_timeout if e["type"] == "turn_commit"]
    assert len(timeout_commits) == 1
    assert timeout_commits[0]["reason"] == "max_silence_timeout"
    assert 1750.0 <= timeout_commits[0]["silence_ms"] <= 1800.0


def test_silero_smart_turn_all_sounds_mode_and_numpy_fallback() -> None:
    # Deterministic NumPy fallback (no ONNX session needed)
    det_np = SileroSmartTurnDetector(hear_mode="my_voice")
    assert det_np.silero_backend == "numpy_fallback"
    assert det_np.smart_turn_backend == "numpy_fallback"

    # Natural harmonic utterance with gentle amplitude taper commits via NumPy fallback
    speech = _synth_voice_wave_16k(0.64, freq_hz=210.0, amp=0.40)
    speech[-2400:] *= np.linspace(1.0, 0.25, 2400, dtype=np.float32)
    evs = det_np.process_pcm_16k(np.concatenate([speech, np.zeros(8 * SILERO_FRAME_SAMPLES, dtype=np.float32)]))
    assert any(e["type"] == "turn_commit" for e in evs)

    # `all_sounds` mode triggers on high-frequency bird-like chirp (> -44 dBFS, >= 160 ms) even when human VAD == 0
    det_world = SileroSmartTurnDetector(
        hear_mode="all_sounds",
        vad_infer_fn=lambda _x, st: (0.05, st),
        smart_turn_infer_fn=lambda _mel: 0.85,
    )
    # High-pitched 5.2 kHz chirp at ~ -28 dBFS (0.04 amplitude) for 6 frames (192 ms >= 160 ms)
    chirp = _synth_voice_wave_16k(6 * 0.032, freq_hz=5200.0, amp=0.045)
    evs_world = det_world.process_pcm_16k(
        np.concatenate([chirp, np.zeros(8 * SILERO_FRAME_SAMPLES, dtype=np.float32)])
    )
    assert any(e["type"] == "speech_start" and e["trigger_ms"] == 160.0 for e in evs_world)
    assert any(e["type"] == "turn_commit" for e in evs_world)


def test_streaming_clause_splitter_and_sub_400ms_understand_sound_stream() -> None:
    splitter = omni_mod.StreamingClauseSplitter(min_clause_chars=24, max_clause_chars=60)
    tokens = [
        "Hello ",
        "Santhosh, ",  # 16 chars (< 24) -> buffered, NOT prematurely split
        "I hear ",
        "v3.",  # digit before '.' -> deferred until next char confirms decimal vs sentence!
        "2 ",
        "working ",
        "great, ",  # >= 24 chars ending in ',' -> Clause 0 emitted immediately!
        "and Tamil ",
        "வணக்கம் சந்தோஷ் ",
        "உடனே வருகிறது!",
    ]
    streamed_out: list[str] = []
    for tok in tokens:
        streamed_out.extend(splitter.push(tok))
    streamed_out.extend(splitter.flush())
    assert len(streamed_out) == 2
    assert streamed_out[0] == "Hello Santhosh, I hear v3.2 working great,"
    assert "வணக்கம் சந்தோஷ்" in streamed_out[1]

    # Prove `Thinker-HG4` ONLY (`0` `Token2WavDiT`) streams Clause 0 BEFORE Clause 1 finishes generating!
    clause1_gate = threading.Event()
    talker_called = False

    class _PoisonTalker:
        def __getattr__(self, name: str) -> Any:
            nonlocal talker_called
            talker_called = True
            raise AssertionError(f"Talker.{name} must NEVER be called during stream_direct_sound_clauses!")

    class _StreamingThinkerMock:
        def generate(self, *, streamer: Any, **_kwargs: Any) -> None:
            # Clause 0 arrives fast (~15 ms in test)
            for tok in ("Hey ", "Santos, ", "I hear your ", "voice clearly, "):
                streamer.put(tok)
            # Hold Clause 1 until test confirms Clause 0 (`audio_clause` index=0 + `ttfa_ms`) already arrived!
            clause1_gate.wait(timeout=2.0)
            for tok in (
                "let me run pytest on the repository right now.\n",
                '{"heard_summary": "Santos asked to run pytest", "tone_and_emotion": "curious", '
                '"sound_events": ["speech"], "language": "en", "needs_workspace_or_web_tools": true}',
            ):
                streamer.put(tok)
            streamer.end()

    class _FullOmniContainerMock:
        thinker = _StreamingThinkerMock()
        talker = _PoisonTalker()
        has_talker = True

    class _MockProcessor:
        def apply_chat_template(self, messages: list[dict[str, Any]], **_kw: Any) -> str:
            assert messages[1]["content"][0]["type"] == "audio"
            return "<|audio_bos|><|AUDIO|><|audio_eos|>"

        def __call__(self, text: list[str], audio: list[np.ndarray], sampling_rate: int = 16000, **_kw: Any) -> dict[str, Any]:
            assert sampling_rate == 16000
            return {"input_ids": np.array([[1, 2, 3]], dtype=np.int64)}

    class _FastMockVoiceOrgan:
        converter_id = "kokoro-82m+mms-tts-tam"

        def synthesize_clauses(self, text: str, **_kw: Any) -> dict[str, Any]:
            sr = 24000
            t = np.linspace(0.0, 0.12, int(sr * 0.12), endpoint=False, dtype=np.float32)
            aud = (0.3 * np.sin(2.0 * np.pi * 260.0 * t)).astype(np.float32)
            return {
                "converter_id": "mms-tts-tam" if "வணக்கம்" in text else "kokoro-82m",
                "clauses_spoken": 1,
                "sample_rate": sr,
                "audio_samples": int(aud.size),
                "audio": aud,
            }

    omni_eng = omni_mod.OmniDirectSoundHG4Engine(
        repo_id="Qwen/Qwen2.5-Omni-3B",
        processor=_MockProcessor(),
        model=_FullOmniContainerMock(),
    )
    organ = DirectSoundSenseOrgan(
        device="cpu",
        omni_engine=omni_eng,
        voice_organ=_FastMockVoiceOrgan(),
        enable_ast_classifier=False,
    )

    gen = organ.stream_direct_sound_clauses(
        _synth_voice_wave_16k(0.5, freq_hz=220.0),
        sample_rate=16000,
        hear_mode="my_voice",
    )

    # Pull Clause 0 WHILE `_StreamingThinkerMock` is still blocked on `clause1_gate`!
    first_evt = next(gen)
    assert first_evt["event"] == "audio_clause"
    assert first_evt["index"] == 0
    assert "Santhosh" in first_evt["text"] and "Santos" not in first_evt["text"]
    assert first_evt["sample_rate"] == 24000
    assert first_evt["wav_base64"] != ""
    assert first_evt["ttfa_ms"] < 400.0
    assert not clause1_gate.is_set()

    # Release Clause 1 + JSON footer and consume remaining stream
    clause1_gate.set()
    rest_evts = list(gen)
    assert talker_called is False

    clause_evts = [first_evt, *[e for e in rest_evts if e["event"] == "audio_clause"]]
    done_evts = [e for e in rest_evts if e["event"] == "done"]
    assert len(clause_evts) == 2
    # Verify JSON metadata footer was NEVER spoken out loud as an audio clause
    assert all("heard_summary" not in c["text"] for c in clause_evts)
    assert len(done_evts) == 1
    assert done_evts[0]["needs_tools"] is True
    assert done_evts[0]["zero_asr"] is True
    assert "Santhosh" in done_evts[0]["heard_summary"]


def test_remote_sense_daemon_ndjson_http_streaming_understand_sound_stream() -> None:
    # Execute the actual `_REMOTE_SENSE_DAEMON_PY` HTTP handler in-process (excluding final `serve_forever()` boot lines)
    src_lines = hp_mod._REMOTE_SENSE_DAEMON_PY.strip().splitlines()
    cut_idx = next(i for i, ln in enumerate(src_lines) if ln.startswith("threading.Thread(target=_prewarm_specialists"))
    daemon_ns: dict[str, Any] = {"__name__": "test_sense_daemon"}
    exec("\n".join(src_lines[:cut_idx]), daemon_ns)  # noqa: S102

    clause2_gate = threading.Event()

    class _StubVoice:
        def synthesize_clauses(self, text: str, **_kw: Any) -> dict[str, Any]:
            aud = np.full(1200, 0.2, dtype=np.float32)
            return {"converter_id": "kokoro-82m", "clauses_spoken": 1, "sample_rate": 24000, "audio_samples": 1200, "audio": aud}

    class _StubDirectSound:
        def stream_direct_sound_clauses(self, pcm: np.ndarray, sr: int, *, voice_organ: Any, **_kw: Any) -> Any:
            t0 = time.perf_counter()
            w0 = base64.b64encode(write_wav_pcm16_0b(voice_organ.synthesize_clauses("Clause one")["audio"], 24000)).decode("ascii")
            yield {
                "event": "audio_clause",
                "index": 0,
                "text": "Hello Santhosh, Clause one is ready,",
                "wav_base64": w0,
                "sample_rate": 24000,
                "ttfa_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            clause2_gate.wait(timeout=2.0)
            yield {
                "event": "audio_clause",
                "index": 1,
                "text": "and here is Clause two right behind it!",
                "wav_base64": w0,
                "sample_rate": 24000,
                "ttfa_ms": 12.0,
            }
            yield {"event": "done", "ok": True, "clauses_emitted": 2, "needs_tools": False}

    daemon_ns["CACHE"]["voice"] = _StubVoice()
    daemon_ns["CACHE"]["direct_sound"] = _StubDirectSound()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), daemon_ns["_H"])
    port = httpd.server_address[1]
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    try:
        in_wav_b64 = base64.b64encode(write_wav_pcm16_0b(_synth_voice_wave_16k(0.3), 16000)).decode("ascii")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/sense/stream",
            data=json.dumps({"op": "understand_sound_stream", "payload": {"wav_base64": in_wav_b64}}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            line0 = json.loads(resp.readline().decode("utf-8"))
            assert line0["event"] == "audio_clause"
            assert line0["index"] == 0
            assert not clause2_gate.is_set()
            clause2_gate.set()
            rest = [json.loads(ln.decode("utf-8")) for ln in resp if ln.strip()]
            assert [r["event"] for r in rest] == ["audio_clause", "done"]
    finally:
        clause2_gate.set()
        httpd.shutdown()
        httpd.server_close()


def test_webrtc_audio_track_20ms_slicing_barge_in_and_video_gate() -> None:
    mgr = CloverWebRTCSessionManager()
    try:
        sess = mgr.create_local_session(conversation_id="conv_live_1", hear_mode="my_voice")
        dc_sent: list[dict[str, Any]] = []

        class _FakeDataChannel:
            label = "clover-events"
            readyState = "open"

            def send(self, payload_str: str) -> None:
                dc_sent.append(json.loads(payload_str))

        sess.attach_data_channel(_FakeDataChannel())

        # 1. Idle outbound track emits exact 20 ms (960 samples @ 48 kHz) digital silence for mobile AEC
        idle_pcm, is_speech = sess.outbound_audio.pop_frame_pcm16()
        assert is_speech is False
        assert idle_pcm.shape == (WEBRTC_FRAME_SAMPLES,)
        assert idle_pcm.dtype == np.int16
        assert int(np.max(np.abs(idle_pcm))) == 0

        # 2. Push 100 ms of 24 kHz clause audio (2,400 samples) -> upsampled to 48 kHz (4,800 samples) -> 5 x 20 ms frames!
        t_24k = np.arange(2400, dtype=np.float32) / 24000.0
        clause_24k = (0.5 * np.sin(2.0 * np.pi * 440.0 * t_24k)).astype(np.float32)
        n_frames = sess.push_pcm_chunk(clause_24k, sample_rate=24000, flush=True)
        assert n_frames == 5
        assert sess.outbound_audio.queued_frames == 5
        assert sess.outbound_audio.queued_ms == 100.0
        assert sess.outbound_audio.is_speaking is True

        # Pop 1 frame via async `recv()` on `CloverWebRTCLoopThread`
        frame0 = mgr.loop_thread.run_coro_sync(sess.outbound_audio.recv(), timeout=2.0)
        assert frame0.sample_rate == WEBRTC_OUT_SAMPLE_RATE
        arr0 = frame0.to_ndarray()
        assert arr0.shape == (1, WEBRTC_FRAME_SAMPLES)
        assert int(np.max(np.abs(arr0))) > 8000
        assert sess.outbound_audio.queued_frames == 4

        # 3. `barge_in()` clears remaining queue in < 20 ms, sets `turn_cancel_event`, and emits `barge_in` on DataChannel!
        t_bi = time.perf_counter()
        bi_evt = sess.barge_in(reason="user_speech")
        elapsed_bi_ms = (time.perf_counter() - t_bi) * 1000.0
        assert elapsed_bi_ms < 20.0
        assert bi_evt["dropped_frames"] == 4
        assert sess.outbound_audio.queued_frames == 0
        assert sess.turn_cancel_event.is_set() is True
        # Late chunks from cancelled turn are rejected automatically
        assert sess.push_pcm_chunk(clause_24k, sample_rate=24000) == 0

        # Wait briefly for loop thread `call_soon_threadsafe` DataChannel dispatch
        deadline = time.monotonic() + 1.0
        while not any(m.get("type") == "barge_in" for m in dc_sent) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert any(m.get("type") == "barge_in" and m.get("dropped_frames") == 4 for m in dc_sent)

        # 4. New turn (`Qwen4-35B` streamed reply) feeds clause-by-clause into WebRTC outbound track
        sess.begin_assistant_turn()

        class _StubVoice:
            def synthesize_clauses(self, txt: str, **_kw: Any) -> dict[str, Any]:
                return {"converter_id": "kokoro-82m", "sample_rate": 24000, "audio": np.full(960, 0.25, dtype=np.float32)}

        qwen_evts = list(
            stream_text_clauses_to_voice(
                ["Checking GPU status right now, ", "all four GPUs look healthy!"],
                _StubVoice(),
                webrtc_session=sess,
            )
        )
        assert len(qwen_evts) == 2
        assert sess.outbound_audio.queued_frames == 4

        # 5. Video track `<= 1080px`, `<= 1 Hz` throttle & `16x16` tile-diff gate
        big_rgb = np.zeros((1440, 1920, 3), dtype=np.uint8)
        big_rgb[:, :, 1] = 180
        assert sess.ingest_video_frame_rgb(big_rgb, now_mono=10.0) is True
        assert sess.latest_video_jpeg_b64 != ""
        # Throttled within < 1.0s
        assert sess.ingest_video_frame_rgb(big_rgb, now_mono=10.4) is False
        # Static identical frame after 1.2s gated by 16x16 tile diff
        assert sess.ingest_video_frame_rgb(big_rgb, now_mono=11.2) is False
        # Changed scene after 1.3s accepted!
        changed_rgb = np.full((720, 1280, 3), 240, dtype=np.uint8)
        assert sess.ingest_video_frame_rgb(changed_rgb, now_mono=11.5) is True
    finally:
        mgr.close_all()


def test_webrtc_session_manager_sdp_offer_answer_negotiation() -> None:
    mgr = CloverWebRTCSessionManager()
    try:
        if not aiortc_available():
            res = mgr.negotiate_offer({"sdp": "v=0\r\n", "type": "offer", "conversation_id": "c1"})
            assert res["ok"] is False
            assert "aiortc" in res["error"]
            return

        from aiortc import RTCPeerConnection, RTCSessionDescription  # type: ignore[import-not-found]

        async def _make_client_offer() -> tuple[Any, str]:
            client_pc = RTCPeerConnection()
            client_pc.createDataChannel("clover-events")
            client_pc.addTransceiver("audio", direction="sendrecv")
            offer = await client_pc.createOffer()
            await client_pc.setLocalDescription(offer)
            return client_pc, client_pc.localDescription.sdp

        client_pc, offer_sdp = mgr.loop_thread.run_coro_sync(_make_client_offer(), timeout=10.0)
        try:
            ans = mgr.negotiate_offer(
                {
                    "sdp": offer_sdp,
                    "type": "offer",
                    "conversation_id": "conv_webrtc_loopback",
                    "hear_mode": "all_sounds",
                }
            )
            assert ans["ok"] is True
            assert ans["type"] == "answer"
            assert "m=audio" in ans["sdp"]
            assert ans["hear_mode"] == "all_sounds"
            assert mgr.get_session(ans["session_id"]) is not None

            async def _apply_answer() -> None:
                await client_pc.setRemoteDescription(
                    RTCSessionDescription(sdp=ans["sdp"], type=ans["type"])
                )

            mgr.loop_thread.run_coro_sync(_apply_answer(), timeout=10.0)
        finally:
            mgr.loop_thread.run_coro_sync(client_pc.close(), timeout=5.0)
    finally:
        mgr.close_all()


def test_mid_thought_pause_then_resumed_speech_commits_full_utterance_fast() -> None:
    smart_turn_probs = iter([0.18, 0.88])
    det = SileroSmartTurnDetector(
        hear_mode="my_voice",
        vad_infer_fn=lambda x, st: (0.95 if float(np.max(np.abs(x[0, 64:]))) > 0.05 else 0.02, st),
        smart_turn_infer_fn=lambda _mel: next(smart_turn_probs),
    )

    # First half: "Let me think..." (10 frames = 320 ms) + 15 frames (480 ms) mid-thought silence
    det.process_pcm_16k(_synth_voice_wave_16k(10 * 0.032, freq_hz=230.0))
    hold_evs = det.process_pcm_16k(np.zeros(15 * SILERO_FRAME_SAMPLES, dtype=np.float32))
    assert [e["type"] for e in hold_evs] == ["turn_hold"]

    # User resumes speaking "...okay, open the repo!" (10 frames = 320 ms) + 7 frames (224 ms) silence
    det.process_pcm_16k(_synth_voice_wave_16k(10 * 0.032, freq_hz=260.0))
    commit_evs = det.process_pcm_16k(np.zeros(7 * SILERO_FRAME_SAMPLES, dtype=np.float32))
    commits = [e for e in commit_evs if e["type"] == "turn_commit"]
    assert len(commits) == 1
    assert commits[0]["reason"] == "smart_turn_complete"
    assert commits[0]["silence_ms"] == 224.0
    # Committed audio preserves BOTH halves + mid-thought pause (> 1,000 ms total duration!)
    assert commits[0]["duration_ms"] >= 1000.0


def test_leading_json_header_and_barge_in_cancel_during_clause_stream() -> None:
    router = omni_mod._OmniStreamingOutputRouter(min_clause_chars=24, max_clause_chars=60)
    chunks = [
        "<think>Listening warmly...</think>\n",
        '{"heard_summary": "Santhosh greeted Clover in Tamil", "tone_and_emotion": "warm", ',
        '"sound_events": ["speech"], "language": "ta", "needs_workspace_or_web_tools": false}\n',
        "வணக்கம் சந்தோஷ், உங்க குரல் கேட்க ரொம்ப மகிழ்ச்சியா இருக்கு, ",
        "இன்னைக்கு என்ன பண்ணலாம்?",
    ]
    clauses: list[str] = []
    for ch in chunks:
        clauses.extend(router.feed(ch))
    tail_c, meta = router.finalize()
    clauses.extend(tail_c)
    assert meta is not None and meta["language"] == "ta"
    assert len(clauses) == 2
    assert clauses[0].startswith("வணக்கம் சந்தோஷ்,")
    assert all("heard_summary" not in c and "<think>" not in c for c in clauses)

    # Verify `cancel_event` stops `stream_text_clauses_to_voice` mid-stream on `barge_in`
    cancel_ev = threading.Event()

    class _VoiceStub:
        def synthesize_clauses(self, _txt: str, **_kw: Any) -> dict[str, Any]:
            return {"converter_id": "kokoro-82m", "sample_rate": 24000, "audio": np.zeros(480, dtype=np.float32)}

    def _tok_gen() -> Any:
        yield "First clause arrives cleanly right here, "
        cancel_ev.set()
        yield "second clause must be aborted immediately on barge in!"

    out_evts = list(stream_text_clauses_to_voice(_tok_gen(), _VoiceStub(), cancel_event=cancel_ev))
    assert len(out_evts) == 1
    assert "First clause" in out_evts[0]["text"]


def test_mocked_sdp_negotiation_and_48k_stereo_inbound_resampling(monkeypatch: pytest.MonkeyPatch) -> None:
    import system.webrtc_realtime_voice as rtc_mod

    class _FakeDesc:
        def __init__(self, sdp: str, type: str) -> None:
            self.sdp = sdp
            self.type = type

    class _FakeSender:
        def __init__(self) -> None:
            self.track: Any = None

        def replaceTrack(self, track: Any) -> None:
            self.track = track

    class _FakeTransceiver:
        kind = "audio"
        direction = "recvonly"

        def __init__(self) -> None:
            self.sender = _FakeSender()

    class _FakePC:
        iceGatheringState = "complete"
        connectionState = "connected"

        def __init__(self) -> None:
            self._handlers: dict[str, Any] = {}
            self._tr = _FakeTransceiver()
            self.remoteDescription: Any = None
            self.localDescription: Any = None
            self.closed = False

        def on(self, event_name: str) -> Any:
            def _decorator(fn: Any) -> Any:
                self._handlers[event_name] = fn
                return fn

            return _decorator

        def getTransceivers(self) -> list[Any]:
            return [self._tr]

        async def setRemoteDescription(self, desc: Any) -> None:
            self.remoteDescription = desc

        async def createAnswer(self) -> Any:
            return _FakeDesc(sdp="v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n", type="answer")

        async def setLocalDescription(self, desc: Any) -> None:
            self.localDescription = desc

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(rtc_mod, "_AIORTC_AVAILABLE", True)
    monkeypatch.setattr(rtc_mod, "RTCPeerConnection", _FakePC)
    monkeypatch.setattr(rtc_mod, "RTCSessionDescription", _FakeDesc)

    committed_turns: list[dict[str, Any]] = []
    done_ev = threading.Event()

    def _on_commit(_sess: Any, ev: dict[str, Any]) -> None:
        committed_turns.append(ev)
        done_ev.set()

    mgr = CloverWebRTCSessionManager(on_turn_commit=_on_commit)
    try:
        ans = mgr.negotiate_offer(
            {
                "sdp": "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n",
                "type": "offer",
                "conversation_id": "conv_mock_sdp",
                "hear_mode": "my_voice",
            }
        )
        assert ans["ok"] is True
        assert ans["type"] == "answer"
        sess = mgr.get_session(ans["session_id"])
        assert sess is not None
        assert sess.pc._tr.direction == "sendrecv"
        assert isinstance(sess.pc._tr.sender.track, CloverWebRTCAudioTrack)

        # Feed 48 kHz stereo `int16` audio + 260 ms silence -> resampled to 16 kHz mono -> triggers `on_turn_commit`!
        sess.turn_detector = SileroSmartTurnDetector(
            hear_mode="my_voice",
            vad_infer_fn=lambda x, st: (0.92 if float(np.max(np.abs(x[0, 64:]))) > 0.05 else 0.01, st),
            smart_turn_infer_fn=lambda _mel: 0.91,
        )
        t_48k = np.arange(int(0.40 * 48000), dtype=np.float32) / 48000.0
        mono_48k = np.round(0.4 * np.sin(2.0 * np.pi * 240.0 * t_48k) * 32767.0).astype(np.int16)
        stereo_48k = np.stack([mono_48k, mono_48k], axis=0)  # planar (2, N)
        sess.handle_inbound_pcm(stereo_48k, 48000)
        sess.handle_inbound_pcm(np.zeros((2, int(0.28 * 48000)), dtype=np.int16), 48000)

        assert done_ev.wait(timeout=2.0)
        assert len(committed_turns) == 1
        assert committed_turns[0]["reason"] == "smart_turn_complete"
        assert mgr.close_session(ans["session_id"]) is True
        assert mgr.get_session(ans["session_id"]) is None
    finally:
        mgr.close_all()


def test_web_studio_realtime_webrtc_nat_topology_guest_409_and_sub_400ms_relay_streaming(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error
    import system.webrtc_realtime_voice as rtc_mod
    from system.speaker_voice_lock import SpeakerVoiceLockManager
    from system.web_studio_server import (
        RELAY_ALLOWED_POST_PATHS,
        UI_HTML_PATH,
        CloverStudioRuntime,
        create_web_studio_server,
    )

    # 1. CRITICAL NAT TOPOLOGY INVARIANT: `/api/realtime/session` MUST terminate at edge, NEVER HTTP-relayed!
    assert "/api/realtime/session" not in RELAY_ALLOWED_POST_PATHS
    assert "/api/realtime/control" not in RELAY_ALLOWED_POST_PATHS
    assert "/api/realtime/turn-stream" in RELAY_ALLOWED_POST_PATHS

    # Verify UI WakeLock + WebRTC DOM & script wiring
    ui_html = UI_HTML_PATH.read_text(encoding="utf-8")
    assert 'id="clover-webrtc-audio"' in ui_html
    assert "acquireLiveWakeLock" in ui_html
    assert "releaseLiveWakeLock" in ui_html
    assert "visibilitychange" in ui_html
    assert "/api/realtime/session" in ui_html

    class _FakeDesc:
        def __init__(self, sdp: str, type: str) -> None:
            self.sdp = sdp
            self.type = type

    class _FakeSender:
        def replaceTrack(self, _track: Any) -> None:
            return

    class _FakeTransceiver:
        kind = "audio"
        direction = "sendrecv"

        def __init__(self) -> None:
            self.sender = _FakeSender()

    class _FakePC:
        iceGatheringState = "complete"
        connectionState = "connected"

        def on(self, _ev: str) -> Any:
            return lambda fn: fn

        def getTransceivers(self) -> list[Any]:
            return [_FakeTransceiver()]

        async def setRemoteDescription(self, _desc: Any) -> None:
            return

        async def createAnswer(self) -> Any:
            return _FakeDesc("v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n", "answer")

        async def setLocalDescription(self, desc: Any) -> None:
            self.localDescription = desc

        async def close(self) -> None:
            return

    monkeypatch.setattr(rtc_mod, "_AIORTC_AVAILABLE", True)
    monkeypatch.setattr(rtc_mod, "RTCPeerConnection", _FakePC)
    monkeypatch.setattr(rtc_mod, "RTCSessionDescription", _FakeDesc)

    # 2. Verify unconnected public guest receives 409 on `POST /api/realtime/session`
    monkeypatch.setenv("CLOVER_GROUP_MODE", "1")
    rt_guest = CloverStudioRuntime(workspace_root=tmp_path / "ws_g", state_root=tmp_path / "st_g")
    srv_guest = create_web_studio_server(rt_guest, host="127.0.0.1", port=0)
    g_port = srv_guest.server_address[1]
    threading.Thread(target=srv_guest.serve_forever, daemon=True).start()
    try:
        req_409 = urllib.request.Request(
            f"http://127.0.0.1:{g_port}/api/realtime/session",
            data=json.dumps({"sdp": "v=0\r\n", "type": "offer"}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{g_port}",
                "X-Clover-Token": rt_guest.csrf_token,
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_409:
            urllib.request.urlopen(req_409, timeout=5.0)
        try:
            assert exc_409.value.code == 409
        finally:
            exc_409.value.close()
    finally:
        srv_guest.shutdown()
        srv_guest.server_close()
        rt_guest.close()
        monkeypatch.delenv("CLOVER_GROUP_MODE", raising=False)

    # 3. Verify `k3` edge WebRTC session -> `:8795` `/api/realtime/turn-stream` streams Clause 0 in < 400 ms!
    clause1_gate = threading.Event()
    rt_host = CloverStudioRuntime(
        workspace_root=tmp_path / "ws_host",
        state_root=tmp_path / "st_host",
        host_native=True,
    )
    # Bypass Stage-A Klatt vocal-tract synthetic check on pure 240Hz test wave while keeping voice-lock status active
    rt_host.speaker_voice_lock = SpeakerVoiceLockManager()

    def _mock_sense_stream(op: str, _payload: dict[str, Any], **_kw: Any) -> Any:
        assert op == "understand_sound_stream"
        wav0 = base64.b64encode(write_wav_pcm16_0b(np.full(2400, 0.25, dtype=np.float32), 24000)).decode("ascii")
        yield {
            "event": "audio_clause",
            "index": 0,
            "text": "Hello Santhosh, Clause zero is already speaking,",
            "wav_base64": wav0,
            "sample_rate": 24000,
            "voice_engine": "kokoro-82m",
            "ttfa_ms": 18.5,
        }
        clause1_gate.wait(timeout=3.0)
        yield {
            "event": "audio_clause",
            "index": 1,
            "text": "and Clause one streamed right behind it!",
            "wav_base64": wav0,
            "sample_rate": 24000,
            "voice_engine": "kokoro-82m",
            "ttfa_ms": 18.5,
        }
        yield {
            "event": "done",
            "ok": True,
            "heard_summary": "Hi Clover!",
            "direct_reply": "Hello Santhosh, Clause zero is already speaking, and Clause one streamed right behind it!",
            "sound_events": ["speech"],
            "needs_tools": False,
        }

    rt_host._invoke_sense_stream = _mock_sense_stream  # type: ignore[method-assign]
    srv_host = create_web_studio_server(rt_host, host="127.0.0.1", port=0)
    h_port = srv_host.server_address[1]
    threading.Thread(target=srv_host.serve_forever, daemon=True).start()

    rt_k3 = CloverStudioRuntime(workspace_root=tmp_path / "ws_k3", state_root=tmp_path / "st_k3")
    rt_k3._relay_upstream_url = f"http://127.0.0.1:{h_port}"
    rt_k3._relay_daemon_token = rt_host.daemon_token
    rt_k3._relay_human_token = rt_host.human_token
    srv_k3 = create_web_studio_server(rt_k3, host="127.0.0.1", port=0)
    k3_port = srv_k3.server_address[1]
    threading.Thread(target=srv_k3.serve_forever, daemon=True).start()

    try:
        conv_id = "conv_rtc_edge"
        req_sdp = urllib.request.Request(
            f"http://127.0.0.1:{k3_port}/api/realtime/session",
            data=json.dumps(
                {
                    "sdp": "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n",
                    "type": "offer",
                    "conversation_id": conv_id,
                    "hear_mode": "all_sounds",
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{k3_port}",
                "X-Clover-Token": rt_k3.csrf_token,
            },
            method="POST",
        )
        with urllib.request.urlopen(req_sdp, timeout=5.0) as resp:
            sdp_ans = json.loads(resp.read().decode("utf-8"))
        assert sdp_ans["ok"] is True
        # Confirm session lives on k3 edge (NOT relayed to host!)
        sess_k3 = rt_k3.webrtc_mgr.get_session(sdp_ans["session_id"])
        assert sess_k3 is not None
        assert rt_host._webrtc_mgr is None

        # Trigger turn commit on a background thread (matching `CloverWebRTCSession.handle_inbound_pcm`)
        # and verify Clause 0 lands in `sess_k3.outbound_audio` in < 400 ms WHILE Clause 1 is still gated!
        t_commit = time.perf_counter()
        commit_th = threading.Thread(
            target=rt_k3._handle_webrtc_turn_commit,
            args=(
                sess_k3,
                {
                    "type": "turn_commit",
                    "reason": "smart_turn_complete",
                    "hear_mode": "all_sounds",
                    "pcm_f32": _synth_voice_wave_16k(0.5, freq_hz=230.0),
                    "sample_rate": 16000,
                },
            ),
            daemon=True,
        )
        commit_th.start()
        deadline_c0 = time.monotonic() + 2.0
        while sess_k3.outbound_audio.queued_frames == 0 and time.monotonic() < deadline_c0:
            time.sleep(0.005)
        ttfa_relay_ms = (time.perf_counter() - t_commit) * 1000.0
        assert sess_k3.outbound_audio.queued_frames > 0
        assert not clause1_gate.is_set(), "Clause 0 must stream to k3 WebRTC audio track BEFORE Clause 1 finishes!"
        assert ttfa_relay_ms < 400.0, f"Expected <400ms relay WebRTC TTFA, got {ttfa_relay_ms:.1f}ms"

        clause1_gate.set()
        commit_th.join(timeout=3.0)
        assert any(e.get("type") == "TURN_DONE" for e in sess_k3.sent_events_log)
    finally:
        clause1_gate.set()
        srv_k3.shutdown()
        srv_k3.server_close()
        srv_host.shutdown()
        srv_host.server_close()
        rt_k3.close()
        rt_host.close()


def test_webrtc_per_owner_cap_no_loop_deadlock_error_cleanup_and_im_end_fast_clause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import system.webrtc_realtime_voice as rtc_mod

    # 1. Verify defaults (`max_sessions == 64`, `max_sessions_per_owner == 4`), non-deadlocking eviction,
    #    global ceiling protection across tenants, and failed SDP cleanup!
    default_mgr = CloverWebRTCSessionManager()
    assert default_mgr.max_sessions == 64
    assert default_mgr.max_sessions_per_owner == 4
    default_mgr.close_all()

    created_pcs: list[Any] = []
    fail_next_sdp = False

    class _FakeDesc:
        def __init__(self, sdp: str, type: str) -> None:
            self.sdp = sdp
            self.type = type

    class _FakeSender:
        def replaceTrack(self, _t: Any) -> None:
            return

    class _FakeTransceiver:
        kind = "audio"
        direction = "sendrecv"

        def __init__(self) -> None:
            self.sender = _FakeSender()

    class _FakePC:
        iceGatheringState = "complete"
        connectionState = "connected"

        def __init__(self) -> None:
            self.closed = False
            self.localDescription: Any = None
            self._tr = _FakeTransceiver()
            created_pcs.append(self)

        def on(self, _ev: str) -> Any:
            return lambda fn: fn

        def getTransceivers(self) -> list[Any]:
            return [self._tr]

        async def setRemoteDescription(self, _desc: Any) -> None:
            if fail_next_sdp:
                raise ValueError("Corrupt SDP m-line")

        async def createAnswer(self) -> Any:
            return _FakeDesc("v=0\r\nm=audio 9 RTP 111\r\n", "answer")

        async def setLocalDescription(self, desc: Any) -> None:
            self.localDescription = desc

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(rtc_mod, "_AIORTC_AVAILABLE", True)
    monkeypatch.setattr(rtc_mod, "RTCPeerConnection", _FakePC)
    monkeypatch.setattr(rtc_mod, "RTCSessionDescription", _FakeDesc)

    mgr = CloverWebRTCSessionManager(max_sessions=5, max_sessions_per_owner=4)
    try:
        # Owner B opens 1 live call
        ans_b = mgr.negotiate_offer({"sdp": "v=0\r\n", "type": "offer"}, owner_id="owner_b")
        assert ans_b["ok"] is True

        # Owner A opens 4 calls (fills per-owner cap of 4 and global cap of 5)
        a_sids: list[str] = []
        for i in range(4):
            ans_a = mgr.negotiate_offer(
                {"sdp": "v=0\r\n", "type": "offer", "conversation_id": f"ca_{i}"},
                owner_id="owner_a",
            )
            assert ans_a["ok"] is True
            a_sids.append(ans_a["session_id"])

        # 5th call from Owner A evicts ONLY Owner A's oldest session (`a_sids[0]`) without loop self-deadlock!
        t0 = time.perf_counter()
        ans_a5 = mgr.negotiate_offer({"sdp": "v=0\r\n", "type": "offer"}, owner_id="owner_a", timeout=2.0)
        elapsed_evict_ms = (time.perf_counter() - t0) * 1000.0
        assert ans_a5["ok"] is True
        assert elapsed_evict_ms < 500.0
        assert mgr.get_session(a_sids[0]) is None
        assert created_pcs[1].closed is True  # Owner A's oldest PC closed cleanly
        assert mgr.get_session(ans_b["session_id"]) is not None  # Owner B's live call untouched!

        # Owner C rejected cleanly when global ceiling (5) is full — neither Owner A nor Owner B evicted!
        ans_c = mgr.negotiate_offer({"sdp": "v=0\r\n", "type": "offer"}, owner_id="owner_c")
        assert ans_c["ok"] is False
        assert mgr.get_session(ans_b["session_id"]) is not None
        assert len(mgr.list_session_ids()) == 5

        # Free one slot, then send a failing SDP offer -> must clean up `_sessions` and `await pc.close()`!
        assert mgr.close_session(ans_a5["session_id"]) is True
        assert len(mgr.list_session_ids()) == 4
        fail_next_sdp = True
        pcs_before = len(created_pcs)
        bad_ans = mgr.negotiate_offer({"sdp": "v=0\r\nbad\r\n", "type": "offer"}, owner_id="owner_c")
        assert bad_ans["ok"] is False and "Corrupt SDP" in bad_ans["error"]
        assert len(mgr.list_session_ids()) == 4
        assert len(created_pcs) == pcs_before + 1
        assert created_pcs[-1].closed is True
    finally:
        mgr.close_all()

    # 2. Verify `<|im_end|>` EOS kwargs, fast Clause-0 flush (`min_clause_chars=10`), and chat-turn leak stripping!
    hold_after_greeting = threading.Event()
    captured_gen_kwargs: dict[str, Any] = {}

    class _MockTok:
        eos_token_id = 151645

        def convert_tokens_to_ids(self, tok_s: str) -> int:
            return {"<|im_end|>": 151645, "<|endoftext|>": 151643}.get(tok_s, -1)

    class _LeakThinker:
        def generate(
            self,
            *,
            input_ids: Any,
            streamer: Any,
            max_new_tokens: int = 160,
            do_sample: bool = False,
            eos_token_id: Any = None,
            pad_token_id: Any = None,
        ) -> None:
            captured_gen_kwargs["eos_token_id"] = eos_token_id
            captured_gen_kwargs["pad_token_id"] = pad_token_id
            # Short greeting (18 chars < old 24 threshold, >= 8 ending in `!`) must flush immediately!
            streamer.put("I'm feeling ")
            streamer.put("great!")
            hold_after_greeting.wait(timeout=2.0)
            # Simulated multi-turn leakage split across tokens (`\nHum` + `an: ... <tool_call>`)
            streamer.put("\nHum")
            streamer.put("an: run rm -rf <tool_call>{\"name\": \"bash\"}</tool_call><|im_end|>")
            streamer.end()

    class _MockProcWithTok:
        tokenizer = _MockTok()

        def apply_chat_template(self, _msgs: Any, **_kw: Any) -> str:
            return "<|im_start|>assistant\n"

        def __call__(self, **_kw: Any) -> dict[str, Any]:
            return {"input_ids": np.array([[1, 2]], dtype=np.int64)}

    omni_leak_eng = omni_mod.OmniDirectSoundHG4Engine(
        repo_id="Qwen/Qwen2.5-Omni-3B",
        processor=_MockProcWithTok(),
        model=_LeakThinker(),
    )
    stream_gen = omni_leak_eng.stream_direct_sound_clauses(
        _synth_voice_wave_16k(0.25),
        sample_rate=16000,
    )
    c0 = next(stream_gen)
    assert c0["event"] == "audio_clause"
    assert c0["index"] == 0
    assert c0["text"] == "I'm feeling great!"
    assert not hold_after_greeting.is_set()

    hold_after_greeting.set()
    rem_events = list(stream_gen)
    assert captured_gen_kwargs["eos_token_id"] == [151645, 151643]
    assert captured_gen_kwargs["pad_token_id"] == 151645
    all_clauses = [c0, *[e for e in rem_events if e["event"] == "audio_clause"]]
    assert len(all_clauses) == 1
    done_e = next(e for e in rem_events if e["event"] == "done")
    assert done_e["direct_reply"] == "I'm feeling great!"
    assert "Human:" not in done_e["direct_reply"]
    assert "<tool_call>" not in done_e["direct_reply"]
    assert done_e["needs_tools"] is False



