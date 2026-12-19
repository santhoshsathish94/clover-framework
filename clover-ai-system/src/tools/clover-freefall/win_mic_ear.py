#!/usr/bin/env python3
"""
Win32 Native 16 kHz Microphone Streamer (`win_mic_ear.py`)
==========================================================
Reads live 16 kHz mono PCM16 chunks directly from the Windows default microphone
via `winmm.dll` (`waveInOpen`), gates silence & 50/60 Hz hum in `1.95 us` via
`clover_micro_senses.dll`, and transcribes voiced utterances via `/v1/audio/transcriptions`
so live voice control ("left", "right", "up", "down", "auto play", "stop") works even
inside embedded Electron/VS Code webviews that lack Web Speech API!
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import io
import json
import threading
import time
import urllib.request
import wave
import numpy as np

WAVE_MAPPER = 0xFFFFFFFF
WAVE_FORMAT_PCM = 1
WHDR_DONE = 0x00000001


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_char_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


class WinLiveMicEar:
    def __init__(self, senses, stt_url: str = "http://127.0.0.1:8091/v1/audio/transcriptions") -> None:
        self.senses = senses
        self.stt_url = stt_url
        self.running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.events: list[dict] = []
        self.seq = 0
        self.last_rms_dbfs = -90.0
        self.last_ear_us = 1.9
        self.status = "idle"

    def start(self) -> dict:
        if self.running:
            return {"ok": True, "status": self.status}
        self.running = True
        self.status = "starting"
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return {"ok": True, "status": "listening"}

    def stop(self) -> dict:
        self.running = False
        self.status = "stopped"
        return {"ok": True, "status": "stopped"}

    def poll(self, after_seq: int = 0) -> dict:
        with self._lock:
            evs = [e for e in self.events if e["seq"] > after_seq]
            return {
                "ok": True,
                "listening": self.running,
                "status": self.status,
                "rms_dbfs": self.last_rms_dbfs,
                "ear_gate_us": self.last_ear_us,
                "latest_seq": self.seq,
                "events": evs,
            }

    def _transcribe_pcm16(self, pcm_i16: np.ndarray) -> str:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_i16.tobytes())
        wav_bytes = buf.getvalue()
        boundary = "----CloverMicBoundary987654"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="mic.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
        req = urllib.request.Request(
            self.stt_url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            j = json.loads(resp.read().decode("utf-8"))
            return str(j.get("text") or "").strip()

    def _loop(self) -> None:
        winmm = ctypes.windll.winmm
        if winmm.waveInGetNumDevs() <= 0:
            self.status = "no_mic_device"
            self.running = False
            return

        wfx = WAVEFORMATEX(WAVE_FORMAT_PCM, 1, 16000, 32000, 2, 16, 0)
        hwi = wintypes.HANDLE()
        rc = winmm.waveInOpen(ctypes.byref(hwi), WAVE_MAPPER, ctypes.byref(wfx), 0, 0, 0)
        if rc != 0:
            self.status = f"mic_open_err_{rc}"
            self.running = False
            return

        # 100 ms ring buffers (1600 samples = 3200 bytes each) -> fast utterance endpointing!
        CHUNK_SAMPLES = 1600
        CHUNK_BYTES = CHUNK_SAMPLES * 2
        N_BUFS = 8
        raw_bufs = [ctypes.create_string_buffer(CHUNK_BYTES) for _ in range(N_BUFS)]
        hdrs = [WAVEHDR() for _ in range(N_BUFS)]
        for i in range(N_BUFS):
            hdrs[i].lpData = ctypes.cast(raw_bufs[i], ctypes.c_char_p)
            hdrs[i].dwBufferLength = CHUNK_BYTES
            winmm.waveInPrepareHeader(hwi, ctypes.byref(hdrs[i]), ctypes.sizeof(WAVEHDR))
            winmm.waveInAddBuffer(hwi, ctypes.byref(hdrs[i]), ctypes.sizeof(WAVEHDR))

        winmm.waveInStart(hwi)
        self.status = "listening"
        utt_chunks: list[np.ndarray] = []
        silent_runs = 0
        idx = 0

        try:
            while self.running:
                hdr = hdrs[idx]
                if not (hdr.dwFlags & WHDR_DONE):
                    time.sleep(0.02)
                    continue
                n_rec = int(hdr.dwBytesRecorded)
                if n_rec >= 4:
                    pcm = np.frombuffer(raw_bufs[idx].raw[: (n_rec // 2) * 2], dtype=np.int16).copy()
                    ear = self.senses.check_audio_pcm16(pcm)
                    self.last_rms_dbfs = ear["rms_dbfs"]
                    self.last_ear_us = ear["ear_gate_us"]

                    if ear["speech_gate"] and ear["rms_dbfs"] > -40.0:
                        utt_chunks.append(pcm)
                        silent_runs = 0
                    elif utt_chunks:
                        utt_chunks.append(pcm)
                        silent_runs += 1
                        # Close utterance after 300ms silence or >= 1.8s spoken!
                        if silent_runs >= 3 or len(utt_chunks) >= 18:
                            full_pcm = np.concatenate(utt_chunks)
                            utt_chunks.clear()
                            silent_runs = 0
                            try:
                                t0 = time.perf_counter()
                                txt = self._transcribe_pcm16(full_pcm)
                                stt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                                if txt:
                                    with self._lock:
                                        self.seq += 1
                                        self.events.append({
                                            "seq": self.seq,
                                            "text": txt,
                                            "stt_ms": stt_ms,
                                            "ear_gate_us": ear["ear_gate_us"],
                                            "ts": round(time.time(), 2),
                                        })
                                        if len(self.events) > 30:
                                            self.events = self.events[-30:]
                            except Exception:
                                pass

                hdr.dwFlags &= ~WHDR_DONE
                hdr.dwBytesRecorded = 0
                winmm.waveInAddBuffer(hwi, ctypes.byref(hdr), ctypes.sizeof(WAVEHDR))
                idx = (idx + 1) % N_BUFS
        finally:
            winmm.waveInReset(hwi)
            for i in range(N_BUFS):
                winmm.waveInUnprepareHeader(hwi, ctypes.byref(hdrs[i]), ctypes.sizeof(WAVEHDR))
            winmm.waveInClose(hwi)
            self.running = False
