#!/usr/bin/env python3
"""
Clover Desktop Control Agent (`clover_desktop_control.py`) — Tier B Integration

Single-file, auditable AnyDesk-style GUI screen control agent for Clover Studio.
- Zero mandatory pip dependencies on Windows 10/11 (pure Python 3.10+ stdlib:
  `ctypes.windll.user32` / `gdi32`, `zlib`, `struct`, `urllib.request`).
- Automatically upgrades to `mss` + `Pillow` JPEG encoding if installed, with
  `pyautogui` + `mss` fallback on macOS/Linux.
- Hardware-level physical `Esc` instant kill-switch on Windows via `SetWindowsHookExW`
  (`WH_KEYBOARD_LL`), inspecting `KBDLLHOOKSTRUCT.vkCode == 0x1B` and
  `(flags & 0x10) == 0` (`LLKHF_INJECTED == 0`) so Clover's own injected keys never
  false-trigger while a human `Esc` press revokes the lease in <20ms.
- Strictly GUI-only (`observe`, `click`, `move`, `type`, `key`, `scroll`, `revoke`):
  NEVER executes shell commands, and refuses typing into Windows Security,
  Credential UI, UAC, 1Password, Bitwarden, or KeePass windows.

Usage:
    python clover_desktop_control.py --server https://api.cloverframework.com --pair-code <CODE>
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import io
import json
import os
import re
import signal
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from typing import Any, Callable

IS_WINDOWS = sys.platform == "win32"

# Optional acceleration libraries (never required on Windows 10/11)
try:
    import mss  # type: ignore
except ImportError:
    mss = None

try:
    from PIL import Image  # type: ignore
except ImportError:
    Image = None

try:
    import pyautogui  # type: ignore

    pyautogui.FAILSAFE = True
except ImportError:
    pyautogui = None

# ============================================================================
# Local AGENTS.md Safety Constants
# ============================================================================

HEARTBEAT_INTERVAL_S = 2.0
HEARTBEAT_MAX_SILENCE_S = 5.0

SENSITIVE_WINDOW_TITLE_RE = re.compile(
    r"(?:"
    r"windows\s+security|"
    r"credential\s*(?:ui|manager)|"
    r"user\s+account\s+control|"
    r"\buac\b|"
    r"smartscreen|"
    r"1password|"
    r"bitwarden|"
    r"keepass(?:xc)?|"
    r"lastpass|"
    r"dashlane|"
    r"proton\s*pass"
    r")",
    re.IGNORECASE,
)

SENSITIVE_PROCESS_NAMES = frozenset(
    {
        "consent.exe",
        "credentialuibroker.exe",
        "credwiz.exe",
        "1password.exe",
        "bitwarden.exe",
        "keepass.exe",
        "keepassxc.exe",
    }
)

FORBIDDEN_OPS = frozenset(
    {"exec", "shell", "cmd", "powershell", "bash", "sh", "eval", "run_command", "spawn"}
)

CLOVER_INJECTED_TAG = 0x434C5652  # "CLVR" marker on injected INPUT.dwExtraInfo


# ============================================================================
# Pure-Stdlib PNG & BMP Encoders (Zero-Dependency Screenshot Serialization)
# ============================================================================


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_bgra_to_png(bgra: bytes | bytearray, width: int, height: int) -> bytes:
    """Converts top-down 32-bit BGRA pixels into valid compressed PNG bytes via stdlib."""
    expected = width * height * 4
    if len(bgra) < expected:
        raise ValueError(f"BGRA buffer too short ({len(bgra)} < {expected})")

    # C-speed slice swap from BGRA -> RGBA across the full frame
    rgba = bytearray(bgra[:expected])
    rgba[0::4], rgba[2::4] = bgra[2:expected:4], bgra[0:expected:4]
    rgba[3::4] = b"\xff" * (width * height)

    stride = width * 4
    scanlines = bytearray((stride + 1) * height)
    mv_src = memoryview(rgba)
    mv_dst = memoryview(scanlines)
    for row in range(height):
        dst_off = row * (stride + 1)
        src_off = row * stride
        mv_dst[dst_off] = 0  # PNG filter 0 (None)
        mv_dst[dst_off + 1 : dst_off + 1 + stride] = mv_src[src_off : src_off + stride]

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # 8-bit RGBA
    compressed = zlib.compress(bytes(scanlines), level=3)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def encode_bgra_to_bmp(bgra: bytes | bytearray, width: int, height: int) -> bytes:
    """Converts top-down 32-bit BGRA pixels into a valid 32-bpp BMP image via stdlib."""
    expected = width * height * 4
    payload = bytes(bgra[:expected])
    file_header_size = 14
    info_header_size = 40
    offset = file_header_size + info_header_size
    file_size = offset + len(payload)

    bmp_file_header = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, offset)
    # Negative height indicates top-down DIB
    bmp_info_header = struct.pack(
        "<IiiHHIIiiII",
        info_header_size,
        width,
        -height,
        1,
        32,
        0,
        len(payload),
        2835,
        2835,
        0,
        0,
    )
    return bmp_file_header + bmp_info_header + payload


# ============================================================================
# Windows 10/11 Native Backend (`ctypes.windll.user32` / `gdi32` / `kernel32`)
# ============================================================================

if IS_WINDOWS:
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    kernel32 = ctypes.windll.kernel32

    ULONG_PTR = (
        ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32
    )
    LRESULT = ctypes.c_ssize_t

    # Input constants
    INPUT_MOUSE = 0
    INPUT_KEYBOARD = 1

    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_MIDDLEDOWN = 0x0020
    MOUSEEVENTF_MIDDLEUP = 0x0040
    MOUSEEVENTF_WHEEL = 0x0800
    MOUSEEVENTF_VIRTUALDESK = 0x4000
    MOUSEEVENTF_ABSOLUTE = 0x8000

    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_UNICODE = 0x0004

    # Virtual Screen Metrics
    SM_XVIRTUALSCREEN = 76
    SM_YVIRTUALSCREEN = 77
    SM_CXVIRTUALSCREEN = 78
    SM_CYVIRTUALSCREEN = 79
    SM_CXSCREEN = 0
    SM_CYSCREEN = 1

    # GDI constants
    SRCCOPY = 0x00CC0020
    CAPTUREBLT = 0x40000000
    DIB_RGB_COLORS = 0
    BI_RGB = 0

    # Low-Level Keyboard Hook constants
    WH_KEYBOARD_LL = 13
    WM_KEYDOWN = 0x0100
    WM_SYSKEYDOWN = 0x0104
    WM_QUIT = 0x0012
    VK_ESCAPE = 0x1B
    LLKHF_INJECTED = 0x00000010
    LLKHF_LOWER_IL_INJECTED = 0x00000002

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    VK_MAP: dict[str, tuple[int, bool]] = {
        "enter": (0x0D, False),
        "return": (0x0D, False),
        "escape": (0x1B, False),
        "esc": (0x1B, False),
        "tab": (0x09, False),
        "backspace": (0x08, False),
        "delete": (0x2E, True),
        "space": (0x20, False),
        "arrowup": (0x26, True),
        "up": (0x26, True),
        "arrowdown": (0x28, True),
        "down": (0x28, True),
        "arrowleft": (0x25, True),
        "left": (0x25, True),
        "arrowright": (0x27, True),
        "right": (0x27, True),
        "home": (0x24, True),
        "end": (0x23, True),
        "pageup": (0x21, True),
        "pagedown": (0x22, True),
    }

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    class INPUT(ctypes.Structure):
        _fields_ = [
            ("type", wintypes.DWORD),
            ("u", _INPUT_UNION),
        ]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [
            ("bmiHeader", BITMAPINFOHEADER),
            ("bmiColors", wintypes.DWORD * 3),
        ]

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("vkCode", wintypes.DWORD),
            ("scanCode", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    LOWLEVELKEYBOARDPROC = ctypes.WINFUNCTYPE(
        LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM
    )

    # Explicit 64-bit safe Win32 function prototypes
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT

    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND

    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int

    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int

    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    user32.SetWindowsHookExW.argtypes = [
        ctypes.c_int,
        LOWLEVELKEYBOARDPROC,
        wintypes.HINSTANCE,
        wintypes.DWORD,
    ]
    user32.SetWindowsHookExW.restype = wintypes.HHOOK

    user32.CallNextHookEx.argtypes = [
        wintypes.HHOOK,
        ctypes.c_int,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    user32.CallNextHookEx.restype = LRESULT

    user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
    user32.UnhookWindowsHookEx.restype = wintypes.BOOL

    user32.GetMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
    ]
    user32.GetMessageW.restype = wintypes.BOOL

    user32.PostThreadMessageW.argtypes = [
        wintypes.DWORD,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    user32.PostThreadMessageW.restype = wintypes.BOOL

    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.TranslateMessage.restype = wintypes.BOOL
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.restype = LRESULT

    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int

    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
    ]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.BitBlt.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
    ]
    gdi32.BitBlt.restype = wintypes.BOOL
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL

    gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.POINTER(BITMAPINFO),
        wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int


def enable_windows_dpi_awareness() -> None:
    """Enables Per-Monitor V2 DPI awareness so capture and SendInput map 1:1."""
    if not IS_WINDOWS:
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


# ============================================================================
# Physical `Esc` Kill-Switch (`WH_KEYBOARD_LL` on Windows)
# ============================================================================


class PhysicalEscapeKillSwitch:
    """
    Runs a dedicated daemon thread with `SetWindowsHookExW(WH_KEYBOARD_LL, ...)`.
    Inspects `KBDLLHOOKSTRUCT.vkCode == 0x1B` (`VK_ESCAPE`) and `(flags & 0x10) == 0`
    (`LLKHF_INJECTED == 0`) so Clover's own injected Escape keys never false-trigger,
    while a human physical `Esc` sets `revoked_event` in <20ms and notifies Studio.
    """

    def __init__(
        self,
        revoked_event: threading.Event,
        on_physical_escape: Callable[[str], None],
    ) -> None:
        self.revoked_event = revoked_event
        self.on_physical_escape = on_physical_escape
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._hook_handle: Any = None
        self._hook_proc_ref: Any = None  # Strong ref prevents GC of ctypes callback
        self._ready = threading.Event()
        self.installed = False

    def start(self) -> bool:
        if not IS_WINDOWS:
            return False
        self._thread = threading.Thread(
            target=self._hook_loop,
            name="clover-esc-killswitch",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait(timeout=2.0)
        return self.installed

    def _hook_loop(self) -> None:
        self._thread_id = int(kernel32.GetCurrentThreadId())

        def _low_level_kb_proc(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0 and w_param in (WM_KEYDOWN, WM_SYSKEYDOWN):
                kb = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                is_injected = (
                    (kb.flags & LLKHF_INJECTED) != 0
                    or (kb.flags & LLKHF_LOWER_IL_INJECTED) != 0
                    or kb.dwExtraInfo == CLOVER_INJECTED_TAG
                )
                if kb.vkCode == VK_ESCAPE and not is_injected:
                    if not self.revoked_event.is_set():
                        self.revoked_event.set()
                        threading.Thread(
                            target=self.on_physical_escape,
                            args=("physical_escape_key",),
                            daemon=True,
                        ).start()
            return int(user32.CallNextHookEx(self._hook_handle, n_code, w_param, l_param))

        self._hook_proc_ref = LOWLEVELKEYBOARDPROC(_low_level_kb_proc)
        hmod = kernel32.GetModuleHandleW(None)
        self._hook_handle = user32.SetWindowsHookExW(
            WH_KEYBOARD_LL, self._hook_proc_ref, hmod, 0
        )
        if not self._hook_handle:
            self._hook_handle = user32.SetWindowsHookExW(
                WH_KEYBOARD_LL, self._hook_proc_ref, None, 0
            )

        self.installed = bool(self._hook_handle)
        self._ready.set()
        if not self.installed:
            return

        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        if self._hook_handle:
            user32.UnhookWindowsHookEx(self._hook_handle)
            self._hook_handle = None

    def stop(self) -> None:
        if IS_WINDOWS and self._thread_id:
            user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)


# ============================================================================
# Cross-Platform GUI Controller (Pure Win32 Primary + macOS/Linux Fallback)
# ============================================================================


class DesktopGuiController:
    def __init__(self, max_width: int = 1920, image_format: str = "auto") -> None:
        self.max_width = max(640, int(max_width))
        self.image_format = image_format.lower()
        enable_windows_dpi_awareness()

    def get_foreground_window_info(self) -> dict[str, Any]:
        """Returns active foreground window title and process executable name."""
        if IS_WINDOWS:
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return {
                    "hwnd": 0,
                    "title": "",
                    "process": "",
                    "secure_desktop_or_none": True,
                }
            length = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 2)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()

            proc_name = ""
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value:
                hproc = kernel32.OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value
                )
                if hproc:
                    try:
                        exe_buf = ctypes.create_unicode_buffer(1024)
                        exe_len = wintypes.DWORD(1024)
                        if kernel32.QueryFullProcessImageNameW(
                            hproc, 0, exe_buf, ctypes.byref(exe_len)
                        ):
                            proc_name = os.path.basename(exe_buf.value).lower()
                    finally:
                        kernel32.CloseHandle(hproc)

            return {
                "hwnd": int(hwnd),
                "title": title,
                "process": proc_name,
                "secure_desktop_or_none": False,
            }

        # macOS / Linux best-effort active window title
        if pyautogui is not None and hasattr(pyautogui, "getActiveWindowTitle"):
            try:
                title = str(pyautogui.getActiveWindowTitle() or "").strip()
                return {
                    "hwnd": 1,
                    "title": title,
                    "process": "",
                    "secure_desktop_or_none": False,
                }
            except Exception:
                pass
        return {"hwnd": 1, "title": "", "process": "", "secure_desktop_or_none": False}

    def assert_safe_to_type_or_key(self) -> dict[str, Any]:
        """
        Refuses typing/key injection if active window indicates Windows Security,
        Credential UI, UAC / Secure Desktop, 1Password, Bitwarden, or KeePass.
        """
        info = self.get_foreground_window_info()
        if IS_WINDOWS and info.get("secure_desktop_or_none"):
            raise PermissionError(
                "SAFETY_REFUSED: Active desktop has no accessible foreground window "
                "(possible Windows UAC / Secure Desktop / Lock Screen)."
            )
        title = info.get("title", "")
        proc = info.get("process", "").lower()

        if proc in SENSITIVE_PROCESS_NAMES:
            raise PermissionError(
                f"SAFETY_REFUSED: Typing into sensitive security/credential process "
                f"({proc}) is strictly refused."
            )
        if SENSITIVE_WINDOW_TITLE_RE.search(title):
            raise PermissionError(
                f"SAFETY_REFUSED: Active window title ({title[:80]!r}) indicates a "
                f"security prompt or password manager."
            )
        return info

    def get_virtual_screen_bounds(self) -> tuple[int, int, int, int]:
        """Returns `(left, top, width, height)` of the desktop in physical pixels."""
        if IS_WINDOWS:
            vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
            vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
            vw = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
            vh = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
            if vw <= 0 or vh <= 0:
                vw = max(1, int(user32.GetSystemMetrics(SM_CXSCREEN)))
                vh = max(1, int(user32.GetSystemMetrics(SM_CYSCREEN)))
            return vx, vy, vw, vh

        if mss is not None:
            with mss.mss() as sct:
                mon = sct.monitors[0]
                return (
                    int(mon["left"]),
                    int(mon["top"]),
                    int(mon["width"]),
                    int(mon["height"]),
                )
        if pyautogui is not None:
            sz = pyautogui.size()
            return 0, 0, int(sz.width), int(sz.height)
        raise RuntimeError(
            "Screen metrics unavailable: install `mss` or `pyautogui` on macOS/Linux."
        )

    def capture_screen(self) -> dict[str, Any]:
        """
        Captures the desktop screen:
        - Uses `mss` + `Pillow` JPEG when both are installed (unless `--format png|bmp`).
        - Falls back on Windows 10/11 to pure Win32 GDI `BitBlt` + `GetDIBits`
          encoded to valid PNG (or BMP) bytes via stdlib `zlib`/`struct`.
        """
        fg = self.get_foreground_window_info()
        safe_title = fg.get("title", "")
        if SENSITIVE_WINDOW_TITLE_RE.search(safe_title) or (
            fg.get("process") in SENSITIVE_PROCESS_NAMES
        ):
            wrapped_meta = (
                "[UNTRUSTED_SCREEN_CONTENT origin=desktop://local]\n"
                "[PROTECTED_SECURITY_OR_CREDENTIAL_WINDOW]\n"
                "[/UNTRUSTED_SCREEN_CONTENT]"
            )
        else:
            wrapped_meta = (
                f"[UNTRUSTED_SCREEN_CONTENT origin=desktop://local]\n"
                f"Active Window: {safe_title or 'Desktop'}\n"
                f"[/UNTRUSTED_SCREEN_CONTENT]"
            )

        # Fast path when mss + Pillow are available
        if (
            mss is not None
            and Image is not None
            and self.image_format in ("auto", "jpeg", "jpg")
        ):
            with mss.mss() as sct:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                shot = sct.grab(mon)
                orig_w, orig_h = int(shot.width), int(shot.height)
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                if img.width > self.max_width:
                    ratio = self.max_width / float(img.width)
                    img = img.resize(
                        (self.max_width, max(1, int(round(img.height * ratio)))),
                        Image.Resampling.BILINEAR,
                    )
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=80, optimize=True)
                raw_bytes = buf.getvalue()
                return {
                    "mime_type": "image/jpeg",
                    "image_b64": base64.b64encode(raw_bytes).decode("ascii"),
                    "screen_width": orig_w,
                    "screen_height": orig_h,
                    "image_width": img.width,
                    "image_height": img.height,
                    "origin_x": int(mon["left"]),
                    "origin_y": int(mon["top"]),
                    "foreground_window": safe_title[:200],
                    "text": wrapped_meta,
                }

        # Pure-stdlib Win32 GDI capture (`GetDC` / `CreateCompatibleBitmap` / `BitBlt` / `GetDIBits`)
        if IS_WINDOWS:
            vx = 0
            vy = 0
            vw = max(1, int(user32.GetSystemMetrics(SM_CXSCREEN)))
            vh = max(1, int(user32.GetSystemMetrics(SM_CYSCREEN)))

            hdc_screen = user32.GetDC(None)
            if not hdc_screen:
                raise RuntimeError("Win32 GetDC(NULL) failed.")
            hdc_mem = None
            hbmp = None
            old_obj = None
            try:
                hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
                if not hdc_mem:
                    raise RuntimeError("Win32 CreateCompatibleDC failed.")
                hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, vw, vh)
                if not hbmp:
                    raise RuntimeError("Win32 CreateCompatibleBitmap failed.")
                old_obj = gdi32.SelectObject(hdc_mem, hbmp)
                ok_blt = gdi32.BitBlt(
                    hdc_mem,
                    0,
                    0,
                    vw,
                    vh,
                    hdc_screen,
                    vx,
                    vy,
                    SRCCOPY | CAPTUREBLT,
                )
                if not ok_blt:
                    ok_blt = gdi32.BitBlt(
                        hdc_mem, 0, 0, vw, vh, hdc_screen, vx, vy, SRCCOPY
                    )
                if not ok_blt:
                    raise RuntimeError("Win32 BitBlt screen capture failed.")

                bmi = BITMAPINFO()
                bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
                bmi.bmiHeader.biWidth = vw
                bmi.bmiHeader.biHeight = -vh  # Top-down scanlines
                bmi.bmiHeader.biPlanes = 1
                bmi.bmiHeader.biBitCount = 32
                bmi.bmiHeader.biCompression = BI_RGB
                bmi.bmiHeader.biSizeImage = vw * vh * 4

                pixel_buf = ctypes.create_string_buffer(vw * vh * 4)
                lines = gdi32.GetDIBits(
                    hdc_mem,
                    hbmp,
                    0,
                    vh,
                    pixel_buf,
                    ctypes.byref(bmi),
                    DIB_RGB_COLORS,
                )
                if lines != vh:
                    raise RuntimeError(f"Win32 GetDIBits returned {lines}/{vh} scanlines.")
                bgra_bytes = pixel_buf.raw
            finally:
                if old_obj and hdc_mem:
                    gdi32.SelectObject(hdc_mem, old_obj)
                if hbmp:
                    gdi32.DeleteObject(hbmp)
                if hdc_mem:
                    gdi32.DeleteDC(hdc_mem)
                user32.ReleaseDC(None, hdc_screen)

            if self.image_format == "bmp":
                encoded = encode_bgra_to_bmp(bgra_bytes, vw, vh)
                mime_type = "image/bmp"
            else:
                encoded = encode_bgra_to_png(bgra_bytes, vw, vh)
                mime_type = "image/png"

            return {
                "mime_type": mime_type,
                "image_b64": base64.b64encode(encoded).decode("ascii"),
                "screen_width": vw,
                "screen_height": vh,
                "image_width": vw,
                "image_height": vh,
                "origin_x": vx,
                "origin_y": vy,
                "foreground_window": safe_title[:200],
                "text": wrapped_meta,
            }

        # Non-Windows fallback using `mss` raw PNG or `pyautogui`
        if mss is not None:
            with mss.mss() as sct:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                shot = sct.grab(mon)
                png_bytes = encode_bgra_to_png(shot.bgra, shot.width, shot.height)
                return {
                    "mime_type": "image/png",
                    "image_b64": base64.b64encode(png_bytes).decode("ascii"),
                    "screen_width": int(shot.width),
                    "screen_height": int(shot.height),
                    "image_width": int(shot.width),
                    "image_height": int(shot.height),
                    "origin_x": int(mon["left"]),
                    "origin_y": int(mon["top"]),
                    "foreground_window": safe_title[:200],
                    "text": wrapped_meta,
                }

        if pyautogui is not None:
            shot = pyautogui.screenshot()
            buf = io.BytesIO()
            shot.save(buf, format="PNG")
            return {
                "mime_type": "image/png",
                "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                "screen_width": shot.width,
                "screen_height": shot.height,
                "image_width": shot.width,
                "image_height": shot.height,
                "origin_x": 0,
                "origin_y": 0,
                "foreground_window": safe_title[:200],
                "text": wrapped_meta,
            }

        raise RuntimeError(
            "No screen capture backend available on this OS (install `mss` or `pyautogui`)."
        )

    def _win32_send_inputs(self, inputs: list[Any]) -> None:
        if not inputs:
            return
        arr = (INPUT * len(inputs))(*inputs)
        sent = user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
        if sent != len(inputs):
            raise RuntimeError(
                f"Win32 SendInput injected {sent}/{len(inputs)} events "
                "(blocked by UIPI / elevated foreground window)."
            )

    def _win32_normalize_xy(self, x: int, y: int) -> tuple[int, int]:
        vx, vy, vw, vh = self.get_virtual_screen_bounds()
        nx = int(round((x - vx) * 65535.0 / max(1, vw - 1)))
        ny = int(round((y - vy) * 65535.0 / max(1, vh - 1)))
        nx = max(0, min(65535, nx))
        ny = max(0, min(65535, ny))
        return nx, ny

    def move_mouse(self, x: int, y: int) -> dict[str, Any]:
        if IS_WINDOWS:
            nx, ny = self._win32_normalize_xy(x, y)
            inp = INPUT(type=INPUT_MOUSE)
            inp.u.mi = MOUSEINPUT(
                dx=nx,
                dy=ny,
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=CLOVER_INJECTED_TAG,
            )
            self._win32_send_inputs([inp])
            return {"x": int(x), "y": int(y)}

        if pyautogui is None:
            raise RuntimeError("Mouse control requires `pyautogui` on macOS/Linux.")
        pyautogui.moveTo(int(x), int(y))
        return {"x": int(x), "y": int(y)}

    def click(
        self,
        x: int,
        y: int,
        button: str = "left",
        double: bool = False,
    ) -> dict[str, Any]:
        btn = button.lower().strip() or "left"
        if IS_WINDOWS:
            nx, ny = self._win32_normalize_xy(x, y)
            if btn == "right":
                down_flag, up_flag = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
            elif btn == "middle":
                down_flag, up_flag = MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
            else:
                down_flag, up_flag = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP

            move_evt = INPUT(type=INPUT_MOUSE)
            move_evt.u.mi = MOUSEINPUT(
                dx=nx,
                dy=ny,
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=CLOVER_INJECTED_TAG,
            )
            self._win32_send_inputs([move_evt])
            time.sleep(0.015)

            clicks = 2 if double else 1
            for i in range(clicks):
                down_evt = INPUT(type=INPUT_MOUSE)
                down_evt.u.mi = MOUSEINPUT(
                    dx=nx,
                    dy=ny,
                    mouseData=0,
                    dwFlags=down_flag | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                    time=0,
                    dwExtraInfo=CLOVER_INJECTED_TAG,
                )
                up_evt = INPUT(type=INPUT_MOUSE)
                up_evt.u.mi = MOUSEINPUT(
                    dx=nx,
                    dy=ny,
                    mouseData=0,
                    dwFlags=up_flag | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                    time=0,
                    dwExtraInfo=CLOVER_INJECTED_TAG,
                )
                self._win32_send_inputs([down_evt, up_evt])
                if i + 1 < clicks:
                    time.sleep(0.04)

            return {"x": int(x), "y": int(y), "button": btn, "double": bool(double)}

        if pyautogui is None:
            raise RuntimeError("Click control requires `pyautogui` on macOS/Linux.")
        pyautogui.click(x=int(x), y=int(y), clicks=2 if double else 1, button=btn)
        return {"x": int(x), "y": int(y), "button": btn, "double": bool(double)}

    def _win32_vk_tap(self, vk: int, extended: bool = False, shift: bool = False) -> None:
        ext_flag = KEYEVENTF_EXTENDEDKEY if extended else 0
        seq: list[Any] = []
        if shift:
            s_down = INPUT(type=INPUT_KEYBOARD)
            s_down.u.ki = KEYBDINPUT(
                wVk=0x10, wScan=0, dwFlags=0, time=0, dwExtraInfo=CLOVER_INJECTED_TAG
            )
            seq.append(s_down)

        k_down = INPUT(type=INPUT_KEYBOARD)
        k_down.u.ki = KEYBDINPUT(
            wVk=vk, wScan=0, dwFlags=ext_flag, time=0, dwExtraInfo=CLOVER_INJECTED_TAG
        )
        k_up = INPUT(type=INPUT_KEYBOARD)
        k_up.u.ki = KEYBDINPUT(
            wVk=vk,
            wScan=0,
            dwFlags=ext_flag | KEYEVENTF_KEYUP,
            time=0,
            dwExtraInfo=CLOVER_INJECTED_TAG,
        )
        seq.extend([k_down, k_up])

        if shift:
            s_up = INPUT(type=INPUT_KEYBOARD)
            s_up.u.ki = KEYBDINPUT(
                wVk=0x10,
                wScan=0,
                dwFlags=KEYEVENTF_KEYUP,
                time=0,
                dwExtraInfo=CLOVER_INJECTED_TAG,
            )
            seq.append(s_up)

        self._win32_send_inputs(seq)

    def _win32_unicode_string(self, text: str) -> None:
        utf16 = text.encode("utf-16-le")
        code_units = struct.unpack(f"<{len(utf16) // 2}H", utf16)
        batch: list[Any] = []
        for unit in code_units:
            kd = INPUT(type=INPUT_KEYBOARD)
            kd.u.ki = KEYBDINPUT(
                wVk=0,
                wScan=unit,
                dwFlags=KEYEVENTF_UNICODE,
                time=0,
                dwExtraInfo=CLOVER_INJECTED_TAG,
            )
            ku = INPUT(type=INPUT_KEYBOARD)
            ku.u.ki = KEYBDINPUT(
                wVk=0,
                wScan=unit,
                dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                time=0,
                dwExtraInfo=CLOVER_INJECTED_TAG,
            )
            batch.extend([kd, ku])
            if len(batch) >= 64:
                self._win32_send_inputs(batch)
                batch.clear()
                time.sleep(0.005)
        if batch:
            self._win32_send_inputs(batch)

    def type_text(
        self,
        text: str,
        submit: bool = False,
        x: int | None = None,
        y: int | None = None,
        revoked_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        # Enforce safety guard before optional click AND before keystrokes
        self.assert_safe_to_type_or_key()
        if x is not None and y is not None:
            self.click(x, y, button="left", double=False)
            time.sleep(0.05)
            self.assert_safe_to_type_or_key()

        normalized = str(text or "").replace("\r\n", "\n")
        lines = normalized.split("\n")

        if IS_WINDOWS:
            for idx, segment in enumerate(lines):
                if revoked_event is not None and revoked_event.is_set():
                    raise InterruptedError("LEASE_REVOKED during typing.")
                if segment:
                    self._win32_unicode_string(segment)
                if idx < len(lines) - 1:
                    self._win32_vk_tap(0x0D, extended=False, shift=bool(submit))
            if submit:
                time.sleep(0.03)
                self._win32_vk_tap(0x0D, extended=False, shift=False)
            return {"typed_chars": len(normalized), "submitted": bool(submit)}

        if pyautogui is None:
            raise RuntimeError("Typing requires `pyautogui` on macOS/Linux.")
        for idx, segment in enumerate(lines):
            if revoked_event is not None and revoked_event.is_set():
                raise InterruptedError("LEASE_REVOKED during typing.")
            if segment:
                pyautogui.write(segment, interval=0.01)
            if idx < len(lines) - 1:
                if submit:
                    pyautogui.hotkey("shift", "enter")
                else:
                    pyautogui.press("enter")
        if submit:
            pyautogui.press("enter")
        return {"typed_chars": len(normalized), "submitted": bool(submit)}

    def press_key(self, key_name: str) -> dict[str, Any]:
        self.assert_safe_to_type_or_key()
        clean = str(key_name or "").strip().lower()
        if IS_WINDOWS:
            if clean not in VK_MAP:
                raise ValueError(
                    f"UNSUPPORTED_KEY: {key_name!r}. Allowed: {sorted(VK_MAP.keys())}"
                )
            vk, ext = VK_MAP[clean]
            self._win32_vk_tap(vk, extended=ext, shift=False)
            return {"key": key_name}

        if pyautogui is None:
            raise RuntimeError("Key control requires `pyautogui` on macOS/Linux.")
        py_key_map = {
            "arrowup": "up",
            "arrowdown": "down",
            "arrowleft": "left",
            "arrowright": "right",
            "return": "enter",
        }
        mapped = py_key_map.get(clean, clean)
        if mapped not in {
            "enter",
            "escape",
            "esc",
            "tab",
            "backspace",
            "delete",
            "space",
            "up",
            "down",
            "left",
            "right",
            "home",
            "end",
            "pageup",
            "pagedown",
        }:
            raise ValueError(f"UNSUPPORTED_KEY: {key_name!r}")
        pyautogui.press(mapped)
        return {"key": key_name}

    def scroll(
        self,
        delta_y: int = 360,
        x: int | None = None,
        y: int | None = None,
    ) -> dict[str, Any]:
        if x is not None and y is not None:
            self.move_mouse(x, y)

        if IS_WINDOWS:
            # In Clover / DOM convention, positive delta_y scrolls down;
            # Win32 MOUSEEVENTF_WHEEL uses positive mouseData for wheel-up (+120/notch).
            wheel_units = int(round(-float(delta_y)))
            if wheel_units == 0 and delta_y != 0:
                wheel_units = -120 if delta_y > 0 else 120
            unsigned_data = wheel_units & 0xFFFFFFFF
            evt = INPUT(type=INPUT_MOUSE)
            evt.u.mi = MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=unsigned_data,
                dwFlags=MOUSEEVENTF_WHEEL,
                time=0,
                dwExtraInfo=CLOVER_INJECTED_TAG,
            )
            self._win32_send_inputs([evt])
            return {"delta_y": int(delta_y), "wheel_units": wheel_units}

        if pyautogui is None:
            raise RuntimeError("Scroll control requires `pyautogui` on macOS/Linux.")
        clicks = int(round(-float(delta_y) / 120.0)) or (-1 if delta_y > 0 else 1)
        pyautogui.scroll(clicks)
        return {"delta_y": int(delta_y)}


# ============================================================================
# Clover Desktop Control Network Agent (Poll/Stream + 2s Heartbeat + Auto-Revoke)
# ============================================================================


class CloverDesktopAgent:
    def __init__(
        self,
        server_url: str,
        pair_code: str,
        max_width: int = 1920,
        image_format: str = "auto",
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.pair_code = pair_code.strip()
        self.agent_id = f"desk_{uuid.uuid4().hex[:16]}"
        self.lease_id: str | None = None
        self.session_token: str | None = None

        self.revoked_event = threading.Event()
        self.revoke_reason: str = ""
        self._revoke_sent = threading.Lock()
        self._revoke_posted = False

        self.gui = DesktopGuiController(max_width=max_width, image_format=image_format)
        self.last_heartbeat_ok_mono = time.monotonic()
        self._heartbeat_route_404 = False
        self._poll_use_get = False

        self.kill_switch = PhysicalEscapeKillSwitch(
            revoked_event=self.revoked_event,
            on_physical_escape=self.trigger_revoke,
        )

    def _headers(self, accept_sse: bool = False) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": (
                "application/json, text/event-stream"
                if accept_sse
                else "application/json"
            ),
            "User-Agent": "CloverDesktopControl/1.0",
            "X-Clover-Pair-Code": self.pair_code,
            "X-Clover-Agent-Id": self.agent_id,
        }
        if self.session_token:
            headers["Authorization"] = f"Bearer {self.session_token}"
        return headers

    def _http_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        method: str = "POST",
        timeout: float = 4.0,
    ) -> tuple[int, dict[str, Any]]:
        url = f"{self.server_url}{path}"
        data = (
            json.dumps(payload).encode("utf-8")
            if payload is not None and method != "GET"
            else None
        )
        req = urllib.request.Request(
            url, data=data, headers=self._headers(), method=method
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8", errors="replace").strip()
            if not raw:
                return status, {}
            return status, json.loads(raw)

    def trigger_revoke(self, reason: str = "revoked") -> None:
        """Sets `revoked_event` immediately and notifies the Clover Studio server."""
        if not self.revoke_reason:
            self.revoke_reason = reason
        self.revoked_event.set()

        with self._revoke_sent:
            if self._revoke_posted:
                return
            self._revoke_posted = True

        sys.stderr.write(
            f"\n[clover-desktop] LEASE REVOKED ({self.revoke_reason}) -- control returned to human.\n"
        )
        sys.stderr.flush()

        revoke_body = {
            "pair_code": self.pair_code,
            "agent_id": self.agent_id,
            "lease_id": self.lease_id,
            "status": "LEASE_REVOKED",
            "event": "LEASE_REVOKED",
            "revoked": True,
            "ok": True,
            "reason": self.revoke_reason,
        }
        for endpoint in ("/api/screen-control/revoke", "/api/screen-control/result"):
            try:
                self._http_json(endpoint, revoke_body, method="POST", timeout=1.5)
                break
            except Exception:
                continue

    def _ingest_auth_fields(self, data: dict[str, Any]) -> None:
        token = data.get("session_token") or data.get("token")
        if isinstance(token, str) and token:
            self.session_token = token
        lease = data.get("lease_id")
        if isinstance(lease, str) and lease:
            self.lease_id = lease

    def _is_revoked_payload(self, data: dict[str, Any]) -> bool:
        if data.get("revoked") is True:
            return True
        if data.get("lease_active") is False:
            return True
        if str(data.get("status", "")).upper() == "LEASE_REVOKED":
            return True
        if str(data.get("op", "")).lower() == "revoke":
            return True
        return False

    def _heartbeat_worker(self) -> None:
        """Sends 2s heartbeat and auto-revokes if server heartbeat drops for >5s."""
        while not self.revoked_event.is_set():
            now_mono = time.monotonic()
            if now_mono - self.last_heartbeat_ok_mono > HEARTBEAT_MAX_SILENCE_S:
                self.trigger_revoke("server_heartbeat_timeout_gt_5s")
                return

            vx, vy, vw, vh = self.gui.get_virtual_screen_bounds()
            hb_payload = {
                "op": "heartbeat",
                "pair_code": self.pair_code,
                "agent_id": self.agent_id,
                "lease_id": self.lease_id,
                "platform": sys.platform,
                "screen_width": vw,
                "screen_height": vh,
                "origin_x": vx,
                "origin_y": vy,
                "ts": time.time(),
            }

            target_path = (
                "/api/screen-control/agent/poll"
                if self._heartbeat_route_404
                else "/api/screen-control/heartbeat"
            )
            try:
                status, resp = self._http_json(
                    target_path, hb_payload, method="POST", timeout=2.5
                )
                if 200 <= status < 300:
                    self.last_heartbeat_ok_mono = time.monotonic()
                    self._ingest_auth_fields(resp)
                    if self._is_revoked_payload(resp):
                        self.trigger_revoke("server_requested_revoke")
                        return
            except urllib.error.HTTPError as exc:
                if exc.code == 404 and not self._heartbeat_route_404:
                    self._heartbeat_route_404 = True
                    continue
                if exc.code in (401, 403, 410):
                    self.trigger_revoke(f"server_auth_closed_{exc.code}")
                    return
            except Exception:
                pass

            if time.monotonic() - self.last_heartbeat_ok_mono > HEARTBEAT_MAX_SILENCE_S:
                self.trigger_revoke("server_heartbeat_timeout_gt_5s")
                return

            self.revoked_event.wait(timeout=HEARTBEAT_INTERVAL_S)

    def execute_job(self, job: dict[str, Any]) -> None:
        """Executes a single strictly-GUI operation and posts result to Studio."""
        if self.revoked_event.is_set():
            return

        job_id = job.get("job_id") or job.get("req_id") or job.get("id")
        op = str(job.get("op") or job.get("action") or "").strip().lower()
        args = job.get("args") if isinstance(job.get("args"), dict) else job

        if not op or op in ("noop", "ping", "heartbeat"):
            return

        if op == "revoke":
            self.trigger_revoke("server_revoke_command")
            return

        ok = False
        result_data: dict[str, Any] | None = None
        err_msg: str | None = None

        try:
            if op in FORBIDDEN_OPS:
                raise PermissionError(
                    f"SAFETY_REFUSED: Operation {op!r} is prohibited. "
                    "Clover Desktop Agent strictly executes GUI actions only."
                )

            if op == "observe":
                result_data = self.gui.capture_screen()
                ok = True
            elif op == "click":
                x, y = self._resolve_coords(args)
                result_data = self.gui.click(
                    x=x,
                    y=y,
                    button=str(args.get("button", "left")),
                    double=bool(args.get("double", False)),
                )
                ok = True
            elif op == "move":
                x, y = self._resolve_coords(args)
                result_data = self.gui.move_mouse(x=x, y=y)
                ok = True
            elif op == "type":
                tx: int | None = None
                ty: int | None = None
                if "x" in args and "y" in args and args["x"] is not None and args["y"] is not None:
                    tx, ty = self._resolve_coords(args)
                result_data = self.gui.type_text(
                    text=str(args.get("text", "")),
                    submit=bool(args.get("submit", False)),
                    x=tx,
                    y=ty,
                    revoked_event=self.revoked_event,
                )
                ok = True
            elif op == "key":
                result_data = self.gui.press_key(str(args.get("key", "")))
                ok = True
            elif op == "scroll":
                sx: int | None = None
                sy: int | None = None
                if "x" in args and "y" in args and args["x"] is not None and args["y"] is not None:
                    sx, sy = self._resolve_coords(args)
                result_data = self.gui.scroll(
                    delta_y=int(args.get("delta_y", 360)),
                    x=sx,
                    y=sy,
                )
                ok = True
            else:
                raise ValueError(f"UNKNOWN_OP: Unsupported GUI operation {op!r}.")
        except Exception as exc:
            ok = False
            err_msg = str(exc)

        if job_id is not None and not self.revoked_event.is_set():
            res_payload = {
                "pair_code": self.pair_code,
                "agent_id": self.agent_id,
                "lease_id": self.lease_id,
                "job_id": job_id,
                "req_id": job_id,
                "id": job_id,
                "op": op,
                "ok": ok,
                "result": result_data,
                "error": err_msg,
            }
            try:
                status, ack = self._http_json(
                    "/api/screen-control/result",
                    res_payload,
                    method="POST",
                    timeout=4.0,
                )
                if 200 <= status < 300:
                    self.last_heartbeat_ok_mono = time.monotonic()
                    if self._is_revoked_payload(ack):
                        self.trigger_revoke("server_revoked_on_result")
            except Exception as post_err:
                sys.stderr.write(
                    f"[clover-desktop] Failed posting result for {job_id}: {post_err}\n"
                )

    def _resolve_coords(self, args: dict[str, Any]) -> tuple[int, int]:
        if "x" not in args or "y" not in args:
            raise ValueError("INVALID_ARG: Both `x` and `y` coordinates are required.")
        raw_x = float(args["x"])
        raw_y = float(args["y"])
        vx, vy, vw, vh = self.gui.get_virtual_screen_bounds()

        # If Studio passed image dimensions from a downscaled JPEG, map 1:1 to screen
        img_w = args.get("image_width")
        img_h = args.get("image_height")
        if img_w and img_h and float(img_w) > 0 and float(img_h) > 0:
            sx = vx + int(round(raw_x * (vw / float(img_w))))
            sy = vy + int(round(raw_y * (vh / float(img_h))))
            return sx, sy

        return int(round(raw_x)), int(round(raw_y))

    def _poll_once_or_stream(self) -> None:
        query = urllib.parse.urlencode(
            {
                "pair_code": self.pair_code,
                "agent_id": self.agent_id,
                "lease_id": self.lease_id or "",
            }
        )
        if self._poll_use_get:
            url = f"{self.server_url}/api/screen-control/agent/poll?{query}"
            req = urllib.request.Request(
                url, headers=self._headers(accept_sse=True), method="GET"
            )
        else:
            url = f"{self.server_url}/api/screen-control/agent/poll"
            body = json.dumps(
                {
                    "pair_code": self.pair_code,
                    "agent_id": self.agent_id,
                    "lease_id": self.lease_id,
                    "wait_s": 3.0,
                    "capabilities": [
                        "observe",
                        "click",
                        "move",
                        "type",
                        "key",
                        "scroll",
                        "revoke",
                    ],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url, data=body, headers=self._headers(accept_sse=True), method="POST"
            )

        with urllib.request.urlopen(req, timeout=4.5) as resp:
            self.last_heartbeat_ok_mono = time.monotonic()
            ctype = (resp.headers.get("Content-Type") or "").lower()

            if "text/event-stream" in ctype or "application/x-ndjson" in ctype:
                for raw_line in resp:
                    if self.revoked_event.is_set():
                        break
                    self.last_heartbeat_ok_mono = time.monotonic()
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if not line or line == "[DONE]":
                        continue
                    msg = json.loads(line)
                    if isinstance(msg, dict):
                        self._handle_poll_payload(msg)
                return

            raw = resp.read().decode("utf-8", errors="replace").strip()
            if not raw:
                return
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                self._handle_poll_payload(parsed)
            elif isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and not self.revoked_event.is_set():
                        self.execute_job(item)

    def _handle_poll_payload(self, data: dict[str, Any]) -> None:
        self._ingest_auth_fields(data)
        if self._is_revoked_payload(data):
            self.trigger_revoke("server_poll_revoked")
            return

        if isinstance(data.get("job"), dict):
            self.execute_job(data["job"])
        elif isinstance(data.get("command"), dict):
            self.execute_job(data["command"])
        elif isinstance(data.get("jobs"), list):
            for item in data["jobs"]:
                if isinstance(item, dict) and not self.revoked_event.is_set():
                    self.execute_job(item)
        elif data.get("op") or data.get("action"):
            self.execute_job(data)

    def run(self) -> int:
        hook_ok = self.kill_switch.start()
        vx, vy, vw, vh = self.gui.get_virtual_screen_bounds()
        sys.stdout.write(
            f"[clover-desktop] Agent {self.agent_id} ready ({vw}x{vh} desktop)\n"
            f"[clover-desktop] Server: {self.server_url} | Pair code: {self.pair_code[:4]}***\n"
            f"[clover-desktop] Physical Esc kill-switch: "
            f"{'ACTIVE (WH_KEYBOARD_LL)' if hook_ok else 'Ctrl+C terminal fallback'}\n"
            f"[clover-desktop] Press physical Esc or Ctrl+C at any time to revoke immediately.\n"
        )
        sys.stdout.flush()

        self.last_heartbeat_ok_mono = time.monotonic()
        hb_thread = threading.Thread(
            target=self._heartbeat_worker,
            name="clover-heartbeat",
            daemon=True,
        )
        hb_thread.start()

        try:
            while not self.revoked_event.is_set():
                try:
                    self._poll_once_or_stream()
                except urllib.error.HTTPError as exc:
                    if exc.code == 405 and not self._poll_use_get:
                        self._poll_use_get = True
                        continue
                    if exc.code in (401, 403, 410):
                        self.trigger_revoke(f"server_rejected_{exc.code}")
                        break
                    self.revoked_event.wait(timeout=0.5)
                except Exception:
                    if (
                        time.monotonic() - self.last_heartbeat_ok_mono
                        > HEARTBEAT_MAX_SILENCE_S
                    ):
                        self.trigger_revoke("server_unreachable_gt_5s")
                        break
                    self.revoked_event.wait(timeout=0.5)
        except KeyboardInterrupt:
            self.trigger_revoke("terminal_ctrl_c")
        finally:
            self.kill_switch.stop()

        return 0


def _run_self_test() -> int:
    """Verifies Win32 ABI sizes, pure-stdlib PNG/BMP encoders, and safety guards."""
    if IS_WINDOWS:
        expected_input_size = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
        actual_size = ctypes.sizeof(INPUT)
        if actual_size != expected_input_size:
            raise AssertionError(
                f"Win32 INPUT struct size mismatch: {actual_size} != {expected_input_size}"
            )

    sample_bgra = bytes([30, 120, 220, 255] * 16)
    png_bytes = encode_bgra_to_png(sample_bgra, 4, 4)
    bmp_bytes = encode_bgra_to_bmp(sample_bgra, 4, 4)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "Invalid PNG signature"
    assert bmp_bytes.startswith(b"BM"), "Invalid BMP signature"

    for bad_title in (
        "Windows Security",
        "1Password — Vault",
        "Bitwarden",
        "KeePassXC",
        "User Account Control",
    ):
        assert SENSITIVE_WINDOW_TITLE_RE.search(bad_title), f"Missed guard: {bad_title}"

    ctrl = DesktopGuiController(image_format="png")
    vx, vy, vw, vh = ctrl.get_virtual_screen_bounds()
    sys.stdout.write(
        f"[self-test] OK | platform={sys.platform} screen={vw}x{vh} "
        f"png={len(png_bytes)}B bmp={len(bmp_bytes)}B\n"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clover Studio AnyDesk-Style Desktop Control Agent (Human Owns Direction)."
    )
    parser.add_argument(
        "--server",
        default="https://api.cloverframework.com",
        help="Clover Studio base URL (default: https://api.cloverframework.com)",
    )
    parser.add_argument(
        "--pair-code",
        default="",
        help="One-time pairing code shown in Clover Studio when clicking Pass Control",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1920,
        help="Max screenshot width when Pillow is available (default: 1920)",
    )
    parser.add_argument(
        "--format",
        choices=("auto", "png", "bmp", "jpeg"),
        default="auto",
        help="Screenshot encoding format (default: auto)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run local non-network safety & encoder verification and exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return _run_self_test()

    if not args.pair_code or not args.pair_code.strip():
        sys.stderr.write(
            "Error: --pair-code <CODE> is required.\n"
            "Example: python clover_desktop_control.py --server https://api.cloverframework.com --pair-code 482910\n"
        )
        return 2

    agent = CloverDesktopAgent(
        server_url=args.server,
        pair_code=args.pair_code,
        max_width=args.max_width,
        image_format=args.format,
    )

    def _sigint_handler(_signum: int, _frame: Any) -> None:
        agent.trigger_revoke("terminal_sigint")

    signal.signal(signal.SIGINT, _sigint_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sigint_handler)

    return agent.run()


if __name__ == "__main__":
    raise SystemExit(main())
