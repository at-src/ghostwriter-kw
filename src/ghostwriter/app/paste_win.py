"""Insert text at the cursor: clipboard and Ctrl+V, then put the previous clipboard text back."""
from __future__ import annotations

import enum
import threading
import time
from typing import Callable, Protocol


class InsertOutcome(enum.Enum):
    PASTED = "pasted"
    COPIED = "copied"
    EMPTY = "empty"


class Clipboard(Protocol):
    def get_text(self) -> str | None: ...
    def set_text(self, text: str) -> None: ...
    def sequence(self) -> int: ...


def insert_text(text: str, target_hwnd: int, clipboard: Clipboard, foreground: Callable[[], int],
                send_paste: Callable[[], None], restore_delay: float = 0.6,
                wait: Callable[[Callable[[], None]], None] | None = None) -> InsertOutcome:
    """`wait` runs the restore step after the delay; by default on a background thread."""
    if not text:
        return InsertOutcome.EMPTY
    if foreground() != target_hwnd:
        clipboard.set_text(text)
        return InsertOutcome.COPIED
    try:
        saved = clipboard.get_text()
    except OSError:
        saved = None
    clipboard.set_text(text)
    ours = clipboard.sequence()
    send_paste()

    def restore() -> None:
        if saved is not None and clipboard.sequence() == ours:   # don't overwrite a newer copy
            try:
                clipboard.set_text(saved)
            except OSError:
                pass

    if wait is not None:
        wait(restore)
    else:
        def later():
            time.sleep(restore_delay)
            restore()
        threading.Thread(target=later, daemon=True).start()
    return InsertOutcome.PASTED


# ---------------------------------------------------------------- Windows implementation

class Win32Clipboard:
    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self._c = ctypes
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        u, k = self.user32, self.kernel32
        u.OpenClipboard.argtypes = [wintypes.HWND]
        u.GetClipboardData.restype = wintypes.HANDLE
        u.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        u.SetClipboardData.restype = wintypes.HANDLE
        u.GetClipboardSequenceNumber.restype = wintypes.DWORD
        k.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        k.GlobalAlloc.restype = wintypes.HGLOBAL
        k.GlobalLock.argtypes = [wintypes.HGLOBAL]
        k.GlobalLock.restype = ctypes.c_void_p
        k.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        k.GlobalFree.argtypes = [wintypes.HGLOBAL]

    def _open(self) -> None:
        for _ in range(20):   # another program may hold the clipboard for a moment
            if self.user32.OpenClipboard(None):
                return
            time.sleep(0.02)
        raise OSError("the clipboard is busy")

    def get_text(self) -> str | None:
        self._open()
        try:
            h = self.user32.GetClipboardData(self.CF_UNICODETEXT)
            if not h:
                return None
            p = self.kernel32.GlobalLock(h)
            try:
                return self._c.wstring_at(p) if p else None
            finally:
                self.kernel32.GlobalUnlock(h)
        finally:
            self.user32.CloseClipboard()

    def set_text(self, text: str) -> None:
        data = self._c.create_unicode_buffer(text)
        size = self._c.sizeof(data)
        h = self.kernel32.GlobalAlloc(self.GMEM_MOVEABLE, size)
        if not h:
            raise MemoryError("GlobalAlloc failed")
        p = self.kernel32.GlobalLock(h)
        self._c.memmove(p, data, size)
        self.kernel32.GlobalUnlock(h)
        self._open()
        try:
            self.user32.EmptyClipboard()
            if not self.user32.SetClipboardData(self.CF_UNICODETEXT, h):
                self.kernel32.GlobalFree(h)
                raise OSError("SetClipboardData failed")
        finally:
            self.user32.CloseClipboard()

    def sequence(self) -> int:
        return int(self.user32.GetClipboardSequenceNumber())


def foreground_window() -> int:
    import ctypes
    return int(ctypes.WinDLL("user32").GetForegroundWindow() or 0)


def window_class(hwnd: int) -> str:
    import ctypes
    buf = ctypes.create_unicode_buffer(256)
    ctypes.WinDLL("user32").GetClassNameW(hwnd, buf, 256)
    return buf.value


def send_ctrl_v() -> None:
    from pynput.keyboard import Controller, Key, KeyCode
    v = KeyCode.from_vk(0x56)   # the V key itself, so it works on any keyboard layout
    kb = Controller()
    with kb.pressed(Key.ctrl):
        kb.press(v)
        kb.release(v)
