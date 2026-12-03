"""A slim always-on-top pill above the taskbar that shows the dictation state and never takes focus.

Tk runs on the main thread. Other threads call the public methods, which only put a message
on a queue; the Tk loop drains it every 30 ms.
"""
from __future__ import annotations

import queue
import sys
from typing import Callable

H = 34
W_IDLE, W_ACTIVE, W_MAX = 150, 300, 640
THUMB = 26
KEY = "#ff00fe"                      # transparent colour: everything outside the rounded pill
BG, FG, DIM = "#17161a", "#ffffff", "#a9a4b0"
COLOURS = {"idle": "#4dd98c", "listening": "#ff5473", "working": "#ffb840", "done": "#4dd98c",
           "message": "#ffb840", "error": "#ff6b5e", "loading": "#a9a4b0"}
FONT = ("Segoe UI", 9) if sys.platform == "win32" else ("sans", 9)
FONT_BOLD = ("Segoe UI Semibold", 9) if sys.platform == "win32" else ("sans", 9, "bold")
GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TOPMOST = 0x00000008
HIDE_AFTER_MS = 2000


def _pill(c, w: int, h: int, **kw):
    r = h // 2
    c.create_oval(0, 0, h, h, outline="", **kw)
    c.create_oval(w - h, 0, w, h, outline="", **kw)
    c.create_rectangle(r, 0, w - r, h, outline="", **kw)


class Overlay:
    def __init__(self, root, status: Callable | None = None) -> None:
        import tkinter as tk

        self._tk = tk
        self.root = root
        self.status = status          # returns (mouth thumbnail, face found, too dark) while recording
        self._q: queue.Queue = queue.Queue()
        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        transparent = sys.platform == "win32"
        bg = KEY if transparent else BG
        self.win.configure(bg=bg)
        if transparent:
            self.win.attributes("-transparentcolor", KEY)
        import tkinter.font as tkfont
        self._fonts = {False: tkfont.Font(root=root, family=FONT[0], size=FONT[1]),
                       True: tkfont.Font(root=root, family=FONT_BOLD[0], size=FONT_BOLD[1])}
        self.canvas = tk.Canvas(self.win, width=W_MAX, height=H, bg=bg, highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Enter>", lambda e: self._hover(True))
        self.canvas.bind("<Leave>", lambda e: self._hover(False))
        self._hovering = False
        self._w = W_IDLE
        self._photo = None
        self._hide_job = None
        self._recording = False
        self._idle_on = False
        self._idle_hint = ""
        self._state = ("idle", "", "")
        self._draw()
        self.win.withdraw()
        self._no_activate()
        self.root.after(30, self._drain)

    def _place(self) -> None:
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        self.canvas.configure(width=self._w)
        self.win.geometry(f"{self._w}x{H}+{(sw - self._w) // 2}+{sh - H - 70}")

    def _draw(self, label: str | None = None) -> None:
        state, title, detail = self._state
        c = self.canvas
        c.delete("all")
        _pill(c, self._w, H, fill=BG)
        c.create_oval(13, H // 2 - 4, 21, H // 2 + 4, fill=COLOURS[state], outline="")
        text = label if label is not None else (f"{title} · {detail}" if detail else title)
        font = self._fonts[state != "idle"]
        extra = THUMB + 12 if self._photo is not None else 0
        if state != "idle" or self._hovering:
            # Size the pill to the text, within W_ACTIVE and W_MAX; only text wider than W_MAX is shortened.
            self._w = min(W_MAX, max(W_ACTIVE, 30 + font.measure(text) + 18 + extra))
            limit = self._w - 30 - 18 - extra
            while text and font.measure(text) > limit:
                text = text[:-2] + "…"
            c.delete("all")
            _pill(c, self._w, H, fill=BG)
            c.create_oval(13, H // 2 - 4, 21, H // 2 + 4, fill=COLOURS[state], outline="")
        c.create_text(30, H // 2, anchor="w", fill=FG, font=font, text=text)
        if self._photo is not None:
            c.create_image(self._w - THUMB // 2 - 6, H // 2, image=self._photo)
        self._place()

    def _hover(self, on: bool) -> None:
        """Hovering over the idle pill widens it and shows the controls."""
        self._hovering = on
        if self._state[0] != "idle":
            return
        self._w = W_IDLE
        self._draw(self._idle_hint if on and self._idle_hint else None)

    def _no_activate(self) -> None:
        if sys.platform != "win32":
            return
        import ctypes
        self.win.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(self.win.winfo_id()) or self.win.winfo_id()
        style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE,
                                            style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST)

    # ---- thread-safe API

    def loading(self, text: str = "Loading models") -> None:
        self._q.put(("loading", text, ""))

    def listening(self, mode) -> None:
        self._q.put(("listening", "Mouth your words" if mode.value == "silent" else "Listening", ""))

    def working(self) -> None:
        self._q.put(("working", "Transcribing", ""))

    def done(self, text: str) -> None:
        self._q.put(("done", text[:200], ""))

    def message(self, text: str) -> None:
        self._q.put(("message", text, ""))

    def error(self, text: str) -> None:
        self._q.put(("error", text[:200], ""))

    def hide(self) -> None:
        self._q.put(("hide", "", ""))

    def idle(self, hint: str = "") -> None:
        """Stay on screen while the app runs, as a small ready pill."""
        self._idle_hint = hint or self._idle_hint
        self._q.put(("idle", "Ghostwriter", ""))

    # ---- Tk thread

    def _drain(self) -> None:
        try:
            while True:
                self._show(*self._q.get_nowait())
        except queue.Empty:
            pass
        if self._recording and self.status:
            self._update_live()
        self.root.after(30, self._drain)

    def _show(self, state: str, title: str, detail: str) -> None:
        if self._hide_job is not None:
            self.root.after_cancel(self._hide_job)
            self._hide_job = None
        if state == "hide":
            if not self._idle_on:
                self._recording = False
                self.win.withdraw()
                return
            state, title, detail = "idle", "Ghostwriter", ""
        if state == "idle":
            self._idle_on = True
        self._recording = state == "listening"
        if not self._recording:
            self._photo = None
        self._w = W_IDLE if state == "idle" else W_ACTIVE
        self._state = (state, title, detail)
        self._draw()
        self.win.deiconify()
        self.win.lift()
        if state in ("done", "message", "error"):
            self._hide_job = self.root.after(HIDE_AFTER_MS, lambda: self._show("hide", "", ""))

    def _update_live(self) -> None:
        st = self.status()
        if st is None:
            return
        if st == "starting":
            self._draw("Starting camera…")
            return
        mouth, face_found, too_dark = st
        label = None
        if not face_found:
            label = "No face"
        elif too_dark:
            label = "Too dark"
        if mouth is not None:
            from PIL import Image, ImageTk
            self._photo = ImageTk.PhotoImage(Image.fromarray(mouth[:, :, ::-1]).resize((THUMB, THUMB)))
        self._draw(label)
