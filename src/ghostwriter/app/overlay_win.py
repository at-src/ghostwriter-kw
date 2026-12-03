"""A small always-on-top pill above the taskbar that shows the dictation state and never takes focus.

Tk runs on the main thread. Other threads call the public methods, which only put a message
on a queue; the Tk loop drains it every 30 ms.
"""
from __future__ import annotations

import queue
import sys
from typing import Callable

W, H = 380, 64
THUMB = 52
BG, FG, DIM = "#1d1b20", "#ffffff", "#b9b4bf"
COLOURS = {"idle": "#4dd98c", "listening": "#ff5473", "working": "#ffb840", "done": "#4dd98c", "message": "#ffb840",
           "error": "#ff6b5e", "loading": "#b9b4bf"}
GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TOPMOST = 0x00000008
HIDE_AFTER_MS = 2000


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
        self.win.configure(bg=BG)
        self.canvas = tk.Canvas(self.win, width=W, height=H, bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.dot = self.canvas.create_oval(16, H // 2 - 7, 30, H // 2 + 7, fill=DIM, outline="")
        self.title = self.canvas.create_text(42, 22, anchor="w", fill=FG, font=("Segoe UI", 11, "bold"), text="")
        self.detail = self.canvas.create_text(42, 44, anchor="w", fill=DIM, font=("Segoe UI", 9), text="",
                                              width=W - 42 - THUMB - 16)
        self.thumb = self.canvas.create_image(W - THUMB // 2 - 8, H // 2)
        self._photo = None
        self._hide_job = None
        self._recording = False
        self._idle_on = False
        self._idle_hint = ""
        self._place()
        self.win.withdraw()
        self._no_activate()
        self.root.after(30, self._drain)

    def _place(self) -> None:
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        self.win.geometry(f"{W}x{H}+{(sw - W) // 2}+{sh - H - 90}")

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
        self._q.put(("listening", "Silent" if mode.value == "silent" else "Voice", "Release the key to finish"))

    def working(self) -> None:
        self._q.put(("working", "Transcribing", ""))

    def done(self, text: str) -> None:
        self._q.put(("done", "Done", text[:120]))

    def message(self, text: str) -> None:
        self._q.put(("message", text, ""))

    def error(self, text: str) -> None:
        self._q.put(("error", "Error", text[:120]))

    def hide(self) -> None:
        self._q.put(("hide", "", ""))

    def idle(self, hint: str = "") -> None:
        """Stay on screen while the app runs, as a small ready pill."""
        self._idle_hint = hint or self._idle_hint
        self._q.put(("idle", "Ghostwriter ready", self._idle_hint))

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
            if self._idle_on:
                state, title, detail = "idle", "Ghostwriter ready", self._idle_hint
            else:
                self._recording = False
                self.win.withdraw()
                return
        if state == "idle":
            self._idle_on = True
        self._recording = state == "listening"
        self.canvas.itemconfigure(self.dot, fill=COLOURS[state])
        self.canvas.itemconfigure(self.title, text=title)
        self.canvas.itemconfigure(self.detail, text=detail)
        if not self._recording:
            self.canvas.itemconfigure(self.thumb, image="")
            self._photo = None
        self.win.deiconify()
        self.win.lift()
        if state in ("done", "message", "error"):
            self._hide_job = self.root.after(HIDE_AFTER_MS, lambda: self._show("hide", "", ""))

    def _update_live(self) -> None:
        st = self.status()
        if st is None:
            return
        mouth, face_found, too_dark = st
        note = "Release the key to finish"
        if not face_found:
            note = "No face"
        elif too_dark:
            note = "Too dark"
        self.canvas.itemconfigure(self.detail, text=note)
        if mouth is not None:
            from PIL import Image, ImageTk
            img = Image.fromarray(mouth[:, :, ::-1]).resize((THUMB, THUMB))
            self._photo = ImageTk.PhotoImage(img)
            self.canvas.itemconfigure(self.thumb, image=self._photo)
