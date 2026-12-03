"""Assemble and run the desktop app, and the framing check window."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import Config, data_dir, default_path
from ..vision.checks import face_box, framing_report

log = logging.getLogger("ghostwriter.app")
LANDMARKER = "face_landmarker.task"


def _tracker(cfg: Config):
    from ..vision.face import FaceTracker
    return FaceTracker(cfg.models_dir / LANDMARKER)


def run_check(cfg: Config, camera=None) -> int:
    """Camera preview with the detected face, the mouth region and the result of each check."""
    from ..vision.anchors import LIPS
    from .camera import Camera

    own = camera is None
    camera = camera or Camera(cfg.silent.camera, _tracker(cfg), cfg.privacy.camera_idle_seconds)
    try:
        camera.set_preview(True)
    except RuntimeError:
        print("Camera unavailable")
        return 1
    title = "Ghostwriter framing check (press Esc to close)"
    try:
        while True:
            latest = camera.latest_frame()
            if latest is None:
                time.sleep(0.03)
                continue
            frame, lm = latest
            view = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            report = framing_report(gray, lm, cfg.silent.brightness_min)
            if lm is not None:
                x0, y0, x1, y1 = face_box(lm, frame.shape)
                cv2.rectangle(view, (x0, y0), (x1, y1), (140, 220, 77), 2)
                lips = lm[LIPS].astype(np.int32)
                cv2.polylines(view, [cv2.convexHull(lips)], True, (115, 84, 255), 2)
            view = cv2.flip(view, 1)
            for i, c in enumerate(report.checks):
                colour = (77, 217, 140) if c.ok else (94, 107, 255)
                cv2.putText(view, ("OK  " if c.ok else "FIX ") + c.message, (16, 34 + 30 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
            cv2.imshow(title, view)
            if cv2.waitKey(30) in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.set_preview(False)
        cv2.destroyWindow(title)
        if own:
            camera.close()
    return 0


def run_app(cfg: Config, config_path: Path | None = None) -> int:
    import tkinter as tk

    from .camera import Camera, list_cameras
    from .controller import DictationController
    from .engine_client import EngineClient, EngineUnavailable, ensure_engine
    from .hotkey_win import HotkeyListener, HotkeyRouter
    from .mic import Microphone, list_microphones
    from .overlay_win import Overlay
    from .paste_win import Win32Clipboard, foreground_window, insert_text, send_ctrl_v
    from .ptt import PushToTalk
    from .tray import Tray

    logging.basicConfig(level=logging.DEBUG if cfg.privacy.debug_log else logging.INFO,
                        format="%(asctime)s %(name)s %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    config_path = Path(config_path) if config_path else default_path()
    root = tk.Tk()
    root.withdraw()

    engine = EngineClient(cfg.engine_url)
    camera = Camera(cfg.silent.camera, _tracker(cfg), cfg.privacy.camera_idle_seconds)
    mic = Microphone(cfg.voice.microphone)
    clipboard = Win32Clipboard()

    def insert(text: str, target: int):
        from .paste_win import window_class
        log.info("target window class: %s", window_class(target))
        return insert_text(text, target, clipboard, foreground_window, send_ctrl_v)

    holder: dict = {}
    overlay = Overlay(root, status=lambda: holder["controller"].preview_status())
    controller = DictationController(cfg, camera, mic, engine, overlay, insert, foreground_window,
                                     data_dir() / "clips")
    holder["controller"] = controller
    ptt = PushToTalk(controller.on_start, controller.on_stop, controller.on_cancel, cfg.hotkeys.min_hold_seconds)
    controller.ptt = ptt


    state = {"proc": None}

    names = {"right_ctrl": "right Ctrl", "right_alt": "right Alt", "left_alt": "left Alt",
             "right_shift": "right Shift"}
    hint = f"Hold {names[cfg.hotkeys.silent]}: mouth  ·  {names[cfg.hotkeys.voice]}: speak  ·  Esc: discard / camera off"
    if cfg.hotkeys.setup:
        hint += "  ·  " + cfg.hotkeys.setup.replace("<", "").replace(">", "").title() + ": setup"

    def start_engine() -> None:
        """Bring the Engine up, then keep the pill on screen: ready, or waiting while the Engine is away."""
        import time

        overlay.loading()
        try:
            state["proc"] = ensure_engine(engine, cfg.engine.autostart, config_path)
        except EngineUnavailable as e:
            log.warning("engine unavailable: %s", e)
        shown = None
        while True:
            h = engine.health()
            now = "ready" if h and h.get("state") == "ready" else "error" if h and h.get("state") == "error" \
                else "loading" if h else "away"
            if now != shown:
                if now == "ready":
                    overlay.idle(hint)
                elif now == "error":
                    overlay.loading("Engine error: " + (h.get("error") or "")[:80])
                    tray.notify(h.get("error") or "Engine error")
                elif now == "loading":
                    overlay.loading("Loading models")
                else:
                    overlay.loading("Engine not reachable · retrying")
                shown = now
            time.sleep(3)

    def quit_app() -> None:
        root.after(0, root.quit)

    def on_change(new_cfg: Config) -> None:
        controller.cfg = new_cfg
        camera.index = 0 if new_cfg.silent.camera == "auto" else int(new_cfg.silent.camera)
        mic.device = None if new_cfg.voice.microphone == "default" else new_cfg.voice.microphone

    def open_check() -> None:
        # The framing check runs as its own process: OpenCV windows need their own main thread.
        import subprocess
        import sys

        camera.close()
        args = [sys.executable, "-m", "ghostwriter"] + (["--config", str(config_path)] if config_path else []) + ["check"]
        subprocess.Popen(args, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def open_setup() -> None:
        # Setup asks questions, so it opens in its own console window.
        import subprocess
        import sys

        args = [sys.executable, "-m", "ghostwriter", "--config", str(config_path), "setup", "--reconfigure"]
        subprocess.Popen(args, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))

    tray = Tray(cfg, config_path, engine, quit_app, open_check, on_change, list_cameras(), list_microphones(),
                on_setup=open_setup)
    listener = HotkeyListener(HotkeyRouter(ptt, cfg.hotkeys.silent, cfg.hotkeys.voice,
                                           on_idle_esc=controller.camera_off),
                              setup_combo=cfg.hotkeys.setup, on_setup=open_setup)
    tray.start()
    listener.start()
    threading.Thread(target=start_engine, daemon=True).start()
    threading.Thread(target=engine.refresh_forever, daemon=True).start()
    try:
        root.mainloop()
    finally:
        listener.stop()
        tray.stop()
        camera.close()
        if state["proc"] is not None:
            state["proc"].terminate()
    return 0
