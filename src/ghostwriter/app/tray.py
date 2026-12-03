"""The tray icon and its settings menu."""
from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path
from typing import Callable

from ..config import Config, save_config


def _icon_image():
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((6, 6, 58, 58), fill=(29, 27, 32, 255))
    d.chord((16, 22, 48, 46), 0, 180, fill=(255, 84, 115, 255))
    d.line((18, 32, 46, 32), fill=(255, 255, 255, 255), width=3)
    return img


class Tray:
    def __init__(self, cfg: Config, config_path: Path, engine, on_quit: Callable[[], None],
                 on_check: Callable[[], None], on_change: Callable[[Config], None],
                 cameras: list[int], microphones: list[tuple[int, str]], on_setup: Callable[[], None] | None = None) -> None:
        self.on_setup = on_setup
        self.cfg, self.config_path, self.engine = cfg, Path(config_path), engine
        self.on_quit, self.on_check, self.on_change = on_quit, on_check, on_change
        self.cameras, self.microphones = cameras, microphones
        self.icon = None

    def _apply(self, cfg: Config, engine_update: dict | None = None) -> None:
        self.cfg = cfg
        save_config(cfg, self.config_path)
        self.on_change(cfg)
        if engine_update:
            try:
                self.engine.set_config(**engine_update)
            except Exception:
                pass

    def _set_model(self, model: str):
        def act(icon, item):
            self._apply(dataclasses.replace(self.cfg, silent=dataclasses.replace(self.cfg.silent, model=model)),
                        {"lip_reader": model})
        return act

    def _toggle_cleanup(self, icon, item) -> None:
        on = not self.cfg.cleanup.enabled
        self._apply(dataclasses.replace(self.cfg, cleanup=dataclasses.replace(self.cfg.cleanup, enabled=on)),
                    {"cleanup": on})

    def _set_camera(self, index: int):
        def act(icon, item):
            self._apply(dataclasses.replace(self.cfg, silent=dataclasses.replace(self.cfg.silent, camera=index)))
        return act

    def _set_mic(self, index):
        def act(icon, item):
            self._apply(dataclasses.replace(self.cfg, voice=dataclasses.replace(self.cfg.voice, microphone=index)))
        return act

    def _open_settings(self, icon, item) -> None:
        if not self.config_path.exists():
            save_config(self.cfg, self.config_path)
        if sys.platform == "win32":
            os.startfile(self.config_path)  # noqa: S606 - opens the user's own settings file

    def menu(self):
        import pystray
        M, I = pystray.Menu, pystray.MenuItem
        model = lambda name, label: I(label, self._set_model(name), radio=True,
                                      checked=lambda item: self.cfg.silent.model == name)
        cams = [I(f"Camera {i}", self._set_camera(i), radio=True,
                  checked=lambda item, i=i: self.cfg.silent.camera in (i, "auto" if i == 0 else None))
                for i in self.cameras] or [I("No camera found", None, enabled=False)]
        mics = [I("Default", self._set_mic("default"), radio=True,
                  checked=lambda item: self.cfg.voice.microphone == "default")]
        mics += [I(name[:40], self._set_mic(i), radio=True, checked=lambda item, i=i: self.cfg.voice.microphone == i)
                 for i, name in self.microphones]
        return M(
            I("Silent model", M(model("flare-llm-large", "FLARE-LLM Large (best)"),
                                model("flare-large", "FLARE Large (lighter)"))),
            I("Cleanup", self._toggle_cleanup, checked=lambda item: self.cfg.cleanup.enabled),
            I("Camera", M(*cams)),
            I("Microphone", M(*mics)),
            M.SEPARATOR,
            I("Check framing", lambda icon, item: self.on_check(), default=True),
            I("Change models, modes and keys...", lambda icon, item: self.on_setup and self.on_setup()),
            I("Open settings file", self._open_settings),
            I("Quit", lambda icon, item: self.on_quit()),
        )

    def start(self) -> None:
        import pystray
        self.icon = pystray.Icon("ghostwriter", _icon_image(), "Ghostwriter", self.menu())
        self.icon.run_detached()

    def notify(self, text: str) -> None:
        if self.icon is not None:
            try:
                self.icon.notify(text, "Ghostwriter")
            except Exception:
                pass

    def stop(self) -> None:
        if self.icon is not None:
            self.icon.stop()
