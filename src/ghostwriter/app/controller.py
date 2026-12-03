"""DictationController: the silent and voice pipelines, independent of any UI toolkit."""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Config
from ..engine.wire import encode_crops, encode_wav
from ..vision.anchors import anchors, interpolate
from ..vision.crops import CropParams, face_crops, lip_crops
from ..vision.resample import resample_25fps
from .mic import is_silent
from .paste_win import InsertOutcome
from .ptt import Mode

log = logging.getLogger("ghostwriter.app")

MESSAGES = {
    "engine": "Engine not ready",
    "face": "Face not visible",
    "silence": "No speech heard",
    "empty": "Nothing recognised",
    "copied": "Copied to clipboard",
    "failed": "Transcription failed",
    "camera": "Camera unavailable",
    "cancelled": "Cancelled",
    "dark": "Too dark",
    "camera_off": "Camera off",
    "off_silent": "Silent mode is off",
    "off_voice": "Voice mode is off",
}


def silent_crops(samples, params: CropParams, face_missing_limit: float):
    """Frames -> (lip, face) crops at 25 fps, or None when the face is missing too often."""
    frames = resample_25fps(samples)
    if not frames:
        return None
    found = [anchors(f.landmarks) if f.landmarks is not None else None for f in frames]
    missing = sum(a is None for a in found) / len(found)
    filled = interpolate(found)
    if filled is None or missing > face_missing_limit:
        return None
    grays = [f.gray for f in frames]
    return lip_crops(grays, filled, params), face_crops(grays, filled, params)


class DictationController:
    def __init__(self, cfg: Config, camera, mic, engine, overlay, insert: Callable[[str, int], InsertOutcome],
                 foreground: Callable[[], int], clips_dir: Path, run_async: Callable | None = None,
                 timer_factory=threading.Timer) -> None:
        self.cfg, self.camera, self.mic, self.engine, self.overlay = cfg, camera, mic, engine, overlay
        self.insert, self.foreground, self.clips_dir = insert, foreground, Path(clips_dir)
        self.run_async = run_async or (lambda fn: threading.Thread(target=fn, daemon=True).start())
        self.timer_factory = timer_factory
        self.ptt = None            # set by the app after the PushToTalk is built
        self._target = 0
        self._timer = None
        self._mode: Mode | None = None

    # ---- push-to-talk callbacks (called on the hotkey thread)

    def on_start(self, mode: Mode) -> bool:
        if not (self.cfg.silent.enabled if mode is Mode.SILENT else self.cfg.voice.enabled):
            self.overlay.message(MESSAGES["off_silent" if mode is Mode.SILENT else "off_voice"])
            return False
        if not self.engine.ready:
            self.overlay.message(MESSAGES["engine"])
            return False
        self._target = self.foreground()
        try:
            (self.camera if mode is Mode.SILENT else self.mic).start_recording()
        except Exception as e:
            log.warning("could not start recording: %s", e)
            self.overlay.message(MESSAGES["camera"] if mode is Mode.SILENT else MESSAGES["failed"])
            return False
        self._mode = mode
        limit = self.cfg.silent.max_seconds if mode is Mode.SILENT else self.cfg.voice.max_seconds
        self._timer = self.timer_factory(limit, self._limit)
        self._timer.daemon = True
        self._timer.start()
        self.overlay.listening(mode)
        log.info("%s dictation started", mode.value)
        return True

    def _limit(self) -> None:
        if self.ptt is not None:
            self.ptt.limit_reached()

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _collect(self, mode: Mode):
        self._stop_timer()
        self._mode = None
        return self.camera.stop_recording() if mode is Mode.SILENT else self.mic.stop_recording()

    def on_cancel(self, mode: Mode, reason: str) -> None:
        log.info("%s dictation cancelled: %s", mode.value, reason)
        data = self._collect(mode)
        del data
        if reason == "esc":
            self.camera_off()
        else:
            self.overlay.hide()

    def camera_off(self) -> None:
        """Esc: discard any recording and turn the camera off now instead of after the idle time."""
        was_on = getattr(self.camera, "is_open", lambda: False)()
        self.camera.close()
        if was_on:
            self.overlay.message(MESSAGES["camera_off"])
        else:
            self.overlay.hide()

    def on_stop(self, mode: Mode) -> None:
        data = self._collect(mode)
        log.info("%s dictation stopped: %d %s", mode.value, len(data), "frames" if mode is Mode.SILENT else "samples")
        self.overlay.working()
        self.run_async(lambda: self._finish(mode, data))

    # ---- pipelines (worker thread)

    def _finish(self, mode: Mode, data) -> None:
        payload = None
        try:
            if mode is Mode.SILENT:
                pre = self.engine.preprocess
                if not data and getattr(self.camera, "error", None):
                    self.overlay.message(MESSAGES["camera"])
                    return
                crops = silent_crops(data, CropParams.from_dict(pre), self.cfg.silent.face_missing_limit) if pre else None
                if crops is None:
                    self.overlay.message(MESSAGES["face"])
                    return
                payload = crops
                result = self.engine.transcribe_silent(*crops)
            else:
                if is_silent(data, self.cfg.voice.silence_rms):
                    self.overlay.message(MESSAGES["silence"])
                    return
                payload = data
                result = self.engine.transcribe_voice(data)
        except Exception as e:
            log.warning("transcription failed: %s", type(e).__name__)
            self.overlay.message(MESSAGES["failed"])
            return
        finally:
            data = None
        log.info("%s result in %s ms from %s", mode.value, result.get("ms"), result.get("model"))
        text = (result.get("final") or "").strip()
        if self.cfg.privacy.save_clips:
            self._save_clip(mode, payload, result)
        payload = None
        if not text:
            self.overlay.message(MESSAGES["empty"])
            return
        if self.cfg.output.append_space:
            text += " "
        outcome = self.insert(text, self._target)
        log.info("insert: %s into window %s (now %s)", outcome.value, self._target, self.foreground())
        if outcome is InsertOutcome.COPIED:
            self.overlay.message(MESSAGES["copied"])
        else:
            self.overlay.done(text.strip())

    def _save_clip(self, mode: Mode, payload, result: dict) -> None:
        folder = self.clips_dir / time.strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        if mode is Mode.SILENT:
            (folder / "crops.npz").write_bytes(encode_crops(*payload))
        else:
            (folder / "audio.wav").write_bytes(encode_wav(payload))
        info = {"mode": mode.value, **{k: result.get(k) for k in ("model", "raw", "final", "cleaned", "ms")}}
        (folder / "result.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # ---- live status for the Overlay while a silent dictation records

    def preview_status(self) -> tuple[np.ndarray | None, bool, bool] | None:
        """(mouth thumbnail, face found, too dark), or None when not recording silently."""
        if self._mode is not Mode.SILENT:
            return None
        p = self.camera.latest_preview()
        if p is None:
            return "starting"
        return p.mouth_bgr, p.face_found, p.face_found and p.brightness < self.cfg.silent.brightness_min
