"""Webcam capture on a background thread, with face landmarks for every recorded frame."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from ..vision.checks import face_brightness
from ..vision.resample import FrameSample

__all__ = ["Camera", "FrameSample", "PreviewFrame", "list_cameras"]


@dataclass
class PreviewFrame:
    mouth_bgr: np.ndarray | None    # mirrored colour thumbnail around the lips, for the Overlay
    face_found: bool
    brightness: float


def _open_device(index: int):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


def list_cameras(limit: int = 5) -> list[int]:
    found = []
    for i in range(limit):
        cap = _open_device(i)
        if cap is not None:
            found.append(i)
            cap.release()
    return found


def mouth_thumbnail(frame: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray | None:
    from ..vision.anchors import LIPS
    lips = landmarks[LIPS]
    cx, cy = lips.mean(0)
    half = max(20.0, float(np.ptp(lips[:, 0])) * 0.9)
    h, w = frame.shape[:2]
    x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
    y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return cv2.flip(cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA), 1)


class Camera:
    """Frames and landmarks are kept only while recording or while the preview is in use."""

    def __init__(self, index: int | str, tracker, idle_seconds: float = 60) -> None:
        self.index = 0 if index == "auto" else int(index)
        self.tracker, self.idle_seconds = tracker, idle_seconds
        self._cap = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._recording: list[FrameSample] | None = None
        self._preview_on = False
        self._preview: PreviewFrame | None = None
        self._last_use = time.monotonic()
        self._stop = threading.Event()

    def _ensure_open(self) -> None:
        if self._cap is None:
            cap = _open_device(self.index)
            if cap is None:
                raise RuntimeError("Camera unavailable")
            self._cap = cap
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
            self._thread.start()
        self._last_use = time.monotonic()

    def _run(self) -> None:
        t_base = time.monotonic()
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            now = time.monotonic()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                active = self._recording is not None or self._preview_on
            if not active:
                if now - self._last_use > self.idle_seconds:
                    break
                continue
            lm = self.tracker.detect(frame, int((now - t_base) * 1000))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            preview = PreviewFrame(mouth_thumbnail(frame, lm) if lm is not None else None, lm is not None,
                                   face_brightness(gray, lm) if lm is not None else 0.0)
            with self._lock:
                if self._recording is not None:
                    self._recording.append(FrameSample(now, gray, lm))
                self._preview = preview
                self._last_frame = (frame, lm)
            self._last_use = now
        self._release()

    def _release(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._preview = None

    def start_recording(self) -> None:
        with self._lock:
            self._recording = []
        self._ensure_open()

    def stop_recording(self) -> list[FrameSample]:
        with self._lock:
            frames, self._recording = self._recording or [], None
            self._preview = None
        self._last_use = time.monotonic()
        return frames

    def set_preview(self, on: bool) -> None:
        with self._lock:
            self._preview_on = on
        if on:
            self._ensure_open()

    def latest_preview(self) -> PreviewFrame | None:
        with self._lock:
            return self._preview

    def latest_frame(self):
        with self._lock:
            return getattr(self, "_last_frame", None)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._release()
