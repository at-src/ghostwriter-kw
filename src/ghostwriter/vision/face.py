"""Face landmarks with MediaPipe Tasks FaceLandmarker."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class FaceTracker:
    """Per-frame landmarks in VIDEO mode, so MediaPipe tracks the face between frames."""

    def __init__(self, model_path: Path) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} is missing; run `ghostwriter setup`")
        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path.resolve())),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, t_ms: int) -> np.ndarray | None:
        """Return 478×2 landmark pixel coordinates, or None when no face is found."""
        t_ms = max(int(t_ms), self._last_ts + 1)  # MediaPipe needs strictly increasing timestamps
        self._last_ts = t_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._lm.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), t_ms)
        if not res.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        return np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float32)

    def close(self) -> None:
        self._lm.close()
