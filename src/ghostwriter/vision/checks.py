"""Framing checks: face found, face size, brightness and head turn."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .anchors import LEFT_EYE, NOSE_BASE, RIGHT_EYE

MIN_FACE_WIDTH = 0.18      # share of the frame width
MAX_YAW_DEGREES = 30.0


def face_box(landmarks: np.ndarray, shape) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x0, y0 = np.clip(landmarks.min(0), 0, [w - 1, h - 1]).astype(int)
    x1, y1 = np.clip(landmarks.max(0), 0, [w - 1, h - 1]).astype(int)
    return int(x0), int(y0), int(x1) + 1, int(y1) + 1


def face_brightness(gray: np.ndarray, landmarks: np.ndarray) -> float:
    x0, y0, x1, y1 = face_box(landmarks, gray.shape)
    region = gray[y0:y1, x0:x1]
    return float(region.mean()) if region.size else 0.0


def face_size(landmarks: np.ndarray, frame_shape) -> float:
    return float((landmarks[:, 0].max() - landmarks[:, 0].min()) / frame_shape[1])


def yaw_estimate(landmarks: np.ndarray) -> float:
    """Head turn in degrees from where the nose sits between the eye centres (0 = facing the camera)."""
    r, l = landmarks[RIGHT_EYE].mean(0), landmarks[LEFT_EYE].mean(0)
    nose = landmarks[NOSE_BASE].mean(0)
    span = l[0] - r[0]
    if abs(span) < 1e-6:
        return 90.0
    offset = (nose[0] - (r[0] + l[0]) / 2) / (span / 2)
    return float(np.degrees(np.arcsin(np.clip(offset, -1.0, 1.0))))


@dataclass
class Check:
    name: str
    ok: bool
    message: str


@dataclass
class FramingReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


def framing_report(gray: np.ndarray, landmarks: np.ndarray | None, brightness_min: float = 60) -> FramingReport:
    if landmarks is None:
        return FramingReport([Check("face", False, "No face found. Face the camera.")])
    size = face_size(landmarks, gray.shape)
    light = face_brightness(gray, landmarks)
    yaw = yaw_estimate(landmarks)
    return FramingReport([
        Check("face", True, "Face found."),
        Check("size", size >= MIN_FACE_WIDTH,
              "Face size is good." if size >= MIN_FACE_WIDTH else "Move closer to the camera."),
        Check("light", light >= brightness_min,
              "Light is good." if light >= brightness_min else "Too dark. Add light in front of you."),
        Check("turn", abs(yaw) <= MAX_YAW_DEGREES,
              "Facing the camera." if abs(yaw) <= MAX_YAW_DEGREES else "Turn your head towards the camera."),
    ])
