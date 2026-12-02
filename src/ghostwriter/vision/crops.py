"""Lip and face crops aligned to the reference face, in the layout the lip reader was trained on."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CropParams:
    size: int
    lip_reference: np.ndarray
    face_reference: np.ndarray
    reference_canvas: int
    face_canvas: int
    smoothing_window: int

    @classmethod
    def from_dict(cls, d: dict) -> "CropParams":
        """Read the keys this class defines; other keys in the Engine's preprocess block are ignored."""
        return cls(size=int(d["size"]),
                   lip_reference=np.asarray(d["lip_reference"], dtype=np.float32),
                   face_reference=np.asarray(d["face_reference"], dtype=np.float32),
                   reference_canvas=int(d["reference_canvas"]),
                   face_canvas=int(d.get("face_canvas", d["reference_canvas"])),
                   smoothing_window=int(d["smoothing_window"]))


def _smoothed(anchors: list[np.ndarray], i: int, window: int) -> np.ndarray:
    n = len(anchors)
    m = min(window // 2, i, n - 1 - i)
    sm = np.mean(anchors[i - m:i + m + 1], axis=0)
    return sm + (anchors[i].mean(axis=0) - sm.mean(axis=0))


def _transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    tf, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst, method=cv2.LMEDS)
    if tf is None:
        tf, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst)
    if tf is None:  # degenerate anchors: centre the frame instead
        tf = np.array([[1, 0, dst[:, 0].mean() - src[:, 0].mean()],
                       [0, 1, dst[:, 1].mean() - src[:, 1].mean()]], dtype=np.float64)
    return tf


def lip_crops(frames: list[np.ndarray], anchors: list[np.ndarray], p: CropParams) -> np.ndarray:
    canvas, half = p.reference_canvas, p.size // 2
    out = np.empty((len(frames), p.size, p.size), np.uint8)
    for i, frame in enumerate(frames):
        sm = _smoothed(anchors, i, p.smoothing_window)
        tf = _transform(sm, p.lip_reference)
        warped = cv2.warpAffine(frame, tf, (canvas, canvas), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mouth = sm[3] @ tf[:2, :2].T + tf[:, 2]
        cx = int(round(float(np.clip(mouth[0], half, canvas - half))))
        cy = int(round(float(np.clip(mouth[1], half, canvas - half))))
        out[i] = warped[cy - half:cy + half, cx - half:cx + half]
    return out


def face_crops(frames: list[np.ndarray], anchors: list[np.ndarray], p: CropParams) -> np.ndarray:
    side = p.face_canvas
    scale = side / p.reference_canvas
    ref = p.face_reference * scale
    out = np.empty((len(frames), p.size, p.size), np.uint8)
    for i, frame in enumerate(frames):
        tf = _transform(_smoothed(anchors, i, p.smoothing_window), ref)
        warped = cv2.warpAffine(frame, tf, (side, side), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[i] = cv2.resize(warped, (p.size, p.size), interpolation=cv2.INTER_AREA)
    return out
