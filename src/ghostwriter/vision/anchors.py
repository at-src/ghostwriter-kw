"""Four face anchors per frame (right eye, left eye, nose base, mouth centre) and gap filling."""
from __future__ import annotations

import numpy as np

# MediaPipe FaceMesh indices. The subject's right eye is on the image left in an unmirrored frame.
RIGHT_EYE = [33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246, 7]
LEFT_EYE = [263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466, 249]
NOSE_BASE = [97, 98, 2, 326, 327]
LIPS = [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191,
        267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415]
MOUTH_CORNERS = (61, 291)
INNER_LIPS = (13, 14)


def anchors(landmarks: np.ndarray) -> np.ndarray:
    p = landmarks
    return np.vstack([p[RIGHT_EYE].mean(0), p[LEFT_EYE].mean(0), p[NOSE_BASE].mean(0),
                      p[LIPS].mean(0)]).astype(np.float32)


def interpolate(values: list[np.ndarray | None]) -> list[np.ndarray] | None:
    """Fill missing anchors linearly; hold the first and last known values at the ends."""
    known = [i for i, a in enumerate(values) if a is not None]
    if not known:
        return None
    out: list = list(values)
    for a, b in zip(known, known[1:]):
        for k in range(1, b - a):
            out[a + k] = out[a] + (out[b] - out[a]) * (k / (b - a))
    for i in range(known[0]):
        out[i] = out[known[0]]
    for i in range(known[-1] + 1, len(out)):
        out[i] = out[known[-1]]
    return out


def mouth_open(landmarks: np.ndarray) -> float:
    width = np.linalg.norm(landmarks[MOUTH_CORNERS[0]] - landmarks[MOUTH_CORNERS[1]]) + 1e-6
    return float(np.linalg.norm(landmarks[INNER_LIPS[0]] - landmarks[INNER_LIPS[1]]) / width)
