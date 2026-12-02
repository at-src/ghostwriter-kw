"""Resample timestamped frames to the model's 25 frames per second."""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Sequence

import numpy as np

FPS = 25


@dataclass
class FrameSample:
    t: float                       # seconds, monotonic clock
    gray: np.ndarray               # H×W uint8
    landmarks: np.ndarray | None   # 478×2 float32 pixel coordinates, or None


def resample_times(times: Sequence[float], fps: int = FPS) -> list[int]:
    """Indices of the input samples nearest to t0 + k/fps for k = 0 … floor((t_last − t0)·fps)."""
    if not times:
        return []
    t0 = times[0]
    n = int(np.floor((times[-1] - t0) * fps + 1e-9)) + 1
    idx = []
    for k in range(n):
        target = t0 + k / fps
        j = bisect.bisect_left(times, target)
        if j == 0:
            idx.append(0)
        elif j >= len(times):
            idx.append(len(times) - 1)
        else:
            idx.append(j if times[j] - target < target - times[j - 1] else j - 1)
    return idx


def resample_25fps(samples: list[FrameSample]) -> list[FrameSample]:
    return [samples[i] for i in resample_times([s.t for s in samples])]
