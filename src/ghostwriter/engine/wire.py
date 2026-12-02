"""Encoding shared by the App and the Engine: crops as .npz, audio as 16-bit WAV."""
from __future__ import annotations

import io
import wave

import numpy as np

CROP_SIZE = 96
SAMPLE_RATE = 16000


class WireError(ValueError):
    """A request body that is not valid crops or audio."""


def encode_crops(lip: np.ndarray, face: np.ndarray | None) -> bytes:
    buf = io.BytesIO()
    arrays = {"lip": np.ascontiguousarray(lip, dtype=np.uint8)}
    if face is not None:
        arrays["face"] = np.ascontiguousarray(face, dtype=np.uint8)
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _check(name: str, a: np.ndarray, max_frames: int) -> None:
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[1:] != (CROP_SIZE, CROP_SIZE):
        raise WireError(f"{name} must be T×{CROP_SIZE}×{CROP_SIZE} uint8, got {a.dtype} {a.shape}")
    if not 1 <= a.shape[0] <= max_frames:
        raise WireError(f"{name} has {a.shape[0]} frames; allowed 1 to {max_frames}")


def decode_crops(data: bytes, max_frames: int = 25 * 20) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            if "lip" not in z.files:
                raise WireError("missing lip crops")
            lip = z["lip"]
            face = z["face"] if "face" in z.files else None
    except WireError:
        raise
    except Exception as e:
        raise WireError(f"not a valid crops file: {e}") from e
    _check("lip", lip, max_frames)
    if face is not None:
        _check("face", face, max_frames)
        if face.shape[0] != lip.shape[0]:
            raise WireError("lip and face crops have different frame counts")
    return lip, face


def encode_wav(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    x = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = np.round(x * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def decode_wav(data: bytes, max_seconds: float = 120) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != SAMPLE_RATE:
                raise WireError("audio must be 16 kHz mono 16-bit PCM")
            n = w.getnframes()
            if n > max_seconds * SAMPLE_RATE:
                raise WireError(f"audio longer than {max_seconds} seconds")
            pcm = np.frombuffer(w.readframes(n), dtype="<i2")
    except WireError:
        raise
    except Exception as e:
        raise WireError(f"not a valid WAV file: {e}") from e
    return pcm.astype(np.float32) / 32767
