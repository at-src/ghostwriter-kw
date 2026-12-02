"""Microphone recording at 16 kHz mono. The stream is open only during a voice dictation."""
from __future__ import annotations

import threading

import numpy as np

SAMPLE_RATE = 16000


def list_microphones() -> list[tuple[int, str]]:
    import sounddevice as sd
    return [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


class Microphone:
    def __init__(self, device: str | int = "default", sample_rate: int = SAMPLE_RATE) -> None:
        self.device = None if device == "default" else device
        self.sample_rate = sample_rate
        self._chunks: list[np.ndarray] = []
        self._stream = None
        self._lock = threading.Lock()

    def _callback(self, indata, frames, time_info, status) -> None:
        with self._lock:
            self._chunks.append(indata[:, 0].copy())

    def start_recording(self) -> None:
        import sounddevice as sd
        with self._lock:
            self._chunks = []
        self._stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32",
                                      device=self.device, callback=self._callback)
        self._stream.start()

    def stop_recording(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        with self._lock:
            chunks, self._chunks = self._chunks, []
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def is_silent(samples: np.ndarray, threshold: float) -> bool:
    """True when no 50 ms window rises above the RMS threshold."""
    if samples.size == 0:
        return True
    win = 800
    n = samples.size // win
    if n == 0:
        return float(np.sqrt(np.mean(samples ** 2))) < threshold
    rms = np.sqrt(np.mean(samples[: n * win].reshape(n, win) ** 2, axis=1))
    return bool(rms.max() < threshold)
