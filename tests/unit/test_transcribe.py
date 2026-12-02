import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import soundfile as sf

from ghostwriter.config import Config
from ghostwriter.engine.models import DEFAULT_PREPROCESS
from ghostwriter.transcribe import ENGINE_UNAVAILABLE, OK, run_transcribe
from tests.unit.test_vision import synthetic_landmarks


class Client:
    def __init__(self, state="ready"):
        self.state, self.sent = state, []

    def health(self):
        return {"state": self.state, "error": None, "preprocess": DEFAULT_PREPROCESS}

    def transcribe_silent(self, lip, face):
        self.sent.append(lip.shape)
        return {"raw": "raw words", "final": "Final words.", "model": "flare-large"}

    def transcribe_voice(self, samples):
        self.sent.append(samples.shape)
        return {"raw": "raw voice", "final": "Final voice.", "model": "parakeet"}


class Tracker:
    def detect(self, frame, t_ms):
        return synthetic_landmarks()


def args(path, mode, **kw):
    return SimpleNamespace(file=Path(path), mode=mode, raw=kw.get("raw", False), json=kw.get("json", False),
                           config=None)


def test_transcribe_video_and_audio(tmp_path):
    """Validates Requirements 12.1, 12.2 and 12.3."""
    video = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 480))
    for _ in range(25):
        w.write(np.full((480, 640, 3), 120, np.uint8))
    w.release()
    lines, c = [], Client()
    assert run_transcribe(Config(), args(video, "silent", json=True), client=c, tracker=Tracker(),
                          out=lines.append) == OK
    rec = json.loads(lines[0])
    assert rec["final"] == "Final words." and rec["raw"] == "raw words" and rec["mode"] == "silent"
    assert c.sent[0][1:] == (96, 96) and 20 <= c.sent[0][0] <= 26

    audio = tmp_path / "a.wav"
    sf.write(audio, np.zeros(44100, np.float32), 44100)
    lines = []
    assert run_transcribe(Config(), args(audio, "voice", raw=True), client=c, out=lines.append) == OK
    assert lines == ["raw:   raw voice", "Final voice."] and c.sent[1] == (16000,)


def test_engine_not_ready(tmp_path):
    f = tmp_path / "a.wav"
    sf.write(f, np.zeros(1600, np.float32), 16000)
    assert run_transcribe(Config(), args(f, "voice"), client=Client(state="error"), out=print) == ENGINE_UNAVAILABLE
