import json

import numpy as np
import pytest

from ghostwriter.app.controller import MESSAGES, DictationController
from ghostwriter.app.engine_client import EngineClient, EngineUnavailable, ensure_engine
from ghostwriter.app.paste_win import InsertOutcome
from ghostwriter.app.ptt import Mode
from ghostwriter.config import Config, from_dict
from ghostwriter.engine.models import DEFAULT_PREPROCESS
from ghostwriter.vision.resample import FrameSample
from tests.unit.test_vision import synthetic_landmarks


class FakeOverlay:
    def __init__(self):
        self.events = []

    def __getattr__(self, name):
        return lambda *a: self.events.append((name, *a))


class FakeEngine:
    def __init__(self, ready=True, text="hello there"):
        self.ready, self.text, self.sent = ready, text, []
        self.preprocess = dict(DEFAULT_PREPROCESS)

    def transcribe_silent(self, lip, face):
        self.sent.append(("silent", lip.shape, face.shape))
        return {"raw": self.text, "final": self.text, "cleaned": False, "model": "fake", "ms": 1}

    def transcribe_voice(self, samples):
        self.sent.append(("voice", samples.shape))
        return {"raw": self.text, "final": self.text, "cleaned": False, "model": "fake", "ms": 1}


class FakeCamera:
    def __init__(self, face_every=1, seconds=1.0):
        self.face_every, self.seconds, self.recording = face_every, seconds, False

    def start_recording(self):
        self.recording = True

    def stop_recording(self):
        self.recording = False
        lm = synthetic_landmarks()
        n = int(self.seconds * 30)
        return [FrameSample(i / 30, np.full((480, 640), 120, np.uint8), lm if i % self.face_every == 0 else None)
                for i in range(n)]

    def latest_preview(self):
        return None

    def close(self):
        self.closed = True


class FakeMic:
    def __init__(self, loud=True):
        self.loud = loud

    def start_recording(self):
        pass

    def stop_recording(self):
        t = np.linspace(0, 200, 16000)
        return (0.2 * np.sin(t) if self.loud else 0 * t).astype(np.float32)


class NoTimer:
    def __init__(self, seconds, fn):
        self.seconds, self.fn, self.daemon = seconds, fn, False

    def start(self):
        pass

    def cancel(self):
        pass


def make(cfg=None, engine=None, camera=None, mic=None, outcome=InsertOutcome.PASTED, tmp_path=None):
    inserted, overlay = [], FakeOverlay()
    c = DictationController(cfg or Config(), camera or FakeCamera(), mic or FakeMic(), engine or FakeEngine(),
                            overlay, lambda text, hwnd: inserted.append((text, hwnd)) or outcome,
                            lambda: 42, tmp_path or "clips", run_async=lambda fn: fn(), timer_factory=NoTimer)
    return c, inserted, overlay


def test_silent_and_voice_success():
    """Validates Requirements 2.3, 4.2 and 6.3."""
    c, inserted, overlay = make()
    assert c.on_start(Mode.SILENT)
    c.on_stop(Mode.SILENT)
    assert c.engine.sent[0][0] == "silent" and c.engine.sent[0][1][1:] == (96, 96)
    assert c.on_start(Mode.VOICE)
    c.on_stop(Mode.VOICE)
    assert inserted == [("hello there ", 42), ("hello there ", 42)]
    assert overlay.events[-1] == ("done", "hello there")


@pytest.mark.parametrize("kw, message", [
    ({"camera": FakeCamera(face_every=2)}, MESSAGES["face"]),
    ({"mic": FakeMic(loud=False)}, MESSAGES["silence"]),
    ({"engine": FakeEngine(text="")}, MESSAGES["empty"]),
    ({"outcome": InsertOutcome.COPIED}, MESSAGES["copied"]),
])
def test_outcome_messages(kw, message):
    """Validates Requirements 2.5, 4.4, 6.4 and 6.5."""
    c, _, overlay = make(**kw)
    mode = Mode.VOICE if "mic" in kw else Mode.SILENT
    c.on_start(mode)
    c.on_stop(mode)
    assert overlay.events[-1] == ("message", message)


def test_engine_not_ready_and_cancel():
    """Validates Requirements 9.5 and 1.5."""
    c, inserted, overlay = make(engine=FakeEngine(ready=False))
    assert c.on_start(Mode.SILENT) is False and overlay.events[-1] == ("message", MESSAGES["engine"])
    c2, inserted2, overlay2 = make()
    c2.on_start(Mode.VOICE)
    c2.on_cancel(Mode.VOICE, "esc")
    assert inserted2 == [] and overlay2.events[-1] == ("hide",)
    assert c2.camera.closed


def test_limit_stops_through_push_to_talk():
    """Validates Requirements 2.6 and 4.3."""
    timers = []

    class Timer(NoTimer):
        def start(self):
            timers.append(self)

    c, inserted, _ = make()
    c.timer_factory = Timer
    stops = []
    c.ptt = type("P", (), {"limit_reached": lambda self: stops.append(1)})()
    c.on_start(Mode.SILENT)
    assert timers[0].seconds == 20
    timers[0].fn()
    assert stops == [1]


def test_clips_saved_only_when_enabled(tmp_path):
    """Validates Requirements 13.2 and 13.3."""
    c, _, _ = make(tmp_path=tmp_path)
    c.on_start(Mode.VOICE)
    c.on_stop(Mode.VOICE)
    assert list(tmp_path.iterdir()) == []
    c, _, _ = make(cfg=from_dict({"privacy": {"save_clips": True}}), tmp_path=tmp_path)
    c.on_start(Mode.SILENT)
    c.on_stop(Mode.SILENT)
    (folder,) = list(tmp_path.iterdir())
    assert {p.name for p in folder.iterdir()} == {"crops.npz", "result.json"}
    assert json.loads((folder / "result.json").read_text())["final"] == "hello there"


class Proc:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


def test_ensure_engine_starts_once_and_waits():
    """Validates Requirement 9.4."""
    answers = iter([None, {"state": "loading"}, {"state": "ready"}])

    class C:
        def health(self):
            return next(answers)

    launched = []
    proc = ensure_engine(C(), True, launch=lambda p: launched.append(p) or Proc(), sleep=lambda s: None)
    assert isinstance(proc, Proc) and len(launched) == 1

    class Running:
        def health(self):
            return {"state": "ready"}

    assert ensure_engine(Running(), True, launch=lambda p: pytest.fail("started a second engine")) is None

    class Down:
        def health(self):
            return None

    with pytest.raises(EngineUnavailable):
        ensure_engine(Down(), False)


def test_engine_client_against_the_engine():
    """Validates Requirements 3.2 and 9.3 through the real HTTP client and a local server."""
    import socket
    import threading
    import time

    import uvicorn

    from ghostwriter.engine.server import create_app
    from tests.unit.test_engine import Factory

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(Config(), Factory()), host="127.0.0.1", port=port,
                                           log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        client = EngineClient(f"http://127.0.0.1:{port}")
        for _ in range(200):
            if client.ready:
                break
            time.sleep(0.02)
        assert client.preprocess["size"] == 96
        r = client.transcribe_silent(np.zeros((5, 96, 96), np.uint8), np.zeros((5, 96, 96), np.uint8))
        assert r["raw"].startswith("silent text")
        assert client.set_config(cleanup=False)["models"]["cleaner"] is None
    finally:
        server.should_exit = True
        t.join(timeout=5)


def test_mode_that_is_off_does_not_record():
    """Validates Requirement 4.6."""
    c, inserted, overlay = make(cfg=from_dict({"silent": {"enabled": False}}))
    assert c.on_start(Mode.SILENT) is False and overlay.events[-1] == ("message", MESSAGES["off_silent"])
    assert c.on_start(Mode.VOICE) is True