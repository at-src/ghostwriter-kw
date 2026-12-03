import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ghostwriter.config import Config, from_dict
from ghostwriter.engine.models import FakeCleaner, FakeLipReader, FakeSpeechRecogniser, ModelLoadError
from ghostwriter.engine.server import create_app
from ghostwriter.engine.wire import encode_crops, encode_wav


class Factory:
    def __init__(self, fail_lip=False, slow=0.0):
        self.fail_lip, self.slow = fail_lip, slow
        self.readers = []
        self.cleaners = 0

    def lip_reader(self, name):
        if self.fail_lip:
            raise ModelLoadError(name, "not enough GPU memory", 17, 3.2)
        r = FakeLipReader(f"silent text from {name}", name=name)
        if self.slow:
            inner = r.transcribe

            def slow(lip, face, inner=inner):
                time.sleep(self.slow)
                return inner(lip, face)
            r.transcribe = slow
        self.readers.append(r)
        return r

    def speech(self, model="nemo-parakeet-tdt-0.6b-v2", language=""):
        self.speech_args = (model, language)
        return FakeSpeechRecogniser("voice text")

    def cleaner(self, model_id):
        self.cleaners += 1
        return FakeCleaner()


def client(cfg=None, factory=None):
    factory = factory or Factory()
    c = TestClient(create_app(cfg or Config(), factory))
    c.__enter__()
    for _ in range(200):
        if c.get("/health").json()["state"] != "loading":
            break
        time.sleep(0.01)
    return c, factory


def crops(t=30, face=True):
    lip = np.zeros((t, 96, 96), np.uint8)
    return encode_crops(lip, lip.copy() if face else None)


def test_health_and_silent_request():
    """Validates Requirements 3.2, 9.3 and 5.2."""
    c, _ = client()
    h = c.get("/health").json()
    assert h["state"] == "ready" and h["models"]["lip_reader"] == "flare-llm-large"
    assert h["preprocess"]["size"] == 96
    r = c.post("/transcribe/silent", content=crops()).json()
    assert r["raw"] == "silent text from flare-llm-large"
    assert r["final"] == "Silent text from flare-llm-large." and r["cleaned"] is True


def test_voice_request_and_cleanup_off():
    """Validates Requirements 4.2 and 5.5."""
    cfg = from_dict({"cleanup": {"enabled": False}})
    c, f = client(cfg)
    r = c.post("/transcribe/voice", content=encode_wav(np.zeros(16000, np.float32))).json()
    assert r == {**r, "raw": "voice text", "final": "voice text", "cleaned": False}
    assert f.cleaners == 0 and c.get("/health").json()["models"]["cleaner"] is None


@pytest.mark.parametrize("path, body", [
    ("/transcribe/silent", b"not an npz"),
    ("/transcribe/silent", encode_crops(np.zeros((3, 64, 64), np.uint8), None)),
    ("/transcribe/voice", b"RIFF...."),
])
def test_rejected_payloads(path, body):
    """Validates Requirements 3.2 and 4.2."""
    c, _ = client()
    assert c.post(path, content=body).status_code == 422


def test_switching_lip_reader_unloads_the_old_one():
    """Validates Requirement 3.3."""
    c, f = client()
    h = c.post("/config", json={"lip_reader": "flare-large"}).json()
    assert h["models"]["lip_reader"] == "flare-large"
    assert f.readers[0].closed is True
    h = c.post("/config", json={"cleanup": False}).json()
    assert h["models"]["cleaner"] is None


def test_load_error_is_reported():
    """Validates Requirements 3.4 and 9.3."""
    c, _ = client(factory=Factory(fail_lip=True))
    h = c.get("/health").json()
    assert h["state"] == "error" and "17 GB" in h["error"]
    assert c.post("/transcribe/silent", content=crops()).status_code == 503


def test_requests_run_one_at_a_time_in_order():
    """Validates Requirement 9.6."""
    c, f = client(factory=Factory(slow=0.05))
    order, threads = [], []
    for i in range(4):
        def go(i=i):
            body = crops(t=10 + i)
            c.post("/transcribe/silent", content=body)
            order.append(i)
        t = threading.Thread(target=go)
        threads.append(t)
        t.start()
        time.sleep(0.01)
    for t in threads:
        t.join()
    assert f.readers[0].calls == [(10 + i, True) for i in range(4)]


def test_modes_off_skip_their_models_and_language_is_passed():
    """Validates Requirements 4.5 and 4.6."""
    c, f = client(from_dict({"silent": {"enabled": False}, "voice": {"model": "nemo-canary-1b-v2", "language": "de"}}))
    h = c.get("/health").json()
    assert h["state"] == "ready" and h["models"]["lip_reader"] is None and f.readers == []
    assert f.speech_args == ("nemo-canary-1b-v2", "de")
    assert c.post("/transcribe/silent", content=crops()).status_code == 503