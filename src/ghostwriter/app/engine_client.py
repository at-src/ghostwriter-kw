"""HTTP client for the local Engine, and starting the Engine when it is not running."""
from __future__ import annotations

import subprocess
import sys
import time
from typing import Callable

import httpx
import numpy as np

from ..engine.wire import encode_crops, encode_wav


class EngineUnavailable(RuntimeError):
    pass


class EngineClient:
    def __init__(self, base_url: str, transport: httpx.BaseTransport | None = None) -> None:
        self._http = httpx.Client(base_url=base_url, transport=transport,
                                  timeout=httpx.Timeout(60.0, connect=2.0))
        self._health: dict | None = None
        self._checked_at = 0.0

    def health(self) -> dict | None:
        try:
            self._health = self._http.get("/health").json()
        except (httpx.HTTPError, ValueError):
            self._health = None
        self._checked_at = time.monotonic()
        return self._health

    @property
    def ready(self) -> bool:
        """Whether the Engine is ready. Uses a health answer from the last few seconds when there is one,
        so a hotkey press does not wait for a network round trip."""
        if self._health is not None and time.monotonic() - self._checked_at < 5.0:
            return self._health.get("state") == "ready"
        h = self.health()
        return bool(h and h.get("state") == "ready")

    def refresh_forever(self, interval: float = 2.0, stop=None) -> None:
        """Keep the cached health answer fresh; run on a background thread."""
        while stop is None or not stop.is_set():
            self.health()
            time.sleep(interval)

    @property
    def preprocess(self) -> dict | None:
        h = self._health or self.health()
        return h.get("preprocess") if h else None

    def _post(self, path: str, **kw) -> dict:
        try:
            r = self._http.post(path, **kw)
        except httpx.HTTPError as e:
            raise EngineUnavailable(str(e)) from e
        if r.status_code != 200:
            raise EngineUnavailable(f"engine answered {r.status_code}: {r.text[:200]}")
        return r.json()

    def transcribe_silent(self, lip: np.ndarray, face: np.ndarray | None) -> dict:
        return self._post("/transcribe/silent", content=encode_crops(lip, face),
                          headers={"content-type": "application/octet-stream"})

    def transcribe_voice(self, samples: np.ndarray) -> dict:
        return self._post("/transcribe/voice", content=encode_wav(samples), headers={"content-type": "audio/wav"})

    def set_config(self, lip_reader: str | None = None, cleanup: bool | None = None) -> dict:
        body = {k: v for k, v in {"lip_reader": lip_reader, "cleanup": cleanup}.items() if v is not None}
        return self._post("/config", json=body)


def _spawn_engine(config_path) -> subprocess.Popen:
    args = [sys.executable, "-m", "ghostwriter"]
    if config_path:
        args += ["--config", str(config_path)]
    args.append("engine")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.Popen(args, creationflags=flags, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def ensure_engine(client: EngineClient, autostart: bool, config_path=None,
                  launch: Callable = _spawn_engine, on_wait: Callable[[], None] | None = None,
                  timeout: float = 900, poll: float = 0.5, sleep=time.sleep):
    """Start the Engine if nothing answers. Returns the started process, or None if one was running.

    Waits until the Engine reports `ready` or `error`.
    """
    proc = None
    if client.health() is None:
        if not autostart:
            raise EngineUnavailable("the engine is not running and autostart is off")
        proc = launch(config_path)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        h = client.health()
        if h and h.get("state") in ("ready", "error"):
            return proc
        if proc is not None and proc.poll() is not None:
            raise EngineUnavailable("the engine stopped while starting; run `ghostwriter engine` to see why")
        if on_wait:
            on_wait()
        sleep(poll)
    raise EngineUnavailable("the engine did not become ready in time")
