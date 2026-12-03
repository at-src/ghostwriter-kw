"""The Engine: a local HTTP service that keeps the models loaded and turns recordings into text."""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import dataclasses
import logging
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from ..config import Config
from .cleanup import apply_cleanup
from .models import ModelLoadError
from .wire import SAMPLE_RATE, WireError, decode_crops, decode_wav

log = logging.getLogger("ghostwriter.engine")

LOOPBACK = "127.0.0.1"
from ..config import speech_dir  # noqa: E402,F401  (re-exported for callers)


class ModelFactory:
    """Builds the real models from the models folder. Tests pass a factory of fakes instead."""

    def __init__(self, models_dir: Path, device: str = "cuda") -> None:
        self.models_dir, self.device = Path(models_dir), device

    def lip_reader(self, name: str):
        from .models import FlareLipReader
        return FlareLipReader(self.models_dir / name, self.device)

    def speech(self, model: str = "nemo-parakeet-tdt-0.6b-v2", language: str = ""):
        from .models import OnnxAsrRecogniser
        return OnnxAsrRecogniser(speech_dir(self.models_dir, model), model, language)

    def cleaner(self, model_id: str):
        from .models import QwenCleaner
        return QwenCleaner(str(self.models_dir / model_id.split("/")[-1]), self.device)


class ConfigUpdate(BaseModel):
    lip_reader: str | None = None
    cleanup: bool | None = None


class Engine:
    def __init__(self, cfg: Config, factory) -> None:
        self.cfg, self.factory = cfg, factory
        self.state, self.error = "loading", None
        self.lip_reader = self.speech = self.cleaner = None
        self.lip_name, self.cleanup_on = cfg.silent.model, cfg.cleanup.enabled
        # One worker thread: model loads and dictations run one at a time, in arrival order.
        self.worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine")
        self._lock = threading.Lock()

    # Model loading runs on the worker thread.
    def load(self) -> None:
        self.state, self.error = "loading", None
        try:
            if self.cfg.voice.enabled and self.speech is None:
                self.speech = self.factory.speech(self.cfg.voice.model, self.cfg.voice.language)
            if not self.cfg.silent.enabled:
                if self.lip_reader is not None:
                    self.lip_reader.close()
                    self.lip_reader = None
            elif self.lip_reader is None or self.lip_reader.name != self.lip_name:
                if self.lip_reader is not None:
                    self.lip_reader.close()
                    self.lip_reader = None
                self.lip_reader = self.factory.lip_reader(self.lip_name)
            if self.cleanup_on and self.cleaner is None:
                self.cleaner = self.factory.cleaner(self.cfg.cleanup.model)
            if not self.cleanup_on:
                self.cleaner = None
            self.state = "ready"
        except ModelLoadError as e:
            self.state, self.error = "error", str(e)
        except Exception as e:  # report any load failure through /health instead of crashing
            self.state, self.error = "error", f"could not load models: {e}"
        log.info("engine state: %s %s", self.state, self.error or "")

    def health(self) -> dict:
        return {
            "state": self.state,
            "error": self.error,
            "models": {
                "lip_reader": self.lip_reader.name if self.lip_reader else None,
                "speech": self.speech.name if self.speech else None,
                "cleaner": self.cleaner.name if self.cleaner else None,
            },
            "preprocess": self.lip_reader.preprocess if self.lip_reader else None,
        }

    def _finish(self, raw: str, model: str, t0: float) -> dict:
        final, cleaned = apply_cleanup(raw, self.cleaner if self.cleanup_on else None,
                                       self.cfg.cleanup.max_edit_ratio, self.cfg.cleanup.timeout_seconds,
                                       log=log.debug if self.cfg.privacy.debug_log else None)
        if self.cfg.privacy.debug_log:
            log.debug("raw=%r final=%r", raw, final)
        return {"raw": raw, "final": final, "cleaned": cleaned, "model": model,
                "ms": int((time.monotonic() - t0) * 1000)}

    def run_silent(self, lip, face) -> dict:
        t0 = time.monotonic()
        raw = self.lip_reader.transcribe(lip, face).strip()
        return self._finish(raw, self.lip_reader.name, t0)

    def run_voice(self, samples) -> dict:
        t0 = time.monotonic()
        raw = self.speech.transcribe(samples, SAMPLE_RATE).strip()
        return self._finish(raw, self.speech.name, t0)


def create_app(cfg: Config, factory) -> FastAPI:
    engine = Engine(cfg, factory)
    @contextlib.asynccontextmanager
    async def lifespan(_app):
        engine.worker.submit(engine.load)
        yield
        engine.worker.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Ghostwriter engine", lifespan=lifespan)
    app.state.engine = engine

    async def on_worker(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(engine.worker, fn, *args)

    async def recognise(fn, *args):
        try:
            return await on_worker(fn, *args)
        except Exception as e:
            reason = "not enough GPU memory" if "out of memory" in str(e).lower() else type(e).__name__
            log.warning("recognition failed: %s", reason)
            raise HTTPException(500, f"recognition failed: {reason}")

    def require_ready(kind: str) -> None:
        if engine.state != "ready":
            raise HTTPException(503, f"engine is {engine.state}" + (f": {engine.error}" if engine.error else ""))
        if kind == "silent" and engine.lip_reader is None or kind == "voice" and engine.speech is None:
            raise HTTPException(503, f"{kind} mode is off")

    @app.get("/health")
    async def health() -> dict:
        return engine.health()

    @app.post("/transcribe/silent")
    async def transcribe_silent(request: Request) -> dict:
        require_ready("silent")
        try:
            lip, face = decode_crops(await request.body(), max_frames=int(25 * cfg.silent.max_seconds) + 25)
        except WireError as e:
            raise HTTPException(422, str(e))
        return await recognise(engine.run_silent, lip, face)

    @app.post("/transcribe/voice")
    async def transcribe_voice(request: Request) -> dict:
        require_ready("voice")
        try:
            samples = decode_wav(await request.body(), max_seconds=cfg.voice.max_seconds + 1)
        except WireError as e:
            raise HTTPException(422, str(e))
        return await recognise(engine.run_voice, samples)

    @app.post("/config")
    async def set_config(update: ConfigUpdate) -> dict:
        if update.lip_reader is not None:
            if update.lip_reader not in ("flare-llm-large", "flare-large"):
                raise HTTPException(422, "unknown lip reader")
            engine.lip_name = update.lip_reader
            engine.cfg = dataclasses.replace(engine.cfg, silent=dataclasses.replace(engine.cfg.silent,
                                                                                   model=update.lip_reader))
        if update.cleanup is not None:
            engine.cleanup_on = update.cleanup
        engine.state = "loading"
        await on_worker(engine.load)
        return engine.health()

    return app


def run_engine(cfg: Config) -> int:
    import uvicorn

    if cfg.engine.host != LOOPBACK:
        raise SystemExit("the engine listens only on 127.0.0.1")
    logging.basicConfig(level=logging.DEBUG if cfg.privacy.debug_log else logging.INFO,
                        format="%(asctime)s %(name)s %(message)s")
    app = create_app(cfg, ModelFactory(cfg.models_dir))
    uvicorn.run(app, host=LOOPBACK, port=cfg.engine.port, log_level="warning")
    return 0
