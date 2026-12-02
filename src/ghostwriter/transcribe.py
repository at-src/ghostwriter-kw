"""`ghostwriter transcribe`: run a video or audio file through the same path as a live dictation."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from .config import Config, default_path

OK, USAGE, ENGINE_UNAVAILABLE, RECOGNITION_FAILED = 0, 2, 3, 4


def video_samples(path, tracker):
    """Read a video with its own frame timestamps and track the face in every frame."""
    import cv2

    from .vision.resample import FrameSample

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot read video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    samples, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pos = cap.get(cv2.CAP_PROP_POS_MSEC)
        t = pos / 1000 if pos > 0 else i / fps
        samples.append(FrameSample(t, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), tracker.detect(frame, int(t * 1000))))
        i += 1
    cap.release()
    return samples


def audio_samples(path) -> np.ndarray:
    import soundfile as sf
    import soxr

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    return soxr.resample(mono, sr, 16000).astype(np.float32) if sr != 16000 else mono


def run_transcribe(cfg: Config, args, client=None, tracker=None, out=print) -> int:
    from .app.controller import silent_crops
    from .app.engine_client import EngineClient, EngineUnavailable, ensure_engine
    from .vision.crops import CropParams

    if not args.file.exists():
        print(f"ghostwriter: no such file {args.file}", file=sys.stderr)
        return USAGE
    client = client or EngineClient(cfg.engine_url)
    started = None
    try:
        started = ensure_engine(client, True, getattr(args, "config", None) or default_path())
        h = client.health() or {}
        if h.get("state") != "ready":
            print(f"ghostwriter: engine not ready: {h.get('error')}", file=sys.stderr)
            return ENGINE_UNAVAILABLE
        t0 = time.monotonic()
        if args.mode == "silent":
            if tracker is None:
                from .vision.face import FaceTracker
                tracker = FaceTracker(cfg.models_dir / "face_landmarker.task")
            crops = silent_crops(video_samples(args.file, tracker), CropParams.from_dict(h["preprocess"]),
                                 cfg.silent.face_missing_limit)
            if crops is None:
                print("ghostwriter: face not visible in enough frames", file=sys.stderr)
                return RECOGNITION_FAILED
            result = client.transcribe_silent(*crops)
        else:
            result = client.transcribe_voice(audio_samples(args.file))
    except EngineUnavailable as e:
        print(f"ghostwriter: {e}", file=sys.stderr)
        return ENGINE_UNAVAILABLE
    except ValueError as e:
        print(f"ghostwriter: {e}", file=sys.stderr)
        return USAGE
    finally:
        if started is not None:
            started.terminate()
    if args.json:
        out(json.dumps({"mode": args.mode, "model": result.get("model"), "raw": result.get("raw"),
                        "final": result.get("final"), "ms": int((time.monotonic() - t0) * 1000)}))
    else:
        if args.raw:
            out(f"raw:   {result.get('raw')}")
        out(result.get("final") or "")
    return OK if result.get("final") else RECOGNITION_FAILED
