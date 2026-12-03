"""The `ghostwriter` command: app, engine, setup, check and transcribe."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_config

OK, USAGE, ENGINE_UNAVAILABLE, RECOGNITION_FAILED = 0, 2, 3, 4


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ghostwriter", description="Local silent and voice dictation.")
    p.add_argument("--config", type=Path, help="settings file (default: the user's Ghostwriter folder)")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("app", help="run the desktop app")
    sub.add_parser("engine", help="run the recognition engine")
    s = sub.add_parser("setup", help="check the GPU and download models")
    s.add_argument("--silent-model", choices=["flare-llm-large", "flare-large"])
    s.add_argument("--no-cleanup", action="store_true")
    s.add_argument("--modes", choices=["both", "silent", "voice"], help="which dictation modes to set up")
    s.add_argument("--voice-model", help="any onnx-asr model name (default: nemo-parakeet-tdt-0.6b-v2)")
    s.add_argument("--language", help="language code for voice models that take one, e.g. de")
    s.add_argument("--yes", action="store_true", help="download without asking")
    s.add_argument("--reconfigure", action="store_true", help="ask the setup questions again and save the answers")
    sub.add_parser("check", help="open the camera framing check")
    t = sub.add_parser("transcribe", help="transcribe a video or audio file")
    t.add_argument("file", type=Path)
    t.add_argument("--mode", choices=["silent", "voice"], required=True)
    t.add_argument("--raw", action="store_true")
    t.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "setup":
            from .setup_cmd import run_setup
            return run_setup(args)
        cfg = load_config(args.config)
        if args.command == "engine":
            from .engine.server import run_engine
            return run_engine(cfg)
        if args.command == "app":
            from .config import default_path
            if not (args.config or default_path()).exists():
                # First start: ask the setup questions, download the models, then start the app.
                from .setup_cmd import run_setup
                setup_args = argparse.Namespace(config=args.config, silent_model=None, no_cleanup=False, yes=False,
                                                modes=None, voice_model=None, language=None, reconfigure=False)
                code = run_setup(setup_args)
                if code != 0:
                    return code
                cfg = load_config(args.config)
            from .app.main import run_app
            return run_app(cfg, args.config)
        if args.command == "check":
            from .app.main import run_check
            return run_check(cfg)
        if args.command == "transcribe":
            from .transcribe import run_transcribe
            return run_transcribe(cfg, args)
    except ConfigError as e:
        print(f"ghostwriter: invalid setting {e.key}: {e.reason}", file=sys.stderr)
        return USAGE
    return USAGE
