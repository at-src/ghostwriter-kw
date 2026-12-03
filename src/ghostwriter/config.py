"""Ghostwriter settings: one TOML file in the user's configuration folder."""
from __future__ import annotations

import dataclasses
import os
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import platformdirs

APP_NAME = "Ghostwriter"
HOTKEYS = ("right_ctrl", "right_alt", "left_alt", "right_shift")
SILENT_MODELS = ("flare-llm-large", "flare-large")


class ConfigError(Exception):
    def __init__(self, key: str, reason: str) -> None:
        super().__init__(f"{key}: {reason}")
        self.key = key
        self.reason = reason


@dataclass(frozen=True)
class Hotkeys:
    silent: str = "right_ctrl"
    voice: str = "right_alt"
    setup: str = "<ctrl>+<alt>+g"      # opens the setup screen again; empty turns it off
    min_hold_seconds: float = 0.5


DEFAULT_VOICE_MODEL = "nemo-parakeet-tdt-0.6b-v2"


@dataclass(frozen=True)
class Silent:
    enabled: bool = True
    model: str = "flare-llm-large"
    camera: str | int = "auto"
    max_seconds: float = 20
    face_missing_limit: float = 0.2
    brightness_min: float = 60


@dataclass(frozen=True)
class Voice:
    enabled: bool = True
    model: str = DEFAULT_VOICE_MODEL   # any onnx-asr model name
    language: str = ""                 # for models that take one (Whisper, Canary); empty: the model decides
    microphone: str | int = "default"
    max_seconds: float = 120
    silence_rms: float = 0.01


@dataclass(frozen=True)
class Cleanup:
    enabled: bool = True
    model: str = "Qwen/Qwen3-4B-Instruct-2507"
    max_edit_ratio: float = 0.35
    timeout_seconds: float = 8


@dataclass(frozen=True)
class Output:
    append_space: bool = True


@dataclass(frozen=True)
class Engine:
    host: str = "127.0.0.1"
    port: int = 8765
    autostart: bool = True


@dataclass(frozen=True)
class Privacy:
    save_clips: bool = False
    debug_log: bool = False
    camera_idle_seconds: float = 60


@dataclass(frozen=True)
class Paths:
    models: str = ""


@dataclass(frozen=True)
class Config:
    hotkeys: Hotkeys = field(default_factory=Hotkeys)
    silent: Silent = field(default_factory=Silent)
    voice: Voice = field(default_factory=Voice)
    cleanup: Cleanup = field(default_factory=Cleanup)
    output: Output = field(default_factory=Output)
    engine: Engine = field(default_factory=Engine)
    privacy: Privacy = field(default_factory=Privacy)
    paths: Paths = field(default_factory=Paths)

    @property
    def models_dir(self) -> Path:
        if self.paths.models:
            return Path(self.paths.models).expanduser()
        return Path(platformdirs.user_data_dir(APP_NAME, appauthor=False)) / "models"

    @property
    def engine_url(self) -> str:
        return f"http://{self.engine.host}:{self.engine.port}"


def speech_dir(models_dir: Path, model: str) -> Path:
    """Folder of a speech model: the default keeps its own name, others live under asr/."""
    if model == DEFAULT_VOICE_MODEL:
        return Path(models_dir) / "parakeet-tdt-0.6b-v2"
    return Path(models_dir) / "asr" / model.replace("/", "--")


def default_path() -> Path:
    return Path(platformdirs.user_config_dir(APP_NAME, appauthor=False)) / "config.toml"


def data_dir() -> Path:
    return Path(platformdirs.user_data_dir(APP_NAME, appauthor=False))


def _check_value(section: str, name: str, value, default):
    key = f"{section}.{name}"
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(key, "must be true or false")
    elif isinstance(default, (int, float)) and not isinstance(default, bool):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(key, "must be a number")
        if value < 0:
            raise ConfigError(key, "must not be negative")
        if isinstance(default, int) and not isinstance(default, bool) and section == "engine":
            if not isinstance(value, int) or not 1 <= value <= 65535:
                raise ConfigError(key, "must be a port number from 1 to 65535")
    elif isinstance(default, str) and name not in ("camera", "microphone"):
        if not isinstance(value, str):
            raise ConfigError(key, "must be text")
    elif name in ("camera", "microphone"):
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ConfigError(key, "must be text or a device number")
    if key in ("hotkeys.silent", "hotkeys.voice") and value not in HOTKEYS:
        raise ConfigError(key, f"must be one of {', '.join(HOTKEYS)}")
    if key == "silent.model" and value not in SILENT_MODELS:
        raise ConfigError(key, f"must be one of {', '.join(SILENT_MODELS)}")
    if key == "voice.model" and not str(value).strip():
        raise ConfigError(key, "must name an onnx-asr model")
    if key == "silent.face_missing_limit" and value > 1:
        raise ConfigError(key, "must be between 0 and 1")
    if key == "engine.host" and value != "127.0.0.1":
        raise ConfigError(key, "must be 127.0.0.1; the engine listens only on this machine")
    return value


def from_dict(data: dict) -> Config:
    sections = {}
    for f in dataclasses.fields(Config):
        sections[f.name] = f.default_factory()
    for section, values in data.items():
        if section not in sections:
            raise ConfigError(section, "unknown section")
        if not isinstance(values, dict):
            raise ConfigError(section, "must be a table")
        default_obj = sections[section]
        known = {f.name: getattr(default_obj, f.name) for f in dataclasses.fields(default_obj)}
        updates = {}
        for name, value in values.items():
            if name not in known:
                raise ConfigError(f"{section}.{name}", "unknown key")
            updates[name] = _check_value(section, name, value, known[name])
        sections[section] = dataclasses.replace(default_obj, **updates)
    cfg = Config(**sections)
    if not cfg.silent.enabled and not cfg.voice.enabled:
        raise ConfigError("voice.enabled", "at least one of silent and voice mode must be on")
    if cfg.hotkeys.silent == cfg.hotkeys.voice:
        raise ConfigError("hotkeys.voice", "must differ from hotkeys.silent")
    return cfg


def to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def load_config(path: Path | None = None) -> Config:
    path = Path(path) if path else default_path()
    if not path.exists():
        return Config()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(str(path), f"is not valid TOML: {e}") from e
    return from_dict(data)


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def dumps(cfg: Config) -> str:
    lines = []
    for section, values in to_dict(cfg).items():
        lines.append(f"[{section}]")
        lines.extend(f"{k} = {_toml_value(v)}" for k, v in values.items())
        lines.append("")
    return "\n".join(lines)


def save_config(cfg: Config, path: Path | None = None) -> None:
    path = Path(path) if path else default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".config-", suffix=".toml")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(dumps(cfg))
    os.replace(tmp, path)


def default_config_text(silent_model: str = "flare-llm-large", cleanup: bool = True, silent_on: bool = True,
                        voice_on: bool = True, voice_model: str = DEFAULT_VOICE_MODEL, language: str = "") -> str:
    return f"""# Ghostwriter settings. Delete a line to use its default.

[hotkeys]
silent = "right_ctrl"        # right_ctrl | right_alt | left_alt | right_shift
voice = "right_alt"
setup = "<ctrl>+<alt>+g"     # opens the setup screen again; "" turns it off
min_hold_seconds = 0.5

[silent]
enabled = {_toml_value(silent_on)}
model = "{silent_model}"    # flare-llm-large | flare-large
camera = "auto"              # "auto" or a camera number
max_seconds = 20
face_missing_limit = 0.2     # share of frames without a face that discards the recording
brightness_min = 60          # mean grey level of the face, 0-255

[voice]
enabled = {_toml_value(voice_on)}
model = "{voice_model}"   # any onnx-asr model, e.g. nemo-parakeet-tdt-0.6b-v3, nemo-canary-1b-v2, whisper-base
language = "{language}"            # for Whisper and Canary, e.g. "de"; empty: the model decides
microphone = "default"
max_seconds = 120
silence_rms = 0.01

[cleanup]
enabled = {_toml_value(cleanup)}
model = "Qwen/Qwen3-4B-Instruct-2507"
max_edit_ratio = 0.35
timeout_seconds = 8

[output]
append_space = true

[engine]
host = "127.0.0.1"
port = 8765
autostart = true

[privacy]
save_clips = false
debug_log = false
camera_idle_seconds = 60

[paths]
models = ""                  # empty: the Ghostwriter data folder
"""
