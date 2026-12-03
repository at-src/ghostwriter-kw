"""`ghostwriter setup`: report the GPU, ask what to set up, download the chosen models, write the settings file."""
from __future__ import annotations

import json
import tomllib
from importlib import resources
from pathlib import Path

import httpx

from .config import DEFAULT_VOICE_MODEL, Config, default_config_text, default_path, load_config

CLEANER_GB = 8.0
SILENT_GB = {"flare-llm-large": 17.0, "flare-large": 2.0}


class SetupError(RuntimeError):
    pass


def load_manifest() -> dict:
    return tomllib.loads(resources.files("ghostwriter").joinpath("models.toml").read_text(encoding="utf-8"))


def gpu_report() -> tuple[str | None, float]:
    """(GPU name, free memory in GB); (None, 0) without a CUDA GPU."""
    try:
        import torch
    except ImportError:
        return None, 0.0
    if not torch.cuda.is_available():
        return None, 0.0
    free, _ = torch.cuda.mem_get_info()
    return torch.cuda.get_device_name(0), free / 1e9


def choose_silent_model(free_gb: float, cleanup: bool) -> str:
    need = SILENT_GB["flare-llm-large"] + (CLEANER_GB if cleanup else 0)
    return "flare-llm-large" if free_gb >= need else "flare-large"


def repo_size(repo: str, include: list[str]) -> float | None:
    """Size in GB of the repository files setup will fetch, or None when it cannot be looked up."""
    import fnmatch

    try:
        from huggingface_hub import HfApi
        entries = HfApi().list_repo_tree(repo, recursive=True)
        return sum(getattr(e, "size", 0) or 0 for e in entries
                   if any(fnmatch.fnmatch(getattr(e, "path", ""), p) for p in include)) / 1e9
    except Exception:
        return None


def fetch_repo(repo: str, include: list[str], local_dir: Path) -> None:
    """Fetch the latest files of a Hugging Face repository. Interrupted downloads resume on the next run."""
    from huggingface_hub import snapshot_download
    snapshot_download(repo, allow_patterns=include, local_dir=str(local_dir))


def fetch_url(url: str, dest: Path, client: httpx.Client) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with client.stream("GET", url, follow_redirects=True) as r:
        if r.status_code != 200:
            raise SetupError(f"{dest.name}: download failed with HTTP {r.status_code}")
        with open(part, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    part.replace(dest)

def link_base_model(models_dir: Path, base_dir: Path) -> None:
    mpath = models_dir / "flare-llm-large" / "manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["base_model_path"] = str(base_dir)
    mpath.write_text(json.dumps(m, indent=2), encoding="utf-8")


VOICE_MODELS = [
    ("nemo-parakeet-tdt-0.6b-v2", "Parakeet v2", "lang: en · fast and accurate"),
    ("nemo-parakeet-tdt-0.6b-v3", "Parakeet v3", "lang: en + 24 EU languages, detected automatically"),
    ("nemo-canary-1b-v2", "Canary 1B v2", "lang: en + 24 EU languages"),
    ("onnx-community/whisper-large-v3-turbo", "Whisper large-v3 turbo", "lang: en + about 100 more"),
    ("whisper-base", "Whisper base", "lang: en + about 100 more · small and fast"),
    ("other", "Another model", "type its name"),
]
LANGUAGE_LISTS = [
    "Parakeet v3: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3",
    "Canary:      https://huggingface.co/nvidia/canary-1b-v2",
    "Whisper:     https://github.com/openai/whisper#available-models-and-languages",
    "All models:  https://github.com/istupakov/onnx-asr#supported-model-names",
]
TAKES_LANGUAGE = ("whisper", "canary")
LANGUAGES = {"english": "en", "german": "de", "french": "fr", "spanish": "es", "italian": "it",
             "portuguese": "pt", "dutch": "nl", "polish": "pl", "russian": "ru", "ukrainian": "uk",
             "hindi": "hi", "chinese": "zh", "japanese": "ja", "korean": "ko", "arabic": "ar",
             "turkish": "tr", "swedish": "sv", "danish": "da", "finnish": "fi", "greek": "el",
             "czech": "cs", "romanian": "ro", "hungarian": "hu", "bengali": "bn", "urdu": "ur",
             "tamil": "ta", "telugu": "te", "marathi": "mr", "indonesian": "id", "vietnamese": "vi"}
KEY_SETTINGS = {"ctrl_r": "right_ctrl", "alt_r": "right_alt", "alt_gr": "right_alt", "alt_l": "left_alt",
                "shift_r": "right_shift"}
KEY_LABELS = {"right_ctrl": "right Ctrl", "right_alt": "right Alt", "left_alt": "left Alt",
              "right_shift": "right Shift"}


def plan(silent_model: str | None, cleanup: bool) -> list[str]:
    """Names of the [[repo]] entries in models.toml to fetch. The voice model is fetched by onnx-asr."""
    return ((["flare-large"] if silent_model == "flare-large" else []) +
            (["flare-llm-large", "qwen2.5-7b"] if silent_model == "flare-llm-large" else []) +
            (["cleanup"] if cleanup else []))

class Prompts:
    """The setup questions: an arrow-key menu in a Windows console, numbered answers otherwise (and in tests)."""

    def __init__(self, ask, out, arrows: bool) -> None:
        self.ask, self.out, self.arrows = ask, out, arrows

    def choose(self, title: str, options: list[tuple], default: int = 0) -> str:
        opts = [(o[0], o[1], o[2] if len(o) > 2 else "") for o in options]
        if self.arrows:
            from .console_ui import arrow_select
            return arrow_select(title, opts, default)
        self.out(f"\n{title}")
        for i, (_, label, hint) in enumerate(opts, 1):
            self.out(f"  {i}. {label}" + (f"  ({hint})" if hint else ""))
        answer = self.ask(f"Choose 1-{len(opts)} [{default + 1}]: ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(opts):
            return opts[int(answer) - 1][0]
        return opts[default][0] if not answer else answer

    def text(self, question: str) -> str:
        return self.ask(question).strip()

    def yes(self, question: str, default: bool = False) -> bool:
        answer = self.ask(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
        return default if not answer else answer in ("y", "yes")

    def key(self, title: str, current: str, exclude: str | None) -> str:
        allowed = {k: v for k, v in KEY_SETTINGS.items() if v != exclude}
        if self.arrows:
            from .console_ui import capture_key
            labels = ", ".join(sorted({KEY_LABELS[v] for v in allowed.values()}))
            got = capture_key(f"{title}: press {labels}", allowed)
            if got:
                self.out(f"  {KEY_LABELS[got]}")
                return got
        options = [(v, KEY_LABELS[v]) for v in dict.fromkeys(allowed.values())]
        return self.choose(title, options, next((i for i, (v, _) in enumerate(options) if v == current), 0))


def language_code(answer: str) -> str:
    """'German' or 'de' -> 'de'; empty -> '' (the model decides)."""
    a = answer.strip().lower()
    return LANGUAGES.get(a, a)


def download_voice_model(model: str, dest: Path) -> None:
    """onnx-asr fetches the voice model from its own repository into dest."""
    import onnx_asr
    onnx_asr.load_model(model, str(dest))


def run_setup(args, out=print, ask=input, arrows: bool | None = None) -> int:
    path = Path(args.config) if getattr(args, "config", None) else default_path()
    existing = path.exists()
    cfg = load_config(path) if existing else Config()
    cleanup = cfg.cleanup.enabled and not args.no_cleanup
    name, free = gpu_report()
    if name:
        out(f"GPU: {name}, {free:.1f} GB free")
        for model, gb in SILENT_GB.items():
            need = gb + (CLEANER_GB if cleanup else 0)
            out(f"  {model}: needs about {need:.0f} GB{' (with cleanup)' if cleanup else ''}: "
                f"{'fits' if free >= need else 'does not fit'}")
    else:
        out("No CUDA GPU found. Silent mode needs an NVIDIA GPU; voice mode runs on the CPU.")

    reconfigure = bool(getattr(args, "reconfigure", False))
    interactive = not args.yes and (not existing or reconfigure)
    if arrows is None:
        from .console_ui import interactive_console
        arrows = interactive_console() and ask is input
    q = Prompts(ask, out, arrows)
    if interactive:
        out("\nGhostwriter setup")
    modes = getattr(args, "modes", None)
    if modes is None:
        current = "both" if cfg.silent.enabled and cfg.voice.enabled else "silent" if cfg.silent.enabled else "voice"
        order = ["both", "silent", "voice"]
        modes = q.choose("Choose the modes", [
            ("both", "Silent and voice", "mouth or speak"), ("silent", "Silent only", "mouth words"),
            ("voice", "Voice only", "speak aloud")], order.index(current)) if interactive else current
    silent_on, voice_on = modes in ("both", "silent"), modes in ("both", "voice")

    silent = None
    if silent_on:
        if args.silent_model:
            silent = args.silent_model
        elif existing and not reconfigure:
            silent = cfg.silent.model
        else:
            fit = choose_silent_model(free, cleanup)
            if interactive:
                options = [("flare-llm-large", "FLARE-LLM Large",
                            "best accuracy · choose if you have a powerful PC (about 17 GB of GPU memory) · lang: en"),
                           ("flare-large", "FLARE Large",
                            "works on moderate PCs (about 2 GB of GPU memory) · lang: en")]
                default = 0 if fit == "flare-llm-large" else 1
                if existing and cfg.silent.model == "flare-large":
                    default = 1
                silent = q.choose("Choose the silent model", options, default)
            else:
                silent = fit
            out(f"Silent model: {silent}")

    voice_model, language = cfg.voice.model, cfg.voice.language
    if voice_on:
        voice_model = getattr(args, "voice_model", None)
        if voice_model is None and interactive:
            default = next((i for i, m in enumerate(VOICE_MODELS) if m[0] == cfg.voice.model), 0)
            voice_model = q.choose("Choose the voice model", VOICE_MODELS, default)
            if voice_model == "other" or any(k in voice_model for k in TAKES_LANGUAGE):
                out("Full language lists:")
                for line in LANGUAGE_LISTS:
                    out(f"  {line}")
            if voice_model == "other":
                voice_model = q.text("Model name: ") or DEFAULT_VOICE_MODEL
        voice_model = voice_model or cfg.voice.model
        language = getattr(args, "language", None)
        if language is None:
            if interactive and any(k in voice_model for k in TAKES_LANGUAGE):
                language = language_code(q.text("Language, as a code or a name (e.g. en or German; Enter for auto): "))
            else:
                language = cfg.voice.language if voice_model == cfg.voice.model else ""
        out(f"Voice model: {voice_model}" + (f", language {language}" if language else ""))

    silent_key, voice_key = cfg.hotkeys.silent, cfg.hotkeys.voice
    if interactive:
        out(f"\nKeys: hold {KEY_LABELS[silent_key]} for silent mode, {KEY_LABELS[voice_key]} for voice mode.")
        if q.yes("Change the keys?"):
            if silent_on:
                silent_key = q.key("Key to hold for silent mode", silent_key, None)
            if voice_on:
                voice_key = q.key("Key to hold for voice mode", voice_key, silent_key)
        if silent_key == voice_key:
            voice_key = next(k for k in KEY_LABELS if k != silent_key)

    if not existing:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = default_config_text(silent or "flare-large", cleanup, silent_on, voice_on, voice_model, language)
        text = text.replace('silent = "right_ctrl"', f'silent = "{silent_key}"', 1)
        text = text.replace('voice = "right_alt"', f'voice = "{voice_key}"', 1)
        path.write_text(text, encoding="utf-8")
        out(f"\nWrote settings to {path}")
    elif reconfigure:
        import dataclasses
        from .config import save_config
        new = dataclasses.replace(
            cfg,
            hotkeys=dataclasses.replace(cfg.hotkeys, silent=silent_key, voice=voice_key),
            silent=dataclasses.replace(cfg.silent, enabled=silent_on, model=silent or cfg.silent.model),
            voice=dataclasses.replace(cfg.voice, enabled=voice_on, model=voice_model, language=language),
            cleanup=dataclasses.replace(cfg.cleanup, enabled=cleanup))
        save_config(new, path)
        out(f"\nSaved settings to {path}. Restart Ghostwriter to use them.")

    manifest = load_manifest()
    models_dir = cfg.models_dir
    wanted = plan(silent, cleanup)
    repos = [r for r in manifest["repo"] if r["name"] in wanted]
    out(f"\nDownloads into {models_dir}:")
    total = 0.0
    for r in repos:
        gb = repo_size(r["repo"], r["include"])
        total += gb or 0
        out(f"  {r['repo']} ({r['label']}): {'?' if gb is None else f'{gb:.1f}'} GB, {r['licence']}")
    if silent_on:
        out(f"  MediaPipe face landmarker: 0.004 GB, {manifest['face']['licence']}")
    if voice_on:
        out(f"  {voice_model}: from its own repository (licence on its model card)")
    out(f"  about {total:.1f} GB" + (" plus the voice model" if voice_on else ""))
    if not args.yes and not Prompts(ask, out, False).yes("Download now?", default=True):
        out("Settings saved; nothing downloaded. Run `ghostwriter setup` to download.")
        return 1

    try:
        for r in repos:
            out(f"  {r['repo']} ({r['label']})")
            fetch_repo(r["repo"], r["include"], models_dir / r["dest"])
        if silent_on:
            with httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0)) as client:
                fetch_url(manifest["face"]["url"], models_dir / manifest["face"]["path"], client)
        if voice_on:
            from .config import speech_dir
            out(f"  {voice_model}")
            download_voice_model(voice_model, speech_dir(models_dir, voice_model))
    except Exception as e:
        out(f"Setup failed: {e}. Run setup again to resume.")
        return 4
    if "qwen2.5-7b" in wanted:
        dest = next(r["dest"] for r in manifest["repo"] if r["name"] == "qwen2.5-7b")
        link_base_model(models_dir, models_dir / dest)
    out("Setup complete. Run `ghostwriter app`.")
    return 0