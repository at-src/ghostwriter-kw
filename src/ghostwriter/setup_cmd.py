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
    ("nemo-parakeet-tdt-0.6b-v2", "Parakeet TDT 0.6B v2: English, fast and accurate (default)"),
    ("nemo-parakeet-tdt-0.6b-v3", "Parakeet TDT 0.6B v3: 25 European languages, detected automatically"),
    ("nemo-canary-1b-v2", "Canary 1B v2: 25 European languages; set the language"),
    ("onnx-community/whisper-large-v3-turbo", "Whisper large-v3 turbo: about 100 languages; set the language"),
    ("whisper-base", "Whisper base: small and fast, about 100 languages"),
]


def plan(silent_model: str | None, cleanup: bool) -> list[str]:
    """Names of the [[repo]] entries in models.toml to fetch. The voice model is fetched by onnx-asr."""
    return ((["flare-large"] if silent_model == "flare-large" else []) +
            (["flare-llm-large", "qwen2.5-7b"] if silent_model == "flare-llm-large" else []) +
            (["cleanup"] if cleanup else []))

def _choose(ask, out, title: str, options: list[tuple[str, str]], default: int = 0) -> str:
    out(f"\n{title}")
    for i, (_, label) in enumerate(options, 1):
        out(f"  {i}. {label}")
    answer = ask(f"Choose 1-{len(options)} [{default + 1}]: ").strip()
    if answer.isdigit() and 1 <= int(answer) <= len(options):
        return options[int(answer) - 1][0]
    return options[default][0] if not answer else answer


def download_voice_model(model: str, dest: Path) -> None:
    """onnx-asr fetches the voice model from its own repository into dest."""
    import onnx_asr
    onnx_asr.load_model(model, str(dest))


def run_setup(args, out=print, ask=input) -> int:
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
    if interactive:
        out("\nGhostwriter setup. Press Enter to keep the suggested choice.")
    modes = getattr(args, "modes", None)
    if modes is None:
        modes = (_choose(ask, out, "Which modes do you want?", [
            ("both", "Silent and voice (mouth or speak)"), ("silent", "Silent only (mouth words)"),
            ("voice", "Voice only (speak aloud)")]) if interactive else
                 "both" if cfg.silent.enabled and cfg.voice.enabled else "silent" if cfg.silent.enabled else "voice")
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
                options = [("flare-llm-large", "FLARE-LLM Large: best accuracy, needs a large GPU"),
                           ("flare-large", "FLARE Large: lighter, about 2 GB of GPU memory")]
                silent = _choose(ask, out, f"Silent model (recommended for this GPU: {fit})", options,
                                 default=0 if fit == "flare-llm-large" else 1)
            else:
                silent = fit
            out(f"Silent model: {silent}")

    voice_model, language = cfg.voice.model, cfg.voice.language
    if voice_on:
        default_voice = next((i for i, (m, _) in enumerate(VOICE_MODELS) if m == cfg.voice.model), 0)
        voice_model = getattr(args, "voice_model", None) or (
            _choose(ask, out, "Voice model (any onnx-asr model name also works)", VOICE_MODELS, default_voice)
            if interactive else cfg.voice.model)
        language = getattr(args, "language", None)
        if language is None:
            language = (ask("Language code for Whisper or Canary, e.g. en or de (Enter to skip): ").strip()
                        if interactive and voice_model != DEFAULT_VOICE_MODEL else cfg.voice.language)
        out(f"Voice model: {voice_model}" + (f", language {language}" if language else ""))

    keys = [("right_ctrl", "Right Ctrl"), ("right_alt", "Right Alt (AltGr)"), ("left_alt", "Left Alt"),
            ("right_shift", "Right Shift (do not hold for 8 s: Windows turns on Filter Keys)")]
    silent_key, voice_key = cfg.hotkeys.silent, cfg.hotkeys.voice
    if interactive:
        index = {k: i for i, (k, _) in enumerate(keys)}
        if silent_on:
            silent_key = _choose(ask, out, "Key to hold for silent mode", keys, index[silent_key])
        if voice_on:
            choices = [k for k in keys if k[0] != silent_key]
            voice_key = _choose(ask, out, "Key to hold for voice mode", choices,
                                next((i for i, (k, _) in enumerate(choices) if k == voice_key), 0))
        if silent_key == voice_key:
            voice_key = next(k for k, _ in keys if k != silent_key)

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
        out(f"  {voice_model}: through onnx-asr from its own repository (licence on its model card)")
    out(f"  about {total:.1f} GB" + (" plus the voice model" if voice_on else ""))
    if not args.yes and ask("Download now? [y/N] ").strip().lower() not in ("y", "yes"):
        out("Nothing downloaded.")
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
    out("Setup complete. Run `ghostwriter app`.")
    return 0