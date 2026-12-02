"""`ghostwriter setup`: report the GPU, download the chosen models with checks, write the settings file."""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Callable

import httpx

from .config import Config, default_config_text, default_path, load_config

CLEANER_GB = 8.0
SILENT_GB = {"flare-llm-large": 17.0, "flare-large": 2.0}


class SetupError(RuntimeError):
    pass


@dataclass
class Download:
    label: str
    url: str
    dest: Path
    size: int
    sha256: str
    licence: str


def load_manifest() -> dict:
    return tomllib.loads(resources.files("ghostwriter").joinpath("models.toml").read_text(encoding="utf-8"))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def fetch(item: Download, client: httpx.Client, progress: Callable[[int], None] | None = None) -> None:
    """Download to a .part file with HTTP range resume, check size and SHA-256, then move into place."""
    if item.dest.exists() and item.dest.stat().st_size == item.size and sha256_of(item.dest) == item.sha256:
        return
    item.dest.parent.mkdir(parents=True, exist_ok=True)
    part = item.dest.with_name(item.dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > item.size:
        part.unlink()
        have = 0
    if have < item.size:
        headers = {"Range": f"bytes={have}-"} if have else {}
        with client.stream("GET", item.url, headers=headers, follow_redirects=True) as r:
            if r.status_code == 200 and have:      # the server ignored the range: start again
                have = 0
                mode = "wb"
            elif r.status_code in (200, 206):
                mode = "ab" if have else "wb"
            else:
                raise SetupError(f"{item.label}: download failed with HTTP {r.status_code}")
            with open(part, mode) as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    if progress:
                        progress(len(chunk))
    size = part.stat().st_size
    digest = sha256_of(part)
    if size != item.size or digest != item.sha256:
        part.unlink()
        raise SetupError(f"{item.label}: checksum mismatch (got {size} bytes, sha256 {digest[:12]}…); "
                         "the file was deleted, run setup again")
    part.replace(item.dest)


def flare_downloads(manifest: dict, models_dir: Path, packages: list[str]) -> list[Download]:
    f = manifest["flare"]
    base = f"https://huggingface.co/{f['repo']}/resolve/{f['revision']}/"
    return [Download(e["path"], base + e["path"], models_dir / e["path"], e["size"], e["sha256"], f["licence"])
            for e in f["file"] if e["path"].split("/")[0] in packages]


def face_download(manifest: dict, models_dir: Path) -> Download:
    f = manifest["face"]
    return Download(f["path"], f["url"], models_dir / f["path"], f["size"], f["sha256"], f["licence"])


def repo_downloads(repo: dict, models_dir: Path) -> list[Download]:
    """Files of an official repository at the pinned revision, with Hugging Face's published SHA-256."""
    import fnmatch

    from huggingface_hub import HfApi

    out = []
    for entry in HfApi().list_repo_tree(repo["repo"], revision=repo["revision"], recursive=True, expand=True):
        path = getattr(entry, "path", "")
        if not any(fnmatch.fnmatch(path, pat) for pat in repo["include"]) or not hasattr(entry, "size"):
            continue
        lfs = getattr(entry, "lfs", None)
        sha = lfs.sha256 if lfs else None
        if sha is None:   # small files are stored in git; Hugging Face publishes their size and blob id only
            sha = ""
        url = f"https://huggingface.co/{repo['repo']}/resolve/{repo['revision']}/{path}"
        out.append(Download(f"{repo['name']}/{path}", url, models_dir / repo["dest"] / path, entry.size, sha,
                            repo["licence"]))
    return out


def fetch_small(item: Download, client: httpx.Client) -> None:
    """Small git-stored files have no published SHA-256; their size is checked instead."""
    item.dest.parent.mkdir(parents=True, exist_ok=True)
    r = client.get(item.url, follow_redirects=True)
    if r.status_code != 200 or len(r.content) != item.size:
        raise SetupError(f"{item.label}: download failed or has the wrong size")
    item.dest.write_bytes(r.content)


def link_base_model(models_dir: Path, base_dir: Path) -> None:
    mpath = models_dir / "flare-llm-large" / "manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["base_model_path"] = str(base_dir)
    mpath.write_text(json.dumps(m, indent=2), encoding="utf-8")


def plan(silent_model: str, cleanup: bool) -> tuple[list[str], list[str]]:
    """(FLARE packages, official repositories) to download."""
    repos = ["parakeet"] + (["qwen2.5-7b"] if silent_model == "flare-llm-large" else []) + (["cleanup"] if cleanup else [])
    return [silent_model], repos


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
    if args.silent_model:
        silent = args.silent_model
    elif existing:
        silent = cfg.silent.model
    else:
        silent = choose_silent_model(free, cleanup)
        out(f"Silent model: {silent} ({'fits this GPU' if silent == 'flare-llm-large' else 'the larger model does not fit this GPU'})")

    manifest = load_manifest()
    models_dir = cfg.models_dir
    packages, repos = plan(silent, cleanup)
    items = flare_downloads(manifest, models_dir, packages) + [face_download(manifest, models_dir)]
    repo_items = {r["name"]: repo_downloads(r, models_dir) for r in manifest["repo"] if r["name"] in repos}
    total = sum(i.size for i in items) + sum(i.size for group in repo_items.values() for i in group)
    out(f"\nDownloads into {models_dir}:")
    out(f"  {silent} (Ghostwriter model repository): {sum(i.size for i in items) / 1e9:.1f} GB, "
        f"{manifest['flare']['licence']}")
    for r in manifest["repo"]:
        if r["name"] in repo_items:
            out(f"  {r['repo']}: {sum(i.size for i in repo_items[r['name']]) / 1e9:.1f} GB, {r['licence']}")
    out(f"  total {total / 1e9:.1f} GB")
    if not args.yes and ask("Download now? [y/N] ").strip().lower() not in ("y", "yes"):
        out("Nothing downloaded.")
        return 1

    with httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0)) as client:
        try:
            for item in items:
                out(f"  {item.label}")
                fetch(item, client)
            for name_, group in repo_items.items():
                for item in group:
                    out(f"  {item.label}")
                    if item.sha256:
                        fetch(item, client)
                    else:
                        fetch_small(item, client)
        except (SetupError, httpx.HTTPError) as e:
            out(f"Setup failed: {e}")
            return 4
    if "qwen2.5-7b" in repo_items:
        dest = next(r["dest"] for r in manifest["repo"] if r["name"] == "qwen2.5-7b")
        link_base_model(models_dir, models_dir / dest)
    if not existing:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(default_config_text(silent, cleanup), encoding="utf-8")
        out(f"\nWrote settings to {path}")
    out("Setup complete. Run `ghostwriter app`.")
    return 0

