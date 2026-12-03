import http.server
import threading

import httpx
import pytest

from ghostwriter import setup_cmd
from ghostwriter.config import load_config
from ghostwriter.setup_cmd import choose_silent_model, fetch_url, load_manifest, plan

DATA = bytes(range(256)) * 400


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(DATA)))
        self.end_headers()
        self.wfile.write(DATA)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/file"
    httpd.shutdown()


def test_fetch_url_writes_the_file_once(server, tmp_path):
    """Validates Requirement 10.3."""
    dest = tmp_path / "m" / "face_landmarker.task"
    with httpx.Client() as c:
        fetch_url(server, dest, c)
        assert dest.read_bytes() == DATA
        dest.write_bytes(b"kept")
        fetch_url(server, dest, c)          # an existing file is not fetched again
    assert dest.read_bytes() == b"kept" and not list(dest.parent.glob("*.part"))


@pytest.mark.parametrize("free, cleanup, expected", [
    (31.0, True, "flare-llm-large"), (20.0, True, "flare-large"), (20.0, False, "flare-llm-large"),
    (15.0, False, "flare-large"), (0.0, True, "flare-large"),
])
def test_default_silent_model(free, cleanup, expected):
    """Validates Requirement 10.7."""
    assert choose_silent_model(free, cleanup) == expected


def test_manifest_and_plan():
    """Validates Requirements 10.3 and 10.8: sources are listed, and only the chosen modes are fetched."""
    m = load_manifest()
    names = {r["name"]: r for r in m["repo"]}
    assert names["flare-large"]["repo"] == names["flare-llm-large"]["repo"] == "krane5555/ghostwriter-flare"
    assert all("revision" not in r and "sha256" not in r for r in m["repo"])
    assert plan("flare-large", False) == ["flare-large"]
    assert plan("flare-llm-large", True) == ["flare-llm-large", "qwen2.5-7b", "cleanup"]
    assert plan(None, False) == []


def fake_downloads(monkeypatch, fetched):
    monkeypatch.setattr(setup_cmd, "repo_size", lambda repo, include: 1.0)
    monkeypatch.setattr(setup_cmd, "fetch_repo", lambda repo, include, d: fetched.append(("repo", include[0])))
    monkeypatch.setattr(setup_cmd, "fetch_url", lambda url, d, c: fetched.append(("url", d.name)))
    monkeypatch.setattr(setup_cmd, "download_voice_model", lambda m, d: fetched.append(("voice", m)))


def test_setup_writes_config_with_the_chosen_model(tmp_path, monkeypatch):
    """Validates Requirements 10.1, 10.2, 10.6 and 10.7."""
    monkeypatch.setattr(setup_cmd, "gpu_report", lambda: ("Test GPU", 12.0))
    fetched = []
    fake_downloads(monkeypatch, fetched)
    cfg = tmp_path / "config.toml"
    args = type("A", (), {"config": cfg, "silent_model": None, "no_cleanup": False, "yes": True})()
    lines = []
    assert setup_cmd.run_setup(args, out=lines.append) == 0
    assert 'model = "flare-large"' in cfg.read_text()
    assert any("does not fit" in line for line in lines)
    assert ("repo", "flare-large/*") in fetched and ("voice", "nemo-parakeet-tdt-0.6b-v2") in fetched
    args.yes = False
    assert setup_cmd.run_setup(args, out=lines.append, ask=lambda q: "n") == 1


def test_start_screen_and_reconfigure(tmp_path, monkeypatch):
    """Validates Requirements 10.8 and 10.10: modes, models, language and keys are asked and saved."""
    monkeypatch.setattr(setup_cmd, "gpu_report", lambda: (None, 0.0))
    fetched = []
    fake_downloads(monkeypatch, fetched)
    answers = iter(["3", "3", "German", "y", "2", "y"])   # voice only, Canary, German, change keys, left Alt, download
    cfg = tmp_path / "config.toml"
    args = type("A", (), {"config": cfg, "silent_model": None, "no_cleanup": True, "yes": False})()
    assert setup_cmd.run_setup(args, out=lambda s: None, ask=lambda q: next(answers)) == 0
    c = load_config(cfg)
    assert (c.silent.enabled, c.voice.enabled, c.voice.model, c.voice.language) == (False, True, "nemo-canary-1b-v2", "de")
    assert c.hotkeys.voice == "left_alt"
    assert fetched == [("voice", "nemo-canary-1b-v2")]          # voice only: no lip-reading downloads
    answers = iter(["1", "2", "", "", "y", "", "3", ""])  # both, FLARE Large, keep Canary, auto, change keys, keep, right Shift, Enter
    args2 = type("A", (), {"config": cfg, "silent_model": None, "no_cleanup": True, "yes": False, "reconfigure": True})()
    assert setup_cmd.run_setup(args2, out=lambda s: None, ask=lambda q: next(answers)) == 0
    c = load_config(cfg)
    assert (c.silent.enabled, c.silent.model, c.voice.model, c.hotkeys.silent, c.hotkeys.voice) == (
        True, "flare-large", "nemo-canary-1b-v2", "right_ctrl", "right_shift")
