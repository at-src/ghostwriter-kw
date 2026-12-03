import hashlib
import http.server
import threading

import httpx
import pytest

from ghostwriter import setup_cmd
from ghostwriter.setup_cmd import Download, SetupError, choose_silent_model, fetch, load_manifest, plan

DATA = bytes(range(256)) * 400


class Handler(http.server.BaseHTTPRequestHandler):
    cut_after = None

    def do_GET(self):
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
        body = DATA[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if Handler.cut_after and not rng:
            self.wfile.write(body[:Handler.cut_after])
            return
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/file"
    httpd.shutdown()
    Handler.cut_after = None


def item(url, tmp_path, sha=None):
    return Download("file", url, tmp_path / "m" / "file.bin", len(DATA), sha or hashlib.sha256(DATA).hexdigest(), "MIT")


def test_download_and_checksum(server, tmp_path):
    """Validates Requirement 10.3."""
    with httpx.Client() as c:
        fetch(item(server, tmp_path), c)
    assert (tmp_path / "m" / "file.bin").read_bytes() == DATA


def test_mismatch_deletes_the_file(server, tmp_path):
    """Validates Requirement 10.4."""
    with httpx.Client() as c, pytest.raises(SetupError, match="checksum"):
        fetch(item(server, tmp_path, sha="0" * 64), c)
    assert not list((tmp_path / "m").iterdir())


def test_resume_after_a_cut(server, tmp_path):
    """Validates Requirement 10.5."""
    Handler.cut_after = 5000
    it = item(server, tmp_path)
    with httpx.Client() as c:
        with pytest.raises((SetupError, httpx.HTTPError)):
            fetch(it, c)
        part = it.dest.with_name("file.bin.part")
        part.write_bytes(DATA[:5000])          # what the cut left behind
        Handler.cut_after = None
        fetch(it, c)
    assert it.dest.read_bytes() == DATA and not part.exists()


@pytest.mark.parametrize("free, cleanup, expected", [
    (31.0, True, "flare-llm-large"), (20.0, True, "flare-large"), (20.0, False, "flare-llm-large"),
    (15.0, False, "flare-large"), (0.0, True, "flare-large"),
])
def test_default_silent_model(free, cleanup, expected):
    """Validates Requirement 10.7."""
    assert choose_silent_model(free, cleanup) == expected


def test_manifest_lists_fixed_sources():
    """Validates Requirement 10.3: every download comes from the committed list."""
    m = load_manifest()
    assert m["flare"]["repo"] == "krane5555/ghostwriter-flare"
    assert all(len(f["sha256"]) == 64 for f in m["flare"]["file"])
    assert {r["name"] for r in m["repo"]} == {"qwen2.5-7b", "cleanup", "parakeet"}
    assert plan("flare-large", False) == (["flare-large"], ["parakeet"])
    assert plan("flare-llm-large", True)[1] == ["parakeet", "qwen2.5-7b", "cleanup"]


def test_setup_writes_config_with_the_chosen_model(tmp_path, monkeypatch):
    """Validates Requirements 10.1, 10.2, 10.6 and 10.7 without downloading."""
    monkeypatch.setattr(setup_cmd, "gpu_report", lambda: ("Test GPU", 12.0))
    monkeypatch.setattr(setup_cmd, "repo_downloads", lambda r, d: [])
    monkeypatch.setattr(setup_cmd, "fetch", lambda item, client: None)
    cfg = tmp_path / "config.toml"
    args = type("A", (), {"config": cfg, "silent_model": None, "no_cleanup": False, "yes": True})()
    lines = []
    assert setup_cmd.run_setup(args, out=lines.append) == 0
    assert 'model = "flare-large"' in cfg.read_text()
    assert any("does not fit" in line for line in lines)
    args.yes = False
    assert setup_cmd.run_setup(args, out=lines.append, ask=lambda q: "n") == 1


def test_modes_and_voice_models_in_the_plan():
    """Validates Requirements 10.8 and 4.5."""
    assert plan(None, False, "nemo-parakeet-tdt-0.6b-v2") == ([], ["parakeet"])
    assert plan("flare-large", False, None) == (["flare-large"], [])
    assert plan(None, False, "nemo-canary-1b-v2") == ([], [])        # fetched by onnx-asr instead


def test_start_screen_choices(tmp_path, monkeypatch):
    """Validates Requirement 10.8: the user picks the modes, the voice model and the language."""
    monkeypatch.setattr(setup_cmd, "gpu_report", lambda: (None, 0.0))
    monkeypatch.setattr(setup_cmd, "repo_downloads", lambda r, d: [])
    monkeypatch.setattr(setup_cmd, "fetch", lambda item, client: None)
    fetched = []
    monkeypatch.setattr(setup_cmd, "download_voice_model", lambda m, d: fetched.append((m, d.name)))
    answers = iter(["3", "3", "de", "2", "y"])     # voice only, Canary, German, left Alt, download
    cfg = tmp_path / "config.toml"
    args = type("A", (), {"config": cfg, "silent_model": None, "no_cleanup": True, "yes": False})()
    assert setup_cmd.run_setup(args, out=lambda s: None, ask=lambda q: next(answers)) == 0
    from ghostwriter.config import load_config
    c = load_config(cfg)
    assert (c.silent.enabled, c.voice.enabled, c.voice.model, c.voice.language) == (False, True, "nemo-canary-1b-v2", "de")
    assert fetched == [("nemo-canary-1b-v2", "nemo-canary-1b-v2")]
    assert c.hotkeys.voice == "left_alt"
    # Reconfigure later: same questions, answers saved over the existing file.
    answers = iter(["1", "2", "", "", "", "3", "y"])  # both, FLARE Large, keep Canary, no language, keep silent key, right Shift
    args2 = type("A", (), {"config": cfg, "silent_model": None, "no_cleanup": True, "yes": False, "reconfigure": True})()
    assert setup_cmd.run_setup(args2, out=lambda s: None, ask=lambda q: next(answers)) == 0
    c = load_config(cfg)
    assert (c.silent.enabled, c.silent.model, c.voice.model, c.hotkeys.silent, c.hotkeys.voice) == (
        True, "flare-large", "nemo-canary-1b-v2", "right_ctrl", "right_shift")