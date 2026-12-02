import tomllib

import pytest

from ghostwriter.cli import USAGE, main
from ghostwriter.config import Config, ConfigError, default_config_text, from_dict, load_config


@pytest.mark.parametrize("data, key", [
    ({"engine": {"host": "localhost"}}, "engine.host"),
    ({"engine": {"host": "0.0.0.0"}}, "engine.host"),
    ({"hotkeys": {"silent": "f9"}}, "hotkeys.silent"),
    ({"hotkeys": {"voice": "right_ctrl"}}, "hotkeys.voice"),
    ({"silent": {"model": "big"}}, "silent.model"),
    ({"cleanup": {"enabled": "yes"}}, "cleanup.enabled"),
    ({"engine": {"port": 70000}}, "engine.port"),
    ({"nonsense": {}}, "nonsense"),
])
def test_invalid_values_name_the_key(data, key):
    """Validates Requirements 11.5 and 9.1."""
    with pytest.raises(ConfigError) as e:
        from_dict(data)
    assert e.value.key == key


def test_default_text_loads_as_defaults(tmp_path):
    """Validates Requirement 11.4."""
    p = tmp_path / "config.toml"
    p.write_text(default_config_text(), encoding="utf-8")
    assert load_config(p) == Config()
    small = from_dict(tomllib.loads(default_config_text("flare-large", cleanup=False)))
    assert small.silent.model == "flare-large" and small.cleanup.enabled is False


def test_missing_file_gives_defaults(tmp_path):
    assert load_config(tmp_path / "none.toml") == Config()


def test_cli_rejects_invalid_config(tmp_path, capsys):
    """Validates Requirement 11.5."""
    p = tmp_path / "config.toml"
    p.write_text('[engine]\nhost = "0.0.0.0"\n', encoding="utf-8")
    assert main(["--config", str(p), "engine"]) == USAGE
    assert "engine.host" in capsys.readouterr().err
