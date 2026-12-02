import dataclasses

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ghostwriter.config import (HOTKEYS, SILENT_MODELS, Config, ConfigError, from_dict, load_config,
                                save_config, to_dict)


def configs():
    keys = st.permutations(HOTKEYS).map(lambda p: p[:2])
    return st.builds(
        lambda k, model, maxs, clean, ratio, port, save: from_dict({
            "hotkeys": {"silent": k[0], "voice": k[1]},
            "silent": {"model": model, "max_seconds": maxs},
            "cleanup": {"enabled": clean, "max_edit_ratio": ratio},
            "engine": {"port": port},
            "privacy": {"save_clips": save},
        }),
        keys, st.sampled_from(SILENT_MODELS), st.integers(1, 60),
        st.booleans(), st.floats(0, 1, allow_nan=False), st.integers(1, 65535), st.booleans())


# ghostwriter Property 8: Config round trip and rejection
@given(cfg=configs(), section=st.sampled_from([f.name for f in dataclasses.fields(Config)]),
       key=st.text("abcdefghijklmnopqrstuvwxyz_", min_size=3, max_size=12))
def test_config_round_trip_and_unknown_key(tmp_path_factory, cfg, section, key):
    """Validates Requirements 11.4 and 11.5."""
    path = tmp_path_factory.mktemp("cfg") / "config.toml"
    save_config(cfg, path)
    assert load_config(path) == cfg
    data = to_dict(cfg)
    if key in data[section]:
        return
    data[section][key] = 1
    with pytest.raises(ConfigError) as e:
        from_dict(data)
    assert e.value.key == f"{section}.{key}"
