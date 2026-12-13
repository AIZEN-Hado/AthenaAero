from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from athena.config import ConfigError, load_config


def test_config_freezes_toml_arrays() -> None:
    config = load_config()
    assert config.tracker.confirm == (2, 3)
    assert config.radar.sigma == (0.3, 0.02, 0.04, 0.2)
    with pytest.raises(FrozenInstanceError):
        config.tracker.q = 2.0


def test_config_rejects_invalid_confirmation_window(tmp_path: Path) -> None:
    path = tmp_path / "athena.toml"
    path.write_text(
        Path("athena.toml").read_text().replace("confirm = [2, 3]", "confirm = [3, 2]")
    )
    with pytest.raises(ConfigError, match=r"athena\.toml: tracker\.confirm"):
        load_config(path)
