from pathlib import Path

import pytest

from loopy_code.config import (
    ConfigError,
    Settings,
    default_config_path,
    load_settings,
    merge_env,
    read_config_file,
)

FULL_FILE = """
model = "file-model"
base_url = "https://file.example/v1"
api_key = "file-key"
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_default_path_is_a_toml_file_in_a_loopy_dir() -> None:
    path = default_config_path()
    assert path.name == "config.toml"
    assert "loopy" in path.parent.name


def test_missing_file_gives_empty_values(tmp_path: Path) -> None:
    assert read_config_file(tmp_path / "nope.toml") == {}


def test_reads_known_fields_and_ignores_others(tmp_path: Path) -> None:
    path = write(tmp_path, FULL_FILE + 'theme = "dark"\n')
    assert read_config_file(path) == {
        "model": "file-model",
        "base_url": "https://file.example/v1",
        "api_key": "file-key",
    }


def test_invalid_toml_raises_config_error(tmp_path: Path) -> None:
    path = write(tmp_path, "model = \n")
    with pytest.raises(ConfigError, match="cannot read"):
        read_config_file(path)


def test_non_string_value_raises_config_error(tmp_path: Path) -> None:
    path = write(tmp_path, "model = 3\n")
    with pytest.raises(ConfigError, match="must be a string"):
        read_config_file(path)


def test_env_overrides_file_values() -> None:
    merged = merge_env(
        {"model": "a", "api_key": "k"},
        {"LOOPY_MODEL": "b", "LOOPY_BASE_URL": "http://x", "LOOPY_API_KEY": ""},
    )
    assert merged == {"model": "b", "api_key": "k", "base_url": "http://x"}


def test_load_settings_from_file(tmp_path: Path) -> None:
    settings = load_settings(write(tmp_path, FULL_FILE), {})
    assert settings == Settings("file-model", "https://file.example/v1", "file-key")


def test_load_settings_from_env_only(tmp_path: Path) -> None:
    env = {
        "LOOPY_MODEL": "m",
        "LOOPY_BASE_URL": "http://localhost:8000/v1",
        "LOOPY_API_KEY": "k",
    }
    settings = load_settings(tmp_path / "missing.toml", env)
    assert settings == Settings("m", "http://localhost:8000/v1", "k")


def test_load_settings_returns_none_when_incomplete(tmp_path: Path) -> None:
    path = write(tmp_path, 'model = "m"\n')
    assert load_settings(path, {}) is None


def test_repr_hides_the_api_key() -> None:
    settings = Settings("m", "http://x", "secret-key")
    assert "secret-key" not in repr(settings)
