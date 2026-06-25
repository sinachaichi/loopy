from pathlib import Path

import pytest

from loopy_code.config import (
    DEFAULT_BASE_URL,
    ConfigError,
    Prompter,
    Settings,
    ask_settings,
    current_values,
    default_config_path,
    load_settings,
    merge_env,
    read_config_file,
    terminal_prompter,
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


def scripted_prompter(answers: list[str], secrets: list[str]) -> Prompter:
    questions: list[str] = []

    def ask(question: str) -> str:
        questions.append(question)
        return answers.pop(0)

    def ask_secret(question: str) -> str:
        questions.append(question)
        return secrets.pop(0)

    return Prompter(ask=ask, ask_secret=ask_secret)


def test_ask_settings_uses_answers() -> None:
    prompter = scripted_prompter(["gpt-x", "http://localhost:1234/v1"], ["key-1"])
    settings = ask_settings(prompter, {})
    assert settings == Settings("gpt-x", "http://localhost:1234/v1", "key-1")


def test_ask_settings_falls_back_to_defaults() -> None:
    prompter = scripted_prompter(["", ""], [""])
    current = {"model": "old-model", "api_key": "old-key"}
    settings = ask_settings(prompter, current)
    assert settings == Settings("old-model", DEFAULT_BASE_URL, "old-key")


def test_current_values_merges_file_and_env(tmp_path: Path) -> None:
    path = write(tmp_path, 'model = "m"\n')
    assert current_values(path, {"LOOPY_API_KEY": "k"}) == {
        "model": "m",
        "api_key": "k",
    }


def test_terminal_prompter_hides_the_key() -> None:
    prompter = terminal_prompter()
    assert prompter.ask is input
    assert prompter.ask_secret.__module__ == "getpass"
