import stat
import sys
from pathlib import Path

import pytest

from loopy_code.config import (
    ANTHROPIC_BASE_URL,
    DEFAULT_BASE_URL,
    ConfigError,
    Prompter,
    Settings,
    ask_settings,
    current_values,
    default_config_path,
    ensure_settings,
    load_settings,
    merge_env,
    read_config_file,
    reconfigure,
    save_settings,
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
    prompter = scripted_prompter(["", "gpt-x", "http://localhost:1234/v1"], ["key-1"])
    settings = ask_settings(prompter, {})
    assert settings == Settings("gpt-x", "http://localhost:1234/v1", "key-1")


def test_ask_settings_falls_back_to_defaults() -> None:
    prompter = scripted_prompter(["", "", ""], [""])
    current = {"model": "old-model", "api_key": "old-key"}
    settings = ask_settings(prompter, current)
    assert settings == Settings("old-model", DEFAULT_BASE_URL, "old-key")


def test_empty_answers_without_default_are_asked_again() -> None:
    # Local servers often accept any key, but an empty one breaks the header.
    prompter = scripted_prompter(["", "  ", "m", ""], ["", "k"])
    settings = ask_settings(prompter, {})
    assert settings == Settings("m", DEFAULT_BASE_URL, "k")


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


def test_save_then_load_round_trips_odd_characters(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "config.toml"
    settings = Settings('model "q"', "http://x\\y", "key\twith\x7fcontrol")
    save_settings(path, settings)
    assert load_settings(path, {}) == settings


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes only")
def test_saved_file_is_private(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o644)
    save_settings(path, Settings("m", "http://x", "k"))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_ensure_settings_skips_prompt_when_complete(tmp_path: Path) -> None:
    path = write(tmp_path, FULL_FILE)
    prompter = scripted_prompter([], [])
    assert ensure_settings(path, {}, prompter).model == "file-model"


def test_ensure_settings_asks_and_saves_on_first_run(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    prompter = scripted_prompter(["", "m", ""], ["k"])
    settings = ensure_settings(path, {}, prompter)
    assert settings == Settings("m", DEFAULT_BASE_URL, "k")
    assert load_settings(path, {}) == settings


def test_reconfigure_keeps_the_old_key_when_left_empty(tmp_path: Path) -> None:
    path = write(tmp_path, FULL_FILE)
    prompter = scripted_prompter(["", "new-model", ""], [""])
    settings = reconfigure(path, {}, prompter)
    assert settings == Settings("new-model", "https://file.example/v1", "file-key")


def test_provider_defaults_to_openai(tmp_path: Path) -> None:
    settings = load_settings(write(tmp_path, FULL_FILE), {})
    assert settings is not None
    assert settings.provider == "openai"


def test_provider_from_env_and_anthropic_needs_no_base_url(tmp_path: Path) -> None:
    env = {"LOOPY_PROVIDER": "anthropic", "LOOPY_MODEL": "claude", "LOOPY_API_KEY": "k"}
    settings = load_settings(tmp_path / "missing.toml", env)
    assert settings == Settings("claude", ANTHROPIC_BASE_URL, "k", provider="anthropic")


def test_openai_still_needs_a_base_url(tmp_path: Path) -> None:
    env = {"LOOPY_MODEL": "m", "LOOPY_API_KEY": "k"}
    assert load_settings(tmp_path / "missing.toml", env) is None


def test_unknown_provider_is_a_config_error(tmp_path: Path) -> None:
    path = write(tmp_path, FULL_FILE + 'provider = "gemini"\n')
    with pytest.raises(ConfigError, match="openai or anthropic"):
        load_settings(path, {})


def test_setup_for_anthropic_offers_its_url() -> None:
    prompter = scripted_prompter(["nope", "Anthropic", "claude", ""], ["k"])
    settings = ask_settings(prompter, {})
    assert settings == Settings("claude", ANTHROPIC_BASE_URL, "k", provider="anthropic")


def test_switching_provider_drops_the_old_url_default() -> None:
    prompter = scripted_prompter(["anthropic", "", ""], [""])
    current = {"model": "m", "base_url": "http://localhost:1/v1", "api_key": "k"}
    settings = ask_settings(prompter, current)
    assert settings.base_url == ANTHROPIC_BASE_URL


def test_provider_is_saved(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    settings = Settings("claude", ANTHROPIC_BASE_URL, "k", provider="anthropic")
    save_settings(path, settings)
    assert 'provider = "anthropic"' in path.read_text()
    assert load_settings(path, {}) == settings
