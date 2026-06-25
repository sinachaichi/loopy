"""Load loopy settings from the config file and environment variables."""

from __future__ import annotations

import getpass
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import platformdirs

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

APP_NAME = "loopy"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
FIELDS = ("model", "base_url", "api_key")
ENV_VARS = {
    "model": "LOOPY_MODEL",
    "base_url": "LOOPY_BASE_URL",
    "api_key": "LOOPY_API_KEY",
}


class ConfigError(Exception):
    """The config file exists but cannot be used."""


@dataclass(frozen=True)
class Settings:
    model: str
    base_url: str
    api_key: str

    def __repr__(self) -> str:
        # Keep the key out of tracebacks and debug output.
        return f"Settings(model={self.model!r}, base_url={self.base_url!r})"


@dataclass(frozen=True)
class Prompter:
    """How to ask the user for values. Swapped out in tests."""

    ask: Callable[[str], str]
    ask_secret: Callable[[str], str]


def terminal_prompter() -> Prompter:
    return Prompter(ask=input, ask_secret=getpass.getpass)


def default_config_path() -> Path:
    return Path(platformdirs.user_config_dir(APP_NAME)) / "config.toml"


def read_config_file(path: Path) -> dict[str, str]:
    """Return the known string fields from the file, or {} if it is missing."""
    if not path.exists():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    values: dict[str, str] = {}
    for name in FIELDS:
        value = data.get(name)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ConfigError(f"{name} in {path} must be a string")
        values[name] = value
    return values


def merge_env(values: Mapping[str, str], env: Mapping[str, str]) -> dict[str, str]:
    """Environment variables win over values from the file."""
    merged = dict(values)
    for name, var in ENV_VARS.items():
        if env.get(var):
            merged[name] = env[var]
    return merged


def load_settings(path: Path, env: Mapping[str, str]) -> Settings | None:
    """Return complete settings, or None if any field is still missing."""
    values = merge_env(read_config_file(path), env)
    if not all(values.get(name) for name in FIELDS):
        return None
    return Settings(
        model=values["model"],
        base_url=values["base_url"],
        api_key=values["api_key"],
    )


def current_values(path: Path, env: Mapping[str, str]) -> dict[str, str]:
    return merge_env(read_config_file(path), env)


def ask_settings(prompter: Prompter, current: Mapping[str, str]) -> Settings:
    """Ask for every field, offering the current values as defaults."""
    model = _ask(prompter, "Model", current.get("model", ""))
    base_url = _ask(prompter, "Base URL", current.get("base_url") or DEFAULT_BASE_URL)
    old_key = current.get("api_key", "")
    hint = " (empty keeps the current key)" if old_key else ""
    api_key = prompter.ask_secret(f"API key{hint}: ").strip() or old_key
    return Settings(model=model, base_url=base_url, api_key=api_key)


def _ask(prompter: Prompter, label: str, default: str) -> str:
    suffix = f" [{default}]" if default else ""
    return prompter.ask(f"{label}{suffix}: ").strip() or default
