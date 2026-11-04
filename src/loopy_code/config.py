"""Load loopy settings from the config file and environment variables."""

from __future__ import annotations

import getpass
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import platformdirs

from loopy_code.errors import LoopyError

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

APP_NAME = "loopy"
PROVIDERS = ("openai", "anthropic")
DEFAULT_BASE_URL = "https://api.openai.com/v1"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
FIELDS = ("provider", "model", "base_url", "api_key")
ENV_VARS = {
    "provider": "LOOPY_PROVIDER",
    "model": "LOOPY_MODEL",
    "base_url": "LOOPY_BASE_URL",
    "api_key": "LOOPY_API_KEY",
}


class ConfigError(LoopyError):
    """The config file exists but cannot be used."""


@dataclass(frozen=True)
class Settings:
    model: str
    base_url: str
    api_key: str
    provider: str = "openai"

    def __repr__(self) -> str:
        # Keep the key out of tracebacks and debug output.
        return (
            f"Settings(provider={self.provider!r}, model={self.model!r}, "
            f"base_url={self.base_url!r})"
        )


def default_base_url(provider: str) -> str:
    return ANTHROPIC_BASE_URL if provider == "anthropic" else DEFAULT_BASE_URL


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
    provider = values.get("provider") or "openai"
    if provider not in PROVIDERS:
        raise ConfigError(f"provider must be openai or anthropic, not {provider!r}")
    # Anthropic has one endpoint. OpenAI-compatible servers are everywhere,
    # so for those the URL has to be given.
    base_url = values.get("base_url") or (
        ANTHROPIC_BASE_URL if provider == "anthropic" else ""
    )
    if not (values.get("model") and values.get("api_key") and base_url):
        return None
    return Settings(
        model=values["model"],
        base_url=base_url,
        api_key=values["api_key"],
        provider=provider,
    )


def current_values(path: Path, env: Mapping[str, str]) -> dict[str, str]:
    return merge_env(read_config_file(path), env)


def ask_settings(prompter: Prompter, current: Mapping[str, str]) -> Settings:
    """Ask for every field, offering the current values as defaults."""
    old_provider = current.get("provider") or "openai"
    provider = _ask_provider(prompter, old_provider)
    model = _ask(prompter, "Model", current.get("model", ""))
    # A URL saved for the other provider would be the wrong default.
    old_url = current.get("base_url") if provider == old_provider else None
    base_url = _ask(prompter, "Base URL", old_url or default_base_url(provider))
    old_key = current.get("api_key", "")
    hint = " (empty keeps the current key)" if old_key else ""
    api_key = ""
    while not api_key:
        api_key = prompter.ask_secret(f"API key{hint}: ").strip() or old_key
    return Settings(model=model, base_url=base_url, api_key=api_key, provider=provider)


def _ask_provider(prompter: Prompter, default: str) -> str:
    while True:
        answer = _ask(prompter, "Provider (openai or anthropic)", default).lower()
        if answer in PROVIDERS:
            return answer


def _ask(prompter: Prompter, label: str, default: str) -> str:
    """Ask until there is a value. Enter takes the default if there is one."""
    suffix = f" [{default}]" if default else ""
    answer = ""
    while not answer:
        answer = prompter.ask(f"{label}{suffix}: ").strip() or default
    return answer


def save_settings(path: Path, settings: Settings) -> None:
    """Write settings as TOML, readable only by the current user."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lines = [f"{name} = {_toml_string(getattr(settings, name))}" for name in FIELDS]
    text = "\n".join(lines) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
    if sys.platform != "win32":
        # The mode given to os.open only applies to new files.
        path.chmod(0o600)


def ensure_settings(path: Path, env: Mapping[str, str], prompter: Prompter) -> Settings:
    """Load settings, asking for and saving them on the first run."""
    settings = load_settings(path, env)
    if settings is not None:
        return settings
    return reconfigure(path, env, prompter)


def reconfigure(path: Path, env: Mapping[str, str], prompter: Prompter) -> Settings:
    settings = ask_settings(prompter, current_values(path, env))
    save_settings(path, settings)
    return settings


def _toml_string(value: str) -> str:
    escaped = []
    for char in value:
        if char in ('"', "\\"):
            escaped.append("\\" + char)
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            escaped.append(f"\\u{ord(char):04x}")
        else:
            escaped.append(char)
    return '"' + "".join(escaped) + '"'
