"""Load loopy settings from the config file and environment variables."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import platformdirs

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

APP_NAME = "loopy"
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
