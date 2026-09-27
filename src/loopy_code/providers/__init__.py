"""Chat backends. Each provider turns our messages into one streamed reply."""

from __future__ import annotations

import httpx

from loopy_code.config import Settings
from loopy_code.providers.anthropic import AnthropicProvider
from loopy_code.providers.base import Provider
from loopy_code.providers.openai import OpenAIProvider


def make_provider(settings: Settings, http: httpx.Client) -> Provider:
    if settings.provider == "anthropic":
        return AnthropicProvider(settings, http)
    return OpenAIProvider(settings, http)
