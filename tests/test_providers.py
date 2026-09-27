import httpx

from loopy_code.config import Settings
from loopy_code.providers import make_provider
from loopy_code.providers.anthropic import AnthropicProvider
from loopy_code.providers.openai import OpenAIProvider


def test_make_provider_picks_the_class() -> None:
    http = httpx.Client()
    openai = make_provider(Settings("m", "http://x/v1", "k"), http)
    anthropic = make_provider(Settings("m", "http://x", "k", "anthropic"), http)
    assert isinstance(openai, OpenAIProvider)
    assert isinstance(anthropic, AnthropicProvider)
    assert anthropic.model == "m"
