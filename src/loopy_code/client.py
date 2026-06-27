"""Talk to an OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from loopy_code.messages import Message


def build_payload(
    model: str,
    messages: Sequence[Message],
    tools: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [message.to_api() for message in messages],
        "stream": True,
    }
    if tools:
        payload["tools"] = list(tools)
    return payload
