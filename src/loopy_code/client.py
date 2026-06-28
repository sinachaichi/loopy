"""Talk to an OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import httpx

from loopy_code.config import Settings
from loopy_code.errors import NetworkError, error_from_response
from loopy_code.messages import Message
from loopy_code.stream import StreamEvent, parse_stream


class ChatClient:
    """Streams chat completions from one endpoint and model."""

    def __init__(self, settings: Settings, http: httpx.Client) -> None:
        self.model = settings.model
        self._url = settings.base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {settings.api_key}"}
        self._http = http

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> Iterator[StreamEvent]:
        payload = build_payload(self.model, messages, tools)
        try:
            with self._http.stream(
                "POST", self._url, json=payload, headers=self._headers
            ) as response:
                if response.is_error:
                    response.read()
                    raise error_from_response(response)
                yield from parse_stream(response.iter_lines())
        except httpx.TransportError as exc:
            raise NetworkError(f"cannot reach {self._url}: {exc}") from exc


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
