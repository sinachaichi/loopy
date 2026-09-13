"""Talk to an OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import httpx

from loopy_code.config import Settings
from loopy_code.errors import (
    APIError,
    NetworkError,
    RateLimitError,
    ServerError,
    error_from_response,
)
from loopy_code.messages import Message
from loopy_code.stream import StreamEvent, parse_stream

RETRYABLE = (RateLimitError, ServerError, NetworkError)
# Some servers ask for minutes. Waiting that long silently is worse than failing.
MAX_RETRY_AFTER = 60.0


class ChatClient:
    """Streams chat completions from one endpoint and model."""

    def __init__(
        self,
        settings: Settings,
        http: httpx.Client,
        *,
        max_retries: int = 3,
        backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = settings.model
        self._url = settings.base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {settings.api_key}"}
        self._http = http
        self._max_retries = max_retries
        self._backoff = backoff
        self._sleep = sleep

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> Iterator[StreamEvent]:
        """Stream one completion, retrying failures that happen before any output."""
        payload = build_payload(self.model, messages, tools)
        attempt = 0
        while True:
            started = False
            try:
                for event in self._stream_once(payload):
                    started = True
                    yield event
            except RETRYABLE as exc:
                # Once text was shown, a retry would print it twice.
                if started or attempt >= self._max_retries:
                    raise
                self._sleep(self._delay(exc, attempt))
                attempt += 1
            else:
                return

    def _delay(self, error: Exception, attempt: int) -> float:
        if isinstance(error, APIError) and error.retry_after is not None:
            return min(error.retry_after, MAX_RETRY_AFTER)
        return float(self._backoff * 2**attempt)

    def _stream_once(self, payload: dict[str, Any]) -> Iterator[StreamEvent]:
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
