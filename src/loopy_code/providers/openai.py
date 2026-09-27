"""Provider for OpenAI-compatible chat completions endpoints."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import httpx

from loopy_code.config import Settings
from loopy_code.errors import APIError
from loopy_code.messages import Message
from loopy_code.providers.base import (
    Completion,
    PartialToolCall,
    RetryPolicy,
    StreamEvent,
    TextDelta,
    Usage,
    finish_tool_calls,
    iter_sse_data,
    post_sse,
    stream_with_retries,
)


class OpenAIProvider:
    def __init__(
        self,
        settings: Settings,
        http: httpx.Client,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.model = settings.model
        self._url = settings.base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {settings.api_key}"}
        self._http = http
        self._retry = retry or RetryPolicy()

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> Iterator[StreamEvent]:
        payload = build_payload(self.model, messages, tools)
        return stream_with_retries(lambda: self._stream_once(payload), self._retry)

    def _stream_once(self, payload: dict[str, Any]) -> Iterator[StreamEvent]:
        return parse_stream(post_sse(self._http, self._url, payload, self._headers))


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


def parse_stream(lines: Iterable[str]) -> Iterator[StreamEvent]:
    """Yield a TextDelta per content piece, then one Completion at the end."""
    text: list[str] = []
    calls: dict[int, PartialToolCall] = {}
    finish_reason: str | None = None
    usage: Usage | None = None
    for data in iter_sse_data(lines):
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError as exc:
            raise APIError(
                f"server sent invalid JSON in the stream: {data[:80]}"
            ) from exc
        if not isinstance(chunk, dict):
            continue
        if isinstance(chunk.get("usage"), dict):
            usage = _usage(chunk["usage"])
        choices = chunk.get("choices")
        if not choices:
            # Usage reports and some proxies' first chunk have no choices.
            continue
        choice = choices[0]
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content:
            text.append(content)
            yield TextDelta(content)
        for piece in delta.get("tool_calls") or []:
            _add_tool_call_piece(calls, piece)
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
    message = Message(
        role="assistant",
        content="".join(text) or None,
        tool_calls=finish_tool_calls(calls),
    )
    yield Completion(message=message, finish_reason=finish_reason, usage=usage)


def _usage(data: dict[str, Any]) -> Usage:
    return Usage(
        input_tokens=int(data.get("prompt_tokens") or 0),
        output_tokens=int(data.get("completion_tokens") or 0),
    )


def _add_tool_call_piece(
    calls: dict[int, PartialToolCall], piece: dict[str, Any]
) -> None:
    # The id and name come in the first piece, the arguments in many pieces.
    partial = calls.setdefault(piece.get("index", 0), PartialToolCall())
    if piece.get("id"):
        partial.id = piece["id"]
    function = piece.get("function") or {}
    if function.get("name"):
        partial.name += function["name"]
    if function.get("arguments"):
        partial.arguments.append(function["arguments"])
