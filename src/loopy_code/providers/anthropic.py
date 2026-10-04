"""Provider for Anthropic's native Messages API."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import httpx

from loopy_code.config import Settings
from loopy_code.errors import APIError, RateLimitError, ServerError
from loopy_code.messages import Message, ToolCall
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

API_VERSION = "2023-06-01"
# The API needs a limit. This is high enough for a long code edit.
MAX_TOKENS = 8192


class AnthropicProvider:
    def __init__(
        self,
        settings: Settings,
        http: httpx.Client,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.model = settings.model
        self._url = messages_url(settings.base_url)
        self._headers = {
            "x-api-key": settings.api_key,
            "anthropic-version": API_VERSION,
        }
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


def messages_url(base_url: str) -> str:
    """Accept the base URL with or without the /v1 part."""
    base = base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return base + "/messages"


def build_payload(
    model: str,
    messages: Sequence[Message],
    tools: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    system = "\n\n".join(
        m.content for m in messages if m.role == "system" and m.content
    )
    turns: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            continue
        role, blocks = _content_blocks(message)
        # Tool results are user turns here, and roles have to alternate.
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": blocks})
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "messages": turns,
        "stream": True,
    }
    if system:
        payload["system"] = system
    if tools:
        payload["tools"] = [convert_tool(tool) for tool in tools]
    return payload


def convert_tool(schema: dict[str, Any]) -> dict[str, Any]:
    """Our tool schemas use the OpenAI function format."""
    function = schema["function"]
    return {
        "name": function["name"],
        "description": function["description"],
        "input_schema": function["parameters"],
    }


def _content_blocks(message: Message) -> tuple[str, list[dict[str, Any]]]:
    if message.role == "tool":
        block = {
            "type": "tool_result",
            "tool_use_id": message.tool_call_id,
            "content": message.content or "",
        }
        return "user", [block]
    if message.role == "user":
        return "user", [{"type": "text", "text": message.content or ""}]
    # The API rejects empty text blocks, and a reply that only calls tools
    # has no text.
    blocks: list[dict[str, Any]] = []
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    blocks.extend(_tool_use(call) for call in message.tool_calls)
    return "assistant", blocks


def _tool_use(call: ToolCall) -> dict[str, Any]:
    try:
        arguments = json.loads(call.arguments)
    except json.JSONDecodeError:
        arguments = {}
    return {
        "type": "tool_use",
        "id": call.id,
        "name": call.name,
        "input": arguments if isinstance(arguments, dict) else {},
    }


def parse_stream(lines: Iterable[str]) -> Iterator[StreamEvent]:
    """Yield a TextDelta per text piece, then one Completion at the end."""
    text: list[str] = []
    calls: dict[int, PartialToolCall] = {}
    stop_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    for data in iter_sse_data(lines):
        try:
            event = json.loads(data)
        except json.JSONDecodeError as exc:
            raise APIError(
                f"server sent invalid JSON in the stream: {data[:80]}"
            ) from exc
        kind = event.get("type")
        if kind == "message_start":
            usage = event.get("message", {}).get("usage") or {}
            input_tokens = usage.get("input_tokens", input_tokens)
        elif kind == "content_block_start":
            block = event.get("content_block") or {}
            if block.get("type") == "tool_use":
                calls[event["index"]] = PartialToolCall(block["id"], block["name"])
        elif kind == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                text.append(delta["text"])
                yield TextDelta(delta["text"])
            elif delta.get("type") == "input_json_delta":
                calls[event["index"]].arguments.append(delta.get("partial_json", ""))
        elif kind == "message_delta":
            stop_reason = (event.get("delta") or {}).get("stop_reason", stop_reason)
            usage = event.get("usage") or {}
            output_tokens = usage.get("output_tokens", output_tokens)
        elif kind == "error":
            raise stream_error(event.get("error") or {})
        elif kind == "message_stop":
            break
    usage_total = None
    if input_tokens is not None or output_tokens is not None:
        usage_total = Usage(input_tokens or 0, output_tokens or 0)
    message = Message(
        role="assistant",
        content="".join(text) or None,
        tool_calls=finish_tool_calls(calls),
    )
    yield Completion(message=message, finish_reason=stop_reason, usage=usage_total)


def stream_error(error: dict[str, Any]) -> APIError:
    """An error event sent inside a 200 response, like an overload."""
    kind = error.get("type", "error")
    message = f"{kind}: {error.get('message', 'no details')}"
    if kind == "overloaded_error":
        return ServerError(f"server error (529): {message}", 529)
    if kind == "rate_limit_error":
        return RateLimitError(f"rate limited (429): {message}", 429)
    return APIError(f"request failed: {message}")
