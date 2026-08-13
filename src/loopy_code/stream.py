"""Turn a streamed chat completion into text deltas and a final message."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from loopy_code.errors import APIError
from loopy_code.messages import Message, ToolCall


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Completion:
    message: Message
    finish_reason: str | None


StreamEvent = TextDelta | Completion


@dataclass
class _PartialCall:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)


def iter_sse_data(lines: Iterable[str]) -> Iterator[str]:
    """Yield the payload of each `data:` line until `[DONE]`."""
    for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            return
        yield data


def parse_stream(lines: Iterable[str]) -> Iterator[StreamEvent]:
    """Yield a TextDelta per content piece, then one Completion at the end."""
    text: list[str] = []
    calls: dict[int, _PartialCall] = {}
    finish_reason: str | None = None
    for data in iter_sse_data(lines):
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError as exc:
            raise APIError(
                f"server sent invalid JSON in the stream: {data[:80]}"
            ) from exc
        choices = chunk.get("choices") if isinstance(chunk, dict) else None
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
        tool_calls=_finish_tool_calls(calls),
    )
    yield Completion(message=message, finish_reason=finish_reason)


def _add_tool_call_piece(calls: dict[int, _PartialCall], piece: dict[str, Any]) -> None:
    # The id and name come in the first piece, the arguments in many pieces.
    partial = calls.setdefault(piece.get("index", 0), _PartialCall())
    if piece.get("id"):
        partial.id = piece["id"]
    function = piece.get("function") or {}
    if function.get("name"):
        partial.name += function["name"]
    if function.get("arguments"):
        partial.arguments.append(function["arguments"])


def _finish_tool_calls(calls: dict[int, _PartialCall]) -> tuple[ToolCall, ...]:
    return tuple(
        ToolCall(
            id=partial.id or f"call_{index}",
            name=partial.name,
            arguments="".join(partial.arguments) or "{}",
        )
        for index, partial in sorted(calls.items())
    )
