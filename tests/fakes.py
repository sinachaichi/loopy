"""Fake provider that plays back scripted replies."""

from collections.abc import Iterator, Sequence
from typing import Any

from loopy_code.messages import Message, ToolCall
from loopy_code.providers.base import Completion, StreamEvent, TextDelta


def text_reply(text: str) -> list[StreamEvent]:
    message = Message(role="assistant", content=text)
    return [TextDelta(text), Completion(message, "stop")]


def tool_reply(*calls: tuple[str, str], text: str = "") -> list[StreamEvent]:
    """Each call is (tool name, raw JSON arguments)."""
    tool_calls = tuple(
        ToolCall(id=f"call_{i}", name=name, arguments=arguments)
        for i, (name, arguments) in enumerate(calls)
    )
    message = Message(role="assistant", content=text or None, tool_calls=tool_calls)
    events: list[StreamEvent] = [TextDelta(text)] if text else []
    return [*events, Completion(message, "tool_calls")]


class ScriptedClient:
    def __init__(self, replies: list[list[StreamEvent]], model: str = "fake") -> None:
        self.model = model
        self.replies = replies
        self.requests: list[list[Message]] = []

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> Iterator[StreamEvent]:
        self.requests.append(list(messages))
        yield from self.replies.pop(0)
