"""The agent loop: ask the model, run the tools it asks for, repeat."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol

from loopy_code.errors import APIError
from loopy_code.messages import Message, ToolCall
from loopy_code.stream import Completion, StreamEvent, TextDelta
from loopy_code.tools.base import ToolError, ToolRegistry

DEFAULT_SYSTEM_PROMPT = """\
You are loopy, a coding agent that works in the user's project directory.
Use the tools to look at files before you change them. Prefer edit_file
for small changes. Keep answers short and say what you changed."""


class ModelClient(Protocol):
    model: str

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> Iterator[StreamEvent]: ...


class Agent:
    def __init__(
        self,
        client: ModelClient,
        tools: ToolRegistry,
        *,
        on_text: Callable[[str], None],
        on_tool: Callable[[ToolCall, str], None],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.client = client
        self.tools = tools
        self.system_prompt = system_prompt
        self.history: list[Message] = []
        self._on_text = on_text
        self._on_tool = on_tool

    def run(self, prompt: str) -> None:
        """Handle one user request until the model stops calling tools."""
        self.history.append(Message.user(prompt))
        while True:
            message = self._complete()
            self.history.append(message)
            if not message.tool_calls:
                return
            for call in message.tool_calls:
                output = self._run_tool(call)
                self._on_tool(call, output)
                self.history.append(Message.tool_result(call.id, output))

    def _complete(self) -> Message:
        messages = [Message.system(self.system_prompt), *self.history]
        for event in self.client.stream(messages, self.tools.schemas()):
            if isinstance(event, TextDelta):
                self._on_text(event.text)
            elif isinstance(event, Completion):
                return event.message
        raise APIError("the response ended without a final message")

    def _run_tool(self, call: ToolCall) -> str:
        args = json.loads(call.arguments)
        try:
            return self.tools.execute(call.name, args)
        except ToolError as exc:
            return f"error: {exc}"
