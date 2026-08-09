"""The agent loop: ask the model, run the tools it asks for, repeat."""

from __future__ import annotations

import enum
import json
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol

from loopy_code.errors import APIError
from loopy_code.events import AgentEvent, AssistantText, ToolFinished, ToolStarted
from loopy_code.messages import Message, ToolCall
from loopy_code.permissions import PermissionRequest, Permissions
from loopy_code.stream import Completion, StreamEvent, TextDelta
from loopy_code.tools.base import ToolError, ToolRegistry, call_summary

DEFAULT_MAX_STEPS = 25
DEFAULT_SYSTEM_PROMPT = """\
You are loopy, a coding agent that works in the user's project directory.
Use the tools to look at files before you change them. Prefer edit_file
for small changes. Keep answers short and say what you changed."""


class Outcome(enum.Enum):
    DONE = "done"
    STEP_LIMIT = "step_limit"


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
        permissions: Permissions,
        *,
        on_event: Callable[[AgentEvent], None],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        self.client = client
        self.tools = tools
        self.permissions = permissions
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.history: list[Message] = []
        self._emit = on_event

    def run(self, prompt: str) -> Outcome:
        """Handle one user request until the model stops calling tools.

        A step is one model reply. A model stuck in a loop of tool calls
        is stopped after max_steps replies. If the run is interrupted with
        Ctrl+C, the whole turn is dropped from history.
        """
        start = len(self.history)
        try:
            return self._run(prompt)
        except KeyboardInterrupt:
            # A tool call without its result would make the next request fail.
            del self.history[start:]
            raise

    def _run(self, prompt: str) -> Outcome:
        self.history.append(Message.user(prompt))
        for _ in range(self.max_steps):
            message = self._complete()
            self.history.append(message)
            if not message.tool_calls:
                return Outcome.DONE
            for call in message.tool_calls:
                self._emit(ToolStarted(call))
                output, is_error = self._run_tool(call)
                self._emit(ToolFinished(call, output, is_error))
                self.history.append(Message.tool_result(call.id, output))
        return Outcome.STEP_LIMIT

    def _complete(self) -> Message:
        messages = [Message.system(self.system_prompt), *self.history]
        for event in self.client.stream(messages, self.tools.schemas()):
            if isinstance(event, TextDelta):
                self._emit(AssistantText(event.text))
            elif isinstance(event, Completion):
                return event.message
        raise APIError("the response ended without a final message")

    def _run_tool(self, call: ToolCall) -> tuple[str, bool]:
        args = json.loads(call.arguments)
        try:
            tool = self.tools.get(call.name)
            if tool.needs_permission:
                request = PermissionRequest(call.name, call_summary(args))
                if not self.permissions.allows(request):
                    return "error: the user denied this tool call", True
            return self.tools.execute(call.name, args), False
        except ToolError as exc:
            return f"error: {exc}", True
