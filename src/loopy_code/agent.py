"""The agent loop: ask the model, run the tools it asks for, repeat."""

from __future__ import annotations

import enum
import json
from collections.abc import Callable

from loopy_code.conversation import Conversation
from loopy_code.errors import APIError
from loopy_code.events import AgentEvent, AssistantText, ToolFinished, ToolStarted
from loopy_code.messages import Message, ToolCall
from loopy_code.permissions import PermissionRequest, Permissions
from loopy_code.providers.base import Completion, Provider, TextDelta, Usage
from loopy_code.tools.base import ToolError, ToolRegistry, ToolResult, call_summary

DEFAULT_MAX_STEPS = 25


class Outcome(enum.Enum):
    DONE = "done"
    STEP_LIMIT = "step_limit"


class Agent:
    def __init__(
        self,
        provider: Provider,
        tools: ToolRegistry,
        permissions: Permissions,
        *,
        system_prompt: str,
        on_event: Callable[[AgentEvent], None],
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.permissions = permissions
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.conversation = Conversation()
        self._emit = on_event
        # Tokens used by the last run, summed over its steps, if reported.
        self.last_usage: Usage | None = None

    def run(self, prompt: str) -> Outcome:
        """Handle one user request until the model stops calling tools.

        A step is one model reply. A model stuck in a loop of tool calls
        is stopped after max_steps replies. If the run is interrupted with
        Ctrl+C, the whole turn is dropped from the conversation.
        """
        self.last_usage = None
        checkpoint = self.conversation.checkpoint()
        try:
            return self._run(prompt)
        except KeyboardInterrupt:
            # A tool call without its result would make the next request fail.
            self.conversation.rollback(checkpoint)
            raise

    def _run(self, prompt: str) -> Outcome:
        self.conversation.append(Message.user(prompt))
        for _ in range(self.max_steps):
            message = self._complete()
            self.conversation.append(message)
            if not message.tool_calls:
                return Outcome.DONE
            for call in message.tool_calls:
                self._emit(ToolStarted(call, self._preview(call)))
                result = self._run_tool(call)
                self._emit(ToolFinished(call, result))
                self.conversation.append(Message.tool_result(call.id, result.output))
        return Outcome.STEP_LIMIT

    def _complete(self) -> Message:
        messages = self.conversation.for_request(self.system_prompt)
        for event in self.provider.stream(messages, self.tools.schemas()):
            if isinstance(event, TextDelta):
                self._emit(AssistantText(event.text))
            elif isinstance(event, Completion):
                if event.usage is not None:
                    self.last_usage = (
                        event.usage
                        if self.last_usage is None
                        else self.last_usage + event.usage
                    )
                return event.message
        raise APIError("the response ended without a final message")

    def _preview(self, call: ToolCall) -> str | None:
        """The tool's preview, or None. Problems are reported by _run_tool."""
        try:
            args = json.loads(call.arguments)
            tool = self.tools.get(call.name)
            if tool.preview is None or not isinstance(args, dict):
                return None
            return tool.preview(args)
        except (json.JSONDecodeError, ToolError):
            return None

    def _run_tool(self, call: ToolCall) -> ToolResult:
        try:
            args = json.loads(call.arguments)
        except json.JSONDecodeError as exc:
            # Smaller models often send cut off or unescaped JSON. Telling
            # them is enough for most to send the call again.
            return failure(f"arguments are not valid JSON ({exc.msg}), send them again")
        if not isinstance(args, dict):
            return failure("arguments must be a JSON object")
        try:
            tool = self.tools.get(call.name)
            if tool.needs_permission:
                request = PermissionRequest(call.name, call_summary(args))
                if not self.permissions.allows(request):
                    return failure("the user denied this tool call")
            return self.tools.execute(call.name, args)
        except ToolError as exc:
            return failure(str(exc))


def failure(message: str) -> ToolResult:
    """The one place that decides how a failed call looks to the model."""
    return ToolResult(f"error: {message}", is_error=True)
