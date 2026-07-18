"""What the agent reports while it works. The UI turns these into output."""

from __future__ import annotations

from dataclasses import dataclass

from loopy_code.messages import ToolCall


@dataclass(frozen=True)
class AssistantText:
    text: str


@dataclass(frozen=True)
class ToolStarted:
    call: ToolCall


@dataclass(frozen=True)
class ToolFinished:
    call: ToolCall
    output: str
    is_error: bool


AgentEvent = AssistantText | ToolStarted | ToolFinished
