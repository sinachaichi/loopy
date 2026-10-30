"""Tool definition, registry and argument helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from loopy_code.truncate import truncate

Args = Mapping[str, Any]


class ToolError(Exception):
    """A tool failed in a way the model should hear about."""


@dataclass(frozen=True)
class ToolResult:
    output: str
    # True when the tool ran but failed, like a command with exit code 1.
    is_error: bool = False


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[Args], ToolResult]
    # Shows what a call would change, without changing it. Used for diffs.
    preview: Callable[[Args], str] | None = None
    needs_permission: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool]) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(f"unknown tool: {name}") from None

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(self, name: str, args: Args) -> ToolResult:
        result = self.get(name).run(args)
        return ToolResult(truncate(result.output), result.is_error)


# The argument that best describes a call, in order of preference.
SUMMARY_ARGS = ("command", "path", "pattern")


def call_summary(args: Args) -> str:
    for name in SUMMARY_ARGS:
        value = args.get(name)
        if isinstance(value, str):
            return value
    return ""


def get_str(args: Args, name: str, default: str | None = None) -> str:
    value = args.get(name, default)
    if not isinstance(value, str):
        if value is None:
            raise ToolError(f"missing argument: {name}")
        raise ToolError(f"argument {name} must be a string")
    return value


def get_int(args: Args, name: str, default: int | None = None) -> int | None:
    value = args.get(name, default)
    # bool is an int subclass, but true/false is never a valid line count.
    if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
        raise ToolError(f"argument {name} must be an integer")
    return value


def get_bool(args: Args, name: str, default: bool = False) -> bool:
    value = args.get(name, default)
    if not isinstance(value, bool):
        raise ToolError(f"argument {name} must be true or false")
    return value
