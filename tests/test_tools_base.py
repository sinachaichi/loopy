from typing import Any

import pytest

from loopy_code.tools.base import (
    Args,
    Tool,
    ToolError,
    ToolRegistry,
    ToolResult,
    call_summary,
    get_bool,
    get_int,
    get_str,
)


def echo(args: Args) -> ToolResult:
    return ToolResult(get_str(args, "text"))


ECHO = Tool(
    name="echo",
    description="Echo text.",
    parameters={"type": "object", "properties": {"text": {"type": "string"}}},
    run=echo,
)


def test_schema_uses_openai_function_format() -> None:
    assert ECHO.schema() == {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo text.",
            "parameters": ECHO.parameters,
        },
    }


def test_registry_executes_by_name() -> None:
    registry = ToolRegistry([ECHO])
    assert registry.names() == ["echo"]
    assert registry.execute("echo", {"text": "hi"}) == ToolResult("hi")
    assert registry.schemas() == [ECHO.schema()]


def test_unknown_tool_is_a_tool_error() -> None:
    with pytest.raises(ToolError, match="unknown tool: nope"):
        ToolRegistry([ECHO]).get("nope")


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([ECHO, ECHO])


def test_get_str() -> None:
    assert get_str({"a": "x"}, "a") == "x"
    assert get_str({}, "a", ".") == "."
    with pytest.raises(ToolError, match="missing argument: a"):
        get_str({}, "a")
    with pytest.raises(ToolError, match="must be a string"):
        get_str({"a": 1}, "a")


@pytest.mark.parametrize("bad", ["3", 1.5, True])
def test_get_int_rejects_non_integers(bad: Any) -> None:
    with pytest.raises(ToolError, match="must be an integer"):
        get_int({"n": bad}, "n")


def test_get_int() -> None:
    assert get_int({"n": 3}, "n") == 3
    assert get_int({}, "n") is None
    assert get_int({}, "n", 5) == 5


def test_get_bool() -> None:
    assert get_bool({"b": True}, "b") is True
    assert get_bool({}, "b") is False
    with pytest.raises(ToolError, match="true or false"):
        get_bool({"b": "yes"}, "b")


def test_execute_truncates_long_output() -> None:
    result = ToolRegistry([ECHO]).execute("echo", {"text": "x" * 50_000})
    assert len(result.output) < 21_000
    assert "characters cut" in result.output


def test_call_summary_prefers_command_then_path() -> None:
    assert call_summary({"command": "ls", "path": "x"}) == "ls"
    assert call_summary({"path": "a.py", "content": "..."}) == "a.py"
    assert call_summary({"pattern": "*.py"}) == "*.py"
    assert call_summary({"other": 1}) == ""
