import io
from collections.abc import Callable

import pytest
from rich.console import Console

from loopy_code.events import AssistantText, ToolFinished, ToolStarted
from loopy_code.messages import ToolCall
from loopy_code.permissions import Answer, PermissionRequest
from loopy_code.providers.base import Usage
from loopy_code.tools.base import ToolResult
from loopy_code.ui import (
    Renderer,
    ask_permission,
    parse_args,
    render_diff,
    shorten,
)


def make_console(stdin: str = "") -> tuple[Console, io.StringIO]:
    out = io.StringIO()
    console = Console(file=out, width=100, color_system=None, legacy_windows=False)
    console.input = make_input(console, stdin)  # type: ignore[method-assign]
    return console, out


def make_input(console: Console, stdin: str) -> Callable[..., str]:
    replies = io.StringIO(stdin)

    def fake_input(prompt: object = "", **kwargs: object) -> str:
        console.print(prompt, end="")
        line = replies.readline()
        if not line:
            raise EOFError
        return line.rstrip("\n")

    return fake_input


CALL = ToolCall(id="1", name="read_file", arguments='{"path": "src/a.py"}')


def test_text_streams_on_one_line_then_tool_starts_on_a_new_one() -> None:
    console, out = make_console()
    render = Renderer(console)
    render(AssistantText("Let me "))
    render(AssistantText("look."))
    render(ToolStarted(CALL))
    assert out.getvalue() == "Let me look.\n* read_file(src/a.py)\n"


def test_model_text_with_brackets_is_not_markup() -> None:
    console, out = make_console()
    Renderer(console)(AssistantText("[bold]x[/bold] list[int]"))
    assert out.getvalue() == "[bold]x[/bold] list[int]"


def test_tool_result_shows_first_line_and_count() -> None:
    console, out = make_console()
    render = Renderer(console)
    render(ToolFinished(CALL, ToolResult("one\ntwo\nthree")))
    render(ToolFinished(CALL, ToolResult("", is_error=True)))
    assert out.getvalue() == "  -> one (+2 lines)\n  -> \n"


def test_info_and_error_end_open_text() -> None:
    console, out = make_console()
    render = Renderer(console)
    render(AssistantText("partial"))
    render.error("boom")
    render.info("note")
    render.end_text()
    assert out.getvalue() == "partial\nerror: boom\nnote\n"


def test_parse_args_tolerates_bad_json() -> None:
    assert parse_args(ToolCall("1", "x", "not json")) == {}
    assert parse_args(ToolCall("1", "x", "[1]")) == {}
    assert parse_args(CALL) == {"path": "src/a.py"}


def test_shorten_collapses_whitespace_and_cuts() -> None:
    assert shorten("a\n  b") == "a b"
    assert shorten("x" * 100, limit=10) == "xxxxxxx..."


@pytest.mark.parametrize(
    ("stdin", "answer"),
    [("y\n", Answer.YES), ("NO\n", Answer.NO), ("a\n", Answer.ALWAYS)],
)
def test_ask_permission_answers(stdin: str, answer: Answer) -> None:
    console, out = make_console(stdin)
    request = PermissionRequest("run_command", "pytest -q")
    assert ask_permission(console, request) is answer
    assert "Allow run_command pytest -q?" in out.getvalue()


def test_ask_permission_repeats_on_unclear_reply_and_denies_on_eof() -> None:
    console, out = make_console("maybe\n")
    assert ask_permission(console, PermissionRequest("x", "y")) is Answer.NO
    assert out.getvalue().count("Allow") == 2


def test_preview_is_printed_when_the_tool_starts() -> None:
    console, out = make_console()
    call = ToolCall("1", "edit_file", '{"path": "a.py"}')
    diff = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+x = 2"
    Renderer(console)(ToolStarted(call, preview=diff))
    lines = out.getvalue().splitlines()
    assert lines[0] == "* edit_file(a.py)"
    assert lines[-2:] == ["    -x = 1", "    +x = 2"]


def test_no_preview_no_diff() -> None:
    console, out = make_console()
    Renderer(console)(ToolStarted(CALL))
    Renderer(console)(ToolFinished(CALL, ToolResult("error: not found", True)))
    assert out.getvalue() == "* read_file(src/a.py)\n  -> error: not found\n"


def test_long_diffs_are_cut() -> None:
    diff = "\n".join(f"+line {i}" for i in range(10))
    text = render_diff(diff, max_lines=3)
    assert text.plain.splitlines()[-1] == "    ... 7 more diff lines"


def test_render_diff_colors_lines() -> None:
    text = render_diff("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n same")
    styles = {span.style for span in text.spans}
    assert {"green", "red", "cyan", "bold"} <= styles
    assert text.plain.endswith("same")


def test_usage_line() -> None:
    console, out = make_console()
    render = Renderer(console)
    render.usage(None)
    render.usage(Usage(1234, 56))
    assert out.getvalue() == "tokens: 1,234 in, 56 out\n"
