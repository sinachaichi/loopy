import io
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from rich.console import Console

from loopy_code.agent import Agent
from loopy_code.errors import RateLimitError
from loopy_code.messages import Message
from loopy_code.permissions import Answer, Permissions
from loopy_code.providers.base import StreamEvent
from loopy_code.repl import Repl, is_command
from loopy_code.tools.base import ToolRegistry
from loopy_code.tools.files import read_file_tool
from loopy_code.ui import Renderer
from tests.fakes import ScriptedClient, text_reply, tool_reply


class Lines:
    """Feeds lines to the REPL. Strings are returned, exceptions raised."""

    def __init__(self, *items: str | BaseException) -> None:
        self.items = list(items)

    def __call__(self) -> str:
        if not self.items:
            raise EOFError
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def make_repl(
    root: Path, replies: list[list[StreamEvent]], *lines: str | BaseException
) -> tuple[Repl, ScriptedClient, io.StringIO]:
    out = io.StringIO()
    renderer = Renderer(Console(file=out, width=100, color_system=None))
    client = ScriptedClient(replies)
    agent = Agent(
        client,
        ToolRegistry([read_file_tool(root)]),
        Permissions(lambda request: Answer.YES),
        system_prompt="test prompt",
        on_event=renderer,
        max_steps=2,
    )
    return Repl(agent, renderer, Lines(*lines)), client, out


def test_sends_prompts_to_the_agent_until_eof(root: Path) -> None:
    repl, client, out = make_repl(root, [text_reply("hi there")], "hello")
    repl.run()
    assert out.getvalue() == "hi there\n"
    assert client.requests[0][-1].content == "hello"


def test_blank_lines_and_ctrl_c_at_prompt_are_ignored(root: Path) -> None:
    repl, client, _ = make_repl(root, [], "  ", KeyboardInterrupt(), "/exit", "x")
    repl.run()
    assert client.requests == []


def test_input_starting_with_a_path_goes_to_the_model(root: Path) -> None:
    replies = [text_reply("looking")]
    repl, client, out = make_repl(root, replies, "/etc/hosts has a typo, fix it")
    repl.run()
    assert client.requests[0][-1].content == "/etc/hosts has a typo, fix it"
    assert "unknown command" not in out.getvalue()


def test_is_command() -> None:
    assert is_command("/help")
    assert is_command("/model gpt-x")
    assert not is_command("/usr/bin/python crashes")
    assert not is_command("fix /help text")


def test_help_and_unknown_command(root: Path) -> None:
    repl, _, out = make_repl(root, [], "/help", "/nope")
    repl.run()
    assert "/clear" in out.getvalue()
    assert "unknown command /nope" in out.getvalue()


def test_clear_forgets_history(root: Path) -> None:
    replies = [text_reply("one"), text_reply("two")]
    repl, client, _ = make_repl(root, replies, "first", "/clear", "second")
    repl.run()
    assert [m.role for m in client.requests[1]] == ["system", "user"]


def test_api_errors_are_printed_and_the_session_goes_on(root: Path) -> None:
    class FailingClient(ScriptedClient):
        def stream(
            self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
        ) -> Iterator[StreamEvent]:
            raise RateLimitError("rate limited (429): slow down", 429)

    repl, _, out = make_repl(root, [], "hello", "/exit")
    repl.agent.provider = FailingClient([])
    repl.run()
    assert "error: rate limited (429): slow down" in out.getvalue()


def test_step_limit_is_reported(root: Path) -> None:
    (root / "a.txt").write_text("x")
    replies = [tool_reply(("read_file", '{"path": "a.txt"}')) for _ in range(2)]
    repl, _, out = make_repl(root, replies, "loop")
    repl.run()
    assert "stopped after 2 steps" in out.getvalue()


def test_model_command_shows_and_switches(root: Path) -> None:
    repl, client, out = make_repl(root, [], "/model", "/model gpt-test", "/model a b")
    repl.run()
    assert client.model == "gpt-test"
    text = out.getvalue()
    assert "model: fake" in text
    assert "model set to gpt-test for this session" in text
    assert "usage: /model NAME" in text


def test_ctrl_c_during_a_request_keeps_the_session(root: Path) -> None:
    class InterruptedClient(ScriptedClient):
        def stream(
            self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
        ) -> Iterator[StreamEvent]:
            raise KeyboardInterrupt

    repl, _, out = make_repl(root, [], "hello", "/exit")
    repl.agent.provider = InterruptedClient([])
    repl.run()
    assert "interrupted, the request was dropped" in out.getvalue()
    assert repl.agent.conversation.messages == ()
