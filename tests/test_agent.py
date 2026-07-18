from pathlib import Path

import pytest

from loopy_code.agent import Agent, Outcome
from loopy_code.errors import APIError
from loopy_code.messages import ToolCall
from loopy_code.stream import StreamEvent, TextDelta
from loopy_code.tools.base import ToolRegistry
from loopy_code.tools.files import read_file_tool, write_file_tool
from tests.fakes import ScriptedClient, text_reply, tool_reply


class Recorder:
    def __init__(self) -> None:
        self.text: list[str] = []
        self.tools: list[tuple[str, str]] = []

    def on_text(self, text: str) -> None:
        self.text.append(text)

    def on_tool(self, call: ToolCall, output: str) -> None:
        self.tools.append((call.name, output))


def make_agent(
    root: Path, replies: list[list[StreamEvent]], max_steps: int = 25
) -> tuple[Agent, ScriptedClient, Recorder]:
    client = ScriptedClient(replies)
    recorder = Recorder()
    registry = ToolRegistry([read_file_tool(root), write_file_tool(root)])
    agent = Agent(
        client,
        registry,
        on_text=recorder.on_text,
        on_tool=recorder.on_tool,
        max_steps=max_steps,
    )
    return agent, client, recorder


def test_plain_answer_ends_the_run(root: Path) -> None:
    agent, client, recorder = make_agent(root, [text_reply("hello")])
    assert agent.run("hi") is Outcome.DONE
    assert recorder.text == ["hello"]
    assert [m.role for m in client.requests[0]] == ["system", "user"]
    assert [m.role for m in agent.history] == ["user", "assistant"]


def test_tool_results_go_back_to_the_model(root: Path) -> None:
    (root / "a.txt").write_text("content")
    replies = [
        tool_reply(("read_file", '{"path": "a.txt"}'), text="Reading."),
        text_reply("It says content."),
    ]
    agent, client, recorder = make_agent(root, replies)
    agent.run("what is in a.txt?")

    assert recorder.text == ["Reading.", "It says content."]
    assert recorder.tools == [("read_file", "     1\tcontent")]
    second_request = client.requests[1]
    assert second_request[-1].role == "tool"
    assert second_request[-1].tool_call_id == "call_0"
    assert second_request[-1].content == "     1\tcontent"


def test_tool_errors_are_reported_to_the_model(root: Path) -> None:
    replies = [
        tool_reply(("read_file", '{"path": "missing.txt"}'), ("nope", "{}")),
        text_reply("ok"),
    ]
    agent, client, recorder = make_agent(root, replies)
    agent.run("go")
    assert recorder.tools == [
        ("read_file", "error: missing.txt does not exist"),
        ("nope", "error: unknown tool: nope"),
    ]
    assert len(client.requests) == 2


def test_history_carries_over_between_runs(root: Path) -> None:
    agent, client, _ = make_agent(root, [text_reply("one"), text_reply("two")])
    agent.run("first")
    agent.run("second")
    roles = [m.role for m in client.requests[1]]
    assert roles == ["system", "user", "assistant", "user"]


def test_stream_without_completion_is_an_error(root: Path) -> None:
    agent, _, _ = make_agent(root, [[TextDelta("cut off")]])
    with pytest.raises(APIError, match="without a final message"):
        agent.run("go")


def test_stops_after_max_steps(root: Path) -> None:
    (root / "a.txt").write_text("x")
    looping = [tool_reply(("read_file", '{"path": "a.txt"}')) for _ in range(3)]
    agent, client, recorder = make_agent(root, looping, max_steps=2)
    assert agent.run("go") is Outcome.STEP_LIMIT
    assert len(client.requests) == 2
    assert len(recorder.tools) == 2
    # The last tool result is in history, so the user can ask to go on.
    assert agent.history[-1].role == "tool"
