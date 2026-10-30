from pathlib import Path

import pytest

from loopy_code.agent import Agent, Outcome
from loopy_code.errors import APIError
from loopy_code.events import AgentEvent, AssistantText, ToolFinished, ToolStarted
from loopy_code.permissions import Answer, PermissionRequest, Permissions
from loopy_code.providers.base import Completion, StreamEvent, TextDelta, Usage
from loopy_code.tools.base import ToolRegistry, ToolResult
from loopy_code.tools.files import read_file_tool, write_file_tool
from loopy_code.tools.shell import run_command_tool
from tests.fakes import ScriptedClient, text_reply, tool_reply


class Recorder:
    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.events.append(event)

    @property
    def text(self) -> list[str]:
        return [e.text for e in self.events if isinstance(e, AssistantText)]

    @property
    def tools(self) -> list[tuple[str, str]]:
        return [
            (e.call.name, e.result.output)
            for e in self.events
            if isinstance(e, ToolFinished)
        ]


def allow_all(request: PermissionRequest) -> Answer:
    return Answer.YES


def make_agent(
    root: Path,
    replies: list[list[StreamEvent]],
    max_steps: int = 25,
    permissions: Permissions | None = None,
) -> tuple[Agent, ScriptedClient, Recorder]:
    client = ScriptedClient(replies)
    recorder = Recorder()
    registry = ToolRegistry([read_file_tool(root), write_file_tool(root)])
    agent = Agent(
        client,
        registry,
        permissions or Permissions(allow_all),
        system_prompt="test prompt",
        on_event=recorder,
        max_steps=max_steps,
    )
    return agent, client, recorder


def test_plain_answer_ends_the_run(root: Path) -> None:
    agent, client, recorder = make_agent(root, [text_reply("hello")])
    assert agent.run("hi") is Outcome.DONE
    assert recorder.text == ["hello"]
    assert [m.role for m in client.requests[0]] == ["system", "user"]
    assert [m.role for m in agent.conversation.messages] == ["user", "assistant"]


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
    finished = [e for e in recorder.events if isinstance(e, ToolFinished)]
    assert all(e.result.is_error for e in finished)
    assert len(client.requests) == 2


def test_invalid_tool_arguments_go_back_to_the_model(root: Path) -> None:
    replies = [
        tool_reply(("read_file", '{"path": "a.txt'), ("read_file", "[1, 2]")),
        text_reply("sorry"),
    ]
    agent, client, recorder = make_agent(root, replies)
    assert agent.run("go") is Outcome.DONE
    # The decoder's wording differs between Python versions.
    (_, bad_json), (_, not_object) = recorder.tools
    assert bad_json.startswith("error: arguments are not valid JSON (")
    assert bad_json.endswith("send them again")
    assert not_object == "error: arguments must be a JSON object"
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
    # The last tool result is kept, so the user can ask to go on.
    assert agent.conversation.messages[-1].role == "tool"


def test_failed_command_is_reported_as_an_error(root: Path) -> None:
    replies = [tool_reply(("run_command", '{"command": "exit 2"}')), text_reply("ok")]
    client = ScriptedClient(replies)
    recorder = Recorder()
    agent = Agent(
        client,
        ToolRegistry([run_command_tool(root)]),
        Permissions(allow_all),
        system_prompt="test prompt",
        on_event=recorder,
    )
    agent.run("go")
    finished = [e for e in recorder.events if isinstance(e, ToolFinished)]
    assert finished[0].result == ToolResult("exit code 2", is_error=True)


def test_tool_started_carries_the_preview(root: Path) -> None:
    (root / "a.txt").write_text("old\n")
    replies = [
        tool_reply(
            ("write_file", '{"path": "a.txt", "content": "new\\n"}'),
            ("write_file", '{"path": "../x", "content": ""}'),
            ("read_file", '{"path": "a.txt"}'),
        ),
        text_reply("ok"),
    ]
    agent, _, recorder = make_agent(root, replies)
    agent.run("go")
    started = [e for e in recorder.events if isinstance(e, ToolStarted)]
    assert started[0].preview is not None
    assert "+new" in started[0].preview
    assert started[1].preview is None
    assert started[2].preview is None


def test_events_come_in_order(root: Path) -> None:
    (root / "a.txt").write_text("x")
    replies = [tool_reply(("read_file", '{"path": "a.txt"}')), text_reply("done")]
    agent, _, recorder = make_agent(root, replies)
    agent.run("go")
    kinds = [type(e) for e in recorder.events]
    assert kinds == [ToolStarted, ToolFinished, AssistantText]
    finished = recorder.events[1]
    assert isinstance(finished, ToolFinished)
    assert not finished.result.is_error


def test_denied_tool_does_not_run(root: Path) -> None:
    asked: list[PermissionRequest] = []

    def deny(request: PermissionRequest) -> Answer:
        asked.append(request)
        return Answer.NO

    replies = [
        tool_reply(("write_file", '{"path": "a.txt", "content": "x"}')),
        text_reply("ok"),
    ]
    agent, _, recorder = make_agent(root, replies, permissions=Permissions(deny))
    agent.run("write it")
    assert asked == [PermissionRequest("write_file", "a.txt")]
    assert recorder.tools == [("write_file", "error: the user denied this tool call")]
    assert not (root / "a.txt").exists()


def test_read_only_tools_do_not_ask(root: Path) -> None:
    (root / "a.txt").write_text("x")

    def fail(request: PermissionRequest) -> Answer:
        raise AssertionError("should not ask")

    replies = [tool_reply(("read_file", '{"path": "a.txt"}')), text_reply("ok")]
    agent, _, recorder = make_agent(root, replies, permissions=Permissions(fail))
    agent.run("read it")
    assert recorder.tools == [("read_file", "     1\tx")]


def test_ctrl_c_drops_the_whole_turn(root: Path) -> None:
    (root / "a.txt").write_text("x")
    agent, _, _ = make_agent(root, [text_reply("first answer")])
    agent.run("first")

    def interrupt(event: AgentEvent) -> None:
        if isinstance(event, ToolStarted):
            raise KeyboardInterrupt

    agent.provider = ScriptedClient([tool_reply(("read_file", '{"path": "a.txt"}'))])
    agent._emit = interrupt
    with pytest.raises(KeyboardInterrupt):
        agent.run("second")
    assert [m.role for m in agent.conversation.messages] == ["user", "assistant"]


def reply_with_usage(events: list[StreamEvent], usage: Usage) -> list[StreamEvent]:
    final = events[-1]
    assert isinstance(final, Completion)
    return [*events[:-1], Completion(final.message, final.finish_reason, usage)]


def test_usage_is_summed_over_the_steps_of_a_run(root: Path) -> None:
    (root / "a.txt").write_text("x")
    replies = [
        reply_with_usage(tool_reply(("read_file", '{"path": "a.txt"}')), Usage(10, 2)),
        reply_with_usage(text_reply("done"), Usage(15, 3)),
        text_reply("no usage this time"),
    ]
    agent, _, _ = make_agent(root, replies)
    agent.run("go")
    assert agent.last_usage == Usage(25, 5)
    agent.run("again")
    assert agent.last_usage is None
