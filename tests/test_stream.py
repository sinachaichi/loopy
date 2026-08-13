from loopy_code.messages import ToolCall
from loopy_code.stream import Completion, TextDelta, iter_sse_data, parse_stream
from tests.sse import finish_chunk, sse, text_chunk, tool_chunk


def lines(body: bytes) -> list[str]:
    return body.decode().splitlines()


def test_iter_sse_data_skips_comments_and_stops_at_done() -> None:
    raw = [
        ": keep-alive",
        "",
        "event: x",
        "data: 1",
        "data:2",
        "data: [DONE]",
        "data: 3",
    ]
    assert list(iter_sse_data(raw)) == ["1", "2"]


def test_text_is_streamed_then_completed() -> None:
    body = sse(text_chunk("Hel"), text_chunk("lo"), finish_chunk())
    events = list(parse_stream(lines(body)))
    assert events[:2] == [TextDelta("Hel"), TextDelta("lo")]
    final = events[2]
    assert isinstance(final, Completion)
    assert final.message.content == "Hello"
    assert final.message.tool_calls == ()
    assert final.finish_reason == "stop"


def test_tool_call_arguments_are_joined_per_index() -> None:
    body = sse(
        tool_chunk(0, "", call_id="call_a", name="read_file"),
        tool_chunk(0, '{"path": '),
        tool_chunk(1, "", call_id="call_b", name="list_dir"),
        tool_chunk(0, '"a.py"}'),
        finish_chunk("tool_calls"),
    )
    final = list(parse_stream(lines(body)))[-1]
    assert isinstance(final, Completion)
    assert final.message.content is None
    assert final.message.tool_calls == (
        ToolCall(id="call_a", name="read_file", arguments='{"path": "a.py"}'),
        ToolCall(id="call_b", name="list_dir", arguments="{}"),
    )


def test_missing_tool_call_id_gets_a_generated_one() -> None:
    body = sse(tool_chunk(0, "{}", name="list_dir"))
    final = list(parse_stream(lines(body)))[-1]
    assert isinstance(final, Completion)
    assert final.message.tool_calls[0].id == "call_0"


def test_chunks_without_choices_are_skipped() -> None:
    body = sse(
        {"choices": [], "prompt_filter_results": []},
        text_chunk("hi"),
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 1}},
        {"id": "x"},
    )
    events = list(parse_stream(lines(body)))
    assert events[0] == TextDelta("hi")
    final = events[-1]
    assert isinstance(final, Completion)
    assert final.message.content == "hi"
