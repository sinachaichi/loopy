import json
from typing import Any

import httpx
import pytest

from loopy_code.config import Settings
from loopy_code.errors import AuthError, RateLimitError, ServerError
from loopy_code.messages import Message, ToolCall
from loopy_code.providers.anthropic import (
    API_VERSION,
    AnthropicProvider,
    build_payload,
    convert_tool,
    messages_url,
    parse_stream,
)
from loopy_code.providers.base import Completion, RetryPolicy, TextDelta, Usage
from tests.anthropic_sse import (
    events,
    message_end,
    message_start,
    text_block,
    tool_block,
)

SETTINGS = Settings(model="claude-test", base_url="http://api.test", api_key="k")
READ_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}


def lines(body: bytes) -> list[str]:
    return body.decode().splitlines()


def make_provider(
    responses: list[httpx.Response], seen: list[httpx.Request] | None = None
) -> tuple[AnthropicProvider, list[float]]:
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return responses.pop(0)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider(SETTINGS, http, RetryPolicy(sleep=sleeps.append))
    return provider, sleeps


@pytest.mark.parametrize(
    "base", ["https://api.anthropic.com", "https://api.anthropic.com/v1/"]
)
def test_messages_url(base: str) -> None:
    assert messages_url(base) == "https://api.anthropic.com/v1/messages"


def test_text_streams_and_usage_is_read() -> None:
    body = events(
        message_start(input_tokens=20),
        *text_block(0, "Hel", "lo"),
        *message_end("end_turn", output_tokens=4),
    )
    parsed = list(parse_stream(lines(body)))
    assert parsed[:2] == [TextDelta("Hel"), TextDelta("lo")]
    final = parsed[-1]
    assert isinstance(final, Completion)
    assert final.message.content == "Hello"
    assert final.finish_reason == "end_turn"
    assert final.usage == Usage(input_tokens=20, output_tokens=4)


def test_tool_input_arrives_in_several_chunks() -> None:
    body = events(
        message_start(),
        *text_block(0, "Let me look."),
        *tool_block(1, "toolu_1", "read_file", '{"pa', 'th": "src/', 'a.py"}'),
        *tool_block(2, "toolu_2", "list_dir"),
        *message_end("tool_use"),
    )
    final = list(parse_stream(lines(body)))[-1]
    assert isinstance(final, Completion)
    assert final.message.content == "Let me look."
    assert final.message.tool_calls == (
        ToolCall("toolu_1", "read_file", '{"path": "src/a.py"}'),
        ToolCall("toolu_2", "list_dir", "{}"),
    )


def test_missing_usage_gives_none() -> None:
    body = events(
        {"type": "message_start", "message": {"id": "m"}},
        *text_block(0, "hi"),
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    )
    final = list(parse_stream(lines(body)))[-1]
    assert isinstance(final, Completion)
    assert final.usage is None


def test_ping_and_unknown_events_are_ignored() -> None:
    body = events({"type": "ping"}, *text_block(0, "ok"), {"type": "new_thing"})
    assert TextDelta("ok") in list(parse_stream(lines(body)))


def test_error_event_maps_to_error_types() -> None:
    overloaded = events({"type": "error", "error": {"type": "overloaded_error"}})
    with pytest.raises(ServerError, match="overloaded_error"):
        list(parse_stream(lines(overloaded)))
    limited = events(
        {"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}}
    )
    with pytest.raises(RateLimitError, match="slow"):
        list(parse_stream(lines(limited)))


def test_payload_moves_system_out_and_groups_tool_results() -> None:
    call_a = ToolCall("toolu_a", "read_file", '{"path": "a"}')
    call_b = ToolCall("toolu_b", "read_file", "not json")
    messages = [
        Message.system("be brief"),
        Message.user("hi"),
        Message(role="assistant", content="Reading.", tool_calls=(call_a, call_b)),
        Message.tool_result("toolu_a", "A"),
        Message.tool_result("toolu_b", "B"),
    ]
    payload = build_payload("claude-test", messages, [READ_TOOL])
    assert payload["system"] == "be brief"
    assert payload["max_tokens"] > 0
    assert payload["stream"] is True
    assert payload["tools"] == [convert_tool(READ_TOOL)]
    assert [turn["role"] for turn in payload["messages"]] == [
        "user",
        "assistant",
        "user",
    ]
    assistant = payload["messages"][1]["content"]
    assert assistant[1] == {
        "type": "tool_use",
        "id": "toolu_a",
        "name": "read_file",
        "input": {"path": "a"},
    }
    assert assistant[2]["input"] == {}
    results = payload["messages"][2]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_a", "toolu_b"]


def test_convert_tool_uses_input_schema() -> None:
    assert convert_tool(READ_TOOL) == {
        "name": "read_file",
        "description": "Read a file.",
        "input_schema": READ_TOOL["function"]["parameters"],
    }


def test_stream_sends_anthropic_headers() -> None:
    seen: list[httpx.Request] = []
    body = events(message_start(1), *text_block(0, "hi"), *message_end("end_turn", 1))
    provider, _ = make_provider([httpx.Response(200, content=body)], seen)
    list(provider.stream([Message.user("hi")], []))
    request = seen[0]
    assert str(request.url) == "http://api.test/v1/messages"
    assert request.headers["x-api-key"] == "k"
    assert request.headers["anthropic-version"] == API_VERSION
    assert "authorization" not in request.headers
    assert json.loads(request.content)["model"] == "claude-test"


def test_overloaded_response_is_retried() -> None:
    ok = httpx.Response(
        200, content=events(*text_block(0, "ok"), *message_end("end_turn"))
    )
    overloaded = httpx.Response(
        529, json={"type": "error", "error": {"message": "busy"}}
    )
    provider, sleeps = make_provider([overloaded, ok])
    assert TextDelta("ok") in list(provider.stream([Message.user("hi")], []))
    assert sleeps == [1.0]


def test_bad_key_is_an_auth_error() -> None:
    body = {
        "type": "error",
        "error": {"type": "authentication_error", "message": "invalid x-api-key"},
    }
    provider, _ = make_provider([httpx.Response(401, json=body)])
    with pytest.raises(AuthError, match="invalid x-api-key"):
        list(provider.stream([Message.user("hi")], []))


def test_tool_only_reply_has_no_empty_text_block() -> None:
    call = ToolCall("toolu_1", "list_dir", "{}")
    messages = [
        Message.user("go"),
        Message(role="assistant", content=None, tool_calls=(call,)),
        Message.tool_result("toolu_1", "a.py"),
    ]
    assistant = build_payload("m", messages, [])["messages"][1]["content"]
    assert [block["type"] for block in assistant] == ["tool_use"]
