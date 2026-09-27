import json
from collections.abc import Iterator

import httpx
import pytest

from loopy_code.config import Settings
from loopy_code.errors import (
    APIError,
    AuthError,
    NetworkError,
    RateLimitError,
    ServerError,
    parse_retry_after,
)
from loopy_code.messages import Message, ToolCall
from loopy_code.providers.base import (
    MAX_RETRY_AFTER,
    Completion,
    RetryPolicy,
    TextDelta,
    Usage,
    iter_sse_data,
)
from loopy_code.providers.openai import OpenAIProvider, build_payload, parse_stream
from tests.sse import finish_chunk, sse, text_chunk, tool_chunk

SETTINGS = Settings(model="test-model", base_url="http://api.test/v1/", api_key="k")


def make_client(
    handler: httpx.MockTransport, sleeps: list[float] | None = None
) -> OpenAIProvider:
    delays = [] if sleeps is None else sleeps
    retry = RetryPolicy(sleep=delays.append)
    return OpenAIProvider(SETTINGS, httpx.Client(transport=handler), retry)


def scripted_transport(responses: list[httpx.Response]) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: responses.pop(0))


def test_payload_streams_and_includes_messages() -> None:
    payload = build_payload("m", [Message.user("hi")], [])
    assert payload == {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }


def test_payload_includes_tools_when_given() -> None:
    tool = {"type": "function", "function": {"name": "x", "parameters": {}}}
    payload = build_payload("m", [Message.user("hi")], [tool])
    assert payload["tools"] == [tool]


def test_stream_posts_to_chat_completions_with_auth() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=sse(text_chunk("hi"), finish_chunk()))

    client = make_client(httpx.MockTransport(handler))
    events = list(client.stream([Message.user("hello")], []))

    assert events[0] == TextDelta("hi")
    assert isinstance(events[1], Completion)
    request = seen[0]
    assert str(request.url) == "http://api.test/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer k"
    assert json.loads(request.content)["model"] == "test-model"


def run_with_response(response: httpx.Response) -> None:
    transport = httpx.MockTransport(lambda request: response)
    list(make_client(transport).stream([Message.user("x")], []))


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, AuthError),
        (403, AuthError),
        (429, RateLimitError),
        (500, ServerError),
        (503, ServerError),
        (400, APIError),
    ],
)
def test_http_errors_map_to_error_types(
    status: int, error_type: type[APIError]
) -> None:
    with pytest.raises(error_type) as info:
        run_with_response(httpx.Response(status, json={"error": {"message": "nope"}}))
    assert "nope" in str(info.value)
    assert info.value.status == status


def test_auth_error_points_to_loopy_config() -> None:
    with pytest.raises(AuthError, match="loopy config"):
        run_with_response(httpx.Response(401, text="bad key"))


def test_error_detail_from_string_error_field() -> None:
    with pytest.raises(APIError, match="model not found"):
        run_with_response(httpx.Response(404, json={"error": "model not found"}))


def test_error_detail_from_unexpected_json() -> None:
    with pytest.raises(APIError, match="detail"):
        run_with_response(httpx.Response(422, json={"detail": "x"}))


def test_empty_error_body_uses_reason_phrase() -> None:
    with pytest.raises(APIError, match="Bad Request"):
        run_with_response(httpx.Response(400))


def test_transport_error_becomes_network_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(NetworkError, match="cannot reach"):
        list(make_client(httpx.MockTransport(handler)).stream([], []))


def test_invalid_json_in_stream_is_an_api_error() -> None:
    with pytest.raises(APIError, match="invalid JSON"):
        run_with_response(httpx.Response(200, content=b"data: {oops\n\n"))


def test_rate_limit_is_retried_with_backoff() -> None:
    ok = httpx.Response(200, content=sse(text_chunk("done"), finish_chunk()))
    transport = scripted_transport([httpx.Response(429), httpx.Response(502), ok])
    sleeps: list[float] = []
    events = list(make_client(transport, sleeps).stream([Message.user("x")], []))
    assert events[0] == TextDelta("done")
    assert sleeps == [1.0, 2.0]


def test_retry_after_header_sets_the_delay() -> None:
    ok = httpx.Response(200, content=sse(finish_chunk()))
    limited = httpx.Response(429, headers={"Retry-After": "7"})
    sleeps: list[float] = []
    list(make_client(scripted_transport([limited, ok]), sleeps).stream([], []))
    assert sleeps == [7.0]


def test_gives_up_after_max_retries() -> None:
    transport = scripted_transport([httpx.Response(500) for _ in range(4)])
    sleeps: list[float] = []
    with pytest.raises(ServerError):
        list(make_client(transport, sleeps).stream([Message.user("x")], []))
    assert sleeps == [1.0, 2.0, 4.0]


def test_auth_errors_are_not_retried() -> None:
    transport = scripted_transport([httpx.Response(401)])
    sleeps: list[float] = []
    with pytest.raises(AuthError):
        list(make_client(transport, sleeps).stream([Message.user("x")], []))
    assert sleeps == []


def test_network_errors_are_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, content=sse(finish_chunk()))

    events = list(make_client(httpx.MockTransport(handler)).stream([], []))
    assert isinstance(events[-1], Completion)
    assert calls == 2


def test_no_retry_after_output_started() -> None:
    class BrokenStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield sse(text_chunk("partial"))[: -len(b"data: [DONE]\n\n")]
            raise httpx.ReadError("connection reset")

    responses = [httpx.Response(200, stream=BrokenStream())]
    sleeps: list[float] = []
    client = make_client(scripted_transport(responses), sleeps)
    seen: list[object] = []
    with pytest.raises(NetworkError):
        seen.extend(client.stream([Message.user("x")], []))
    assert seen == [TextDelta("partial")]
    assert sleeps == []


@pytest.mark.parametrize(
    ("header", "expected"),
    [("2.5", 2.5), ("0", 0.0), ("-1", None), ("Wed, 21 Oct 2026 07:28:00 GMT", None)],
)
def test_parse_retry_after(header: str, expected: float | None) -> None:
    assert parse_retry_after(header) == expected


def test_retry_after_is_capped() -> None:
    ok = httpx.Response(200, content=sse(finish_chunk()))
    slow = httpx.Response(503, headers={"Retry-After": "3600"})
    sleeps: list[float] = []
    list(make_client(scripted_transport([slow, ok]), sleeps).stream([], []))
    assert sleeps == [MAX_RETRY_AFTER]


def test_date_retry_after_falls_back_to_backoff() -> None:
    ok = httpx.Response(200, content=sse(finish_chunk()))
    limited = httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 GMT"})
    sleeps: list[float] = []
    list(make_client(scripted_transport([limited, ok]), sleeps).stream([], []))
    assert sleeps == [1.0]


def test_max_retries_zero_fails_right_away() -> None:
    transport = scripted_transport([httpx.Response(429)])
    sleeps: list[float] = []
    retry = RetryPolicy(max_retries=0, sleep=sleeps.append)
    client = OpenAIProvider(SETTINGS, httpx.Client(transport=transport), retry)
    with pytest.raises(RateLimitError):
        list(client.stream([], []))
    assert sleeps == []


def test_backoff_base_is_configurable() -> None:
    transport = scripted_transport([httpx.Response(500) for _ in range(3)])
    sleeps: list[float] = []
    retry = RetryPolicy(max_retries=2, backoff=0.5, sleep=sleeps.append)
    client = OpenAIProvider(SETTINGS, httpx.Client(transport=transport), retry)
    with pytest.raises(ServerError):
        list(client.stream([], []))
    assert sleeps == [0.5, 1.0]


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


def test_usage_is_read_when_the_server_sends_it() -> None:
    body = sse(
        text_chunk("hi"),
        finish_chunk(),
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}},
    )
    final = list(parse_stream(lines(body)))[-1]
    assert isinstance(final, Completion)
    assert final.usage == Usage(input_tokens=12, output_tokens=3)


def test_usage_is_none_when_missing() -> None:
    final = list(parse_stream(lines(sse(text_chunk("hi"), finish_chunk()))))[-1]
    assert isinstance(final, Completion)
    assert final.usage is None
