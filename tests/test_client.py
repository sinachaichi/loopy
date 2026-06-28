import json

import httpx
import pytest

from loopy_code.client import ChatClient, build_payload
from loopy_code.config import Settings
from loopy_code.errors import (
    APIError,
    AuthError,
    NetworkError,
    RateLimitError,
    ServerError,
)
from loopy_code.messages import Message
from loopy_code.stream import Completion, TextDelta
from tests.sse import finish_chunk, sse, text_chunk

SETTINGS = Settings(model="test-model", base_url="http://api.test/v1/", api_key="k")


def make_client(handler: httpx.MockTransport) -> ChatClient:
    return ChatClient(SETTINGS, httpx.Client(transport=handler))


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
