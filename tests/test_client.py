import json

import httpx
import pytest

from loopy_code.client import ChatClient, build_payload
from loopy_code.config import Settings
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


def test_stream_raises_on_http_error() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    with pytest.raises(httpx.HTTPStatusError):
        list(make_client(transport).stream([Message.user("x")], []))
