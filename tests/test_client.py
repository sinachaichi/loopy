from loopy_code.client import build_payload
from loopy_code.messages import Message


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
