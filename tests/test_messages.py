from loopy_code.messages import Message, ToolCall


def test_user_message_to_api() -> None:
    assert Message.user("hi").to_api() == {"role": "user", "content": "hi"}


def test_system_message_to_api() -> None:
    assert Message.system("be brief").to_api() == {
        "role": "system",
        "content": "be brief",
    }


def test_assistant_message_with_tool_calls() -> None:
    call = ToolCall(id="call_1", name="read_file", arguments='{"path": "a.py"}')
    message = Message(role="assistant", content=None, tool_calls=(call,))
    assert message.to_api() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
            }
        ],
    }


def test_tool_result_message() -> None:
    assert Message.tool_result("call_1", "ok").to_api() == {
        "role": "tool",
        "content": "ok",
        "tool_call_id": "call_1",
    }
