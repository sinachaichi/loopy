from loopy_code.conversation import Conversation
from loopy_code.messages import Message


def test_for_request_puts_the_system_prompt_first() -> None:
    conversation = Conversation()
    conversation.append(Message.user("hi"))
    messages = conversation.for_request("be brief")
    assert messages == [Message.system("be brief"), Message.user("hi")]


def test_messages_is_a_read_only_view() -> None:
    conversation = Conversation()
    conversation.append(Message.user("hi"))
    view = conversation.messages
    conversation.append(Message.user("again"))
    assert view == (Message.user("hi"),)


def test_rollback_drops_everything_after_the_checkpoint() -> None:
    conversation = Conversation()
    conversation.append(Message.user("keep"))
    checkpoint = conversation.checkpoint()
    conversation.append(Message.user("drop"))
    conversation.append(Message.tool_result("c1", "drop too"))
    conversation.rollback(checkpoint)
    assert conversation.messages == (Message.user("keep"),)


def test_rollback_to_the_current_point_changes_nothing() -> None:
    conversation = Conversation()
    conversation.append(Message.user("x"))
    conversation.rollback(conversation.checkpoint())
    assert len(conversation.messages) == 1


def test_clear() -> None:
    conversation = Conversation()
    conversation.append(Message.user("x"))
    conversation.clear()
    assert conversation.messages == ()
    assert conversation.for_request("s") == [Message.system("s")]
