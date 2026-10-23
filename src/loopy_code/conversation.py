"""The messages of one session, without the system prompt."""

from __future__ import annotations

from loopy_code.messages import Message


class Conversation:
    def __init__(self) -> None:
        self._messages: list[Message] = []

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    def append(self, message: Message) -> None:
        self._messages.append(message)

    def clear(self) -> None:
        self._messages.clear()

    def checkpoint(self) -> int:
        """A marker to pass to rollback() later."""
        return len(self._messages)

    def rollback(self, checkpoint: int) -> None:
        """Forget every message added after the checkpoint."""
        del self._messages[checkpoint:]

    def for_request(self, system_prompt: str) -> list[Message]:
        return [Message.system(system_prompt), *self._messages]
