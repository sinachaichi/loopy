"""Decide whether a tool that changes things may run."""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class PermissionRequest:
    tool: str
    # The path or command, whatever tells the user what is about to happen.
    summary: str


class Answer(enum.Enum):
    YES = "yes"
    NO = "no"
    ALWAYS = "always"


class Permissions:
    """Asks the user, unless the tool was allowed for the whole session.

    With auto_approve (the --yes flag) nothing is asked at all.
    """

    def __init__(
        self,
        ask: Callable[[PermissionRequest], Answer],
        *,
        auto_approve: bool = False,
    ) -> None:
        self._ask = ask
        self._auto_approve = auto_approve
        self._always: set[str] = set()

    def allows(self, request: PermissionRequest) -> bool:
        if self._auto_approve or request.tool in self._always:
            return True
        answer = self._ask(request)
        if answer is Answer.ALWAYS:
            self._always.add(request.tool)
        return answer is not Answer.NO
