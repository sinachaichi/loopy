"""Decide whether a tool that changes things may run."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class PermissionRequest:
    tool: str
    # The path or command, whatever tells the user what is about to happen.
    summary: str


class Permissions:
    def __init__(self, ask: Callable[[PermissionRequest], bool]) -> None:
        self._ask = ask

    def allows(self, request: PermissionRequest) -> bool:
        return self._ask(request)
