"""What every provider yields, plus the HTTP and retry code they share."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from loopy_code.errors import (
    APIError,
    NetworkError,
    RateLimitError,
    ServerError,
    error_from_response,
)
from loopy_code.messages import Message, ToolCall

RETRYABLE = (RateLimitError, ServerError, NetworkError)
# Some servers ask for minutes. Waiting that long silently is worse than failing.
MAX_RETRY_AFTER = 60.0


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True)
class Completion:
    message: Message
    finish_reason: str | None
    # Not every server reports token usage.
    usage: Usage | None = None


StreamEvent = TextDelta | Completion


class Provider(Protocol):
    """Streams one assistant reply: TextDelta events, then one Completion.

    Messages and tool schemas come in our own format (OpenAI style). Each
    provider converts them to what its API expects.
    """

    model: str

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> Iterator[StreamEvent]: ...


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    backoff: float = 1.0
    sleep: Callable[[float], None] = time.sleep

    def delay(self, error: Exception, attempt: int) -> float:
        if isinstance(error, APIError) and error.retry_after is not None:
            return min(error.retry_after, MAX_RETRY_AFTER)
        return float(self.backoff * 2**attempt)


def stream_with_retries(
    start: Callable[[], Iterator[StreamEvent]], policy: RetryPolicy
) -> Iterator[StreamEvent]:
    """Run start() again on retryable errors, but only before any output."""
    attempt = 0
    while True:
        started = False
        try:
            for event in start():
                started = True
                yield event
        except RETRYABLE as exc:
            # Once text was shown, a retry would print it twice.
            if started or attempt >= policy.max_retries:
                raise
            policy.sleep(policy.delay(exc, attempt))
            attempt += 1
        else:
            return


def post_sse(
    http: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: Mapping[str, str],
) -> Iterator[str]:
    """POST and yield the response lines, with errors mapped to LoopyError."""
    try:
        with http.stream("POST", url, json=payload, headers=dict(headers)) as response:
            if response.is_error:
                response.read()
                raise error_from_response(response)
            yield from response.iter_lines()
    except httpx.TransportError as exc:
        raise NetworkError(f"cannot reach {url}: {exc}") from exc


def iter_sse_data(lines: Iterable[str]) -> Iterator[str]:
    """Yield the payload of each `data:` line until `[DONE]`."""
    for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            return
        yield data


@dataclass
class PartialToolCall:
    """A tool call while its pieces are still arriving."""

    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)


def finish_tool_calls(calls: dict[int, PartialToolCall]) -> tuple[ToolCall, ...]:
    return tuple(
        ToolCall(
            id=partial.id or f"call_{index}",
            name=partial.name,
            arguments="".join(partial.arguments) or "{}",
        )
        for index, partial in sorted(calls.items())
    )
