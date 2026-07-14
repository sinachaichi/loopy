"""Keep long tool output from filling the model's context."""

from __future__ import annotations

DEFAULT_LIMIT = 20_000


def truncate(text: str, limit: int = DEFAULT_LIMIT) -> str:
    """Keep the start and the end, which is where errors and summaries are."""
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n[... {cut} characters cut ...]\n{text[-tail:]}"
