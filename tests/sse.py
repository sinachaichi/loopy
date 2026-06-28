"""Helpers to build fake streamed responses."""

import json
from typing import Any


def sse(*chunks: dict[str, Any]) -> bytes:
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def text_chunk(text: str) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {"content": text}}]}


def finish_chunk(reason: str = "stop") -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def tool_chunk(
    index: int, arguments: str, call_id: str = "", name: str = ""
) -> dict[str, Any]:
    piece: dict[str, Any] = {"index": index, "function": {"arguments": arguments}}
    if call_id:
        piece["id"] = call_id
        piece["type"] = "function"
    if name:
        piece["function"]["name"] = name
    return {"choices": [{"index": 0, "delta": {"tool_calls": [piece]}}]}
