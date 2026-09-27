"""Helpers to build fake Anthropic Messages API streams."""

import json
from typing import Any


def events(*items: dict[str, Any]) -> bytes:
    lines = [f"event: {item['type']}\ndata: {json.dumps(item)}\n\n" for item in items]
    return "".join(lines).encode()


def message_start(input_tokens: int | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"id": "msg_1", "role": "assistant", "content": []}
    if input_tokens is not None:
        message["usage"] = {"input_tokens": input_tokens, "output_tokens": 1}
    return {"type": "message_start", "message": message}


def text_block(index: int, *pieces: str) -> list[dict[str, Any]]:
    start = {
        "type": "content_block_start",
        "index": index,
        "content_block": {"type": "text", "text": ""},
    }
    deltas = [
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": piece},
        }
        for piece in pieces
    ]
    return [start, *deltas, {"type": "content_block_stop", "index": index}]


def tool_block(
    index: int, tool_id: str, name: str, *json_pieces: str
) -> list[dict[str, Any]]:
    start = {
        "type": "content_block_start",
        "index": index,
        "content_block": {"type": "tool_use", "id": tool_id, "name": name, "input": {}},
    }
    deltas = [
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": piece},
        }
        for piece in json_pieces
    ]
    return [start, *deltas, {"type": "content_block_stop", "index": index}]


def message_end(
    stop_reason: str, output_tokens: int | None = None
) -> list[dict[str, Any]]:
    delta: dict[str, Any] = {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason},
    }
    if output_tokens is not None:
        delta["usage"] = {"output_tokens": output_tokens}
    return [delta, {"type": "message_stop"}]
