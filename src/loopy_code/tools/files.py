"""Tools that read and change files inside the project."""

from __future__ import annotations

from pathlib import Path

from loopy_code.tools.base import Args, Tool, ToolError, get_int, get_str
from loopy_code.tools.paths import display_path, resolve_inside

DEFAULT_READ_LIMIT = 2000


def read_text(path: Path, shown: str) -> str:
    if not path.exists():
        raise ToolError(f"{shown} does not exist")
    if path.is_dir():
        raise ToolError(f"{shown} is a directory")
    try:
        # newline="" keeps \r\n as it is, so edits can write it back unchanged.
        with path.open(encoding="utf-8", newline="") as handle:
            return handle.read()
    except UnicodeDecodeError:
        raise ToolError(f"{shown} is not a UTF-8 text file") from None


def read_file_tool(root: Path) -> Tool:
    def run(args: Args) -> str:
        shown = get_str(args, "path")
        path = resolve_inside(root, shown)
        offset = get_int(args, "offset", 1) or 1
        limit = get_int(args, "limit", DEFAULT_READ_LIMIT) or DEFAULT_READ_LIMIT
        if offset < 1 or limit < 1:
            raise ToolError("offset and limit must be at least 1")
        lines = read_text(path, shown).splitlines()
        if not lines:
            return f"{display_path(root, path)} is empty"
        selected = lines[offset - 1 : offset - 1 + limit]
        numbered = [f"{offset + i:>6}\t{line}" for i, line in enumerate(selected)]
        rest = len(lines) - (offset - 1 + len(selected))
        if rest > 0:
            numbered.append(f"... {rest} more lines, use offset to read on")
        return "\n".join(numbered)

    return Tool(
        name="read_file",
        description="Read a text file inside the project. Lines are numbered.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to the project root.",
                },
                "offset": {
                    "type": "integer",
                    "description": "First line to read, 1-based.",
                    "minimum": 1,
                },
                "limit": {
                    "type": "integer",
                    "description": "Max number of lines.",
                    "minimum": 1,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        run=run,
    )


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(content)


def write_file_tool(root: Path) -> Tool:
    def run(args: Args) -> str:
        shown = get_str(args, "path")
        content = get_str(args, "content")
        path = resolve_inside(root, shown)
        if path.is_dir():
            raise ToolError(f"{shown} is a directory")
        existed = path.exists()
        write_text(path, content)
        verb = "overwrote" if existed else "created"
        lines = len(content.splitlines())
        return f"{verb} {display_path(root, path)} ({lines} lines)"

    return Tool(
        name="write_file",
        description="Create or overwrite a file with the given content.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to the project root.",
                },
                "content": {"type": "string", "description": "Full file content."},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
        run=run,
        needs_permission=True,
    )
