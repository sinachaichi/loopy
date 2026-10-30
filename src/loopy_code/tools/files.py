"""Tools that read and change files inside the project."""

from __future__ import annotations

from pathlib import Path

from loopy_code.diff import unified_diff
from loopy_code.tools.base import (
    Args,
    Tool,
    ToolError,
    ToolResult,
    get_bool,
    get_int,
    get_str,
)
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
    def run(args: Args) -> ToolResult:
        shown = get_str(args, "path")
        path = resolve_inside(root, shown)
        offset = get_int(args, "offset", 1) or 1
        limit = get_int(args, "limit", DEFAULT_READ_LIMIT) or DEFAULT_READ_LIMIT
        if offset < 1 or limit < 1:
            raise ToolError("offset and limit must be at least 1")
        lines = read_text(path, shown).splitlines()
        if not lines:
            return ToolResult(f"{display_path(root, path)} is empty")
        selected = lines[offset - 1 : offset - 1 + limit]
        numbered = [f"{offset + i:>6}\t{line}" for i, line in enumerate(selected)]
        rest = len(lines) - (offset - 1 + len(selected))
        if rest > 0:
            numbered.append(f"... {rest} more lines, use offset to read on")
        return ToolResult("\n".join(numbered))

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
    def run(args: Args) -> ToolResult:
        path, content = _write_target(root, args)
        existed = path.exists()
        write_text(path, content)
        verb = "overwrote" if existed else "created"
        lines = len(content.splitlines())
        return ToolResult(f"{verb} {display_path(root, path)} ({lines} lines)")

    def preview(args: Args) -> str:
        path, content = _write_target(root, args)
        old = read_text(path, display_path(root, path)) if path.exists() else ""
        return unified_diff(old, content, display_path(root, path))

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
        preview=preview,
        needs_permission=True,
    )


def _write_target(root: Path, args: Args) -> tuple[Path, str]:
    shown = get_str(args, "path")
    content = get_str(args, "content")
    path = resolve_inside(root, shown)
    if path.is_dir():
        raise ToolError(f"{shown} is a directory")
    return path, content


def _planned_edit(root: Path, args: Args) -> tuple[Path, str, str, int]:
    """Check an edit and return (path, old content, new content, matches)."""
    shown = get_str(args, "path")
    old = get_str(args, "old_string")
    new = get_str(args, "new_string")
    replace_all = get_bool(args, "replace_all")
    path = resolve_inside(root, shown)
    if not old:
        raise ToolError("old_string must not be empty, use write_file instead")
    if old == new:
        raise ToolError("old_string and new_string are the same")
    content = read_text(path, shown)
    count = content.count(old)
    if count == 0:
        raise ToolError(f"old_string not found in {shown}")
    if count > 1 and not replace_all:
        raise ToolError(
            f"old_string matches {count} times in {shown}. "
            "Add more context to make it unique or set replace_all."
        )
    return path, content, content.replace(old, new), count


def edit_file_tool(root: Path) -> Tool:
    def run(args: Args) -> ToolResult:
        path, _, updated, count = _planned_edit(root, args)
        write_text(path, updated)
        noun = "replacement" if count == 1 else "replacements"
        return ToolResult(f"edited {display_path(root, path)} ({count} {noun})")

    def preview(args: Args) -> str:
        path, content, updated, _ = _planned_edit(root, args)
        return unified_diff(content, updated, display_path(root, path))

    return Tool(
        name="edit_file",
        description=(
            "Replace an exact string in a file. old_string must match once "
            "unless replace_all is true. Read the file first."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_string": {
                    "type": "string",
                    "description": "Exact text to replace, including whitespace.",
                },
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean", "default": False},
            },
            "required": ["path", "old_string", "new_string"],
            "additionalProperties": False,
        },
        run=run,
        preview=preview,
        needs_permission=True,
    )


MAX_LIST_ENTRIES = 500


def list_dir_tool(root: Path) -> Tool:
    def run(args: Args) -> ToolResult:
        shown = get_str(args, "path", ".")
        path = resolve_inside(root, shown)
        if not path.is_dir():
            raise ToolError(f"{shown} is not a directory")
        entries = sorted(path.iterdir(), key=lambda entry: entry.name)
        names = [entry.name + ("/" if entry.is_dir() else "") for entry in entries]
        if not names:
            return ToolResult(f"{display_path(root, path)} is empty")
        if len(names) > MAX_LIST_ENTRIES:
            hidden = len(names) - MAX_LIST_ENTRIES
            names = [*names[:MAX_LIST_ENTRIES], f"... {hidden} more entries"]
        return ToolResult("\n".join(names))

    return Tool(
        name="list_dir",
        description="List entries of a directory. Directories end with a slash.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string", "default": "."}},
            "required": [],
            "additionalProperties": False,
        },
        run=run,
    )
