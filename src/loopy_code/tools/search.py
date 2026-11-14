"""Tools that find files and search their contents."""

from __future__ import annotations

import fnmatch
import os
import re
from collections.abc import Iterator
from pathlib import Path, PurePath

from loopy_code.tools.base import (
    Args,
    Tool,
    ToolError,
    ToolResult,
    get_bool,
    get_str,
)
from loopy_code.tools.paths import display_path, resolve_inside

MAX_GLOB_RESULTS = 200
MAX_GREP_MATCHES = 200
MAX_LINE_LENGTH = 300
# Same check as git and grep: a NUL byte near the start means binary.
BINARY_SNIFF_BYTES = 8192

# Folders that are big, generated, or both. Searching them is slow and noisy.
IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".tox",
    }
)


def is_ignored(root: Path, path: Path) -> bool:
    return any(part in IGNORED_DIRS for part in path.relative_to(root).parts)


def glob_tool(root: Path) -> Tool:
    def run(args: Args) -> ToolResult:
        pattern = get_str(args, "pattern")
        base = resolve_inside(root, get_str(args, "path", "."))
        pure = PurePath(pattern)
        # anchor, not is_absolute(): on Windows "/etc/*" has no drive and is
        # not absolute, but glob still refuses it.
        if not pattern or pure.anchor or ".." in pure.parts:
            raise ToolError("pattern must be relative and must not contain '..'")
        if not base.is_dir():
            raise ToolError(f"{display_path(root, base)} is not a directory")
        matches = sorted(
            display_path(root, path)
            for path in base.glob(pattern)
            if path.is_file() and not is_ignored(root, path)
        )
        if not matches:
            return ToolResult("no files found")
        if len(matches) > MAX_GLOB_RESULTS:
            hidden = len(matches) - MAX_GLOB_RESULTS
            matches = [*matches[:MAX_GLOB_RESULTS], f"... {hidden} more files"]
        return ToolResult("\n".join(matches))

    return Tool(
        name="glob",
        description="Find files matching a glob pattern like src/**/*.py.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string", "default": "."},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
        run=run,
    )


def iter_files(root: Path, base: Path) -> Iterator[Path]:
    if base.is_file():
        yield base
        return
    for folder, dirs, files in os.walk(base):
        # Pruning in place stops os.walk from going into ignored folders.
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        for name in sorted(files):
            yield Path(folder) / name


def grep_tool(root: Path) -> Tool:
    def run(args: Args) -> ToolResult:
        flags = re.IGNORECASE if get_bool(args, "ignore_case") else 0
        try:
            regex = re.compile(get_str(args, "pattern"), flags)
        except re.error as exc:
            raise ToolError(f"invalid regular expression: {exc}") from None
        base = resolve_inside(root, get_str(args, "path", "."))
        if not base.exists():
            raise ToolError(f"{display_path(root, base)} does not exist")
        include = get_str(args, "include", "*")
        matches: list[str] = []
        for path in iter_files(root, base):
            if not fnmatch.fnmatch(path.name, include):
                continue
            matches.extend(_grep_file(root, path, regex))
            if len(matches) >= MAX_GREP_MATCHES:
                matches = matches[:MAX_GREP_MATCHES]
                matches.append(f"stopped after {MAX_GREP_MATCHES} matches")
                break
        return ToolResult("\n".join(matches) if matches else "no matches")

    return Tool(
        name="grep",
        description="Search file contents with a Python regular expression.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string", "default": "."},
                "include": {
                    "type": "string",
                    "description": "Glob filter for file names, e.g. *.py",
                },
                "ignore_case": {"type": "boolean", "default": False},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
        run=run,
    )


def _grep_file(root: Path, path: Path, regex: re.Pattern[str]) -> list[str]:
    # os.walk does not follow folder links, but file links are listed.
    real = path.resolve()
    if real != root and root not in real.parents:
        return []
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    if b"\0" in raw[:BINARY_SNIFF_BYTES]:
        return []
    text = raw.decode("utf-8", errors="replace")
    shown = display_path(root, path)
    return [
        f"{shown}:{number}: {line[:MAX_LINE_LENGTH]}"
        for number, line in enumerate(text.splitlines(), 1)
        if regex.search(line)
    ]
