"""Tools that find files and search their contents."""

from __future__ import annotations

from pathlib import Path, PurePath

from loopy_code.tools.base import Args, Tool, ToolError, get_str
from loopy_code.tools.paths import display_path, resolve_inside

MAX_GLOB_RESULTS = 200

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
    def run(args: Args) -> str:
        pattern = get_str(args, "pattern")
        base = resolve_inside(root, get_str(args, "path", "."))
        pure = PurePath(pattern)
        if not pattern or pure.is_absolute() or ".." in pure.parts:
            raise ToolError("pattern must be relative and must not contain '..'")
        if not base.is_dir():
            raise ToolError(f"{display_path(root, base)} is not a directory")
        matches = sorted(
            display_path(root, path)
            for path in base.glob(pattern)
            if path.is_file() and not is_ignored(root, path)
        )
        if not matches:
            return "no files found"
        if len(matches) > MAX_GLOB_RESULTS:
            hidden = len(matches) - MAX_GLOB_RESULTS
            matches = [*matches[:MAX_GLOB_RESULTS], f"... {hidden} more files"]
        return "\n".join(matches)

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
