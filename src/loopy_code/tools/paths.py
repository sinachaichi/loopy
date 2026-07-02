"""Keep every path the model gives us inside the project root."""

from __future__ import annotations

import os
from pathlib import Path

from loopy_code.tools.base import ToolError


def resolve_inside(root: Path, path: str) -> Path:
    """Return the absolute path for `path`, or raise if it leaves `root`.

    `root` must already be absolute and resolved.
    """
    if not path:
        raise ToolError("path must not be empty")
    candidate = Path(os.path.normpath(root / path))
    if candidate != root and root not in candidate.parents:
        raise ToolError(f"{path} is outside the project root")
    return candidate


def display_path(root: Path, path: Path) -> str:
    """Path relative to the root with forward slashes, for output."""
    relative = path.relative_to(root).as_posix()
    return relative or "."
