"""Tools the model can call."""

from __future__ import annotations

from pathlib import Path

from loopy_code.tools.base import ToolRegistry
from loopy_code.tools.files import (
    edit_file_tool,
    list_dir_tool,
    read_file_tool,
    write_file_tool,
)
from loopy_code.tools.search import glob_tool, grep_tool
from loopy_code.tools.shell import run_command_tool


def default_tools(root: Path) -> ToolRegistry:
    return ToolRegistry(
        [
            read_file_tool(root),
            write_file_tool(root),
            edit_file_tool(root),
            list_dir_tool(root),
            glob_tool(root),
            grep_tool(root),
            run_command_tool(root),
        ]
    )
