"""The run_command tool."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from loopy_code.tools.base import (
    Args,
    Tool,
    ToolError,
    ToolResult,
    get_int,
    get_str,
)

DEFAULT_TIMEOUT = 60
MAX_TIMEOUT = 600


@dataclass(frozen=True)
class CommandResult:
    exit_code: int | None
    output: str
    timed_out: bool


def shell_args(command: str, windows: bool) -> str | list[str]:
    if windows:
        # A string, not a list: list2cmdline would escape quotes in a way
        # cmd does not understand. /s strips only the outer quotes.
        return f'cmd.exe /d /s /c "{command}"'
    return ["/bin/sh", "-c", command]


def run_shell(command: str, cwd: Path, timeout: float) -> CommandResult:
    """Run `command`, killing it and its children on timeout or Ctrl+C."""
    process = subprocess.Popen(
        shell_args(command, windows=sys.platform == "win32"),
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        # Own process group, so a kill also reaches what the shell started.
        start_new_session=True,
    )
    try:
        raw, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill(process)
        raw, _ = process.communicate()
        return CommandResult(exit_code=None, output=_decode(raw), timed_out=True)
    except KeyboardInterrupt:
        _kill(process)
        process.wait()
        raise
    return CommandResult(process.returncode, _decode(raw), timed_out=False)


def _kill(process: subprocess.Popen[bytes]) -> None:
    if sys.platform == "win32":
        # kill() would only stop cmd.exe and leave its children running.
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return
    # The group can already be gone if the command exited on its own.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)


def _decode(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")


def run_command_tool(root: Path) -> Tool:
    def run(args: Args) -> ToolResult:
        command = get_str(args, "command")
        timeout = get_int(args, "timeout", DEFAULT_TIMEOUT) or DEFAULT_TIMEOUT
        if not 1 <= timeout <= MAX_TIMEOUT:
            raise ToolError(f"timeout must be between 1 and {MAX_TIMEOUT} seconds")
        result = run_shell(command, root, timeout)
        if result.timed_out:
            output = f"timed out after {timeout}s\n{result.output}"
            return ToolResult(output.rstrip(), is_error=True)
        output = f"exit code {result.exit_code}\n{result.output}"
        return ToolResult(output.rstrip(), is_error=result.exit_code != 0)

    return Tool(
        name="run_command",
        description=(
            "Run a shell command in the project root and return its exit code "
            "and combined stdout and stderr."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {
                    "type": "integer",
                    "description": f"Seconds, default {DEFAULT_TIMEOUT}.",
                    "minimum": 1,
                    "maximum": MAX_TIMEOUT,
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        run=run,
        needs_permission=True,
    )
