import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from loopy_code.tools.base import ToolError
from loopy_code.tools.shell import run_command_tool, run_shell, shell_args

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="uses POSIX shell syntax and tools"
)


def test_shell_args_per_platform() -> None:
    assert shell_args("ls -la", windows=False) == ["/bin/sh", "-c", "ls -la"]
    command = 'echo "a b" && dir'
    assert shell_args(command, windows=True) == 'cmd.exe /d /s /c "echo "a b" && dir"'


def test_echo_works_on_every_platform(root: Path) -> None:
    assert run_command_tool(root).run(
        {"command": "echo hello"}
    ).output.splitlines() == [
        "exit code 0",
        "hello",
    ]


@posix_only
def test_runs_in_the_project_root(root: Path) -> None:
    (root / "marker.txt").write_text("")
    tool = run_command_tool(root)
    assert tool.needs_permission
    output = tool.run({"command": "ls"}).output
    assert output.splitlines() == ["exit code 0", "marker.txt"]


@posix_only
def test_nonzero_exit_is_an_error_result_with_stderr(root: Path) -> None:
    result = run_command_tool(root).run({"command": "echo oops >&2; exit 3"})
    assert result.is_error
    assert result.output.splitlines() == ["exit code 3", "oops"]


@posix_only
def test_timeout_kills_the_command(root: Path) -> None:
    started = time.monotonic()
    result = run_shell("echo start; sleep 10", root, timeout=0.5)
    assert time.monotonic() - started < 5
    assert result.timed_out
    assert result.exit_code is None
    assert result.output.strip() == "start"


@posix_only
def test_timeout_is_an_error_result(root: Path) -> None:
    result = run_command_tool(root).run(
        {"command": "echo partial; sleep 5", "timeout": 1}
    )
    assert result.is_error
    assert result.output == "timed out after 1s\npartial"


def test_rejects_out_of_range_timeout(root: Path) -> None:
    with pytest.raises(ToolError, match="between 1 and 600"):
        run_command_tool(root).run({"command": "true", "timeout": 601})


def test_ctrl_c_kills_the_command_and_propagates(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(self: subprocess.Popen[bytes], *args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_shell("sleep 10", root, timeout=30)


@posix_only
def test_invalid_utf8_output_is_replaced(root: Path) -> None:
    result = run_shell(r"printf '\377ok'", root, timeout=10)
    assert result.output == "�ok"
