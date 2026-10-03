"""Run the real CLI over real HTTP against a local fake server."""

import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console

from loopy_code import cli
from loopy_code.config import Prompter
from tests.fake_server import FakeOpenAI, serve
from tests.sse import finish_chunk, text_chunk, tool_chunk


def call(call_id: str, name: str, **args: Any) -> list[dict[str, Any]]:
    arguments = json.dumps(args)
    return [
        tool_chunk(0, "", call_id=call_id, name=name),
        tool_chunk(0, arguments[:5]),
        tool_chunk(0, arguments[5:]),
        finish_chunk("tool_calls"),
    ]


def answer(text: str) -> list[dict[str, Any]]:
    return [text_chunk(text[:4]), text_chunk(text[4:]), finish_chunk()]


def no_repl() -> Callable[[], str]:
    raise AssertionError("these tests only use -p")


def run_cli(
    tmp_path: Path, base_url: str, *argv: str, key: str = "secret"
) -> tuple[int, str]:
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    out = io.StringIO()

    def no_prompt(question: str) -> str:
        raise AssertionError(question)

    env = {"LOOPY_MODEL": "fake", "LOOPY_BASE_URL": base_url, "LOOPY_API_KEY": key}
    with httpx.Client() as http:
        code = cli.run(
            list(argv),
            env=env,
            config_path=tmp_path / "unused.toml",
            prompter=Prompter(ask=no_prompt, ask_secret=no_prompt),
            console=Console(file=out, width=120, color_system=None),
            cwd=project,
            http=http,
            make_reader=no_repl,
        )
    return code, out.getvalue()


def test_full_loop_with_tools_and_confirmations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenAI(
        [
            call("c1", "write_file", path="notes/hello.txt", content="hello\n"),
            call("c2", "run_command", command="echo should-not-run"),
            call("c3", "read_file", path="notes/hello.txt"),
            call("c4", "read_file", path="../outside.txt"),
            answer("All done."),
        ],
        api_key="secret",
    )
    # Approve the write, deny the command.
    monkeypatch.setattr("sys.stdin", io.StringIO("y\nn\n"))
    with serve(fake) as base_url:
        code, output = run_cli(tmp_path, base_url, "-p", "make a note")

    assert code == 0
    project = tmp_path / "project"
    assert (project / "notes" / "hello.txt").read_text() == "hello\n"
    assert "Allow write_file notes/hello.txt?" in output
    assert "Allow run_command echo should-not-run?" in output
    assert output.rstrip().endswith("All done.")

    tool_messages = [m for m in fake.requests[-1]["messages"] if m["role"] == "tool"]
    assert [m["content"] for m in tool_messages] == [
        "created notes/hello.txt (1 lines)",
        "error: the user denied this tool call",
        "     1\thello",
        "error: ../outside.txt is outside the project root",
    ]
    first = fake.requests[0]
    assert first["model"] == "fake"
    assert first["stream"] is True
    assert {t["function"]["name"] for t in first["tools"]} >= {"read_file", "grep"}


def test_bad_api_key_fails_cleanly(tmp_path: Path) -> None:
    fake = FakeOpenAI([], api_key="secret")
    with serve(fake) as base_url:
        code, output = run_cli(tmp_path, base_url, "-p", "hi", key="wrong")
    assert code == 1
    assert "authentication failed (401): invalid api key" in output
    assert "wrong" not in output
