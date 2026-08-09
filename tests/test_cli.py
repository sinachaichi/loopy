import io
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from loopy_code import __version__, cli
from loopy_code.config import Prompter, Settings, load_settings, save_settings
from tests.sse import finish_chunk, sse, text_chunk

SETTINGS = Settings("test-model", "http://api.test/v1", "k")


def no_prompt(question: str) -> str:
    raise AssertionError(f"unexpected question: {question}")


def no_reader() -> Callable[[], str]:
    raise AssertionError("REPL should not start")


class Harness:
    def __init__(self, tmp_path: Path, responses: list[httpx.Response]) -> None:
        self.config_path = tmp_path / "config" / "config.toml"
        self.cwd = tmp_path / "project"
        self.cwd.mkdir()
        self.out = io.StringIO()
        self.responses = responses
        self.prompter = Prompter(ask=no_prompt, ask_secret=no_prompt)

    def run(
        self,
        *argv: str,
        make_reader: Callable[[], Callable[[], str]] = no_reader,
    ) -> int:
        transport = httpx.MockTransport(lambda request: self.responses.pop(0))
        return cli.run(
            list(argv),
            env={},
            config_path=self.config_path,
            prompter=self.prompter,
            console=Console(file=self.out, width=120, color_system=None),
            cwd=self.cwd,
            http=httpx.Client(transport=transport),
            make_reader=make_reader,
        )


def ok_response(text: str) -> httpx.Response:
    return httpx.Response(200, content=sse(text_chunk(text), finish_chunk()))


def test_one_shot_prints_the_answer(tmp_path: Path) -> None:
    harness = Harness(tmp_path, [ok_response("hello from the model")])
    save_settings(harness.config_path, SETTINGS)
    assert harness.run("-p", "say hi") == 0
    assert harness.out.getvalue() == "hello from the model\n"


def test_one_shot_api_error_exits_with_1(tmp_path: Path) -> None:
    harness = Harness(tmp_path, [httpx.Response(401, json={"error": "bad key"})])
    save_settings(harness.config_path, SETTINGS)
    assert harness.run("-p", "hi") == 1
    assert "authentication failed" in harness.out.getvalue()


def test_first_run_asks_and_saves(tmp_path: Path) -> None:
    harness = Harness(tmp_path, [ok_response("ok")])
    answers = ["my-model", "http://localhost:9/v1"]
    harness.prompter = Prompter(ask=lambda q: answers.pop(0), ask_secret=lambda q: "s")
    assert harness.run("-p", "hi") == 0
    assert load_settings(harness.config_path, {}) == Settings(
        "my-model", "http://localhost:9/v1", "s"
    )


def test_setup_cancelled(tmp_path: Path) -> None:
    harness = Harness(tmp_path, [])

    def cancel(question: str) -> str:
        raise EOFError

    harness.prompter = Prompter(ask=cancel, ask_secret=cancel)
    assert harness.run() == 1
    assert "setup cancelled" in harness.out.getvalue()


def test_config_command_saves_and_exits(tmp_path: Path) -> None:
    harness = Harness(tmp_path, [])
    save_settings(harness.config_path, SETTINGS)
    harness.prompter = Prompter(ask=lambda q: "", ask_secret=lambda q: "new-key")
    assert harness.run("config") == 0
    assert load_settings(harness.config_path, {}) == Settings(
        "test-model", "http://api.test/v1", "new-key"
    )
    assert "saved" in harness.out.getvalue()


def test_broken_config_file_is_reported(tmp_path: Path) -> None:
    harness = Harness(tmp_path, [])
    harness.config_path.parent.mkdir(parents=True)
    harness.config_path.write_text("model = = 1")
    assert harness.run("-p", "hi") == 1
    assert "cannot read" in harness.out.getvalue()


def test_repl_mode_starts_the_reader(tmp_path: Path) -> None:
    harness = Harness(tmp_path, [ok_response("answer")])
    save_settings(harness.config_path, SETTINGS)
    lines = ["question", "/exit"]
    assert harness.run(make_reader=lambda: lambda: lines.pop(0)) == 0
    output = harness.out.getvalue()
    assert "using test-model" in output
    assert "answer" in output


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        cli.build_parser().parse_args(["--version"])
    assert info.value.code == 0
    assert capsys.readouterr().out.strip() == f"loopy {__version__}"
