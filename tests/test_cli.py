import io
import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from loopy_code import __version__, cli
from loopy_code.config import Prompter, Settings, load_settings, save_settings
from tests.anthropic_sse import events, message_end, text_block
from tests.sse import finish_chunk, sse, text_chunk, tool_chunk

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
    answers = ["", "my-model", "http://localhost:9/v1"]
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
    # rich wraps the start line when the project path is long, as it is
    # in the Windows temp folder, so compare without line breaks.
    output = " ".join(harness.out.getvalue().split())
    assert "using test-model (openai)" in output
    assert "answer" in output


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        cli.build_parser().parse_args(["--version"])
    assert info.value.code == 0
    assert capsys.readouterr().out.strip() == f"loopy {__version__}"


def write_call_response(path: str) -> httpx.Response:
    arguments = json.dumps({"path": path, "content": "x"})
    chunk = tool_chunk(0, arguments, call_id="c1", name="write_file")
    return httpx.Response(200, content=sse(chunk, finish_chunk("tool_calls")))


def test_yes_flag_skips_permission_prompts(tmp_path: Path) -> None:
    harness = Harness(tmp_path, [write_call_response("out.txt"), ok_response("done")])
    save_settings(harness.config_path, SETTINGS)
    assert harness.run("-p", "write it", "--yes") == 0
    assert (harness.cwd / "out.txt").read_text() == "x"


def test_max_steps_flag_limits_the_run(tmp_path: Path) -> None:
    harness = Harness(tmp_path, [write_call_response("a.txt")])
    save_settings(harness.config_path, SETTINGS)
    assert harness.run("-p", "go", "-y", "--max-steps", "1") == 1
    assert "stopped after 1 steps" in harness.out.getvalue()


def test_repl_warns_when_yes_is_on(tmp_path: Path) -> None:
    harness = Harness(tmp_path, [])
    save_settings(harness.config_path, SETTINGS)
    lines = ["/exit"]
    assert harness.run("--yes", make_reader=lambda: lambda: lines.pop(0)) == 0
    assert "--yes is on" in harness.out.getvalue()


@pytest.mark.parametrize("value", ["0", "abc"])
def test_max_steps_must_be_a_positive_number(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--max-steps", value])
    assert "--max-steps" in capsys.readouterr().err


def test_loopy_md_goes_into_the_system_prompt(tmp_path: Path) -> None:
    seen: list[dict[str, object]] = []
    harness = Harness(tmp_path, [])
    save_settings(harness.config_path, SETTINGS)
    (harness.cwd / "LOOPY.md").write_text("Use tabs.")

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return ok_response("ok")

    harness.responses = []
    transport = httpx.MockTransport(reply)
    lines = ["hi", "/exit"]
    cli.run(
        [],
        env={},
        config_path=harness.config_path,
        prompter=harness.prompter,
        console=Console(file=harness.out, width=120, color_system=None),
        cwd=harness.cwd,
        http=httpx.Client(transport=transport),
        make_reader=lambda: lambda: lines.pop(0),
    )
    messages = seen[0]["messages"]
    assert isinstance(messages, list)
    assert "Use tabs." in messages[0]["content"]
    assert "using instructions from LOOPY.md" in harness.out.getvalue()


def test_anthropic_provider_is_used_when_configured(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    body = events(*text_block(0, "hi from claude"), *message_end("end_turn"))

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=body)

    harness = Harness(tmp_path, [])
    settings = Settings("claude-x", "http://claude.test", "k", provider="anthropic")
    save_settings(harness.config_path, settings)
    code = cli.run(
        ["-p", "hi"],
        env={},
        config_path=harness.config_path,
        prompter=harness.prompter,
        console=Console(file=harness.out, width=120, color_system=None),
        cwd=harness.cwd,
        http=httpx.Client(transport=httpx.MockTransport(reply)),
        make_reader=no_reader,
    )
    assert code == 0
    assert str(seen[0].url) == "http://claude.test/v1/messages"
    assert harness.out.getvalue() == "hi from claude\n"


def test_one_shot_prints_usage_when_reported(tmp_path: Path) -> None:
    usage = {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
    body = sse(text_chunk("hi"), finish_chunk(), usage)
    harness = Harness(tmp_path, [httpx.Response(200, content=body)])
    save_settings(harness.config_path, SETTINGS)
    assert harness.run("-p", "hi") == 0
    assert harness.out.getvalue() == "hi\ntokens: 7 in, 2 out\n"
