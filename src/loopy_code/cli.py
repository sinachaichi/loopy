"""Command line entry point."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import httpx
from rich.console import Console

from loopy_code import __version__
from loopy_code.agent import Agent, Outcome
from loopy_code.client import ChatClient
from loopy_code.config import (
    Prompter,
    default_config_path,
    ensure_settings,
    reconfigure,
    terminal_prompter,
)
from loopy_code.errors import LoopyError
from loopy_code.permissions import Permissions
from loopy_code.repl import Repl, prompt_reader
from loopy_code.tools import default_tools
from loopy_code.ui import Renderer, ask_permission

# Streaming replies can pause for a long time while the model thinks.
HTTP_TIMEOUT = httpx.Timeout(120.0, connect=10.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loopy",
        description="A small coding agent that works in the current directory.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["config"],
        help="config: set the model, base URL and API key",
    )
    parser.add_argument("-p", "--prompt", help="run one request and exit")
    parser.add_argument("--version", action="version", version=f"loopy {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    with httpx.Client(timeout=HTTP_TIMEOUT) as http:
        return run(
            argv,
            env=os.environ,
            config_path=default_config_path(),
            prompter=terminal_prompter(),
            console=Console(),
            cwd=Path.cwd(),
            http=http,
            make_reader=prompt_reader,
        )


def run(
    argv: Sequence[str] | None,
    *,
    env: Mapping[str, str],
    config_path: Path,
    prompter: Prompter,
    console: Console,
    cwd: Path,
    http: httpx.Client,
    make_reader: Callable[[], Callable[[], str]],
) -> int:
    args = build_parser().parse_args(argv)
    renderer = Renderer(console)
    try:
        if args.command == "config":
            reconfigure(config_path, env, prompter)
            renderer.info(f"saved {config_path}")
            return 0
        settings = ensure_settings(config_path, env, prompter)
    except LoopyError as exc:
        renderer.error(str(exc))
        return 1
    except (EOFError, KeyboardInterrupt):
        renderer.error("setup cancelled")
        return 1

    root = cwd.resolve()
    agent = Agent(
        ChatClient(settings, http),
        default_tools(root),
        Permissions(lambda request: ask_permission(console, request)),
        on_event=renderer,
    )
    if args.prompt is not None:
        return run_once(agent, renderer, args.prompt)
    renderer.info(
        f"loopy {__version__} in {root} using {settings.model}. /help for help."
    )
    # The prompt session is only made here, one-shot mode needs no terminal.
    Repl(agent, renderer, make_reader()).run()
    return 0


def run_once(agent: Agent, renderer: Renderer, prompt: str) -> int:
    try:
        outcome = agent.run(prompt)
    except KeyboardInterrupt:
        renderer.info("interrupted")
        return 130
    except LoopyError as exc:
        renderer.error(str(exc))
        return 1
    renderer.end_text()
    if outcome is Outcome.STEP_LIMIT:
        renderer.info(f"stopped after {agent.max_steps} steps")
        return 1
    return 0
