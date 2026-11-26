"""The interactive loop: read a line, run a command or send it to the agent."""

from __future__ import annotations

from collections.abc import Callable

from prompt_toolkit import PromptSession

from loopy_code.agent import Agent, Outcome
from loopy_code.errors import LoopyError
from loopy_code.ui import Renderer

HELP = """\
Type a request and press Enter. Commands:
  /help    show this help
  /clear   forget the conversation so far
  /model   show the model, or /model NAME to switch for this session
  /exit    quit (Ctrl+D works too)"""


def is_command(line: str) -> bool:
    """True for "/help", false for "/etc/hosts has a typo" and other paths."""
    name = line.split()[0]
    return name.startswith("/") and "/" not in name[1:]


def prompt_reader() -> Callable[[], str]:
    session: PromptSession[str] = PromptSession()
    return lambda: session.prompt("> ")


class Repl:
    def __init__(
        self, agent: Agent, renderer: Renderer, read_line: Callable[[], str]
    ) -> None:
        self.agent = agent
        self.renderer = renderer
        self._read_line = read_line

    def run(self) -> None:
        while True:
            try:
                line = self._read_line().strip()
            except EOFError:
                return
            except KeyboardInterrupt:
                # Ctrl+C at the prompt only drops the current line.
                continue
            if not line:
                continue
            if is_command(line):
                if not self.handle_command(line):
                    return
            else:
                self.handle_prompt(line)

    def handle_command(self, line: str) -> bool:
        """Run a slash command. Returns False when the session should end."""
        name, *args = line.split()
        if name in ("/exit", "/quit"):
            return False
        if name == "/help":
            self.renderer.info(HELP)
        elif name == "/clear":
            self.agent.conversation.clear()
            self.renderer.info("conversation cleared")
        elif name == "/model":
            self._model(args)
        else:
            self.renderer.error(f"unknown command {name}, see /help")
        return True

    def _model(self, args: list[str]) -> None:
        if not args:
            self.renderer.info(f"model: {self.agent.provider.model}")
        elif len(args) > 1:
            self.renderer.error("usage: /model NAME")
        else:
            self.agent.provider.model = args[0]
            self.renderer.info(f"model set to {args[0]} for this session")

    def handle_prompt(self, line: str) -> None:
        try:
            outcome = self.agent.run(line)
        except KeyboardInterrupt:
            self.renderer.info("interrupted, the request was dropped")
            return
        except LoopyError as exc:
            self.renderer.error(str(exc))
            return
        self.renderer.end_text()
        self.renderer.usage(self.agent.last_usage)
        if outcome is Outcome.STEP_LIMIT:
            self.renderer.info(
                f"stopped after {self.agent.max_steps} steps. "
                "Say 'continue' to let it go on."
            )
