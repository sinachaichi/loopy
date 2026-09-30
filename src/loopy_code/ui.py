"""Terminal output with rich: streamed text, tool lines and prompts."""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.text import Text

from loopy_code.diff import unified_diff
from loopy_code.events import AgentEvent, AssistantText, ToolFinished, ToolStarted
from loopy_code.messages import ToolCall
from loopy_code.permissions import Answer, PermissionRequest
from loopy_code.providers.base import Usage
from loopy_code.tools.base import call_summary

MAX_SUMMARY = 80
DIFF_STYLES = (
    ("+++", "bold"),
    ("---", "bold"),
    ("@@", "cyan"),
    ("+", "green"),
    ("-", "red"),
)
ANSWERS = {
    "y": Answer.YES,
    "yes": Answer.YES,
    "n": Answer.NO,
    "no": Answer.NO,
    "a": Answer.ALWAYS,
    "always": Answer.ALWAYS,
}


def parse_args(call: ToolCall) -> dict[str, Any]:
    try:
        args = json.loads(call.arguments)
    except json.JSONDecodeError:
        return {}
    return args if isinstance(args, dict) else {}


def shorten(text: str, limit: int = MAX_SUMMARY) -> str:
    line = " ".join(text.split())
    return line if len(line) <= limit else line[: limit - 3] + "..."


class Renderer:
    """Prints agent events. Pass an instance as the agent's on_event."""

    def __init__(self, console: Console) -> None:
        self.console = console
        self._text_open = False

    def __call__(self, event: AgentEvent) -> None:
        if isinstance(event, AssistantText):
            # Text objects, not markup strings: model output may contain [brackets].
            self.console.print(Text(event.text), end="")
            self._text_open = True
        elif isinstance(event, ToolStarted):
            self.end_text()
            summary = shorten(call_summary(parse_args(event.call)))
            self.console.print(
                Text.assemble(("* ", "cyan"), (event.call.name, "bold"), f"({summary})")
            )
        elif isinstance(event, ToolFinished):
            self.console.print(self._result_line(event))
            if event.call.name == "edit_file" and not event.result.is_error:
                self._print_edit_diff(event.call)

    def end_text(self) -> None:
        """Finish a streamed text line before printing anything else."""
        if self._text_open:
            self.console.print()
            self._text_open = False

    def usage(self, usage: Usage | None) -> None:
        if usage is not None:
            self.info(f"tokens: {usage.input_tokens:,} in, {usage.output_tokens:,} out")

    def info(self, message: str) -> None:
        self.end_text()
        self.console.print(Text(message, style="dim"))

    def error(self, message: str) -> None:
        self.end_text()
        self.console.print(Text(f"error: {message}", style="bold red"))

    def _result_line(self, event: ToolFinished) -> Text:
        lines = event.result.output.splitlines() or [""]
        first = shorten(lines[0])
        more = f" (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
        style = "red" if event.result.is_error else "dim"
        return Text(f"  -> {first}{more}", style=style)

    def _print_edit_diff(self, call: ToolCall) -> None:
        args = parse_args(call)
        old, new = args.get("old_string"), args.get("new_string")
        if isinstance(old, str) and isinstance(new, str):
            diff = unified_diff(old, new, call_summary(args))
            self.console.print(render_diff(diff))


def render_diff(diff: str) -> Text:
    """Color a unified diff line by line."""
    text = Text()
    for line in diff.splitlines():
        style = next((s for prefix, s in DIFF_STYLES if line.startswith(prefix)), "")
        text.append("    " + line + "\n", style=style)
    text.rstrip()
    return text


def ask_permission(console: Console, request: PermissionRequest) -> Answer:
    """Ask on the terminal. Anything that is not a clear answer asks again."""
    prompt = Text.assemble(
        ("Allow ", "yellow"),
        (request.tool, "bold yellow"),
        f" {shorten(request.summary)}? ",
        ("[y]es / [n]o / [a]lways for this session: ", "yellow"),
    )
    while True:
        try:
            reply = console.input(prompt).strip().lower()
        except EOFError:
            return Answer.NO
        if reply in ANSWERS:
            return ANSWERS[reply]
