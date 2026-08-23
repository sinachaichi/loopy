"""Build the system prompt for a project."""

from __future__ import annotations

from pathlib import Path

INSTRUCTIONS_FILE = "LOOPY.md"
MAX_INSTRUCTIONS = 20_000

BASE_PROMPT = """\
You are loopy, a coding agent that works in the user's project directory.
Use the tools to look at files before you change them. Prefer edit_file
for small changes. Keep answers short and say what you changed."""


def read_instructions(root: Path) -> str | None:
    """Return the project's LOOPY.md, or None if there is none."""
    path = root / INSTRUCTIONS_FILE
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return text[:MAX_INSTRUCTIONS] or None


def build_system_prompt(root: Path, os_name: str) -> str:
    # Without this, models guess paths and use shell syntax for the wrong OS.
    prompt = f"{BASE_PROMPT}\n\nWorking directory: {root}\nOperating system: {os_name}"
    instructions = read_instructions(root)
    if instructions is None:
        return prompt
    return (
        f"{prompt}\n\n"
        f"The project has a {INSTRUCTIONS_FILE} file with instructions from "
        f"the user. Follow them.\n\n{instructions}"
    )
