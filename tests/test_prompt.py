from pathlib import Path

from loopy_code.prompt import (
    BASE_PROMPT,
    MAX_INSTRUCTIONS,
    build_system_prompt,
    read_instructions,
)


def test_without_loopy_md_the_base_prompt_and_context_are_used(root: Path) -> None:
    prompt = build_system_prompt(root, "Linux")
    assert prompt == (
        f"{BASE_PROMPT}\n\nWorking directory: {root}\nOperating system: Linux"
    )


def test_loopy_md_is_appended(root: Path) -> None:
    (root / "LOOPY.md").write_text("# Rules\n\nRun pytest after changes.\n")
    prompt = build_system_prompt(root, "Darwin")
    assert prompt.startswith(BASE_PROMPT)
    assert "Operating system: Darwin" in prompt
    assert prompt.endswith("# Rules\n\nRun pytest after changes.")


def test_empty_loopy_md_is_ignored(root: Path) -> None:
    (root / "LOOPY.md").write_text("  \n")
    assert read_instructions(root) is None


def test_loopy_md_directory_is_ignored(root: Path) -> None:
    (root / "LOOPY.md").mkdir()
    assert read_instructions(root) is None


def test_huge_loopy_md_is_cut(root: Path) -> None:
    (root / "LOOPY.md").write_text("x" * (MAX_INSTRUCTIONS + 100))
    instructions = read_instructions(root)
    assert instructions is not None
    assert len(instructions) == MAX_INSTRUCTIONS
