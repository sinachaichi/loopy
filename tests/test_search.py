from pathlib import Path

import pytest

from loopy_code.tools.base import ToolError
from loopy_code.tools.search import (
    MAX_GLOB_RESULTS,
    MAX_GREP_MATCHES,
    glob_tool,
    grep_tool,
)


def make_tree(root: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def test_glob_finds_files_recursively(root: Path) -> None:
    make_tree(root, {"a.py": "", "src/b.py": "", "src/c.txt": "", "src/d/e.py": ""})
    output = glob_tool(root).run({"pattern": "**/*.py"}).output
    assert output.splitlines() == ["a.py", "src/b.py", "src/d/e.py"]


def test_glob_from_a_sub_path(root: Path) -> None:
    make_tree(root, {"a.py": "", "src/b.py": ""})
    assert glob_tool(root).run({"pattern": "*.py", "path": "src"}).output == "src/b.py"


def test_glob_skips_ignored_dirs(root: Path) -> None:
    make_tree(root, {"a.py": "", ".venv/lib/x.py": "", "node_modules/y.py": ""})
    assert glob_tool(root).run({"pattern": "**/*.py"}).output == "a.py"


def test_glob_no_match(root: Path) -> None:
    assert glob_tool(root).run({"pattern": "*.rs"}).output == "no files found"


@pytest.mark.parametrize("pattern", ["../*", "/etc/*", "", "a/../../*"])
def test_glob_rejects_escaping_patterns(root: Path, pattern: str) -> None:
    with pytest.raises(ToolError, match="must be relative"):
        glob_tool(root).run({"pattern": pattern})


def test_glob_path_must_be_a_directory(root: Path) -> None:
    make_tree(root, {"a.py": ""})
    with pytest.raises(ToolError, match="not a directory"):
        glob_tool(root).run({"pattern": "*", "path": "a.py"})


def test_glob_caps_results(root: Path) -> None:
    make_tree(root, {f"f{i:04}.py": "" for i in range(MAX_GLOB_RESULTS + 2)})
    lines = glob_tool(root).run({"pattern": "*.py"}).output.splitlines()
    assert lines[-1] == "... 2 more files"


def test_grep_reports_path_line_and_text(root: Path) -> None:
    make_tree(root, {"a.py": "import os\nx = 1\n", "src/b.py": "def x():\n"})
    output = grep_tool(root).run({"pattern": r"\bx\b"}).output
    assert output.splitlines() == ["a.py:2: x = 1", "src/b.py:1: def x():"]


def test_grep_include_filter_and_ignore_case(root: Path) -> None:
    make_tree(root, {"a.py": "TODO one\n", "b.md": "todo two\n"})
    tool = grep_tool(root)
    assert tool.run({"pattern": "todo", "include": "*.md"}).output == "b.md:1: todo two"
    output = tool.run({"pattern": "todo", "ignore_case": True}).output
    assert output.splitlines() == ["a.py:1: TODO one", "b.md:1: todo two"]


def test_grep_single_file_and_ignored_dirs(root: Path) -> None:
    make_tree(root, {"a.py": "hit\n", ".git/config": "hit\n"})
    assert grep_tool(root).run({"pattern": "hit"}).output == "a.py:1: hit"
    assert (
        grep_tool(root).run({"pattern": "hit", "path": "a.py"}).output == "a.py:1: hit"
    )


def test_grep_skips_file_links_to_outside(root: Path) -> None:
    secret = root.parent / "secret.txt"
    secret.write_text("password=hunter2\n")
    make_tree(root, {"a.txt": "password=dev\n"})
    try:
        (root / "link.txt").symlink_to(secret)
    except OSError as exc:
        pytest.skip(f"cannot create symlinks here: {exc}")
    assert (
        grep_tool(root).run({"pattern": "password"}).output == "a.txt:1: password=dev"
    )


def test_grep_skips_binary_files(root: Path) -> None:
    make_tree(root, {"a.py": "needle\n"})
    (root / "image.png").write_bytes(b"\x89PNG\r\n\x00\x00needle\xff\n")
    assert grep_tool(root).run({"pattern": "needle"}).output == "a.py:1: needle"


def test_grep_still_reads_latin1_text(root: Path) -> None:
    (root / "old.txt").write_bytes(b"caf\xe9 needle\n")
    output = grep_tool(root).run({"pattern": "needle"}).output
    assert output == "old.txt:1: caf\ufffd needle"


def test_grep_no_matches(root: Path) -> None:
    make_tree(root, {"a.py": "x\n"})
    assert grep_tool(root).run({"pattern": "zzz"}).output == "no matches"


def test_grep_errors(root: Path) -> None:
    with pytest.raises(ToolError, match="invalid regular expression"):
        grep_tool(root).run({"pattern": "("})
    with pytest.raises(ToolError, match="does not exist"):
        grep_tool(root).run({"pattern": "x", "path": "missing"})
    with pytest.raises(ToolError, match="outside"):
        grep_tool(root).run({"pattern": "x", "path": "../"})


def test_grep_stops_at_match_limit(root: Path) -> None:
    make_tree(root, {"a.txt": "hit\n" * (MAX_GREP_MATCHES + 10)})
    lines = grep_tool(root).run({"pattern": "hit"}).output.splitlines()
    assert len(lines) == MAX_GREP_MATCHES + 1
    assert lines[-1] == f"stopped after {MAX_GREP_MATCHES} matches"
