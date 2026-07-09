from pathlib import Path

import pytest

from loopy_code.tools.base import ToolError
from loopy_code.tools.search import MAX_GLOB_RESULTS, glob_tool


def make_tree(root: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def test_glob_finds_files_recursively(root: Path) -> None:
    make_tree(root, {"a.py": "", "src/b.py": "", "src/c.txt": "", "src/d/e.py": ""})
    output = glob_tool(root).run({"pattern": "**/*.py"})
    assert output.splitlines() == ["a.py", "src/b.py", "src/d/e.py"]


def test_glob_from_a_sub_path(root: Path) -> None:
    make_tree(root, {"a.py": "", "src/b.py": ""})
    assert glob_tool(root).run({"pattern": "*.py", "path": "src"}) == "src/b.py"


def test_glob_skips_ignored_dirs(root: Path) -> None:
    make_tree(root, {"a.py": "", ".venv/lib/x.py": "", "node_modules/y.py": ""})
    assert glob_tool(root).run({"pattern": "**/*.py"}) == "a.py"


def test_glob_no_match(root: Path) -> None:
    assert glob_tool(root).run({"pattern": "*.rs"}) == "no files found"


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
    lines = glob_tool(root).run({"pattern": "*.py"}).splitlines()
    assert lines[-1] == "... 2 more files"
