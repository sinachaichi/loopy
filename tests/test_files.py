from pathlib import Path

import pytest

from loopy_code.tools.base import ToolError
from loopy_code.tools.files import read_file_tool, write_file_tool


def test_reads_numbered_lines(root: Path) -> None:
    (root / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    output = read_file_tool(root).run({"path": "a.txt"})
    assert output == "     1\tone\n     2\ttwo"


def test_offset_and_limit(root: Path) -> None:
    (root / "a.txt").write_text("\n".join(f"l{i}" for i in range(1, 11)))
    output = read_file_tool(root).run({"path": "a.txt", "offset": 3, "limit": 2})
    assert output.splitlines() == [
        "     3\tl3",
        "     4\tl4",
        "... 6 more lines, use offset to read on",
    ]


def test_empty_file(root: Path) -> None:
    (root / "empty.txt").write_text("")
    assert read_file_tool(root).run({"path": "empty.txt"}) == "empty.txt is empty"


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("missing.txt", "does not exist"),
        ("sub", "is a directory"),
        ("bin.dat", "not a UTF-8 text file"),
        ("../outside.txt", "outside the project root"),
    ],
)
def test_read_errors(root: Path, path: str, message: str) -> None:
    (root / "sub").mkdir()
    (root / "bin.dat").write_bytes(b"\xff\xfe\x00\x81")
    with pytest.raises(ToolError, match=message):
        read_file_tool(root).run({"path": path})


def test_rejects_bad_offset(root: Path) -> None:
    (root / "a.txt").write_text("x")
    with pytest.raises(ToolError, match="at least 1"):
        read_file_tool(root).run({"path": "a.txt", "offset": -2})


def test_write_creates_parent_dirs(root: Path) -> None:
    tool = write_file_tool(root)
    assert tool.needs_permission
    output = tool.run({"path": "src/new.py", "content": "a\nb\n"})
    assert output == "created src/new.py (2 lines)"
    assert (root / "src" / "new.py").read_text() == "a\nb\n"


def test_write_overwrites_and_keeps_newlines_as_given(root: Path) -> None:
    (root / "a.txt").write_text("old")
    output = write_file_tool(root).run({"path": "a.txt", "content": "x\r\ny"})
    assert output == "overwrote a.txt (2 lines)"
    assert (root / "a.txt").read_bytes() == b"x\r\ny"


def test_write_refuses_directories_and_escapes(root: Path) -> None:
    (root / "sub").mkdir()
    tool = write_file_tool(root)
    with pytest.raises(ToolError, match="is a directory"):
        tool.run({"path": "sub", "content": ""})
    with pytest.raises(ToolError, match="outside"):
        tool.run({"path": "../evil.txt", "content": ""})
    assert not (root.parent / "evil.txt").exists()
