from pathlib import Path

import pytest

from loopy_code.tools.base import ToolError
from loopy_code.tools.files import (
    MAX_LIST_ENTRIES,
    edit_file_tool,
    list_dir_tool,
    read_file_tool,
    write_file_tool,
)


def test_reads_numbered_lines(root: Path) -> None:
    (root / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    output = read_file_tool(root).run({"path": "a.txt"}).output
    assert output == "     1\tone\n     2\ttwo"


def test_offset_and_limit(root: Path) -> None:
    (root / "a.txt").write_text("\n".join(f"l{i}" for i in range(1, 11)))
    output = read_file_tool(root).run({"path": "a.txt", "offset": 3, "limit": 2}).output
    assert output.splitlines() == [
        "     3\tl3",
        "     4\tl4",
        "... 6 more lines, use offset to read on",
    ]


def test_empty_file(root: Path) -> None:
    (root / "empty.txt").write_text("")
    assert (
        read_file_tool(root).run({"path": "empty.txt"}).output == "empty.txt is empty"
    )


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
    output = tool.run({"path": "src/new.py", "content": "a\nb\n"}).output
    assert output == "created src/new.py (2 lines)"
    assert (root / "src" / "new.py").read_text() == "a\nb\n"


def test_write_overwrites_and_keeps_newlines_as_given(root: Path) -> None:
    (root / "a.txt").write_text("old")
    output = write_file_tool(root).run({"path": "a.txt", "content": "x\r\ny"}).output
    assert output == "overwrote a.txt (2 lines)"
    assert (root / "a.txt").read_bytes() == b"x\r\ny"


def test_write_through_a_symlink_to_outside_is_refused(root: Path) -> None:
    outside = root.parent / "outside"
    outside.mkdir()
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create symlinks here: {exc}")
    with pytest.raises(ToolError, match="outside"):
        write_file_tool(root).run({"path": "link/new.txt", "content": "x"})
    assert not (outside / "new.txt").exists()


def test_write_refuses_directories_and_escapes(root: Path) -> None:
    (root / "sub").mkdir()
    tool = write_file_tool(root)
    with pytest.raises(ToolError, match="is a directory"):
        tool.run({"path": "sub", "content": ""})
    with pytest.raises(ToolError, match="outside"):
        tool.run({"path": "../evil.txt", "content": ""})
    assert not (root.parent / "evil.txt").exists()


def test_write_preview_diffs_against_the_current_file(root: Path) -> None:
    (root / "a.txt").write_text("old\n")
    tool = write_file_tool(root)
    assert tool.preview is not None
    diff = tool.preview({"path": "a.txt", "content": "new\n"})
    assert diff.splitlines()[2:] == ["@@ -1 +1 @@", "-old", "+new"]
    assert (root / "a.txt").read_text() == "old\n"


def test_write_preview_of_a_new_file_is_all_added(root: Path) -> None:
    tool = write_file_tool(root)
    assert tool.preview is not None
    diff = tool.preview({"path": "new.txt", "content": "a\nb\n"})
    assert diff.splitlines()[-2:] == ["+a", "+b"]


def test_edit_preview_shows_the_real_file_lines(root: Path) -> None:
    (root / "a.py").write_text("one\ntwo\nthree\nfour\nfive\n")
    tool = edit_file_tool(root)
    assert tool.preview is not None
    diff = tool.preview({"path": "a.py", "old_string": "four", "new_string": "4"})
    assert "@@ -1,5 +1,5 @@" in diff
    assert (root / "a.py").read_text().count("four") == 1


def test_edit_preview_raises_like_run(root: Path) -> None:
    (root / "a.py").write_text("x\n")
    tool = edit_file_tool(root)
    assert tool.preview is not None
    with pytest.raises(ToolError, match="not found"):
        tool.preview({"path": "a.py", "old_string": "y", "new_string": "z"})


def test_edit_replaces_a_unique_match(root: Path) -> None:
    (root / "a.py").write_text("x = 1\ny = 2\n")
    tool = edit_file_tool(root)
    assert tool.needs_permission
    output = tool.run(
        {"path": "a.py", "old_string": "y = 2", "new_string": "y = 3"}
    ).output
    assert output == "edited a.py (1 replacement)"
    assert (root / "a.py").read_text() == "x = 1\ny = 3\n"


def test_edit_refuses_ambiguous_match(root: Path) -> None:
    (root / "a.py").write_text("x\nx\n")
    with pytest.raises(ToolError, match="matches 2 times"):
        edit_file_tool(root).run({"path": "a.py", "old_string": "x", "new_string": "y"})
    assert (root / "a.py").read_text() == "x\nx\n"


def test_edit_replace_all(root: Path) -> None:
    (root / "a.py").write_text("x\nx\n")
    output = (
        edit_file_tool(root)
        .run(
            {"path": "a.py", "old_string": "x", "new_string": "y", "replace_all": True}
        )
        .output
    )
    assert output == "edited a.py (2 replacements)"
    assert (root / "a.py").read_text() == "y\ny\n"


def test_edit_keeps_crlf_line_endings(root: Path) -> None:
    (root / "a.txt").write_bytes(b"one\r\ntwo\r\n")
    edit_file_tool(root).run({"path": "a.txt", "old_string": "two", "new_string": "2"})
    assert (root / "a.txt").read_bytes() == b"one\r\n2\r\n"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("nope", "x", "not found"),
        ("", "x", "must not be empty"),
        ("same", "same", "are the same"),
    ],
)
def test_edit_errors(root: Path, old: str, new: str, message: str) -> None:
    (root / "a.py").write_text("same\n")
    with pytest.raises(ToolError, match=message):
        edit_file_tool(root).run({"path": "a.py", "old_string": old, "new_string": new})


def test_edit_missing_file(root: Path) -> None:
    with pytest.raises(ToolError, match="does not exist"):
        edit_file_tool(root).run({"path": "x.py", "old_string": "a", "new_string": "b"})


def test_list_dir_marks_directories(root: Path) -> None:
    (root / "b.txt").write_text("")
    (root / "a").mkdir()
    (root / "a" / "inner.txt").write_text("")
    assert list_dir_tool(root).run({}).output == "a/\nb.txt"
    assert list_dir_tool(root).run({"path": "a"}).output == "inner.txt"


def test_list_dir_empty_and_errors(root: Path) -> None:
    (root / "empty").mkdir()
    (root / "f.txt").write_text("")
    tool = list_dir_tool(root)
    assert tool.run({"path": "empty"}).output == "empty is empty"
    with pytest.raises(ToolError, match="not a directory"):
        tool.run({"path": "f.txt"})
    with pytest.raises(ToolError, match="outside"):
        tool.run({"path": ".."})


def test_list_dir_caps_entries(root: Path) -> None:
    for i in range(MAX_LIST_ENTRIES + 3):
        (root / f"f{i:04}.txt").write_text("")
    lines = list_dir_tool(root).run({}).output.splitlines()
    assert len(lines) == MAX_LIST_ENTRIES + 1
    assert lines[-1] == "... 3 more entries"
