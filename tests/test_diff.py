from loopy_code.diff import unified_diff


def test_unified_diff_has_headers_and_changes() -> None:
    diff = unified_diff("a\nb\nc\n", "a\nB\nc\n", "x.py")
    assert diff.splitlines() == [
        "--- a/x.py",
        "+++ b/x.py",
        "@@ -1,3 +1,3 @@",
        " a",
        "-b",
        "+B",
        " c",
    ]


def test_no_changes_gives_empty_diff() -> None:
    assert unified_diff("same", "same", "x.py") == ""
