from loopy_code.truncate import truncate


def test_short_text_is_unchanged() -> None:
    assert truncate("abc", limit=3) == "abc"


def test_long_text_keeps_head_and_tail() -> None:
    text = "A" * 10 + "B" * 10 + "C" * 10
    assert truncate(text, limit=10) == "AAAAA\n[... 20 characters cut ...]\nCCCCC"


def test_odd_limit_gives_the_extra_char_to_the_tail() -> None:
    assert truncate("abcdefghij", limit=3) == "a\n[... 7 characters cut ...]\nij"
