import loopy_code


def test_version_is_a_string() -> None:
    assert isinstance(loopy_code.__version__, str)
    assert loopy_code.__version__.startswith("0.")
