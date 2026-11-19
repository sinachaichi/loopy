import re

import loopy_code


def test_version_looks_like_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", loopy_code.__version__)
