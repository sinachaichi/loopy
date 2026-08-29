from pathlib import Path

import pytest

from loopy_code.tools.base import ToolError
from loopy_code.tools.paths import display_path, resolve_inside


@pytest.mark.parametrize("path", ["a.py", "src/a.py", "./src/../a.py", "."])
def test_paths_inside_the_root_are_allowed(root: Path, path: str) -> None:
    resolved = resolve_inside(root, path)
    assert resolved == root or root in resolved.parents


@pytest.mark.parametrize("path", ["..", "../x", "src/../../x", "a/../../.."])
def test_parent_escapes_are_rejected(root: Path, path: str) -> None:
    with pytest.raises(ToolError, match="outside the project root"):
        resolve_inside(root, path)


def test_absolute_path_outside_is_rejected(root: Path) -> None:
    outside = root.parent / "elsewhere.txt"
    with pytest.raises(ToolError, match="outside"):
        resolve_inside(root, str(outside))


def test_absolute_path_inside_is_allowed(root: Path) -> None:
    assert resolve_inside(root, str(root / "a.txt")) == root / "a.txt"


def test_sibling_with_same_prefix_is_rejected(root: Path) -> None:
    sibling = root.parent / (root.name + "-other") / "x"
    with pytest.raises(ToolError, match="outside"):
        resolve_inside(root, str(sibling))


def test_empty_path_is_rejected(root: Path) -> None:
    with pytest.raises(ToolError, match="empty"):
        resolve_inside(root, "")


def test_display_path(root: Path) -> None:
    assert display_path(root, root / "src" / "a.py") == "src/a.py"
    assert display_path(root, root) == "."


def make_symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        # Windows needs developer mode or admin rights for symlinks.
        pytest.skip(f"cannot create symlinks here: {exc}")


@pytest.fixture
def outside(root: Path) -> Path:
    folder = root.parent / "outside"
    folder.mkdir()
    (folder / "secret.txt").write_text("secret")
    return folder


def test_symlink_to_a_folder_inside_is_allowed(root: Path) -> None:
    (root / "real").mkdir()
    (root / "real" / "a.txt").write_text("x")
    make_symlink(root / "alias", root / "real")
    assert resolve_inside(root, "alias/a.txt").read_text() == "x"


@pytest.mark.xfail(strict=True, reason="symlinks are not resolved yet")
def test_symlinked_folder_pointing_outside_is_rejected(
    root: Path, outside: Path
) -> None:
    make_symlink(root / "link", outside)
    with pytest.raises(ToolError, match="outside"):
        resolve_inside(root, "link/secret.txt")


@pytest.mark.xfail(strict=True, reason="symlinks are not resolved yet")
def test_symlinked_file_pointing_outside_is_rejected(root: Path, outside: Path) -> None:
    make_symlink(root / "secret.txt", outside / "secret.txt")
    with pytest.raises(ToolError, match="outside"):
        resolve_inside(root, "secret.txt")
