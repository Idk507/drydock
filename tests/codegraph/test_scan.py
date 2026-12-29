import sys
from pathlib import Path

import pytest

from drydock.codegraph import scan
from drydock.codegraph.scan import scan_repo


def write(root: Path, path: str, text: str = "x = 1\n") -> None:
    target = root.joinpath(*path.split("/"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def paths(root: Path) -> list[str]:
    return [f.path for f in scan_repo(root).files]


def test_only_python_files_sorted(tmp_path: Path) -> None:
    for path in ("b.py", "a/c.py", "readme.md"):
        write(tmp_path, path)
    assert paths(tmp_path) == ["a/c.py", "b.py"]


def test_skips_what_the_sandbox_copy_skips(tmp_path: Path) -> None:
    for path in ("ok.py", ".venv/a.py", "Node_Modules/b.py", "build/c.py", "x/__pycache__/d.py"):
        write(tmp_path, path)
    write(tmp_path, ".env.py")  # `.env.*` holds secrets by convention
    assert paths(tmp_path) == ["ok.py"]


def test_large_files_are_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan, "MAX_FILE_BYTES", 10)
    write(tmp_path, "big.py", "x = 1\n" * 10)
    write(tmp_path, "ok.py")
    result = scan_repo(tmp_path)
    assert [f.path for f in result.files] == ["ok.py"]
    assert result.skipped == 1


def test_file_limit_marks_the_scan_truncated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scan, "MAX_FILES", 2)
    for path in ("a.py", "b.py", "c.py"):
        write(tmp_path, path)
    result = scan_repo(tmp_path)
    assert len(result.files) == 2
    assert result.truncated


def test_links_out_of_the_root_are_not_followed(tmp_path: Path) -> None:
    root, outside = tmp_path / "repo", tmp_path / "outside"
    write(root, "ok.py")
    write(outside, "stolen.py")
    try:
        (root / "linked_dir").symlink_to(outside, target_is_directory=True)
        (root / "linked.py").symlink_to(outside / "stolen.py")
    except OSError:
        pytest.skip("symlinks need a privilege here")
    assert paths(root) == ["ok.py"]


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows thing")
def test_junctions_are_not_followed(tmp_path: Path) -> None:
    import _winapi

    root, outside = tmp_path / "repo", tmp_path / "outside"
    write(root, "ok.py")
    write(outside, "stolen.py")
    _winapi.CreateJunction(str(outside), str(root / "joined"))
    assert paths(root) == ["ok.py"]
