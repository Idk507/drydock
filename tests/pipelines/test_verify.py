"""The patch text must apply with real `git apply`, and keep each file's own conventions."""

import subprocess
from pathlib import Path

import pytest

from drydock.pipelines.verify import BOM, _diff, _like

PAGE_BREAK, LINE_SEP = chr(12), chr(0x2028)  # str.splitlines breaks on both; git does not


def git_apply(root: Path, diff: str) -> None:
    (root / "fix.patch").write_bytes(diff.encode("utf-8"))
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, timeout=30)
    command = ["git", "-c", "core.autocrlf=false", "apply", "fix.patch"]
    subprocess.run(command, cwd=root, check=True, timeout=30)


@pytest.mark.parametrize(
    ("original", "written"),
    [
        ("a = 1\nb = 2\n", "a = 1\nb = 3\n"),
        ("a = 1\r\nb = 2\r\n", "a = 1\nb = 3\n"),
        (BOM + "a = 1\nb = 2\n", "a = 9\nb = 2\n"),
        (
            f"a = 1\n{PAGE_BREAK}b = 2\n{LINE_SEP}c = 3\n",
            f"a = 1\n{PAGE_BREAK}b = 5\n{LINE_SEP}c = 3\n",
        ),
        ("a = 1\nb = 2", "a = 1\nb = 3"),
    ],
    ids=["lf", "crlf", "bom", "odd-breaks", "no-final-newline"],
)
def test_the_patch_applies(tmp_path: Path, original: str, written: str) -> None:
    after = _like(original, written)
    diff, lines, files = _diff({"app.py": original}, {"app.py": after})
    (tmp_path / "app.py").write_bytes(original.encode("utf-8"))

    git_apply(tmp_path, diff)

    assert (tmp_path / "app.py").read_bytes() == after.encode("utf-8")
    assert (files, lines) == (1, 2)  # a line-ending difference isn't counted as a change


def test_a_new_file_patch_applies(tmp_path: Path) -> None:
    diff, _, _ = _diff({}, {"pkg/new.py": "x = 1\n"})

    git_apply(tmp_path, diff)

    assert (tmp_path / "pkg" / "new.py").read_text(encoding="utf-8") == "x = 1\n"
