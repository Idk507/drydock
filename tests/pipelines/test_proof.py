"""The proof script, run for real on tiny files written by these tests."""

import subprocess
import sys
from pathlib import Path

import pytest

from drydock.pipelines.proof import PROVEN, proof_command

FAILING = "from app import add\n\ndef test_add():\n    assert add(1, 1) == 2\n"


def run(root: Path, test: str, extra: dict[str, str] | None = None) -> int:
    files = {"app.py": "def add(a, b):\n    return a - b\n", "tests/test_x.py": test}
    for name, text in (files | (extra or {})).items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    command = proof_command("tests/test_x.py", sys.executable)
    return subprocess.run(command, cwd=root, capture_output=True, timeout=60).returncode


def test_a_real_failure_is_proven(tmp_path: Path) -> None:
    assert run(tmp_path, FAILING) == PROVEN


@pytest.mark.parametrize(
    "test",
    [
        "def test_ok():\n    pass\n",
        "def test_needs(missing_fixture):\n    pass\n",
        "import nothing_here\n\ndef test_x():\n    pass\n",
        "import os\nos._exit(1)\n",
        "x = 1\n",
    ],
    ids=["passes", "setup-error", "import-error", "exits-early", "no-tests"],
)
def test_other_outcomes_are_not(tmp_path: Path, test: str) -> None:
    assert run(tmp_path, test) != PROVEN


def test_a_repo_file_cannot_replace_pytest(tmp_path: Path) -> None:
    fake = {"pytest.py": "import sys\nsys.exit(42)\n"}

    assert run(tmp_path, "def test_ok():\n    pass\n", fake) != PROVEN
