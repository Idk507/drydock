"""Each seeded bug must be what it claims. Runs only the toy code defined in seeded_bugs."""

import subprocess
import sys
from pathlib import Path

import pytest

from drydock.eval.seeded_bugs import CASES, HIDDEN_TEST, SeededBug


def passes(root: Path, path: str) -> bool:
    command = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", path]
    return subprocess.run(command, cwd=root, capture_output=True, timeout=60).returncode == 0


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_the_bug_is_real_and_hidden_from_the_existing_test(case: SeededBug, tmp_path: Path) -> None:
    buggy, fixed = tmp_path / "buggy", tmp_path / "fixed"
    case.write(buggy, hidden=True)
    case.write(fixed, code=case.fixed, hidden=True)
    existing = f"tests/test_{case.module}.py"

    assert case.buggy != case.fixed
    assert passes(buggy, existing) and passes(fixed, existing)
    assert not passes(buggy, HIDDEN_TEST)
    assert passes(fixed, HIDDEN_TEST)


def test_there_are_ten_distinct_cases() -> None:
    assert len({case.name for case in CASES}) == len({case.module for case in CASES}) == 10


def test_the_hidden_check_is_not_written_for_the_agents(tmp_path: Path) -> None:
    CASES[0].write(tmp_path)

    assert not (tmp_path / HIDDEN_TEST).exists()
