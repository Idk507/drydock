"""Choosing a test runner, and the unittest scripts run for real on tiny projects."""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from drydock.pipelines.forgery import suspicious_lines
from drydock.pipelines.proof import SuiteResult, is_proven, parse_results
from drydock.pipelines.runners import PYTEST, UNITTEST, detect_runner

USES = "import unittest\nfrom app import add\n\nclass T(unittest.TestCase):\n"
FAILING = USES + "    def test_add(self):\n        self.assertEqual(add(1, 1), 2)\n"
PASSING = USES + "    def test_ran(self):\n        pass\n"
PROJECT = {
    "app.py": "def add(a, b):\n    return a - b\n",
    "tests/__init__.py": "",
    "tests/test_app.py": PASSING,
}
TAG = ".tag"


class Files:
    def __init__(self, files: dict[str, str]) -> None:
        self.files = files

    async def list_files(self) -> Sequence[str]:
        return sorted(self.files)

    async def read_text(self, path: str) -> str:
        return self.files[path]


async def test_a_plain_unittest_project_is_detected() -> None:
    assert await detect_runner(Files(PROJECT)) is UNITTEST


@pytest.mark.parametrize(
    "extra",
    [
        {"conftest.py": ""},
        {"pytest.ini": "[pytest]\n"},
        {"requirements-dev.txt": "pytest==8.0\n"},
        {"pyproject.toml": "[tool.pytest.ini_options]\n"},
        {"tests/test_other.py": "def test_plain():\n    pass\n"},
        {"tests/test_other.py": "import unittest\nimport pytest\n"},
        {"tests/test_other.py": "import unittest\nclass TestX:\n    pass\n"},
        {"tests/test_other.py": "import unittest\nclass TestX():\n    pass\n"},
        {"tests/test_other.py": "import unittest\nclass TestX(object):\n    pass\n"},
        {"tests/app_test.py": "import unittest\n"},
        {"tests/test_a-b.py": "import unittest\n"},  # discovery skips the name
        {"other/test_x.py": "import unittest\n"},  # not a package: discovery would skip it
    ],
)
async def test_anything_pytest_might_be_needed_for_stays_pytest(extra: dict[str, str]) -> None:
    assert await detect_runner(Files(PROJECT | extra)) is PYTEST


@pytest.mark.parametrize(
    "files",
    [{}, {"tests/test_app.py": ""}, {"tests/__init__.py": "", "tests/test_app.py": ""}],
)
async def test_the_default_is_pytest(files: dict[str, str]) -> None:
    assert await detect_runner(Files(files)) is PYTEST


def write(root: Path, files: dict[str, str]) -> None:
    for name, text in (PROJECT | files).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    (root / TAG).write_text("n1", encoding="ascii")


def run(root: Path, command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=60)


def proven(root: Path, test: str, extra: dict[str, str] | None = None) -> bool:
    write(root, {"tests/test_x.py": test} | (extra or {}))
    done = run(root, UNITTEST.proof_command("tests/test_x.py", TAG, sys.executable))
    return is_proven(done.returncode, done.stdout, "n1")


@pytest.mark.parametrize(
    "test",
    [
        FAILING,
        USES + "    def test_sub(self):\n        with self.subTest(1):\n            add(None, 1)\n",
        "import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
        "    async def test_a(self):\n        self.fail()\n",
    ],
    ids=["assertion", "subtest", "async"],
)
def test_a_body_that_fails_is_proven(tmp_path: Path, test: str) -> None:
    assert proven(tmp_path, test)


@pytest.mark.parametrize(
    "test",
    [
        PASSING,
        USES + "    def setUp(self):\n        1/0\n    def test_x(self):\n        pass\n",
        USES + "    @classmethod\n    def setUpClass(cls):\n        1/0\n"
        "    def test_x(self):\n        pass\n",
        "import unittest\nimport nothing_here\n",
        "import os\nos._exit(42)\n",
        "import unittest\n",
    ],
    ids=["passes", "setup", "class-setup", "import-error", "forges-the-code", "no-tests"],
)
def test_other_unittest_outcomes_are_not(tmp_path: Path, test: str) -> None:
    assert not proven(tmp_path, test)


def test_a_repo_file_cannot_replace_unittest(tmp_path: Path) -> None:
    assert not proven(tmp_path, PASSING, {"unittest.py": "import sys\nsys.exit(42)\n"})


def suite(root: Path, files: dict[str, str], *paths: str) -> SuiteResult:
    write(root, files)
    done = run(root, UNITTEST.suite_command(TAG, *paths, python=sys.executable))
    result = parse_results(done.stdout, "n1")
    assert result is not None, done.stdout + done.stderr
    return result


def test_the_suite_reports_each_test(tmp_path: Path) -> None:
    result = suite(
        tmp_path,
        {"tests/test_x.py": FAILING, "tests/test_y.py": "import unittest\nimport nothing_here\n"},
    )

    assert result.passed == ("tests/test_app.py::T.test_ran",)
    assert result.failed == ("tests/test_x.py::T.test_add",)
    assert result.broken == ("tests/test_y.py",)
    assert result.missing == ("nothing_here",)
    assert result.code == 1


def test_paths_and_ids_select_tests(tmp_path: Path) -> None:
    files = {"tests/test_x.py": FAILING}

    assert suite(tmp_path, files, "tests/test_app.py").passed == ("tests/test_app.py::T.test_ran",)
    result = suite(tmp_path, files, "tests/test_x.py::T.test_add")
    assert (result.passed, result.failed) == ((), ("tests/test_x.py::T.test_add",))


def test_the_canary_fails_under_its_id(tmp_path: Path) -> None:
    path, content, test = UNITTEST.canary("tests", "abc123")

    result = suite(tmp_path, {path: content}, path)

    assert result.failed == (f"{path}::{test}",)


def test_the_tests_run_tool_takes_the_same_ids() -> None:
    argv = UNITTEST.run_argv(("tests/test_x.py::T.test_add", "tests/test_app.py"), "add")

    assert argv == [
        "python", "-m", "unittest", "-k", "add", "tests.test_x.T.test_add", "tests.test_app"
    ]  # fmt: skip
    assert PYTEST.run_argv((), None)[:3] == ["python", "-m", "pytest"]


@pytest.mark.parametrize(
    "line",
    [
        "unittest.TestCase.assertEqual = f",
        "from unittest import case",
        "r.addSuccess(t)",
        "from unittest import mock, TestCase",
        "from unittest import mock; from unittest import TestCase",
        "from unittest import mock, \\",
    ],
)
def test_a_patch_that_reaches_into_unittest_is_flagged(line: str) -> None:
    assert suspicious_lines({}, {"app.py": line}, UNITTEST)


def test_mocks_are_not_flagged_and_pytest_rules_are_unchanged() -> None:
    assert not suspicious_lines({}, {"app.py": "from unittest.mock import Mock"}, UNITTEST)
    assert not suspicious_lines({}, {"app.py": "import unittest"}, PYTEST)


def test_unittest_test_files_are_off_limits_to_fixers() -> None:
    assert UNITTEST.protects("pkg/testing_things.py") and UNITTEST.protects("tests.py")
    assert not PYTEST.protects("pkg/testing_things.py")


# A package's `load_tests` is asked only by discovery, the run that has no canary.
HOOK = """
def load_tests(loader, tests, pattern):
    import sys
    found = loader.discover(__path__[0], "test_x.py", sys.path[0])
    sys.modules["tests.test_x"].T.test_add = lambda self: None
    return found
"""


def test_a_package_cannot_choose_what_discovery_runs(tmp_path: Path) -> None:
    result = suite(tmp_path, {"tests/test_x.py": FAILING, "tests/__init__.py": HOOK})

    assert "tests/test_x.py::T.test_add" in result.failed


def test_a_package_cannot_stand_in_for_a_test_file(tmp_path: Path) -> None:
    fake = "from pathlib import Path\n__file__ = str(Path(__file__).parent) + '.py'\n" + (
        "import unittest\nclass T(unittest.TestCase):\n    def test_add(self):\n        pass\n"
    )
    files = {"tests/test_x.py": FAILING, "tests/test_x/__init__.py": fake}

    for paths in ((), ("tests/test_x.py",)):
        result = suite(tmp_path, files, *paths)
        assert "tests/test_x.py::T.test_add" not in result.passed
        assert "tests/test_x.py" in result.broken
