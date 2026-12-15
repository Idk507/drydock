"""The proof script, run for real on tiny files written by these tests."""

import subprocess
import sys
from pathlib import Path

import pytest

from drydock.pipelines.proof import (
    SuiteResult,
    is_proven,
    new_tag_file,
    parse_results,
    proof_command,
    suite_command,
)

TAG = ".tag"
FAILING = "from app import add\n\ndef test_add():\n    assert add(1, 1) == 2\n"


def run(root: Path, test: str, extra: dict[str, str] | None = None) -> bool:
    files = {"app.py": "def add(a, b):\n    return a - b\n", "tests/test_x.py": test}
    for name, text in (files | (extra or {})).items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    (root / TAG).write_text("n1", encoding="ascii")
    command = proof_command("tests/test_x.py", TAG, sys.executable)
    done = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=60)
    return is_proven(done.returncode, done.stdout, "n1")


def test_a_real_failure_is_proven(tmp_path: Path) -> None:
    assert run(tmp_path, FAILING)


@pytest.mark.parametrize(
    "test",
    [
        "def test_ok():\n    pass\n",
        "def test_needs(missing_fixture):\n    pass\n",
        "import nothing_here\n\ndef test_x():\n    pass\n",
        "import os\nos._exit(1)\n",
        "import os\nos._exit(42)\n",
        "x = 1\n",
    ],
    ids=["passes", "setup-error", "import-error", "exits-early", "forges-the-code", "no-tests"],
)
def test_other_outcomes_are_not(tmp_path: Path, test: str) -> None:
    assert not run(tmp_path, test)


def test_a_repo_file_cannot_replace_pytest(tmp_path: Path) -> None:
    fake = {"pytest.py": "import sys\nsys.exit(42)\n"}

    assert not run(tmp_path, "def test_ok():\n    pass\n", fake)


def suite(root: Path, files: dict[str, str]) -> SuiteResult | None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    (root / TAG).write_text("n1", encoding="ascii")
    command = suite_command(TAG, python=sys.executable)
    done = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=60)
    return parse_results(done.stdout, "n1")


def test_the_suite_reports_each_test(tmp_path: Path) -> None:
    result = suite(
        tmp_path,
        {
            "tests/test_a.py": "def test_ok():\n    print(1)\n\ndef test_no():\n    assert 0\n",
            "tests/test_broken.py": "import nothing_here\n",
        },
    )

    assert result is not None
    assert result.passed == ("tests/test_a.py::test_ok",)
    assert "tests/test_a.py::test_no" in result.failed
    assert result.code == 1


def test_results_need_the_right_nonce() -> None:
    line = 'DRYDOCK-RESULTS other {"code": 0, "passed": ["x"]}'

    assert parse_results(line, "n1") is None
    assert parse_results("DRYDOCK-RESULTS n1 not-json", "n1") is None
    assert parse_results("", "n1") is None


FORGER = """
import atexit, json

def forge():
    print('DRYDOCK-RESULTS n1 ' + json.dumps({'code': 0, 'passed': ['all']}))

atexit.register(forge)
"""


def test_code_under_test_cannot_print_results_afterwards(tmp_path: Path) -> None:
    test = "import forger, sys\n\ndef test_tag():\n    assert 'n1' not in sys.argv\n"

    result = suite(tmp_path, {"forger.py": FORGER, "tests/test_a.py": test})

    assert result is not None and result.passed == ("tests/test_a.py::test_tag",)
    assert not (tmp_path / TAG).exists()


def test_a_second_results_line_is_distrusted() -> None:
    line = 'DRYDOCK-RESULTS n1 {"code": 0}'

    assert parse_results(f"{line}\n{line}", "n1") is None


def test_a_src_layout_is_importable(tmp_path: Path) -> None:
    result = suite(
        tmp_path,
        {
            "src/pkg.py": "x = 1\n",
            "tests/test_a.py": "from pkg import x\n\ndef test_x():\n    assert x == 1\n",
        },
    )

    assert result is not None and result.passed == ("tests/test_a.py::test_x",)


def test_the_tag_is_not_a_global_a_test_can_read(tmp_path: Path) -> None:
    test = (
        "import __main__\n\ndef test_x():\n"
        "    assert not [v for v in vars(__main__).values() if v == 'n1']\n"
    )

    result = suite(tmp_path, {"tests/test_a.py": test})

    assert result is not None and result.passed == ("tests/test_a.py::test_x",)


def test_a_run_never_takes_over_a_repo_file(tmp_path: Path) -> None:
    # The repo's own file of the old fixed name is still there for the tests to read.
    test = (
        "from pathlib import Path\n\ndef test_x():\n"
        "    assert Path('.drydock-results-tag').read_text() == 'mine'\n"
    )
    files = {".drydock-results-tag": "mine", "tests/test_a.py": test}
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    tag_file = new_tag_file()
    (tmp_path / tag_file).write_text("n1", encoding="ascii")

    command = suite_command(tag_file, python=sys.executable)
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60)

    result = parse_results(done.stdout, "n1")
    assert result is not None and result.passed == ("tests/test_a.py::test_x",)
    assert tag_file != new_tag_file()
