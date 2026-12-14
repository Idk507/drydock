"""Deciding whether a reproduction test really fails.

pytest's exit code 1 is not enough: a missing pytest, a broken fixture or a repo file called
`pytest.py` all produce it. This script imports pytest before the repo is importable and exits
with `PROVEN` only if a test body ran and failed. Code under test runs in the same process and
could still fake that, so a person should read the test, and a fix must also make it pass.
"""

from pydantic import ValidationError

from drydock.core.messages import FrozenModel

PROVEN = 42

_SCRIPT = f"""
import sys
import pytest  # before the repo is on sys.path, so no repo file can stand in for it

class Proof:
    failed = False

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.failed:
            self.failed = True

sys.path.insert(0, ".")
proof = Proof()
code = pytest.main(["-q", "-p", "no:cacheprovider", sys.argv[1]], plugins=[proof])
sys.exit({PROVEN} if code == 1 and proof.failed else 10 + int(code))
"""


def proof_command(test_path: str, python: str = "python") -> list[str]:
    """Run it from the repo root. `-P` keeps the current folder off `sys.path` at first."""
    return [python, "-P", "-c", _SCRIPT, test_path]


_MARK = "DRYDOCK-RESULTS"

_SUITE = f"""
import contextlib, io, json, sys
import pytest  # before the repo is on sys.path, as above

class Results:
    def __init__(self):
        self.passed, self.failed = set(), set()

    def pytest_runtest_logreport(self, report):
        if report.failed:
            self.failed.add(report.nodeid)
        elif report.when == "call" and report.passed:
            self.passed.add(report.nodeid)

sys.path.insert(0, ".")
results = Results()
sink = io.StringIO()
options = ["-q", "-p", "no:cacheprovider", "--continue-on-collection-errors"]
with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
    code = pytest.main(options + sys.argv[2:], plugins=[results])
found = dict(
    code=int(code),
    passed=sorted(results.passed - results.failed),
    failed=sorted(results.failed),
)
print()
print("{_MARK}", sys.argv[1], json.dumps(found))
"""


class SuiteResult(FrozenModel):
    code: int  # pytest's exit code
    passed: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()


def suite_command(nonce: str, *paths: str, python: str = "python") -> list[str]:
    """Run tests (all of them, or `paths`) and report which passed, on a line tagged `nonce`."""
    return [python, "-P", "-c", _SUITE, nonce, *paths]


def parse_results(stdout: str, nonce: str) -> SuiteResult | None:
    """None if the run didn't get as far as reporting (crash, timeout, cut-off output)."""
    prefix = f"{_MARK} {nonce} "
    for line in reversed(stdout.splitlines()):
        if line.startswith(prefix):
            try:
                return SuiteResult.model_validate_json(line.removeprefix(prefix))
            except ValidationError:
                return None
    return None
