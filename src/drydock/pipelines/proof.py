"""Deciding whether a reproduction test really fails.

pytest's exit code 1 is not enough: a missing pytest, a broken fixture or a repo file called
`pytest.py` all produce it. This script imports pytest before the repo is importable and exits
with `PROVEN` only if a test body ran and failed. Code under test runs in the same process and
could still fake that, so a person should read the test, and a fix must also make it pass.
"""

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
