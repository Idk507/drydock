"""Deciding whether a reproduction test really fails.

pytest's exit code 1 is not enough: a missing pytest, a broken fixture or a repo file called
`pytest.py` all produce it. This script imports pytest before the repo is importable and exits
with `PROVEN` only if a test body ran and failed. Code under test runs in the same process and
could still fake that, so a person should read the test (and the diff), and a fix must also make
it pass.
"""

from uuid import uuid4

from pydantic import ValidationError

from drydock.core.messages import FrozenModel

PROVEN = 42

_PROOF_MARK = "DRYDOCK-PROVEN"

_SCRIPT = f"""
import os, sys
import pytest  # before the repo is on sys.path, so no repo file can stand in for it

# A function, so the tag is no global that a test could read from __main__.
def run():
    # Read and deleted before any repo code is imported, so that code can't repeat it.
    with open(sys.argv[1], encoding="ascii") as handle:
        nonce = handle.read().strip()
    os.remove(sys.argv[1])
    test_path = sys.argv[2]
    del sys.argv[1:]

    class Proof:
        failed = False

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.failed:
                self.failed = True

    sys.path.insert(0, ".")
    if os.path.isdir("src"):
        sys.path.insert(1, "src")
    proof = Proof()
    code = pytest.main(["-q", "-p", "no:cacheprovider", test_path], plugins=[proof])
    if code == 1 and proof.failed:
        sys.__stdout__.write(chr(10) + "{_PROOF_MARK} " + nonce + chr(10))
        sys.__stdout__.flush()
        os._exit({PROVEN})
    sys.exit(10 + int(code))

run()
"""


def without_marks(output: str) -> str:
    """`output` without the scripts' own marker lines, for showing to a fixer."""
    return "\n".join(line for line in output.splitlines() if not line.startswith("DRYDOCK-"))


def new_tag_file() -> str:
    """Where a run's tag is put for the script to pick up (and delete), at the repo root. A new
    name each time, so it can't be a file the repo already has."""
    return f".drydock-tag-{uuid4().hex}"


def proof_command(test_path: str, tag_file: str, python: str = "python") -> list[str]:
    """Run it from the repo root, after writing a fresh random tag to `tag_file`. `-P` keeps
    the current folder off `sys.path` at first."""
    return [python, "-P", "-c", _SCRIPT, tag_file, test_path]


def is_proven(exit_code: int, stdout: str, nonce: str) -> bool:
    """Both the exit code and the tagged line: tested code can exit with any number."""
    return exit_code == PROVEN and f"{_PROOF_MARK} {nonce}" in stdout.splitlines()


_MARK = "DRYDOCK-RESULTS"

_SUITE = f"""
import contextlib, io, json, os, re, sys
import pytest  # before the repo is on sys.path, as above

# A function, so the tag is no global that a test could read from __main__.
def run():
    # The tag for the results line is read and deleted before any repo code is imported.
    with open(sys.argv[1], encoding="ascii") as handle:
        nonce = handle.read().strip()
    os.remove(sys.argv[1])
    paths = sys.argv[2:]
    del sys.argv[1:]

    class Results:
        def __init__(self):
            self.passed, self.failed, self.broken = set(), set(), set()
            self.errors = []

        def pytest_collectreport(self, report):
            # A file that can't be imported runs no test, so it never shows up below.
            if report.failed:
                self.broken.add(report.nodeid)
                self.errors.append(str(report.longrepr))

        def pytest_runtest_logreport(self, report):
            if report.failed:
                self.failed.add(report.nodeid)
                self.errors.append(str(report.longrepr))  # an import may only happen here
            elif report.when == "call" and report.passed:
                self.passed.add(report.nodeid)

    sys.path.insert(0, ".")
    if os.path.isdir("src"):
        sys.path.insert(1, "src")
    results = Results()
    sink = io.StringIO()
    options = ["-q", "-p", "no:cacheprovider", "--continue-on-collection-errors"]
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        code = pytest.main(options + paths, plugins=[results])
    if code == 4:  # a conftest that can't be imported stops pytest before it collects anything
        results.errors.append(sink.getvalue())
    # Only pytest's own exception lines: a traceback also quotes the test's source.
    pattern = r"(?m)^E\\s+ModuleNotFoundError: No module named '([A-Za-z_]\\w*)"
    missing = set(re.findall(pattern, chr(10).join(results.errors)))
    found = dict(
        code=int(code),
        passed=sorted(results.passed - results.failed),
        failed=sorted(results.failed),
        broken=sorted(results.broken),
        missing=sorted(missing),
    )
    out = sys.__stdout__
    out.write(chr(10) + "{_MARK} " + nonce + " " + json.dumps(found) + chr(10))
    out.flush()
    os._exit(0)  # nothing registered by the code under test gets to print after this

run()
"""


class SuiteResult(FrozenModel):
    code: int  # pytest's exit code
    passed: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    broken: tuple[str, ...] = ()  # test files that could not be collected
    missing: tuple[str, ...] = ()  # top-level modules that could not be imported


def suite_command(tag_file: str, *paths: str, python: str = "python") -> list[str]:
    """Run tests (all of them, or `paths`) and report which passed. Write a fresh random tag to
    `tag_file` first; the report line carries it."""
    return [python, "-P", "-c", _SUITE, tag_file, *paths]


def parse_results(stdout: str, nonce: str) -> SuiteResult | None:
    """None if the run didn't get as far as reporting (crash, timeout, cut-off output)."""
    prefix = f"{_MARK} {nonce} "
    found = [line for line in stdout.splitlines() if line.startswith(prefix)]
    if len(found) != 1:  # a second one means something else printed it too
        return None
    try:
        return SuiteResult.model_validate_json(found[0].removeprefix(prefix))
    except ValidationError:
        return None
