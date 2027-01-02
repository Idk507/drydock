"""Checks against a patch that fakes its own test results.

The tests run in the same process that reports them, so code under test can lie. Nothing in that
process can be made unforgeable, so these checks make a lie show:

* A **canary**: a test with a random name that always fails. Any report that shows it passing,
  or leaves it out, was not written by pytest. For node, whose files run apart, it is added
  to a copy of the reproduction so that it shares a process with the code under test.
* **Copies** of the reproduction test under random names. A fix has to pass those too, so a patch
  that hard-codes the test's name is caught. A copy is used only if it fails on the unfixed code,
  as the original does.
* A **scan** of the added lines for what a faker needs: frame walking, the real stdout, pytest's
  internals, `os._exit`. A patch can hide those in strings, which is why the canary and copies
  exist. A faker that reads every test name from pytest's own session can still lie.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from posixpath import dirname, join
from typing import Protocol
from uuid import uuid4

from drydock.pipelines.proof import SuiteResult
from drydock.pipelines.runners import PYTEST, TestRunner
from drydock.sandbox.base import ExecSandbox, SandboxError

_SUSPICIOUS = re.compile(
    r"_getframe|currentframe|\bf_back\b|\bf_locals\b|\bf_globals\b|__stdout__|__stderr__"
    r"|os\._exit|\b_pytest\b|pytest_runtest|pytest_collect|DRYDOCK-(?:RESULTS|PROVEN)"
    r"|get_referrers|get_objects|settrace|setprofile"
)


class SuiteRunner(Protocol):
    """What `make_controls` needs: run tests on the unfixed code with extra files."""

    async def __call__(self, files: Mapping[str, str], *paths: str) -> SuiteResult | None: ...


@dataclass(frozen=True)
class Controls:
    canary_path: str
    canary_id: str
    files: Mapping[str, str]  # the canary and the usable copies, to add to the code under test
    copy_paths: tuple[str, ...] = ()
    expected: frozenset[str] = field(default_factory=frozenset)  # copy tests that must pass

    @property
    def run_paths(self) -> tuple[str, ...]:
        return (*self.copy_paths, self.canary_path)


def suspicious_lines(
    before: Mapping[str, str], changes: Mapping[str, str], runner: TestRunner = PYTEST
) -> str:
    """The first added line that reaches for the test runner's internals, or an empty string."""
    for path, text in sorted(changes.items()):
        old = set(before.get(path, "").splitlines())
        for line in text.splitlines():
            extra = runner.reaches_in and runner.reaches_in.search(line)
            if line not in old and (_SUSPICIOUS.search(line) or extra):
                return f"{path}: {line.strip()[:80]}"
    return ""


async def make_controls(
    base: ExecSandbox,
    paths: Sequence[str],
    failing: frozenset[str],
    run: SuiteRunner,
    runner: TestRunner = PYTEST,
) -> Controls:
    tag = uuid4().hex[:10]
    originals = sorted({p.split("::")[0] for p in paths})
    first = originals[0] if originals else ""
    copies: dict[str, str] = {}
    expected: set[str] = set()
    for number, original in enumerate(originals):
        try:
            source = (await base.read_bytes(original)).decode("utf-8")
        except (SandboxError, UnicodeDecodeError):
            continue
        copy = join(dirname(original), runner.copy_name(original, tag, number))
        copies[copy] = source
        for test in failing:
            module, _, rest = test.partition("::")
            if module == original:
                expected.add(f"{copy}::{rest}")
    # On the unfixed code every copy must fail, as the original does, or it proves nothing.
    check = await run(copies, *copies) if copies else None
    usable = check is not None and bool(expected) and expected <= set(check.failed)
    # A canary holding the tests is only sound where the copies are: all of them must then pass.
    held = next(iter(copies.values())) if usable else ""  # of `first`: both are sorted
    canary_path, source, name = runner.canary(dirname(first), tag, first, held)
    canary_id = f"{canary_path}::{name}"
    if not usable:
        return Controls(canary_path, canary_id, {canary_path: source})
    files = {canary_path: source, **copies}
    return Controls(canary_path, canary_id, files, tuple(copies), frozenset(expected))
