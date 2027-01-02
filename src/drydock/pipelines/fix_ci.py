"""CI is red: find the tests that fail here too, and fix the code so they pass.

No model decides what is broken. The suite is run twice on the unchanged code: a test that
failed both times is broken, one that failed once is flaky and nobody is asked to "fix" it.
The patch is judged the same way as for an issue (`verify`).
"""

import re
from typing import Literal

from drydock.agents.fixer import HINTS
from drydock.core.messages import FrozenModel
from drydock.core.subagent import Spawner
from drydock.core.untrusted import fenced
from drydock.pipelines.fixers import run_fixers
from drydock.pipelines.runners import detect_runner
from drydock.pipelines.verify import Attempt, Baseline, best, run_suite
from drydock.sandbox.base import ExecSandbox

Outcome = Literal[
    "VERIFIED", "NO_VALID_FIX", "NOTHING_FAILS", "CANNOT_JUDGE", "MISSING_DEPENDENCIES"
]
MAX_NAMED = 50
# Each name is a command line argument, and Windows allows about 32,000 characters.
MAX_ARGUMENT_CHARS = 25_000
MAX_LOG = 8_000
_PASSED_OR_EMPTY = (0, 5)  # pytest: all passed, or no tests collected


class CiReport(FrozenModel):
    outcome: Outcome
    reason: str = ""
    failing: tuple[str, ...] = ()
    flaky: tuple[str, ...] = ()
    fix: Attempt | None = None
    attempts: tuple[Attempt, ...] = ()
    cost_usd: float = 0.0
    unfinished: bool = False  # a model error or a budget stopped it: no verdict


async def fix_ci(
    sandbox: ExecSandbox,
    spawner: Spawner,
    *,
    log: str = "",
    hints: tuple[str, ...] = tuple(HINTS),
    max_parallel: int = 4,
) -> CiReport:
    """`sandbox` holds the failing commit. `log` is the CI output, if there is one."""
    runner = await detect_runner(sandbox)
    first = await run_suite(sandbox, {}, runner=runner)
    second = await run_suite(sandbox, {}, runner=runner)
    if first is None or second is None:
        return CiReport(outcome="CANNOT_JUDGE", reason="the tests did not report results")
    # Modules the repository doesn't hold are the image's to provide: no patch can add them.
    wanted = {*first.missing, *second.missing}
    # If CI's own log has the same error, it is the code's fault and worth fixing.
    # Whole names only: CI missing `foo.bar` means it does have `foo`.
    wanted -= set(re.findall(r"No module named '([^']+)'", log))
    if absent := await _not_in_repo(sandbox, wanted):
        why = (
            f"the sandbox image lacks modules the tests import: {', '.join(absent[:10])}. "
            "Build one with `drydock sandbox-image` and pass it as --image"
        )
        if runner.name == "node":  # `sandbox-image` installs Python packages only
            why = why.split(". ")[0] + ". Install them in your own image: see docs/JAVASCRIPT.md"
        return CiReport(outcome="MISSING_DEPENDENCIES", reason=why)
    # A file that can't be imported is as red as a failing test.
    red_first, red_second = {*first.failed, *first.broken}, {*second.failed, *second.broken}
    failing = sorted(red_first & red_second)
    flaky = tuple(sorted(red_first ^ red_second))
    if "" in failing:
        return CiReport(
            outcome="CANNOT_JUDGE", reason=f"{runner.name} could not collect the project"
        )
    if not failing:
        for run in (first, second):
            if run.code not in _PASSED_OR_EMPTY and not (run.failed or run.broken):
                return CiReport(
                    outcome="CANNOT_JUDGE",
                    reason=f"{runner.name} failed (exit {run.code}) without a failing test",
                )
        why = "only flaky tests failed" if flaky else "every test passes here"
        return CiReport(outcome="NOTHING_FAILS", reason=why, flaky=flaky)

    if sum(len(name) + 3 for name in failing) > MAX_ARGUMENT_CHARS:
        why = f"{len(failing)} tests fail, too many to check one by one: fix the shared cause first"
        return CiReport(outcome="CANNOT_JUDGE", reason=why, flaky=flaky)

    task = f"These tests fail:\n{fenced('tests', chr(10).join(failing[:MAX_NAMED]))}"
    if log:
        task += f"\n\nThe end of the CI log:\n{fenced('output', log[-MAX_LOG:])}"
    baseline = Baseline(
        passed=frozenset(first.passed) & frozenset(second.passed),
        repro_failed=frozenset(set(first.failed) & set(second.failed)),
        runner=runner.name,
    )
    cost = 0.0

    def spent(usd: float) -> None:
        nonlocal cost
        cost += usd

    attempts = await run_fixers(
        sandbox,
        spawner,
        task,
        baseline,
        failing,  # these tests alone: a flaky neighbour in the same file must not reject a fix
        hints=hints,
        max_parallel=max_parallel,
        spent=spent,
        guidance=False,  # the failing commit is the change itself, maybe someone else's
    )
    winner = best(list(attempts))
    return CiReport(
        outcome="VERIFIED" if winner else "NO_VALID_FIX",
        reason="" if winner else "no patch passed verification (tests can't be edited)",
        failing=tuple(failing),
        flaky=flaky,
        fix=winner,
        attempts=attempts,
        cost_usd=cost,
    )


async def _not_in_repo(sandbox: ExecSandbox, modules: set[str]) -> list[str]:
    """Those of `modules` that the repository can't provide from its root or `src`, the two
    places the test runner puts on the import path."""
    if not modules:
        return []
    held: set[str] = set()
    for path in await sandbox.list_files():
        parts = path.split("/")
        for inside in (parts, parts[1:] if parts[0] == "src" else []):
            if inside:
                held.add(inside[0].removesuffix(".py"))
    return sorted(modules - held)
