"""Run `fix_issue` on the seeded bugs and count how many it really fixes.

A case is resolved only if the patch applies to a clean copy and passes the hidden check there.
The patched code is run in a sandbox like any other; only `git apply` touches it on the host.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from drydock.agents.fixer import HINTS
from drydock.core.blackboard import Blackboard, RunState, Stage
from drydock.core.messages import FrozenModel
from drydock.core.programs import find_program
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.trace import new_run_id, traced_run
from drydock.eval.seeded_bugs import HIDDEN_TEST, SeededBug
from drydock.integrations.tavily_client import TavilyClient
from drydock.llm.client import LLMError
from drydock.llm.pricing import cost_text
from drydock.pipelines.fix_issue import FixReport, fix_issue
from drydock.pipelines.verify import run_suite
from drydock.sandbox.base import ExecSandbox, SandboxError

GRACE_S = 120.0  # past the time limit, before a case is cut off

# A sandbox holding a copy of the given folder.
SandboxFactory = Callable[[Path], Awaitable[ExecSandbox]]
# A new web client: each one holds the search budget and cache of a single run.
WebFactory = Callable[[], TavilyClient]


class CaseResult(FrozenModel):
    name: str
    stage: str
    resolved: bool
    reason: str = ""
    cost_usd: float = 0.0
    unpriced: bool = False
    seconds: float = 0.0
    tokens: int | None = None  # None: not known
    reached: tuple[str, ...] | None = None  # the stages the run got through


class History(Blackboard):
    """Remembers the way: the last stage alone does not say where a run stopped."""

    def __init__(self, state: RunState, path: Path | None = None) -> None:
        super().__init__(state, path)
        self.passed: list[Stage] = []

    def advance(self, to: Stage) -> None:
        super().advance(to)
        self.passed.append(to)


async def evaluate_case(
    case: SeededBug,
    create: SandboxFactory,
    spawner: Spawner,
    runs_dir: Path,
    workdir: Path,
    *,
    hints: tuple[str, ...] = tuple(HINTS),
    web: WebFactory | None = None,
) -> CaseResult:
    started = time.monotonic()
    repo = workdir / case.name
    case.write(repo)
    if isinstance(spawner, MeteredSpawner):
        metered = spawner.fresh()  # each case is one run, with the run's limits
    else:
        metered = MeteredSpawner(
            spawner.client,
            spawner.tracer,
            hooks=spawner.hooks,
            skills=spawner.skills,
            learned=spawner.learned,
            offered=spawner.offered,
            caps=spawner.caps,
        )
    board = History.open(runs_dir, new_run_id())
    assert isinstance(board, History)
    try:
        with traced_run(metered.tracer, runs_dir / board.run_id, issue=case.name):
            sandbox = await create(repo)
            try:
                report = await fix_issue(
                    case.issue, sandbox, metered, board, hints=hints, web=web() if web else None
                )
            finally:
                await sandbox.close()
    except (LLMError, SandboxError, OSError) as error:
        return CaseResult(
            name=case.name,
            stage="ERROR",
            resolved=False,
            reason=str(error),
            cost_usd=metered.cost_usd,
            unpriced=metered.unpriced,
            seconds=time.monotonic() - started,
            tokens=sum(metered.used_tokens),
            reached=tuple(board.passed),
        )

    reason = why_stopped(report)
    resolved = False
    if report.fix is not None:
        fixed = workdir / f"{case.name}-fixed"
        # An error here must not lose what the run already cost.
        try:
            case.write(fixed)
            if not await git_apply(fixed, report.fix.diff):
                reason = "the patch does not apply"
            elif not await _passes_hidden_check(case, fixed, create):
                reason = "verified, but fails the hidden check"
            else:
                resolved = True
        except (SandboxError, OSError) as error:
            reason = f"the hidden check could not run: {error}"
    return CaseResult(
        name=case.name,
        stage=report.stage,
        resolved=resolved,
        reason=reason,
        cost_usd=report.cost_usd,
        unpriced=metered.unpriced,
        seconds=time.monotonic() - started,
        tokens=sum(metered.used_tokens),
        reached=tuple(board.passed),
    )


def why_stopped(report: FixReport) -> str:
    """The run's reason and, when no patch passed, why each attempt was rejected."""
    if report.fix is not None or not report.attempts:
        return report.reason
    rejected: list[str] = []
    for attempt in report.attempts:
        # A reason can quote test names from the repository or an error: one short printable line.
        why = " ".join(attempt.reason.split())
        rejected.append(f"{attempt.hint}: {''.join(c for c in why if c.isprintable())[:100]}")
    return f"{report.reason} ({'; '.join(rejected)})"


async def evaluate(
    cases: Sequence[SeededBug],
    create: SandboxFactory,
    spawner: Spawner,
    runs_dir: Path,
    workdir: Path,
    *,
    hints: tuple[str, ...] = tuple(HINTS),
    web: WebFactory | None = None,
) -> list[CaseResult]:
    """One case at a time, so costs stay readable. A case that errors counts as unresolved."""
    results: list[CaseResult] = []
    for case in cases:
        seconds = spawner.max_seconds if isinstance(spawner, MeteredSpawner) else None
        started = time.monotonic()
        try:
            # Agents stop themselves at the limit; this also ends the test runs between them.
            async with asyncio.timeout(None if seconds is None else seconds + GRACE_S):
                results.append(
                    await evaluate_case(
                        case, create, spawner, runs_dir, workdir, hints=hints, web=web
                    )
                )
        except (LLMError, SandboxError, OSError, TimeoutError) as error:
            results.append(
                CaseResult(
                    name=case.name,
                    stage="ERROR",
                    resolved=False,
                    reason=str(error) or "timed out",
                    unpriced=True,  # what it spent before this is lost: never show it as free
                    seconds=time.monotonic() - started,
                )
            )
    return results


def summary(results: Sequence[CaseResult]) -> str:
    lines = [
        f"{'PASS' if r.resolved else 'FAIL'}  {r.name:<16} {r.stage:<13} "
        f"{cost_text(r.cost_usd, r.unpriced)} {r.seconds:6.0f}s  {r.reason[:120]}".rstrip()
        for r in results
    ]
    resolved = sum(r.resolved for r in results)
    total_cost = sum(r.cost_usd for r in results)
    total = cost_text(total_cost, any(r.unpriced for r in results))
    lines.append(f"resolved {resolved}/{len(results)}, cost {total}")
    return "\n".join(lines)


async def git_apply(root: Path, diff: str) -> bool:
    git = find_program("git")
    if git is None:
        raise SandboxError("git was not found")
    process = await asyncio.create_subprocess_exec(
        git,
        "-c",
        "core.autocrlf=false",
        "apply",
        "-",
        cwd=root,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await process.communicate(diff.encode("utf-8"))
    return process.returncode == 0


async def _passes_hidden_check(case: SeededBug, fixed: Path, create: SandboxFactory) -> bool:
    sandbox = await create(fixed)
    try:
        await sandbox.write_text(HIDDEN_TEST, case.hidden_test)
        result = await run_suite(sandbox, {}, HIDDEN_TEST)
    finally:
        await sandbox.close()
    return result is not None and result.code == 0 and bool(result.passed)
