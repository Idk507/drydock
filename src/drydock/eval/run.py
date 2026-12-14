"""Run `fix_issue` on the seeded bugs and count how many it really fixes.

A case is resolved only if the patch applies to a clean copy and passes the hidden check there.
The patched code is run in a sandbox like any other; only `git apply` touches it on the host.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from drydock.core.agent import AgentSpec
from drydock.core.blackboard import Blackboard
from drydock.core.messages import AgentResult, FrozenModel
from drydock.core.subagent import Spawner
from drydock.core.tools import ToolRegistry
from drydock.core.trace import new_run_id
from drydock.eval.seeded_bugs import HIDDEN_TEST, SeededBug
from drydock.llm.client import LLMError
from drydock.pipelines.fix_issue import fix_issue
from drydock.pipelines.verify import run_suite
from drydock.sandbox.base import ExecSandbox, SandboxError

# A sandbox holding a copy of the given folder.
SandboxFactory = Callable[[Path], Awaitable[ExecSandbox]]


@dataclass(frozen=True)
class _MeteredSpawner(Spawner):
    """Adds up what agents cost, so a run that aborts still reports what it spent."""

    costs: list[float] = field(default_factory=list)

    async def spawn[T: FrozenModel](
        self, spec: AgentSpec, task: str, *, tools: ToolRegistry, output_type: type[T]
    ) -> AgentResult[T]:
        result = await super().spawn(spec, task, tools=tools, output_type=output_type)
        self.costs.append(result.cost_usd)
        return result


class CaseResult(FrozenModel):
    name: str
    stage: str
    resolved: bool
    reason: str = ""
    cost_usd: float = 0.0
    seconds: float = 0.0


async def evaluate_case(
    case: SeededBug, create: SandboxFactory, spawner: Spawner, runs_dir: Path, workdir: Path
) -> CaseResult:
    started = time.monotonic()
    repo = workdir / case.name
    case.write(repo)
    metered = _MeteredSpawner(spawner.client, spawner.tracer)
    try:
        sandbox = await create(repo)
        try:
            report = await fix_issue(
                case.issue, sandbox, metered, Blackboard.open(runs_dir, new_run_id())
            )
        finally:
            await sandbox.close()
    except (LLMError, SandboxError, OSError) as error:
        return CaseResult(
            name=case.name,
            stage="ERROR",
            resolved=False,
            reason=str(error),
            cost_usd=sum(metered.costs),
            seconds=time.monotonic() - started,
        )

    reason = report.reason
    resolved = False
    if report.fix is not None:
        fixed = workdir / f"{case.name}-fixed"
        # An error here must not lose what the run already cost.
        try:
            case.write(fixed)
            if not await _git_apply(fixed, report.fix.diff):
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
        seconds=time.monotonic() - started,
    )


async def evaluate(
    cases: Sequence[SeededBug],
    create: SandboxFactory,
    spawner: Spawner,
    runs_dir: Path,
    workdir: Path,
) -> list[CaseResult]:
    """One case at a time, so costs stay readable. A case that errors counts as unresolved."""
    results: list[CaseResult] = []
    for case in cases:
        try:
            results.append(await evaluate_case(case, create, spawner, runs_dir, workdir))
        except (LLMError, SandboxError, OSError) as error:
            results.append(
                CaseResult(name=case.name, stage="ERROR", resolved=False, reason=str(error))
            )
    return results


def summary(results: Sequence[CaseResult]) -> str:
    lines = [
        f"{'PASS' if r.resolved else 'FAIL'}  {r.name:<16} {r.stage:<13} "
        f"${r.cost_usd:.4f} {r.seconds:6.0f}s  {r.reason[:120]}".rstrip()
        for r in results
    ]
    resolved = sum(r.resolved for r in results)
    total_cost = sum(r.cost_usd for r in results)
    lines.append(f"resolved {resolved}/{len(results)}, cost ${total_cost:.4f}")
    return "\n".join(lines)


async def _git_apply(root: Path, diff: str) -> bool:
    process = await asyncio.create_subprocess_exec(
        "git",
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
