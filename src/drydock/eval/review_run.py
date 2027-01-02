"""Run `review_pr` on the labelled changes and count what it catches and what it invents."""

import time
from collections.abc import Sequence
from pathlib import Path

from drydock.core.messages import FrozenModel
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.eval.review_cases import ReviewCase
from drydock.eval.run import SandboxFactory
from drydock.llm.client import LLMError
from drydock.pipelines.review_pr import ReviewReport, review_pr
from drydock.sandbox.base import SandboxError

NEAR = 3  # lines: how close a finding must be to the planted defect


class ReviewResult(FrozenModel):
    name: str
    planted: bool
    caught: bool = False
    important: bool = False  # the planted defect was reported as important
    false_alarms: int = 0  # important findings that point at nothing planted
    complete: bool = True
    seconds: float = 0.0
    reason: str = ""
    cost_usd: float = 0.0
    unpriced: bool = False
    tokens: int | None = None


def score(case: ReviewCase, report: ReviewReport) -> ReviewResult:
    def hits(line: int) -> bool:
        return case.defect_line is not None and abs(line - case.defect_line) <= NEAR

    return ReviewResult(
        name=case.name,
        planted=case.defect_line is not None,
        caught=any(f.path == case.path and hits(f.line) for f in report.findings),
        important=any(
            f.severity == "important" and f.path == case.path and hits(f.line)
            for f in report.findings
        ),
        false_alarms=sum(
            f.severity == "important" and not (f.path == case.path and hits(f.line))
            for f in report.findings
        ),
        complete=report.complete,
        reason="; ".join(report.problems),
    )


async def evaluate_reviews(
    cases: Sequence[ReviewCase],
    create: SandboxFactory,
    spawner: Spawner,
    workdir: Path,
    max_seconds: float | None = None,
    max_tokens: int | None = None,
    max_usd: float | None = None,
) -> list[ReviewResult]:
    """The limits are for the whole evaluation. One case at a time.

    A case that errors counts as incomplete and caught nothing."""
    results: list[ReviewResult] = []
    metered = MeteredSpawner(
        spawner.client,
        spawner.tracer,
        hooks=spawner.hooks,
        skills=spawner.skills,
        learned=spawner.learned,
        offered=spawner.offered,
        caps=spawner.caps,
        max_usd=max_usd,
        max_seconds=max_seconds,
        max_tokens=max_tokens,
    )
    for case in cases:
        started = time.monotonic()
        calls, counted = len(metered.spent), len(metered.used_tokens)
        repo = workdir / case.name
        try:
            case.write(repo)
            sandbox = await create(repo)
            try:
                result = score(case, await review_pr(case.diff, sandbox, metered))
            finally:
                await sandbox.close()
        except (LLMError, SandboxError, OSError) as error:
            result = ReviewResult(
                name=case.name,
                planted=case.defect_line is not None,
                complete=False,
                reason=str(error),
            )
        spent = metered.spent[calls:]
        tokens = sum(metered.used_tokens[counted:])
        results.append(
            result.model_copy(
                update={
                    "seconds": time.monotonic() - started,
                    "cost_usd": sum(cost for cost, _ in spent),
                    "unpriced": any(unknown for _, unknown in spent),
                    "tokens": tokens,
                }
            )
        )
    return results


def review_summary(results: Sequence[ReviewResult]) -> str:
    lines = []
    for r in results:
        verdict = ("caught" if r.caught else "MISSED") if r.planted else "sound"
        note = "" if r.complete else "  incomplete"
        lines.append(
            f"{r.name:<16} {verdict:<7} false alarms {r.false_alarms}  {r.seconds:6.0f}s{note}"
        )
        if not r.complete and r.reason:
            lines.append(f"    {r.reason}")
    planted = [r for r in results if r.planted]
    alarms = sum(r.false_alarms for r in results)
    lines.append(
        f"caught {sum(r.caught for r in planted)}/{len(planted)}, "
        f"false alarms {alarms}, incomplete {sum(not r.complete for r in results)}"
    )
    lines.append(_rates(sum(r.caught for r in planted), alarms, len(planted)))
    return "\n".join(lines)


def _rates(caught: int, alarms: int, planted: int) -> str:
    """Precision counts a defect once, however many findings point at it."""

    def percent(part: int, whole: int) -> str:
        return f"{part / whole:.0%}" if whole else "n/a"

    return f"precision {percent(caught, caught + alarms)}, recall {percent(caught, planted)}"
