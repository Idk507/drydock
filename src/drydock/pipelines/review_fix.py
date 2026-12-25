"""Verified fix -> review -> may it become a PR? The step between `fix_issue` and `publish`.

It runs `review_pr` as `ship` does (default depth; any important finding, or an incomplete
review, holds the change back) on exactly what would be published: the patch and its test.
The run moves to REVIEWED once there is a verdict, and on to NO_VALID_FIX if it blocks. A
confirmed important finding is a verdict even when the review did not finish. An unfinished
review that found nothing important is none, so the run stays at VERIFIED.
"""

from drydock.core.blackboard import Blackboard, Stage
from drydock.core.messages import FrozenModel
from drydock.core.subagent import Spawner
from drydock.core.trace import Tracer
from drydock.pipelines.fix_issue import FixReport
from drydock.pipelines.review_pr import ReviewReport, review_pr, scrubbed
from drydock.pipelines.verify import unified
from drydock.sandbox.base import ExecSandbox


class FixReview(FrozenModel):
    report: ReviewReport

    @property
    def passed(self) -> bool:
        return self.report.complete and not self.report.blocking


async def review_fix(
    fix: FixReport,
    sandbox: ExecSandbox,
    spawner: Spawner,
    board: Blackboard,
    *,
    secrets: tuple[str, ...] = (),
) -> FixReview:
    """`sandbox` holds the code the fix was verified on; the change is applied to it here."""
    if fix.fix is None or fix.repro is None:
        raise ValueError("only a verified fix is reviewed")
    before = {c.path: c.before for c in fix.fix.changes if c.before is not None}
    after = {c.path: c.after for c in fix.fix.changes}
    after[fix.repro.test_path] = fix.test_content
    for path, content in after.items():
        await sandbox.write_text(path, content)
    diff, _, _ = unified(before, after)
    report = await review_pr(diff, sandbox, spawner, secrets=secrets)
    report = scrubbed(report, secrets)
    board.put("review", report)
    if report.complete or report.blocking:
        _advance(board, spawner.tracer, "REVIEWED")
    if report.blocking:
        _advance(board, spawner.tracer, "NO_VALID_FIX")
    return FixReview(report=report)


def pr_opened(board: Blackboard, tracer: Tracer, url: str) -> None:
    _advance(board, tracer, "PR_OPENED", url=url)


def _advance(board: Blackboard, tracer: Tracer, stage: Stage, **data: str) -> None:
    board.advance(stage)
    tracer.event("stage", stage=stage, **data)
