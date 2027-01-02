"""A triggered issue -> fix -> review -> draft PR, with what happened written back on the issue.

The webhook has already checked that whoever asked may write to the repository. The issue's text is
still untrusted: it only reaches models, which work in a sandbox. Every comment here is written by
code. Without `push`, nothing is written to GitHub and the patch is only saved.
"""

import asyncio
import sqlite3
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from hashlib import sha256
from pathlib import Path
from typing import Literal

from drydock.agents.steward import MARKER, IssueRequested, is_stop_command, may_command
from drydock.core.blackboard import Blackboard, run_lock
from drydock.core.messages import FrozenModel
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.trace import new_run_id, redact, traced_run
from drydock.integrations.github_api import (
    MAX_LISTED_ITEMS,
    Comment,
    GitHub,
    GitHubError,
    Issue,
)
from drydock.integrations.safe_text import safe_markdown
from drydock.memory.memory import Memory
from drydock.pipelines.fix_issue import FixReport, fix_issue
from drydock.pipelines.publish import describe_fix, issue_text, open_fix_pr
from drydock.pipelines.review_fix import FixReview, pr_opened, review_fix
from drydock.pipelines.solo import solve_issue
from drydock.pipelines.steward_pr import REFUSED, STOPPED, StewardState, pull_key
from drydock.pipelines.verify import unified
from drydock.sandbox.base import ExecSandbox

MAX_REASON = 300

Checkout = Callable[[str], AbstractAsyncContextManager[ExecSandbox]]


class IssueResult(FrozenModel):
    outcome: Literal["PR_OPENED", "DRY_RUN", "NOT_FIXED", "SKIPPED"]
    reason: str = ""
    url: str = ""
    run_id: str = ""
    patch: Path | None = None


async def fix_from_issue(
    github: GitHub,
    request: IssueRequested,
    *,
    checkout: Checkout,
    spawner: Spawner,
    state: StewardState,
    runs_dir: Path,
    push: bool,
    secrets: tuple[str, ...] = (),
    memory: Memory | None = None,
    mode: Literal["pipeline", "solo"] = "pipeline",
) -> IssueResult:
    """`memory` must be the one of `github.repo`."""
    number = request.number
    key = pull_key(github.repo, number)
    claim = "issue-push" if push else "issue-dry"

    async def say(text: str) -> None:
        if push:
            footer = "To stop Drydock here, comment `@drydock stop` on a line of its own."
            await github.comment(number, f"{MARKER}\n{text}\n\n_{footer}_")

    def give_back_if_timed_out() -> None:
        # The time limit is no verdict on the issue: adding the label again should work (capped).
        if isinstance(spawner, MeteredSpawner) and spawner.timed_out:
            state.run_failed(key, what, claim)

    if state.stopped(key):
        return IssueResult(outcome="SKIPPED", reason=STOPPED)
    if (await github.issue(number)).state != "open":
        return IssueResult(outcome="SKIPPED", reason="the issue is closed")
    comments = await github.comments(number)
    if await _stopped(github, comments):
        state.stop(key)
        return IssueResult(outcome="SKIPPED", reason=STOPPED)
    # The oldest come first, so a recent stop could be among those not read.
    if len(comments) >= MAX_LISTED_ITEMS:
        return IssueResult(
            outcome="SKIPPED", reason="too many comments to be sure nobody said stop"
        )
    # The title and body as they were when the writer asked: an edit made since is not read.
    issue = Issue(number=number, title=request.title, body=request.body)
    text = issue_text(issue, [c for c in comments if not c.body.startswith(MARKER)])
    what = sha256(text.encode()).hexdigest()
    refused = _about_issue(state.claim(key, what, claim))
    if refused:
        # A label and an assignment often arrive together: only a typed command gets a reply.
        if request.trigger == "comment":
            await say(f"**Drydock did not start:** {refused}.")
        return IssueResult(outcome="SKIPPED", reason=refused)

    run_id = new_run_id()
    publishing = False
    with run_lock(runs_dir, run_id):
        board = Blackboard.open(runs_dir, run_id)
        named = f"{github.repo}#{number}"
        title = request.title[:200]
        # The job's trace holds every run it makes; this run's folder gets its own too.
        with traced_run(
            spawner.tracer, runs_dir / run_id, repo=github.repo, issue=named, title=title
        ):
            try:
                await say(f"**Drydock is working on this issue** (run `{run_id}`).")
                base = await github.default_branch()
                tip = await github.branch_tip(base)
                if tip is None:
                    raise GitHubError(f"no branch {base!r}")
                async with checkout(tip) as sandbox:
                    # For the review: taken before any agent can change the code.
                    kept = await sandbox.snapshot() if push else None
                    try:
                        solve = solve_issue if mode == "solo" else fix_issue
                        report = await solve(text, sandbox, spawner, board, memory=memory)
                        patch = _save(runs_dir / run_id, report, run_id)
                        if report.stage != "VERIFIED" or report.fix is None:
                            give_back_if_timed_out()
                            await say(_not_fixed(report, secrets))
                            return IssueResult(
                                outcome="NOT_FIXED",
                                reason=report.reason,
                                run_id=run_id,
                                patch=patch,
                            )
                        if kept is None:
                            return IssueResult(outcome="DRY_RUN", run_id=run_id, patch=patch)
                        review = await review_fix(report, kept, spawner, board, secrets=secrets)
                    finally:
                        if kept is not None:
                            await kept.close()
                if not review.passed:
                    why = "found something important" if review.report.blocking else "is incomplete"
                    detail = _first_problem(review, secrets)
                    stopped = f"No pull request: the review {why}: {detail}"
                    spawner.tracer.event("run_stopped", reason=stopped)
                    give_back_if_timed_out()
                    await say(
                        "**No pull request:** the fix passed its tests, but the review "
                        f"{why}: {detail}"
                    )
                    return IssueResult(
                        outcome="NOT_FIXED",
                        reason=f"the review {why}: {detail}",
                        run_id=run_id,
                        patch=patch,
                    )
                description, _ = await describe_fix(text, report, spawner, secrets=secrets)
                if state.stopped(key) or await _stopped(github, await github.comments(number)):
                    state.stop(key)
                    spawner.tracer.event("run_stopped", reason=f"No pull request: {STOPPED}")
                    return IssueResult(
                        outcome="SKIPPED", reason=STOPPED, run_id=run_id, patch=patch
                    )
                publishing = True
                state.no_replay()
                pr = await open_fix_pr(
                    github,
                    report,
                    issue_number=number,
                    base=base,
                    run_id=run_id,
                    secrets=secrets,
                    description=description,
                )
                # At once: the reply below can fail, and `memory sync` needs to know the PR.
                if memory is not None:
                    try:
                        memory.attach_pr(run_id, pr.url)
                    except (sqlite3.Error, OSError, ValueError) as error:
                        spawner.tracer.event("memory_failed", error=redact(str(error), secrets))
            except asyncio.CancelledError:
                # The hard stop at the time limit cancels the whole run.
                if not publishing and isinstance(spawner, MeteredSpawner) and spawner.time_is_up:
                    state.run_failed(key, what, claim)
                raise
            except Exception as error:
                # Docker, the model or GitHub failed: adding the label again should work (capped).
                # Once publishing, only a clear refusal shows that no pull request was opened.
                if not publishing or (isinstance(error, GitHubError) and error.status in REFUSED):
                    state.run_failed(key, what, claim)
                # Only the kind of error: its text may quote code or output.
                try:
                    await say(
                        f"**Drydock stopped on an error** ({type(error).__name__}, run `{run_id}`)."
                    )
                except GitHubError as failed:
                    spawner.tracer.event("issue_reply_failed", error=redact(str(failed), secrets))
                raise
            await say(f"**Draft pull request:** {pr.url}\n\nRead the diff before merging.")
            pr_opened(board, spawner.tracer, pr.url)
            return IssueResult(outcome="PR_OPENED", url=pr.url, run_id=run_id, patch=patch)


async def _stopped(github: GitHub, comments: tuple[Comment, ...]) -> bool:
    for comment in comments:
        if comment.bot or comment.body.startswith(MARKER) or not is_stop_command(comment.body):
            continue
        if may_command(await github.permission(comment.user)):
            return True
    return False


def _not_fixed(report: FixReport, secrets: tuple[str, ...]) -> str:
    # The first line only: the rest of a reason can be raw test output. Redacted before it is
    # cut, or part of a key would no longer look like one.
    first = next(iter(redact(report.reason, secrets).splitlines()), "")[:MAX_REASON]
    advice = "Add what is missing in a comment, then comment `@drydock fix`."
    return f"**No fix** ({report.stage}): {safe_markdown(first, secrets)}\n\n{advice}"


def _first_problem(review: FixReview, secrets: tuple[str, ...]) -> str:
    """The first blocking claim, else why the review is incomplete: one line, safe to post."""
    report = review.report
    if report.blocking:
        found = next(f for f in (*report.findings, *report.carried) if f.severity == "important")
        text = f"{found.path}:{found.line} {found.claim}"
    else:
        text = report.problems[0]
    first = next(iter(redact(text, secrets).splitlines()), "")[:MAX_REASON]
    return safe_markdown(first, secrets)


def _about_issue(refused: str) -> str:
    return refused.replace("commit", "issue text").replace("pull request", "issue")


def _save(folder: Path, report: FixReport, run_id: str) -> Path | None:
    if report.fix is None:
        return None
    path = folder / "fix.patch"
    diff = report.fix.diff
    # With its test, so it applies as it was verified. First: see `unified` on empty files.
    if report.repro is not None and report.test_content:
        test, _, _ = unified({}, {report.repro.test_path: report.test_content})
        diff = test + diff
    path.write_text(diff, encoding="utf-8", errors="replace", newline="\n")
    return path
