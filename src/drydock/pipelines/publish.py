"""Turn finished results into GitHub operations. Code, not a model, decides what is sent.

The PR Author agent may write the title and description; without it the PR text is a template.
Either way the agents' sentences go in after defusing them, so nothing a model wrote can ping,
close or link anything.
"""

import asyncio
import re
from collections.abc import Sequence

from drydock.agents.pr_author import PRDescription, pr_author_spec
from drydock.core.subagent import Spawner
from drydock.core.tools import ToolRegistry
from drydock.core.trace import key_like, redact
from drydock.core.untrusted import fenced, visible, without_hidden_comments
from drydock.integrations.github_api import (
    TRUSTED_AUTHORS,
    Comment,
    FileUpdate,
    GitHub,
    GitHubError,
    Issue,
    PullRequest,
    ReviewComment,
)
from drydock.integrations.safe_text import safe_markdown
from drydock.llm.pricing import CostLedger, prices_of
from drydock.memory.feedback import REVIEW_MARKER
from drydock.pipelines.fix_issue import FixReport
from drydock.pipelines.review_pr import ReviewReport, render, scrubbed

MAX_TITLE = 72
MAX_DESCRIPTION = 4_000
AUTHOR_TIMEOUT_S = 90.0
# The title is also the commit message, where these would stop CI from running on the PR.
_SKIP_CI = re.compile(r"(?i)\[(?:skip ci|ci skip|no ci|skip actions|actions skip)\]")


def issue_text(issue: Issue, comments: Sequence[Comment]) -> str:
    """The report to work from: the issue, plus what people with a say in the repo added.
    Anyone can comment on a public issue, so other comments are left out."""
    # Each part is cleaned by itself, so an unclosed comment can't hide the parts after it.
    parts = [without_hidden_comments(issue.title), without_hidden_comments(issue.body)]
    parts += [
        f"Comment from a maintainer:\n{without_hidden_comments(c.body)}"
        for c in comments
        if c.author_association in TRUSTED_AUTHORS
    ]
    return "\n\n".join(p for p in parts if p).strip()


async def describe_fix(
    issue: str,
    report: FixReport,
    spawner: Spawner,
    *,
    secrets: Sequence[str] = (),
) -> tuple[PRDescription | None, float]:
    """The PR Author's text for a verified fix, and what it cost. None, whatever went wrong,
    means the template is used: a verified fix is never lost over its description."""
    if report.fix is None or report.repro is None:
        return None, 0.0
    ledger = CostLedger(prices_of(spawner.client))
    try:

        def clean(text: str) -> str:
            return spawner.tracer.redact(redact(text, secrets))

        task = (
            f"{fenced('issue', clean(without_hidden_comments(issue)))}\n\n"
            f"The verified diff:\n{fenced('diff', clean(report.fix.diff))}\n\n"
            f"Test result: {report.repro.test_path!r} failed without the change and passes with "
            "it, and the tests that passed before still pass. Its output without the change:\n"
            f"{fenced('output', clean(report.failure_output)[-4000:])}"
        )
        async with asyncio.timeout(AUTHOR_TIMEOUT_S):
            result = await spawner.spawn(
                pr_author_spec(feature=_is_feature(report)),
                task,
                tools=ToolRegistry(),
                output_type=PRDescription,
                ledger=ledger,
            )
        description = result.output
    except Exception as error:  # cancellation still propagates
        spawner.tracer.event("pr_author_failed", error=f"{type(error).__name__}: {error}")
        description = None
    return description, ledger.total_usd


def _is_feature(report: FixReport) -> bool:
    return report.triage is not None and report.triage.type == "feature"


def _title(text: str, secrets: tuple[str, ...]) -> str:
    one_line = " ".join(_SKIP_CI.sub("", visible(text)).split())
    return safe_markdown(one_line, secrets)[:MAX_TITLE]


async def open_fix_pr(
    github: GitHub,
    report: FixReport,
    *,
    issue_number: int,
    base: str,
    run_id: str,
    secrets: Sequence[str] = (),
    description: PRDescription | None = None,
) -> PullRequest:
    if report.stage != "VERIFIED" or report.fix is None or report.repro is None:
        raise GitHubError("only a verified fix is published")
    files = [FileUpdate(path=c.path, before=c.before, after=c.after) for c in report.fix.changes]
    files.append(FileUpdate(path=report.repro.test_path, before=None, after=report.test_content))
    for update in files:
        # Compared by value, so swapping one key for another is caught too.
        if key_like(update.after, secrets) - key_like(update.before or "", secrets):
            raise GitHubError(f"{update.path} would add something that looks like a key")

    keys = tuple(secrets)
    summary = report.triage.summary if report.triage else f"issue {issue_number}"
    kind = "feat" if _is_feature(report) else "fix"
    heading = "Approach" if _is_feature(report) else "Root cause"
    title = _title(f"{kind}: {summary}", keys)
    checks = (
        f"**Checks Drydock ran**\n\n"
        f"- `{report.repro.test_path}` fails without the change and passes with it.\n"
        f"- Tests that passed before still pass.\n"
        f"- {report.fix.changed_lines} lines changed in {report.fix.changed_files} file(s)."
    )
    cause = report.localization.root_cause_hypothesis if report.localization else ""
    text = (
        f"**{heading}**\n\n{safe_markdown(cause, keys)}\n\n"
        f"**Change**\n\n{safe_markdown(report.fix.rationale, keys)}\n\n"
        f"{checks}"
    )
    if description and description.title.strip() and description.body.strip():
        written = description.title.strip()
        if not re.match(rf"{kind}(\([^)]*\))?!?:", written):
            written = f"{kind}: {written}"
        title = _title(written, keys)
        prose = safe_markdown(visible(description.body.strip()), keys)[:MAX_DESCRIPTION]
        # After the checks, so it can neither pose as them nor swallow them in an open block.
        text = f"{checks}\n\n**Description (written by a model)**\n\n{prose}"
    body = (
        f"Fixes #{issue_number}\n\n{text}\n\n"
        "_Opened as a draft by Drydock from an issue's text. Read the diff before merging._"
    )
    return await github.open_draft_pr(
        branch=f"drydock/issue-{issue_number}-{run_id}",
        base=base,
        title=title,
        body=body,
        message=f"{title}\n\nFixes #{issue_number}",
        files=files,
    )


async def post_review(
    github: GitHub,
    number: int,
    commit: str,
    report: ReviewReport,
    *,
    secrets: Sequence[str] = (),
) -> None:
    keys = tuple(secrets)
    report = scrubbed(report, keys)
    comments = [
        ReviewComment(
            path=f.path,
            line=f.line,
            body=f"{REVIEW_MARKER}\n"
            + safe_markdown(
                f"**{f.severity}** ({f.angle}): {f.claim}\n\nTrigger: {f.evidence}", keys
            ),
        )
        for f in report.findings
        if f.inline
    ]
    elsewhere = tuple(f for f in report.findings if not f.inline)
    body = f"{REVIEW_MARKER}\n{safe_markdown(render(report, listed=elsewhere), keys)}"
    await github.review(number, commit, body, comments)
