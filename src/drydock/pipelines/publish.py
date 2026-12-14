"""Turn finished results into GitHub operations. Code, not a model, decides what is sent.

The PR text is a template with the agents' sentences put in after defusing them, so no model
call happens here and nothing a model wrote can ping, close or link anything.
"""

from collections.abc import Sequence

from drydock.core.trace import key_like
from drydock.core.untrusted import without_hidden_comments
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
from drydock.pipelines.fix_issue import FixReport
from drydock.pipelines.review_pr import ReviewReport, render, scrubbed

MAX_TITLE = 72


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


async def open_fix_pr(
    github: GitHub,
    report: FixReport,
    *,
    issue_number: int,
    base: str,
    run_id: str,
    secrets: Sequence[str] = (),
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
    title = safe_markdown(f"fix: {' '.join(summary.split())}", keys)[:MAX_TITLE]
    cause = report.localization.root_cause_hypothesis if report.localization else ""
    body = (
        f"Fixes #{issue_number}\n\n"
        f"**Root cause**\n\n{safe_markdown(cause, keys)}\n\n"
        f"**Change**\n\n{safe_markdown(report.fix.rationale, keys)}\n\n"
        f"**Checks Drydock ran**\n\n"
        f"- `{report.repro.test_path}` fails without the change and passes with it.\n"
        f"- Tests that passed before still pass.\n"
        f"- {report.fix.changed_lines} lines changed in {report.fix.changed_files} file(s).\n\n"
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
            body=safe_markdown(
                f"**{f.severity}** ({f.angle}): {f.claim}\n\nTrigger: {f.evidence}", keys
            ),
        )
        for f in report.findings
        if f.inline
    ]
    elsewhere = tuple(f for f in report.findings if not f.inline)
    body = safe_markdown(render(report, listed=elsewhere), keys)
    await github.review(number, commit, body, comments)
