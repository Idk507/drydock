"""The Steward's decisions: what an event asks for, who may ask, and what is written back.

No model is involved here. Comments and CI output are untrusted, so code alone decides whether
they are a command; the only models in a steward run are the fixers, inside a sandbox.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from drydock.core.messages import FrozenModel
from drydock.core.untrusted import without_hidden_comments
from drydock.integrations.safe_text import safe_markdown
from drydock.pipelines.verify import Attempt

MARKER = "<!-- drydock-steward -->"
MAX_LOG = 8_000
MAX_LISTED = 20
_WRITERS = frozenset({"admin", "write"})
# A whole line, so a quoted, indented or mid-sentence mention is not a command.
_STOP = re.compile(r"@drydock[ \t]+stop[ \t]*[.!]?[ \t]*", re.IGNORECASE)
_FIX = re.compile(r"@drydock[ \t]+fix[ \t]*[.!]?[ \t]*", re.IGNORECASE)
# A fence and what follows it. A backtick after backticks makes it inline code instead.
_FENCE = re.compile(r"[ ]{0,3}(`{3,}(?=[^`]*$)|~{3,})(.*)")


class CiFailed(FrozenModel):
    kind: Literal["ci_failed"] = "ci_failed"
    number: int
    head_sha: str
    check_run_id: int
    log: str = ""


class StopRequested(FrozenModel):
    kind: Literal["stop"] = "stop"
    number: int
    user: str


class TaskRequested(FrozenModel):
    """A review arrived, or a PR changed and may now conflict. The run reads GitHub itself."""

    kind: Literal["task"] = "task"
    number: int
    head_sha: str
    task: Literal["reviews", "conflicts"]


class Triggers(FrozenModel):
    """What on an issue starts a fix, besides an `@drydock fix` comment."""

    label: str = "drydock"
    assignee: str = ""  # the bot account's login; empty turns assignment off


class IssueRequested(FrozenModel):
    """Start a fix for an issue. The title and body are untrusted."""

    kind: Literal["issue"] = "issue"
    number: int
    user: str
    title: str
    body: str = ""
    trigger: Literal["label", "assignment", "comment"]


class Ignored(FrozenModel):
    kind: Literal["ignored"] = "ignored"
    reason: str


Job = CiFailed | TaskRequested | IssueRequested
Action = Job | StopRequested | Ignored


def is_stop_command(body: str) -> bool:
    """True if a line of the visible text, outside code blocks, is `@drydock stop`."""
    return _has_line(body, _STOP)


def is_fix_command(body: str) -> bool:
    return _has_line(body, _FIX)


def _has_line(body: str, command: re.Pattern[str]) -> bool:
    opened = ""  # the fence of the code block we are inside
    for line in without_hidden_comments(body).splitlines():
        fence = _FENCE.match(line)
        if opened:
            # Only the same character, at least as long and with nothing after it, closes.
            if fence and fence[1].startswith(opened) and not fence[2].strip():
                opened = ""
        elif fence:
            opened = fence[1]
        elif command.fullmatch(line.rstrip()):
            return True
    return False


def may_command(permission: str) -> bool:
    return permission in _WRITERS


def actions(
    event: str, payload: Mapping[str, Any], repo: str, triggers: Triggers | None = None
) -> tuple[Action, ...]:
    """What a verified webhook delivery asks for. Anything unexpected is ignored.
    Without `triggers`, issues are left alone."""
    try:
        if str(payload["repository"]["full_name"]).casefold() != repo.casefold():
            return (Ignored(reason="another repository"),)
        if event == "check_run":
            return _check_run(payload)
        if event == "issue_comment":
            if triggers is not None and "pull_request" not in payload["issue"]:
                return (_issue_comment(payload),)
            return (_comment(payload),)
        if event == "issues" and triggers is not None:
            return (_issue_event(payload, triggers),)
        if event == "pull_request_review" and payload["action"] == "submitted":
            return (_task(payload, "reviews", payload["review"]),)
        if event == "pull_request_review_comment" and payload["action"] == "created":
            return (_task(payload, "reviews", payload["comment"]),)
        if event == "pull_request" and payload["action"] in ("opened", "reopened", "synchronize"):
            return (_task(payload, "conflicts"),)
        return (Ignored(reason="nothing to do"),)
    except (KeyError, TypeError, AttributeError, ValueError):
        return (Ignored(reason="unexpected payload"),)


def _check_run(payload: Mapping[str, Any]) -> tuple[Action, ...]:
    run = payload["check_run"]
    if payload["action"] != "completed" or run["conclusion"] != "failure":
        return (Ignored(reason="not a failed check"),)
    if str((run.get("app") or {}).get("slug", "")).startswith("drydock"):
        return (Ignored(reason="Drydock's own check"),)
    output = run.get("output") or {}
    log = "\n".join(str(output[k]) for k in ("title", "summary", "text") if output.get(k))
    found = tuple(
        CiFailed(
            number=pull["number"],
            # An Actions check on `pull_request` carries the merge commit, not the branch head.
            head_sha=(pull.get("head") or {}).get("sha") or run["head_sha"],
            check_run_id=run["id"],
            log=log[-MAX_LOG:],
        )
        for pull in run["pull_requests"]
    )
    # GitHub lists no pull requests for a check on a fork's commit.
    return found or (Ignored(reason="no pull request from this repository"),)


def _task(
    payload: Mapping[str, Any],
    task: Literal["reviews", "conflicts"],
    written: Mapping[str, Any] | None = None,
) -> Action:
    if written is not None:
        body = written.get("body") or ""
        if written["user"]["type"] == "Bot" or body.startswith(MARKER):
            return Ignored(reason="from a bot or from Drydock")
        if is_stop_command(body):
            number = payload["pull_request"]["number"]
            return StopRequested(number=number, user=written["user"]["login"])
    pull = payload["pull_request"]
    return TaskRequested(number=pull["number"], head_sha=pull["head"]["sha"], task=task)


def _comment(payload: Mapping[str, Any]) -> Action:
    if payload["action"] != "created" or "pull_request" not in payload["issue"]:
        return Ignored(reason="not a new comment on a pull request")
    comment = payload["comment"]
    body = comment.get("body") or ""
    # Bots, Drydock included, give no commands.
    if comment["user"]["type"] == "Bot" or body.startswith(MARKER):
        return Ignored(reason="from a bot or from Drydock")
    if not is_stop_command(body):
        return Ignored(reason="no command")
    return StopRequested(number=payload["issue"]["number"], user=comment["user"]["login"])


def _issue_comment(payload: Mapping[str, Any]) -> Action:
    if payload["action"] != "created":
        return Ignored(reason="not a new comment")
    comment = payload["comment"]
    body = comment.get("body") or ""
    if comment["user"]["type"] == "Bot" or body.startswith(MARKER):
        return Ignored(reason="from a bot or from Drydock")
    number, user = payload["issue"]["number"], comment["user"]["login"]
    if is_stop_command(body):
        return StopRequested(number=number, user=user)
    if not is_fix_command(body):
        return Ignored(reason="no command")
    return _requested(payload["issue"], user, "comment")


def _issue_event(payload: Mapping[str, Any], triggers: Triggers) -> Action:
    if payload["sender"]["type"] == "Bot":
        return Ignored(reason="from a bot")
    user = payload["sender"]["login"]
    action = payload["action"]
    if action == "labeled" and _same(payload["label"]["name"], triggers.label):
        return _requested(payload["issue"], user, "label")
    wanted = triggers.assignee
    if action == "assigned" and wanted and _same(payload["assignee"]["login"], wanted):
        return _requested(payload["issue"], user, "assignment")
    return Ignored(reason="nothing to do")


def _same(name: object, wanted: str) -> bool:
    return str(name).casefold() == wanted.casefold()


def _requested(
    issue: Mapping[str, Any], user: str, trigger: Literal["label", "assignment", "comment"]
) -> Action:
    if issue.get("state", "open") != "open":
        return Ignored(reason="the issue is closed")
    return IssueRequested(
        number=issue["number"],
        user=user,
        title=issue.get("title") or "",
        body=issue.get("body") or "",
        trigger=trigger,
    )


def pushed_comment(
    commit: str, fix: Attempt, failing: Sequence[str], secrets: tuple[str, ...] = ()
) -> str:
    """What changed and how to undo it. Model and test text is defused; the rest is fixed."""
    files = "\n".join(f"- {safe_markdown(c.path, secrets)}" for c in fix.changes)
    tests = "\n".join(f"- {safe_markdown(t, secrets)}" for t in failing[:MAX_LISTED])
    if len(failing) > MAX_LISTED:
        tests += f"\n- and {len(failing) - MAX_LISTED} more"
    return (
        f"{MARKER}\n**Drydock Steward pushed `{commit[:12]}` to fix failing tests.**\n\n"
        f"**What changed** ({fix.changed_lines} lines in {fix.changed_files} file(s))\n\n"
        f"{files}\n\n{safe_markdown(fix.rationale, secrets)}\n\n"
        f"**Tests that failed before and pass now** (in Drydock's sandbox)\n\n{tests}\n\n"
        f"**How to undo**\n\n```\ngit pull\ngit revert {commit}\ngit push\n```\n\n"
        "To stop Drydock on this pull request, someone with write access comments "
        "`@drydock stop` on a line of its own.\n\n_Read the diff before merging._"
    )


def addressed_comment(commit: str, fix: Attempt, count: int, secrets: tuple[str, ...] = ()) -> str:
    files = "\n".join(f"- {safe_markdown(c.path, secrets)}" for c in fix.changes)
    return (
        f"{MARKER}\n**Drydock Steward pushed `{commit[:12]}` to address {count} review "
        f"comment(s).**\n\n{files}\n\n{safe_markdown(fix.rationale, secrets)}\n\n"
        "The tests that passed before still pass in Drydock's sandbox. That does not show the "
        f"comments were understood: please check.\n\n{_undo(f'git revert {commit}')}"
    )


def merged_comment(
    commit: str, base: str, resolved: Sequence[str], secrets: tuple[str, ...] = ()
) -> str:
    listed = "\n".join(f"- {safe_markdown(p, secrets)}" for p in resolved)
    how = f"Conflicts resolved by a model in:\n\n{listed}" if resolved else "No conflicts by hand."
    return (
        f"{MARKER}\n**Drydock Steward merged `{safe_markdown(base, secrets)}` into this branch "
        f"(`{commit[:12]}`).**\n\n{how}\n\nThe tests passed on the merged code in Drydock's "
        f"sandbox.\n\n{_undo(f'git revert -m 1 {commit}')}"
    )


def _undo(command: str) -> str:
    return (
        f"**How to undo**\n\n```\ngit pull\n{command}\ngit push\n```\n\n"
        "To stop Drydock on this pull request, someone with write access comments "
        "`@drydock stop` on a line of its own.\n\n_Read the diff before merging._"
    )
