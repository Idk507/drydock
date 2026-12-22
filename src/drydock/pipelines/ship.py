"""A local branch -> checks -> plain push -> draft pull request.

`plan_ship` only reads the checkout. `publish` is the one step where anything leaves the machine.
Review and the steward loop are the existing pipelines; the command wires them up.
"""

import asyncio
import re
from collections.abc import Sequence

from drydock.core.messages import FrozenModel
from drydock.core.trace import key_like, redact
from drydock.integrations.github_api import GitHub, GitHubError, PullRequest, is_plain_branch
from drydock.integrations.local_git import Checkout
from drydock.sandbox.base import is_secret_path

# With no context lines, a changed pointer shows only its new "oid" line.
_LFS_POINTER = re.compile(r"^\+oid sha256:[0-9a-f]{64}\r?$", re.MULTILINE)
MAX_TITLE = 72
MAX_LISTED_COMMITS = 50


class ShipError(Exception):
    pass


class ShipPlan(FrozenModel):
    remote: str
    branch: str
    base: str
    head: str
    subjects: tuple[str, ...]
    diff: str
    since: str  # the base commit the scans started from


class Shipped(FrozenModel):
    pull: PullRequest
    created: bool  # False: the branch already had an open pull request


def plan_ship(
    checkout: Checkout,
    *,
    remote: str = "origin",
    base: str = "",
    secrets: Sequence[str] = (),
) -> ShipPlan:
    """What would be shipped, or `ShipError` saying why not."""
    if not remote or remote.startswith("-"):
        raise ShipError(f"not a remote name: {remote!r}")
    branch = checkout.branch()
    if not branch:
        raise ShipError("HEAD is detached; switch to a feature branch")
    default = checkout.default_branch(remote)
    base = base or default or "main"
    if not is_plain_branch(base):
        raise ShipError(f"not a branch name: {base!r}")
    _refuse_branch(branch, default, base)
    # The remote's copy, not the local one: unpushed commits on a local base would be sent too.
    since = checkout.commit(f"refs/remotes/{remote}/{base}")
    if not since:
        raise ShipError(f"no {remote}/{base} here; run `git fetch {remote}` or give --base")
    head = checkout.commit(f"refs/heads/{branch}")
    subjects = checkout.subjects(since, head)
    if not subjects:
        raise ShipError(f"{branch} has no commits that {remote}/{base} lacks")

    for path in checkout.touched(since, head):
        if is_secret_path(path):
            raise ShipError(f"{path} normally holds credentials; take it out of the history")
    added = "\n".join(
        line for line in checkout.patches(since, head).split("\n") if not line.startswith("-")
    )
    # The push would upload the real file, which these scans can't see.
    if _LFS_POINTER.search(added):
        raise ShipError("the commits add Git LFS files; push those yourself after checking them")
    if key_like(added, secrets) or key_like(checkout.messages(since, head), secrets):
        raise ShipError(
            "the commits add something that looks like a key; rewrite them without it, "
            "and revoke it if it is real"
        )
    return ShipPlan(
        remote=remote,
        branch=branch,
        base=base,
        head=head,
        subjects=subjects,
        diff=checkout.diff(since, head),
        since=since,
    )


async def publish(
    github: GitHub,
    checkout: Checkout,
    plan: ShipPlan,
    *,
    title: str = "",
    secrets: Sequence[str] = (),
) -> Shipped:
    """Push the planned commit and open a draft PR, or reuse the branch's open one. Everything
    GitHub can refuse us for is asked first, so a refusal leaves nothing pushed."""
    default = await github.default_branch()
    _refuse_branch(plan.branch, default, plan.base)
    tip = await github.branch_tip(plan.base)
    if tip is None:
        raise ShipError(f"{github.repo} has no branch {plan.base!r}")
    if tip != plan.since:  # commits the scans skipped might no longer be on the base
        raise ShipError(f"{plan.base} has moved on GitHub; run `git fetch {plan.remote}` first")
    if await github.protected(plan.branch):
        raise ShipError(f"{plan.branch!r} is protected")
    existing = await github.open_pr_for(plan.branch)
    if existing is not None and existing.base != plan.base:
        raise ShipError(
            f"#{existing.number} already takes {plan.branch} into {existing.base}; "
            f"use --base {existing.base}"
        )

    await asyncio.to_thread(checkout.push, plan.remote, plan.head, plan.branch)
    if existing is not None:
        return Shipped(pull=existing, created=False)

    keys = tuple(secrets)
    listed = [f"- {s}" for s in plan.subjects[:MAX_LISTED_COMMITS]]
    if len(plan.subjects) > MAX_LISTED_COMMITS:
        listed.append(f"- and {len(plan.subjects) - MAX_LISTED_COMMITS} more")
    body = "\n".join([*listed, "", "_Opened as a draft by `drydock ship`._"])
    try:
        pull = await github.create_draft_pr(
            branch=plan.branch,
            base=plan.base,
            title=redact(title or plan.subjects[-1], keys)[:MAX_TITLE],
            body=redact(body, keys),
        )
    except GitHubError as error:
        raise ShipError(
            f"{plan.branch} was pushed, but no pull request was opened: {error}"
        ) from None
    return Shipped(pull=pull, created=True)


def steward_hint(repo: str, number: int) -> str:
    command = f"uv run drydock steward --github {repo} --pr {number}"
    return (
        "If CI fails, run the steward:\n"
        f"  {command}          # dry run: saves a patch\n"
        f"  {command} --push   # pushes the fix\n"
        "Comment `@drydock stop` on the pull request to stop it."
    )


def _refuse_branch(branch: str, default: str, base: str) -> None:
    never = {name.casefold() for name in ("main", "master", default, base) if name}
    if branch.casefold() in never:
        raise ShipError(f"Drydock never pushes to {branch!r}; make a feature branch")
    if not is_plain_branch(branch):
        raise ShipError(f"not a plain branch name: {branch!r}")
