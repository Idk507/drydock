"""A pull request conflicts with its base branch: merge the base in, and test the result.

Code works out the merge from three commits (merge base, PR head, base tip): a file only one side
changed is taken from that side, and a file both changed is merged by `git merge-file`. A model
sees only what that leaves in conflict. Renames are not followed: they show up as a deletion
against a change, which is left to a person.
"""

from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from drydock.agents.fixer import is_protected, resolver_spec
from drydock.core.caps import Caps
from drydock.core.subagent import Spawner
from drydock.core.untrusted import fenced
from drydock.integrations.github_api import GitHub, GitHubError, TreeEntry
from drydock.integrations.local_git import MARKERS, GitError, merge_text
from drydock.pipelines.fix_ci import CiReport
from drydock.pipelines.fixers import run_fixers
from drydock.pipelines.forgery import suspicious_lines
from drydock.pipelines.runners import TestRunner, detect_runner
from drydock.pipelines.verify import (
    Attempt,
    Baseline,
    FileChange,
    _like,
    best,
    best_effort_passes,
    still_passes,
    unified,
)
from drydock.sandbox.base import ExecSandbox, is_secret_path

MAX_MERGED_FILES = 300
MAX_CONFLICTED = 5
_FILES = ("100644", "100755")
_LOCKS = ("uv.lock", "poetry.lock", "package-lock.json", "yarn.lock", "pdm.lock")

# (commit, files to lay over it; None deletes) -> a sandbox holding the result.
Overlay = Mapping[str, bytes | None]
Checkout = Callable[..., AbstractAsyncContextManager[ExecSandbox]]


class CannotMerge(Exception):
    """A person has to do this merge. The message says why."""


@dataclass(frozen=True)
class MergePlan:
    merge_base: str
    entries: Mapping[str, TreeEntry | None]  # taken from the base branch; None deletes
    merged: Mapping[str, str]  # both sides changed it and git merged it
    conflicted: Mapping[str, str]  # with conflict markers
    ours: Mapping[str, str]  # the PR's and the base's text of the conflicted files
    theirs: Mapping[str, str]
    overlay: Overlay  # what turns the PR's head into the merged code
    modes: Mapping[str, str]  # of the files both sides changed


async def plan_merge(github: GitHub, head_sha: str, base_sha: str) -> MergePlan:
    merge_base = await github.merge_base(base_sha, head_sha)
    common = await github.tree(merge_base)
    head = await github.tree(head_sha)
    base = await github.tree(base_sha)
    paths = [
        p
        for p in sorted({*common, *head, *base})
        if base.get(p) != head.get(p) and base.get(p) != common.get(p)
    ]
    if len(paths) > MAX_MERGED_FILES:
        raise CannotMerge(f"the base branch changed {len(paths)} files: too many to merge here")
    entries: dict[str, TreeEntry | None] = {}
    merged: dict[str, str] = {}
    conflicted: dict[str, str] = {}
    ours: dict[str, str] = {}
    theirs: dict[str, str] = {}
    overlay: dict[str, bytes | None] = {}
    modes: dict[str, str] = {}
    for path in paths:
        old, mine, other = common.get(path), head.get(path), base.get(path)
        if mine == old:  # only the base branch changed it
            entries[path] = other
            if is_secret_path(path):  # carried over by its id, never downloaded
                continue
            if other is not None and other.mode in _FILES:
                overlay[path] = await github.blob(other.sha)
            elif mine is not None and mine.mode in _FILES:
                overlay[path] = None
            continue
        if mine is None or other is None or mine.mode not in _FILES or other.mode not in _FILES:
            raise CannotMerge(
                f"{path} was changed on one side and deleted or replaced on the other"
            )
        if is_secret_path(path) or path.split("/")[0].lower() in (".git", ".github"):
            raise CannotMerge(f"both sides changed {path}, which a person has to merge")
        if old is not None and old.mode not in _FILES:
            raise CannotMerge(f"{path} was a link or submodule")
        # Merged like the text: the side that changed the mode wins.
        modes[path] = other.mode if old is not None and mine.mode == old.mode else mine.mode
        texts = [b"" if e is None else await github.blob(e.sha) for e in (old, mine, other)]
        try:
            data, conflict = merge_text(*texts)
            text = data.decode("utf-8")
            if conflict:
                ours[path] = texts[1].decode("utf-8").replace("\r\n", "\n")
                theirs[path] = texts[2].decode("utf-8").replace("\r\n", "\n")
        except (GitError, UnicodeDecodeError):
            raise CannotMerge(f"both sides changed {path}, which is not plain text") from None
        if conflict:
            if is_protected(path) or path.rsplit("/", 1)[-1] in _LOCKS:
                raise CannotMerge(f"{path} conflicts: tests, config and locks need a person")
            conflicted[path] = text
        else:
            merged[path] = text
        overlay[path] = data
    if len(conflicted) > MAX_CONFLICTED:
        raise CannotMerge(f"{len(conflicted)} files conflict: too many to resolve")
    result = {p for p in head if entries.get(p, head[p]) is not None}
    result |= {p for p, e in entries.items() if e is not None}
    for path in result:
        parts = path.split("/")
        if any("/".join(parts[:n]) in result for n in range(1, len(parts))):
            raise CannotMerge(f"{path}: a file on one side is a folder on the other")
    return MergePlan(merge_base, entries, merged, conflicted, ours, theirs, overlay, modes)


async def resolve_conflicts(
    github: GitHub, head_sha: str, base_sha: str, *, checkout: Checkout, spawner: Spawner
) -> tuple[CiReport, MergePlan | None]:
    """The merged code, tested. On VERIFIED the plan's files plus the report's fix are what to
    commit."""
    try:
        plan = await plan_merge(github, head_sha, base_sha)
    except CannotMerge as error:
        return CiReport(outcome="CANNOT_JUDGE", reason=str(error)), None
    except GitHubError as error:
        if error.status is not None:
            raise
        return CiReport(outcome="CANNOT_JUDGE", reason=str(error)), None

    async with checkout(head_sha, plan.overlay) as sandbox:
        # The merged code says which runner judges it and both sides, before any of it runs.
        runner = await detect_runner(sandbox)
        results: list[tuple[frozenset[str], frozenset[str]]] = []
        for commit in (head_sha, base_sha, plan.merge_base):
            async with checkout(commit) as side:
                found = await best_effort_passes(side, runner)
            if found is None:
                why = f"the tests did not report results on {commit[:12]}"
                return CiReport(outcome="CANNOT_JUDGE", reason=why), None
            results.append(found)
        (mine, mine_red), (other, other_red), (old, _) = results
        # A test that passed on either side must still pass, unless one side itself dropped it.
        required = (mine | other) - (old - mine) - (old - other)
        broken = mine_red | other_red

        if not plan.conflicted:
            reason = await still_passes(sandbox, {}, required, broken, runner)
            outcome = "NO_VALID_FIX" if reason else "VERIFIED"
            return CiReport(outcome=outcome, reason=reason), plan

        async def check(hint: str, changes: Mapping[str, str]) -> Attempt:
            return await _checked(
                sandbox, plan, hint, changes, required, broken, runner, spawner.caps
            )

        task = "Resolve the conflict markers in these files:\n" + fenced(
            "files", "\n".join(plan.conflicted)
        )
        attempts = await run_fixers(
            sandbox,
            spawner,
            task,
            Baseline(passed=required, repro_failed=frozenset(), runner=runner.name),
            (),
            hints=("minimal",),
            max_parallel=1,
            spent=lambda usd: None,
            spec_for=resolver_spec,
            check=check,
        )
    winner = best(list(attempts))
    return (
        CiReport(
            outcome="VERIFIED" if winner else "NO_VALID_FIX",
            reason="" if winner else f"the conflicts were not resolved: {attempts[0].reason}",
            fix=winner,
            attempts=attempts,
        ),
        plan,
    )


def _marker_left(plan: MergePlan, path: str, text: str) -> bool:
    # A bare "=======" is a marker too, unless one side has such a line of its own.
    own = {*plan.ours[path].splitlines(), *plan.theirs[path].splitlines()}
    return any(
        line.startswith(MARKERS) or (line == "=======" and line not in own)
        for line in text.splitlines()
    )


async def _checked(
    sandbox: ExecSandbox,
    plan: MergePlan,
    hint: str,
    changes: Mapping[str, str],
    required: frozenset[str],
    broken: frozenset[str],
    runner: TestRunner,
    caps: Caps,
) -> Attempt:
    # A model writes plain "\n": keep each file's own line endings.
    changes = {p: _like(plan.conflicted.get(p), text) for p, text in changes.items()}
    invented = 0
    reason = ""
    if set(changes) - set(plan.conflicted):
        reason = "it changes files that were not in conflict"
    elif set(plan.conflicted) - set(changes) or any(
        _marker_left(plan, path, text) for path, text in changes.items()
    ):
        reason = "conflict markers are left"
    else:
        known = {
            path: plan.ours[path] + "\n" + plan.theirs[path].replace("\r\n", "\n")
            for path in changes
        }
        for path, text in changes.items():
            lines = set(known[path].splitlines())
            invented += sum(line not in lines for line in text.splitlines())
        if invented > caps.patch_max_lines:
            reason = f"too large: {invented} lines that neither side has"
        elif reaching := suspicious_lines(known, changes, runner):
            reason = f"it reaches into the test runner ({reaching})"
        else:
            reason = await still_passes(sandbox, changes, required, broken, runner)
    # Against the PR's own text, so the saved patch shows what the merge changes in these files.
    before = {path: plan.ours[path] for path in changes if path in plan.ours}
    diff, lines_changed, files = unified(before, changes)
    return Attempt(
        hint=hint,
        ok=not reason,
        reason=reason,
        diff=diff,
        changed_lines=lines_changed,
        changed_files=files,
        changes=tuple(
            FileChange(path=path, before=before.get(path), after=text)
            for path, text in sorted(changes.items())
        ),
    )
