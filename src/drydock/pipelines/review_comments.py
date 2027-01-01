"""Review comments on a pull request: change the code as they ask, and keep the tests passing.

Only comments from people who may push are read by a model, and they reach it fenced, as data.
There is no failing test to prove a comment was addressed, so the check is that nothing which
passed before fails: the pushed comment says so.
"""

from collections.abc import Mapping, Sequence
from contextlib import suppress

from drydock.agents.fixer import reviewer_reply_spec
from drydock.core.caps import Caps
from drydock.core.subagent import Spawner
from drydock.core.untrusted import fenced, without_hidden_comments
from drydock.integrations.github_api import ReviewNote
from drydock.pipelines.fix_ci import CiReport
from drydock.pipelines.fixers import run_fixers
from drydock.pipelines.forgery import suspicious_lines
from drydock.pipelines.runners import TestRunner, detect_runner
from drydock.pipelines.tidy import tidy
from drydock.pipelines.verify import (
    Attempt,
    Baseline,
    FileChange,
    best,
    best_effort_passes,
    still_passes,
    unified,
)
from drydock.sandbox.base import ExecSandbox, SandboxError

MAX_NOTES = 20
MAX_NOTE_CHARS = 4_000


async def address_reviews(
    sandbox: ExecSandbox, spawner: Spawner, notes: Sequence[ReviewNote]
) -> CiReport:
    """`sandbox` holds the PR's head. `notes` are from people who may push."""
    runner = await detect_runner(sandbox)  # before anything has run in it
    before = await best_effort_passes(sandbox, runner)
    if before is None or not before[0]:
        cause = (
            "the tests did not report results on the unchanged code (a timeout or a crash)"
            if before is None
            else "no test passes on the unchanged code: every one is red"
        )
        why = (
            f"{cause}, so a change can't be checked. If the sandbox image lacks what the tests "
            "need, build one with `drydock sandbox-image` and pass it as --image"
        )
        return CiReport(outcome="CANNOT_JUDGE", reason=why)
    required, broken = before
    blocks = [
        fenced(
            "review-comment",
            (f"{n.path}:{n.line}\n" if n.path else "") + without_hidden_comments(n.body),
            limit=MAX_NOTE_CHARS,
        )
        for n in notes
    ]
    task = "Address these review comments:\n" + "\n\n".join(blocks)

    async def check(hint: str, changes: Mapping[str, str]) -> Attempt:
        return await checked_change(sandbox, hint, changes, required, broken, runner, spawner.caps)

    stopped: list[str] = []

    async def fix(task: str) -> Attempt:
        (attempt,) = await run_fixers(
            sandbox,
            spawner,
            task,
            Baseline(passed=required, repro_failed=frozenset(), runner=runner.name),
            (),
            hints=("minimal",),
            max_parallel=1,
            spent=lambda usd: None,
            spec_for=reviewer_reply_spec,
            check=check,
            stopped=stopped,
        )
        return attempt

    def cut_off() -> bool:
        return bool(stopped) and stopped[-1] in ("error", "budget")

    attempts = [await fix(task)]
    # A patch the check refused gets one more try, told why. Not one a limit or an error cut off.
    if not attempts[0].ok and attempts[0].changed_files and not cut_off():
        why = spawner.tracer.redact(attempts[0].reason)
        spawner.tracer.event("review_fix_retry", reason=why)
        again = (
            f"{task}\n\nYour last change was rejected and discarded. Make it again so that it "
            f"passes.\n{fenced('output', why)}"
        )
        attempts.append(await fix(again))
    winner = best(attempts)
    reason = ""
    unfinished = winner is None and (cut_off() or stopped[-1:] == ["output_limit"])
    if unfinished:
        # With no output, the rationale is the agent's own account of why it stopped.
        summary = spawner.tracer.redact(attempts[-1].rationale)
        reason = f"the fixer could not finish ({stopped[-1]}): {summary}"
    elif winner is None:
        reason = f"no change passed the checks: {attempts[-1].reason}"
    return CiReport(
        outcome="VERIFIED" if winner else "NO_VALID_FIX",
        reason=reason,
        fix=winner,
        attempts=tuple(attempts),
        unfinished=unfinished,
    )


async def checked_change(
    sandbox: ExecSandbox,
    hint: str,
    changes: Mapping[str, str],
    required: frozenset[str],
    broken: frozenset[str],
    runner: TestRunner,
    caps: Caps | None = None,
) -> Attempt:
    caps = caps or Caps()
    before: dict[str, str] = {}
    for path in changes:
        with suppress(OSError, SandboxError, UnicodeDecodeError):  # else it is a new file
            data = await sandbox.read_bytes(path)
            before[path] = data.decode("utf-8").replace("\r\n", "\n")
    changes, failing_lint = await tidy(sandbox, changes, before)
    diff, lines, files = unified(before, changes)
    reason = ""
    if not files:
        reason = "no source file was changed"
    elif failing_lint:
        reason = f"ruff check fails on {', '.join(failing_lint)}"
    elif files > caps.patch_max_files or lines > caps.patch_max_lines:
        reason = f"too large: {lines} lines in {files} files"
    elif reaching := suspicious_lines(before, changes, runner):
        reason = f"it reaches into the test runner ({reaching})"
    else:
        reason = await still_passes(sandbox, changes, required, broken, runner)
    return Attempt(
        hint=hint,
        ok=not reason,
        reason=reason,
        diff=diff,
        changed_lines=lines,
        changed_files=files,
        changes=tuple(
            FileChange(path=path, before=before.get(path), after=text)
            for path, text in sorted(changes.items())
            if before.get(path) != text
        ),
    )
