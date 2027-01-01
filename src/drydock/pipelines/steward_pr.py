"""Look after a pull request: fix red CI, address review comments, or merge the base branch in.
Each is done in a sandbox and ends in one commit on the PR's branch.

Pushing happens only when asked for (`push=True`); otherwise the run writes nothing to GitHub.
Attempts are counted and saved before any work, so a crash or a repeated event can't loop.
A push GitHub refuses is not counted, up to a small limit of its own per pull request, and so is
a run that a model error, a budget or the time limit cut off. A run that never called a model
is not counted.
"""

import asyncio
import io
import os
import tarfile
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, JsonValue

from drydock.agents.steward import (
    MARKER,
    addressed_comment,
    is_stop_command,
    may_command,
    merged_comment,
    pushed_comment,
)
from drydock.config import SandboxBackend
from drydock.core.blackboard import swap_in
from drydock.core.filelock import locked
from drydock.core.messages import FrozenModel
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.trace import key_like, redact
from drydock.integrations.github_api import (
    MAX_LISTED_ITEMS,
    Comment,
    FileUpdate,
    GitHub,
    GitHubError,
    PullState,
    PushCancelled,
    ReviewNote,
)
from drydock.pipelines.conflicts import Checkout, MergePlan, Overlay, resolve_conflicts
from drydock.pipelines.fix_ci import CiReport, fix_ci
from drydock.pipelines.review_comments import MAX_NOTES, address_reviews
from drydock.sandbox.base import ExecSandbox, SandboxError, relative_parts
from drydock.sandbox.policy import SandboxPolicy
from drydock.sandbox.select import create_sandbox

MAX_ATTEMPTS = 3  # per pull request; one per head commit
MAX_PUSH_FAILURES = 2  # per pull request; refused pushes that don't count as attempts
MAX_RUN_FAILURES = 2  # per pull request and mode; runs cut off by an error that don't count
REFUSED = frozenset({401, 403, 404, 409, 422})  # GitHub said no: the branch did not move
MAX_REMEMBERED = 1_000
MAX_JOB_STARTS = 3  # a webhook job that never finished is run again up to this often
LOCK_WAIT_S = 30.0  # the state lock is only held to read or write one small file
MAX_UNPACKED_BYTES = 200_000_000
MAX_UNPACKED_FILES = 20_000

MERGEABLE_POLLS = 5
# "auto": conflicts first (CI does not run on a conflicted PR), then reviews, then CI.
Task = Literal["auto", "ci", "reviews", "conflicts"]
Outcome = Literal["PUSHED", "DRY_RUN", "NOT_FIXED", "SKIPPED"]
STOPPED = "stopped with @drydock stop"


class StewardResult(FrozenModel):
    outcome: Outcome
    reason: str = ""
    commit: str = ""
    report: CiReport | None = None


class PushFailed(GitHubError):
    """GitHub refused or did not confirm a verified fix. Its report comes along,
    so the patch can still be saved."""

    def __init__(self, message: str, status: int | None, report: CiReport) -> None:
        super().__init__(message, status)
        self.report = report


class _PullRecord(BaseModel):
    stopped: bool = False
    heads: list[str] = Field(default_factory=list)
    attempts: dict[str, int] = Field(default_factory=dict)
    push_failures: int = 0
    run_failures: dict[str, int] = Field(default_factory=dict)
    handled: list[str] = Field(default_factory=list)  # review comments already addressed


class _JobRecord(BaseModel):
    repo: str
    event: JsonValue
    starts: int = 0
    claim: tuple[str, str, str] | None = None  # key, what, mode: the attempt its run counted


class _Record(BaseModel):
    pulls: dict[str, _PullRecord] = Field(default_factory=dict)
    deliveries: list[str] = Field(default_factory=list)
    jobs: dict[str, _JobRecord] = Field(default_factory=dict)  # the webhook's unfinished jobs


_current_job: ContextVar[str] = ContextVar("drydock_job", default="")


class StewardState:
    """What must survive a restart: stops, attempts, seen deliveries and unfinished jobs, in one
    JSON file.

    Read again for every question, so a stop saved by another process is seen. Each read and each
    change holds a lock file, so processes sharing the file can't overwrite one another.
    A damaged file raises instead of being replaced: forgetting a stop is the wrong way to fail.
    """

    def __init__(self, path: Path, *, max_attempts: int = MAX_ATTEMPTS) -> None:
        self.path = path
        self.max_attempts = max_attempts

    def stopped(self, key: str) -> bool:
        record = self._read().pulls.get(key)
        return record is not None and record.stopped

    def stop(self, key: str) -> None:
        with self._changing() as record:
            record.pulls.setdefault(key, _PullRecord()).stopped = True

    def claim(self, key: str, head_sha: str, mode: str) -> str:
        """Count one attempt, or say why there may not be one. Dry runs are counted apart."""
        with self._changing() as record:
            pull = record.pulls.setdefault(key, _PullRecord())
            tag = f"{mode}:{head_sha}"
            if tag in pull.heads:
                return "this commit was already tried"
            if pull.attempts.get(mode, 0) >= self.max_attempts:
                return f"{self.max_attempts} attempts on this pull request are used up"
            pull.heads = [*pull.heads, tag][-MAX_REMEMBERED:]
            pull.attempts[mode] = pull.attempts.get(mode, 0) + 1
            if job := record.jobs.get(_current_job.get()):
                job.claim = (key, head_sha, mode)
        return ""

    def refund(self, key: str, mode: str) -> None:
        """Give an attempt back when there was nothing to fix. The commit stays tried."""
        with self._changing() as record:
            pull = record.pulls[key]
            pull.attempts[mode] = max(0, pull.attempts.get(mode, 0) - 1)
            _settle(record)

    def push_failed(self, key: str, head_sha: str) -> bool:
        """Give back an attempt whose push failed, and let its commit be tried again. False once
        that has happened `MAX_PUSH_FAILURES` times: each retry pays for the model again."""
        with self._changing() as record:
            pull = record.pulls[key]
            if pull.push_failures >= MAX_PUSH_FAILURES:
                return False
            pull.push_failures += 1
            _untry(pull, head_sha, "push")
            _settle(record)
        return True

    def run_failed(self, key: str, what: str, mode: str) -> bool:
        """The same for a run that an error, a budget or the time limit cut off, up to
        `MAX_RUN_FAILURES`."""
        with self._changing() as record:
            pull = record.pulls[key]
            # Not claimed any more: it was already given back.
            if f"{mode}:{what}" not in pull.heads:
                return False
            if pull.run_failures.get(mode, 0) >= MAX_RUN_FAILURES:
                return False
            pull.run_failures[mode] = pull.run_failures.get(mode, 0) + 1
            _untry(pull, what, mode)
            _settle(record)
        return True

    def release(self, key: str, what: str, mode: str) -> None:
        """Undo a claim that cost nothing: no model was called, so it may be run again."""
        with self._changing() as record:
            _untry(record.pulls[key], what, mode)
            _settle(record)

    def handled(self, key: str) -> frozenset[str]:
        record = self._read().pulls.get(key)
        return frozenset(record.handled if record else ())

    def handle(self, key: str, notes: Sequence[str]) -> None:
        with self._changing() as record:
            pull = record.pulls.setdefault(key, _PullRecord())
            pull.handled = [*pull.handled, *notes][-MAX_REMEMBERED:]

    def seen(self, delivery: str) -> bool:
        return delivery in self._read().deliveries

    def accept(self, delivery: str, repo: str, events: Sequence[JsonValue]) -> list[str] | None:
        """Remember the delivery and save its jobs in one step, so neither exists without the
        other. None if it was seen before. A job is kept until `finish_job`; `events` must hold
        no secrets."""
        jobs = {uuid4().hex: _JobRecord(repo=repo.casefold(), event=event) for event in events}
        with self._changing() as record:
            if delivery in record.deliveries:
                return None
            record.deliveries = [*record.deliveries, delivery][-MAX_REMEMBERED:]
            record.jobs.update(jobs)
        return list(jobs)

    def no_replay(self) -> None:
        """The current job is about to publish: a restart must not run it a second time."""
        with self._changing() as record:
            record.jobs.pop(_current_job.get(), None)

    def jobs(self, repo: str) -> list[tuple[str, JsonValue]]:
        """The unfinished jobs, oldest first."""
        jobs = self._read().jobs.items()
        return [(job_id, job.event) for job_id, job in jobs if job.repo == repo.casefold()]

    def start_job(self, job_id: str) -> bool:
        """Count one start, or drop a job that was started `MAX_JOB_STARTS` times and never
        finished: it may be what keeps killing the server. An attempt that an interrupted run
        counted is given back, or this run would be refused as already tried."""
        with self._changing() as record:
            job = record.jobs.get(job_id)
            if job is None:
                return False
            if job.starts >= MAX_JOB_STARTS:
                del record.jobs[job_id]
                return False
            job.starts += 1
            if job.claim:
                key, what, mode = job.claim
                _untry(record.pulls[key], what, mode)
                job.claim = None
        return True

    def finish_job(self, job_id: str) -> None:
        with self._changing() as record:
            record.jobs.pop(job_id, None)

    @contextmanager
    def job(self, job_id: str) -> Iterator[None]:
        """Attempts claimed inside are noted on this job."""
        token = _current_job.set(job_id)
        try:
            yield
        finally:
            _current_job.reset(token)

    def _locked(self) -> AbstractContextManager[None]:
        return locked(self.path.with_name(f"{self.path.name}.lock"), wait_s=LOCK_WAIT_S)

    def _read(self) -> _Record:
        with self._locked():
            return self._load()

    @contextmanager
    def _changing(self) -> Iterator[_Record]:
        """Read, change and save as one step. Nothing is saved if the block raises."""
        with self._locked():
            record = self._load()
            before = record.model_dump_json()
            yield record
            if record.model_dump_json() != before:
                self._save(record)

    def _load(self) -> _Record:
        if not self.path.exists():
            return _Record()
        return _Record.model_validate_json(self.path.read_bytes())

    def _save(self, record: _Record) -> None:
        partial = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        partial.write_text(record.model_dump_json(), encoding="utf-8")
        swap_in(partial, self.path)


def _untry(pull: _PullRecord, what: str, mode: str) -> None:
    pull.attempts[mode] = max(0, pull.attempts.get(mode, 0) - 1)
    pull.heads = [tag for tag in pull.heads if tag != f"{mode}:{what}"]


def _settle(record: _Record) -> None:
    """The current job's attempt has been dealt with, so a restart must not give it back."""
    if job := record.jobs.get(_current_job.get()):
        job.claim = None


def pull_key(repo: str, number: int) -> str:
    return f"{repo.casefold()}#{number}"


async def stop_reason(github: GitHub, number: int) -> str:
    """Why the PR's comments and reviews forbid a run, or "". A `@drydock stop` from someone who
    may push is read from GitHub, so one sent while no webhook server was listening still counts."""
    comments = await github.comments(number)
    reviewed = await github.review_notes(number, everything=True)
    writers: dict[str, bool] = {}
    written: list[Comment | ReviewNote] = [*comments, *reviewed]
    for comment in written:
        if comment.bot or not is_stop_command(comment.body):
            continue
        if comment.user not in writers:
            writers[comment.user] = may_command(await github.permission(comment.user))
        if writers[comment.user]:
            return STOPPED
    # The oldest come first, so a recent stop could be among those not read.
    if max(len(comments), len(reviewed)) >= MAX_LISTED_ITEMS:
        return "too many comments to be sure nobody said stop"
    return ""


async def waiting_notes(github: GitHub, number: int, done: frozenset[str]) -> list[ReviewNote]:
    """Review comments from people who may push that have not been addressed, oldest first."""
    writers: dict[str, bool] = {}
    found: list[ReviewNote] = []
    for note in await github.review_notes(number):
        if note.id in done or note.bot or note.body.startswith(MARKER):
            continue
        if not note.body.strip() or is_stop_command(note.body):
            continue
        if note.user not in writers:
            writers[note.user] = may_command(await github.permission(note.user))
        if writers[note.user]:
            found.append(note)
    return found[:MAX_NOTES]


def refusal(pull: PullState, repo: str) -> str:
    """Why Drydock must not work on this pull request, or "". Checked again at the push."""
    if not pull.open:
        return "the pull request is not open"
    if pull.head_repo.casefold() != repo.casefold():
        return "it comes from a fork"
    if pull.head_ref in (pull.default_branch, pull.base_ref, "main", "master"):
        return f"it would mean pushing to {pull.head_ref!r}"
    return ""


async def steward_pr(
    github: GitHub,
    number: int,
    *,
    checkout: Checkout,
    spawner: Spawner,
    state: StewardState,
    push: bool = False,
    head_sha: str = "",
    log: str = "",
    secrets: tuple[str, ...] = (),
    task: Task = "ci",
    poll_s: float = 3.0,
) -> StewardResult:
    """`head_sha` is the commit an event was about; empty means the PR's current head."""
    key = pull_key(github.repo, number)
    mode = "push" if push else "dry"

    async def stopped() -> str:
        if state.stopped(key):
            return STOPPED
        why = await stop_reason(github, number)
        if why == STOPPED:
            state.stop(key)
        return why

    pull = await github.pull_state(number)
    if why := refusal(pull, github.repo):
        return StewardResult(outcome="SKIPPED", reason=why)
    if head_sha and head_sha != pull.head_sha:
        return StewardResult(outcome="SKIPPED", reason="the branch has moved past that commit")
    if why := await stopped():
        return StewardResult(outcome="SKIPPED", reason=why)

    notes: list[ReviewNote] = []
    if task in ("auto", "conflicts"):
        for _ in range(MERGEABLE_POLLS):  # GitHub works it out after a push
            if pull.mergeable is not None:
                break
            await asyncio.sleep(poll_s)
            pull = await github.pull_state(number)
        if pull.mergeable is False:
            task = "conflicts"
        elif task == "conflicts":
            why = "it does not conflict with its base branch"
            if pull.mergeable is None:
                why = "GitHub has not said yet whether it conflicts"
            return StewardResult(outcome="SKIPPED", reason=why)
    if task in ("auto", "reviews"):
        notes = await waiting_notes(github, number, state.handled(key))
        if task == "reviews" and not notes:
            why = "no review comments from someone with write access are waiting"
            return StewardResult(outcome="SKIPPED", reason=why)
        task = "reviews" if notes else "ci"

    base_sha = ""
    what = pull.head_sha  # one attempt per thing to do
    if task == "conflicts":
        base_sha = await github.branch_tip(pull.base_ref) or ""
        if not base_sha:
            return StewardResult(outcome="SKIPPED", reason="the base branch is gone")
        what = f"conflicts:{pull.head_sha}:{base_sha}"
    elif task == "reviews":
        newest = ",".join(sorted(n.id for n in notes))
        what = f"reviews:{pull.head_sha}:{newest}"
    if why := state.claim(key, what, mode):
        return StewardResult(outcome="SKIPPED", reason=why)

    publishing = False

    async def veto() -> str:
        nonlocal publishing
        if not (why := await stopped()):
            publishing = True  # the branch moves next
            state.no_replay()
        return why

    try:
        plan: MergePlan | None = None
        if task == "conflicts":
            report, plan = await resolve_conflicts(
                github, pull.head_sha, base_sha, checkout=checkout, spawner=spawner
            )
            if plan is None:  # no model was called
                if report.outcome in ("MISSING_DEPENDENCIES", "CANNOT_JUDGE"):
                    state.release(key, what, mode)
                else:
                    state.refund(key, mode)
                return StewardResult(outcome="NOT_FIXED", reason=report.reason, report=report)
        else:
            async with checkout(pull.head_sha) as sandbox:
                if task == "reviews":
                    report = await address_reviews(sandbox, spawner, notes)
                else:
                    report = await fix_ci(sandbox, spawner, log=redact(log, secrets))
        # No model was called.
        if report.outcome in ("MISSING_DEPENDENCIES", "CANNOT_JUDGE"):
            state.release(key, what, mode)  # e.g. with a better image, the same commit can be run
            outcome: Outcome = "NOT_FIXED"
            if task == "reviews" or report.outcome == "MISSING_DEPENDENCIES":
                outcome = "SKIPPED"
            return StewardResult(outcome=outcome, reason=report.reason, report=report)
        if report.outcome == "NOTHING_FAILS":
            state.refund(key, mode)
            return StewardResult(outcome="SKIPPED", reason=report.reason, report=report)
        timed_out = isinstance(spawner, MeteredSpawner) and bool(spawner.timed_out)
        # Not a verdict on the work.
        if report.unfinished or (timed_out and report.outcome != "VERIFIED"):
            counted = (
                "this attempt was not counted, so it can be run again"
                if state.run_failed(key, what, mode)
                else f"this attempt was counted: {MAX_RUN_FAILURES} cut-off runs already were not"
            )
            why = f"{report.reason} ({counted})"
            return StewardResult(outcome="NOT_FIXED", reason=why, report=report)
        # A merge git could do alone has no fix to show.
        if report.outcome != "VERIFIED" or (report.fix is None and plan is None):
            return StewardResult(outcome="NOT_FIXED", reason=report.reason, report=report)

        changes = report.fix.changes if report.fix else ()
        files = [FileUpdate(path=c.path, before=c.before, after=c.after) for c in changes]
        for update in files:
            # Compared by value, so swapping one key for another is caught too.
            known = update.before or ""
            if plan:
                known += plan.theirs.get(update.path, "")
            if key_like(update.after, secrets) - key_like(known, secrets):
                why = f"{update.path} would add something that looks like a key"
                return StewardResult(outcome="NOT_FIXED", reason=why, report=report)
        if not push:
            return StewardResult(outcome="DRY_RUN", reason="nothing was pushed", report=report)
        # Fixing takes minutes: ask again before writing.
        if why := await stopped():
            return StewardResult(outcome="SKIPPED", reason=why, report=report)

        try:
            if plan:
                commit = await github.push_merge(
                    number,
                    expected_head=pull.head_sha,
                    base_sha=base_sha,
                    base_ref=pull.base_ref,
                    message=f"Merge {pull.base_ref} into {pull.head_ref}\n\nBy Drydock Steward.",
                    entries=plan.entries,
                    files={**plan.merged, **{u.path: u.after for u in files}},
                    modes=plan.modes,
                    veto=veto,
                )
            else:
                subject = (
                    "fix: address review comments"
                    if task == "reviews"
                    else "fix: make failing tests pass"
                )
                commit = await github.push_to_pr(
                    number,
                    expected_head=pull.head_sha,
                    message=f"{subject}\n\nPushed by Drydock Steward.",
                    files=files,
                    veto=veto,  # a stop may arrive while the commit is being built
                )
        except PushCancelled as error:
            return StewardResult(outcome="SKIPPED", reason=str(error), report=report)
        except GitHubError as error:
            if error.status not in REFUSED:  # a timeout or 502 can hide a push that happened
                why = f"{error} (the fix may or may not have been pushed: check the branch)"
                raise PushFailed(why, error.status, report) from error
            counted = (
                "this attempt was not counted"
                if state.push_failed(key, what)
                else f"this attempt was counted: {MAX_PUSH_FAILURES} failed pushes already were not"
            )
            why = f"{error} (the verified fix was not pushed; {counted})"
            raise PushFailed(why, error.status, report) from error

        if task == "reviews":
            assert report.fix is not None
            state.handle(key, [n.id for n in notes])
            body = addressed_comment(commit, report.fix, len(notes), secrets)
        elif plan:
            body = merged_comment(commit, pull.base_ref, [u.path for u in files], secrets)
        else:
            assert report.fix is not None
            body = pushed_comment(commit, report.fix, report.failing, secrets)
        try:
            await github.comment(number, body)
        except GitHubError as error:
            why = f"pushed, but the comment failed (undo with git revert {commit}): {error}"
            return StewardResult(outcome="PUSHED", reason=why, commit=commit, report=report)
        return StewardResult(outcome="PUSHED", commit=commit, report=report)
    except asyncio.CancelledError:
        # The hard stop at the time limit cancels the whole run.
        if not publishing and isinstance(spawner, MeteredSpawner) and spawner.time_is_up:
            state.run_failed(key, what, mode)
        raise


def unpack_archive(data: bytes, destination: Path) -> None:
    """GitHub's tarball into `destination`, without its top folder. Ordinary files only: links
    are left out, and a name that could land elsewhere refuses the whole archive. Nothing in it
    is run here."""
    total = count = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = "/".join(member.name.split("/")[1:])
                parts = relative_parts(name)
                # Windows drops trailing dots and spaces, which can turn a name into "..".
                if "\\" in name or any(part != part.rstrip(". ") for part in parts):
                    raise SandboxError(f"unsafe file name in the archive: {name!r}")
                total += member.size
                count += 1
                if total > MAX_UNPACKED_BYTES or count > MAX_UNPACKED_FILES:
                    raise SandboxError("the repository is too large to unpack")
                source = archive.extractfile(member)
                assert source is not None  # ordinary files always have content
                target = destination.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():  # e.g. `App.py` beside `app.py` on Windows
                    raise SandboxError(f"two entries in the archive are the same file: {name!r}")
                target.write_bytes(source.read())
                if member.mode & 0o111:  # tests may run tracked scripts; no effect on Windows
                    target.chmod(target.stat().st_mode | 0o111)
    except (tarfile.TarError, EOFError) as error:
        raise SandboxError(f"can't read the archive: {error}") from None


def apply_overlay(folder: Path, overlay: Overlay) -> None:
    """Lay files over an unpacked archive, which holds no links to write through. Deletions go
    first, so a file can become a folder."""
    for name, data in sorted(overlay.items(), key=lambda item: item[1] is not None):
        parts = relative_parts(name)
        if "\\" in name or any(part != part.rstrip(". ") for part in parts):
            raise SandboxError(f"unsafe file name: {name!r}")
        target = folder.joinpath(*parts)
        if data is None:
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def sandbox_checkout(
    github: GitHub, policy: SandboxPolicy, *, backend: SandboxBackend = "docker"
) -> Checkout:
    """The commit, downloaded from GitHub and copied into a locked-down sandbox."""

    @asynccontextmanager
    async def checkout(sha: str, overlay: Overlay | None = None) -> AsyncIterator[ExecSandbox]:
        data = await github.archive(sha)
        with TemporaryDirectory(prefix="drydock-steward-") as folder:
            await asyncio.to_thread(unpack_archive, data, Path(folder))
            await asyncio.to_thread(apply_overlay, Path(folder), overlay or {})
            sandbox = await create_sandbox(Path(folder), policy, backend=backend)
            try:
                yield sandbox
            finally:
                await sandbox.close()

    return checkout
