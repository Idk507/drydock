"""`drydock steward` (one pull request), `drydock steward-serve` (the webhook server, which can
also start fixes from issues) and `drydock issue-event` (one issue event, for GitHub Actions).

Both only report what they would do unless `--push` is given.
"""

import asyncio
import ipaddress
import json
import logging
import os
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal, Never, cast, get_args

import structlog
import typer
from pydantic import SecretStr, ValidationError
from structlog.typing import EventDict

from drydock.agents.steward import (
    CiFailed,
    IssueRequested,
    Job,
    StopRequested,
    Triggers,
    actions,
    may_command,
)
from drydock.cli_memory import attach_pr, open_memory
from drydock.config import ConfigError, Settings
from drydock.core.hooks import default_hooks
from drydock.core.subagent import MeteredSpawner
from drydock.core.trace import Tracer, new_run_id, redact
from drydock.integrations.github_api import GitHub, GitHubError
from drydock.llm.client import LLMError
from drydock.llm.factory import create_client
from drydock.llm.pricing import cost_text
from drydock.pipelines.conflicts import Checkout, Overlay
from drydock.pipelines.fix_ci import CiReport
from drydock.pipelines.issue_fix import IssueResult, fix_from_issue
from drydock.pipelines.steward_pr import (
    PushFailed,
    StewardResult,
    StewardState,
    Task,
    pull_key,
    sandbox_checkout,
    steward_pr,
)
from drydock.sandbox.base import ExecSandbox, SandboxError
from drydock.sandbox.image import BASE_IMAGE, INPUT_FILES, built_image, unlocked_requirements
from drydock.sandbox.policy import SandboxPolicy

GRACE_S = 120.0
_IMAGE_HELP = (
    "Sandbox image [default: the one `sandbox-image` built for the base branch, if any, "
    "else drydock-sandbox]"
)


def _configure_logging(level: str, secrets: tuple[str, ...]) -> None:
    """One JSON object per line on stderr, with secrets removed from every value."""
    cleaner = Tracer(secrets=secrets)

    def scrub(_: object, __: str, event: EventDict) -> EventDict:
        return {key: cleaner.clean(value) for key, value in event.items()}

    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            scrub,
            # `default` covers what `scrub` passes through, such as an exception object.
            structlog.processors.JSONRenderer(default=lambda value: cleaner.redact(repr(value))),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelNamesMapping()[level]),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )


class _Run:
    """What both commands set up: settings, secrets, state and a metered spawner."""

    def __init__(
        self,
        repo: str,
        image: str,
        *,
        push: bool,
        mode: Literal["pipeline", "solo"] = "pipeline",  # for fixes from issues
        memory: bool = True,
    ) -> None:
        self.mode: Literal["pipeline", "solo"] = mode
        self.memory = memory
        try:
            self.settings = Settings()
            client = create_client(self.settings)
            self.policy = SandboxPolicy(
                image=image or BASE_IMAGE,
                exec_timeout_s=self.settings.exec_timeout_s,
                max_exec_timeout_s=self.settings.exec_max_timeout_s,
                lifetime_s=4 * 3600,
            )
            GitHub(repo)  # refuses a bad name before anything starts
        except (ConfigError, ValidationError, GitHubError) as error:
            _fail(str(error))
        if push and self.settings.github_token is None:
            _fail("--push needs GITHUB_TOKEN")
        self.repo = repo
        self.push = push
        self.find_image = not image  # none was given
        self.secrets = tuple(
            value.get_secret_value()
            for name in type(self.settings).model_fields
            if isinstance(value := getattr(self.settings, name), SecretStr)
        )
        _configure_logging(self.settings.log_level, self.secrets)
        self.folder = self.settings.runs_dir / "steward"
        self.state = StewardState(
            self.folder / "state.json", max_attempts=self.settings.steward_max_attempts
        )
        run_id = new_run_id()
        self.run_dir = self.settings.runs_dir / run_id
        try:
            tracer = Tracer.for_run(self.settings.runs_dir, run_id, secrets=self.secrets)
        except OSError as error:
            _fail(f"can't write runs to {self.settings.runs_dir}: {error}")
        self.spawner = MeteredSpawner(
            client,
            tracer,
            max_usd=self.settings.run_max_usd,
            max_seconds=self.settings.run_max_minutes * 60,
            max_tokens=self.settings.run_max_tokens,
            hooks=default_hooks(tracer),
            caps=self.settings.caps(),
        )

    def _checkout(self, github: GitHub, number: int, warn: Callable[[str], None]) -> Checkout:
        """`sandbox_checkout`, in the base branch's dependency image if one is already built."""

        @asynccontextmanager
        async def checkout(sha: str, overlay: Overlay | None = None) -> AsyncIterator[ExecSandbox]:
            policy = self.policy
            if self.find_image:
                image = await _deps_image(github, number, warn)
                policy = policy.model_copy(update={"image": image})
            make = sandbox_checkout(github, policy, backend=self.settings.sandbox)
            async with make(sha, overlay) if overlay else make(sha) as sandbox:
                yield sandbox

        return checkout

    async def steward(
        self,
        number: int,
        *,
        head_sha: str = "",
        log: str = "",
        check_run_id: int = 0,
        warn: Callable[[str], None] | None = None,
        task: Task = "ci",
    ) -> tuple[StewardResult, str, Path | None]:
        """One run with its own budget, what it cost, and where its patch was saved."""
        warn = warn or (lambda why: structlog.get_logger("drydock.steward").warning(why))
        spawner = self.spawner.fresh()
        async with (
            asyncio.timeout(self.settings.run_max_minutes * 60 + GRACE_S),
            GitHub(self.repo, self.settings.github_token) as github,
        ):
            if check_run_id:
                # Not every token may read checks; the event's own text is used then.
                with suppress(GitHubError):
                    log = "\n".join([log, *await github.annotations(check_run_id)])
            try:
                result = await steward_pr(
                    github,
                    number,
                    checkout=self._checkout(github, number, warn),
                    spawner=spawner,
                    state=self.state,
                    push=self.push,
                    head_sha=head_sha,
                    log=log,
                    secrets=self.secrets,
                    task=task,
                )
            except PushFailed as error:  # the fix is paid for: don't lose it
                kept = _save_patch(self.run_dir, number, error.report)
                cost = cost_text(spawner.cost_usd, spawner.unpriced)
                why = f"{error}\nPatch saved to: {kept}\ncost {cost}"
                raise GitHubError(why, error.status) from error
        saved = None
        if result.report is not None and result.report.fix is not None:
            saved = _save_patch(self.folder, number, result.report)
        return result, cost_text(spawner.cost_usd, spawner.unpriced), saved

    async def fix_issue(self, request: IssueRequested) -> tuple[IssueResult, str]:
        """One issue's fix, with its own budget, and what it cost."""
        spawner = self.spawner.fresh()
        memory = open_memory(self.settings, self.repo, self.secrets) if self.memory else None
        async with (
            asyncio.timeout(self.settings.run_max_minutes * 60 + GRACE_S),
            GitHub(self.repo, self.settings.github_token) as github,
        ):

            @asynccontextmanager
            async def checkout(sha: str) -> AsyncIterator[ExecSandbox]:
                policy = self.policy
                if self.find_image:
                    warn = structlog.get_logger("drydock.steward").warning
                    image = await _image_at(github, sha, "the default branch", warn)
                    policy = policy.model_copy(update={"image": image})
                make = sandbox_checkout(github, policy, backend=self.settings.sandbox)
                async with make(sha) as sandbox:
                    yield sandbox

            result = await fix_from_issue(
                github,
                request,
                checkout=checkout,
                spawner=spawner,
                state=self.state,
                runs_dir=self.settings.runs_dir,
                push=self.push,
                secrets=self.secrets,
                memory=memory,
                mode=self.mode,
            )
        if memory is not None and result.url:
            attach_pr(memory, result.run_id, result.url)
        return result, cost_text(spawner.cost_usd, spawner.unpriced)


ModeOption = Annotated[
    Literal["pipeline", "solo"],
    typer.Option(help="For a fix from an issue. solo: one agent, judged by the same checks"),
]
NoMemoryOption = Annotated[
    bool, typer.Option("--no-memory", help="Neither use nor save what earlier runs learned")
]


def steward(
    github: Annotated[str, typer.Option(help="owner/name")],
    pr: Annotated[int, typer.Option("--pr", min=1, help="PR number")],
    push: Annotated[
        bool, typer.Option("--push", help="Push the fix to the PR's branch and comment")
    ] = False,
    log_file: Annotated[Path | None, typer.Option("--log-file", help="The CI output")] = None,
    image: Annotated[str, typer.Option(help=_IMAGE_HELP)] = "",
    task: Annotated[
        str,
        typer.Option(
            help="auto (conflicts, else review comments, else CI), ci, reviews, conflicts"
        ),
    ] = "auto",
) -> None:
    """Fix a pull request's failing tests, address its review comments or merge its base branch,
    in a sandbox. Without --push nothing is written to GitHub: the patch is only saved."""
    try:
        log = log_file.read_text(encoding="utf-8-sig", errors="replace") if log_file else ""
    except OSError as error:
        _fail(f"can't read the log file: {error}")
    if task not in get_args(Task):
        _fail(f"--task must be one of: {', '.join(get_args(Task))}")
    if log and task == "auto":
        task = "ci"
    run = _Run(github, image, push=push)
    try:
        work = run.steward(
            pr, log=log, warn=lambda why: typer.echo(why, err=True), task=cast(Task, task)
        )
        result, cost, saved = asyncio.run(work)
    except (LLMError, GitHubError, SandboxError, ValidationError, OSError, TimeoutError) as error:
        _fail(redact(str(error) or "the run took too long", run.secrets))
    reason = redact(result.reason, run.secrets)
    typer.echo(_printable(f"{result.outcome}: {reason}" if reason else result.outcome))
    for attempt in result.report.attempts if result.report else ():
        verdict = "accepted" if attempt.ok else _printable(redact(attempt.reason, run.secrets))
        typer.echo(f"fixer {attempt.hint}: {verdict}")
    if result.commit:
        typer.echo(f"pushed {result.commit}; undo with: git revert {result.commit}")
    if result.report is not None and result.report.fix is not None:
        typer.echo(_printable(redact(result.report.fix.diff, run.secrets)))
        typer.echo(f"Patch saved to: {saved}")
    typer.echo(f"cost {cost}", err=True)
    if result.outcome == "NOT_FIXED":
        raise typer.Exit(1)


def steward_serve(
    github: Annotated[str, typer.Option(help="owner/name; other repositories are ignored")],
    push: Annotated[
        bool, typer.Option("--push", help="Push fixes to PR branches and comment")
    ] = False,
    host: Annotated[str, typer.Option(help="Address to listen on")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8787,
    image: Annotated[str, typer.Option(help=_IMAGE_HELP)] = "",
    fix_issues: Annotated[
        bool,
        typer.Option(
            "--fix-issues",
            help="Also fix issues when a writer labels, assigns or comments `@drydock fix`",
        ),
    ] = False,
    label: Annotated[str, typer.Option(help="The label that starts a fix")] = "drydock",
    assignee: Annotated[
        str, typer.Option(help="The bot account whose assignment starts a fix")
    ] = "",
    mode: ModeOption = "pipeline",
    no_memory: NoMemoryOption = False,
) -> None:
    """Receive GitHub webhooks and look after pull requests. See docs/GITHUB_APP.md."""
    try:
        import uvicorn

        from drydock.integrations.webhook_server import create_app
    except ImportError:
        _fail("the server needs the steward extra: uv sync --extra steward")
    run = _Run(github, image, push=push, mode=mode, memory=not no_memory)
    secret = run.settings.github_webhook_secret
    if secret is None:
        _fail("set GITHUB_WEBHOOK_SECRET: unsigned webhooks are never accepted")
    if run.settings.github_token is None:
        _fail("set GITHUB_TOKEN: it is needed to read pull requests and check who may stop a run")
    log = structlog.get_logger("drydock.steward")

    async def permission(user: str) -> str:
        async with GitHub(github, run.settings.github_token) as hub:
            return await hub.permission(user)

    async def job(event: Job) -> None:
        if isinstance(event, IssueRequested):
            done, spent = await run.fix_issue(event)
            log.info(
                "issue_fix_done",
                issue=event.number,
                outcome=done.outcome,
                reason=redact(done.reason, run.secrets),
                url=done.url,
                patch=str(done.patch or ""),
                cost=spent,
            )
            return
        if isinstance(event, CiFailed):
            result, cost, saved = await run.steward(
                event.number,
                head_sha=event.head_sha,
                log=event.log,
                check_run_id=event.check_run_id,
            )
        else:
            result, cost, saved = await run.steward(
                event.number, head_sha=event.head_sha, task=event.task
            )
        log.info(
            "steward_done",
            pull=event.number,
            outcome=result.outcome,
            reason=redact(result.reason, run.secrets),
            commit=result.commit,
            patch=str(saved or ""),
            cost=cost,
        )

    if not _is_loopback(host):
        typer.echo(f"Warning: listening on {host}, which other machines may reach.", err=True)
    typer.echo(f"{'PUSH' if push else 'Dry run'} mode; POST /webhook on {host}:{port}", err=True)
    server = create_app(
        secret=secret.get_secret_value(),
        repo=github,
        state=run.state,
        permission=permission,
        run_job=job,
        secrets=run.secrets,
        triggers=Triggers(label=label, assignee=assignee) if fix_issues else None,
    )
    uvicorn.run(server, host=host, port=port)


def issue_event(
    github: Annotated[str, typer.Option(help="owner/name")],
    push: Annotated[
        bool, typer.Option("--push", help="Open a draft PR and reply on the issue")
    ] = False,
    event: Annotated[str, typer.Option(help="Event name [default: $GITHUB_EVENT_NAME]")] = "",
    payload: Annotated[
        Path | None, typer.Option(help="Event JSON [default: $GITHUB_EVENT_PATH]")
    ] = None,
    label: Annotated[str, typer.Option(help="The label that starts a fix")] = "drydock",
    assignee: Annotated[
        str, typer.Option(help="The bot account whose assignment starts a fix")
    ] = "",
    image: Annotated[str, typer.Option(help=_IMAGE_HELP)] = "",
    mode: ModeOption = "pipeline",
    no_memory: NoMemoryOption = False,
) -> None:
    """Handle one `issues` or `issue_comment` event from a file, as in a GitHub Actions job.
    The file is believed as it is: only give one that GitHub wrote."""
    event = event or os.environ.get("GITHUB_EVENT_NAME", "")
    path = payload or Path(os.environ.get("GITHUB_EVENT_PATH", ""))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        _fail(f"can't read the event: {error}")
    if not isinstance(data, dict):
        _fail("the event is not a JSON object")
    action = actions(event, data, github, Triggers(label=label, assignee=assignee))[0]
    if not isinstance(action, (IssueRequested, StopRequested)):
        typer.echo("Nothing to do.")
        return
    run = _Run(github, image, push=push, mode=mode, memory=not no_memory)
    if run.settings.github_token is None:
        _fail("set GITHUB_TOKEN: it is needed to check who asked")

    async def handle() -> str:
        async with GitHub(github, run.settings.github_token) as hub:
            if not may_command(await hub.permission(action.user)):
                return "Ignored: no write access."
        if isinstance(action, StopRequested):
            run.state.stop(pull_key(github, action.number))
            return "Stopped."
        result, cost = await run.fix_issue(action)
        typer.echo(f"cost {cost}", err=True)
        # One line: Actions obeys a printed line that starts with `::`, and the rest of a
        # reason can be test output.
        reason = redact(result.reason, run.secrets).splitlines()
        return f"{result.outcome}: {result.url or next(iter(reason), '')}"

    try:
        typer.echo(_printable(asyncio.run(handle())))
    except (LLMError, GitHubError, SandboxError, ValidationError, OSError, TimeoutError) as error:
        _fail(redact(str(error) or "the run took too long", run.secrets))


def register_steward(app: typer.Typer) -> None:
    app.command()(steward)
    app.command(name="steward-serve")(steward_serve)
    app.command(name="issue-event")(issue_event)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


async def _deps_image(github: GitHub, number: int, warn: Callable[[str], None]) -> str:
    """The image already built for the base branch's dependencies, else the plain one. Only the
    base branch's files are read: the pull request's own are not trusted. Nothing is built."""
    try:
        base = (await github.pull_state(number)).base_ref
    except GitHubError as error:
        warn(f"Using {BASE_IMAGE}: the base branch could not be looked up ({error})")
        return BASE_IMAGE
    return await _image_at(github, base, base, warn)


async def _image_at(github: GitHub, ref: str, base: str, warn: Callable[[str], None]) -> str:
    """The image already built for the dependencies at `ref`, else the plain one."""
    try:
        with TemporaryDirectory(prefix="drydock-base-") as folder:
            found = False
            for name in INPUT_FILES:
                text = await github.file_at(name, ref)
                if text is not None:
                    found = True
                    (Path(folder) / name).write_text(text, encoding="utf-8", newline="")
            locked = (Path(folder) / "uv.lock").is_file()
            # Without dependencies there is no such image, and nothing to warn about.
            if not found or not (locked or unlocked_requirements(Path(folder))):
                return BASE_IMAGE
            if image := await built_image(Path(folder)):
                return image
        why = "no dependency image is built for it"
    except (GitHubError, SandboxError, OSError, TimeoutError) as error:
        why = f"its dependency image could not be looked up ({error})"
    warn(
        _printable(
            f"Using {BASE_IMAGE}, without the project's dependencies: {why}. To build one, run "
            f"`uv run drydock sandbox-image --repo <a checkout of {base} you trust>`."
        )
    )
    return BASE_IMAGE


def _save_patch(folder: Path, number: int, report: CiReport) -> Path:
    """The report's fix, as a file `git apply` takes. An earlier one is never written over."""
    assert report.fix is not None
    folder.mkdir(parents=True, exist_ok=True)
    for n in count(1):
        path = folder / (f"pr-{number}.patch" if n == 1 else f"pr-{number}-{n}.patch")
        try:
            with path.open("x", encoding="utf-8", errors="replace", newline="\n") as file:
                file.write(report.fix.diff)
            return path
        except FileExistsError:
            continue
    raise AssertionError("unreachable")


def _printable(text: str) -> str:
    """Without control characters: test output could drive the terminal."""
    return "".join(c for c in text if c in "\n\t" or c.isprintable())


def _fail(message: str) -> Never:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(2)
