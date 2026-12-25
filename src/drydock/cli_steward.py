"""`drydock steward` (one pull request) and `drydock steward-serve` (the webhook server).

Both only report what they would do unless `--push` is given.
"""

import asyncio
import ipaddress
import logging
import sys
from contextlib import suppress
from itertools import count
from pathlib import Path
from typing import Annotated, Never

import structlog
import typer
from pydantic import SecretStr, ValidationError
from structlog.typing import EventDict

from drydock.agents.steward import CiFailed
from drydock.config import ConfigError, Settings
from drydock.core.hooks import default_hooks
from drydock.core.subagent import MeteredSpawner
from drydock.core.trace import Tracer, new_run_id, redact
from drydock.integrations.github_api import GitHub, GitHubError
from drydock.llm.client import LLMError
from drydock.llm.factory import create_client
from drydock.llm.pricing import cost_text
from drydock.pipelines.fix_ci import CiReport
from drydock.pipelines.steward_pr import (
    PushFailed,
    StewardResult,
    StewardState,
    docker_checkout,
    steward_pr,
)
from drydock.sandbox.base import SandboxError
from drydock.sandbox.policy import SandboxPolicy

GRACE_S = 120.0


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

    def __init__(self, repo: str, image: str, *, push: bool) -> None:
        try:
            self.settings = Settings()
            client = create_client(self.settings)
            self.policy = SandboxPolicy(image=image, exec_timeout_s=600, lifetime_s=4 * 3600)
            GitHub(repo)  # refuses a bad name before anything starts
        except (ConfigError, ValidationError, GitHubError) as error:
            _fail(str(error))
        if push and self.settings.github_token is None:
            _fail("--push needs GITHUB_TOKEN")
        self.repo = repo
        self.push = push
        self.secrets = tuple(
            value.get_secret_value()
            for name in type(self.settings).model_fields
            if isinstance(value := getattr(self.settings, name), SecretStr)
        )
        _configure_logging(self.settings.log_level, self.secrets)
        self.folder = self.settings.runs_dir / "steward"
        self.state = StewardState(self.folder / "state.json")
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
        )

    async def steward(
        self, number: int, *, head_sha: str = "", log: str = "", check_run_id: int = 0
    ) -> tuple[StewardResult, str, Path | None]:
        """One run with its own budget, what it cost, and where its patch was saved."""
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
                    checkout=docker_checkout(github, self.policy),
                    spawner=spawner,
                    state=self.state,
                    push=self.push,
                    head_sha=head_sha,
                    log=log,
                    secrets=self.secrets,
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


def steward(
    github: Annotated[str, typer.Option(help="owner/name")],
    pr: Annotated[int, typer.Option("--pr", min=1, help="PR number")],
    push: Annotated[
        bool, typer.Option("--push", help="Push the fix to the PR's branch and comment")
    ] = False,
    log_file: Annotated[Path | None, typer.Option("--log-file", help="The CI output")] = None,
    image: Annotated[str, typer.Option(help="Sandbox image")] = "drydock-sandbox",
) -> None:
    """Fix a pull request's failing tests in a sandbox. Without --push nothing is written to
    GitHub: the patch is only saved."""
    try:
        log = log_file.read_text(encoding="utf-8-sig", errors="replace") if log_file else ""
    except OSError as error:
        _fail(f"can't read the log file: {error}")
    run = _Run(github, image, push=push)
    try:
        result, cost, saved = asyncio.run(run.steward(pr, log=log))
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
    image: Annotated[str, typer.Option(help="Sandbox image")] = "drydock-sandbox",
) -> None:
    """Receive GitHub webhooks and fix failing CI on pull requests. See docs/GITHUB_APP.md."""
    try:
        import uvicorn

        from drydock.integrations.webhook_server import create_app
    except ImportError:
        _fail("the server needs the steward extra: uv sync --extra steward")
    run = _Run(github, image, push=push)
    secret = run.settings.github_webhook_secret
    if secret is None:
        _fail("set GITHUB_WEBHOOK_SECRET: unsigned webhooks are never accepted")
    if run.settings.github_token is None:
        _fail("set GITHUB_TOKEN: it is needed to read pull requests and check who may stop a run")
    log = structlog.get_logger("drydock.steward")

    async def permission(user: str) -> str:
        async with GitHub(github, run.settings.github_token) as hub:
            return await hub.permission(user)

    async def job(event: CiFailed) -> None:
        result, cost, saved = await run.steward(
            event.number,
            head_sha=event.head_sha,
            log=event.log,
            check_run_id=event.check_run_id,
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
    )
    uvicorn.run(server, host=host, port=port)


def register_steward(app: typer.Typer) -> None:
    app.command()(steward)
    app.command(name="steward-serve")(steward_serve)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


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
