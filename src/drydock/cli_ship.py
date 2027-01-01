"""`drydock ship`: push the current feature branch, open a draft PR, review it.

Without `--push` it only reads the checkout and says what it would do: nothing is sent to
GitHub or to a model.
"""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Never

import typer
from pydantic import SecretStr, ValidationError

from drydock.config import ConfigError, Settings
from drydock.core.hooks import default_hooks
from drydock.core.subagent import MeteredSpawner
from drydock.core.trace import Tracer, new_run_id, redact
from drydock.integrations.github_api import GitHub, GitHubError
from drydock.integrations.local_git import Checkout, GitError
from drydock.llm.client import LLMClient, LLMError
from drydock.llm.factory import create_client
from drydock.llm.pricing import cost_text
from drydock.pipelines.publish import post_review
from drydock.pipelines.review_pr import ReviewReport, render, review_pr, scrubbed
from drydock.pipelines.ship import ShipError, Shipped, ShipPlan, plan_ship, publish, steward_hint
from drydock.pipelines.steward_pr import unpack_archive
from drydock.sandbox.base import SandboxError
from drydock.sandbox.policy import SandboxPolicy
from drydock.sandbox.select import create_sandbox

GRACE_S = 120.0


def ship(
    repo: Annotated[Path, typer.Option("--repo", help="Your checkout, on the branch")] = Path(),
    base: Annotated[str, typer.Option(help="Target branch [default: the remote's]")] = "",
    remote: Annotated[str, typer.Option(help="The git remote to push to")] = "origin",
    title: Annotated[str, typer.Option(help="PR title [default: last commit's]")] = "",
    push: Annotated[
        bool, typer.Option("--push", help="Push, open a draft PR and review it")
    ] = False,
    post: Annotated[
        bool, typer.Option("--post", help="Also post the review on the PR, as a comment only")
    ] = False,
    image: Annotated[str, typer.Option(help="Sandbox image")] = "drydock-sandbox",
) -> None:
    """Ship the current branch. A dry run unless --push. Exits 1 if the review finds something
    important or is incomplete."""
    if post and not push:
        _fail("--post needs --push")
    if not repo.is_dir():
        _fail(f"not a directory: {repo}")
    try:
        settings = Settings()
    except (ConfigError, ValidationError) as error:
        _fail(str(error))
    secrets = tuple(
        value.get_secret_value()
        for name in type(settings).model_fields
        if isinstance(value := getattr(settings, name), SecretStr)
    )
    checkout = Checkout(repo)
    try:
        plan = plan_ship(checkout, remote=remote, base=base, secrets=secrets)
        slug = checkout.github_slug(remote)
        dirty = checkout.dirty()
    except (ShipError, GitError) as error:
        _fail(redact(str(error), secrets))

    typer.echo(f"{plan.branch} -> {slug}:{plan.base}, {len(plan.subjects)} commit(s)")
    for subject in plan.subjects:
        typer.echo(_printable(f"  {redact(subject, secrets)}"))
    if dirty:
        typer.echo("Uncommitted changes are not shipped, and --push needs them gone.", err=True)
    if not push:
        typer.echo("Dry run: nothing was sent. Run again with --push.")
        return
    if dirty:
        _fail(
            "commit or set aside your changes first: the review reads the files on disk. "
            "If `git status` shows none, run it once and try again"
        )
    if settings.github_token is None:
        _fail("--push needs GITHUB_TOKEN")
    # Everything the review needs is set up first, so a bad setting stops before the push.
    try:
        client = create_client(settings)
        policy = SandboxPolicy(
            image=image,
            exec_timeout_s=settings.exec_timeout_s,
            max_exec_timeout_s=settings.exec_max_timeout_s,
            lifetime_s=4 * 3600,
        )
        run_id = new_run_id()
        tracer = Tracer.for_run(settings.runs_dir, run_id, secrets=secrets)
    except (ConfigError, ValidationError, OSError) as error:
        _fail(redact(str(error), secrets))

    async def send() -> Shipped:
        async with GitHub(slug, settings.github_token) as github:
            return await publish(github, checkout, plan, title=title, secrets=secrets)

    try:
        shipped = asyncio.run(send())
    except (ShipError, GitError, GitHubError) as error:
        _fail(redact(str(error), secrets))
    pull = shipped.pull
    verb = "Opened draft" if shipped.created else "Updated"
    typer.echo(f"{verb} PR #{pull.number}: {pull.url}")

    run = settings.runs_dir / run_id
    try:
        report = asyncio.run(
            _review(settings, client, tracer, policy, checkout, plan, secrets),
        )
        text = render(report)
        (run / "review.md").write_text(text, encoding="utf-8", errors="replace")
        (run / "review.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8", errors="replace"
        )
        typer.echo(_printable(text))
        if post:

            async def comment() -> None:
                async with GitHub(slug, settings.github_token) as github:
                    await post_review(github, pull.number, plan.head, report, secrets=secrets)

            asyncio.run(comment())
            typer.echo("Posted the review on the PR.", err=True)
    except (LLMError, SandboxError, GitHubError, OSError, TimeoutError) as error:
        typer.echo(steward_hint(slug, pull.number))
        _fail(redact(f"the PR is up, but the review failed: {error}", secrets))
    typer.echo(steward_hint(slug, pull.number))
    if report.blocking or not report.complete:
        raise typer.Exit(1)


async def _review(
    settings: Settings,
    client: LLMClient,
    tracer: Tracer,
    policy: SandboxPolicy,
    checkout: Checkout,
    plan: ShipPlan,
    secrets: tuple[str, ...],
) -> ReviewReport:
    spawner = MeteredSpawner(
        client,
        tracer,
        max_usd=settings.run_max_usd,
        max_seconds=settings.run_max_minutes * 60,
        max_tokens=settings.run_max_tokens,
        hooks=default_hooks(tracer),
        caps=settings.caps(),
    )
    with TemporaryDirectory() as folder:
        # The reviewers see the commit being shipped, not whatever else is in the checkout.
        unpack_archive(checkout.archive(plan.head), Path(folder))
        async with asyncio.timeout(settings.run_max_minutes * 60 + GRACE_S):
            sandbox = await create_sandbox(Path(folder), policy, backend=settings.sandbox)
            try:
                report = await review_pr(plan.diff, sandbox, spawner, secrets=secrets)
            finally:
                await sandbox.close()
    typer.echo(f"cost {cost_text(report.cost_usd, spawner.unpriced)}", err=True)
    return scrubbed(report, secrets)


def _printable(text: str) -> str:
    """Without control characters, and safe for a console that can't encode them all."""
    kept = "".join(c for c in text if c in "\n\t" or c.isprintable())
    return kept.encode("ascii", "replace").decode("ascii")


def _fail(message: str) -> Never:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(2)


def register_ship(app: typer.Typer) -> None:
    app.command()(ship)
