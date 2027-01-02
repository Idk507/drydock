"""`drydock improve`: learn from feedback on one target repository."""

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from pydantic import SecretStr

from drydock.cli_memory import BROKEN, PR_URL, fail, open_command, printable
from drydock.core.trace import redact
from drydock.improve.collect import (
    Signal,
    patch_signals,
    pr_signals,
    read_signals,
    repo_runs,
    save_signals,
)
from drydock.improve.folder import repo_data
from drydock.integrations.github_api import GitHub, GitHubError

RepoOption = Annotated[Path, typer.Option("--repo", help="The target repository")]

improve_app = typer.Typer(
    no_args_is_help=True, help="Learn from feedback on a repository: signals and learned skills."
)


def register_improve(app: typer.Typer) -> None:
    app.add_typer(improve_app, name="improve")


@improve_app.command()
def collect(
    repo: RepoOption = Path(),
    pr: Annotated[
        list[str] | None, typer.Option("--pr", help="Also read this PR's URL (repeatable)")
    ] = None,
) -> None:
    """Gather signals: trusted comments and outcomes of Drydock's PRs on this repository, and
    patches the gates rejected. No model is called."""
    memory, settings, secrets = open_command(repo)
    key = memory.repo
    try:
        records = memory.store.all(key)
        runs = repo_runs(settings.runs_dir, key, (r.run_id for r in records if r.run_id))
    except BROKEN as error:
        fail(f"can't read earlier runs: {error}")
    urls: dict[str, str] = {}  # PR -> the run it came from
    for record in records:
        for url in (*record.earlier_prs, record.pr_url):
            if url:
                urls.setdefault(url, record.run_id)
    for run in runs:
        for url in run.pr_urls:
            urls[url] = run.run_id
    for url in pr or ():
        match = PR_URL.fullmatch(url)
        if match is None or (not Path(key).is_absolute() and match[1].lower() != key.lower()):
            fail(f"not a pull request of this repository: {url}")
        urls.setdefault(url, "")
    found, failed = asyncio.run(_read_prs(urls, settings.github_token, secrets))
    found += [s for run in runs for s in patch_signals(run, secrets=secrets)]
    folder = repo_data(settings.runs_dir, key)
    try:
        total, new = save_signals(folder, settings.runs_dir, found)
        signals = read_signals(folder)
    except (OSError, ValueError) as error:
        fail(f"can't save the signals: {error}")
    for signal in signals:
        typer.echo(_line(signal))
    typer.echo(f"{total} signals, {new} new, in {folder}")
    if failed:
        raise typer.Exit(1)


def _line(signal: Signal) -> str:
    about = signal.pr_url or signal.run_id
    text = " ".join(signal.text.split())
    return printable(f"{signal.id}  {signal.kind:14}  {about}  {text}")[:200]


async def _read_prs(
    urls: dict[str, str], token: SecretStr | None, secrets: tuple[str, ...]
) -> tuple[list[Signal], bool]:
    """The signals of each PR, and whether any PR could not be read."""
    found: list[Signal] = []
    failed = False
    for url, run_id in urls.items():
        match = PR_URL.fullmatch(url)
        if match is None:
            continue
        number = int(match[2])
        try:
            async with GitHub(match[1], token) as github:
                state = await github.pull_outcome(number)
                written = (*await github.comments(number), *await github.review_comments(number))
        except GitHubError as error:
            typer.echo(f"Warning: {url}: {redact(str(error), secrets)}", err=True)
            failed = True
            continue
        found += pr_signals(url, state, written, run_id=run_id, secrets=secrets)
    return found, failed
