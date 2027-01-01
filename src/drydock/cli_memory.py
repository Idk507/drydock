"""`drydock memory`: see and correct what earlier runs learned, and learn from their PRs.

The store is one file on the host, `memory.db` under `DRYDOCK_RUNS_DIR`. A run never fails
because of it.
"""

import asyncio
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Never

import typer
from pydantic import SecretStr, ValidationError

from drydock.agents.steward import MARKER
from drydock.config import Settings
from drydock.core.trace import redact
from drydock.integrations.github_api import TRUSTED_AUTHORS, GitHub, GitHubError
from drydock.memory.memory import Memory, repo_key
from drydock.memory.models import MemoryRecord
from drydock.memory.store import MemoryStore

_BROKEN = (sqlite3.Error, OSError, ValueError)
_PR_URL = re.compile(r"https://github\.com/([^/]+/[^/]+)/pull/(\d+)")

RepoOption = Annotated[Path, typer.Option("--repo", help="The repository the memory is about")]

memory_app = typer.Typer(
    no_args_is_help=True, help="What Drydock remembers about a repository between runs."
)


def open_memory(settings: Settings, repo: Path | str, secrets: Sequence[str]) -> Memory | None:
    """The repository's memory, or None when `DRYDOCK_MEMORY` is off. `repo` is a checkout, or
    `owner/name` where there is none."""
    if not settings.memory:
        return None
    return _memory(settings, repo, secrets)


def attach_pr(memory: Memory, run_id: str, url: str) -> None:
    """Note which PR a run's records went into. The PR exists, so this never fails the run."""
    try:
        memory.attach_pr(run_id, url)
    except _BROKEN as error:
        typer.echo(f"Warning: the PR was not noted in memory: {redact(str(error))}", err=True)


def register_memory(app: typer.Typer) -> None:
    app.add_typer(memory_app, name="memory")


def _memory(settings: Settings, repo: Path | str, secrets: Sequence[str]) -> Memory:
    known = tuple(secrets)
    return Memory(
        MemoryStore(settings.runs_dir / "memory.db"),
        repo if isinstance(repo, str) else repo_key(repo),
        lambda text: redact(text, known),
    )


def _open(repo: Path) -> tuple[Memory, Settings, tuple[str, ...]]:
    try:
        settings = Settings()
    except ValidationError as error:
        _fail("; ".join(e["msg"] for e in error.errors(include_input=False)))
    if not repo.is_dir():
        _fail(f"not a directory: {repo}")
    secrets = tuple(
        value.get_secret_value()
        for name in type(settings).model_fields
        if isinstance(value := getattr(settings, name), SecretStr)
    )
    return _memory(settings, repo, secrets), settings, secrets


@memory_app.command(name="list")
def list_records(
    repo: RepoOption = Path(),
    every: Annotated[bool, typer.Option("--all", help="Every repository's records")] = False,
) -> None:
    """One line per record."""
    memory, _, _ = _open(repo)
    try:
        records = memory.store.all(None if every else memory.repo)
    except _BROKEN as error:
        _fail(f"can't read the memory: {error}")
    if not records:
        typer.echo("Nothing remembered yet.")
    for r in records:
        line = f"{r.id}  {r.kind:8}  {r.weight:.2f}  {r.summary}"
        typer.echo(_printable(" ".join(line.split("\n"))[:200]))


@memory_app.command()
def show(record_id: str, repo: RepoOption = Path()) -> None:
    """One record in full."""
    memory, _, _ = _open(repo)
    try:
        record = memory.store.get(record_id)
    except _BROKEN as error:
        _fail(f"can't read the memory: {error}")
    if record is None:
        _fail(f"no record {record_id!r}")
    typer.echo(_printable(record.model_dump_json(indent=2)))


@memory_app.command()
def forget(record_id: str, repo: RepoOption = Path()) -> None:
    """Delete one record."""
    memory, _, _ = _open(repo)
    try:
        found = memory.store.forget(record_id)
    except _BROKEN as error:
        _fail(f"can't change the memory: {error}")
    if not found:
        _fail(f"no record {record_id!r}")
    typer.echo(f"Forgot {record_id}")


@memory_app.command()
def add(
    fact: Annotated[str, typer.Argument(help="A fact about the repository")],
    repo: RepoOption = Path(),
    path: Annotated[
        list[str] | None, typer.Option(help="A file it is about, such as src/app.py (repeatable)")
    ] = None,
) -> None:
    """Tell Drydock a fact about the repository; fixers see the ones that match an issue."""
    memory, _, secrets = _open(repo)
    if not fact.strip():
        _fail("the fact is empty")
    record = MemoryRecord.create(
        repo=memory.repo,
        kind="insight",
        summary=redact(fact.strip(), secrets),
        paths=tuple(path or ()),
    )
    try:
        memory.store.add(record)
    except _BROKEN as error:
        _fail(f"can't change the memory: {error}")
    typer.echo(f"Remembered {record.id}")


@memory_app.command(name="export")
def export_records(
    repo: RepoOption = Path(),
    every: Annotated[bool, typer.Option("--all", help="Every repository's records")] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Write here")] = None,
) -> None:
    """The records as JSON, for `memory import`."""
    memory, _, _ = _open(repo)
    try:
        text = memory.store.dump(None if every else memory.repo)
        if output is None:
            typer.echo(text)
        else:
            output.write_text(text, encoding="utf-8")
    except _BROKEN as error:
        _fail(f"can't export the memory: {error}")


@memory_app.command(name="import")
def import_records(file: Path, repo: RepoOption = Path()) -> None:
    """Add records from an export. They reach your fixers, so import only files you trust."""
    memory, _, _ = _open(repo)
    try:
        count = memory.store.load(file.read_text(encoding="utf-8-sig"))
    except _BROKEN as error:
        _fail(f"can't import {file}: {error}")
    typer.echo(f"Imported {count} records")


@memory_app.command()
def sync(repo: RepoOption = Path()) -> None:
    """Read from GitHub what became of the remembered PRs: merged ones are trusted more, closed
    ones less, and review comments by owners, members and collaborators are kept."""
    memory, settings, secrets = _open(repo)
    try:
        urls = dict.fromkeys(
            r.pr_url for r in memory.store.all(memory.repo) if r.pr_url and not r.outcome
        )
    except _BROKEN as error:
        _fail(f"can't read the memory: {error}")
    if not urls:
        typer.echo("No pull requests to read.")
        return
    failed = asyncio.run(_sync(memory, tuple(urls), settings.github_token, secrets))
    if failed:
        raise typer.Exit(1)


async def _sync(
    memory: Memory, urls: tuple[str, ...], token: SecretStr | None, secrets: tuple[str, ...]
) -> bool:
    """Whether any PR could not be read."""
    failed = False
    for url in urls:
        match = _PR_URL.fullmatch(url)
        if match is None:
            continue
        slug, number = match[1], int(match[2])
        try:
            async with GitHub(slug, token) as github:
                state = await github.pull_outcome(number)
                if state == "open":
                    typer.echo(f"{url}: still open")
                    continue
                written = (*await github.comments(number), *await github.review_comments(number))
            # Anyone can comment on a public PR: only people with a say in the repo are kept.
            comments = tuple(
                c.body
                for c in written
                if c.author_association in TRUSTED_AUTHORS
                and not c.bot
                and not c.body.startswith(MARKER)
            )
            memory.outcome(url, merged=state == "merged", comments=comments)
        except (GitHubError, *_BROKEN) as error:
            typer.echo(f"Warning: {url}: {redact(str(error), secrets)}", err=True)
            failed = True
            continue
        typer.echo(f"{url}: {state}, {len(comments)} comments")
    return failed


def _printable(text: str) -> str:
    """Without control characters: remembered text could drive the terminal."""
    return "".join(c for c in text if c in "\n\t" or c.isprintable())


def _fail(message: str) -> Never:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(2)
