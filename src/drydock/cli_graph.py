"""`drydock graph`: build and ask the code graph of a repository.

The store is a file on the host, one per repository, under `DRYDOCK_RUNS_DIR`. The repository is
read and parsed, never imported or run.
"""

import hashlib
import sqlite3
import sys
from pathlib import Path
from typing import Annotated, Literal, Never

import typer
from pydantic import ValidationError

from drydock.codegraph.models import BuildStats, Link, Symbol
from drydock.codegraph.store import CodeGraph
from drydock.config import Settings

MAX_LINES = 50

RepoOption = Annotated[Path, typer.Option("--repo", help="The repository to read")]
Question = Literal["find", "callers", "related", "tests-for"]

graph_app = typer.Typer(
    no_args_is_help=True, help="A map of a repository: its definitions and how they are linked."
)


def register_graph(app: typer.Typer) -> None:
    app.add_typer(graph_app, name="graph")


@graph_app.command()
def build(repo: RepoOption = Path()) -> None:
    """Read the repository's Python files into the graph."""
    with _open(repo) as graph:
        stats = _build(graph, repo)
    typer.echo(
        f"{stats.files} files ({stats.parsed} parsed, {stats.removed} removed, "
        f"{stats.unparsed} unparsable, {stats.skipped} skipped)"
    )


@graph_app.command()
def query(
    what: Annotated[Question, typer.Argument(help="The question")],
    name: Annotated[str, typer.Argument(help="A function or class, or a file for `related`")],
    repo: RepoOption = Path(),
) -> None:
    """Ask the graph. It is brought up to date first."""
    with _open(repo) as graph:
        _build(graph, repo)
        try:
            if what == "find":
                lines = [_symbol(s) for s in graph.find(name)]
            elif what == "callers":
                lines = [_link(link) for link in graph.callers(name)]
            elif what == "related":
                lines = [_link(link) for link in graph.related(name)]
            else:
                lines = [_link(link) for link in graph.tests_for(name)]
        except sqlite3.Error as error:
            _fail(f"can't read the graph: {error}")
    if not lines:
        typer.echo("Nothing found. Calls made at run time are not seen.")
    for line in lines[:MAX_LINES]:
        typer.echo(_shown(line))
    if len(lines) > MAX_LINES:
        typer.echo(f"... and {len(lines) - MAX_LINES} more")


def _open(repo: Path) -> CodeGraph:
    try:
        settings = Settings()
    except ValidationError as error:
        _fail("; ".join(e["msg"] for e in error.errors(include_input=False)))
    if not repo.is_dir():
        _fail(f"not a directory: {repo}")
    key = hashlib.sha256(str(repo.resolve()).encode("utf-8", "surrogateescape")).hexdigest()
    try:
        return CodeGraph(settings.runs_dir / "graph" / f"{key[:16]}.db")
    except (sqlite3.Error, OSError) as error:
        _fail(f"can't open the graph: {error}")


def _build(graph: CodeGraph, repo: Path) -> BuildStats:
    try:
        stats = graph.build(repo)
    except (sqlite3.Error, OSError) as error:
        _fail(f"can't build the graph: {error}")
    if stats.truncated:
        typer.echo("Warning: the repository is too large to read all of it.", err=True)
    return stats


def _shown(line: str) -> str:
    """Names come from the repository: no control codes, and nothing the output can't encode."""
    text = "".join(c for c in line if c.isprintable())
    encoding = sys.stdout.encoding or "utf-8"
    return text.encode(encoding, "replace").decode(encoding)


def _symbol(symbol: Symbol) -> str:
    return f"{symbol.path}:{symbol.line}  {symbol.kind} {symbol.qualname}".rstrip()


def _link(link: Link) -> str:
    return (
        f"{link.src.label}:{link.src.line}  {link.kind}  "
        f"{link.dst.label}:{link.dst.line}  [{link.confidence}]"
    )


def _fail(message: str) -> Never:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(2)
