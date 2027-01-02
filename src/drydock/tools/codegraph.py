"""`code.graph`: definitions, callers and imports, looked up in the code graph.

The graph is built from the host copy of the repository, before any agent runs, by parsing only:
nothing of the repository is imported or executed. Only files the sandbox also holds are opened, so
withheld, excluded and linked files are not read.
"""

import asyncio
import sqlite3
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from pydantic import Field

from drydock.codegraph.models import BuildStats
from drydock.codegraph.store import CodeGraph
from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.core.trace import Tracer
from drydock.sandbox.base import Sandbox, SandboxError

MAX_RESULTS = 50
_NOTHING = "[none found. The map is incomplete, so this proves nothing: check with search.grep]"


class GraphArgs(FrozenModel):
    relation: Literal["definitions", "callers", "imports"]
    name: str = Field(
        min_length=1,
        max_length=300,
        description="A function or class (`Cart.checkout`); for imports, a file's path",
    )


@asynccontextmanager
async def code_graph(
    root: Path, sandbox: Sandbox, *, enabled: bool, tracer: Tracer | None = None
) -> AsyncIterator[list[Tool]]:
    """The tool over `root`, or nothing if not `enabled` or the graph can't be built."""
    if not enabled:
        yield []
        return
    tracer = tracer or Tracer()
    with CodeGraph(":memory:") as graph:
        tools: list[Tool] = []
        try:
            held = frozenset(await sandbox.list_files())
            stats = await _build(graph, root, held)
            tools = [_graph_tool(graph)]
            tracer.event("code_graph_built", stats=stats)
        except (OSError, sqlite3.Error, ValueError, SandboxError) as error:
            tracer.event("code_graph_failed", error=str(error))  # a help, not a need
        yield tools


async def _build(graph: CodeGraph, root: Path, only: frozenset[str]) -> BuildStats:
    """In a thread, which a cancelled caller stops and waits for, so the graph isn't closed
    under it and no scan outlives the run."""
    stop = threading.Event()
    work = asyncio.ensure_future(asyncio.to_thread(graph.build, root, only, stop.is_set))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        stop.set()
        await asyncio.wait([work])
        work.exception()  # seen: the cancellation is what gets raised
        raise


def _graph_tool(graph: CodeGraph) -> Tool:
    def lines(relation: str, name: str) -> list[str]:
        if relation == "definitions":
            return [f"{s.path}:{s.line}: {s.kind} {s.qualname or s.path}" for s in graph.find(name)]
        if relation == "callers":
            return [
                f"{x.src.path}:{x.src.line}: {x.src.qualname or '(module level)'} calls "
                f"{x.dst.label} ({x.confidence})"
                for x in graph.callers(name)
            ]
        return [
            f"{x.src.path} imports {x.dst.path} ({x.confidence})"
            for x in graph.related(name)
            if x.kind == "imports"
        ]

    @tool(
        "code.graph",
        "Look up a static map of the Python code as it was before any change: `definitions` of "
        "a name, its `callers` (the line is where the caller starts), or the `imports` from and "
        "of a file. Call maps are incomplete: dynamic calls, getattr, fixtures and patching are "
        "not seen, and a `guess` matches by name only. A missing result proves nothing; confirm "
        "with search.grep and fs.read.",
    )
    async def lookup(args: GraphArgs) -> str:
        found = lines(args.relation, args.name)
        if not found:
            return _NOTHING
        more = "\n[more results not shown]" if len(found) > MAX_RESULTS else ""
        return "\n".join(found[:MAX_RESULTS]) + more

    return lookup
