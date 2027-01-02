"""`code.graph`: definitions, callers and imports, looked up in the code graph.

The graph is built from the host copy of the repository, before any agent runs, by parsing only:
nothing of the repository is imported or executed. Only files the sandbox also holds are shown.
"""

import asyncio
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from pydantic import Field

from drydock.codegraph.store import CodeGraph
from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.core.trace import Tracer
from drydock.sandbox.base import Sandbox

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
            stats = await asyncio.to_thread(graph.build, root)
            tools = [_graph_tool(graph, frozenset(await sandbox.list_files()))]
            tracer.event("code_graph_built", stats=stats)
        except (OSError, sqlite3.Error, ValueError) as error:
            tracer.event("code_graph_failed", error=str(error))  # a help, not a need
        yield tools


def _graph_tool(graph: CodeGraph, visible: frozenset[str]) -> Tool:
    def lines(relation: str, name: str) -> list[str]:
        if relation == "definitions":
            return [
                f"{s.path}:{s.line}: {s.kind} {s.qualname or s.path}"
                for s in graph.find(name)
                if s.path in visible
            ]
        if relation == "callers":
            return [
                f"{x.src.path}:{x.src.line}: {x.src.qualname or '(module level)'} calls "
                f"{x.dst.label} ({x.confidence})"
                for x in graph.callers(name)
                if x.src.path in visible and x.dst.path in visible
            ]
        return [
            f"{x.src.path} imports {x.dst.path} ({x.confidence})"
            for x in graph.related(name)
            if x.kind == "imports" and x.src.path in visible and x.dst.path in visible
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
