"""`research(question)`: ask the Docs Researcher, and pass back only its checked brief.

The question leaves this machine (to the search service), so it is redacted and kept short.
"""

from collections.abc import Callable

from pydantic import Field

from drydock.agents.docs_researcher import DOCS_RESEARCHER, Citation, DocsBrief
from drydock.core.messages import FrozenModel
from drydock.core.subagent import Spawner
from drydock.core.tools import Tool, ToolRegistry, tool
from drydock.core.untrusted import fenced
from drydock.integrations.tavily_client import TavilyClient
from drydock.sandbox.base import Sandbox
from drydock.tools.deps import deps_tool

MAX_VERSIONS = 10


class SearchArgs(FrozenModel):
    query: str = Field(min_length=3, max_length=400)


class ResearchArgs(FrozenModel):
    question: str = Field(
        min_length=10,
        max_length=300,
        description="A question about a public library or tool. Never include project code.",
    )


def research_tool(
    web: TavilyClient,
    spawner: Spawner,
    spent: Callable[[float], None] = lambda _: None,
    *,
    repo: Sandbox | None = None,
) -> Tool:
    """With `repo`, the researcher can look up which version of a library that code uses."""

    @tool(
        "research",
        "Look up documentation for a public library or tool. Returns a short cited answer.",
        timeout_s=300,
    )
    async def research(args: ResearchArgs) -> str:
        found: set[str] = set()
        versions: dict[str, None] = {}  # an ordered set

        def seen(version: str) -> None:
            versions[version] = None

        @tool("web.search", "Search the web.", timeout_s=60)
        async def search(query: SearchArgs) -> str:
            hits = await web.search(spawner.tracer.redact(query.query))
            found.update(hit.url for hit in hits)
            return (
                "\n\n".join(fenced("result", f"{h.url}\n{h.title}\n{h.content}") for h in hits)
                or "[no results]"
            )

        result = await spawner.spawn(
            DOCS_RESEARCHER,
            spawner.tracer.redact(args.question),
            tools=ToolRegistry([search, *([deps_tool(repo, seen)] if repo else [])]),
            output_type=DocsBrief,
        )
        spent(result.cost_usd)
        if result.output is None:
            raise RuntimeError(f"no answer: {result.summary}")
        brief = checked(result.output, found, tuple(versions)[:MAX_VERSIONS])
        return fenced("docs-brief", brief.model_dump_json())

    return research


def checked(brief: DocsBrief, found: set[str], versions: tuple[str, ...] = ()) -> DocsBrief:
    """Drop citations no search returned; a brief left without any is low confidence.
    `versions_checked` is what was looked up, whatever the model put there."""
    cited = tuple(c for c in brief.citations if c.url in found)
    if not brief.citations:  # some models write the links into the answer instead
        named = sorted(url for url in found if url in brief.answer)
        cited = tuple(Citation(url=url, snippet="") for url in named[:5])
    confidence = brief.confidence if cited else "low"
    return brief.model_copy(
        update={"citations": cited, "confidence": confidence, "versions_checked": versions}
    )
