import asyncio
import json

import httpx
import pytest
from pydantic import SecretStr

from drydock.agents.docs_researcher import Citation, DocsBrief
from drydock.core.messages import ToolCall
from drydock.core.subagent import Spawner
from drydock.core.tools import ToolRegistry
from drydock.integrations.tavily_client import TavilyClient, TavilyError
from drydock.llm.fake import FakeLLMClient
from drydock.tools.research import checked, research_tool

PAGE = {"url": "https://docs.example/x", "title": "X", "content": "Use x(y=1)."}


class Repo:
    async def read_text(self, path: str) -> str:
        return "x==1.2.3"

    async def list_files(self) -> list[str]:
        return ["requirements.txt"]


def web(sent: list[httpx.Request], status: int = 200, limit: int = 8) -> TavilyClient:
    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(status, json={"results": [PAGE]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    return TavilyClient(SecretStr("tvly-test"), http=http, max_searches=limit)


async def test_searches_are_cached_and_capped() -> None:
    sent: list[httpx.Request] = []
    client = web(sent, limit=1)

    first = await client.search("how to x")

    assert await client.search("how to x") == first and len(sent) == 1
    assert sent[0].headers["authorization"] == "Bearer tvly-test"
    with pytest.raises(TavilyError, match="used up"):
        await client.search("something else")


async def test_the_same_search_at_once_is_sent_once() -> None:
    sent: list[httpx.Request] = []
    client = web(sent)

    await asyncio.gather(client.search("how to x"), client.search("how to x"))

    assert len(sent) == 1


async def test_an_http_error_never_shows_the_key() -> None:
    with pytest.raises(TavilyError) as caught:
        await web([], status=401).search("how to x")

    assert "401" in str(caught.value) and "tvly" not in str(caught.value)


def test_made_up_citations_are_dropped() -> None:
    brief = DocsBrief(
        answer="a",
        citations=(Citation(url="https://made.up", snippet="s"),),
        confidence="high",
    )

    result = checked(brief, {PAGE["url"]})

    assert (result.citations, result.confidence) == ((), "low")


def test_a_returned_link_written_in_the_answer_counts() -> None:
    brief = DocsBrief(answer=f"yes, see {PAGE['url']}", confidence="medium")

    result = checked(brief, {PAGE["url"]})

    assert [c.url for c in result.citations] == [PAGE["url"]]
    assert result.confidence == "medium"


async def test_the_caller_gets_the_brief_and_not_the_page() -> None:
    brief = {
        "answer": "pass y=1",
        "citations": [{"url": PAGE["url"], "snippet": "x(y=1)"}],
        "confidence": "high",
    }
    llm = FakeLLMClient(
        [
            FakeLLMClient.tool_call("web.search", query="x y"),
            FakeLLMClient.tool_call("submit_result", **brief),
        ]
    )
    tools = ToolRegistry([research_tool(web([]), Spawner(llm))])

    result = await tools.run(
        ToolCall(id="0", name="research", arguments={"question": "How do I call x?"})
    )

    assert not result.is_error, result.content
    body = result.content.split("\n", 1)[1].rsplit("\n", 1)[0]
    assert json.loads(body)["confidence"] == "high"
    assert "Use x(y=1)." not in result.content


async def test_the_researcher_can_read_the_pinned_version() -> None:
    llm = FakeLLMClient(
        [
            FakeLLMClient.tool_call("deps.version", package="x"),
            FakeLLMClient.tool_call("submit_result", answer="a", confidence="low"),
        ]
    )
    tools = ToolRegistry([research_tool(web([]), Spawner(llm), repo=Repo())])

    await tools.run(ToolCall(id="0", name="research", arguments={"question": "How do I call x?"}))

    assert "requirements.txt: ==1.2.3" in str(llm.requests[1].messages)


async def test_the_brief_says_which_versions_were_looked_up_not_what_the_model_claims() -> None:
    llm = FakeLLMClient(
        [
            FakeLLMClient.tool_call("deps.version", package="x"),
            FakeLLMClient.tool_call("deps.version", package="x"),
            FakeLLMClient.tool_call(
                "submit_result", answer="a", confidence="low", versions_checked=["x 9.9.9"]
            ),
        ]
    )
    tools = ToolRegistry([research_tool(web([]), Spawner(llm), repo=Repo())])

    result = await tools.run(
        ToolCall(id="0", name="research", arguments={"question": "How do I call x?"})
    )

    body = result.content.split("\n", 1)[1].rsplit("\n", 1)[0]
    assert json.loads(body)["versions_checked"] == ["x ==1.2.3"]


def test_versions_nothing_looked_up_are_dropped() -> None:
    brief = DocsBrief(answer="a", confidence="low", versions_checked=("x 9.9.9",))

    assert checked(brief, set()).versions_checked == ()
