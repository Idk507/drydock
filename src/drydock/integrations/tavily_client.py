"""Web search through Tavily's REST API. Runs on the host, never inside a sandbox."""

import asyncio
from typing import Any

import httpx
from pydantic import SecretStr

from drydock.core.messages import FrozenModel

URL = "https://api.tavily.com/search"
MAX_QUERY_CHARS = 400


class TavilyError(Exception):
    pass


class SearchHit(FrozenModel):
    url: str
    title: str = ""
    content: str = ""


class TavilyClient:
    """At most `max_searches` calls per run; a repeated query is answered from memory."""

    def __init__(
        self, api_key: SecretStr, *, http: httpx.AsyncClient | None = None, max_searches: int = 8
    ) -> None:
        self._key = api_key
        self._http = http
        self._left = max_searches
        self._seen: dict[str, tuple[SearchHit, ...]] = {}
        self._turn = asyncio.Lock()

    async def search(self, query: str) -> tuple[SearchHit, ...]:
        # One at a time, so agents asking the same thing together pay for one search.
        async with self._turn:
            return await self._search(query)

    async def _search(self, query: str) -> tuple[SearchHit, ...]:
        query = query[:MAX_QUERY_CHARS]
        if query in self._seen:
            return self._seen[query]
        if self._left <= 0:
            raise TavilyError("this run's web searches are used up")
        self._left -= 1
        headers = {"Authorization": f"Bearer {self._key.get_secret_value()}"}
        body = {"query": query, "max_results": 5}
        try:
            if self._http is not None:
                reply = await self._http.post(URL, json=body, headers=headers)
            else:
                async with httpx.AsyncClient(timeout=30) as http:
                    reply = await http.post(URL, json=body, headers=headers)
            reply.raise_for_status()
            data: Any = reply.json()
            hits = tuple(
                SearchHit(
                    url=item["url"],
                    title=item.get("title") or "",
                    content=(item.get("content") or "")[:2000],
                )
                for item in data["results"]
            )
        except httpx.HTTPStatusError as error:
            raise TavilyError(f"Tavily answered HTTP {error.response.status_code}") from None
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            raise TavilyError(f"the search failed: {type(error).__name__}") from None
        self._seen[query] = hits
        return hits
