"""The GitHub webhook endpoint. Needs the `steward` extra (FastAPI).

A delivery is believed only if its HMAC-SHA256 signature matches, and is not even parsed before
that. Jobs run one at a time in the background; `@drydock stop` is handled at once, so it takes
effect while a job is running.
"""

import asyncio
import hashlib
import hmac
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from drydock.agents.steward import (
    CiFailed,
    IssueRequested,
    Job,
    StopRequested,
    TaskRequested,
    Triggers,
    actions,
    may_command,
)
from drydock.core.trace import redact
from drydock.integrations.github_api import GitHubError
from drydock.pipelines.steward_pr import StewardState, pull_key

MAX_BODY_BYTES = 5_000_000
MAX_QUEUED = 20

_log = structlog.get_logger("drydock.webhook")


def signature_matches(secret: str, body: bytes, header: str) -> bool:
    """Constant time, and never true without a secret."""
    if not secret:
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected.encode(), header.encode("utf-8", errors="replace"))


def create_app(
    *,
    secret: str,
    repo: str,
    state: StewardState,
    permission: Callable[[str], Awaitable[str]],
    run_job: Callable[[Job], Awaitable[None]],
    secrets: tuple[str, ...] = (),
    triggers: Triggers | None = None,
) -> FastAPI:
    """`secrets` are kept out of the log, along with the webhook secret. With `triggers`, writers
    can also start a fix from an issue."""
    if not secret:
        raise ValueError("a webhook secret is required")
    jobs: set[asyncio.Task[None]] = set()
    # One commit's matrix of failed checks is one job, and must not fill the queue.
    waiting: set[tuple[int, str, str]] = set()
    turn = asyncio.Lock()

    def queued_as(event: Job) -> tuple[int, str, str]:
        if isinstance(event, IssueRequested):
            return event.number, "", "issue"
        what = event.task if isinstance(event, TaskRequested) else "ci"
        return event.number, event.head_sha, what

    async def work(event: Job) -> None:
        async with turn:
            # A later review on the same commit must be able to queue while this one runs.
            if isinstance(event, TaskRequested):
                waiting.discard(queued_as(event))
            try:
                await run_job(event)
            except Exception as error:  # one failed job must not stop the server
                _log.error(
                    "job_failed",
                    pull=event.number,
                    error=type(error).__name__,
                    detail=redact(str(error), [secret, *secrets])[:500],
                )
            finally:
                if isinstance(event, (CiFailed, IssueRequested)):
                    waiting.discard(queued_as(event))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.jobs = jobs

    @app.post("/webhook")
    async def webhook(request: Request) -> JSONResponse:
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY_BYTES:
                raise HTTPException(413, "too large")
        signature = request.headers.get("x-hub-signature-256", "")
        if not signature_matches(secret, bytes(body), signature):
            raise HTTPException(401, "bad signature")
        delivery = request.headers.get("x-github-delivery", "")
        if not delivery or len(delivery) > 100:
            raise HTTPException(400, "no delivery id")
        try:
            payload = json.loads(bytes(body))
        except (ValueError, RecursionError):
            raise HTTPException(400, "not JSON") from None
        if not isinstance(payload, dict):
            raise HTTPException(400, "not a JSON object")
        if state.seen(delivery):
            return JSONResponse({"result": ["duplicate"]})

        async def may(user: str) -> bool:
            try:
                return may_command(await permission(user))
            except GitHubError:
                raise HTTPException(502, "can't check that user's access") from None

        results: list[str] = []
        event = request.headers.get("x-github-event", "")
        for action in actions(event, payload, repo, triggers):
            if isinstance(action, IssueRequested) and not await may(action.user):
                results.append("ignored: no write access")
            elif isinstance(action, StopRequested):
                allowed = await may(action.user)
                if allowed:
                    state.stop(pull_key(repo, action.number))
                results.append("stopped" if allowed else "ignored: no write access")
            elif isinstance(action, (CiFailed, TaskRequested, IssueRequested)):
                commit = queued_as(action)
                if commit in waiting:
                    results.append("already queued")
                    continue
                if len(jobs) >= MAX_QUEUED:
                    raise HTTPException(503, "too many jobs waiting")
                job = asyncio.create_task(work(action))
                jobs.add(job)
                job.add_done_callback(jobs.discard)
                waiting.add(commit)
                results.append("queued")
            else:
                results.append(f"ignored: {action.reason}")
        state.remember(delivery)
        return JSONResponse({"result": results}, status_code=202 if "queued" in results else 200)

    return app
