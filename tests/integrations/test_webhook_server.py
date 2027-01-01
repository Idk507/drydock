"""The webhook endpoint, called in process. No network, no server."""

import asyncio
import contextlib
import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import structlog
from structlog.testing import capture_logs
from typer.testing import CliRunner

from drydock import cli_steward
from drydock.agents.steward import CiFailed, Job, TaskRequested, Triggers
from drydock.cli import app as cli
from drydock.config import Settings
from drydock.core.filelock import LockBusy
from drydock.integrations.github_api import GitHubError
from drydock.integrations.webhook_server import create_app, signature_matches
from drydock.pipelines.steward_pr import MAX_JOB_STARTS, StewardState

SECRET = "test-secret-not-real"  # secret-scan: allow


def sign(body: bytes, secret: str = SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


@pytest.fixture(autouse=True)
def fresh_logging() -> None:
    """A CLI test leaves structlog writing to a stream that is closed by now."""
    structlog.reset_defaults()


class Server:
    def __init__(self, tmp_path: Path) -> None:
        self.jobs: list[Job] = []
        self.state = StewardState(tmp_path / "state.json")
        self.app = create_app(
            secret=SECRET,
            repo="o/r",
            state=self.state,
            permission=self.permission,
            run_job=self.job,
        )

    async def permission(self, user: str) -> str:
        return "write" if user == "amy" else "read"

    async def job(self, event: Job) -> None:
        self.jobs.append(event)

    async def send(
        self,
        event: str,
        payload: dict[str, Any],
        *,
        delivery: str = "d1",
        signature: str | None = None,
    ) -> httpx.Response:
        body = json.dumps(payload).encode()
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/webhook",
                content=body,
                headers={
                    "X-GitHub-Event": event,
                    "X-GitHub-Delivery": delivery,
                    "X-Hub-Signature-256": sign(body) if signature is None else signature,
                },
            )
        await asyncio.gather(*self.app.state.jobs)
        return response


CHECK = {
    "repository": {"full_name": "o/r"},
    "action": "completed",
    "check_run": {
        "id": 1,
        "conclusion": "failure",
        "head_sha": "a" * 40,
        "pull_requests": [{"number": 4}],
    },
}


def stop(user: str) -> dict[str, Any]:
    return {
        "repository": {"full_name": "o/r"},
        "action": "created",
        "issue": {"number": 4, "pull_request": {}},
        "comment": {"body": "@drydock stop", "user": {"login": user, "type": "User"}},
    }


def test_signatures() -> None:
    assert signature_matches(SECRET, b"x", sign(b"x"))
    assert not signature_matches(SECRET, b"y", sign(b"x"))
    assert not signature_matches(SECRET, b"x", sign(b"x", "other"))
    assert not signature_matches(SECRET, b"x", "sha256=é")
    assert not signature_matches("", b"x", sign(b"x", ""))


def test_no_secret_no_server(tmp_path: Path) -> None:
    server = Server(tmp_path)
    with pytest.raises(ValueError):
        create_app(
            secret="",
            repo="o/r",
            state=server.state,
            permission=server.permission,
            run_job=server.job,
        )


@pytest.mark.parametrize("signature", ["", "sha256=00", sign(b"other")])
async def test_an_unsigned_delivery_does_nothing(tmp_path: Path, signature: str) -> None:
    server = Server(tmp_path)

    response = await server.send("check_run", CHECK, signature=signature)

    assert response.status_code == 401 and server.jobs == []
    assert not server.state.path.exists()


async def test_a_failed_check_is_queued_once(tmp_path: Path) -> None:
    server = Server(tmp_path)

    first = await server.send("check_run", CHECK)
    again = await server.send("check_run", CHECK)

    assert first.status_code == 202 and again.json() == {"result": ["duplicate"]}
    assert [j.number for j in server.jobs] == [4]


async def test_only_a_writer_can_stop(tmp_path: Path) -> None:
    server = Server(tmp_path)

    await server.send("issue_comment", stop("mallory"))
    assert not server.state.stopped("o/r#4")
    await server.send("issue_comment", stop("amy"), delivery="d2")
    assert server.state.stopped("o/r#4")


async def test_many_failed_checks_on_one_commit_queue_one_job(tmp_path: Path) -> None:
    server = Server(tmp_path)
    release = asyncio.Event()
    started: list[int] = []

    async def slow(event: CiFailed) -> None:
        started.append(event.number)
        await release.wait()

    app = create_app(
        secret=SECRET, repo="o/r", state=server.state, permission=server.permission, run_job=slow
    )
    other = CHECK | {"check_run": CHECK["check_run"] | {"pull_requests": [{"number": 5}]}}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

        async def send(payload: dict[str, Any], delivery: str) -> int:
            body = json.dumps(payload).encode()
            headers = {
                "X-GitHub-Event": "check_run",
                "X-GitHub-Delivery": delivery,
                "X-Hub-Signature-256": sign(body),
            }
            return (await client.post("/webhook", content=body, headers=headers)).status_code

        matrix = [await send(CHECK, f"m{i}") for i in range(30)]
        another_pull = await send(other, "other")
        release.set()
        await asyncio.gather(*app.state.jobs)
        rerun = await send(CHECK, "later")
        await asyncio.gather(*app.state.jobs)

    assert matrix == [202, *[200] * 29] and another_pull == 202 and rerun == 202
    assert started == [4, 5, 4]  # once a job has ended, the pipeline decides about a rerun


async def test_a_failed_job_does_not_log_secrets(tmp_path: Path) -> None:
    server = Server(tmp_path)

    async def fail(event: CiFailed) -> None:
        raise RuntimeError("401 for key plain-api-key-value")

    server.app = create_app(
        secret=SECRET,
        repo="o/r",
        state=server.state,
        permission=server.permission,
        run_job=fail,
        secrets=("plain-api-key-value",),
    )
    with capture_logs() as logs:
        await server.send("check_run", CHECK)

    (entry,) = logs
    assert entry["event"] == "job_failed" and "plain-api-key-value" not in str(entry)


def test_serve_refuses_to_start_without_a_webhook_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        llm_provider="anthropic",
        anthropic_api_key="test-not-real",  # secret-scan: allow
        github_webhook_secret=None,
        runs_dir=tmp_path,
        _env_file=None,
    )
    monkeypatch.setattr(cli_steward, "Settings", lambda: settings)

    result = CliRunner().invoke(cli, ["steward-serve", "--github", "o/r"])

    assert result.exit_code == 2 and "GITHUB_WEBHOOK_SECRET" in result.output


@pytest.mark.parametrize(
    ("event", "action", "extra", "task"),
    [
        ("pull_request_review", "submitted", "review", "reviews"),
        ("pull_request_review_comment", "created", "comment", "reviews"),
        ("pull_request", "synchronize", None, "conflicts"),
    ],
)
async def test_reviews_and_changed_pulls_are_queued(
    tmp_path: Path, event: str, action: str, extra: str | None, task: str
) -> None:
    server = Server(tmp_path)
    payload: dict[str, Any] = {
        "repository": {"full_name": "o/r"},
        "action": action,
        "pull_request": {"number": 4, "head": {"sha": "a" * 40}},
    }
    if extra:
        payload[extra] = {"body": "please rename", "user": {"login": "amy", "type": "User"}}

    response = await server.send(event, payload)

    assert response.status_code == 202
    assert server.jobs == [TaskRequested(number=4, head_sha="a" * 40, task=task)]


@pytest.mark.parametrize(
    ("event", "action", "extra"),
    [
        ("pull_request_review", "submitted", "review"),
        ("pull_request_review_comment", "created", "comment"),
    ],
)
async def test_a_stop_in_a_review_is_a_stop(
    tmp_path: Path, event: str, action: str, extra: str
) -> None:
    server = Server(tmp_path)
    payload: dict[str, Any] = {
        "repository": {"full_name": "o/r"},
        "action": action,
        "pull_request": {"number": 4, "head": {"sha": "a" * 40}},
        extra: {"body": "@drydock stop", "user": {"login": "amy", "type": "User"}},
    }

    response = await server.send(event, payload)

    assert response.json() == {"result": ["stopped"]} and server.jobs == []
    assert server.state.stopped("o/r#4")


def build(state: StewardState, run_job: Any, **options: Any) -> Any:
    async def permission(user: str) -> str:
        return "write"

    return create_app(
        secret=SECRET,
        repo="o/r",
        state=state,
        permission=permission,
        run_job=run_job,
        **options,
    )


async def post(app: Any, event: str, payload: dict[str, Any], delivery: str) -> None:
    body = json.dumps(payload).encode()
    headers = {
        "X-GitHub-Event": event,
        "X-GitHub-Delivery": delivery,
        "X-Hub-Signature-256": sign(body),
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/webhook", content=body, headers=headers)).status_code == 202


OTHER = CHECK | {"check_run": CHECK["check_run"] | {"pull_requests": [{"number": 5}]}}


async def test_queued_and_running_jobs_survive_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    claimed: list[str] = []

    async def hang(event: Job) -> None:
        claimed.append(StewardState(path).claim(f"o/r#{event.number}", "a" * 40, "push"))
        await asyncio.Event().wait()

    first = build(StewardState(path), hang)
    async with first.router.lifespan_context(first):
        await post(first, "check_run", CHECK, "one")
        await post(first, "check_run", OTHER, "two")
        await asyncio.sleep(0.05)
    assert claimed == [""]  # one was running, one waiting, when the server stopped

    done: list[int] = []

    async def finish(event: Job) -> None:
        # The interrupted run's claim was given back.
        claimed.append(StewardState(path).claim(f"o/r#{event.number}", "a" * 40, "push"))
        done.append(event.number)

    for _ in range(2):  # a finished job is not run again
        again = build(StewardState(path), finish)
        async with again.router.lifespan_context(again):
            await asyncio.gather(*again.state.jobs)

    assert done == [4, 5] and claimed == ["", "", ""]


async def test_a_job_that_keeps_killing_the_server_is_dropped(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    started: list[int] = []

    async def hang(event: Job) -> None:
        started.append(event.number)
        await asyncio.Event().wait()

    first = build(StewardState(path), hang)
    async with first.router.lifespan_context(first):
        await post(first, "check_run", CHECK, "one")
        await asyncio.sleep(0.05)
    for _ in range(5):
        again = build(StewardState(path), hang)
        async with again.router.lifespan_context(again):
            await asyncio.sleep(0.05)

    assert started == [4] * MAX_JOB_STARTS


async def test_saved_jobs_hold_no_secrets(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    key = "ghp_" + "a1B2" * 9

    async def hang(event: Job) -> None:
        await asyncio.Event().wait()

    app = build(StewardState(path), hang, secrets=("plain-api-key-value",))
    check = CHECK["check_run"] | {"output": {"summary": f"{key} {SECRET} plain-api-key-value"}}
    async with app.router.lifespan_context(app):
        await post(app, "check_run", CHECK | {"check_run": check}, "one")
        saved = path.read_text(encoding="utf-8")

    assert "ci_failed" in saved and "[redacted]" in saved
    assert not any(x in saved for x in (key, SECRET, "plain-api-key-value"))


async def idle(event: Job) -> None:
    await asyncio.Event().wait()


async def test_a_second_server_for_a_repository_does_not_start(tmp_path: Path) -> None:
    first, second = (build(StewardState(tmp_path / "state.json"), idle) for _ in range(2))

    async with first.router.lifespan_context(first):
        with pytest.raises(LockBusy):
            async with second.router.lifespan_context(second):
                pass


async def test_similar_repository_names_do_not_share_a_lock(tmp_path: Path) -> None:
    async def permission(user: str) -> str:
        return "write"

    one, two = (
        create_app(
            secret=SECRET,
            repo=repo,
            state=StewardState(tmp_path / "state.json"),
            permission=permission,
            run_job=idle,
        )
        for repo in ("a/b_c", "a_b/c")
    )

    async with one.router.lifespan_context(one), two.router.lifespan_context(two):
        pass


async def test_a_job_is_never_saved_without_its_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(self: StewardState, delivery: str) -> None:
        raise RuntimeError("died before remembering")

    monkeypatch.setattr(StewardState, "remember", crash, raising=False)
    state = StewardState(tmp_path / "state.json")
    app = build(state, idle)
    async with app.router.lifespan_context(app):
        with contextlib.suppress(RuntimeError):
            await post(app, "check_run", CHECK, "one")

        assert not state.jobs("o/r") or state.seen("one")


ISSUE = {
    "repository": {"full_name": "o/r"},
    "action": "labeled",
    "label": {"name": "drydock"},
    "sender": {"login": "amy", "type": "User"},
    "issue": {"number": 7, "state": "open", "title": "Crash", "body": "on start"},
}


@pytest.mark.parametrize(("answer", "kept"), [("read", 0), ("error", 1), ("write", 0)])
async def test_a_restored_issue_job_asks_for_write_access_again(
    tmp_path: Path, answer: str, kept: int
) -> None:
    state = StewardState(tmp_path / "state.json")
    ran: list[int] = []
    first = build(state, idle, triggers=Triggers())
    async with first.router.lifespan_context(first):
        await post(first, "issues", ISSUE, "one")
        await asyncio.sleep(0.05)

    async def permission(user: str) -> str:
        if answer == "error":
            raise GitHubError("502", 502)
        return answer

    async def finish(event: Job) -> None:
        ran.append(event.number)

    again = create_app(
        secret=SECRET,
        repo="o/r",
        state=state,
        permission=permission,
        run_job=finish,
        triggers=Triggers(),
    )
    async with again.router.lifespan_context(again):
        await asyncio.gather(*again.state.jobs)

    assert ran == ([7] if answer == "write" else [])
    assert len(state.jobs("o/r")) == kept
