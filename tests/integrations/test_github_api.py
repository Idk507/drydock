"""The client against a fake GitHub. No network."""

import base64
import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from drydock.core.trace import key_like
from drydock.integrations.github_api import FileUpdate, GitHub, GitHubError, ReviewComment

TOKEN = SecretStr("test-token-not-real")  # secret-scan: allow


class Fake:
    def __init__(self, files: dict[str, str] | None = None) -> None:
        self.files = files or {}
        self.writes: list[tuple[str, str, Any]] = []
        self.hosts: set[str] = set()
        self.refuse_pull = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.hosts.add(request.url.host)
        path = request.url.path.removeprefix("/repos/o/r")
        if request.method == "DELETE":
            self.writes.append((request.method, path, None))
            return httpx.Response(204)
        if request.method == "POST" and path == "/pulls" and self.refuse_pull:
            return httpx.Response(self.refuse_pull, json={"message": "no draft pull requests"})
        if request.method == "POST":
            body = json.loads(request.content)
            self.writes.append((request.method, path, body))
            answers: dict[str, dict[str, Any]] = {
                "/pulls": {"number": 7, "html_url": "https://github.com/o/r/pull/7"},
            }
            return httpx.Response(201, json=answers.get(path, {"sha": f"sha-of{path}"}))
        if path.startswith("/contents/"):
            name = path.removeprefix("/contents/")
            if name not in self.files:
                return httpx.Response(404, json={"message": "Not Found"})
            data = base64.b64encode(self.files[name].encode()).decode()
            return httpx.Response(200, json={"encoding": "base64", "content": data})
        if path == "/git/ref/heads/main":
            return httpx.Response(200, json={"object": {"sha": "head"}})
        if path == "/git/commits/head":
            return httpx.Response(200, json={"tree": {"sha": "tree"}})
        if path == "/git/trees/tree":
            entries = [
                {"path": "run.sh", "mode": "100755", "type": "blob"},
                {"path": "link.py", "mode": "120000", "type": "blob"},
            ]
            return httpx.Response(200, json={"tree": entries})
        if path == "/issues":
            page = int(request.url.params["page"])
            items = [{"number": n, "title": "t"} for n in range(100)] if page == 1 else []
            return httpx.Response(200, json=[*items, {"number": 9, "pull_request": {}}])
        if path == "/issues/3":
            return httpx.Response(200, json={"number": 3, "title": "t", "pull_request": {}})
        return httpx.Response(403, json={"message": "nope"})


def client(fake: Fake, token: SecretStr | None = TOKEN) -> GitHub:
    return GitHub("o/r", token, transport=httpx.MockTransport(fake))


async def open_pr(github: GitHub, *files: FileUpdate, branch: str = "drydock/x") -> Any:
    return await github.open_draft_pr(
        branch=branch, base="main", title="t", body="b", message="m", files=files
    )


async def test_a_pr_is_a_new_branch_and_a_draft() -> None:
    fake = Fake({"run.sh": "a\r\nb\r\n"})
    async with client(fake) as github:
        pr = await open_pr(github, FileUpdate(path="run.sh", before="a\nb\n", after="a\nc\n"))

    assert pr.url.endswith("/pull/7")
    posted = {path: body for _, path, body in fake.writes}
    assert posted["/git/blobs"]["content"] == "a\r\nc\r\n"  # GitHub's line endings are kept
    assert posted["/git/trees"]["tree"][0]["mode"] == "100755"
    assert posted["/git/refs"]["ref"] == "refs/heads/drydock/x"
    assert posted["/pulls"]["draft"] is True
    assert {method for method, _, _ in fake.writes} == {"POST"}
    assert fake.hosts == {"api.github.com"}


@pytest.mark.parametrize(
    "update",
    [
        FileUpdate(path="run.sh", before="old\n", after="new\n"),  # changed upstream
        FileUpdate(path="run.sh", before=None, after="new\n"),  # "new" file already there
        FileUpdate(path="gone.py", before="x\n", after="y\n"),  # deleted upstream
    ],
)
async def test_a_stale_checkout_writes_nothing(update: FileUpdate) -> None:
    fake = Fake({"run.sh": "different\n"})
    async with client(fake) as github:
        with pytest.raises(GitHubError, match="differs"):
            await open_pr(github, update)

    assert all(path == "/git/blobs" for _, path, _ in fake.writes)


@pytest.mark.parametrize(
    "path", [".github/workflows/x.yml", ".git/config", ".env", "../x", "/etc/x", "a//b", "C:x"]
)
async def test_unsafe_paths_are_refused(path: str) -> None:
    fake = Fake()
    async with client(fake) as github:
        with pytest.raises(GitHubError):
            await open_pr(github, FileUpdate(path=path, before=None, after="x"))

    assert fake.writes == []


@pytest.mark.parametrize("branch", ["main", "drydock/../main", "drydock/a b", "drydock/"])
async def test_only_drydock_branches_are_created(branch: str) -> None:
    fake = Fake()
    async with client(fake) as github:
        with pytest.raises(GitHubError):
            await open_pr(github, FileUpdate(path="a", before=None, after="x"), branch=branch)
    assert fake.writes == []


async def test_reviews_only_comment() -> None:
    fake = Fake()
    async with client(fake) as github:
        await github.review(1, "abc", "body", [ReviewComment(path="a", line=2, body="c")])

    body = fake.writes[0][2]
    assert body["event"] == "COMMENT" and body["comments"][0]["side"] == "RIGHT"
    assert not any(hasattr(GitHub, name) for name in ("merge", "approve", "close"))


async def test_writing_without_a_token_is_refused_before_any_request() -> None:
    fake = Fake()
    async with client(fake, token=None) as github:
        with pytest.raises(GitHubError, match="GITHUB_TOKEN"):
            await github.add_labels(1, ["bug"])
    assert fake.writes == []


async def test_reading_pages_skips_pull_requests_and_errors_hide_the_token() -> None:
    fake = Fake()
    async with client(fake) as github:
        issues = await github.issues()
        with pytest.raises(GitHubError, match="pull request"):
            await github.issue(3)
        with pytest.raises(GitHubError, match="403") as error:
            await github.labels()

    assert len(issues) == 100
    assert TOKEN.get_secret_value() not in str(error.value)


@pytest.mark.parametrize("repo", ["o", "o/r/x", "../r", "o/..", "o/r?x=1"])
def test_bad_repository_names_are_refused(repo: str) -> None:
    with pytest.raises(GitHubError):
        GitHub(repo)


async def test_a_file_missing_from_the_tree_is_not_given_a_guessed_mode() -> None:
    fake = Fake({"other.sh": "a\n"})
    async with client(fake) as github:
        with pytest.raises(GitHubError, match="mode"):
            await open_pr(github, FileUpdate(path="other.sh", before="a\n", after="b\n"))


async def test_swapping_a_key_for_another_is_still_a_new_key() -> None:
    old, new = "nvapi-" + "a" * 24, "nvapi-" + "b" * 24

    assert key_like(new) - key_like(old)
    assert not key_like(old) - key_like(old)


async def test_a_symlink_is_never_overwritten() -> None:
    fake = Fake({"link.py": "a\n"})
    async with client(fake) as github:
        with pytest.raises(GitHubError, match="link"):
            await open_pr(github, FileUpdate(path="link.py", before="a\n", after="b\n"))

    assert all(path == "/git/blobs" for _, path, _ in fake.writes)


async def test_a_dropped_connection_while_reading_a_file_is_a_github_error() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    async with GitHub("o/r", transport=httpx.MockTransport(down)) as github:
        with pytest.raises(GitHubError, match="could not reach"):
            await github._file("a.py", "main")


@pytest.mark.parametrize(("status", "removed"), [(422, True), (502, False)])
async def test_a_refused_pull_request_leaves_no_branch(status: int, removed: bool) -> None:
    fake = Fake({})
    fake.refuse_pull = status
    async with client(fake) as github:
        with pytest.raises(GitHubError):
            await open_pr(github, FileUpdate(path="new.py", before=None, after="x\n"))

    deletes = [path for method, path, _ in fake.writes if method == "DELETE"]
    assert deletes == (["/git/refs/heads/drydock/x"] if removed else [])
