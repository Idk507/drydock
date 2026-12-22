"""The GitHub REST calls Drydock makes, and no others.

Agents never see this client or its token: they return typed results, and code decides what to
send. There is deliberately no way to merge, approve, close, or move an existing branch.
"""

import base64
import re
from collections.abc import Mapping, Sequence
from typing import Any, Self
from urllib.parse import quote

import httpx
from pydantic import Field, SecretStr, ValidationError

from drydock.core.messages import FrozenModel
from drydock.sandbox.base import is_secret_path, relative_parts

API = "https://api.github.com"
BRANCH_PREFIX = "drydock/"
TRUSTED_AUTHORS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
MAX_PAGES = 10
_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_BRANCH = re.compile(r"(?!.*(\.\.|//|@\{))[A-Za-z0-9_][A-Za-z0-9._/-]*")
BOM = "﻿"


class GitHubError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status  # the HTTP status, if GitHub answered


class Issue(FrozenModel):
    number: int
    title: str
    body: str = ""
    labels: tuple[str, ...] = ()
    state: str = "open"
    author_association: str = "NONE"


class Comment(FrozenModel):
    body: str
    author_association: str = "NONE"


class PullRequest(FrozenModel):
    number: int
    url: str
    head_sha: str = ""
    base: str = ""


class PullFacts(FrozenModel):
    """What an approval decision rests on."""

    head_sha: str = Field(min_length=1)
    base_sha: str = Field(min_length=1)
    base_ref: str
    default_branch: str
    title: str
    draft: bool
    author_association: str
    changed_files: int


class PullFile(FrozenModel):
    filename: str = Field(min_length=1)
    status: str
    additions: int
    deletions: int
    patch: str | None = None  # absent for binary and very large files
    previous_filename: str | None = None


class ReviewComment(FrozenModel):
    path: str
    line: int
    body: str


class FileUpdate(FrozenModel):
    path: str
    before: str | None  # what the fix started from; None for a new file
    after: str


class GitHub:
    def __init__(
        self,
        repo: str,
        token: SecretStr | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not _REPO.fullmatch(repo) or any(part in (".", "..") for part in repo.split("/")):
            raise GitHubError(f"expected owner/name, not {repo!r}")
        self.repo = repo
        self._can_write = token is not None
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "drydock",
        }
        if token is not None:
            headers["Authorization"] = f"Bearer {token.get_secret_value()}"
        # Redirects stay off (the default), so the token never follows one to another host.
        self._http = httpx.AsyncClient(
            base_url=f"{API}/repos/{repo}", headers=headers, transport=transport, timeout=30
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *error: object) -> None:
        await self._http.aclose()

    # --- reading ---

    async def issue(self, number: int) -> Issue:
        data = await self._json("GET", f"/issues/{number}")
        if "pull_request" in data:
            raise GitHubError(f"#{number} is a pull request, not an issue")
        return _issue(data)

    async def issues(self, *, state: str = "all") -> tuple[Issue, ...]:
        """Issues, newest first. Pull requests, which the API lists among them, are left out."""
        items = await self._pages("/issues", {"state": state})
        return tuple(_issue(item) for item in items if "pull_request" not in item)

    async def comments(self, number: int) -> tuple[Comment, ...]:
        items = await self._pages(f"/issues/{number}/comments", {})
        return tuple(
            Comment(
                body=item.get("body") or "",
                author_association=item.get("author_association", "NONE"),
            )
            for item in items
        )

    async def labels(self) -> tuple[str, ...]:
        return tuple(item["name"] for item in await self._pages("/labels", {}))

    async def pull(self, number: int) -> PullRequest:
        data = await self._json("GET", f"/pulls/{number}")
        return PullRequest(
            number=data["number"],
            url=data["html_url"],
            head_sha=data["head"]["sha"],
            base=data["base"]["ref"],
        )

    async def pull_diff(self, number: int) -> str:
        response = await self._send(
            "GET", f"/pulls/{number}", headers={"Accept": "application/vnd.github.diff"}
        )
        return response.text

    async def pull_facts(self, number: int) -> PullFacts:
        data = await self._json("GET", f"/pulls/{number}")
        try:
            return PullFacts(
                head_sha=data["head"]["sha"],
                base_sha=data["base"]["sha"],
                base_ref=data["base"]["ref"],
                default_branch=data["base"]["repo"]["default_branch"],
                title=data["title"],
                draft=data["draft"],
                author_association=data["author_association"],
                changed_files=data["changed_files"],
            )
        except (KeyError, TypeError, ValidationError):
            raise GitHubError(f"GitHub's answer for PR #{number} is incomplete") from None

    async def pull_files(self, number: int) -> tuple[PullFile, ...]:
        """At most `MAX_PAGES` hundred; compare with `PullFacts.changed_files`."""
        items = await self._pages(f"/pulls/{number}/files", {})
        keys = PullFile.model_fields
        try:
            return tuple(PullFile(**{k: item[k] for k in keys if k in item}) for item in items)
        except (TypeError, ValidationError):
            raise GitHubError(f"GitHub's file list for PR #{number} is incomplete") from None

    async def file_at(self, path: str, ref: str) -> str | None:
        """A file's text at a commit, or None if it isn't there."""
        return await self._file(path, ref)

    # --- writing ---

    async def create_check_run(self, *, name: str, head_sha: str, title: str, summary: str) -> None:
        """A finished check run that is always `neutral`: it reports, and passes or fails
        nothing. Only GitHub App tokens may create one."""
        self._need_token()
        await self._json(
            "POST",
            "/check-runs",
            json={
                "name": name,
                "head_sha": head_sha,
                "status": "completed",
                "conclusion": "neutral",
                "output": {"title": title, "summary": summary},
            },
        )

    async def add_labels(self, number: int, labels: Sequence[str]) -> None:
        self._need_token()
        await self._json("POST", f"/issues/{number}/labels", json={"labels": list(labels)})

    async def review(
        self, number: int, commit: str, body: str, comments: Sequence[ReviewComment] = ()
    ) -> None:
        """A review that only comments: it can neither approve nor block a merge."""
        self._need_token()
        await self._json(
            "POST",
            f"/pulls/{number}/reviews",
            json={
                "commit_id": commit,
                "event": "COMMENT",
                "body": body,
                "comments": [
                    {"path": c.path, "line": c.line, "side": "RIGHT", "body": c.body}
                    for c in comments
                ],
            },
        )

    async def open_draft_pr(
        self,
        *,
        branch: str,
        base: str,
        title: str,
        body: str,
        message: str,
        files: Sequence[FileUpdate],
    ) -> PullRequest:
        """Commit `files` on a new `drydock/` branch from `base` and open a draft PR.

        Refused if any file on `base` differs from what the change was made against, so a stale
        checkout can't silently undo someone else's work.
        """
        self._need_token()
        plain = _BRANCH.fullmatch(branch) and not branch.endswith(("/", ".", ".lock"))
        if not branch.startswith(BRANCH_PREFIX) or not plain:
            raise GitHubError(f"branch must be a plain name under {BRANCH_PREFIX}: {branch!r}")
        if not _BRANCH.fullmatch(base):
            raise GitHubError(f"not a branch name: {base!r}")
        if not files:
            raise GitHubError("there is nothing to commit")
        for update in files:
            _check_path(update.path)

        head = (await self._json("GET", f"/git/ref/heads/{base}"))["object"]["sha"]
        tree = (await self._json("GET", f"/git/commits/{head}"))["tree"]["sha"]
        trees: dict[str, list[dict[str, Any]]] = {}
        entries: list[dict[str, str]] = []
        for update in files:
            current = await self._file(update.path, head)
            if _normal(current) != _normal(update.before):
                raise GitHubError(
                    f"{update.path} on {base} differs from the code the change was made on; "
                    "update your checkout and run again"
                )
            content = _with_endings(current, update.after)
            blob = await self._json(
                "POST", "/git/blobs", json={"content": content, "encoding": "utf-8"}
            )
            mode = "100644" if current is None else await self._mode(tree, update.path, trees)
            # A symlink reads as the file it points to, but committing text would retarget it.
            if mode not in ("100644", "100755"):
                raise GitHubError(f"{update.path} is a link or submodule, not an ordinary file")
            entries.append({"path": update.path, "mode": mode, "type": "blob", "sha": blob["sha"]})

        new_tree = await self._json("POST", "/git/trees", json={"base_tree": tree, "tree": entries})
        commit = await self._json(
            "POST",
            "/git/commits",
            json={"message": message, "tree": new_tree["sha"], "parents": [head]},
        )
        # Creating a ref fails if the branch exists: nothing is ever overwritten.
        await self._json(
            "POST", "/git/refs", json={"ref": f"refs/heads/{branch}", "sha": commit["sha"]}
        )
        response = await self._request(
            "POST",
            "/pulls",
            json={"title": title, "head": branch, "base": base, "body": body, "draft": True},
        )
        # Only a clear refusal: after a lost reply or a server error the request may exist,
        # and deleting its branch would close it.
        if 400 <= response.status_code < 500:
            await self._send("DELETE", f"/git/refs/heads/{quote(branch)}")
        data = self._checked(response).json()
        return PullRequest(number=data["number"], url=data["html_url"], base=base)

    # --- plumbing ---

    async def _mode(self, tree: str, path: str, seen: dict[str, list[dict[str, Any]]]) -> str:
        """The file's mode, so an executable stays one. Read folder by folder: the one-call
        listing of a big repository is cut short."""
        entry: dict[str, Any] = {"sha": tree}
        for name in path.split("/"):
            sha = entry["sha"]
            if sha not in seen:
                seen[sha] = (await self._json("GET", f"/git/trees/{sha}"))["tree"]
            found = next((e for e in seen[sha] if e["path"] == name), None)
            if found is None:
                raise GitHubError(f"can't find {path} in the tree to keep its mode")
            entry = found
        return str(entry["mode"])

    async def _file(self, path: str, ref: str) -> str | None:
        url = f"/contents/{quote(path)}"
        response = await self._request("GET", url, params={"ref": ref})
        if response.status_code == 404:
            return None
        data = self._checked(response).json()
        if not isinstance(data, dict) or data.get("encoding") != "base64":
            raise GitHubError(f"{path} is not an ordinary file on GitHub (or is over 1 MB)")
        try:
            return base64.b64decode(data["content"]).decode("utf-8")
        except UnicodeDecodeError:
            raise GitHubError(f"{path} is not UTF-8 text on GitHub") from None

    async def _pages(self, url: str, params: Mapping[str, str]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for page in range(1, MAX_PAGES + 1):
            batch = await self._json(
                "GET", url, params={**params, "per_page": "100", "page": str(page)}
            )
            items += batch
            if len(batch) < 100:
                break
        return items

    async def _json(self, method: str, url: str, **options: Any) -> Any:
        return (await self._send(method, url, **options)).json()

    async def _send(self, method: str, url: str, **options: Any) -> httpx.Response:
        return self._checked(await self._request(method, url, **options))

    async def _request(self, method: str, url: str, **options: Any) -> httpx.Response:
        try:
            return await self._http.request(method, url, **options)
        except httpx.HTTPError as error:
            raise GitHubError(f"could not reach GitHub: {type(error).__name__}") from None

    def _checked(self, response: httpx.Response) -> httpx.Response:
        if response.is_success:
            return response
        try:
            detail = str(response.json().get("message", ""))[:300]
        except ValueError:
            detail = ""
        raise GitHubError(
            f"GitHub {response.status_code} on {response.request.method} "
            f"{response.request.url.path}: {detail}",
            status=response.status_code,
        )

    def _need_token(self) -> None:
        if not self._can_write:
            raise GitHubError("writing to GitHub needs GITHUB_TOKEN")


def _issue(data: Mapping[str, Any]) -> Issue:
    return Issue(
        number=data["number"],
        title=data.get("title") or "",
        body=data.get("body") or "",
        labels=tuple(label["name"] for label in data.get("labels", ())),
        state=data.get("state", "open"),
        author_association=data.get("author_association", "NONE"),
    )


def _check_path(path: str) -> None:
    try:
        parts = relative_parts(path)
    except Exception as error:
        raise GitHubError(f"unsafe path {path!r}: {error}") from None
    if not parts or "/".join(parts) != path:
        raise GitHubError(f"unsafe path {path!r}")
    # A token with `workflow` scope could otherwise change what runs with the repo's secrets.
    if parts[0].lower() in (".git", ".github") or is_secret_path(path):
        raise GitHubError(f"Drydock does not commit {path}")


def _normal(text: str | None) -> str | None:
    return None if text is None else text.removeprefix(BOM).replace("\r\n", "\n")


def _with_endings(current: str | None, new: str) -> str:
    """`new` with the line endings and byte-order mark the file has on GitHub."""
    if current is None:
        return new
    body = new.removeprefix(BOM).replace("\r\n", "\n")
    if "\r\n" in current:
        body = body.replace("\n", "\r\n")
    return (BOM if current.startswith(BOM) else "") + body
