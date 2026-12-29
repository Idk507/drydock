"""The GitHub REST calls Drydock makes, and no others.

Agents never see this client or its token: they return typed results, and code decides what to
send. There is deliberately no way to merge, approve or close. The one way to move an existing
branch is `push_to_pr`: a fast-forward of a same-repository PR branch, never the default branch.
"""

import base64
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal, Self
from urllib.parse import quote

import httpx
from pydantic import Field, SecretStr, ValidationError

from drydock.core.messages import FrozenModel
from drydock.sandbox.base import is_secret_path, relative_parts

API = "https://api.github.com"
BRANCH_PREFIX = "drydock/"
TRUSTED_AUTHORS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
MAX_PAGES = 10
MAX_LISTED_ITEMS = MAX_PAGES * 100  # a list this long may have been cut short
MAX_ARCHIVE_BYTES = 100_000_000
_ARCHIVE_HOST = "codeload.github.com"
_NEVER_PUSHED = frozenset({"main", "master"})
# Underscores: Enterprise Managed User logins end in `_shortcode`.
_USER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}")
_SHA = re.compile(r"[0-9a-f]{40}")
_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_BRANCH = re.compile(r"(?!.*(\.\.|//|@\{))[A-Za-z0-9_][A-Za-z0-9._/-]*")
BOM = "﻿"


class GitHubError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status  # the HTTP status, if GitHub answered


class PushCancelled(GitHubError):
    """The caller's veto stopped a push before the branch moved."""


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
    user: str = ""
    bot: bool = False


class PullRequest(FrozenModel):
    number: int
    url: str
    head_sha: str = ""
    base: str = ""


class PullState(FrozenModel):
    """What decides whether Drydock may touch a PR's branch."""

    number: int
    open: bool
    head_ref: str
    head_sha: str
    head_repo: str  # empty if the fork was deleted
    base_ref: str
    default_branch: str
    mergeable: bool | None = None  # None while GitHub is still working it out


class ReviewNote(FrozenModel):
    """A review comment or a review's own text. Untrusted."""

    id: str  # "c<number>" for a line comment, "r<number>" for a review
    body: str
    user: str = ""
    bot: bool = False
    path: str = ""
    line: int = 0


class TreeEntry(FrozenModel):
    mode: str
    sha: str
    type: str = "blob"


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
        self._transport = transport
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
                user=(item.get("user") or {}).get("login") or "",
                bot=(item.get("user") or {}).get("type") == "Bot",
            )
            for item in items
        )

    async def pull_outcome(self, number: int) -> Literal["open", "merged", "closed"]:
        data = await self._json("GET", f"/pulls/{number}")
        if data["state"] == "open":
            return "open"
        return "merged" if data.get("merged") else "closed"

    async def review_comments(self, number: int) -> tuple[Comment, ...]:
        """What was written on a PR's code and in its reviews. Untrusted text."""
        items = [
            *await self._pages(f"/pulls/{number}/reviews", {}),
            *await self._pages(f"/pulls/{number}/comments", {}),
        ]
        return tuple(
            Comment(
                body=item.get("body") or "",
                author_association=item.get("author_association", "NONE"),
                user=(item.get("user") or {}).get("login") or "",
                bot=(item.get("user") or {}).get("type") == "Bot",
            )
            for item in items
            if item.get("body")
        )

    async def permission(self, user: str) -> str:
        """`admin`, `write`, `read` or `none` (GitHub reports maintain as write)."""
        if not _USER.fullmatch(user):
            return "none"
        response = await self._request("GET", f"/collaborators/{user}/permission")
        if response.status_code == 404:
            return "none"
        return str(self._checked(response).json().get("permission", "none"))

    async def pull_state(self, number: int) -> PullState:
        data = await self._json("GET", f"/pulls/{number}")
        head, base = data["head"], data["base"]
        return PullState(
            number=data["number"],
            open=data["state"] == "open",
            head_ref=head["ref"],
            head_sha=head["sha"],
            head_repo=(head.get("repo") or {}).get("full_name") or "",
            base_ref=base["ref"],
            default_branch=base["repo"]["default_branch"],
            mergeable=data.get("mergeable"),
        )

    async def review_notes(
        self, number: int, *, everything: bool = False
    ) -> tuple[ReviewNote, ...]:
        """Line comments that still apply to the diff, and what reviewers wrote in reviews that
        did not approve; with `everything`, outdated comments and other reviews too (a stop command
        counts wherever it is). Who wrote them is for the caller to check."""
        notes: list[ReviewNote] = []
        for item in await self._pages(f"/pulls/{number}/comments", {}):
            line = item.get("line")  # None: outdated, the line it was about has changed
            if line is not None or everything:
                notes.append(_note("c", item, path=item.get("path") or "", line=line or 0))
        for item in await self._pages(f"/pulls/{number}/reviews", {}):
            open_review = item.get("state") in ("CHANGES_REQUESTED", "COMMENTED")
            if (open_review or everything) and item.get("body"):
                notes.append(_note("r", item))
        return tuple(notes)

    async def merge_base(self, base: str, head: str) -> str:
        if not (_SHA.fullmatch(base) and _SHA.fullmatch(head)):
            raise GitHubError("not a commit id")
        data = await self._json("GET", f"/compare/{base}...{head}", params={"per_page": "1"})
        return str(data["merge_base_commit"]["sha"])

    async def tree(self, commit: str) -> dict[str, TreeEntry]:
        """Every file, link and submodule at `commit`."""
        tree = (await self._json("GET", f"/git/commits/{commit}"))["tree"]["sha"]
        data = await self._json("GET", f"/git/trees/{tree}", params={"recursive": "1"})
        if data.get("truncated"):
            raise GitHubError("the repository has too many files to list")
        return {
            e["path"]: TreeEntry(mode=e["mode"], sha=e["sha"], type=e["type"])
            for e in data["tree"]
            if e["type"] != "tree"
        }

    async def blob(self, sha: str) -> bytes:
        data = await self._json("GET", f"/git/blobs/{sha}")
        if data.get("encoding") != "base64":
            raise GitHubError("GitHub did not send the file's content")
        return base64.b64decode(data["content"])

    async def annotations(self, check_run_id: int) -> tuple[str, ...]:
        """A failed check's messages, as `path:line message`. Untrusted text."""
        items = await self._pages(f"/check-runs/{check_run_id}/annotations", {})
        return tuple(
            f"{i.get('path', '')}:{i.get('start_line', 0)} {i.get('message', '')}" for i in items
        )

    async def archive(self, sha: str) -> bytes:
        """The repository at `sha` as a gzipped tar."""
        if not _SHA.fullmatch(sha):
            raise GitHubError("not a commit id")
        response = await self._request("GET", f"/tarball/{sha}")
        if response.status_code != 302:
            self._checked(response)
            raise GitHubError("GitHub did not say where the archive is")
        url = httpx.URL(response.headers.get("location", ""))
        if url.scheme != "https" or url.host != _ARCHIVE_HOST:
            raise GitHubError("refused: the archive is not on GitHub")
        data = bytearray()
        # A separate client, so the token is not sent to the download host.
        try:
            async with (
                httpx.AsyncClient(transport=self._transport, timeout=60) as plain,
                plain.stream("GET", url) as download,
            ):
                if not download.is_success:
                    raise GitHubError(f"could not download the code: {download.status_code}")
                async for chunk in download.aiter_bytes():
                    data += chunk
                    if len(data) > MAX_ARCHIVE_BYTES:
                        raise GitHubError("the repository is too large to download")
        except httpx.HTTPError as error:
            raise GitHubError(f"could not download the code: {type(error).__name__}") from None
        return bytes(data)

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

    async def default_branch(self) -> str:
        # A full URL: the client's base URL would gain a trailing slash, which GitHub rejects.
        return str((await self._json("GET", f"{API}/repos/{self.repo}"))["default_branch"])

    async def protected(self, branch: str) -> bool | None:
        """Whether the branch is protected, or None if it isn't on GitHub."""
        response = await self._request("GET", f"/branches/{quote(branch, safe='')}")
        if response.status_code == 404:
            return None
        return bool(self._checked(response).json().get("protected", True))

    async def branch_tip(self, branch: str) -> str | None:
        """The commit at the branch's head on GitHub, or None if it isn't there."""
        response = await self._request("GET", f"/branches/{quote(branch, safe='')}")
        if response.status_code == 404:
            return None
        return str(self._checked(response).json()["commit"]["sha"])

    async def open_pr_for(self, branch: str) -> PullRequest | None:
        """The open PR from this repository's `branch`, if there is one."""
        owner = self.repo.split("/")[0]
        found = await self._json(
            "GET", "/pulls", params={"head": f"{owner}:{branch}", "state": "open"}
        )
        if not found:
            return None
        data = found[0]
        return PullRequest(
            number=data["number"],
            url=data["html_url"],
            head_sha=data["head"]["sha"],
            base=data["base"]["ref"],
        )

    # --- writing ---

    async def create_draft_pr(
        self, *, branch: str, base: str, title: str, body: str
    ) -> PullRequest:
        """A draft PR for a branch that is already on GitHub. Always a draft."""
        self._need_token()
        data = await self._json(
            "POST",
            "/pulls",
            json={"title": title, "head": branch, "base": base, "body": body, "draft": True},
        )
        return PullRequest(number=data["number"], url=data["html_url"], base=base)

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

    async def comment(self, number: int, body: str) -> None:
        self._need_token()
        await self._json("POST", f"/issues/{number}/comments", json={"body": body})

    async def push_to_pr(
        self,
        number: int,
        *,
        expected_head: str,
        message: str,
        files: Sequence[FileUpdate],
        veto: Callable[[], Awaitable[str]] | None = None,
    ) -> str:
        """Add one commit of `files` to the PR's branch and return its id.

        Every condition is checked here, at the write itself: an open PR from this repository,
        not on the default, base, `main`, `master` or a protected branch, whose head is still
        `expected_head`. The ref update is not forced, so GitHub refuses anything but a
        fast-forward. `veto` is asked last, just before the branch moves: a reason from it
        cancels the push with `PushCancelled`.
        """
        branch = await self._pushable(number, expected_head)
        commit = await self._commit(expected_head, message, files, branch)
        await self._move(number, branch, commit, veto)
        return commit

    async def push_merge(
        self,
        number: int,
        *,
        expected_head: str,
        base_sha: str,
        base_ref: str,
        message: str,
        entries: Mapping[str, TreeEntry | None],
        files: Mapping[str, str],
        modes: Mapping[str, str],
        veto: Callable[[], Awaitable[str]] | None = None,
    ) -> str:
        """Merge `base_sha` into the PR's branch with one merge commit, under the same conditions
        as `push_to_pr`. The branch's head is the first parent, so this is a fast-forward:
        nothing is rebased or forced.

        `entries` are taken from the base branch as they are (None deletes); `files` hold the
        text of files both sides changed.
        """
        branch = await self._pushable(number, expected_head, base_ref=base_ref)
        if not _SHA.fullmatch(base_sha):
            raise GitHubError("not a commit id")
        tree = (await self._json("GET", f"/git/commits/{expected_head}"))["tree"]["sha"]
        ours = await self.tree(expected_head)
        changes: list[dict[str, Any]] = []
        for path, entry in entries.items():
            if entry is None:
                gone = ours[path]
                changes.append({"path": path, "mode": gone.mode, "type": gone.type, "sha": None})
            else:
                changes.append({"path": path, **entry.model_dump()})
        for path, text in files.items():
            _check_path(path)
            blob = await self._json(
                "POST", "/git/blobs", json={"content": text, "encoding": "utf-8"}
            )
            mode = modes.get(path, "100644")
            changes.append({"path": path, "mode": mode, "type": "blob", "sha": blob["sha"]})
        new_tree = await self._json("POST", "/git/trees", json={"base_tree": tree, "tree": changes})
        made = await self._json(
            "POST",
            "/git/commits",
            json={
                "message": message,
                "tree": new_tree["sha"],
                "parents": [expected_head, base_sha],
            },
        )
        commit = str(made["sha"])
        await self._move(number, branch, commit, veto)
        return commit

    async def _pushable(self, number: int, expected_head: str, *, base_ref: str = "") -> str:
        """The PR's branch, if Drydock may add to it."""
        self._need_token()
        pull = await self.pull_state(number)
        branch = pull.head_ref
        if base_ref and pull.base_ref != base_ref:  # merging the old one would be wrong
            raise PushCancelled(f"#{number} now has another base branch")
        if not pull.open:
            raise GitHubError(f"#{number} is not open")
        if pull.head_repo.casefold() != self.repo.casefold():
            raise GitHubError(f"#{number} comes from a fork; Drydock does not push to forks")
        if branch in _NEVER_PUSHED | {pull.default_branch, pull.base_ref}:
            raise GitHubError(f"Drydock never pushes to {branch!r}")
        if not _BRANCH.fullmatch(branch) or branch.endswith(("/", ".", ".lock")):
            raise GitHubError(f"not a plain branch name: {branch!r}")
        info = await self._json("GET", f"/branches/{quote(branch, safe='')}")
        if info.get("protected", True):
            raise GitHubError(f"{branch!r} is protected")
        ref = await self._json("GET", f"/git/ref/heads/{quote(branch)}")
        if ref["object"]["sha"] != expected_head:
            raise GitHubError(f"{branch!r} moved while the fix was being made")
        return branch

    async def _move(
        self,
        number: int,
        branch: str,
        commit: str,
        veto: Callable[[], Awaitable[str]] | None,
    ) -> None:
        if not (await self.pull_state(number)).open:  # closed while the commit was being built
            raise PushCancelled(f"#{number} is not open")
        # Asked last: nothing is awaited between this answer and the ref update.
        if veto is not None and (why := await veto()):
            raise PushCancelled(why)
        await self._json(
            "PATCH", f"/git/refs/heads/{quote(branch)}", json={"sha": commit, "force": False}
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
        head = (await self._json("GET", f"/git/ref/heads/{base}"))["object"]["sha"]
        commit = await self._commit(head, message, files, base)
        # Creating a ref fails if the branch exists: nothing is ever overwritten.
        await self._json("POST", "/git/refs", json={"ref": f"refs/heads/{branch}", "sha": commit})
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

    async def _commit(
        self, head: str, message: str, files: Sequence[FileUpdate], where: str
    ) -> str:
        """A commit of `files` on top of `head`, not yet on any branch."""
        if not files:
            raise GitHubError("there is nothing to commit")
        for update in files:
            _check_path(update.path)
        tree = (await self._json("GET", f"/git/commits/{head}"))["tree"]["sha"]
        trees: dict[str, list[dict[str, Any]]] = {}
        entries: list[dict[str, str]] = []
        for update in files:
            current = await self._file(update.path, head)
            if _normal(current) != _normal(update.before):
                raise GitHubError(
                    f"{update.path} on {where} differs from the code the change was made on; "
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
        return str(commit["sha"])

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


def _note(kind: str, item: Mapping[str, Any], *, path: str = "", line: int = 0) -> ReviewNote:
    user = item.get("user") or {}
    return ReviewNote(
        id=f"{kind}{item['id']}",
        body=item.get("body") or "",
        user=user.get("login") or "",
        bot=user.get("type") == "Bot",
        path=path,
        line=line,
    )


def is_plain_branch(name: str) -> bool:
    return bool(_BRANCH.fullmatch(name)) and not name.endswith(("/", ".", ".lock"))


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
