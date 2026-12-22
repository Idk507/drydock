"""Approvals against a fake GitHub and a scripted model."""

import base64
import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from drydock import cli
from drydock.agents.approvals import POLICY_PATH, PolicyError, parse_policy
from drydock.core.subagent import Spawner
from drydock.integrations.github_api import GitHub, GitHubError
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.approvals import Decision, assess_pull, render, report_check

POLICY = """\
version: 1
mode: observe   # the only one
allowed_paths:
  - "docs/*"
  - "*.md"
denied_paths:
  - 'docs/security/*'
max_files: 3
max_changed_lines: 10
"""
BASE, HEAD = "b" * 40, "a" * 40


def changed(name: str = "docs/a.md", **over: Any) -> dict[str, Any]:
    item = {
        "filename": name,
        "status": "modified",
        "additions": 1,
        "deletions": 1,
        "patch": "@@ -1 +1 @@\n-old\n+new",
    }
    return item | over


class FakeGitHub:
    def __init__(
        self,
        files: list[dict[str, Any]] | None = None,
        *,
        policy: str | None = POLICY,
        diff: str | None = None,
        check_status: int = 201,
        heads: tuple[str, ...] = (HEAD,),
        **pull: Any,
    ) -> None:
        self.files = [changed()] if files is None else files
        self.policy, self.check_status, self.heads = policy, check_status, list(heads)
        self.diff = diff
        self.pull = pull
        self.checks: list[dict[str, Any]] = []
        self.writes: list[str] = []
        self.policy_refs: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/repos/o/r")
        if request.method != "GET":
            self.writes.append(f"{request.method} {path}")
        if path == "/pulls/7":
            if "diff" in request.headers["accept"]:
                if self.diff == "too large":
                    return httpx.Response(406, json={"message": "diff is too large"})
                text = "".join(
                    f"diff --git a/{f['filename']} b/{f['filename']}\n"
                    f"index 1111111..2222222 100644\n{f.get('patch', '')}\n"
                    for f in self.files
                )
                return httpx.Response(200, text=text if self.diff is None else self.diff)
            head = self.heads.pop(0) if len(self.heads) > 1 else self.heads[0]
            data = {
                "head": {"sha": head},
                "base": {"sha": BASE, "ref": "main", "repo": {"default_branch": "main"}},
                "title": "Fix a typo",
                "draft": False,
                "author_association": "MEMBER",
                "changed_files": len(self.files),
            }
            return httpx.Response(200, json=data | self.pull)
        if path == "/pulls/7/files":
            return httpx.Response(200, json=self.files)
        if path == f"/contents/{POLICY_PATH}":
            self.policy_refs.append(request.url.params["ref"])
            if self.policy is None:
                return httpx.Response(404, json={"message": "Not Found"})
            content = base64.b64encode(self.policy.encode()).decode()
            return httpx.Response(200, json={"encoding": "base64", "content": content})
        if path == "/check-runs" and request.method == "POST":
            if self.check_status != 201:
                message = "Resource not accessible by personal access token"
                return httpx.Response(self.check_status, json={"message": message})
            self.checks.append(json.loads(request.content))
            return httpx.Response(201, json={})
        return httpx.Response(500, json={"message": f"unexpected {path}"})

    def hub(self) -> GitHub:
        return GitHub("o/r", SecretStr("t"), transport=httpx.MockTransport(self))


async def decide(fake: FakeGitHub, client: FakeLLMClient | None = None) -> Decision:
    async with fake.hub() as hub:
        return await assess_pull(hub, 7, None if client is None else lambda: Spawner(client))


def said(decision: Decision) -> str:
    return "\n".join(decision.reasons)


async def test_a_small_docs_change_passes_and_the_policy_comes_from_the_base() -> None:
    fake = FakeGitHub()
    decision = await decide(fake)
    assert not decision.needs_human and decision.reasons == ()
    assert fake.policy_refs == [BASE]
    assert fake.writes == []


@pytest.mark.parametrize(
    ("fake", "expected"),
    [
        (FakeGitHub(policy=None), "there is no"),
        (FakeGitHub(policy="version: 2\n"), "policy is invalid"),
        (FakeGitHub(policy=POLICY + "surprise: 1\n"), "policy is invalid"),
        (FakeGitHub([changed("src/x.py")]), "not in allowed_paths"),
        (FakeGitHub([changed("docs/security/a.md")]), "denied by the policy"),
        (FakeGitHub([changed(".drydock/approvals.yml")]), "steers CI"),
        (FakeGitHub([changed(".github/workflows/ci.yml")]), "steers CI"),
        (FakeGitHub([changed("docs/CLAUDE.md")]), "steers CI"),
        (FakeGitHub([changed("docs/.env")]), "credentials"),
        (
            FakeGitHub(
                [changed(status="renamed", previous_filename=".github/x.md", patch=None)],
            ),
            "steers CI",
        ),
        (
            FakeGitHub([changed(patch="@@ -1 +1 @@\n-old\n+ghp_" + "x" * 36)]),
            "looks like a credential",
        ),
        (FakeGitHub([changed(patch=None)]), "can't be read"),
        (FakeGitHub([changed(patch=None, additions=0, deletions=0)]), "can't be read"),
        (FakeGitHub([changed(additions=50)]), "cut short"),
        (FakeGitHub(changed_files=4000), "incomplete"),
        (FakeGitHub([]), "no changed files"),
        (FakeGitHub([changed(f"docs/{n}.md") for n in range(4)]), "over the limit of 3"),
        (FakeGitHub(diff="too large"), "could not be read"),
        (FakeGitHub(diff=""), "may be cut short"),
        (FakeGitHub(diff="diff --git a/l b/l\nnew file mode 120000\n"), "a link"),
        (FakeGitHub(draft=True), "draft"),
        (FakeGitHub(author_association="NONE"), "not trusted"),
        (
            FakeGitHub(base={"sha": BASE, "ref": "x", "repo": {"default_branch": "main"}}),
            "not the default branch",
        ),
        (FakeGitHub(heads=(HEAD, "c" * 40)), "changed while"),
    ],
)
async def test_it_fails_closed(fake: FakeGitHub, expected: str) -> None:
    decision = await decide(fake)
    assert decision.needs_human
    assert expected in said(decision)


async def test_an_unreadable_pull_request_is_an_error() -> None:
    with pytest.raises(GitHubError):
        await decide(FakeGitHub(changed_files=None))


def reviewing(fake_policy: str = POLICY + "model_review: true\n", **over: Any) -> FakeGitHub:
    return FakeGitHub(policy=fake_policy, **over)


def answer(**fields: Any) -> FakeLLMClient:
    return FakeLLMClient([FakeLLMClient.tool_call("submit_result", **fields)])


async def test_a_model_can_only_make_it_stricter() -> None:
    assert not (await decide(reviewing(), answer(needs_human=False))).needs_human

    strict = await decide(reviewing(), answer(needs_human=True, reasons=["weakens a check"]))
    assert strict.needs_human and "model: weakens a check" in said(strict)

    # Rules already want a human: the model isn't asked, so it can't be talked round.
    unused = answer(needs_human=False)
    decision = await decide(reviewing(files=[changed("src/x.py")]), unused)
    assert decision.needs_human and unused.remaining == 1


async def test_a_missing_or_failing_model_needs_a_human() -> None:
    assert "none is available" in said(await decide(reviewing()))
    silent = FakeLLMClient([])
    assert (await decide(reviewing(), silent)).needs_human


async def test_the_check_run_is_neutral_and_nothing_in_it_renders() -> None:
    fake = FakeGitHub([changed("src/@team```<img>.py")])
    decision = await decide(fake)
    async with fake.hub() as hub:
        assert await report_check(hub, decision) is None
    (check,) = fake.checks
    assert check["conclusion"] == "neutral" and check["head_sha"] == HEAD
    assert check["output"]["title"] == "Needs human review"
    summary = check["output"]["summary"]
    assert summary.count("```") == 2 and "@team" not in summary
    assert fake.writes == ["POST /check-runs"]  # no review, no merge
    assert "not approved or merged" in render(decision)


async def test_a_token_that_cannot_create_checks_is_explained() -> None:
    fake = FakeGitHub(check_status=403)
    decision = await decide(fake)
    async with fake.hub() as hub:
        why = await report_check(hub, decision)
    assert why is not None and "GitHub App" in why


async def test_other_check_run_errors_are_raised() -> None:
    fake = FakeGitHub(check_status=500)
    decision = await decide(fake)
    async with fake.hub() as hub:
        with pytest.raises(GitHubError):
            await report_check(hub, decision)


@pytest.mark.parametrize(
    "text",
    [
        "",
        POLICY.replace("mode: observe", "mode: enforce"),
        POLICY.replace('"docs/*"', "docs/*\n  - *.md"),  # fine plain, but `*.md` is an alias
        POLICY.replace('"*.md"', "*.md"),
        POLICY.replace("max_files: 3", "max_files: 3\nmax_files: 100"),
        POLICY.replace("max_files: 3", "max_files: '3'"),
        POLICY.replace("max_files: 3", "max_files: 3000"),
        POLICY + "trusted_authors_only: no\n",
        POLICY + "allowed_paths: [x]\n",
    ],
)
def test_bad_policies_are_refused(text: str) -> None:
    with pytest.raises(PolicyError):
        parse_policy(text)


def test_a_good_policy_is_read() -> None:
    policy = parse_policy("\ufeff" + POLICY.replace("\n", "\r\n"))
    assert policy.allowed_paths == ("docs/*", "*.md")
    assert policy.denied_paths == ("docs/security/*",)
    assert policy.trusted_authors_only and not policy.model_review


def test_the_command_reports_and_survives_a_refused_check(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeGitHub(check_status=403)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setattr(cli, "GitHub", lambda repo, token: fake.hub())
    result = CliRunner().invoke(cli.app, ["approvals", "--github", "o/r", "--pr", "7", "--post"])
    assert result.exit_code == 0, result.output
    assert "would not require human review" in result.output
    assert "no check run was created" in result.output
