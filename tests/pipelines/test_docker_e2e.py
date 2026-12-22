"""`fix`, `fix-ci`, `review` and `steward` against the real `DockerSandbox`.

Only the model and GitHub are scripted. Skipped like the other Docker tests (see
`tests/sandbox/test_conformance.py`). Every container a test starts must be gone afterwards.
"""

import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from drydock.core.agent import SUBMIT_TOOL
from drydock.core.blackboard import Blackboard
from drydock.core.messages import Message
from drydock.core.subagent import Spawner
from drydock.llm.client import LLMResponse
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.fix_ci import fix_ci
from drydock.pipelines.fix_issue import fix_issue
from drydock.pipelines.review_pr import review_pr
from drydock.pipelines.steward_pr import StewardState, docker_checkout, steward_pr
from drydock.sandbox.docker_provider import DockerSandbox
from drydock.sandbox.policy import SandboxPolicy

from ..sandbox.test_conformance import pytestmark as needs_docker
from .test_steward_pr import Fake

pytestmark = needs_docker

POLICY = SandboxPolicy(exec_timeout_s=60, lifetime_s=600)
BROKEN = "def double(n):\n    return n + 1\n"
FIXED = "def double(n):\n    return n * 2\n"
TESTS = "from app import double\n\n\ndef test_double():\n    assert double(3) == 6\n"


def submit(**fields: Any) -> LLMResponse:
    return FakeLLMClient.tool_call(SUBMIT_TOOL, **fields)


class Writer(FakeLLMClient):
    """Every fixer writes the same file, then submits, however their turns interleave."""

    def __init__(self, content: str, before: Sequence[LLMResponse] = ()) -> None:
        super().__init__(before)
        self.content = content

    async def complete(self, messages: Sequence[Message], **kwargs: Any) -> LLMResponse:
        if self.remaining:
            return await super().complete(messages, **kwargs)
        if any(m.role == "assistant" for m in messages):
            return submit(rationale="doubling adds one")
        return self.tool_call("fs.write", path="app.py", content=self.content)


@pytest.fixture(autouse=True)
def containers(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    started: list[str] = []
    original = DockerSandbox.__init__

    def record(self: DockerSandbox, name: str, *args: Any, **kwargs: Any) -> None:
        started.append(name)
        original(self, name, *args, **kwargs)

    monkeypatch.setattr(DockerSandbox, "__init__", record)
    yield started
    listed = subprocess.run(
        ["docker", "ps", "--all", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout.split()
    left = sorted(set(started) & set(listed))
    if left:
        subprocess.run(["docker", "rm", "--force", *left], capture_output=True, timeout=60)
    assert not left, f"containers left behind: {left}"


def project(root: Path, newline: str = "\r\n") -> Path:
    """A repo as a Windows checkout leaves it."""
    (root / "tests").mkdir(parents=True)
    (root / "app.py").write_text(BROKEN, encoding="utf-8", newline=newline)
    (root / "tests" / "test_app.py").write_text(TESTS, encoding="utf-8", newline=newline)
    (root / "notes é.txt").write_text("x\n", encoding="utf-8")
    return root


async def test_fix(tmp_path: Path) -> None:
    place = {"path": "app.py", "lines": "1-2", "reason": "r", "confidence": 0.9}
    test = "tests/test_issue.py"
    client = Writer(
        FIXED,
        [
            submit(type="bug", severity="low", summary="s", is_actionable=True),
            submit(candidates=[place]),
            submit(ranked_locations=[place], root_cause_hypothesis="h"),
            FakeLLMClient.tool_call("tests.write", path=test, content=TESTS),
            submit(test_path=test, explanation="doubles"),
            submit(matches_issue=True, reason="yes"),
        ],
    )
    sandbox = await DockerSandbox.create(project(tmp_path / "repo"), POLICY)
    try:
        report = await fix_issue(
            "double(3) returns 4",
            sandbox,
            Spawner(client),
            Blackboard.open(tmp_path / "runs", "r"),
            strategies=("symbols",),
        )
    finally:
        await sandbox.close()

    assert report.stage == "VERIFIED", report
    assert report.fix is not None and report.fix.changed_lines == 2
    assert report.fix.changes[0].after == FIXED.replace("\n", "\r\n")


async def test_fix_ci(tmp_path: Path) -> None:
    sandbox = await DockerSandbox.create(project(tmp_path / "repo"), POLICY)
    try:
        report = await fix_ci(sandbox, Spawner(Writer(FIXED)))
    finally:
        await sandbox.close()

    assert report.outcome == "VERIFIED", report
    assert all(a.ok for a in report.attempts), report.attempts


async def test_review(tmp_path: Path) -> None:
    repo = project(tmp_path / "repo")
    diff = (
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n"
        " def double(n):\n-    return n * 2\n+    return n + 1\n"
    )
    finding = {
        "path": "app.py",
        "line": 2,
        "severity": "important",
        "claim": "double adds one",
        "evidence": "return n + 1",
    }
    client = Reviewing(finding)
    sandbox = await DockerSandbox.create(repo, POLICY)
    try:
        # `deep`: the checker may run code, in its own snapshot.
        report = await review_pr(diff, sandbox, Spawner(client), depth="deep")
    finally:
        await sandbox.close()

    assert report.complete, report.problems
    assert [f.line for f in report.findings] == [2]
    assert "assert 4 == 6" in client.output


class Reviewing(FakeLLMClient):
    """Reviewers all report `finding`; the checker runs the tests, then confirms it."""

    def __init__(self, finding: dict[str, Any]) -> None:
        super().__init__([])
        self.finding = finding
        self.output = ""

    async def complete(self, messages: Sequence[Message], **kwargs: Any) -> LLMResponse:
        if "finding to disprove" not in messages[1].text:
            return submit(findings=[self.finding])
        if not any(m.role == "assistant" for m in messages):
            return self.tool_call("tests.run", paths=[])
        self.output = messages[-1].model_dump_json()
        return submit(verdict="confirmed", basis="defect", severity="important", reason="ran it")


async def test_steward(tmp_path: Path) -> None:
    fake = Fake()
    async with fake.client() as github:
        result = await steward_pr(
            github,
            4,
            checkout=docker_checkout(github, POLICY),
            spawner=Spawner(Writer(FIXED)),
            state=StewardState(tmp_path / "state.json"),
            push=True,
        )

    assert result.outcome == "PUSHED", result
    posted = {path: body for _, path, body in fake.writes}
    assert posted["/git/blobs"]["content"] == FIXED
