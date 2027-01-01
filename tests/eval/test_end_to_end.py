"""The whole fix pipeline with real pytest, real diffs and `git apply`; only the model is scripted.

`HostSandbox` runs code on this machine with no isolation. It is for tests only, and everything it
runs here is the toy code in `seeded_bugs` plus the edits scripted below.
"""

import asyncio
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import pytest
from pydantic import SecretStr

from drydock.core.agent import SUBMIT_TOOL
from drydock.core.messages import Message
from drydock.core.subagent import Spawner
from drydock.eval.run import evaluate, summary
from drydock.eval.seeded_bugs import CASES, SeededBug
from drydock.integrations.tavily_client import TavilyClient
from drydock.llm.client import LLMResponse
from drydock.llm.fake import FakeLLMClient
from drydock.sandbox.base import ExecResult, SandboxError
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox


class HostSandbox(LocalUnsafeSandbox):
    def __init__(self, source: Path, scratch: Path) -> None:
        self.root = Path(mkdtemp(dir=scratch))
        shutil.copytree(source, self.root, dirs_exist_ok=True)
        self.scratch = scratch
        super().__init__(self.root)

    async def read_bytes(self, path: str) -> bytes:
        return (self.root / path).read_bytes()

    async def write_text(self, path: str, text: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        command = [sys.executable, "-B", *argv[1:]]
        done = await asyncio.to_thread(
            subprocess.run, command, cwd=self.root, capture_output=True, timeout=120
        )
        return ExecResult(
            exit_code=done.returncode,
            stdout=done.stdout.decode("utf-8", errors="replace"),
            stderr=done.stderr.decode("utf-8", errors="replace"),
        )

    async def snapshot(self) -> "HostSandbox":
        return HostSandbox(self.root, self.scratch)

    async def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def submit(**fields: object) -> LLMResponse:
    return FakeLLMClient.tool_call(SUBMIT_TOOL, **fields)  # type: ignore[arg-type]


def script(case: SeededBug, fix: str) -> list[LLMResponse]:
    """A model that solves the case (or, with a wrong `fix`, doesn't)."""
    place = {"path": f"{case.module}.py", "lines": "1-9", "reason": "r", "confidence": 0.9}
    test = "tests/test_issue.py"
    replies = [
        submit(type="bug", severity="low", summary="s", is_actionable=True),
        *[submit(candidates=[place]) for _ in range(4)],
        submit(ranked_locations=[place], root_cause_hypothesis="h"),
        FakeLLMClient.tool_call("tests.write", path=test, content=case.hidden_test),
        submit(test_path=test, explanation="the reported case"),
        submit(matches_issue=True, reason="yes"),
    ]
    for _ in range(3):  # three fixers
        replies.append(FakeLLMClient.tool_call("fs.write", path=f"{case.module}.py", content=fix))
        replies.append(submit(rationale="fixed"))
    return replies


class Stubborn(FakeLLMClient):
    """Fixers that write the same `fix` in every conversation, however often they are asked.
    The rest of the run follows the script."""

    def __init__(self, case: SeededBug, fix: str) -> None:
        super().__init__(script(case, fix)[:-6])
        self.fix, self.path = fix, f"{case.module}.py"

    async def complete(self, messages: Sequence[Message], **kwargs: Any) -> LLMResponse:
        if not (messages[0].text or "").startswith("You fix one bug"):
            return await super().complete(messages, **kwargs)
        if messages[-1].role == "tool":
            return submit(rationale="fixed")
        return FakeLLMClient.tool_call("fs.write", path=self.path, content=self.fix)


@pytest.mark.parametrize("name", ["pagination", "shared-default"])
async def test_a_solved_case_is_resolved(tmp_path: Path, name: str) -> None:
    case = next(c for c in CASES if c.name == name)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    async def create(source: Path) -> HostSandbox:
        return HostSandbox(source, scratch)

    # Every explorer and every fixer gets the same answer, so their order doesn't matter.
    client = FakeLLMClient(script(case, case.fixed))

    [result] = await evaluate([case], create, Spawner(client), tmp_path / "runs", tmp_path / "w")

    assert result.resolved, result.reason
    assert result.stage == "VERIFIED"
    assert "resolved 1/1" in summary([result])
    assert list(scratch.iterdir()) == []  # every sandbox was closed


async def test_one_fixer_is_enough_for_a_fan_out_of_one(tmp_path: Path) -> None:
    case = CASES[0]
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    async def create(source: Path) -> HostSandbox:
        return HostSandbox(source, scratch)

    # Replies for a single fixer: a second one would run out of script.
    client = FakeLLMClient(script(case, case.fixed)[:-4])

    [result] = await evaluate(
        [case], create, Spawner(client), tmp_path / "runs", tmp_path / "w", hints=("minimal",)
    )

    assert result.resolved, result.reason


async def test_an_unsolved_case_is_not(tmp_path: Path) -> None:
    case = CASES[0]
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    async def create(source: Path) -> HostSandbox:
        return HostSandbox(source, scratch)

    client = Stubborn(case, case.buggy + "# no change in behaviour\n")

    [result] = await evaluate([case], create, Spawner(client), tmp_path / "runs", tmp_path / "w")

    assert (result.resolved, result.stage) == (False, "NO_VALID_FIX")
    for hint in ("minimal", "root-cause", "alternative"):
        assert f"{hint}: the reproduction test does not pass" in result.reason
    assert list(scratch.iterdir()) == []


async def test_cost_survives_a_failing_hidden_check(tmp_path: Path) -> None:
    case = CASES[0]
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    async def create(source: Path) -> HostSandbox:
        if source.name.endswith("-fixed"):
            raise SandboxError("docker went away")
        return HostSandbox(source, scratch)

    client = FakeLLMClient(script(case, case.fixed))

    [result] = await evaluate([case], create, Spawner(client), tmp_path / "runs", tmp_path / "w")

    assert (result.stage, result.resolved) == ("VERIFIED", False)
    assert "docker went away" in result.reason and result.seconds > 0


async def test_cost_survives_an_aborted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = CASES[0]
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    spawn = Spawner.spawn

    async def priced(self: Spawner, *args: Any, **kwargs: Any) -> Any:
        result = await spawn(self, *args, **kwargs)
        return result.model_copy(update={"cost_usd": 0.5})

    class NoSnapshots(HostSandbox):
        async def snapshot(self) -> HostSandbox:
            raise SandboxError("docker went away")

    async def create(source: Path) -> HostSandbox:
        return NoSnapshots(source, scratch)

    monkeypatch.setattr(Spawner, "spawn", priced)
    client = FakeLLMClient(script(case, case.fixed))

    [result] = await evaluate([case], create, Spawner(client), tmp_path / "runs", tmp_path / "w")

    # Triage, four explorers and the localizer ran before the sandbox failed.
    assert (result.stage, result.cost_usd) == ("ERROR", 3.0)
    assert "docker went away" in result.reason and result.seconds > 0


async def test_an_unpriced_model_is_not_reported_as_free(tmp_path: Path) -> None:
    case = CASES[0]
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    async def create(source: Path) -> HostSandbox:
        return HostSandbox(source, scratch)

    client = FakeLLMClient(script(case, case.fixed))  # its model has no price

    results = await evaluate([case], create, Spawner(client), tmp_path / "runs", tmp_path / "w")

    text = summary(results)
    assert "$0.0000" not in text and text.endswith("cost unknown")


async def test_every_case_gets_its_own_web_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A client holds one run's search budget: shared, later cases would get no results.
    seen: list[object] = []

    async def fake_fix_issue(*args: object, web: object = None, **kwargs: object) -> None:
        seen.append(web)
        raise SandboxError("stop here")

    async def create(source: Path) -> HostSandbox:
        return HostSandbox(source, tmp_path)

    monkeypatch.setattr("drydock.eval.run.fix_issue", fake_fix_issue)

    await evaluate(
        CASES[:2],
        create,
        Spawner(FakeLLMClient([])),
        tmp_path / "runs",
        tmp_path / "w",
        web=lambda: TavilyClient(SecretStr("k")),
    )

    assert len(seen) == 2 and seen[0] is not seen[1]
    assert all(isinstance(client, TavilyClient) for client in seen)
