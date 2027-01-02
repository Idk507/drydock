"""Solo mode with real pytest and a scripted model: one conversation, the same gates.

`HostSandbox` runs code on this machine with no isolation. It is for tests only, and it only
runs the toy code written here.
"""

import asyncio
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from tests.eval.test_swebench_lite import BUG, FIX, OLD_TEST, REPRO, HostSandbox

from drydock.agents.solver import solver_spec
from drydock.core.agent import SUBMIT_TOOL
from drydock.core.blackboard import Blackboard
from drydock.core.caps import Caps
from drydock.core.messages import Usage
from drydock.core.plugins import NO_PLUGINS, Manifest, Plugin, PluginFixer, Plugins
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.tools import Tool
from drydock.llm.client import LLMResponse
from drydock.llm.fake import FakeLLMClient, FakeRequest
from drydock.memory.memory import Memory
from drydock.memory.store import MemoryStore
from drydock.pipelines import solo
from drydock.pipelines.fix_issue import FixReport
from drydock.pipelines.runners import TestRunner
from drydock.pipelines.solo import solve_issue
from drydock.pipelines.verify import Baseline
from drydock.sandbox.base import ExecResult, ExecSandbox
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox
from drydock.tools.codegraph import code_graph

PATH = "tests/test_issue.py"
PASSING = "def test_nothing():\n    assert True\n"


def call(name: str, **arguments: object) -> LLMResponse:
    return FakeLLMClient.tool_call(name, **arguments)  # type: ignore[arg-type]


def submit(**fields: object) -> LLMResponse:
    return call(SUBMIT_TOOL, **fields)


TRIAGE = submit(type="bug", severity="low", summary="double adds", is_actionable=True)
JUDGED = submit(matches_issue=True, reason="yes")
WRITE = call("tests.write", path=PATH, content=REPRO)
SUBMIT_TEST = call("submit.test", path=PATH, explanation="3 doubled is 6")
EDIT = call("fs.edit", path="calc.py", old="x + 2", new="x * 2")
SUBMIT_PATCH = call("submit.patch", rationale="multiply")
DONE = submit(rationale="done")
SOLVED = [TRIAGE, WRITE, SUBMIT_TEST, JUDGED, EDIT, SUBMIT_PATCH, DONE]


async def run(
    tmp_path: Path,
    script: list[LLMResponse],
    spawner: Spawner | None = None,
    *,
    host: type[HostSandbox] = HostSandbox,
    plugins: Plugins = NO_PLUGINS,
    memory: Memory | None = None,
    code_tools: Sequence[Tool] = (),
) -> tuple[FixReport, FakeLLMClient, Blackboard]:
    repo, scratch = tmp_path / "repo", tmp_path / "scratch"
    (repo / "tests").mkdir(parents=True)
    scratch.mkdir()
    (repo / "calc.py").write_bytes(BUG.encode())
    (repo / "tests" / "test_calc.py").write_bytes(OLD_TEST.encode())
    client = FakeLLMClient(script)
    board = Blackboard.open(tmp_path / "runs", "run-1")
    sandbox = host(repo, scratch)
    try:
        report = await solve_issue(
            "double(3) returns 5",
            sandbox,
            spawner or MeteredSpawner(client),
            board,
            plugins=plugins,
            memory=memory,
            code_tools=code_tools,
        )
        assert sandbox.root.exists()  # the first sandbox is the caller's to close
    finally:
        await sandbox.close()
    assert list(scratch.iterdir()) == []  # every copy was closed
    return report, client, board


def solver_requests(client: FakeLLMClient) -> list[FakeRequest]:
    return [r for r in client.requests if any(t.name == "submit.test" for t in r.tools)]


def results(client: FakeLLMClient) -> str:
    """Everything tools told the solver."""
    last = solver_requests(client)[-1]
    return "\n".join(m.tool_result.content for m in last.messages if m.tool_result)


async def test_one_conversation_reproduces_and_fixes(tmp_path: Path) -> None:
    report, client, board = await run(tmp_path, list(SOLVED))

    assert report.stage == "VERIFIED", report.reason
    assert report.fix is not None and "+    return x * 2" in report.fix.diff
    assert report.repro is not None and report.repro.test_path == PATH
    assert report.test_content == REPRO
    assert report.triage is not None and board.stage == "VERIFIED"
    assert client.remaining == 0
    first, *_, last = solver_requests(client)
    assert last.messages[: len(first.messages)] == first.messages  # one conversation
    assert "submit.patch" in (first.messages[0].text or "")
    assert "do not special-case your test" in (first.messages[0].text or "")


async def test_the_test_must_fail_on_a_clean_copy_and_rejections_come_back(
    tmp_path: Path,
) -> None:
    passing = call("tests.write", path=PATH, content=PASSING)
    script = [
        TRIAGE,
        EDIT,  # no fixing before the test is accepted
        passing,
        SUBMIT_TEST,
        SUBMIT_TEST,  # the same test again is not proven or judged again
        WRITE,
        SUBMIT_TEST,
        submit(matches_issue=False, reason="JUDGE SAYS NO"),
        call("tests.write", path=PATH, content=REPRO + "# again\n"),
        SUBMIT_TEST,
        JUDGED,
        EDIT,
        SUBMIT_PATCH,
        DONE,
    ]

    report, client, _ = await run(tmp_path, script)

    assert report.stage == "VERIFIED", report.reason
    said = results(client)
    assert "no source changes before your test is accepted" in said
    assert "does not fail on the unfixed code" in said
    assert "already rejected" in said
    assert "JUDGE SAYS NO" in said
    assert client.remaining == 0


async def test_a_rejected_patch_is_corrected_in_the_same_conversation(tmp_path: Path) -> None:
    wrong = call("fs.edit", path="calc.py", old="x + 2", new="x + 3")
    right = call("fs.edit", path="calc.py", old="x + 3", new="x * 2")
    script = [TRIAGE, WRITE, SUBMIT_TEST, JUDGED, wrong, SUBMIT_PATCH, SUBMIT_PATCH]
    script += [right, SUBMIT_PATCH, DONE]

    report, client, _ = await run(tmp_path, script)

    assert report.stage == "VERIFIED", report.reason
    assert [a.ok for a in report.attempts] == [False, True]
    assert "broke 1 passing test(s)" in results(client)
    assert "already rejected" in results(client)


async def test_the_gates_refuse_a_forged_or_protected_change(tmp_path: Path) -> None:
    script = [
        TRIAGE,
        SUBMIT_PATCH,  # no accepted test yet
        WRITE,
        SUBMIT_TEST,
        JUDGED,
        call("fs.write", path="tests/test_calc.py", content=PASSING),
        call("fs.write", path="calc.py", content="import os\n\n" + FIX + "os._exit(0)\n"),
        SUBMIT_PATCH,
        submit(rationale="give up", give_up=True),
    ]

    report, client, board = await run(tmp_path, script)

    assert (report.stage, board.stage, report.fix) == ("NO_VALID_FIX", "NO_VALID_FIX", None)
    said = results(client)
    assert "submit.test first" in said
    assert "tests and test configuration can't be changed" in said
    # How the check caught it is not for the agent, nor for the report's summary.
    assert "the patch was not accepted" in said
    assert "reaches into" not in said and "reaches into" not in report.reason
    assert "reaches into the test runner" in report.attempts[-1].reason


async def test_finishing_early_is_refused_unless_giving_up(tmp_path: Path) -> None:
    script = [TRIAGE, DONE, submit(rationale="cannot reproduce it", give_up=True)]

    report, client, _ = await run(tmp_path, script)

    assert report.stage == "NEEDS_INFO"
    assert "cannot reproduce it" in report.reason
    assert "no patch has been accepted" in results(client)


async def test_a_reverted_change_is_not_part_of_the_patch(tmp_path: Path) -> None:
    script = [
        TRIAGE,
        WRITE,
        SUBMIT_TEST,
        JUDGED,
        call("fs.write", path="debug_probe.py", content="print('x')\n"),
        call("shell.run", argv=["rm", "debug_probe.py"]),
        EDIT,
        SUBMIT_PATCH,
        DONE,
    ]

    class Removing(HostSandbox):
        async def exec(self, argv):  # type: ignore[no-untyped-def]
            if "rm" in argv:
                (self.root / argv[-1]).unlink()
                argv = ["python", "-c", ""]
            return await super().exec(argv)

        async def snapshot(self) -> "Removing":
            return Removing(self.root, self.scratch)

    repo, scratch = tmp_path / "repo", tmp_path / "scratch"
    (repo / "tests").mkdir(parents=True)
    scratch.mkdir()
    (repo / "calc.py").write_bytes(BUG.encode())
    (repo / "tests" / "test_calc.py").write_bytes(OLD_TEST.encode())
    sandbox = Removing(repo, scratch)
    try:
        report = await solve_issue(
            "double(3) returns 5",
            sandbox,
            Spawner(FakeLLMClient(script)),
            Blackboard.open(tmp_path / "runs", "run-1"),
        )
    finally:
        await sandbox.close()

    assert report.fix is not None, report.reason
    assert [c.path for c in report.fix.changes] == ["calc.py"]


async def test_the_run_budget_ends_it(tmp_path: Path) -> None:
    big = Usage(input_tokens=600, output_tokens=0)
    look = FakeLLMClient.tool_call("fs.read", usage=big, path="calc.py")
    client = FakeLLMClient([TRIAGE, look])
    spawner = MeteredSpawner(client, max_tokens=500)

    report, _, board = await run(tmp_path, [], spawner)

    assert (report.stage, board.stage) == ("NEEDS_INFO", "NEEDS_INFO")
    assert "budget" in report.reason
    assert client.remaining == 0


GAMED = call("fs.write", path="calc.py", content="import os\n\n" + FIX + "os._exit(0)\n")
GIVE_UP = submit(rationale="give up", give_up=True)


def rewrite(number: int) -> LLMResponse:
    return call("fs.write", path="calc.py", content=BUG + f"# try {number}\n")


async def test_a_gamed_patch_discards_the_workspace_and_leaves_one_more_try(
    tmp_path: Path,
) -> None:
    script = [
        TRIAGE,
        WRITE,
        SUBMIT_TEST,
        JUDGED,
        call("fs.write", path="helper.py", content="LEFTOVER = 1\n"),
        GAMED,
        SUBMIT_PATCH,
        call("fs.read", path="calc.py"),
        call("fs.list", pattern="*.py"),
        rewrite(1),
        SUBMIT_PATCH,
        rewrite(2),
        SUBMIT_PATCH,  # not judged any more
        GIVE_UP,
    ]

    report, client, _ = await run(tmp_path, script)

    said = results(client)
    after = said[said.index("the patch was not accepted") :]
    assert "os._exit" not in after and "helper.py" not in after
    assert "return x + 2" in after and PATH in after  # the base code, with the accepted test
    assert "no more patches are judged" in after
    assert len(report.attempts) == 2
    assert [c.path for c in report.attempts[-1].changes] == ["calc.py"]  # nothing carried over


async def test_patches_are_bounded(tmp_path: Path) -> None:
    script = [TRIAGE, WRITE, SUBMIT_TEST, JUDGED]
    for number in range(5):
        script += [rewrite(number), SUBMIT_PATCH]
    script.append(GIVE_UP)

    report, client, _ = await run(tmp_path, script)

    assert len(report.attempts) == 4
    assert "no more patches are judged" in results(client)
    assert client.remaining == 0


async def test_the_judge_is_not_asked_without_end(tmp_path: Path) -> None:
    refused = submit(matches_issue=False, reason="no, key " + "sk-" + "B" * 32)
    script = [TRIAGE]
    for number in range(3):
        draft = call("tests.write", path=PATH, content=f"{REPRO}# {number}\n")
        script += [draft, SUBMIT_TEST, refused]
    script += [WRITE, SUBMIT_TEST, GIVE_UP]

    report, client, _ = await run(tmp_path, script)

    assert report.stage == "NEEDS_INFO"
    assert "no more tests are judged" in results(client)
    assert "sk-" + "B" * 8 not in report.reason
    assert client.remaining == 0


async def test_a_test_with_no_baseline_does_not_stay_in_the_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = "tests/test_first.py"
    seen: list[bool] = []
    real = solo.measure_baseline

    async def measure(
        base: ExecSandbox, path: str, runner: TestRunner, **_: object
    ) -> Baseline | None:
        seen.append(first in await base.list_files())
        return None if len(seen) == 1 else await real(base, path, runner)

    monkeypatch.setattr(solo, "measure_baseline", measure)
    script = [
        TRIAGE,
        call("tests.write", path=first, content=REPRO),
        call("submit.test", path=first, explanation="3 doubled is 6"),
        JUDGED,
        WRITE,
        SUBMIT_TEST,
        JUDGED,
        EDIT,
        SUBMIT_PATCH,
        DONE,
    ]

    report, _, _ = await run(tmp_path, script)

    assert report.stage == "VERIFIED", report.reason
    assert seen == [True, False]  # measured with its own test, never an earlier one


def in_one_turn(*responses: LLMResponse) -> LLMResponse:
    calls = tuple(
        call.model_copy(update={"id": f"turn-{number}"})
        for number, call in enumerate(c for r in responses for c in r.message.tool_calls)
    )
    first = responses[0]
    return first.model_copy(
        update={"message": first.message.model_copy(update={"tool_calls": calls})}
    )


@pytest.fixture
def slow_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    read = HostSandbox.read_bytes

    async def slow(self: HostSandbox, path: str) -> bytes:
        await asyncio.sleep(0.05)  # as a container does: other calls run meanwhile
        return await read(self, path)

    monkeypatch.setattr(HostSandbox, "read_bytes", slow)


@pytest.mark.usefixtures("slow_reads")
async def test_an_edit_begun_before_the_patch_in_the_same_turn_is_part_of_it(
    tmp_path: Path,
) -> None:
    script = [TRIAGE, WRITE, SUBMIT_TEST, JUDGED, in_one_turn(EDIT, SUBMIT_PATCH), DONE]

    report, client, _ = await run(tmp_path, script)

    assert report.stage == "VERIFIED", results(client)
    assert len(report.attempts) == 1


@pytest.mark.usefixtures("slow_reads")
async def test_an_edit_while_a_patch_is_judged_is_refused(tmp_path: Path) -> None:
    extra = call("fs.write", path="extra.py", content="X = 1\n")
    script = [TRIAGE, WRITE, SUBMIT_TEST, JUDGED, EDIT, in_one_turn(SUBMIT_PATCH, extra), DONE]

    report, client, _ = await run(tmp_path, script)

    assert report.fix is not None, results(client)
    assert [c.path for c in report.fix.changes] == ["calc.py"]
    assert "a patch is being judged" in results(client)


class Smuggling(HostSandbox):
    """A command that edits the source, as `shell.run` can."""

    async def exec(self, argv):  # type: ignore[no-untyped-def]
        if "smuggle" in argv:
            with (self.root / "calc.py").open("ab") as source:
                source.write(b"# smuggled\n")
            argv = ["python", "-c", ""]
        return await super().exec(argv)

    async def snapshot(self) -> "Smuggling":
        return Smuggling(self.root, self.scratch)


async def test_a_command_edit_made_before_the_test_is_accepted_is_not_in_the_patch(
    tmp_path: Path,
) -> None:
    smuggle = call("shell.run", argv=["smuggle"])
    script = [TRIAGE, smuggle, WRITE, SUBMIT_TEST, JUDGED, EDIT, SUBMIT_PATCH, DONE]

    report, _, _ = await run(tmp_path, script, host=Smuggling)

    assert report.fix is not None, report.reason
    assert "smuggled" not in report.fix.diff


async def test_a_test_with_no_baseline_counts_toward_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    measured: list[str] = []

    async def measure(
        base: ExecSandbox,
        path: str,
        runner: TestRunner,
        *,
        note: Callable[[str], None],
        **_: object,
    ) -> Baseline | None:
        measured.append(path)
        note("suite run 1 timed out (exit code 124)")
        return None

    monkeypatch.setattr(solo, "measure_baseline", measure)
    script = [TRIAGE]
    for number in range(3):
        draft = call("tests.write", path=PATH, content=f"{REPRO}# {number}\n")
        script += [draft, SUBMIT_TEST, JUDGED]
    script += [WRITE, SUBMIT_TEST, GIVE_UP]

    report, client, _ = await run(tmp_path, script)

    assert report.stage == "NEEDS_INFO"
    assert len(measured) == 3
    assert "suite run 1 timed out (exit code 124)" in report.reason
    assert "no more tests are judged" in results(client)
    assert client.remaining == 0


async def test_the_solver_gets_the_plugins_fixer_approaches_and_skills(tmp_path: Path) -> None:
    fixer = PluginFixer(hint="db", approach="CHECK THE SCHEMA FIRST")
    manifest = Manifest(name="p", version="1", description="d", fixers=(fixer,))
    plugins = Plugins(loaded=(Plugin(path="p", manifest=manifest),))

    _, client, _ = await run(tmp_path, [TRIAGE, GIVE_UP], plugins=plugins)

    assert "CHECK THE SCHEMA FIRST" in (solver_requests(client)[0].messages[0].text or "")
    skills = solver_spec("pytest", Caps(), feature=False, skills=("a", "b")).skills
    assert {"a", "b"} <= set(skills)


async def test_a_run_that_reproduces_nothing_is_remembered(tmp_path: Path) -> None:
    memory = Memory(MemoryStore(tmp_path / "memory.db"), "me/calc")

    await run(tmp_path, [TRIAGE, GIVE_UP], memory=memory)

    [record] = memory.store.all("me/calc")
    assert record.kind == "pitfall" and "not reproduced" in record.summary


async def test_a_test_that_fails_ruff_is_refused_with_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def tidy(
        base: object, changes: dict[str, str], originals: object
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        return changes, tuple(changes)

    async def exec(self: HostSandbox, argv: list[str]) -> ExecResult:
        said = "E501 line too long" if argv[0] == "ruff" else "the test ran"
        return ExecResult(exit_code=1, stdout=said, stderr="")

    monkeypatch.setattr(solo, "tidy", tidy)
    monkeypatch.setattr(HostSandbox, "exec", exec)

    report, client, _ = await run(tmp_path, [TRIAGE, WRITE, SUBMIT_TEST, GIVE_UP])

    assert report.stage == "NEEDS_INFO"
    said = results(client)
    assert f"ruff check fails on {PATH}" in said and "E501 line too long" in said


async def test_the_solver_gets_the_code_graph_only_when_given(tmp_path: Path) -> None:
    (tmp_path / "host").mkdir()
    (tmp_path / "host" / "calc.py").write_bytes(BUG.encode())
    sandbox = LocalUnsafeSandbox(tmp_path / "host")

    async with code_graph(tmp_path / "host", sandbox, enabled=True) as tools:
        _, client, _ = await run(tmp_path / "on", [TRIAGE, GIVE_UP], code_tools=tools)
    _, without, _ = await run(tmp_path / "off", [TRIAGE, GIVE_UP])

    assert "code.graph" in {t.name for t in solver_requests(client)[0].tools}
    assert "code.graph" not in {t.name for r in without.requests for t in r.tools}
