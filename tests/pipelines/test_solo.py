"""Solo mode with real pytest and a scripted model: one conversation, the same gates.

`HostSandbox` runs code on this machine with no isolation. It is for tests only, and it only
runs the toy code written here.
"""

from pathlib import Path

from tests.eval.test_swebench_lite import BUG, FIX, OLD_TEST, REPRO, HostSandbox

from drydock.core.agent import SUBMIT_TOOL
from drydock.core.blackboard import Blackboard
from drydock.core.messages import Usage
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.llm.client import LLMResponse
from drydock.llm.fake import FakeLLMClient, FakeRequest
from drydock.pipelines.fix_issue import FixReport
from drydock.pipelines.solo import solve_issue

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
    tmp_path: Path, script: list[LLMResponse], spawner: Spawner | None = None
) -> tuple[FixReport, FakeLLMClient, Blackboard]:
    repo, scratch = tmp_path / "repo", tmp_path / "scratch"
    (repo / "tests").mkdir(parents=True)
    scratch.mkdir()
    (repo / "calc.py").write_bytes(BUG.encode())
    (repo / "tests" / "test_calc.py").write_bytes(OLD_TEST.encode())
    client = FakeLLMClient(script)
    board = Blackboard.open(tmp_path / "runs", "run-1")
    sandbox = HostSandbox(repo, scratch)
    try:
        report = await solve_issue(
            "double(3) returns 5", sandbox, spawner or MeteredSpawner(client), board
        )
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


async def test_the_test_must_fail_on_a_clean_copy_and_rejections_come_back(
    tmp_path: Path,
) -> None:
    passing = call("tests.write", path=PATH, content=PASSING)
    script = [
        TRIAGE,
        EDIT,  # a fix in the workspace first: the proof runs on the unchanged code anyway
        passing,
        SUBMIT_TEST,
        SUBMIT_TEST,  # the same test again is not proven or judged again
        WRITE,
        SUBMIT_TEST,
        submit(matches_issue=False, reason="JUDGE SAYS NO"),
        call("tests.write", path=PATH, content=REPRO + "# again\n"),
        SUBMIT_TEST,
        JUDGED,
        SUBMIT_PATCH,
        DONE,
    ]

    report, client, _ = await run(tmp_path, script)

    assert report.stage == "VERIFIED", report.reason
    said = results(client)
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
    assert "reaches into the test runner" in said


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
