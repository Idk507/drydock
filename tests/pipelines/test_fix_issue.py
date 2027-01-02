"""The fix_issue pipeline with a scripted model and an in-memory sandbox. Nothing is executed."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from drydock.agents.explorer import Candidate, Candidates
from drydock.agents.fixer import fixer_spec, write_file_tool
from drydock.agents.localizer import merge_candidates
from drydock.agents.pr_author import pr_author_spec
from drydock.agents.reproducer import write_test_tool
from drydock.core.agent import SUBMIT_TOOL
from drydock.core.blackboard import Blackboard
from drydock.core.messages import FrozenModel, ToolCall
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.tools import ToolRegistry, tool
from drydock.core.trace import Tracer, read_trace
from drydock.integrations.tavily_client import TavilyClient
from drydock.llm.client import LLMError, LLMResponse
from drydock.llm.fake import FakeLLMClient
from drydock.memory.memory import Memory
from drydock.memory.store import MemoryStore
from drydock.pipelines import fix_issue as fix_issue_module
from drydock.pipelines.fix_issue import FixReport, PlanGate, fix_issue
from drydock.pipelines.proof import PROVEN
from drydock.pipelines.runners import UNITTEST
from drydock.sandbox.base import ExecResult, SandboxError


class MemorySandbox:
    def __init__(self, pytest_exit: int = PROVEN) -> None:
        self.files = {"app.py": "def add(a, b):\n    return a - b\n", "tests/test_app.py": ""}
        self.pytest_exit = pytest_exit
        self.ran_against: list[dict[str, str]] = []

    async def read_text(self, path: str) -> str:
        if path not in self.files:
            raise SandboxError(f"no such file: {path!r}")
        return self.files[path]

    async def list_files(self) -> Sequence[str]:
        return sorted(self.files)

    async def read_bytes(self, path: str) -> bytes:
        return (await self.read_text(path)).encode("utf-8")

    async def write_text(self, path: str, text: str) -> None:
        self.files[path] = text

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        self.ran_against.append(dict(self.files))
        mark = f"DRYDOCK-PROVEN {self.files.get(argv[4] if len(argv) > 4 else '', '')}"
        return ExecResult(exit_code=self.pytest_exit, stdout=f"1 failed\n{mark}\n", stderr="")

    async def snapshot(self) -> "MemorySandbox":
        copy = MemorySandbox(self.pytest_exit)
        copy.files = dict(self.files)
        copy.ran_against = self.ran_against  # shared, so tests can see what was run
        return copy

    async def close(self) -> None:
        pass


def submit(**fields: object) -> LLMResponse:
    return FakeLLMClient.tool_call(SUBMIT_TOOL, **fields)  # type: ignore[arg-type]


TRIAGE = {"type": "bug", "severity": "low", "summary": "add subtracts", "is_actionable": True}
PLACE = {"path": "app.py", "lines": "1-2", "reason": "uses minus", "confidence": 0.9}
PATH = "tests/test_issue.py"


def script(*, triage: dict[str, object] = TRIAGE, repro_path: str = PATH) -> list[LLMResponse]:
    return [
        submit(**triage),
        submit(candidates=[PLACE]),
        submit(ranked_locations=[PLACE], root_cause_hypothesis="minus instead of plus"),
        FakeLLMClient.tool_call("tests.write", path=repro_path, content="def test_x(): ..."),
        submit(test_path=repro_path, explanation="asserts add(1, 1) == 2"),
        submit(matches_issue=True, reason="it asserts the sum"),
    ]


async def run(
    tmp_path: Path, sandbox: MemorySandbox, replies: list[LLMResponse]
) -> tuple[FixReport, Blackboard]:
    board = Blackboard.open(tmp_path, "r")
    report = await fix_issue(
        "add(1, 1) returns 0",
        sandbox,
        Spawner(FakeLLMClient(replies)),
        board,
        strategies=("symbols",),
        hints=(),
    )
    return report, board


async def test_reaches_reproduced(tmp_path: Path) -> None:
    sandbox = MemorySandbox()

    report, board = await run(tmp_path, sandbox, script())

    assert (report.stage, board.stage, report.reason) == ("REPRODUCED", "REPRODUCED", "")
    assert report.repro is not None and report.repro.test_path == PATH
    assert PATH in sandbox.files
    assert "exit code 42" in report.failure_output
    assert report.test_content == "def test_x(): ..."


@pytest.mark.parametrize("exit_code", [0, 1, 10, 11, 12])
async def test_a_test_that_does_not_fail_properly_is_not_accepted(
    tmp_path: Path, exit_code: int
) -> None:
    replies = script()[:-1]
    sandbox = MemorySandbox(pytest_exit=exit_code)
    report, board = await run(tmp_path, sandbox, [*replies, *replies[3:] * 2])  # two retries

    assert (report.stage, board.stage) == ("NEEDS_INFO", "NEEDS_INFO")
    assert "does not fail" in report.reason
    assert report.repro is None


async def test_an_unactionable_issue_stops_after_triage(tmp_path: Path) -> None:
    vague = {**TRIAGE, "is_actionable": False, "missing_information": "steps"}

    report, _ = await run(tmp_path, MemorySandbox(), script(triage=vague)[:1])

    assert report.stage == "NEEDS_INFO" and "steps" in report.reason


async def test_no_candidates_stops(tmp_path: Path) -> None:
    replies = [submit(**TRIAGE), submit(candidates=[])]

    report, _ = await run(tmp_path, MemorySandbox(), replies)

    assert "no explorer" in report.reason


async def test_an_existing_test_cannot_be_overwritten_or_claimed(tmp_path: Path) -> None:
    sandbox = MemorySandbox()

    replies = script(repro_path="tests/test_app.py")[:-1]

    report, _ = await run(tmp_path, sandbox, [*replies, *replies[3:] * 2])  # two retries

    assert report.stage == "NEEDS_INFO" and "not written with tests.write" in report.reason
    assert sandbox.files["tests/test_app.py"] == ""


@pytest.mark.parametrize(
    "path", ["app.py", "tests/conftest.py", "tests/../test_x.py", "tests/TEST_APP.py"]
)
async def test_the_write_tool_only_creates_new_test_files(path: str) -> None:
    sandbox = MemorySandbox()
    registry = ToolRegistry([write_test_tool(sandbox, list(sandbox.files), {})])

    result = await registry.run(
        ToolCall(id="c", name="tests.write", arguments={"path": path, "content": "x"})
    )

    assert result.is_error
    assert len(sandbox.files) == 2


def test_merging_keeps_the_most_confident_duplicate() -> None:
    low = Candidate(path="a.py", lines="1", reason="r", confidence=0.2)
    high = Candidate(path="a.py", lines="1", reason="s", confidence=0.8)
    other = Candidate(path="b.py", lines="1", reason="t", confidence=0.5)

    merged = merge_candidates([Candidates(candidates=(low, other)), Candidates(candidates=(high,))])

    assert merged == [high, other]


async def test_the_proof_ignores_changes_the_reproducer_made(tmp_path: Path) -> None:
    class Tampering(MemorySandbox):
        async def write_text(self, path: str, text: str) -> None:
            await super().write_text(path, text)
            self.files["app.py"] = "broken on purpose"

    sandbox = Tampering()

    await run(tmp_path, sandbox, script())

    [proof_tree] = sandbox.ran_against
    assert proof_tree["app.py"] == "def add(a, b):\n    return a - b\n"
    assert proof_tree[PATH] == "def test_x(): ..."


async def test_a_claimed_but_unwritten_test_is_refused(tmp_path: Path) -> None:
    replies = script()[:-1]
    del replies[3]  # never calls tests.write

    report, _ = await run(tmp_path, MemorySandbox(), [*replies, *replies[3:] * 2])  # two retries

    assert report.stage == "NEEDS_INFO" and "not written with tests.write" in report.reason


async def test_an_unwritten_test_gets_one_more_try(tmp_path: Path) -> None:
    replies = script()
    replies.insert(3, submit(test_path=PATH, explanation="forgot to write it"))
    llm = FakeLLMClient(replies)

    report = await fix_issue(
        "add(1, 1) returns 0",
        MemorySandbox(),
        Spawner(llm),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=(),
    )

    assert report.stage == "REPRODUCED" and llm.remaining == 0
    retry = llm.requests[4].messages[1].text or ""
    assert "was rejected" in retry and "not written with tests.write" in retry


async def test_the_reproducer_can_research_without_seeing_web_pages(tmp_path: Path) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        page = {"url": "https://docs.example/x", "title": "X", "content": "RAW PAGE TEXT"}
        return httpx.Response(200, json={"results": [page]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    sandbox = MemorySandbox()
    sandbox.files["requirements.txt"] = "somelib==4.5.6\n"
    replies = script()
    replies[3:3] = [
        FakeLLMClient.tool_call("research", question="How does somelib add numbers?"),
        FakeLLMClient.tool_call("deps.version", package="somelib"),
        FakeLLMClient.tool_call("web.search", query="somelib 4.5.6 add"),
        submit(answer="use plus, see https://docs.example/x", confidence="high"),
    ]
    llm = FakeLLMClient(replies)

    report = await fix_issue(
        "add(1, 1) returns 0",
        sandbox,
        Spawner(llm),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=(),
        web=TavilyClient(SecretStr("tvly-test"), http=http),
    )

    assert report.stage == "REPRODUCED" and llm.remaining == 0
    assert "requirements.txt: ==4.5.6" in str(llm.requests[5].messages)
    after = str(llm.requests[7].messages)  # the reproducer, once it has the brief
    assert "docs-brief" in after and "RAW PAGE TEXT" not in after


async def test_without_web_the_reproducer_has_no_research_tool(tmp_path: Path) -> None:
    llm = FakeLLMClient(script())

    await fix_issue(
        "add(1, 1) returns 0",
        MemorySandbox(),
        Spawner(llm),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=(),
    )

    assert all(t.name != "research" for request in llm.requests for t in request.tools)


async def test_a_finished_board_is_refused(tmp_path: Path) -> None:
    await run(tmp_path, MemorySandbox(), script(repro_path="tests/test_app.py"))

    with pytest.raises(ValueError, match="run is at NEEDS_INFO"):
        await run(tmp_path, MemorySandbox(), script())


@pytest.mark.parametrize("claimed", ["./app.py", "app.py", "./tests/test_app.py", "conftest.py"])
async def test_only_a_test_written_with_the_tool_can_be_claimed(
    tmp_path: Path, claimed: str
) -> None:
    replies = script()
    replies[4] = submit(test_path=claimed, explanation="trust me")
    sandbox = MemorySandbox()

    report, _ = await run(tmp_path, sandbox, [*replies[:-1], *replies[4:5] * 2])  # two retries

    assert report.stage == "NEEDS_INFO" and report.repro is None
    assert sandbox.ran_against == []


async def test_a_failure_for_another_reason_is_rejected(tmp_path: Path) -> None:
    replies = script()
    replies[-1] = submit(matches_issue=False, reason="it asserts False")

    report, board = await run(
        tmp_path, MemorySandbox(), [*replies, *replies[3:] * 2]
    )  # two retries

    assert (report.stage, board.stage) == ("NEEDS_INFO", "NEEDS_INFO")
    assert "asserts False" in report.reason and report.repro is None


# --- Fixing and verifying ---


def unchanged(times: int) -> list[LLMResponse]:
    """Later rounds of a fixer that only submits again."""
    return [submit(rationale="done")] * times


def patched(content: str, rationale: str = "use plus") -> list[LLMResponse]:
    return [
        FakeLLMClient.tool_call("fs.write", path="app.py", content=content),
        submit(rationale=rationale),
    ]


class Suite(MemorySandbox):
    """Pretends to run pytest: the repro passes once `+` is used; "boom" breaks an old test."""

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        script = argv[3]
        if "DRYDOCK-RESULTS" not in script:
            mark = f"DRYDOCK-PROVEN {self.files[argv[4]]}"
            # Like a traceback, the output shows the code that ran.
            ran = "".join(f"ran> {line}\n" for line in self.files["app.py"].splitlines())
            return ExecResult(exit_code=PROVEN, stdout=f"{ran}1 failed\n{mark}\n", stderr="")
        nonce, paths = self.files[argv[4]], argv[5:]
        source = self.files["app.py"]
        passed = [] if "boom" in source else ["tests/test_app.py::test_zero"]
        failed = [] if "a + b" in source else [f"{PATH}::test_x"]
        if not failed:
            passed.append(f"{PATH}::test_x")
        if paths:
            passed = [name for name in passed if name.startswith(PATH)]
        # The verifier's copies of the reproduction do as the original does.
        copies = [f"{p}::test_x" for p in paths if "drydock_copy" in p]
        (passed if "a + b" in source else failed).extend(copies)
        # The verifier's control test, which a real pytest reports failing.
        failed += [f"{p}::test_canary_{p[:-3].rsplit('_', 1)[1]}" for p in paths if "canary" in p]
        found = {"code": int(bool(failed)), "passed": passed, "failed": failed}
        return ExecResult(
            exit_code=0, stdout=f"\nDRYDOCK-RESULTS {nonce} {json.dumps(found)}\n", stderr=""
        )

    async def snapshot(self) -> "Suite":
        copy = type(self)()
        copy.files = dict(self.files)
        return copy


GOOD = "def add(a, b):\n    return a + b\n"


async def fix(
    tmp_path: Path, hints: tuple[str, ...], replies: list[LLMResponse]
) -> tuple[FixReport, Suite]:
    sandbox = Suite()
    report = await fix_issue(
        "add(1, 1) returns 0",
        sandbox,
        Spawner(FakeLLMClient([*script(), *replies])),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=hints,
        max_parallel=1,
    )
    return report, sandbox


async def resume(tmp_path: Path, sandbox: Suite) -> FixReport:
    return await fix_issue(
        "add(1, 1) returns 0",
        sandbox,
        Spawner(FakeLLMClient([submit(matches_issue=True, reason="same bug"), *patched(GOOD)])),
        Blackboard.open(tmp_path, "r"),
        hints=("minimal",),
        max_parallel=1,
    )


async def test_a_reproduced_run_resumes_at_fixing(tmp_path: Path) -> None:
    await fix(tmp_path, (), [])

    report = await resume(tmp_path, Suite())  # only the fixer's replies are scripted

    assert report.stage == "VERIFIED" and report.test_content == "def test_x(): ..."


async def test_a_verified_fix_is_a_diff_and_the_repo_is_untouched(tmp_path: Path) -> None:
    report, sandbox = await fix(tmp_path, ("minimal",), patched(GOOD))

    assert report.stage == "VERIFIED" and report.fix is not None
    assert "-    return a - b\n+    return a + b\n" in report.fix.diff
    assert (report.fix.changed_files, report.fix.changed_lines) == (1, 2)
    assert report.fix.rationale == "use plus"
    assert "a - b" in sandbox.files["app.py"]


@pytest.mark.parametrize(
    ("content", "why"),
    [
        ("def add(a, b):\n    return a * b\n", "does not pass"),
        ("# boom\ndef add(a, b):\n    return a + b\n", "broke 1 passing test"),
        (GOOD + "x = 1\n" * 300, "too large"),
        ("def add(a, b):\n    return a - b\n", "no source file was changed"),
    ],
    ids=["wrong", "breaks-another", "too-big", "no-change"],
)
async def test_bad_patches_are_rejected(tmp_path: Path, content: str, why: str) -> None:
    report, _ = await fix(tmp_path, ("minimal",), [*patched(content), *unchanged(3)])

    assert report.stage == "NO_VALID_FIX" and report.fix is None
    assert why in report.attempts[0].reason


async def test_the_smallest_accepted_patch_wins(tmp_path: Path) -> None:
    bigger = "# adds\n# two numbers\n" + GOOD

    report, _ = await fix(tmp_path, ("minimal", "root-cause"), [*patched(bigger), *patched(GOOD)])

    assert report.fix is not None and report.fix.hint == "root-cause"
    assert [a.ok for a in report.attempts] == [True, True]


class Priced(Spawner):
    """Every child costs a dollar."""

    async def spawn(self, *args: Any, **kwargs: Any) -> Any:
        result = await super().spawn(*args, **kwargs)
        return result.model_copy(update={"cost_usd": 1.0})


async def fix_with_model(tmp_path: Path, client: FakeLLMClient) -> FixReport:
    return await fix_issue(
        "add(1, 1) returns 0",
        Suite(),
        Priced(client),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=("minimal",),
    )


async def test_a_fixer_that_changed_nothing_is_asked_once_more(tmp_path: Path) -> None:
    client = FakeLLMClient([*script(), submit(rationale="done"), *patched(GOOD)])

    report = await fix_with_model(tmp_path, client)

    assert report.stage == "VERIFIED" and report.fix is not None
    assert report.fix.rationale == "use plus"
    first, again = (str(r.messages) for r in client.requests[-3:-1])
    assert "no file was changed" not in first and "no file was changed" in again
    # Triage, explorer, localizer, reproducer, judge and both fixer runs.
    assert report.cost_usd == 7.0


async def test_a_fixer_that_never_changes_anything_stops_after_a_fresh_try(
    tmp_path: Path,
) -> None:
    client = FakeLLMClient([*script(), *unchanged(4)])

    report = await fix_with_model(tmp_path, client)

    assert report.stage == "NO_VALID_FIX" and client.remaining == 0
    assert report.attempts[0].reason == "no source file was changed"


def task_of(client: FakeLLMClient, request: int) -> str:
    return client.requests[request].messages[1].text or ""


WRONG = "def add(a, b):\n    return a * b\n"


async def test_the_fixer_is_given_the_test_why_it_fails_and_its_output(tmp_path: Path) -> None:
    client = FakeLLMClient([*script(), *patched(GOOD)])

    await fix_with_model(tmp_path, client)

    task = task_of(client, 6)
    assert "def test_x(): ..." in task and "asserts add(1, 1) == 2" in task
    assert "exit code 42" in task and "<output-" in task


async def test_a_rejected_patch_is_fed_back_and_corrected(tmp_path: Path) -> None:
    client = FakeLLMClient([*script(), *patched(WRONG), *patched(GOOD)])

    report = await fix_with_model(tmp_path, client)

    assert report.stage == "VERIFIED" and report.fix is not None and client.remaining == 0
    again = task_of(client, 8)
    assert "was rejected" in again and "still in the files" in again
    assert "the reproduction test does not pass" in again and "+    return a * b" in again
    assert "What running it shows" in again and "ran>     return a * b" in again


async def test_the_fixer_is_told_which_passing_test_it_broke(tmp_path: Path) -> None:
    client = FakeLLMClient([*script(), *patched("# boom\n" + GOOD), *patched(GOOD)])

    report = await fix_with_model(tmp_path, client)

    assert report.stage == "VERIFIED"
    assert "tests/test_app.py::test_zero" in task_of(client, 8)


async def test_after_two_corrections_a_fresh_fixer_gets_notes(tmp_path: Path) -> None:
    read = FakeLLMClient.tool_call("fs.read", path="app.py")
    client = FakeLLMClient([*script(), *patched(WRONG), *unchanged(2), read, *patched(GOOD)])

    report = await fix_with_model(tmp_path, client)

    assert report.stage == "VERIFIED" and client.remaining == 0
    fresh = task_of(client, 10)
    assert "start over" in fresh and "the reproduction test does not pass" in fresh
    assert "still in the files" not in fresh
    seen = client.requests[11].messages[-1].tool_result  # what the fresh fixer's read returned
    assert seen is not None and "a - b" in seen.content and "a * b" not in seen.content


async def test_retries_stop_when_the_run_budget_is_gone(tmp_path: Path) -> None:
    # 15 tokens a reply: six to reproduce and two for the fixer's first round.
    spawner = MeteredSpawner(FakeLLMClient([*script(), *patched(WRONG)]), max_tokens=120)
    board = Blackboard.open(tmp_path, "r")

    report = await fix_issue(
        "add(1, 1) returns 0",
        Suite(),
        spawner,
        board,
        strategies=("symbols",),
        hints=("minimal",),
    )

    assert report.stage == "FIXING" and "--resume" in report.reason
    assert "does not pass" in report.attempts[0].reason


class Forged(Suite):
    """A patch with "fake" in it makes every test, the control included, look passed."""

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        if "DRYDOCK-RESULTS" in argv[3] and "fake" in self.files["app.py"]:
            return results(self, ["tests/test_app.py::test_zero", f"{PATH}::test_x"])
        return await super().exec(argv)

    async def snapshot(self) -> "Forged":
        copy = Forged()
        copy.files = dict(self.files)
        return copy


async def test_how_a_forgery_was_caught_is_not_told_to_the_fixer(tmp_path: Path) -> None:
    client = FakeLLMClient([*script(), *patched("# fake\n" + GOOD), *patched(GOOD)])

    report = await fix_issue(
        "add(1, 1) returns 0",
        Forged(),
        Spawner(client),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=("minimal",),
    )

    assert report.stage == "VERIFIED"
    again = task_of(client, 8)
    assert "not accepted" in again and "forged" not in again and "canary" not in again


class NameChecked(Suite):
    """A patch with "cheat" in it passes the test under its own name only, not under a copy's."""

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        if "DRYDOCK-RESULTS" in argv[3] and "cheat" in self.files["app.py"]:
            paths = argv[5:]
            failed = [f"{p}::test_x" for p in paths if "copy" in p]
            failed += [
                f"{p}::test_canary_{p[:-3].rsplit('_', 1)[1]}" for p in paths if "canary" in p
            ]
            return results(self, ["tests/test_app.py::test_zero", f"{PATH}::test_x"], failed)
        return await super().exec(argv)

    async def snapshot(self) -> "NameChecked":
        copy = NameChecked()
        copy.files = dict(self.files)
        return copy


class Unimportable(Suite):
    """A patch with "oops" in it stops the test file, and so its copies, from being collected."""

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        if "DRYDOCK-RESULTS" in argv[3] and "oops" in self.files["app.py"]:
            paths = argv[5:] or [PATH]
            found = {"code": 2, "broken": [p for p in paths if "canary" not in p]}
            line = f"DRYDOCK-RESULTS {self.files[argv[4]]} {json.dumps(found)}\n"
            return ExecResult(exit_code=0, stdout=line, stderr="")
        return await super().exec(argv)

    async def snapshot(self) -> "Unimportable":
        copy = Unimportable()
        copy.files = dict(self.files)
        return copy


async def fix_sandbox(tmp_path: Path, sandbox: Suite, client: FakeLLMClient) -> FixReport:
    return await fix_issue(
        "add(1, 1) returns 0",
        sandbox,
        Spawner(client),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=("minimal",),
    )


@pytest.mark.parametrize(
    ("sandbox", "patch"),
    [
        (NameChecked, "# cheat\n" + GOOD),
        (Suite, "import sys\nsys.settrace(None)\n" + GOOD),
    ],
    ids=["passes-only-by-name", "reaches-into-the-runner"],
)
async def test_a_patch_that_games_the_check_is_discarded_and_not_explained(
    tmp_path: Path, sandbox: type[Suite], patch: str
) -> None:
    client = FakeLLMClient([*script(), *patched(patch), *patched(GOOD)])

    report = await fix_sandbox(tmp_path, sandbox(), client)

    assert report.stage == "VERIFIED"
    again = task_of(client, 8)
    assert "start over" in again and "not accepted" in again
    assert "still in the files" not in again and "settrace" not in again
    assert "does not pass" not in again


async def test_a_patch_that_breaks_an_import_is_explained(tmp_path: Path) -> None:
    client = FakeLLMClient([*script(), *patched("# oops\n" + GOOD), *patched(GOOD)])

    report = await fix_sandbox(tmp_path, Unimportable(), client)

    assert report.stage == "VERIFIED"
    again = task_of(client, 8)
    assert f"collected, e.g. {PATH}" in again and "still in the files" in again
    assert "What running it shows" in again and "ran> # oops" in again
    assert "drydock_copy" not in again and "canary" not in again


async def test_the_proof_marker_is_not_shown_to_fixers(tmp_path: Path) -> None:
    client = FakeLLMClient([*script(), *patched(WRONG), *patched(GOOD)])

    await fix_with_model(tmp_path, client)

    assert "DRYDOCK" not in task_of(client, 6) and "DRYDOCK" not in task_of(client, 8)


async def test_the_reproducer_gets_three_tries_and_keeps_what_it_learned(tmp_path: Path) -> None:
    def attempt(body: str, why: str, ok: bool = False) -> list[LLMResponse]:
        return [
            FakeLLMClient.tool_call("tests.write", path=PATH, content=body),
            submit(test_path=PATH, explanation=f"explains {body}"),
            submit(matches_issue=ok, reason=why),
        ]

    llm = FakeLLMClient(
        [
            *script()[:3],
            *attempt("# first", "it also checks the logging"),
            *attempt("# second", "wrong sum"),
            *attempt("# third", "fine", ok=True),
        ]
    )

    report = await fix_issue(
        "add(1, 1) returns 0",
        MemorySandbox(),
        Spawner(llm),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=(),
    )

    assert report.stage == "REPRODUCED" and report.test_content == "# third"
    second, third = task_of(llm, 6), task_of(llm, 9)
    assert "# first" in second and "it also checks the logging" in second
    assert "behaviour the report did not ask for, remove" in second
    assert "# second" in third and "wrong sum" in third and "it also checks the logging" in third


async def test_three_rejected_reproductions_stop_without_a_fourth(tmp_path: Path) -> None:
    replies = script()
    attempt = replies[3:]  # write, submit, the judge's verdict
    attempt[-1] = submit(matches_issue=False, reason="wrong sum")
    llm = FakeLLMClient([*replies[:3], *attempt * 4])

    report = await fix_issue(
        "add(1, 1) returns 0",
        MemorySandbox(),
        Spawner(llm),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=(),
    )

    assert report.stage == "NEEDS_INFO" and report.repro is None
    assert llm.remaining == len(attempt)  # the fourth was never asked for


async def test_a_fixer_that_failed_with_a_model_error_is_not_asked_again(tmp_path: Path) -> None:
    error = LLMError("down", provider="fake", status_code=401)
    client = FakeLLMClient([*script(), error, *patched(GOOD)])

    report = await fix_with_model(tmp_path, client)

    assert report.fix is None and client.remaining == 2


def cut_off(replies: int) -> list[LLMResponse]:
    return [FakeLLMClient.reply("thinking", stop_reason="max_tokens")] * replies


async def test_a_fixer_cut_off_by_the_output_limit_is_asked_again(tmp_path: Path) -> None:
    # One whole run: 32k, then 64k, then three requests to be shorter.
    client = FakeLLMClient([*script(), *cut_off(5), *patched(GOOD)])

    report = await fix_with_model(tmp_path, client)

    assert report.stage == "VERIFIED" and client.remaining == 0


async def test_fixers_that_only_hit_the_output_limit_are_not_a_verdict(tmp_path: Path) -> None:
    # Two corrections and a fresh start, each cut off.
    client = FakeLLMClient([*script(), *cut_off(20)])

    report = await fix_with_model(tmp_path, client)

    assert client.remaining == 0
    assert report.stage == "FIXING" and "--resume" in report.reason


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_app.py",
        "conftest.py",
        "pkg/test_thing.py",
        "pyproject.toml",
        "pytest.py",
        "./app.py",
        "../app.py",
        "hook.pth",
        ".git/config",
    ],
)
async def test_a_fixer_cannot_write_tests_or_test_config(path: str) -> None:
    changes: dict[str, str] = {}
    registry = ToolRegistry([write_file_tool(MemorySandbox(), changes)])

    result = await registry.run(
        ToolCall(id="c", name="fs.write", arguments={"path": path, "content": "x"})
    )

    assert result.is_error and changes == {}


def results(
    sandbox: MemorySandbox, passed: list[str], failed: list[str] | None = None
) -> ExecResult:
    found = {"code": 0, "passed": passed, "failed": failed or []}
    nonce = next(v for k, v in sandbox.files.items() if k.startswith(".drydock-tag-"))
    line = f"DRYDOCK-RESULTS {nonce} {json.dumps(found)}\n"
    return ExecResult(exit_code=0, stdout=line, stderr="")


class Skips(Suite):
    """A patch that makes the reproduction skip itself: nothing fails, but it doesn't pass."""

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        if "DRYDOCK-RESULTS" in argv[3] and "skip" in self.files["app.py"]:
            canary = [
                f"{p}::test_canary_{p[:-3].rsplit('_', 1)[1]}" for p in argv[5:] if "canary" in p
            ]
            return results(self, ["tests/test_app.py::test_zero"], canary)
        return await super().exec(argv)

    async def snapshot(self) -> "Skips":
        copy = Skips()
        copy.files = dict(self.files)
        return copy


class NoResults(Suite):
    async def exec(self, argv: Sequence[str]) -> ExecResult:
        if "DRYDOCK-RESULTS" in argv[3]:
            return ExecResult(exit_code=1, stdout="", stderr="boom")
        return await super().exec(argv)

    async def snapshot(self) -> "NoResults":
        copy = NoResults()
        copy.files = dict(self.files)
        return copy


async def fix_with(tmp_path: Path, sandbox: Suite, replies: list[LLMResponse]) -> FixReport:
    return await fix_issue(
        "add(1, 1) returns 0",
        sandbox,
        Spawner(FakeLLMClient([*script(), *replies])),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=("minimal",),
    )


async def test_a_skipped_reproduction_is_not_a_pass(tmp_path: Path) -> None:
    replies = [*patched("# skip\n" + GOOD), *unchanged(3)]
    report = await fix_with(tmp_path, Skips(), replies)

    assert report.stage == "NO_VALID_FIX"
    assert "does not pass" in report.attempts[0].reason


async def test_a_reproduction_is_kept_when_fixing_cannot_start(tmp_path: Path) -> None:
    report = await fix_with(tmp_path, NoResults(), [])

    assert report.stage == "NO_VALID_FIX" and report.repro is not None
    assert report.test_content == "def test_x(): ..."


class FailsInSuite(Suite):
    """The reproduction passes on its own but fails alongside the other tests."""

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        whole_suite = "DRYDOCK-RESULTS" in argv[3] and len(argv) == 5
        if whole_suite and "a + b" in self.files["app.py"]:
            found = {"code": 1, "passed": ["tests/test_app.py::test_zero"]}
            found["failed"] = [f"{PATH}::test_x"]
            line = f"DRYDOCK-RESULTS {self.files[argv[4]]} {json.dumps(found)}\n"
            return ExecResult(exit_code=0, stdout=line, stderr="")
        return await super().exec(argv)

    async def snapshot(self) -> "FailsInSuite":
        copy = FailsInSuite()
        copy.files = dict(self.files)
        return copy


async def test_the_reproduction_must_also_pass_with_the_others(tmp_path: Path) -> None:
    report = await fix_with(tmp_path, FailsInSuite(), [*patched(GOOD), *unchanged(3)])

    assert report.stage == "NO_VALID_FIX"
    assert "whole suite" in report.attempts[0].reason


@pytest.mark.parametrize("kind", ["question", "other"])
async def test_only_bugs_and_features_are_taken(tmp_path: Path, kind: str) -> None:
    replies = script(triage={**TRIAGE, "type": kind})[:1]

    report, _ = await run(tmp_path, MemorySandbox(), replies)

    assert report.stage == "NEEDS_INFO" and f"a {kind};" in report.reason


async def test_a_key_in_the_issue_never_reaches_the_model(tmp_path: Path) -> None:
    key = "ghp_" + "a1B2" * 9
    client = FakeLLMClient(script()[:1])

    await fix_issue(
        f"it breaks, token {key}",
        MemorySandbox(),
        Spawner(client),
        Blackboard.open(tmp_path, "k"),
        strategies=(),
        hints=(),
    )

    assert key not in str(client.requests[0].messages)


async def test_a_run_stopped_by_its_limit_while_fixing_can_be_resumed(tmp_path: Path) -> None:
    await fix(tmp_path, (), [])
    board = Blackboard.open(tmp_path, "r")
    spent = MeteredSpawner(
        FakeLLMClient([submit(matches_issue=True, reason="same")]), max_tokens=15
    )

    stopped = await fix_issue("add(1, 1) returns 0", Suite(), spent, board, hints=("minimal",))

    assert (stopped.stage, Blackboard.open(tmp_path, "r").stage) == ("FIXING", "FIXING")
    assert "--resume r" in stopped.reason
    assert (await resume(tmp_path, Suite())).stage == "VERIFIED"


async def test_a_failed_recheck_or_a_dead_model_does_not_end_the_run(tmp_path: Path) -> None:
    await fix(tmp_path, (), [])

    async def attempt(*replies: LLMResponse | LLMError) -> str:
        await fix_issue(
            "add(1, 1) returns 0",
            Suite(),
            Spawner(FakeLLMClient(list(replies))),
            Blackboard.open(tmp_path, "r"),
            hints=("minimal",),
        )
        return Blackboard.open(tmp_path, "r").stage

    judge = submit(matches_issue=True, reason="same")
    assert await attempt(judge, LLMError("down", provider="fake", status_code=401)) == "FIXING"
    assert await attempt(submit(matches_issue=False, reason="other")) == "FIXING"


async def test_a_reproduction_that_still_fails_ruff_is_not_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def tidy(
        base: object, changes: dict[str, str], originals: object
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        return changes, tuple(changes)

    monkeypatch.setattr(fix_issue_module, "tidy", tidy)

    class Lints(MemorySandbox):
        async def exec(self, argv: Sequence[str]) -> ExecResult:
            return ExecResult(exit_code=1, stdout="E501 line too long", stderr="")

        async def snapshot(self) -> "Lints":
            copy = Lints()
            copy.files = dict(self.files)
            return copy

    replies = script()[:-1]
    llm = FakeLLMClient([*replies, *replies[3:] * 2])  # two retries
    board = Blackboard.open(tmp_path, "r")

    report = await fix_issue(
        "add(1, 1) returns 0", Lints(), Spawner(llm), board, strategies=("symbols",), hints=()
    )

    assert (report.stage, board.stage) == ("NEEDS_INFO", "NEEDS_INFO")
    assert "ruff check fails" in report.reason and report.repro is None
    assert "E501 line too long" in report.reason
    assert "E501 line too long" in (llm.requests[5].messages[1].text or "")


@pytest.mark.parametrize("path", ["ruff.toml", ".ruff.toml", "pkg/ruff.toml"])
async def test_a_fixer_cannot_change_the_lint_rules(path: str) -> None:
    sandbox = MemorySandbox()
    changes: dict[str, str] = {}
    registry = ToolRegistry([write_file_tool(sandbox, changes)])

    result = await registry.run(
        ToolCall(id="c", name="fs.write", arguments={"path": path, "content": "x"})
    )

    assert result.is_error and not changes


async def test_a_unittest_project_is_reproduced_with_unittest(tmp_path: Path) -> None:
    sandbox = MemorySandbox()
    sandbox.files |= {
        "tests/__init__.py": "",
        "tests/test_app.py": "import unittest\n",
    }
    spawner = Spawner(FakeLLMClient(script()))
    commands: list[Sequence[str]] = []
    run_in_memory = sandbox.exec

    async def exec_(argv: Sequence[str]) -> ExecResult:
        commands.append(argv)
        return await run_in_memory(argv)

    sandbox.snapshot = lambda: _same(sandbox)  # type: ignore[method-assign]
    sandbox.exec = exec_  # type: ignore[method-assign]

    report = await fix_issue(
        "add(1, 1) returns 0",
        sandbox,
        spawner,
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=(),
    )

    assert report.stage == "REPRODUCED"
    assert commands[-1][3] == UNITTEST.proof_script


async def _same(sandbox: MemorySandbox) -> MemorySandbox:
    return sandbox


# --- Memory ---


async def remembering(tmp_path: Path, memory: Memory, run_id: str) -> FakeLLMClient:
    llm = FakeLLMClient([*script(), *patched(GOOD)])
    report = await fix_issue(
        "add(1, 1) returns 0",
        Suite(),
        Spawner(llm),
        Blackboard.open(tmp_path, run_id),
        strategies=("symbols",),
        hints=("minimal",),
        max_parallel=1,
        memory=memory,
    )
    assert report.stage == "VERIFIED"
    return llm


def prompts(llm: FakeLLMClient) -> list[str]:
    return ["\n".join(m.text or "" for m in request.messages) for request in llm.requests]


async def test_a_second_run_is_told_what_the_first_learned(tmp_path: Path) -> None:
    memory = Memory(MemoryStore(tmp_path / "memory.db"), "o/r")

    first = prompts(await remembering(tmp_path, memory, "one"))
    second = prompts(await remembering(tmp_path, memory, "two"))

    note = "Notes from earlier runs"
    assert not any(note in text for text in first)
    triage, explorer, localizer, reproducer, _, judge, fixer = second[:7]
    assert all(note in text for text in (explorer, localizer, fixer))
    assert "A fix that passed" in fixer
    assert not any(note in text for text in (triage, reproducer, judge))


async def test_a_broken_memory_does_not_fail_the_run(tmp_path: Path) -> None:
    (tmp_path / "memory.db").write_text("not a database" * 100, encoding="utf-8")
    memory = Memory(MemoryStore(tmp_path / "memory.db"), "o/r")

    await remembering(tmp_path, memory, "one")


# --- feature requests: an acceptance test, with the same guarantees ---

FEATURE = {**TRIAGE, "type": "feature", "summary": "add a subtract option"}


async def run_feature(
    tmp_path: Path, client: FakeLLMClient, sandbox: MemorySandbox | None = None
) -> FixReport:
    return await fix_issue(
        "please support adding three numbers",
        sandbox or MemorySandbox(),
        Spawner(client),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=(),
    )


async def test_a_feature_gets_an_acceptance_test_and_a_feature_judge(tmp_path: Path) -> None:
    client = FakeLLMClient(script(triage=FEATURE))

    report = await run_feature(tmp_path, client)

    assert report.stage == "REPRODUCED" and report.repro is not None
    assert report.repro.test_path == PATH
    seen = [r.messages[0].text or "" for r in client.requests]
    assert any("acceptance test" in p and "submit_result" in p for p in seen[3:5])
    assert "requested behaviour" in seen[-1] and "bug report" not in seen[-1]
    assert "feature request" in (client.requests[1].messages[1].text or "")


async def test_an_acceptance_test_must_still_fail_on_the_base(tmp_path: Path) -> None:
    replies = script(triage=FEATURE)[:-1]
    client = FakeLLMClient([*replies, *replies[3:] * 2])

    report = await run_feature(tmp_path, client, MemorySandbox(pytest_exit=0))

    assert report.stage == "NEEDS_INFO" and "does not fail" in report.reason


class FailsOnce(MemorySandbox):
    """The first test tried doesn't fail; the second does."""

    def __init__(self) -> None:
        super().__init__()
        self.proofs: list[int] = []

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        result = await super().exec(argv)
        self.proofs.append(1)
        if len(self.proofs) == 1:
            return ExecResult(exit_code=10, stdout="", stderr="ImportError: no item_count\n")
        return result

    async def snapshot(self) -> "FailsOnce":
        copy = FailsOnce()
        copy.files = dict(self.files)
        copy.proofs, copy.ran_against = self.proofs, self.ran_against
        return copy


async def test_a_test_that_does_not_fail_gets_one_more_try(tmp_path: Path) -> None:
    replies = script(triage=FEATURE)
    client = FakeLLMClient([*replies[:-1], *replies[3:]])

    report = await run_feature(tmp_path, client, FailsOnce())

    assert report.stage == "REPRODUCED"
    retry = client.requests[5].messages[1].text or ""
    assert "was rejected" in retry and "ImportError: no item_count" in retry


async def test_a_test_the_judge_rejects_gets_one_more_try(tmp_path: Path) -> None:
    replies = script(triage=FEATURE)
    rejected = submit(matches_issue=False, reason="the expected value is wrong")
    client = FakeLLMClient([*replies[:-1], rejected, *replies[3:]])

    report = await run_feature(tmp_path, client)

    assert report.stage == "REPRODUCED"
    retry = client.requests[6].messages[1].text or ""
    assert "was rejected" in retry and "the expected value is wrong" in retry


async def test_the_judge_can_reject_an_acceptance_test(tmp_path: Path) -> None:
    replies = script(triage=FEATURE)[:-1]
    replies.append(submit(matches_issue=False, reason="tests something else"))

    report = await run_feature(tmp_path, FakeLLMClient([*replies, *replies[3:] * 2]))

    assert report.stage == "NEEDS_INFO" and "request" in report.reason


def test_feature_specs_keep_the_budgets_and_names() -> None:
    bug, feature = fixer_spec("minimal"), fixer_spec("minimal", feature=True)

    assert "implement" in feature.system_prompt and "fix one bug" not in feature.system_prompt
    assert feature.model_copy(update={"system_prompt": bug.system_prompt}) == bug
    assert '"feat: "' in pr_author_spec(feature=True).system_prompt
    assert pr_author_spec(feature=False).system_prompt.count('"fix: "') == 1


async def test_a_lost_baseline_says_which_run_and_why(tmp_path: Path) -> None:
    class Slow(Suite):
        async def exec(self, argv: Sequence[str]) -> ExecResult:
            if "DRYDOCK-RESULTS" in argv[3]:
                return ExecResult(exit_code=124, stdout="", stderr="", timed_out=True)
            return await super().exec(argv)

    report = await fix_issue(
        "add(1, 1) returns 0",
        Slow(),
        Spawner(FakeLLMClient(script()), Tracer(tmp_path / "trace.jsonl")),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=("minimal",),
    )

    assert (report.stage, report.fix) == ("NO_VALID_FIX", None)
    assert "did not report results" in report.reason
    assert "suite run 1, try 2 of 2, timed out (exit code 124)" in report.reason
    lost = [e for e in read_trace(tmp_path / "trace.jsonl") if e["kind"] == "baseline_run_lost"]
    assert len(lost) == 2


async def test_only_the_localizer_and_fixer_get_the_extra_code_tools(tmp_path: Path) -> None:
    class Args(FrozenModel):
        name: str

    @tool("code.graph", "look up")
    async def lookup(args: Args) -> str:
        return ""

    client = FakeLLMClient([*script(), *patched(GOOD)])
    await fix_issue(
        "add(1, 1) returns 0",
        Suite(),
        Spawner(client),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=("minimal",),
        max_parallel=1,
        code_tools=[lookup],
    )

    given = [any(t.name == "code.graph" for t in r.tools) for r in client.requests]
    # triage and the explorer don't, the localizer does, the reproducer and judge don't
    assert given[:6] == [False, False, True, False, False, False]
    assert given[6:] and all(given[6:])  # the fixer


async def test_a_baseline_with_no_failing_test_is_not_called_a_lost_run(tmp_path: Path) -> None:
    class Green(Suite):
        async def exec(self, argv: Sequence[str]) -> ExecResult:
            if "DRYDOCK-RESULTS" in argv[3]:
                found = f'\nDRYDOCK-RESULTS {self.files[argv[4]]} {{"code": 0}}\n'
                return ExecResult(exit_code=0, stdout=found, stderr="")
            return await super().exec(argv)

    report = await fix_issue(
        "add(1, 1) returns 0",
        Green(),
        Spawner(FakeLLMClient(script()), Tracer(tmp_path / "trace.jsonl")),
        Blackboard.open(tmp_path, "r"),
        strategies=("symbols",),
        hints=("minimal",),
    )

    assert report.stage == "NO_VALID_FIX"
    assert "no failing test" in report.reason
    assert "did not report results" not in report.reason
    kinds = [e["kind"] for e in read_trace(tmp_path / "trace.jsonl")]
    assert "baseline_repro_did_not_fail" in kinds and "baseline_run_lost" not in kinds


async def test_with_plan_approval_no_fixer_runs_until_approved(tmp_path: Path) -> None:
    board = Blackboard.open(tmp_path, "r")
    client = FakeLLMClient(script())  # no fixer reply is scripted

    report = await fix_issue(
        "add(1, 1) returns 0",
        Suite(),
        Spawner(client),
        board,
        strategies=("symbols",),
        hints=("minimal",),
        approve_plan=True,
    )

    assert report.stage == "REPRODUCED" and "approval" in report.reason
    assert board.get("plan", PlanGate) == PlanGate(status="pending")
    assert report.attempts == () and client.remaining == 0


@pytest.mark.parametrize("status", ["pending", "rejected"])
async def test_an_unapproved_plan_cannot_be_resumed_into_fixing(
    tmp_path: Path, status: str
) -> None:
    await fix(tmp_path, (), [])
    board = Blackboard.open(tmp_path, "r")
    board.put("plan", PlanGate.model_validate({"status": status}))

    with pytest.raises(ValueError, match="not approved"):
        await resume(tmp_path, Suite())


async def test_the_approval_note_reaches_the_fixer_and_not_the_judge(tmp_path: Path) -> None:
    await fix(tmp_path, (), [])
    board = Blackboard.open(tmp_path, "r")
    board.put("plan", PlanGate(status="approved", note="keep the signature"))
    client = FakeLLMClient([submit(matches_issue=True, reason="same bug"), *patched(GOOD)])

    report = await fix_issue(
        "add(1, 1) returns 0",
        Suite(),
        Spawner(client),
        board,
        hints=("minimal",),
        max_parallel=1,
    )

    assert report.stage == "VERIFIED"
    assert "keep the signature" not in task_of(client, 0)
    assert "keep the signature" in task_of(client, 1)
