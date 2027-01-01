"""The runner on a toy repository: real git and pytest, a scripted model, no Docker.

`HostSandbox` runs code on this machine with no isolation. It is for tests only, and it only
runs the toy code written here.
"""

import asyncio
import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import mkdtemp

import pytest

from drydock.core.agent import SUBMIT_TOOL
from drydock.core.subagent import Spawner
from drydock.eval import swebench_lite as swe
from drydock.eval.run import SandboxFactory
from drydock.llm.client import LLMResponse
from drydock.llm.fake import FakeLLMClient
from drydock.sandbox.base import ExecResult, ExecSandbox
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox

BUG = "def double(x):\n    return x + 2\n"
FIX = "def double(x):\n    return x * 2\n"
OLD_TEST = "from calc import double\n\n\ndef test_two():\n    assert double(2) == 4\n"
NEW_TEST = OLD_TEST + "\n\ndef test_five():\n    assert double(5) == 10\n"
REPRO = "from calc import double\n\n\ndef test_issue():\n    assert double(3) == 6\n"


class HostSandbox(LocalUnsafeSandbox):
    def __init__(self, source: Path, scratch: Path) -> None:
        self.root = Path(mkdtemp(dir=scratch))
        shutil.copytree(
            source, self.root, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git")
        )
        self.scratch = scratch
        super().__init__(self.root)

    async def read_bytes(self, path: str) -> bytes:
        return (self.root / path).read_bytes()

    async def write_text(self, path: str, text: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        done = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-B", *argv[1:]],
            cwd=self.root,
            capture_output=True,
            timeout=120,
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


def git(root: Path, *args: str) -> str:
    command = ["git", "-c", "core.autocrlf=false", "-c", "user.name=t", "-c", "user.email=t@t.test"]
    done = subprocess.run([*command, *args], cwd=root, check=True, capture_output=True)
    return done.stdout.decode("utf-8")


@pytest.fixture
def toy(tmp_path: Path) -> tuple[Path, swe.Instance]:
    """A clone with a bug, and its dataset line."""
    clone = tmp_path / "repos" / "me__calc"
    (clone / "tests").mkdir(parents=True)
    git(clone, "init", "-q")
    (clone / "calc.py").write_bytes(BUG.encode())
    (clone / "tests" / "test_calc.py").write_bytes(OLD_TEST.encode())
    git(clone, "add", ".")
    git(clone, "commit", "-q", "-m", "base")
    base = git(clone, "rev-parse", "HEAD").strip()

    (clone / "tests" / "test_calc.py").write_bytes(NEW_TEST.encode())
    test_patch = git(clone, "diff")
    git(clone, "checkout", "-q", "--", ".")
    (clone / "calc.py").write_bytes(FIX.encode())
    patch = git(clone, "diff")
    git(clone, "checkout", "-q", "--", ".")

    line = {
        "instance_id": "me__calc-1",
        "repo": "me/calc",
        "base_commit": base,
        "problem_statement": "double(3) returns 5",
        "test_patch": test_patch,
        "patch": patch,
        "hints_text": "not for the agents",
        "FAIL_TO_PASS": json.dumps(["tests/test_calc.py::test_five"]),
        "PASS_TO_PASS": json.dumps(["tests/test_calc.py::test_two"]),
    }
    dataset = tmp_path / "lite.jsonl"
    dataset.write_text(json.dumps(line) + "\n", encoding="utf-8")
    return clone.parent, swe.load_instances(dataset)[0]


def images(scratch: Path) -> swe.ImageFactory:
    scratch.mkdir(exist_ok=True)

    def for_instance(instance: swe.Instance) -> SandboxFactory:
        async def create(source: Path) -> ExecSandbox:
            return HostSandbox(source, scratch)

        return create

    return for_instance


def script(fix: str) -> list[LLMResponse]:
    def submit(**fields: object) -> LLMResponse:
        return FakeLLMClient.tool_call(SUBMIT_TOOL, **fields)  # type: ignore[arg-type]

    place = {"path": "calc.py", "lines": "1-2", "reason": "r", "confidence": 0.9}
    test = "tests/test_issue.py"
    return [
        submit(type="bug", severity="low", summary="s", is_actionable=True),
        *[submit(candidates=[place]) for _ in range(4)],
        submit(ranked_locations=[place], root_cause_hypothesis="h"),
        FakeLLMClient.tool_call("tests.write", path=test, content=REPRO),
        submit(test_path=test, explanation="the reported case"),
        submit(matches_issue=True, reason="yes"),
        FakeLLMClient.tool_call("fs.write", path="calc.py", content=fix),
        submit(rationale="fixed"),
        *[submit(rationale="fixed")] * 3,  # the rounds after a rejected patch
    ]


@pytest.mark.parametrize(
    ("fix", "resolved", "stage"),
    [
        (FIX, True, "VERIFIED"),
        # Passes the reproduction and the old test, not the dataset's new one.
        ("def double(x):\n    return 6 if x == 3 else x + 2\n", False, "VERIFIED"),
        (BUG + "# nothing\n", False, "NO_VALID_FIX"),
    ],
)
async def test_an_instance_is_resolved_only_by_the_dataset_tests(
    tmp_path: Path, toy: tuple[Path, swe.Instance], fix: str, resolved: bool, stage: str
) -> None:
    repos, instance = toy
    model = FakeLLMClient(script(fix))
    saved: list[int] = []

    [result] = await swe.evaluate(
        [instance],
        repos,
        images(tmp_path / "scratch"),
        Spawner(model),
        tmp_path / "runs",
        hints=("minimal",),
        done=lambda results: saved.append(len(results)),
    )

    assert (result.resolved, result.stage) == (resolved, stage), result.reason
    assert saved == [1]
    if stage == "NO_VALID_FIX":
        assert "minimal: " in result.reason  # why each attempt was rejected
    assert git(repos / "me__calc", "status", "--porcelain") == ""  # the clone was only read
    seen = str(model.requests)
    assert "not for the agents" not in seen and "test_five" not in seen


async def test_gold_grades_the_reference_patch_without_a_model(
    tmp_path: Path, toy: tuple[Path, swe.Instance]
) -> None:
    repos, instance = toy
    [result] = await swe.evaluate(
        [instance], repos, images(tmp_path / "scratch"), None, tmp_path / "runs"
    )
    assert (result.resolved, result.stage, result.cost_usd) == (True, "GOLD", 0.0), result.reason


async def test_a_patch_cannot_rewrite_the_grading_tests(
    tmp_path: Path, toy: tuple[Path, swe.Instance]
) -> None:
    repos, instance = toy
    clone = repos / "me__calc"
    (clone / "tests" / "test_calc.py").write_bytes(b"def test_two():\n    pass\n")
    cheat = git(clone, "diff")
    git(clone, "checkout", "-q", "--", ".")
    create = images(tmp_path / "scratch")(instance)

    resolved, why = await swe.grade(instance, clone, cheat, create, tmp_path / "work")

    assert not resolved and "test_five" in why


async def test_a_missing_clone_is_an_error_not_a_crash(
    tmp_path: Path, toy: tuple[Path, swe.Instance]
) -> None:
    [result] = await swe.evaluate(
        [toy[1]], tmp_path / "none", images(tmp_path / "scratch"), None, tmp_path / "runs"
    )
    assert (result.stage, result.resolved) == ("ERROR", False) and "no clone" in result.reason


def instance(**changes: object) -> swe.Instance:
    fields: dict[str, object] = {
        "instance_id": "a__b-1",
        "repo": "a/b",
        "base_commit": "0" * 40,
        "problem_statement": "p",
        "test_patch": "",
        "FAIL_TO_PASS": '["f"]',
        "PASS_TO_PASS": ["p", "q[a"],
    }
    return swe.Instance.model_validate({**fields, **changes})


def test_grading_follows_the_harness_statuses() -> None:
    one = instance()
    good = {"f": "xfailed", "p": "skipped", "q[a b]": "passed"}
    assert swe.unmet(one, good) == []
    assert swe.unmet(one, {**good, "f": "skipped"}) == ["f"]
    assert swe.unmet(one, {**good, "p": "failed"}) == ["p"]
    assert swe.unmet(one, {"f": "passed", "p": "passed"}) == ["q[a"]


@pytest.mark.parametrize(
    "bad",
    [{"instance_id": "../x"}, {"repo": "a/../../b"}, {"base_commit": "--upload-pack=x"}],
)
def test_ids_that_could_escape_are_refused(bad: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        instance(**bad)


def test_the_subset_is_stable_and_leaves_out_what_cannot_run() -> None:
    every = [instance(instance_id=f"a__b-{n}") for n in range(80)]
    every += [instance(instance_id="django__django-1", repo="django/django")]
    chosen = swe.select_subset(every)
    assert len(chosen) == 50
    assert chosen == swe.select_subset(every[::-1])
    assert all(i.repo == "a/b" for i in chosen)


def test_main_refuses_a_bad_dataset_before_reading_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "bad.jsonl"
    dataset.write_text('{"instance_id": "x"}\n', encoding="utf-8")
    args = [str(dataset), "--repos", str(tmp_path), "--report", str(tmp_path / "r.html")]
    assert swe.main(args) == 2
    assert "line 1" in capsys.readouterr().err


def test_a_gold_run_is_not_labelled_with_an_agent_mode(
    toy: tuple[Path, swe.Instance], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos, _ = toy
    variants: list[str] = []

    async def evaluate(*args: object, done: Callable[[list[object]], None], **kwargs: object):  # type: ignore[no-untyped-def]
        done([])
        return []

    def new_eval_run(*args: object, variant: str, **kwargs: object) -> None:
        variants.append(variant)

    monkeypatch.setattr(swe, "evaluate", evaluate)
    monkeypatch.setattr(swe, "new_eval_run", new_eval_run)
    monkeypatch.setattr(swe, "save_report", lambda *args: None)
    monkeypatch.setattr(swe, "summary", lambda results: "")

    args = [str(tmp_path / "lite.jsonl"), "--repos", str(repos), "--gold", "--mode", "solo"]
    assert swe.main([*args, "--report", str(tmp_path / "r.html")]) == 0
    assert "gold patches" in variants[0] and "solo" not in variants[0]


async def test_solo_mode_is_graded_the_same_way_and_sees_no_hidden_information(
    toy: tuple[Path, swe.Instance], tmp_path: Path
) -> None:
    repos, instance = toy

    def call(name: str, **arguments: str) -> LLMResponse:
        return FakeLLMClient.tool_call(name, **arguments)  # type: ignore[arg-type]

    def submit(**fields: object) -> LLMResponse:
        return FakeLLMClient.tool_call(SUBMIT_TOOL, **fields)  # type: ignore[arg-type]

    client = FakeLLMClient(
        [
            submit(type="bug", severity="low", summary="s", is_actionable=True),
            call("tests.write", path="tests/test_issue.py", content=REPRO),
            call("submit.test", path="tests/test_issue.py", explanation="e"),
            submit(matches_issue=True, reason="yes"),
            call("fs.edit", path="calc.py", old="x + 2", new="x * 2"),
            call("submit.patch", rationale="multiply"),
            submit(rationale="done"),
        ]
    )

    [result] = await swe.evaluate(
        [instance],
        repos,
        images(tmp_path / "scratch"),
        Spawner(client),
        tmp_path / "runs",
        mode="solo",
    )

    assert result.resolved, result.reason
    assert result.stage == "VERIFIED" and client.remaining == 0
    sent = "".join(r.model_dump_json() for r in client.requests)
    for hidden in ("test_five", "not for the agents", instance.base_commit):
        assert hidden not in sent
