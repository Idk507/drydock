"""The findings of the review of the skill improver, one group each. Fakes only."""

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from drydock import cli, cli_improve
from drydock.config import Settings
from drydock.core.learned import NO_LEARNED, Learned, digest
from drydock.core.skills import Skill
from drydock.core.trace import Tracer
from drydock.eval.review_cases import REVIEW_CASES
from drydock.eval.review_run import score
from drydock.improve.cases import case_runner, cases_for
from drydock.improve.collect import Signal, read_signals, save_signals
from drydock.improve.folder import check_outside, repo_data
from drydock.improve.gate import CaseOutcome, GateResult, run_gate
from drydock.improve.proposal import Proposal, affected_roles, new_proposal
from drydock.integrations.github_api import Comment, GitHub
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient
from drydock.memory.feedback import trusted
from drydock.pipelines.publish import post_review
from drydock.pipelines.review_pr import ReviewFinding, ReviewReport
from drydock.sandbox.base import ExecResult
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox

runner = CliRunner()
SOUND = next(case for case in REVIEW_CASES if case.defect_line is None)
PLANTED = next(case for case in REVIEW_CASES if case.defect_line is not None)
SKILL = Skill(name="our-way", description="d", body="Name helpers after what they return.")
OLD = Skill(name="our-way", description="d", body="Old advice.")


def proposal() -> Proposal:
    return new_proposal(repo="o/r", skill=SKILL, roles=("fixer",))


def given(learned: Learned, agent: str = "fixer-minimal") -> tuple[tuple[str, str, str], ...]:
    return tuple((agent, s.name, digest(s)) for s in learned.fixer)


def finding(line: int, severity: str, path: str = "a.py") -> ReviewFinding:
    return ReviewFinding(
        path=path,
        line=line,
        severity=severity,  # type: ignore[arg-type]
        claim="c",
        evidence="e",
        angle="security",
        why="w",
        fingerprint=str(line),
        inline=True,
    )


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    env = tmp_path / "test.env"
    env.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    return root


def improve(repo: Path, *args: str) -> tuple[int, str]:
    result = runner.invoke(cli.app, ["improve", *args, "--repo", str(repo)])
    return result.exit_code, result.output


def skill_file(folder: Path) -> Path:
    path = folder / "our-way.md"
    path.write_text(f"---\nname: our-way\ndescription: d\n---\n{SKILL.body}\n", encoding="utf-8")
    return path


# 1. A new body reaches every kind of agent that already has the skill: judge all of them.


def test_the_affected_roles_include_those_that_already_have_the_skill() -> None:
    assert affected_roles(Learned(reviewer=(OLD,)), proposal()) == ("fixer", "reviewer")
    assert affected_roles(NO_LEARNED, proposal()) == ("fixer",)


async def test_an_affected_role_the_text_never_reached_blocks() -> None:
    async def run(case: str, learned: Learned, max_tokens: int) -> CaseOutcome:
        return CaseOutcome(passed=True, tokens=10, injected=given(learned))

    result = await run_gate(proposal(), Learned(reviewer=(OLD,)), ("fix:a",), run, max_tokens=1000)

    assert result.verdict == "blocked" and "reviewer" in result.reasons[0]


def test_eval_picks_cases_for_every_affected_role(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = repo_data(tmp_path / "runs", str(repo.resolve())) / "learned"
    (folder / "skills").mkdir(parents=True)
    skill_file(folder / "skills")
    (folder / "plugin.toml").write_text(
        'name = "learned"\nversion = "1"\ndescription = "d"\nreviewer_skills = ["our-way"]\n',
        encoding="utf-8",
    )
    seen: list[str] = []

    async def evaluate(made: Proposal, current: Learned, cases: tuple[str, ...], *rest: Any) -> Any:
        seen.extend(cases)
        return GateResult(proposal=made.id, verdict="passed", max_tokens=1)

    monkeypatch.setattr(cli_improve, "_evaluate", evaluate)
    code, output = improve(repo, "draft", str(skill_file(tmp_path)), "--for", "fixer")
    assert code == 0, output

    code, output = improve(repo, "eval", output.split()[1])

    assert code == 0, output
    assert {name.split(":")[0] for name in seen} == {"fix", "review"}


# 2. A run that broke says nothing about the skills.


async def test_a_baseline_that_keeps_erroring_blocks() -> None:
    calls: list[str] = []

    async def run(case: str, learned: Learned, max_tokens: int) -> CaseOutcome:
        arm = "B" if learned.fixer else "A"
        calls.append(arm)
        broken = arm == "A" and case == "fix:a"
        return CaseOutcome(passed=not broken, errored=broken, tokens=10, injected=given(learned))

    result = await run_gate(proposal(), NO_LEARNED, ("fix:a", "fix:b"), run, max_tokens=1000)

    assert result.verdict == "blocked" and "errored" in result.reasons[0]
    assert calls == ["A", "A", "A", "A"]
    assert result.compared == () and all(r.errored for r in result.runs)


async def test_a_baseline_error_is_retried_and_only_real_comparisons_are_listed() -> None:
    errors = [True]

    async def run(case: str, learned: Learned, max_tokens: int) -> CaseOutcome:
        if case == "fix:a" and not learned.fixer and errors:
            errors.pop()
            return CaseOutcome(passed=False, errored=True, tokens=1)
        passed = case != "fix:b"
        return CaseOutcome(passed=passed, tokens=10, injected=given(learned))

    result = await run_gate(proposal(), NO_LEARNED, ("fix:a", "fix:b"), run, max_tokens=1000)

    assert result.verdict == "passed", result.reasons
    assert result.compared == ("fix:a",)
    assert (result.tokens_current, result.tokens_proposed) == (20, 20)


async def test_the_runner_marks_a_run_the_model_broke(tmp_path: Path) -> None:
    class Idle(LocalUnsafeSandbox):
        async def exec(self, argv: Any) -> ExecResult:
            return ExecResult(exit_code=0, stdout="[]", stderr="")

        async def close(self) -> None:
            pass

    async def create(source: Path) -> Idle:
        return Idle(source)

    run = case_runner(
        FakeLLMClient([LLMError("down", provider="fake") for _ in range(30)]),
        Tracer(tmp_path / "trace.jsonl"),
        Settings(_env_file=None, runs_dir=tmp_path / "runs"),
        create,
        tmp_path / "work",
    )

    outcome = await run(f"review:{SOUND.name}", NO_LEARNED, 500_000)

    assert outcome.errored and not outcome.passed


# 3. A defect that was important must stay important.


def test_the_score_says_whether_the_planted_defect_was_important() -> None:
    line = PLANTED.defect_line
    assert line is not None

    def important(severity: str, path: str = PLANTED.path) -> bool:
        return score(PLANTED, ReviewReport(findings=(finding(line, severity, path),))).important

    assert important("important")
    assert not important("nit")
    assert not important("important", "other.py")


@pytest.mark.parametrize(("stays", "verdict"), [(True, "passed"), (False, "blocked")])
async def test_losing_the_severity_is_a_regression(stays: bool, verdict: str) -> None:
    async def run(case: str, learned: Learned, max_tokens: int) -> CaseOutcome:
        important = stays or not learned.fixer
        return CaseOutcome(passed=True, important=important, tokens=10, injected=given(learned))

    result = await run_gate(proposal(), NO_LEARNED, ("fix:a",), run, max_tokens=1000)

    assert result.verdict == verdict, result.reasons
    assert any("important" in reason for reason in result.reasons) == (not stays)


# 4. Nothing is read from, or written into, the target repository.


def test_no_improve_command_uses_a_data_folder_in_the_checkout(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (repo / ".git").mkdir()
    (repo / "sub").mkdir()
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(repo / "runs"))
    skill = str(skill_file(tmp_path))

    for target in (repo, repo / "sub"):
        for args in (("collect",), ("draft", skill, "--for", "fixer"), ("eval", "0" * 12)):
            code, output = improve(target, *args)
            assert code == 2 and "inside the target repository" in output, output
    assert not (repo / "runs" / "improve").exists()


def test_a_home_folder_under_git_does_not_swallow_every_target(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()  # dotfiles
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    check_outside(tmp_path / "runs", repo, "k")

    with pytest.raises(ValueError, match="inside the target repository"):
        check_outside(repo / "runs", repo, "k")
    with pytest.raises(ValueError, match="inside the target repository"):
        check_outside(tmp_path / "runs", tmp_path, "k")  # home itself as the target


def test_a_trace_cannot_send_collect_to_another_repository(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for command in (["init", "-q"], ["remote", "add", "origin", "https://github.com/o/r.git"]):
        subprocess.run(["git", *command], cwd=repo, check=True)
    tracer = Tracer.for_run(tmp_path / "runs", "run-1")
    tracer.event("run_repo", repo="o/r")
    tracer.event("stage", stage="PR_OPENED", url="https://github.com/other/x/pull/1")
    tracer.event("stage", stage="PR_OPENED", url="https://github.com/O/R/pull/2")
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        if request.url.path.endswith("/pulls/2"):
            return httpx.Response(200, json={"state": "open", "merged": False})
        return httpx.Response(200, json=[])

    transport = httpx.MockTransport(answer)
    monkeypatch.setattr(
        cli_improve, "GitHub", lambda name, token: GitHub(name, token, transport=transport)
    )

    code, output = improve(repo, "collect")

    assert code == 0, output
    assert asked and not any("other/x" in path for path in asked)


# 5. Drydock's own reviews are not feedback from a person.


async def test_a_posted_review_is_not_collected_back() -> None:
    posted: list[str] = []

    class Recorder:
        async def review(self, number: int, commit: str, body: str, comments: Any) -> None:
            posted.extend([body, *(c.body for c in comments)])

    report = ReviewReport(findings=(finding(1, "important"),))

    await post_review(Recorder(), 3, "sha", report)  # type: ignore[arg-type]

    assert len(posted) == 2
    assert trusted(Comment(body=body, author_association="OWNER") for body in posted) == ()


def test_reviews_posted_before_the_mark_are_left_out_too() -> None:
    old = [
        "## Drydock review: 1 important, 0 nit, 0 pre-existing\n\n_0 findings rejected._",
        "**important** (security): c\n\nTrigger: e",
    ]
    person = "The Drydock review: was wrong, this is **important** to us."
    written = [Comment(body=body, author_association="OWNER") for body in (*old, person)]

    assert [c.body for c in trusted(written)] == [person]


# 6. Only "\n" ends a line of signals.jsonl.


def test_a_line_separator_in_a_comment_does_not_break_the_file(tmp_path: Path) -> None:
    signal = Signal(id="a", kind="comment", text="one\u2028two\u2029three\x85four")

    save_signals(tmp_path / "data", tmp_path / "runs", [signal])

    assert read_signals(tmp_path / "data") == [signal]
    assert json.loads(signal.model_dump_json())["text"] == signal.text


# 7. Sound cases alone can't show a reviewer still finds defects.


def test_a_planted_defect_case_is_required() -> None:
    with pytest.raises(ValueError, match="planted"):
        cases_for(("reviewer",), (f"review:{SOUND.name}",))

    chosen = (f"review:{SOUND.name}", f"review:{PLANTED.name}")
    assert set(cases_for(("reviewer",), chosen)) == set(chosen)
