import asyncio
from pathlib import Path

import pytest

from drydock.core.diff import parse_diff
from drydock.core.hooks import Hooks
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.eval import review_run, run
from drydock.eval.review_cases import REVIEW_CASES, ReviewCase
from drydock.eval.review_run import ReviewResult, review_summary, score
from drydock.eval.seeded_bugs import CASES
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.review_pr import ReviewFinding, ReviewReport


@pytest.mark.parametrize("case", REVIEW_CASES, ids=[c.name for c in REVIEW_CASES])
def test_each_case_is_a_change_the_checkout_holds(case: ReviewCase, tmp_path: Path) -> None:
    case.write(tmp_path)
    (changed,) = parse_diff(case.diff)
    written = (tmp_path / case.path).read_text(encoding="utf-8").splitlines()

    assert changed.path == case.path and written == case.after.splitlines()
    assert all(written[number - 1] == text for number, text in changed.added)
    if case.defect_line is not None:
        assert 1 <= case.defect_line <= len(written)
    compile(case.after, case.path, "exec")


def test_half_the_cases_are_sound() -> None:
    planted = [c for c in REVIEW_CASES if c.defect_line is not None]

    assert len(planted) == 6 and len(REVIEW_CASES) == 10
    assert len({c.name for c in REVIEW_CASES}) == 10


def finding(path: str, line: int, severity: str = "important") -> ReviewFinding:
    return ReviewFinding(
        path=path,
        line=line,
        severity=severity,  # type: ignore[arg-type]
        claim="c",
        evidence="e",
        angle="correctness",
        why="w",
        fingerprint=f"{path}{line}",
        inline=True,
    )


def test_a_near_finding_is_a_catch_and_the_rest_are_false_alarms() -> None:
    case = next(c for c in REVIEW_CASES if c.name == "off-by-one")
    report = ReviewReport(
        findings=(
            finding("pages.py", 2),
            finding("pages.py", 40),
            finding("other.py", 3),
            finding("pages.py", 50, "nit"),
        )
    )

    result = score(case, report)

    assert (result.caught, result.false_alarms) == (True, 2)
    assert "caught 1/1, false alarms 2, incomplete 0" in review_summary([result])


def test_any_important_finding_on_a_sound_change_is_a_false_alarm() -> None:
    case = next(c for c in REVIEW_CASES if c.name == "clean-argv")

    result = score(case, ReviewReport(findings=(finding("run.py", 5),)))

    assert (result.planted, result.caught, result.false_alarms) == (False, False, 1)


async def test_a_fixing_case_is_cut_off_past_the_time_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def hang(*args: object) -> None:
        await asyncio.sleep(60)

    monkeypatch.setattr(run, "evaluate_case", hang)
    monkeypatch.setattr(run, "GRACE_S", 0.0)
    spawner = MeteredSpawner(FakeLLMClient([]), max_seconds=0.01)

    (result,) = await run.evaluate(CASES[:1], hang, spawner, tmp_path, tmp_path)  # type: ignore[arg-type]

    assert (result.stage, result.reason) == ("ERROR", "timed out")


def test_the_summary_says_why_a_review_is_incomplete() -> None:
    result = ReviewResult(
        name="x", planted=False, complete=False, reason="tests review stopped (max_turns)"
    )

    assert "tests review stopped (max_turns)" in review_summary([result])


async def test_an_eval_keeps_the_callers_hooks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[object] = []

    class Box:
        async def close(self) -> None:
            pass

    async def create(repo: Path) -> Box:
        return Box()

    async def review(diff: str, sandbox: object, spawner: Spawner) -> None:
        seen.append(spawner.hooks)
        raise OSError("enough")

    monkeypatch.setattr(review_run, "review_pr", review)
    hooks = Hooks()
    spawner = Spawner(FakeLLMClient([]), hooks=hooks)

    await review_run.evaluate_reviews(REVIEW_CASES[:1], create, spawner, tmp_path)  # type: ignore[arg-type]

    assert seen == [hooks]
