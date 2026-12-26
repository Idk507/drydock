"""`drydock eval-review`: the command around the evaluation, with a canned review and no
Docker, model or real `.env`."""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import structlog
from typer.testing import CliRunner, Result

from drydock import cli
from drydock.eval import review_run
from drydock.eval.review_cases import REVIEW_CASES
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.review_pr import ReviewReport
from drydock.sandbox.policy import SandboxPolicy

TOKEN = "not-a-real-token"  # secret-scan: allow


@dataclass
class Setup:
    tmp: Path
    problems: tuple[str, ...] = ()
    reviewed: list[str] = field(default_factory=list)  # the diffs
    images: list[str] = field(default_factory=list)
    closed: int = 0

    def run(self, *args: str) -> Result:
        return CliRunner().invoke(cli.app, ["eval-review", *args])


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Setup]:
    state = Setup(tmp_path)
    env = tmp_path / "empty.env"
    env.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    monkeypatch.setattr(cli, "create_client", lambda settings: FakeLLMClient([]))

    class Box:
        async def close(self) -> None:
            state.closed += 1

    async def create(source: Path, policy: SandboxPolicy, **kwargs: object) -> Box:
        state.images.append(policy.image)
        return Box()

    async def review(diff: str, *args: object) -> ReviewReport:
        state.reviewed.append(diff)
        return ReviewReport(problems=state.problems)

    monkeypatch.setattr(cli.DockerSandbox, "create", create)
    monkeypatch.setattr(review_run, "review_pr", review)
    yield state
    structlog.reset_defaults()


def test_runs_only_the_chosen_cases_in_the_chosen_image(setup: Setup) -> None:
    chosen = [c for c in REVIEW_CASES if c.name in ("off-by-one", "clean-argv")]

    result = setup.run("--case", "clean-argv", "--case", "off-by-one", "--image", "my-image")

    assert result.exit_code == 0, result.output
    assert setup.reviewed == [c.diff for c in chosen]
    assert setup.images == ["my-image", "my-image"]
    assert setup.closed == 2
    assert "caught 0/1, false alarms 0, incomplete 0" in result.output
    assert "trace:" in result.output


def test_without_a_case_every_one_is_run(setup: Setup) -> None:
    result = setup.run()

    assert result.exit_code == 0, result.output
    assert setup.reviewed == [c.diff for c in REVIEW_CASES]


def test_an_unknown_case_runs_nothing(setup: Setup) -> None:
    result = setup.run("--case", "off-by-one", "--case", "nope")

    assert result.exit_code == 2, result.output
    assert "no such case: nope" in result.output
    assert "off-by-one" in result.output  # the choices are listed
    assert setup.reviewed == []


def test_a_report_path_that_cannot_be_used_is_refused_before_any_review(setup: Setup) -> None:
    result = setup.run("--report", str(setup.tmp / "report.txt"))

    assert result.exit_code == 2, result.output
    assert ".html" in result.output
    assert setup.reviewed == []


def test_the_summary_and_the_report_hold_no_secrets(setup: Setup) -> None:
    setup.problems = (f"reviewer failed with {TOKEN}",)
    page = setup.tmp / "out" / "report.html"

    result = setup.run("--case", "off-by-one", "--report", str(page))

    assert result.exit_code == 0, result.output
    assert "reviewer failed with" in result.output
    assert TOKEN not in result.output
    saved = json.loads(page.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved["kind"] == "review"
    assert [r["name"] for r in saved["reviews"]] == ["off-by-one"]
    for suffix in (".html", ".json", ".csv"):
        assert TOKEN not in page.with_suffix(suffix).read_text(encoding="utf-8")


def test_a_runs_folder_that_cannot_be_written_exits_2(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = setup.tmp / "a-file"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(blocker))

    result = setup.run("--case", "off-by-one")

    assert result.exit_code == 2, result.output
    assert "Error: " in result.output
    assert setup.reviewed == []
