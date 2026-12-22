import csv
import io
import json
from pathlib import Path

import pytest

from drydock.eval import report
from drydock.eval.report import EvalRun, render_comparison, render_csv, render_html, save_report
from drydock.eval.review_run import ReviewResult
from drydock.eval.run import CaseResult

EVIL = '<script>alert("x")</script>'
ALL = ("TRIAGED", "EXPLORED", "LOCALIZED", "REPRODUCED", "FIXING", "VERIFIED")


def fix_run(**changes: object) -> EvalRun:
    results = (
        CaseResult(
            name="median",
            stage="VERIFIED",
            resolved=True,
            cost_usd=0.02,
            tokens=1000,
            seconds=10,
            reached=ALL,
        ),
        CaseResult(
            name="pages",
            stage="NEEDS_INFO",
            resolved=False,
            reason=EVIL,
            unpriced=True,
            tokens=3000,
            seconds=30,
            reached=("TRIAGED", "EXPLORED", "NEEDS_INFO"),
        ),
    )
    return EvalRun.model_validate({"kind": "fix", "results": results, **changes})


def test_text_from_models_and_repos_is_escaped() -> None:
    bad = CaseResult(name=EVIL, stage=EVIL, resolved=False, reason=EVIL)
    run = fix_run(results=(bad,), run_id=EVIL, provider=EVIL)

    for page in (render_html(run), render_comparison(run, run, (EVIL, EVIL))):
        assert "<script" not in page and "&lt;script&gt;" in page


def test_unpriced_cost_is_never_shown_as_free() -> None:
    free_looking = CaseResult(name="a", stage="ERROR", resolved=False, unpriced=True)

    page = render_html(fix_run(results=(free_looking,)))
    row = next(csv.DictReader(io.StringIO(render_csv(fix_run(results=(free_looking,))))))

    assert "$0" not in page and "unknown" in page
    assert row["cost_usd"] == "" and row["unpriced"] == "True" and row["tokens"] == ""


def test_metrics_and_funnel() -> None:
    run = fix_run()
    metrics = dict(report._metrics(run))
    steps, unknown = report._funnel(run)

    assert metrics["Resolve rate"] == "50% (1/2)"
    assert metrics["Total cost"] == "over $0.0200 (some calls unpriced)"
    assert metrics["Tokens per task"] == "2,000" and metrics["Time per task"] == "20s"
    assert [s.reached for s in steps] == [2, 2, 2, 1, 1, 1, 1]
    assert [s.lost for s in steps if s.lost] == [("pages",)] and unknown == ()


def test_review_run_metrics_and_funnel() -> None:
    reviews = (
        ReviewResult(name="a", planted=True, caught=True),
        ReviewResult(name="b", planted=True, complete=False),
        ReviewResult(name="c", planted=False, false_alarms=1),
    )
    run = EvalRun(kind="review", reviews=reviews)
    metrics = dict(report._metrics(run))

    assert metrics["Recall"] == "50% (1/2)" and metrics["Precision"] == "50% (1/2)"
    assert [s.reached for s in report._funnel(run)[0]] == [2, 1, 1]
    assert "Planted defects" in render_html(run)


def test_an_empty_run_renders() -> None:
    assert "n/a" in render_html(EvalRun(kind="fix"))


def test_save_writes_three_files_without_secrets(tmp_path: Path) -> None:
    result = CaseResult(
        name="=1+1", stage="ERROR", resolved=False, reason="=key hunter2secret \udcff \x1b[31m"
    )

    html, data, table = save_report(
        fix_run(results=(result,)), tmp_path / "out" / "r.html", ["hunter2secret"]
    )

    saved = data.read_text(encoding="utf-8")
    assert "hunter2secret" not in saved + html.read_text(encoding="utf-8")
    assert "\x1b" not in json.loads(saved)["results"][0]["reason"]
    row = next(csv.DictReader(io.StringIO(table.read_text(encoding="utf-8"))))
    assert row["name"] == "'=1+1" and row["reason"].startswith("'=key")
    assert report.load_run(data).results[0].name == "=1+1"


def test_the_report_path_must_be_html(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="html"):
        save_report(fix_run(), tmp_path / "r.json")


def test_compare_two_saved_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    one = save_report(fix_run(), tmp_path / "one.html")[1]
    fewer = fix_run(results=fix_run().results[:1])
    three = save_report(fewer, tmp_path / "three.html")[1]

    code = report.main([str(one), str(three), "-o", str(tmp_path / "c.html")])

    page = (tmp_path / "c.html").read_text(encoding="utf-8")
    assert code == 0 and "<th>one</th><th>three</th>" in page
    assert "not run" in page and "did not run the same tasks" in page
    assert report.main([str(one), "-o", str(tmp_path / "single.html")]) == 0


def test_compare_refuses_different_kinds_and_bad_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="compare"):
        render_comparison(fix_run(), EvalRun(kind="review"), ("a", "b"))
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")

    assert report.main([str(bad), "-o", str(tmp_path / "c.html")]) == 2


@pytest.mark.parametrize("suffix", [".json", ".csv"])
def test_a_blocked_sibling_file_is_refused_before_the_run(tmp_path: Path, suffix: str) -> None:
    (tmp_path / f"r{suffix}").mkdir()

    with pytest.raises(ValueError, match="folder"):
        report.check_report_path(tmp_path / "r.html")
