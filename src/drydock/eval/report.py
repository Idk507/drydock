"""Save eval results as JSON and CSV, and show them as one self-contained HTML page.

    uv run drydock eval --report out\\eval.html        (also writes eval.json and eval.csv)
    uv run python -m drydock.eval.report one.json three.json -o compare.html

The page has no scripts and loads nothing. Names, reasons and stages come from models and
repositories, so every one of them is escaped. A cost that is not fully known is never shown
as a smaller number than it may be, and never as free.
"""

import argparse
import csv
import io
import sys
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any, Literal

from drydock.core.messages import FrozenModel
from drydock.core.trace import redact
from drydock.eval.review_run import ReviewResult
from drydock.eval.run import CaseResult
from drydock.llm.pricing import cost_text


class EvalRun(FrozenModel):
    """One saved evaluation: `results` for `eval`, `reviews` for `eval-review`."""

    schema_version: Literal[1] = 1
    kind: Literal["fix", "review"]
    run_id: str = ""
    created: str = ""
    provider: str = ""
    variant: str = ""  # what was varied, e.g. "fixers=1, web off"
    results: tuple[CaseResult, ...] = ()
    reviews: tuple[ReviewResult, ...] = ()


@dataclass(frozen=True)
class _Row:
    name: str
    ok: bool
    status: str
    cost_usd: float
    unpriced: bool
    tokens: int | None
    seconds: float
    reason: str


def _rows(run: EvalRun) -> list[_Row]:
    if run.kind == "fix":
        return [
            _Row(
                r.name,
                r.resolved,
                r.stage,
                r.cost_usd,
                r.unpriced,
                r.tokens,
                r.seconds,
                r.reason,
            )
            for r in run.results
        ]
    rows = []
    for r in run.reviews:
        status = ("caught" if r.caught else "missed") if r.planted else "sound change"
        if r.false_alarms:
            status += f", {r.false_alarms} false alarm(s)"
        if not r.complete:
            status += ", incomplete"
        ok = r.complete and (r.caught or not r.planted) and not r.false_alarms
        rows.append(_Row(r.name, ok, status, r.cost_usd, r.unpriced, r.tokens, r.seconds, r.reason))
    return rows


def _percent(part: int, whole: int) -> str:
    return f"{part / whole:.0%} ({part}/{whole})" if whole else "n/a"


def _tokens_text(rows: Sequence[_Row], *, per_task: bool = False) -> str:
    known = [r.tokens for r in rows if r.tokens is not None]
    if not known:
        return "unknown"
    total = sum(known)
    missing = len(rows) - len(known)
    if per_task:
        total //= len(known)
    note = f" (+{missing} task(s) unknown)" if missing else ""
    return f"{total:,}{note}"


def _metrics(run: EvalRun) -> list[tuple[str, str]]:
    rows = _rows(run)
    count = len(rows)
    cost = sum(r.cost_usd for r in rows)
    unpriced = any(r.unpriced for r in rows)
    seconds = sum(r.seconds for r in rows)
    if run.kind == "fix":
        head = [("Resolve rate", _percent(sum(r.resolved for r in run.results), count))]
    else:
        planted = [r for r in run.reviews if r.planted]
        caught = sum(r.caught for r in planted)
        alarms = sum(r.false_alarms for r in run.reviews)
        head = [
            ("Recall", _percent(caught, len(planted))),
            ("Precision", _percent(caught, caught + alarms)),
            ("False alarms", str(alarms)),
            ("Incomplete reviews", str(sum(not r.complete for r in run.reviews))),
        ]
    return [
        *head,
        ("Tasks", str(count)),
        ("Total cost", cost_text(cost, unpriced)),
        ("Cost per task", cost_text(cost / count, unpriced) if count else "n/a"),
        ("Total tokens", _tokens_text(rows)),
        ("Tokens per task", _tokens_text(rows, per_task=True)),
        ("Total time", f"{seconds:.0f}s"),
        ("Time per task", f"{seconds / count:.0f}s" if count else "n/a"),
    ]


@dataclass(frozen=True)
class _Step:
    label: str
    reached: int
    lost: tuple[str, ...]  # cases that got to the step before and not to this one


def _funnel(run: EvalRun) -> tuple[list[_Step], tuple[str, ...]]:
    """The steps in order, and the cases whose progress is not known."""
    steps: list[_Step] = []
    if run.kind == "fix":
        known = [r for r in run.results if r.reached is not None]
        unknown = tuple(r.name for r in run.results if r.reached is None)
        alive = known
        steps.append(_Step("Started", len(alive), ()))
        for stage, label in (
            ("TRIAGED", "Passed triage"),
            ("EXPLORED", "Found candidates"),
            ("LOCALIZED", "Localized"),
            ("REPRODUCED", "Reproduced"),
            ("VERIFIED", "Verified a patch"),
            ("", "Passed the hidden check"),
        ):
            on = [r for r in alive if (stage in (r.reached or ()) if stage else r.resolved)]
            lost = tuple(r.name for r in alive if r not in on)
            steps.append(_Step(label, len(on), lost))
            alive = on
        return steps, unknown

    planted = [r for r in run.reviews if r.planted]
    complete = [r for r in planted if r.complete]
    caught = [r for r in complete if r.caught]
    steps.append(_Step("Planted defects", len(planted), ()))
    steps.append(
        _Step("Review completed", len(complete), tuple(r.name for r in planted if not r.complete))
    )
    steps.append(
        _Step("Defect caught", len(caught), tuple(r.name for r in complete if not r.caught))
    )
    return steps, ()


_STYLE = """
body { font: 14px/1.5 system-ui, sans-serif; margin: 2rem auto; max-width: 70rem; padding: 0 1rem;
       color: #1a1a1a; background: #fff; }
table { border-collapse: collapse; width: 100%; margin-bottom: 1.5rem; }
th, td { border: 1px solid #ccc; padding: .3rem .6rem; text-align: left; vertical-align: top; }
td.reason { overflow-wrap: anywhere; white-space: pre-wrap; }
.pass { color: #126b2e; font-weight: 600; }
.fail { color: #a11a1a; font-weight: 600; }
.bar { background: #3b6ea5; height: .8rem; }
.track { width: 30%; }
@media (prefers-color-scheme: dark) {
  body { color: #e6e6e6; background: #151515; }
  th, td { border-color: #444; }
  .pass { color: #6fd28a; } .fail { color: #ff8a8a; }
}
"""


def _cell(value: str, css: str = "") -> str:
    attribute = f' class="{css}"' if css else ""
    return f"<td{attribute}>{escape(value)}</td>"


def _table(headings: Iterable[str], rows: Iterable[str]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headings)
    body = "".join(f"<tr>{row}</tr>\n" for row in rows)
    return f"<table>\n<tr>{head}</tr>\n{body}</table>\n"


def _page(title: str, body: str) -> str:
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; style-src 'unsafe-inline'\">\n"
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(title)}</title>\n<style>{_STYLE}</style>\n</head>\n<body>\n"
        f"<h1>{escape(title)}</h1>\n{body}</body>\n</html>\n"
    )


def _about(run: EvalRun) -> str:
    command = "eval" if run.kind == "fix" else "eval-review"
    parts = [f"drydock {command}", run.run_id, run.created, run.provider, run.variant]
    return f"<p>{escape(' | '.join(p for p in parts if p))}</p>\n"


def _funnel_html(run: EvalRun) -> str:
    steps, unknown = _funnel(run)
    first = steps[0].reached
    rows = [
        _cell(s.label)
        + _cell(str(s.reached))
        + f'<td class="track"><div class="bar" style="width: '
        f'{100 * s.reached / first if first else 0:.0f}%"></div></td>'
        + _cell(", ".join(s.lost), "reason")
        for s in steps
    ]
    html = "<h2>Failure funnel</h2>\n" + _table(("Step", "Cases", "", "Lost at this step"), rows)
    if unknown:
        note = f"Not in the funnel, progress unknown: {', '.join(unknown)}"
        html += f"<p>{escape(note)}</p>\n"
    return html


def render_html(run: EvalRun) -> str:
    metrics = [_cell(name) + _cell(value) for name, value in _metrics(run)]
    tasks = [
        _cell(r.name)
        + _cell("PASS" if r.ok else "FAIL", "pass" if r.ok else "fail")
        + _cell(r.status)
        + _cell(cost_text(r.cost_usd, r.unpriced))
        + _cell("unknown" if r.tokens is None else f"{r.tokens:,}")
        + _cell(f"{r.seconds:.0f}s")
        + _cell(r.reason, "reason")
        for r in _rows(run)
    ]
    body = (
        _about(run)
        + "<h2>Summary</h2>\n"
        + _table(("Metric", "Value"), metrics)
        + _funnel_html(run)
        + "<h2>Tasks</h2>\n"
        + _table(("Task", "Result", "Status", "Cost", "Tokens", "Time", "Reason"), tasks)
    )
    title = "Drydock fix evaluation" if run.kind == "fix" else "Drydock review evaluation"
    return _page(title, body)


def render_comparison(a: EvalRun, b: EvalRun, names: tuple[str, str]) -> str:
    """Two saved runs side by side, e.g. fan-out 1 against fan-out 3."""
    if a.kind != b.kind:
        raise ValueError("can't compare an eval with an eval-review")
    left = {r.name: r for r in _rows(a)}
    right = {r.name: r for r in _rows(b)}
    metrics_b = dict(_metrics(b))
    metrics = [_cell(k) + _cell(v) + _cell(metrics_b[k]) for k, v in _metrics(a)]

    def outcome(row: _Row | None) -> str:
        if row is None:
            return _cell("not run")
        text = (
            f"{'PASS' if row.ok else 'FAIL'}: {row.status}, "
            f"{cost_text(row.cost_usd, row.unpriced)}, {row.seconds:.0f}s"
        )
        return _cell(text, "pass" if row.ok else "fail")

    tasks = [
        _cell(name) + outcome(left.get(name)) + outcome(right.get(name))
        for name in [*left, *(n for n in right if n not in left)]
    ]
    body = _about(a) + _about(b)
    if set(left) != set(right):
        body += "<p><strong>The two runs did not run the same tasks: totals and rates do "
        body += "not compare like with like.</strong></p>\n"
    body += "<h2>Summary</h2>\n" + _table(("Metric", *names), metrics)
    body += "<h2>Tasks</h2>\n" + _table(("Task", *names), tasks)
    return _page("Drydock comparison", body)


def _csv_safe(text: str) -> str:
    """A spreadsheet runs a cell that starts like a formula."""
    return f"'{text}" if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text


def render_csv(run: EvalRun) -> str:
    """An empty cost or token cell means unknown."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("name", "ok", "status", "cost_usd", "unpriced", "tokens", "seconds", "reason"))
    for r in _rows(run):
        writer.writerow(
            (
                _csv_safe(r.name),
                r.ok,
                _csv_safe(r.status),
                "" if r.unpriced and not r.cost_usd else f"{r.cost_usd:.6f}",
                r.unpriced,
                "" if r.tokens is None else r.tokens,
                f"{r.seconds:.1f}",
                _csv_safe(r.reason),
            )
        )
    return out.getvalue()


def _clean(value: Any, secrets: Sequence[str]) -> Any:
    """Without secrets, control characters or lone surrogates (UTF-8 can't hold those)."""
    if isinstance(value, str):
        text = value.encode("utf-8", "replace").decode("utf-8")
        text = "".join(c for c in text if c in "\n\t" or c.isprintable())
        return redact(text, secrets)
    if isinstance(value, dict):
        return {key: _clean(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item, secrets) for item in value]
    return value


def new_eval_run(
    kind: Literal["fix", "review"],
    results: Sequence[CaseResult] | Sequence[ReviewResult],
    *,
    run_id: str,
    provider: str,
    variant: str = "",
) -> EvalRun:
    return EvalRun(
        kind=kind,
        run_id=run_id,
        created=f"{datetime.now(UTC):%Y-%m-%d %H:%M UTC}",
        provider=provider,
        variant=variant,
        results=tuple(r for r in results if isinstance(r, CaseResult)),
        reviews=tuple(r for r in results if isinstance(r, ReviewResult)),
    )


def check_report_path(path: Path) -> None:
    """Call before spending anything: raises if the report could not be written."""
    if path.suffix.lower() not in (".html", ".htm"):
        raise ValueError("the report path must end in .html")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=path.parent):  # raises if the files can't be created
        pass
    for target in (path, path.with_suffix(".json"), path.with_suffix(".csv")):
        if target.is_dir():
            raise ValueError(f"the report path is a folder: {target}")
        if target.exists():
            with target.open("ab"):  # raises if it can't be written; changes nothing
                pass


def save_report(run: EvalRun, path: Path, secrets: Sequence[str] = ()) -> tuple[Path, ...]:
    """Write the HTML to `path`, and the same results beside it as .json and .csv."""
    check_report_path(path)
    run = EvalRun.model_validate(_clean(run.model_dump(), secrets))
    data, table = path.with_suffix(".json"), path.with_suffix(".csv")
    # JSON first: it is what the other two can be made from again.
    data.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    table.write_text(render_csv(run), encoding="utf-8", newline="")
    path.write_text(render_html(run), encoding="utf-8")
    return path, data, table


def load_run(path: Path) -> EvalRun:
    return EvalRun.model_validate_json(path.read_bytes())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m drydock.eval.report",
        description="Turn one saved eval JSON into a page, or compare two.",
    )
    parser.add_argument("results", type=Path, nargs="+", help="one or two .json files")
    parser.add_argument("-o", "--out", type=Path, required=True, help="the .html to write")
    args = parser.parse_args(argv)
    if len(args.results) > 2:
        parser.error("give one or two result files")
    try:
        check_report_path(args.out)
        runs = [load_run(path) for path in args.results]
        if len(runs) == 1:
            html = render_html(runs[0])
        else:
            first, second = (path.stem for path in args.results)
            html = render_comparison(runs[0], runs[1], (first, second))
        # The files may have been edited by hand since they were saved.
        args.out.write_text(html, encoding="utf-8", errors="replace")
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(f"Report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
