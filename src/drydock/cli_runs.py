"""`drydock runs`: what past runs did and why they ended.

Read-only: it takes no run lock and writes nothing, so it is safe beside a running command. A
trace is read line by line and only bounded pieces are kept. Its text comes from models, issues
and test output, so all of it is stripped of terminal escapes and redacted again before it is
shown.
"""

import json
import math
import re
import sys
from collections import deque
from collections.abc import Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Never

import typer
from pydantic import BaseModel, SecretStr, ValidationError

from drydock.config import ConfigError, Settings
from drydock.core.steering import Steering
from drydock.core.trace import redact
from drydock.llm.pricing import cost_text

MAX_LINE_BYTES = 4_000_000  # a longer trace line is skipped, not held in memory
MAX_STATE_BYTES = 50_000_000
MAX_AGENTS = 200  # rows of the first agents; the totals count all of them
MAX_ITEMS = 50  # of rejections and lost baselines, the latest
MAX_TEXT = 2000
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}")
# Whole sequences first, so that removing ESC does not leave their parameters behind.
_ESCAPES = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]|\x1b.")

runs_app = typer.Typer(no_args_is_help=True, help="Past runs: what they did and why they ended.")


class AgentRow(BaseModel):
    agent: str
    stop_reason: str = "unfinished"
    turns: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_tokens: int = 0
    seconds: float | None = None


class Rejection(BaseModel):
    who: str
    reason: str


class Totals(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_tokens: int = 0
    cost_usd: float = 0.0
    unpriced: bool = False
    cost: str = "unpriced"
    seconds: float | None = None  # first to last event, waits between resumes included


class RunView(BaseModel):
    run_id: str
    stage: str = "unknown"
    reason: str = ""
    reason_inferred: bool = False  # worked out from the events: the run recorded none
    issue: str = ""
    repo: str = ""
    agents: list[AgentRow] = []
    agents_omitted: int = 0
    totals: Totals | None = None  # None: this folder has none of the run's agents
    rejected: list[Rejection] = []  # patches a fixer was told to redo
    attempts: list[Rejection] = []  # the final patches that were not accepted
    lost_baselines: list[str] = []
    plan: str = ""
    steerable: bool = False
    notes: int = 0
    notes_delivered: int = 0
    skipped_lines: int = 0


def register_runs(app: typer.Typer) -> None:
    app.add_typer(runs_app, name="runs")


def tolerant_output() -> None:
    """A redirected Windows console can't encode every character a model writes."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")


def load_run(runs_dir: Path, run_id: str, secrets: tuple[str, ...]) -> RunView | None:
    """The run as its files tell it, or None when there is no such run."""
    folder = _folder(runs_dir, run_id)
    if folder is None:
        return None
    if not _is_run(folder):
        return None
    trace, state = _file(folder, "trace.jsonl"), _file(folder, "state.json")
    reader = _Reader(run_id, secrets)
    if trace is not None:
        try:
            for line in _lines(trace):
                reader.line(line)
        except OSError as error:
            typer.echo(f"Warning: {run_id}: the trace can't be read: {error}", err=True)
    return reader.finish(_state(state), folder)


def _folder(runs_dir: Path, run_id: str) -> Path | None:
    """The run's folder, only if it is directly inside the runs folder."""
    if not _RUN_ID.fullmatch(run_id):
        return None
    try:
        folder = (runs_dir / run_id).resolve()
        if folder.parent != runs_dir.resolve() or not folder.is_dir():
            return None
    except OSError:
        return None
    return folder


def _file(folder: Path, name: str) -> Path | None:
    path = folder / name
    try:
        return path if path.is_file() and path.resolve().parent == folder else None
    except OSError:
        return None


def _is_run(folder: Path) -> bool:
    """It has a trace or a run's state. Not so the steward's folder, whose state is its own."""
    return _file(folder, "trace.jsonl") is not None or "stage" in _state(
        _file(folder, "state.json")
    )


def _lines(path: Path) -> Iterator[bytes | None]:
    """One line at a time; None for one too long to keep."""
    with path.open("rb") as handle:
        while line := handle.readline(MAX_LINE_BYTES):
            if len(line) < MAX_LINE_BYTES or line.endswith(b"\n"):
                yield line
                continue
            while (rest := handle.readline(MAX_LINE_BYTES)) and not rest.endswith(b"\n"):
                pass
            yield None


def _state(path: Path | None) -> Mapping[str, Any]:
    if path is None:
        return {}
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_STATE_BYTES + 1)
        found = json.loads(data) if len(data) <= MAX_STATE_BYTES else {}
    except (OSError, ValueError, RecursionError):
        return {}
    return _map(found)


def _map(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, dict) else {}


def _count(value: object) -> int:
    return value if isinstance(value, int) and 0 <= value < 10**15 else 0


def _money(value: object) -> float:
    if isinstance(value, int | float) and 0 <= value < 10**12 and math.isfinite(value):
        return float(value)
    return 0.0


def _time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        found = datetime.fromisoformat(value)
    except ValueError:
        return None
    return found if found.tzinfo else None


def _between(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    return round(max((end - start).total_seconds(), 0.0), 1)


def _tokens(usage: object) -> tuple[int, int, int]:
    found = _map(usage)
    cached = _count(found.get("cache_read_tokens")) + _count(found.get("cache_write_tokens"))
    return _count(found.get("input_tokens")), _count(found.get("output_tokens")), cached


class _Reader:
    """Folds a trace into a `RunView`, keeping only bounded pieces of it."""

    def __init__(self, run_id: str, secrets: tuple[str, ...]) -> None:
        # Longest first, so a secret that contains another is replaced whole.
        self.secrets = tuple(sorted(secrets, key=len, reverse=True))
        self.view = RunView(run_id=run_id)
        self.totals = Totals()
        # Agents that started and have not ended, by name; an end goes with the latest start.
        self.open: dict[str, list[tuple[AgentRow | None, datetime | None]]] = {}
        self.spent: dict[str, tuple[int, int, int]] = {}  # an agent's last `cost` line
        self.rejected: deque[Rejection] = deque(maxlen=MAX_ITEMS)
        self.lost: deque[str] = deque(maxlen=MAX_ITEMS)
        self.end_stage = self.end_reason = self.last_stage = self.stopped = ""
        self.cancelled = ""  # the agent of the previous line, if it was cancelled
        self.first: datetime | None = None
        self.last: datetime | None = None
        self.costs = 0
        self.started = 0
        self.ended = Totals()  # what `agent_end` lines add up to, for traces with no `cost` lines
        self.ends = 0
        self.runs: dict[str, None] = {}  # those a shared trace says it holds, in order

    def clean(self, value: object, limit: int = MAX_TEXT) -> str:
        """One printable line, without secrets. Redacted after the escapes are gone, so that
        one inside a key can't hide it, and before the cut, so part of a key can't remain."""
        if not isinstance(value, str):
            return ""
        text = _ESCAPES.sub("", value)
        text = "".join(c for c in text if c in "\n\t" or c.isprintable())
        return " ".join(redact(text, self.secrets).split())[:limit]

    def line(self, raw: bytes | None) -> None:
        if raw is not None and not raw.strip():
            return
        try:
            found = None if raw is None else json.loads(raw.decode("utf-8", errors="replace"))
        except (ValueError, RecursionError):
            found = None
        if not isinstance(found, dict) or not isinstance(found.get("kind"), str):
            self.view.skipped_lines += 1
            return
        kind, at = found["kind"], _time(found.get("ts"))
        if at is not None:
            self.first = self.first or at
            self.last = at
        name = self.clean(found.get("agent"), 100)
        cancelled, self.cancelled = self.cancelled, ""
        if kind == "agent_start":
            self.open.setdefault(name, []).append((self._row(name), at))
        elif kind == "agent_end":
            self._end(name, at, self.clean(found.get("stop_reason"), 40), found)
            if isinstance(found.get("usage"), dict):
                self.ends += 1
                own = found.get("unpriced_models") != [] or "cost_usd" not in found
                _add(self.ended, _tokens(found["usage"]), _money(found.get("cost_usd")), own)
        elif kind == "cost":
            self._cost(name, found)
        elif kind == "agent_cancelled":
            self.cancelled = name
            self._end(name, at, "cancelled", {"usage_from_cost": True})
            self.stopped = f"{name} was cancelled: {self.clean(found.get('reason'))}"
        elif kind == "agent_refused" and name != cancelled:
            if row := self._row(name):
                row.stop_reason, row.turns = "refused", 0
            self.stopped = f"{name} did not start: {self.clean(found.get('reason'))}"
        elif kind == "fixer_retry" or kind == "review_fix_retry":
            why = self.clean(found.get("reason"))
            self.rejected.append(Rejection(who=name or "review fixer", reason=why))
        elif kind == "baseline_run_lost" or kind == "baseline_repro_did_not_fail":
            self.lost.append(self.clean(found.get("why")))
        elif kind == "steering_delivered":
            self.view.notes_delivered += 1
        elif kind == "stage":
            self.last_stage = self.clean(found.get("stage"), 40)
        elif kind == "run_start":
            if (run := self.clean(found.get("run"), 100)) and len(self.runs) < MAX_ITEMS:
                self.runs[run] = None
            if run in ("", self.view.run_id):  # this run again: what was open was killed
                self.open.clear()
                self.spent.clear()
            # A resume: what ended the run before no longer does.
            self.end_stage = self.end_reason = self.stopped = ""
            self.view.attempts = []
            self.view.repo = self.clean(found.get("repo"), 500)
            issue, title = self.clean(found.get("issue"), 500), self.clean(found.get("title"), 200)
            self.view.issue = f"{issue}: {title}" if issue and title else issue or title
        elif kind == "run_end":
            self.end_stage = self.clean(found.get("stage"), 40)
            self.end_reason = self.clean(found.get("reason"))
            attempts = found.get("attempts")
            self.view.attempts = [
                Rejection(who=self.clean(a.get("hint"), 100), reason=self.clean(a.get("reason")))
                for a in (attempts if isinstance(attempts, list) else [])[:MAX_ITEMS]
                if isinstance(a, dict) and not a.get("ok")
            ]
        elif kind == "run_stopped":  # after the pipeline's end: no PR, and why
            self.end_reason = self.clean(found.get("reason"))
        elif kind == "run_failed":
            self.end_reason = f"the run failed: {self.clean(found.get('error'))}"

    def _row(self, name: str) -> AgentRow | None:
        self.started += 1
        if len(self.view.agents) >= MAX_AGENTS:
            self.view.agents_omitted += 1
            return None
        self.view.agents.append(AgentRow(agent=name))
        return self.view.agents[-1]

    def _end(self, name: str, at: datetime | None, stop: str, found: Mapping[str, Any]) -> None:
        waiting = self.open.get(name)
        if waiting:
            row, began = waiting.pop()
            if not waiting:
                del self.open[name]
        else:  # the start is missing
            row, began = self._row(name), None
        tokens = _tokens(found.get("usage"))
        if found.get("usage_from_cost"):
            tokens = self.spent.get(name, (0, 0, 0))
        if row is not None:
            row.stop_reason = stop or "unknown"
            turns = found.get("turns")
            row.turns = turns if isinstance(turns, int) else None
            row.input_tokens, row.output_tokens, row.cache_tokens = tokens
            row.seconds = _between(began, at)
        if stop not in ("final", "cancelled"):
            self.stopped = f"{name} stopped ({stop}): {self.clean(found.get('summary'))}"

    def _cost(self, name: str, found: Mapping[str, Any]) -> None:
        self.costs += 1
        tokens = _tokens(found.get("usage"))
        self.spent[name] = tokens
        # `unpriced` adds up over every run of one recorder; `call_unpriced` is this agent's own.
        own = found.get("call_unpriced", found.get("unpriced")) is not False
        _add(self.totals, tokens, _money(found.get("cost_usd")), own)

    def finish(self, state: Mapping[str, Any], folder: Path) -> RunView:
        view, totals = self.view, self.totals if self.costs else self.ended
        totals.cost = (
            "unpriced"
            if totals.unpriced and not totals.cost_usd
            else cost_text(totals.cost_usd, totals.unpriced)
        )
        totals.seconds = _between(self.first, self.last)
        view.totals = totals if self.costs or self.ends else None
        view.rejected, view.lost_baselines = list(self.rejected), list(self.lost)

        entries = _map(state.get("entries"))
        view.stage = (
            self.clean(state.get("stage"), 40) or self.last_stage or self.end_stage or "unknown"
        )
        view.plan = self.clean(_map(entries.get("plan")).get("status"), 40)
        view.steerable = "steering" in entries
        if _file(folder, "notes.jsonl") is not None:
            view.steerable = True
            view.notes = len(Steering(folder.parent, folder.name).notes())
        view.issue = view.issue or self.clean(_map(entries.get("triage")).get("summary"), 500)
        view.repo = view.repo or self.clean(_map(entries.get("request")).get("repo"), 500)

        others = [run for run in self.runs if run != view.run_id]
        if others and not state:  # an eval's or a job's trace: no one run's stage or reason
            view.stage = "shared"
            view.reason = f"a trace shared by the runs {', '.join(others)}; show each of them"
            view.issue = view.repo = ""
            view.attempts = []
        elif view.plan == "rejected":
            view.reason = "you rejected the plan"
        elif self.end_reason:
            view.reason = self.end_reason
        elif view.stage == "NO_VALID_FIX" and self.end_stage == "VERIFIED":
            view.reason = "the review found something important in the verified fix"
        elif not self.end_stage and view.stage not in ("VERIFIED", "REVIEWED", "PR_OPENED"):
            why = self.stopped
            if view.stage == "NO_VALID_FIX" and self.rejected:
                why = f"the last rejected patch: {self.rejected[-1].reason}"
            view.reason = why or "no end recorded (still running, or stopped without one)"
            view.reason_inferred = True
        return view


def _add(totals: Totals, tokens: tuple[int, int, int], usd: float, unpriced: bool) -> None:
    totals.input_tokens += tokens[0]
    totals.output_tokens += tokens[1]
    totals.cache_tokens += tokens[2]
    totals.cost_usd += usd
    totals.unpriced = totals.unpriced or unpriced


def _settings() -> tuple[Path, tuple[str, ...]]:
    tolerant_output()
    try:
        settings = Settings()
    except ValidationError as error:
        _fail("; ".join(e["msg"] for e in error.errors(include_input=False)))
    except ConfigError as error:
        _fail(str(error))
    secrets = tuple(
        value.get_secret_value()
        for name in type(settings).model_fields
        if isinstance(value := getattr(settings, name), SecretStr)
    )
    return settings.runs_dir, secrets


@runs_app.command(name="list")
def list_runs(
    limit: Annotated[int, typer.Option(min=1, help="How many, newest first")] = 20,
) -> None:
    """One line per run."""
    runs_dir, secrets = _settings()
    try:
        # Run ids start with their date, so by name is by time.
        names = sorted(
            (
                path.name
                for path in (runs_dir.iterdir() if runs_dir.is_dir() else ())
                if (folder := _folder(runs_dir, path.name)) is not None and _is_run(folder)
            ),
            reverse=True,
        )
    except OSError as error:
        _fail(f"can't read {runs_dir}: {error}")
    if not names:
        typer.echo("No runs yet.")
    for name in names[:limit]:
        if view := load_run(runs_dir, name, secrets):
            cost = view.totals.cost if view.totals else "not recorded"
            line = f"{name}  {view.stage:12}  {cost}  {view.issue[:60]}"
            typer.echo(f"{line.rstrip()}  {view.reason[:100]}".rstrip())
    if len(names) > limit:
        typer.echo(f"({len(names) - limit} more; see --limit)")


@runs_app.command()
def show(
    run_id: str,
    as_json: Annotated[bool, typer.Option("--json", help="As JSON")] = False,
) -> None:
    """Why one run ended, and what it used."""
    runs_dir, secrets = _settings()
    view = load_run(runs_dir, run_id, secrets)
    if view is None:
        _fail(f"no run {run_id!r} in {runs_dir}")
    # ASCII JSON: any console or pipe can carry it.
    typer.echo(json.dumps(view.model_dump(), indent=2) if as_json else _text(view))


def _text(view: RunView) -> str:
    inferred = " (inferred)" if view.reason_inferred else ""
    lines = [f"run {view.run_id}", f"stage: {view.stage}"]
    if view.reason:
        lines.append(f"reason{inferred}: {view.reason}")
    lines.append(f"issue: {view.issue or 'not recorded'}")
    lines.append(f"repo: {view.repo or 'not recorded'}")
    if view.plan:
        lines.append(f"plan: {view.plan}")
    if view.steerable:
        lines.append(f"steering: {view.notes} note(s), delivered {view.notes_delivered} time(s)")
    if view.agents:
        lines += ["", "agents"]
        for row in view.agents:
            turns = "?" if row.turns is None else row.turns
            lines.append(
                f"  {row.agent}: {row.stop_reason}, {turns} turns, {row.input_tokens} in, "
                f"{row.output_tokens} out, {row.cache_tokens} cached, {_duration(row.seconds)}"
            )
        if view.agents_omitted:
            lines.append(f"  ({view.agents_omitted} more agents)")
    for title, found in (("rejected patches", view.rejected), ("not accepted", view.attempts)):
        if found:
            lines += ["", title, *(f"  {r.who}: {r.reason[:600]}" for r in found)]
    if view.lost_baselines:
        lines += ["", "lost baseline runs", *(f"  {why[:600]}" for why in view.lost_baselines)]
    if total := view.totals:
        lines += [
            "",
            f"total: {total.input_tokens} in, {total.output_tokens} out, {total.cache_tokens} "
            f"cached, cost {total.cost}, {_duration(total.seconds)}",
        ]
    else:
        missing = "totals" if view.agents else "agents"
        lines += ["", f"{missing} not recorded in this folder"]
    if view.skipped_lines:
        lines.append(f"({view.skipped_lines} unreadable trace lines skipped)")
    return "\n".join(lines)


def _duration(seconds: float | None) -> str:
    return "time unknown" if seconds is None else f"{seconds:.0f}s"


def _fail(message: str) -> Never:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(2)
