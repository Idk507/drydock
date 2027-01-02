"""Issue -> triage -> explore (in parallel) -> localize -> reproduce -> fix (in parallel) -> verify.

The issue is a bug or a feature request; for a feature the failing test is its acceptance test.

The order is code, not a model's choice. The one claim that matters, "this test fails on the
unfixed code", is checked here by running it; the reproducer's word is not taken for it. The same
goes for fixes: `verify` runs each one. A run that can't reproduce stops at NEEDS_INFO, one with no
acceptable patch at NO_VALID_FIX. The user's repository is never changed; the fix is a diff.
"""

import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Literal
from uuid import uuid4

from drydock.agents.explorer import STRATEGIES, Candidates, explorer_spec
from drydock.agents.fixer import HINTS
from drydock.agents.localizer import LOCALIZER, Localization, merge_candidates
from drydock.agents.repro_judge import FEATURE_JUDGE, REPRO_JUDGE, Judgement
from drydock.agents.reproducer import Repro, reproducer_spec, write_test_tool
from drydock.agents.triage import TRIAGE, TriageReport
from drydock.core.blackboard import Blackboard, Stage
from drydock.core.fanout import fan_out
from drydock.core.messages import AgentResult, FrozenModel
from drydock.core.plugins import NO_PLUGINS, Plugins
from drydock.core.steering import user_guidance
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.tools import Tool, ToolRegistry
from drydock.core.trace import Tracer
from drydock.core.untrusted import fenced, without_hidden_comments
from drydock.integrations.tavily_client import TavilyClient
from drydock.memory.memory import Memory
from drydock.pipelines.fixers import run_fixers
from drydock.pipelines.proof import is_proven, new_tag_file, without_marks
from drydock.pipelines.runners import PYTEST, TestRunner, detect_runner
from drydock.pipelines.tidy import lint_output, tidy
from drydock.pipelines.verify import Attempt, best, measure_baseline
from drydock.sandbox.base import ExecResult, ExecSandbox
from drydock.tools.fs import fs_tools
from drydock.tools.research import research_tool
from drydock.tools.search import search_tools
from drydock.tools.shell import format_result, shell_tools


class FixReport(FrozenModel):
    stage: Stage
    reason: str = ""  # why the run stopped, when it did not reach the end
    triage: TriageReport | None = None
    localization: Localization | None = None
    repro: Repro | None = None
    test_content: str = ""  # the reproduction test itself
    fix: Attempt | None = None  # the accepted patch
    attempts: tuple[Attempt, ...] = ()
    failure_output: str = ""
    cost_usd: float = 0.0
    solo: bool = False  # one agent tried to reproduce it: there is no localization


class SavedTest(FrozenModel):
    content: str


class PlanGate(FrozenModel):
    """The user's say on the plan, for a run started with `--approve-plan`."""

    status: Literal["pending", "approved", "rejected"] = "pending"
    note: str = ""  # the user's guidance for the fixers


class _Stop(Exception):
    pass


# A run stopped in one of these has a proven reproduction saved, so only fixing is left.
RESUMABLE: tuple[Stage, ...] = ("REPRODUCED", "FIXING")

# Tries the reproducer gets to write a test that passes the gate.
REPRO_ATTEMPTS = 3

# The agents' prompts and field names speak of bugs; this tells them how to read a feature.
FEATURE_NOTE = (
    "This is a feature request, not a bug. Look for where the new behaviour belongs: read "
    '"cause" as the change that is needed, and the reproduction test as its acceptance test.'
)


def trace_baseline(spawner: Spawner, lost: Sequence[str], green: Sequence[str]) -> None:
    for why in lost:
        spawner.tracer.event("baseline_run_lost", why=why)
    for why in green:
        spawner.tracer.event("baseline_repro_did_not_fail", why=why)


def no_baseline(lost: Sequence[str], green: Sequence[str]) -> str:
    """Why no fix can be judged: the reproduction did not fail, or else the run lost last."""
    if green:
        return f"there is no baseline ({green[-1]}), so no fix can be judged"
    which = f" ({lost[-1]})" if lost else ""
    return f"the existing tests did not report results{which}, so no fix can be judged"


async def fix_issue(
    issue: str,
    sandbox: ExecSandbox,
    spawner: Spawner,
    board: Blackboard,
    *,
    strategies: tuple[str, ...] = tuple(STRATEGIES),
    hints: tuple[str, ...] = tuple(HINTS),
    max_parallel: int = 4,
    web: TavilyClient | None = None,
    plugins: Plugins = NO_PLUGINS,
    memory: Memory | None = None,
    code_tools: Sequence[Tool] = (),
    approve_plan: bool = False,
) -> FixReport:
    """`sandbox` holds a copy of the repo at the base commit. Without `hints`, stop once the
    bug is reproduced. A board that already reached `RESUMABLE` goes straight to fixing.
    With `approve_plan`, stop once reproduced too: a resumed run fixes only when the board's
    `PlanGate` says the user approved. `code_tools` are read-only lookups for the localizer
    and fixers."""
    if board.stage != "INTAKE" and board.stage not in RESUMABLE:
        raise ValueError(f"run is at {board.stage}; only {' or '.join(RESUMABLE)} can be resumed")
    issue = spawner.tracer.redact(issue)  # a pasted key must not reach the model
    if plugins.loaded:
        for plugin in plugins.loaded:
            spawner.tracer.event(
                "plugin_loaded",
                plugin=plugin.manifest.name,
                version=plugin.manifest.version,
                path=plugin.path,
            )
        # A copy that shares the original's tallies, so the caller still sees what was spent.
        spawner = replace(spawner, skills=(*spawner.skills, *plugins.skills))
        if hints:  # no hints means "stop once reproduced", plugins or not
            hints = tuple(dict.fromkeys((*hints, *plugins.fixers)))
    if board.stage in RESUMABLE:
        plan = board.get("plan", PlanGate)
        if hints and plan is not None and plan.status != "approved":
            raise ValueError(f"the plan of run {board.run_id} is {plan.status}, not approved")
        return await _resume(
            issue,
            sandbox,
            spawner,
            board,
            hints=hints,
            max_parallel=max_parallel,
            web=web,
            plugins=plugins,
            memory=memory,
            code_tools=code_tools,
        )
    spent = 0.0
    triage: TriageReport | None = None
    localization: Localization | None = None
    base: ExecSandbox | None = None
    attempts: tuple[Attempt, ...] = ()
    repro: Repro | None = None
    content = ""
    readers = [*fs_tools(sandbox), *search_tools(sandbox)]

    def add(usd: float) -> None:
        nonlocal spent
        spent += usd

    def take[T: FrozenModel](result: AgentResult[T]) -> T:
        nonlocal spent
        spent += result.cost_usd
        if result.output is None:
            raise _Stop(f"{result.agent} stopped ({result.stop_reason}): {result.summary}")
        return result.output

    try:
        existing = await sandbox.list_files()
        runner = await detect_runner(sandbox)  # before anything can write to the workspace
        spawner.tracer.event("test_runner", runner=runner.name)
        report_text = fenced("issue", without_hidden_comments(issue))

        triage = take(
            await spawner.spawn(
                TRIAGE, report_text, tools=ToolRegistry(readers), output_type=TriageReport
            )
        )
        board.put("triage", triage)
        if triage.type not in ("bug", "feature"):
            raise _Stop(
                f"triage says this is a {triage.type}; `fix` handles bugs and feature requests"
            )
        feature = triage.type == "feature"
        if not triage.is_actionable:
            raise _Stop(f"not actionable: {triage.missing_information or 'details are missing'}")
        board.advance("TRIAGED")

        context = f"{report_text}\n\nTriage:\n{triage.model_dump_json()}"
        if feature:
            context = f"{context}\n\n{FEATURE_NOTE}"
        query = f"{triage.summary}\n{issue}"
        known = _recall(spawner, memory, lambda m: m.hints(query, existing))
        outcomes = await fan_out(
            lambda strategy: spawner.spawn(
                explorer_spec(strategy),
                f"{context}{known}",
                tools=ToolRegistry(readers),
                output_type=Candidates,
            ),
            strategies,
            max_parallel=max_parallel,
        )
        results = [o.value for o in outcomes if o.value is not None]
        spent += sum(r.cost_usd for r in results)
        candidates = merge_candidates([r.output for r in results if r.output is not None])
        if not candidates:
            why = next((f": {r.summary}" for r in results if r.stop_reason == "budget"), "")
            raise _Stop(f"no explorer found any candidate location{why}")
        board.advance("EXPLORED")

        listed = "\n".join(c.model_dump_json() for c in candidates)
        localization = take(
            await spawner.spawn(
                LOCALIZER,
                f"{context}{known}\n\nCandidates:\n{listed}",
                tools=ToolRegistry([*readers, *code_tools]),
                output_type=Localization,
            )
        )
        board.put("localization", localization)
        board.advance("LOCALIZED")

        # Copied before the reproducer runs: it can execute commands, so its own workspace
        # can't prove that the test fails on unchanged code.
        base = await sandbox.snapshot()
        written: dict[str, str] = {}
        writer = write_test_tool(sandbox, existing, written)
        # A plugin's guides first: models tend to load the first one that looks close.
        spec = reproducer_spec(runner.name, feature=feature)
        skills = tuple(dict.fromkeys((*plugins.reproducer_skills, *spec.skills)))
        research = [research_tool(web, spawner, add, repo=base)] if web else []
        task = f"{context}\n\nLocalization:\n{localization.model_dump_json()}"
        feedback = ""
        learned_so_far: list[str] = []  # why each earlier test was rejected
        for number in range(1, REPRO_ATTEMPTS + 1):
            tried = take(
                await spawner.spawn(
                    spec.model_copy(update={"skills": skills}),
                    task + feedback,
                    tools=ToolRegistry(
                        [*readers, writer, *shell_tools(sandbox, runner), *research]
                    ),
                    output_type=Repro,
                )
            )
            why = ""
            # Only the text given to tests.write counts, never what a command left on disk.
            if tried.test_path not in written:
                why = f"{tried.test_path!r} was not written with tests.write"
                advice = "Create a new test file with tests.write and submit that same path."
            else:
                draft = written[tried.test_path]
                tidied, failing_lint = await tidy(base, {tried.test_path: draft}, {})
                content = tidied[tried.test_path]
                if failing_lint:  # it is published with the fix, so it would turn CI red
                    output = await lint_output(base, {tried.test_path: content}, tried.test_path)
                    why = f"ruff check fails on {tried.test_path}, with no safe fix:\n"
                    why += spawner.tracer.redact(output)
                    advice = "Fix everything ruff reports."
            if not why:
                # Proven on a copy: a rejected test must not stay in `base` for the fixers.
                proof, proven = await _prove(base, tried.test_path, runner, content)
                if not proven:
                    why = (
                        f"{tried.test_path} does not fail on the unfixed code "
                        f"(exit code {proof.exit_code}):\n{format_result(proof)[-800:]}"
                    )
                    advice = (
                        "A test body must run and fail: import what doesn't exist yet inside the "
                        "test function, never at the top of the file."
                    )
                else:
                    judgement = take(
                        await spawner.spawn(
                            FEATURE_JUDGE if feature else REPRO_JUDGE,
                            f"{report_text}\n\nTest file {tried.test_path!r}:\n"
                            f"{fenced('test', content)}\n\n"
                            f"Its output:\n{fenced('output', format_result(proof)[-4000:])}",
                            tools=ToolRegistry(),
                            output_type=Judgement,
                        )
                    )
                    if judgement.matches_issue:
                        break
                    what = "request" if feature else "bug"
                    why = f"{tried.test_path} fails, but not for this {what}: {judgement.reason}"
                    advice = (
                        "If any part of it checks behaviour the report did not ask for, remove "
                        "that part. Check each expected value by hand against what the report "
                        "says, and test only that."
                    )
            why = spawner.tracer.redact(why)  # it holds test output
            if number == REPRO_ATTEMPTS:
                raise _Stop(why)
            feedback = (
                "\n\nYour last test was rejected. Write it again with tests.write. "
                f"{advice}\n{fenced('output', why)}"
            )
            if learned_so_far:
                earlier = "\n\n".join(learned_so_far)
                feedback += f"\nEarlier tests were rejected too:\n{fenced('notes', earlier)}"
            learned_so_far.append(why)
            if previous := written.get(tried.test_path):
                previous = spawner.tracer.redact(previous)
                explained = spawner.tracer.redact(tried.explanation)
                feedback += (
                    f"\nThe test you submitted:\n{fenced('test', previous)}\n"
                    f"Your explanation of it:\n{fenced('explanation', explained)}"
                )
        repro = tried
        await base.write_text(repro.test_path, content)
        board.put("repro", repro)
        board.put("test", SavedTest(content=content))  # before the stage that promises it
        if approve_plan and hints:
            board.put("plan", PlanGate())  # before the stage a resume could start from
        board.advance("REPRODUCED")

        winner: Attempt | None = None
        if hints and not approve_plan:
            learned = _recall(spawner, memory, lambda m: m.fix_hints(query, existing))
            attempts, winner = await _fix_stage(
                base,
                spawner,
                board,
                f"{context}{learned}",
                localization,
                repro,
                content,
                proof,
                hints=hints,
                max_parallel=max_parallel,
                spent=add,
                web=web,
                plugins=plugins,
                runner=runner,
                feature=feature,
                code_tools=code_tools,
            )
    except _Stop as stop:
        # FIXING can only end in a verdict; anything earlier needs more information.
        board.advance("NO_VALID_FIX" if _stage(board) == "FIXING" else "NEEDS_INFO")
        stopped_report = FixReport(
            stage=board.stage,
            reason=str(stop),
            triage=triage,
            localization=localization,
            # A proven reproduction is worth keeping even if fixing couldn't start.
            repro=repro if board.get("repro", Repro) else None,
            test_content=content if board.get("repro", Repro) else "",
            cost_usd=spent,
        )
        _remember(spawner, memory, board, issue, stopped_report)
        trace_end(spawner.tracer, stopped_report)
        return stopped_report
    finally:
        if base is not None:
            await base.close()
    report = FixReport(
        stage=board.stage,
        reason=_why_no_fix(board, approve_plan) if hints and winner is None else "",
        triage=triage,
        localization=localization,
        repro=repro,
        test_content=content,
        failure_output=format_result(proof),
        fix=winner,
        attempts=attempts,
        cost_usd=spent,
    )
    _remember(spawner, memory, board, issue, report)
    trace_end(spawner.tracer, report)
    return report


def trace_end(tracer: Tracer, report: FixReport) -> None:
    """How the run ended, for `drydock runs`. The patches stay out of it."""
    tracer.event(
        "run_end",
        stage=report.stage,
        reason=report.reason,
        attempts=[{"hint": a.hint, "ok": a.ok, "reason": a.reason} for a in report.attempts],
    )


def _recall(spawner: Spawner, memory: Memory | None, find: Callable[[Memory], str]) -> str:
    """Memory is a help, not a need: a broken store is noted and the run goes on."""
    if memory is None:
        return ""
    try:
        block = find(memory)
    except (sqlite3.Error, OSError, ValueError) as error:
        spawner.tracer.event("memory_failed", error=str(error))
        return ""
    if not block:
        return ""
    spawner.tracer.event("memory_recalled", chars=len(block))
    return f"\n\n{block}"


def _remember(
    spawner: Spawner, memory: Memory | None, board: Blackboard, issue: str, report: FixReport
) -> None:
    if memory is None:
        return
    try:
        saved = memory.remember(board.run_id, issue, report)
    except (sqlite3.Error, OSError, ValueError) as error:
        spawner.tracer.event("memory_failed", error=str(error))
        return
    spawner.tracer.event("memory_saved", records=saved)


async def _fix_stage(
    base: ExecSandbox,
    spawner: Spawner,
    board: Blackboard,
    context: str,
    localization: Localization,
    repro: Repro,
    content: str,
    proof: ExecResult,
    *,
    hints: tuple[str, ...],
    max_parallel: int,
    spent: Callable[[float], None],
    web: TavilyClient | None,
    plugins: Plugins,
    runner: TestRunner = PYTEST,
    feature: bool = False,
    code_tools: Sequence[Tool] = (),
) -> tuple[tuple[Attempt, ...], Attempt | None]:
    if board.stage != "FIXING":
        board.advance("FIXING")
    test_path = repro.test_path
    lost: list[str] = []
    green: list[str] = []
    baseline = await measure_baseline(
        base, test_path, runner, note=lost.append, not_failing=green.append
    )
    trace_baseline(spawner, lost, green)
    if baseline is None:
        raise _Stop(no_baseline(lost, green))
    task = (
        f"{context}\n\nLocalization:\n{localization.model_dump_json()}\n\n"
        f"Reproduction test: {test_path}\n{fenced('test', spawner.tracer.redact(content))}\n"
        "Why its author says it fails:\n"
        f"{fenced('explanation', spawner.tracer.redact(repro.explanation))}\n"
        "Its output on the unfixed code:\n"
        f"{fenced('output', without_marks(spawner.tracer.redact(format_result(proof)))[-4000:])}"
    )
    stopped: list[str] = []
    cut_before = len(spawner.cut_short) if isinstance(spawner, MeteredSpawner) else 0
    attempts = await run_fixers(
        base,
        spawner,
        task,
        baseline,
        (test_path,),
        hints=hints,
        max_parallel=max_parallel,
        spent=spent,
        stopped=stopped,
        extra_tools=[
            *([research_tool(web, spawner, spent, repo=base)] if web else []),
            *code_tools,
        ],
        plugins=plugins,
        feature=feature,
    )
    winner = best(list(attempts))
    # Fixers stopped by the run's limits, or all by a failing or cut-off model, have not had
    # their say.
    cut = isinstance(spawner, MeteredSpawner) and any(
        name.startswith("fixer") for name in spawner.cut_short[cut_before:]
    )
    if winner is None and (cut or (stopped and set(stopped) <= {"error", "output_limit"})):
        pass  # not a verdict: stay at FIXING, so the run can be resumed
    elif winner is None:
        board.advance("NO_VALID_FIX")
    else:
        board.put("fix", winner)
        board.advance("VERIFIED")
    return attempts, winner


async def _resume(
    issue: str,
    sandbox: ExecSandbox,
    spawner: Spawner,
    board: Blackboard,
    *,
    hints: tuple[str, ...],
    max_parallel: int,
    web: TavilyClient | None,
    plugins: Plugins,
    memory: Memory | None,
    code_tools: Sequence[Tool],
) -> FixReport:
    triage = board.get("triage", TriageReport)
    localization = board.get("localization", Localization)
    repro = board.get("repro", Repro)
    saved = board.get("test", SavedTest)
    if triage is None or localization is None or repro is None or saved is None:
        raise ValueError("the saved run is missing what fixing needs; start a new one")
    spent = 0.0

    def add(usd: float) -> None:
        nonlocal spent
        spent += usd

    feature = triage.type == "feature"
    context = (
        f"{fenced('issue', without_hidden_comments(issue))}\n\nTriage:\n{triage.model_dump_json()}"
    )
    if feature:
        context = f"{context}\n\n{FEATURE_NOTE}"
    plan = board.get("plan", PlanGate)
    if plan and plan.note:  # for the fixers only: the judge's prompt is built on its own below
        context = f"{context}\n\n{user_guidance(spawner.tracer.redact(plan.note))}"
    attempts: tuple[Attempt, ...] = ()
    winner: Attempt | None = None
    reason = ""
    fixing = False
    runner = await detect_runner(sandbox)
    base = await sandbox.snapshot()
    try:
        await base.write_text(repro.test_path, saved.content)
        # The repository may have moved on since the run stopped: prove it again.
        proof, proven = await _prove(base, repro.test_path, runner)
        if not proven:
            raise _Stop(f"{repro.test_path} no longer fails on this code; start a new run")
        judged = await spawner.spawn(
            FEATURE_JUDGE if feature else REPRO_JUDGE,
            f"{fenced('issue', without_hidden_comments(issue))}\n\n"
            f"Test file {repro.test_path!r}:\n{fenced('test', saved.content)}\n\n"
            f"Its output:\n{fenced('output', format_result(proof)[-4000:])}",
            tools=ToolRegistry(),
            output_type=Judgement,
        )
        add(judged.cost_usd)
        if judged.output is None or not judged.output.matches_issue:
            why = judged.output.reason if judged.output else judged.summary
            raise _Stop(f"{repro.test_path} fails, but not shown to be for this issue: {why}")
        if hints:
            fixing = True
            query = f"{triage.summary}\n{issue}"
            files = await base.list_files()
            learned = _recall(spawner, memory, lambda m: m.fix_hints(query, files))
            attempts, winner = await _fix_stage(
                base,
                spawner,
                board,
                f"{context}{learned}",
                localization,
                repro,
                saved.content,
                proof,
                hints=hints,
                max_parallel=max_parallel,
                spent=add,
                web=web,
                plugins=plugins,
                runner=runner,
                feature=feature,
                code_tools=code_tools,
            )
            if winner is None:
                reason = _no_patch(board)
    except _Stop as stop:
        # A failed re-check says nothing about the fixes: leave the run resumable.
        if fixing and _stage(board) == "FIXING":
            board.advance("NO_VALID_FIX")
        reason = str(stop)
    finally:
        await base.close()
    report = FixReport(
        # A failed proof leaves the saved run resumable, but this attempt did not get there.
        stage="NEEDS_INFO" if reason and board.stage == "REPRODUCED" else board.stage,
        reason=reason,
        triage=triage,
        localization=localization,
        repro=repro,
        test_content=saved.content,
        failure_output=format_result(proof),
        fix=winner,
        attempts=attempts,
        cost_usd=spent,
    )
    if fixing:
        _remember(spawner, memory, board, issue, report)
    trace_end(spawner.tracer, report)
    return report


def _why_no_fix(board: Blackboard, approve_plan: bool) -> str:
    if approve_plan and board.stage == "REPRODUCED":
        return "the plan is waiting for your approval"
    return _no_patch(board)


def _no_patch(board: Blackboard) -> str:
    if board.stage == "FIXING":
        return (
            "the fixers were stopped before any patch passed (run limit or model error); "
            f"continue with --resume {board.run_id}"
        )
    return "no patch passed verification"


def _stage(board: Blackboard) -> Stage:
    # Read through a call: type checkers otherwise assume the stage never changed.
    return board.stage


async def _prove(
    base: ExecSandbox, test_path: str, runner: TestRunner, content: str | None = None
) -> tuple[ExecResult, bool]:
    """Run the test on a throwaway copy, so its side effects don't stay in `base`."""
    copy = await base.snapshot()
    try:
        if content is not None:
            await copy.write_text(test_path, content)
        nonce = uuid4().hex
        tag_file = new_tag_file()
        await copy.write_text(tag_file, nonce)
        result = await copy.exec(runner.proof_command(test_path, tag_file))
    finally:
        await copy.close()
    return result, not result.timed_out and is_proven(result.exit_code, result.stdout, nonce)
