"""Issue -> triage -> explore (in parallel) -> localize -> reproduce. Fixing comes in Phase 4.

The order is code, not a model's choice. The one claim that matters, "this test fails on the
unfixed code", is checked here by running it; the reproducer's word is not taken for it.
If any step can't be completed the run stops at NEEDS_INFO with the reason.
"""

from drydock.agents.explorer import STRATEGIES, Candidates, explorer_spec
from drydock.agents.localizer import LOCALIZER, Localization, merge_candidates
from drydock.agents.reproducer import REPRODUCER, Repro, write_test_tool
from drydock.agents.triage import TRIAGE, TriageReport
from drydock.core.blackboard import Blackboard, Stage
from drydock.core.fanout import fan_out
from drydock.core.messages import AgentResult, FrozenModel
from drydock.core.subagent import Spawner
from drydock.core.tools import ToolRegistry
from drydock.sandbox.base import ExecResult, ExecSandbox, SandboxError
from drydock.tools.fs import fs_tools
from drydock.tools.search import search_tools
from drydock.tools.shell import format_result, shell_tools

PYTEST_TESTS_FAILED = 1  # 2+ means pytest itself could not run the test


class FixReport(FrozenModel):
    stage: Stage
    reason: str = ""  # why the run stopped, when it did not reach the end
    triage: TriageReport | None = None
    localization: Localization | None = None
    repro: Repro | None = None
    failure_output: str = ""
    cost_usd: float = 0.0


class _Stop(Exception):
    pass


async def fix_issue(
    issue: str,
    sandbox: ExecSandbox,
    spawner: Spawner,
    board: Blackboard,
    *,
    strategies: tuple[str, ...] = tuple(STRATEGIES),
    max_parallel: int = 4,
) -> FixReport:
    """Run up to REPRODUCED. `sandbox` holds a copy of the repo at the base commit."""
    if board.stage != "INTAKE":
        raise ValueError(f"run is already at {board.stage}; resuming is not supported yet")
    spent = 0.0
    triage: TriageReport | None = None
    localization: Localization | None = None
    readers = [*fs_tools(sandbox), *search_tools(sandbox)]

    def take[T: FrozenModel](result: AgentResult[T]) -> T:
        nonlocal spent
        spent += result.cost_usd
        if result.output is None:
            raise _Stop(f"{result.agent} stopped ({result.stop_reason}): {result.summary}")
        return result.output

    try:
        existing = await sandbox.list_files()
        report_text = f"<issue>\n{issue}\n</issue>"

        triage = take(
            await spawner.spawn(
                TRIAGE, report_text, tools=ToolRegistry(readers), output_type=TriageReport
            )
        )
        board.put("triage", triage)
        if not triage.is_actionable:
            raise _Stop(f"not actionable: {triage.missing_information or 'details are missing'}")
        board.advance("TRIAGED")

        context = f"{report_text}\n\nTriage:\n{triage.model_dump_json()}"
        outcomes = await fan_out(
            lambda strategy: spawner.spawn(
                explorer_spec(strategy),
                context,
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
            raise _Stop("no explorer found any candidate location")
        board.advance("EXPLORED")

        listed = "\n".join(c.model_dump_json() for c in candidates)
        localization = take(
            await spawner.spawn(
                LOCALIZER,
                f"{context}\n\nCandidates:\n{listed}",
                tools=ToolRegistry(readers),
                output_type=Localization,
            )
        )
        board.put("localization", localization)
        board.advance("LOCALIZED")

        # Copied before the reproducer runs: it can execute commands, so its own workspace
        # can't prove that the test fails on unchanged code.
        pristine = await sandbox.snapshot()
        writer = write_test_tool(sandbox, existing)
        try:
            repro = take(
                await spawner.spawn(
                    REPRODUCER,
                    f"{context}\n\nLocalization:\n{localization.model_dump_json()}",
                    tools=ToolRegistry([*readers, writer, *shell_tools(sandbox)]),
                    output_type=Repro,
                )
            )
            if repro.test_path in existing:
                raise _Stop(f"{repro.test_path} existed before the run; it is not a new test")
            proof = await _run_on(pristine, sandbox, repro.test_path)
        finally:
            await pristine.close()
        if proof.exit_code != PYTEST_TESTS_FAILED or proof.timed_out:
            raise _Stop(
                f"{repro.test_path} does not fail on the unfixed code "
                f"(pytest exit code {proof.exit_code})"
            )
        board.put("repro", repro)
        board.advance("REPRODUCED")
    except _Stop as stop:
        board.advance("NEEDS_INFO")
        return FixReport(
            stage=board.stage,
            reason=str(stop),
            triage=triage,
            localization=localization,
            cost_usd=spent,
        )
    return FixReport(
        stage=board.stage,
        triage=triage,
        localization=localization,
        repro=repro,
        failure_output=format_result(proof),
        cost_usd=spent,
    )


async def _run_on(pristine: ExecSandbox, workspace: ExecSandbox, test_path: str) -> ExecResult:
    """Run only the new test file, taken from `workspace`, against the unchanged code."""
    try:
        await pristine.write_text(test_path, await workspace.read_text(test_path))
    except SandboxError as error:
        raise _Stop(f"can't read the reproduction test: {error}") from None
    return await pristine.exec(
        ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", test_path]
    )
