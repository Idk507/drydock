"""Issue -> triage -> explore (in parallel) -> localize -> reproduce -> fix (in parallel) -> verify.

The order is code, not a model's choice. The one claim that matters, "this test fails on the
unfixed code", is checked here by running it; the reproducer's word is not taken for it. The same
goes for fixes: `verify` runs each one. A run that can't reproduce stops at NEEDS_INFO, one with no
acceptable patch at NO_VALID_FIX. The user's repository is never changed; the fix is a diff.
"""

from uuid import uuid4

from drydock.agents.explorer import STRATEGIES, Candidates, explorer_spec
from drydock.agents.fixer import HINTS, Patch, fixer_spec, write_file_tool
from drydock.agents.localizer import LOCALIZER, Localization, merge_candidates
from drydock.agents.repro_judge import REPRO_JUDGE, Judgement
from drydock.agents.reproducer import REPRODUCER, Repro, write_test_tool
from drydock.agents.triage import TRIAGE, TriageReport
from drydock.core.blackboard import Blackboard, Stage
from drydock.core.fanout import fan_out
from drydock.core.messages import AgentResult, FrozenModel
from drydock.core.subagent import Spawner
from drydock.core.tools import ToolRegistry
from drydock.core.untrusted import fenced, without_hidden_comments
from drydock.pipelines.proof import is_proven, new_tag_file, proof_command
from drydock.pipelines.verify import Attempt, best, measure_baseline, verify
from drydock.sandbox.base import ExecResult, ExecSandbox
from drydock.tools.fs import fs_tools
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


class _Stop(Exception):
    pass


async def fix_issue(
    issue: str,
    sandbox: ExecSandbox,
    spawner: Spawner,
    board: Blackboard,
    *,
    strategies: tuple[str, ...] = tuple(STRATEGIES),
    hints: tuple[str, ...] = tuple(HINTS),
    max_parallel: int = 4,
) -> FixReport:
    """`sandbox` holds a copy of the repo at the base commit. Without `hints`, stop once the
    bug is reproduced."""
    if board.stage != "INTAKE":
        raise ValueError(f"run is already at {board.stage}; resuming is not supported yet")
    spent = 0.0
    triage: TriageReport | None = None
    localization: Localization | None = None
    base: ExecSandbox | None = None
    attempts: tuple[Attempt, ...] = ()
    repro: Repro | None = None
    content = ""
    readers = [*fs_tools(sandbox), *search_tools(sandbox)]

    def take[T: FrozenModel](result: AgentResult[T]) -> T:
        nonlocal spent
        spent += result.cost_usd
        if result.output is None:
            raise _Stop(f"{result.agent} stopped ({result.stop_reason}): {result.summary}")
        return result.output

    try:
        existing = await sandbox.list_files()
        report_text = fenced("issue", without_hidden_comments(issue))

        triage = take(
            await spawner.spawn(
                TRIAGE, report_text, tools=ToolRegistry(readers), output_type=TriageReport
            )
        )
        board.put("triage", triage)
        if triage.type != "bug":
            raise _Stop(f"triage says this is a {triage.type}, not a bug; `fix` only handles bugs")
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
            why = next((f": {r.summary}" for r in results if r.stop_reason == "budget"), "")
            raise _Stop(f"no explorer found any candidate location{why}")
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
        base = await sandbox.snapshot()
        written: dict[str, str] = {}
        writer = write_test_tool(sandbox, existing, written)
        repro = take(
            await spawner.spawn(
                REPRODUCER,
                f"{context}\n\nLocalization:\n{localization.model_dump_json()}",
                tools=ToolRegistry([*readers, writer, *shell_tools(sandbox)]),
                output_type=Repro,
            )
        )
        # Only the text given to tests.write counts, never what a command left on disk.
        if repro.test_path not in written:
            raise _Stop(f"{repro.test_path!r} was not written with tests.write")
        content = written[repro.test_path]
        await base.write_text(repro.test_path, content)
        proof, proven = await _prove(base, repro.test_path)
        if not proven:
            raise _Stop(
                f"{repro.test_path} does not fail on the unfixed code "
                f"(exit code {proof.exit_code}):\n{format_result(proof)[-800:]}"
            )
        judgement = take(
            await spawner.spawn(
                REPRO_JUDGE,
                f"{report_text}\n\nTest file {repro.test_path!r}:\n{fenced('test', content)}\n\n"
                f"Its output:\n{fenced('output', format_result(proof)[-4000:])}",
                tools=ToolRegistry(),
                output_type=Judgement,
            )
        )
        if not judgement.matches_issue:
            raise _Stop(f"{repro.test_path} fails, but not for this bug: {judgement.reason}")
        board.put("repro", repro)
        board.advance("REPRODUCED")

        winner: Attempt | None = None
        if hints:
            board.advance("FIXING")
            baseline = await measure_baseline(base, repro.test_path)
            if baseline is None:
                raise _Stop("the existing tests did not report results, so no fix can be judged")
            task = (
                f"{context}\n\nLocalization:\n{localization.model_dump_json()}\n\n"
                f"Reproduction test: {repro.test_path}"
            )
            fixed_base, test_path = base, repro.test_path

            async def fix_one(hint: str) -> Attempt:
                nonlocal spent
                workspace = await fixed_base.snapshot()
                try:
                    changes: dict[str, str] = {}
                    tools = [
                        *fs_tools(workspace),
                        *search_tools(workspace),
                        write_file_tool(workspace, changes),
                        *shell_tools(workspace),
                    ]
                    result = await spawner.spawn(
                        fixer_spec(hint), task, tools=ToolRegistry(tools), output_type=Patch
                    )
                    spent += result.cost_usd  # counted even if checking the patch fails
                finally:
                    await workspace.close()
                # A fixer that ran out of turns may still have a good patch.
                checked = await verify(fixed_base, hint, changes, test_path, baseline)
                why = result.output.rationale if result.output else result.summary
                return checked.model_copy(update={"rationale": why})

            tried = await fan_out(fix_one, hints, max_parallel=max_parallel)
            attempts = tuple(
                o.value
                if o.value is not None
                else Attempt(hint=hint, ok=False, reason=o.error or "cancelled")
                for hint, o in zip(hints, tried, strict=True)
            )
            winner = best(list(attempts))
            if winner is None:
                board.advance("NO_VALID_FIX")
            else:
                board.put("fix", winner)
                board.advance("VERIFIED")
    except _Stop as stop:
        # FIXING can only end in a verdict; anything earlier needs more information.
        board.advance("NO_VALID_FIX" if _stage(board) == "FIXING" else "NEEDS_INFO")
        return FixReport(
            stage=board.stage,
            reason=str(stop),
            triage=triage,
            localization=localization,
            # A proven reproduction is worth keeping even if fixing couldn't start.
            repro=repro if board.get("repro", Repro) else None,
            test_content=content if board.get("repro", Repro) else "",
            cost_usd=spent,
        )
    finally:
        if base is not None:
            await base.close()
    return FixReport(
        stage=board.stage,
        reason="no patch passed verification" if _stage(board) == "NO_VALID_FIX" else "",
        triage=triage,
        localization=localization,
        repro=repro,
        test_content=content,
        failure_output=format_result(proof),
        fix=winner,
        attempts=attempts,
        cost_usd=spent,
    )


def _stage(board: Blackboard) -> Stage:
    # Read through a call: type checkers otherwise assume the stage never changed.
    return board.stage


async def _prove(base: ExecSandbox, test_path: str) -> tuple[ExecResult, bool]:
    """Run the test on a throwaway copy, so its side effects don't stay in `base`."""
    copy = await base.snapshot()
    try:
        nonce = uuid4().hex
        tag_file = new_tag_file()
        await copy.write_text(tag_file, nonce)
        result = await copy.exec(proof_command(test_path, tag_file))
    finally:
        await copy.close()
    return result, not result.timed_out and is_proven(result.exit_code, result.stdout, nonce)
