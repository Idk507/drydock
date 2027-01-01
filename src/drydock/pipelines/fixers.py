"""Run several fixers side by side, each in its own copy, and check what each one changed."""

from collections.abc import Awaitable, Callable, Mapping, Sequence

from drydock.agents.fixer import Patch, fixer_spec, writing_tools
from drydock.core.agent import AgentSpec
from drydock.core.fanout import fan_out
from drydock.core.messages import AgentResult
from drydock.core.plugins import NO_PLUGINS, Plugins
from drydock.core.subagent import Spawner
from drydock.core.tools import Tool, ToolRegistry
from drydock.core.untrusted import fenced
from drydock.pipelines.guidance import agent_guidance
from drydock.pipelines.runners import get_runner
from drydock.pipelines.verify import (
    NO_SOURCE_CHANGE,
    Attempt,
    Baseline,
    rejection_output,
    verify,
)
from drydock.sandbox.base import ExecSandbox
from drydock.tools.fs import fs_tools
from drydock.tools.search import search_tools
from drydock.tools.shell import shell_tools

_NO_CHANGE_NOTE = (
    "Note: you already tried this once, but no file was changed. Only changes made with fs.edit "
    "or fs.write are kept: make the fix with one of them before you submit."
)
# Rounds after the first in the same workspace, before the fresh start.
FEEDBACK_ROUNDS = 2
NOT_ACCEPTED = (
    "the patch was not accepted. Fix the source code only, without touching how tests are found, "
    "run or reported."
)


def _told(attempt: Attempt) -> str:
    """The rejection as a fixer may hear it."""
    return NOT_ACCEPTED if attempt.private else attempt.reason


def _fresh_start(notes: Sequence[str]) -> str:
    listed = fenced("notes", "\n".join(notes), limit=4_000)
    return (
        "Earlier attempts at this were rejected and their changes discarded. Read the code again "
        f"and start over; where an approach failed, take another. Why they failed:\n{listed}"
    )


def _why(result: AgentResult[Patch]) -> str:
    return result.output.rationale if result.output else result.summary


async def run_fixers(
    base: ExecSandbox,
    spawner: Spawner,
    task: str,
    baseline: Baseline,
    test_paths: Sequence[str],
    *,
    spec_for: Callable[[str], AgentSpec] | None = None,
    check: Callable[[str, Mapping[str, str]], Awaitable[Attempt]] | None = None,
    hints: Sequence[str],
    max_parallel: int,
    spent: Callable[[float], None],
    extra_tools: Sequence[Tool] = (),
    stopped: list[str] | None = None,
    plugins: Plugins = NO_PLUGINS,
    feature: bool = False,
    guidance: bool = True,
) -> tuple[Attempt, ...]:
    """One `Attempt` per hint, in order. `base` holds the unfixed code and the failing tests.

    Without `check`, a rejected patch goes back to its fixer for up to `FEEDBACK_ROUNDS` more
    rounds in the same workspace, then one fresh attempt: up to `2 + FEEDBACK_ROUNDS` agent runs
    a hint (fewer after a model error or when the run's limits are reached). With `check`
    (conflicts, review comments) there is no feedback: the fixer runs once, twice if it wrote
    nothing.

    With `guidance`, fixers also see its CLAUDE.md / AGENTS.md: pass False unless `base` is a
    commit the user trusts enough to take advice from."""
    runner = get_runner(baseline.runner)
    if guidance and (notes := await agent_guidance(base)):
        task = f"{task}\n\n{spawner.tracer.redact(notes)}"

    def protected(path: str) -> bool:
        return plugins.protects(path) or runner.protects(path)

    def spec_of(hint: str) -> AgentSpec:
        if spec_for:
            return spec_for(hint)
        if added := plugins.fixers.get(hint):
            return fixer_spec(hint, added.approach, added.skills, feature=feature)
        return fixer_spec(hint, feature=feature)

    def toolbox(workspace: ExecSandbox, changes: dict[str, str]) -> ToolRegistry:
        return ToolRegistry(
            [
                *fs_tools(workspace),
                *search_tools(workspace),
                *writing_tools(workspace, changes, protected),
                *shell_tools(workspace, runner),
                *extra_tools,
            ]
        )

    async def ask(spec: AgentSpec, prompt: str, registry: ToolRegistry) -> AgentResult[Patch]:
        result = await spawner.spawn(spec, prompt, tools=registry, output_type=Patch)
        spent(result.cost_usd)  # counted even if checking the patch fails
        return result

    async def checked_by_caller(
        hint: str, check: Callable[[str, Mapping[str, str]], Awaitable[Attempt]]
    ) -> Attempt:
        """For a task with no failing test to judge by: the caller's check, once."""
        workspace = await base.snapshot()
        try:
            changes: dict[str, str] = {}
            spec, registry = spec_of(hint), toolbox(workspace, changes)
            result = await ask(spec, task, registry)
            # "Done" with nothing written, or a reply too long to use: one more try. A fixer
            # stopped by another limit or a model error is not asked again.
            if (result.output is not None or result.stop_reason == "output_limit") and not changes:
                spawner.tracer.event("fixer_retry", agent=spec.name, reason="no file was changed")
                result = await ask(spec, f"{task}\n\n{_NO_CHANGE_NOTE}", registry)
            if stopped is not None:
                stopped.append(result.stop_reason)
        finally:
            await workspace.close()
        checked = await check(hint, changes)
        return checked.model_copy(update={"rationale": _why(result)})

    async def checked_by_tests(hint: str) -> Attempt:
        """Rounds in one workspace, each told why the last patch was rejected, then one fresh
        start with notes. Every patch is judged by the same `verify`."""
        spec = spec_of(hint)
        notes: list[str] = []
        best_try: Attempt | None = None
        last: AgentResult[Patch] | None = None
        for fresh in (False, True):
            workspace = await base.snapshot()
            try:
                changes: dict[str, str] = {}
                registry = toolbox(workspace, changes)
                prompt = f"{task}\n\n{_fresh_start(notes)}" if fresh else task
                judged: tuple[dict[str, str], Attempt] | None = None
                for _ in range(1 if fresh else 1 + FEEDBACK_ROUNDS):
                    result = await ask(spec, prompt, registry)
                    # The run's limits let no agent start: there is no point in asking again.
                    refused = result.stop_reason == "budget" and not result.turns
                    if not (refused and last):
                        last = result
                    # A fixer that ran out of turns may still have a good patch.
                    if judged is None or judged[0] != changes:
                        tried = await verify(
                            base, hint, changes, test_paths, baseline, spawner.caps
                        )
                        tried = tried.model_copy(update={"rationale": _why(result)})
                        judged = (dict(changes), tried)
                    tried = judged[1]
                    if best_try is None or tried.ok or tried.changed_files:
                        best_try = tried
                    # A failing model isn't asked again.
                    if tried.ok or refused or result.stop_reason == "error":
                        return _done(best_try, last)
                    reason = spawner.tracer.redact(_told(tried))
                    spawner.tracer.event("fixer_retry", agent=spec.name, reason=reason)
                    note = f"- {reason}"
                    if note not in notes:
                        notes.append(note)
                    if tried.private:  # it gamed the check: none of that workspace is kept
                        break
                    prompt = f"{task}\n\n{await _feedback(tried, reason)}"
            finally:
                await workspace.close()
        assert best_try is not None and last is not None  # the loops ran at least once
        return _done(best_try, last)

    def _done(attempt: Attempt, last: AgentResult[Patch]) -> Attempt:
        if stopped is not None:
            stopped.append(last.stop_reason)
        return attempt

    async def _feedback(tried: Attempt, reason: str) -> str:
        if tried.reason == NO_SOURCE_CHANGE:
            return _NO_CHANGE_NOTE
        redact = spawner.tracer.redact
        parts = [
            "Your last patch was rejected by the verifier. Your changes are still in the files: "
            "correct them with fs.edit or fs.write, then submit.",
            fenced("verdict", reason),
        ]
        if tried.diff:
            parts.append(f"What you changed:\n{fenced('diff', redact(tried.diff), limit=8_000)}")
        if output := await rejection_output(base, tried, runner):
            parts.append(f"What running it shows:\n{fenced('output', redact(output), limit=4_000)}")
        return "\n".join(parts)

    async def fix_one(hint: str) -> Attempt:
        if check:
            return await checked_by_caller(hint, check)
        return await checked_by_tests(hint)

    tried = await fan_out(fix_one, hints, max_parallel=max_parallel)
    return tuple(
        o.value
        if o.value is not None
        else Attempt(hint=hint, ok=False, reason=o.error or "cancelled")
        for hint, o in zip(hints, tried, strict=True)
    )
