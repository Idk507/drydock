"""Run several fixers side by side, each in its own copy, and check what each one changed."""

from collections.abc import Awaitable, Callable, Mapping, Sequence

from drydock.agents.fixer import Patch, fixer_spec, writing_tools
from drydock.core.agent import AgentSpec
from drydock.core.fanout import fan_out
from drydock.core.plugins import NO_PLUGINS, Plugins
from drydock.core.subagent import Spawner
from drydock.core.tools import Tool, ToolRegistry
from drydock.pipelines.guidance import agent_guidance
from drydock.pipelines.runners import get_runner
from drydock.pipelines.verify import Attempt, Baseline, verify
from drydock.sandbox.base import ExecSandbox
from drydock.tools.fs import fs_tools
from drydock.tools.search import search_tools
from drydock.tools.shell import shell_tools

_NO_CHANGE_NOTE = (
    "Note: you already tried this once and submitted, but no file was changed. Only changes made "
    "with fs.edit or fs.write are kept: make the fix with one of them before you submit."
)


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
    """One attempt per hint, in order. `base` holds the unfixed code and the failing tests.
    With `guidance`, fixers also see its CLAUDE.md / AGENTS.md: pass False unless `base` is a
    commit the user trusts enough to take advice from."""
    runner = get_runner(baseline.runner)
    if guidance and (notes := await agent_guidance(base)):
        task = f"{task}\n\n{spawner.tracer.redact(notes)}"

    def protected(path: str) -> bool:
        return plugins.protects(path) or runner.protects(path)

    async def fix_one(hint: str) -> Attempt:
        workspace = await base.snapshot()
        try:
            changes: dict[str, str] = {}
            tools = [
                *fs_tools(workspace),
                *search_tools(workspace),
                *writing_tools(workspace, changes, protected),
                *shell_tools(workspace, runner),
                *extra_tools,
            ]
            added = plugins.fixers.get(hint)
            if spec_for:
                spec = spec_for(hint)
            elif added:
                spec = fixer_spec(hint, added.approach, added.skills, feature=feature)
            else:
                spec = fixer_spec(hint, feature=feature)
            registry = ToolRegistry(tools)
            result = await spawner.spawn(spec, task, tools=registry, output_type=Patch)
            spent(result.cost_usd)  # counted even if checking the patch fails
            # "Done" with nothing written: one more try. A fixer stopped by a limit or a model
            # error has no output, so it is not asked again.
            if result.output is not None and not changes:
                spawner.tracer.event("fixer_retry", agent=spec.name, reason="no file was changed")
                again = f"{task}\n\n{_NO_CHANGE_NOTE}"
                result = await spawner.spawn(spec, again, tools=registry, output_type=Patch)
                spent(result.cost_usd)
            if stopped is not None:
                stopped.append(result.stop_reason)
        finally:
            await workspace.close()
        # A fixer that ran out of turns may still have a good patch.
        if check:  # a task with no failing test to judge by
            checked = await check(hint, changes)
        else:
            checked = await verify(base, hint, changes, test_paths, baseline, spawner.caps)
        why = result.output.rationale if result.output else result.summary
        return checked.model_copy(update={"rationale": why})

    tried = await fan_out(fix_one, hints, max_parallel=max_parallel)
    return tuple(
        o.value
        if o.value is not None
        else Attempt(hint=hint, ok=False, reason=o.error or "cancelled")
        for hint, o in zip(hints, tried, strict=True)
    )
