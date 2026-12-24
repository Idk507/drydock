"""Run several fixers side by side, each in its own copy, and check what each one changed."""

from collections.abc import Callable, Sequence

from drydock.agents.fixer import Patch, edit_file_tool, fixer_spec, write_file_tool
from drydock.core.fanout import fan_out
from drydock.core.plugins import NO_PLUGINS, Plugins
from drydock.core.subagent import Spawner
from drydock.core.tools import Tool, ToolRegistry
from drydock.pipelines.verify import Attempt, Baseline, verify
from drydock.sandbox.base import ExecSandbox
from drydock.tools.fs import fs_tools
from drydock.tools.search import search_tools
from drydock.tools.shell import shell_tools


async def run_fixers(
    base: ExecSandbox,
    spawner: Spawner,
    task: str,
    baseline: Baseline,
    test_paths: Sequence[str],
    *,
    hints: Sequence[str],
    max_parallel: int,
    spent: Callable[[float], None],
    extra_tools: Sequence[Tool] = (),
    stopped: list[str] | None = None,
    plugins: Plugins = NO_PLUGINS,
) -> tuple[Attempt, ...]:
    """One attempt per hint, in order. `base` holds the unfixed code and the failing tests."""

    async def fix_one(hint: str) -> Attempt:
        workspace = await base.snapshot()
        try:
            changes: dict[str, str] = {}
            tools = [
                *fs_tools(workspace),
                *search_tools(workspace),
                edit_file_tool(workspace, changes, plugins.protects),
                write_file_tool(workspace, changes, plugins.protects),
                *shell_tools(workspace),
                *extra_tools,
            ]
            added = plugins.fixers.get(hint)
            spec = fixer_spec(hint, added.approach, added.skills) if added else fixer_spec(hint)
            result = await spawner.spawn(spec, task, tools=ToolRegistry(tools), output_type=Patch)
            spent(result.cost_usd)  # counted even if checking the patch fails
            if stopped is not None:
                stopped.append(result.stop_reason)
        finally:
            await workspace.close()
        # A fixer that ran out of turns may still have a good patch.
        checked = await verify(base, hint, changes, test_paths, baseline)
        why = result.output.rationale if result.output else result.summary
        return checked.model_copy(update={"rationale": why})

    tried = await fan_out(fix_one, hints, max_parallel=max_parallel)
    return tuple(
        o.value
        if o.value is not None
        else Attempt(hint=hint, ok=False, reason=o.error or "cancelled")
        for hint, o in zip(hints, tried, strict=True)
    )
