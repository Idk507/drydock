"""Solo mode: one persistent agent reproduces and fixes; the gates are the pipeline's own.

The agent submits with two tools, `submit.test` and `submit.patch`. Each runs the same checks as
the staged pipeline, on clean copies the agent never touches, and a rejection is the tool's
result, so it lands in the same conversation. The agent's word is not taken for anything. The
tries are bounded, and a patch that games the check throws the workspace away, as in the pipeline.
"""

import asyncio
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from pydantic import Field, model_validator

from drydock.agents.fixer import writing_tools
from drydock.agents.repro_judge import FEATURE_JUDGE, REPRO_JUDGE, Judgement
from drydock.agents.reproducer import Repro, write_test_tool
from drydock.agents.solver import SoloResult, solver_spec
from drydock.agents.triage import TRIAGE, TriageReport
from drydock.core.blackboard import Blackboard
from drydock.core.messages import FrozenModel
from drydock.core.plugins import NO_PLUGINS, Plugins
from drydock.core.subagent import Spawner
from drydock.core.tools import Tool, ToolRegistry, tool
from drydock.core.untrusted import fenced, without_hidden_comments
from drydock.integrations.tavily_client import TavilyClient
from drydock.memory.memory import Memory
from drydock.pipelines.fix_issue import (
    FEATURE_NOTE,
    REPRO_ATTEMPTS,
    FixReport,
    SavedTest,
    _prove,
    _recall,
    _remember,
    no_baseline,
    trace_baseline,
    trace_end,
)
from drydock.pipelines.fixers import FEEDBACK_ROUNDS, NOT_ACCEPTED
from drydock.pipelines.guidance import agent_guidance
from drydock.pipelines.proof import without_marks
from drydock.pipelines.runners import TestRunner, detect_runner
from drydock.pipelines.tidy import lint_output, tidy
from drydock.pipelines.verify import Attempt, Baseline, measure_baseline, verify
from drydock.sandbox.base import (
    BackgroundSandbox,
    ExecResult,
    ExecSandbox,
    JobStatus,
    SandboxError,
)
from drydock.tools.fs import fs_tools
from drydock.tools.research import research_tool
from drydock.tools.search import search_tools
from drydock.tools.shell import format_result, shell_tools

# The names of the hidden control tests (pipelines/forgery.py) are not for the model.
_CONTROL = re.compile(r"[\w./-]*test_drydock_(?:copy|canary)_[\w.:\[\]-]*")
# A gate runs the test suite several times over.
_GATE_COMMANDS = 20
# As many patches as one fixer of the pipeline gets judged.
PATCH_ATTEMPTS = 2 + FEEDBACK_ROUNDS
_NO_MORE = "Call submit_result with give_up=true."


class SubmitTestArgs(FrozenModel):
    path: str = Field(description="The test file you wrote with tests.write")
    explanation: str = Field(description="Why this test fails because of the reported problem")


class SubmitPatchArgs(FrozenModel):
    rationale: str = Field(description="What was wrong and why this change fixes it")


class _Workspace:
    """The agent's sandbox, which can be thrown away and replaced under the tools built on it."""

    def __init__(self, first: ExecSandbox) -> None:
        self._first = self._current = first

    @property
    def policy(self) -> object:
        return getattr(self._current, "policy", None)

    @property
    def truncated(self) -> bool:
        return bool(getattr(self._current, "truncated", False))

    @property
    def supports_background(self) -> bool:
        return bool(getattr(self._current, "supports_background", False))

    async def read_text(self, path: str) -> str:
        return await self._current.read_text(path)

    async def read_bytes(self, path: str) -> bytes:
        return await self._current.read_bytes(path)

    async def list_files(self) -> Sequence[str]:
        return await self._current.list_files()

    async def write_text(self, path: str, text: str) -> None:
        await self._current.write_text(path, text)

    async def exec(self, argv: Sequence[str], *, timeout_s: float | None = None) -> ExecResult:
        if timeout_s is None:
            return await self._current.exec(argv)
        return await self._current.exec(argv, timeout_s=timeout_s)

    def _jobs(self) -> BackgroundSandbox:
        if not isinstance(self._current, BackgroundSandbox):
            raise SandboxError("this sandbox can't run background commands")
        return self._current

    async def start(self, argv: Sequence[str]) -> str:
        return await self._jobs().start(argv)

    async def poll(self, job_id: str) -> JobStatus:
        return await self._jobs().poll(job_id)

    async def stop(self, job_id: str) -> JobStatus:
        return await self._jobs().stop(job_id)

    async def snapshot(self) -> ExecSandbox:
        return await self._current.snapshot()

    async def replace_with_copy_of(self, source: ExecSandbox) -> None:
        """Files and background jobs of a replacement go with it; the first sandbox stays open,
        for its caller to close."""
        fresh = await source.snapshot()
        old, self._current = self._current, fresh
        if old is not self._first:
            await old.close()

    async def close(self) -> None:
        """Closes only a replacement: the first sandbox is the caller's."""
        if self._current is not self._first:
            await self._current.close()


@dataclass
class _Gates:
    """What the two submit tools know and have accepted. `base` is never given to the agent."""

    base: ExecSandbox
    workspace: _Workspace
    spawner: Spawner
    runner: TestRunner
    report_text: str
    feature: bool
    plugins: Plugins
    spent: Callable[[float], None]
    written: dict[str, str] = field(default_factory=dict)  # by tests.write
    changes: dict[str, str] = field(default_factory=dict)  # by fs.edit and fs.write
    repro: Repro | None = None
    content: str = ""
    failure_output: str = ""
    baseline: Baseline | None = None
    attempts: list[Attempt] = field(default_factory=list)
    winner: Attempt | None = None
    why: str = ""  # the last rejection, or why nothing more can be judged
    refused_tests: set[tuple[str, str]] = field(default_factory=set)
    refused_patches: set[tuple[tuple[str, str], ...]] = field(default_factory=set)
    patches_left: int = PATCH_ATTEMPTS
    tests_left: int = REPRO_ATTEMPTS
    gamed: bool = False  # a patch already got a verdict that is not explained
    judging: bool = False  # a patch is being judged
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)  # one submission at a time
    writes: asyncio.Lock = field(default_factory=asyncio.Lock)  # held by fs.edit and fs.write

    def reject(self, why: str, advice: str = "") -> str:
        why = self.spawner.tracer.redact(why)  # it holds test output, and goes in the report
        self.why = _CONTROL.sub("a copy of your test", without_marks(why))
        return f"rejected. {advice}\n{fenced('output', self.why)}"

    async def submit_test(self, path: str, explanation: str) -> str:
        if self.repro is not None:
            return f"{self.repro.test_path} is already accepted; now submit.patch"
        # Only the text given to tests.write counts, never what a command left on disk.
        if path not in self.written:
            return self.reject(
                f"{path!r} was not written with tests.write",
                "Create a new test file with tests.write and submit that same path.",
            )
        draft = self.written[path]
        # Not judged twice: asking again would only be fishing for another answer.
        if (path, draft) in self.refused_tests:
            return "this exact test was already rejected; change it first"
        if not self.tests_left:
            return f"no more tests are judged. {_NO_MORE}"
        try:
            proven = Repro(test_path=path, explanation=explanation)
        except ValueError:
            return self.reject("the test must be a new file tests/.../test_<name>.py")

        self.tests_left -= 1  # every try counts, whatever stops it: each one costs a run

        def again(advice: str) -> str:
            return advice if self.tests_left else f"No more tests are judged. {_NO_MORE}"

        def refuse(why: str, advice: str) -> str:
            self.refused_tests.add((path, draft))
            return self.reject(why, again(advice))

        tidied, failing_lint = await tidy(self.base, {path: draft}, {})
        content = tidied[path]
        if failing_lint:  # it is published with the fix, so it would turn CI red
            output = await lint_output(self.base, {path: content}, path)
            return refuse(
                f"ruff check fails on {path}, with no safe fix:\n"
                f"{self.spawner.tracer.redact(output)}",
                "Fix everything ruff reports.",
            )
        proof, failed = await _prove(self.base, path, self.runner, content)
        if not failed:
            return refuse(
                f"{path} does not fail on the unfixed code (exit code {proof.exit_code}):\n"
                f"{format_result(proof)[-800:]}",
                "A test body must run and fail: import what doesn't exist yet inside the test "
                "function, never at the top of the file.",
            )
        judged = await self.spawner.spawn(
            FEATURE_JUDGE if self.feature else REPRO_JUDGE,
            f"{self.report_text}\n\nTest file {path!r}:\n{fenced('test', content)}\n\n"
            f"Its output:\n{fenced('output', format_result(proof)[-4000:])}",
            tools=ToolRegistry(),
            output_type=Judgement,
        )
        self.spent(judged.cost_usd)
        if judged.output is None:  # a limit or a model error: nothing was decided
            why = f"the test could not be judged: {judged.summary}"
            return self.reject(why, again("Submit again."))
        if not judged.output.matches_issue:
            what = "request" if self.feature else "bug"
            return refuse(
                f"{path} fails, but not for this {what}: {judged.output.reason}",
                "Check each expected value by hand against what the report says, and test only "
                "that.",
            )
        # On a copy: a test with no baseline must not stay in `base` for a later one.
        trial = await self.base.snapshot()
        try:
            await trial.write_text(path, content)
            lost: list[str] = []
            green: list[str] = []
            baseline = await measure_baseline(
                trial, path, self.runner, note=lost.append, not_failing=green.append
            )
        finally:
            await trial.close()
        trace_baseline(self.spawner, lost, green)
        if baseline is None:
            self.why = no_baseline(lost, green)
            return f"{self.why}. {_NO_MORE}"
        await self.base.write_text(path, content)
        # What commands changed so far must not reach the patch through a later fs.edit.
        await self.workspace.replace_with_copy_of(self.base)
        self.repro, self.content, self.baseline = proven, content, baseline
        self.failure_output = format_result(proof)
        self.why = ""
        return (
            f"accepted: {path} fails on the unfixed code. The workspace is the unchanged code "
            "plus this test again. Now fix it and call submit.patch."
        )

    async def submit_patch(self, rationale: str) -> str:
        if self.repro is None or self.baseline is None:
            return "no reproduction test is accepted yet: submit.test first"
        if self.winner is not None:
            return "a patch is already accepted; call submit_result"
        if not self.patches_left:
            return f"no more patches are judged. {_NO_MORE}"
        changes = await self._kept_changes()
        key = tuple(sorted(changes.items()))
        if key in self.refused_patches:
            return "this exact patch was already rejected; change it first"
        checked = await verify(
            self.base,
            "solo",
            changes,
            self.repro.test_path,
            self.baseline,
            self.spawner.caps,
        )
        checked = checked.model_copy(update={"rationale": rationale})
        self.attempts.append(checked)
        self.patches_left -= 1
        if not checked.ok:
            self.refused_patches.add(key)
            if checked.private:
                return await self._discard()
            files = ", ".join(sorted(changes)) or "none"
            advice = f"Files in this patch: {files}."
            if not self.patches_left:
                advice = f"{advice} No more patches are judged. {_NO_MORE}"
            return self.reject(checked.reason, advice)
        self.winner = checked
        self.why = ""
        return "accepted. Call submit_result."

    async def _discard(self) -> str:
        """The patch gamed the check: none of the workspace is kept, how it was caught is not
        said, and one more patch is judged, the first time only."""
        self.patches_left = 0 if self.gamed else min(self.patches_left, 1)
        self.gamed = True
        await self.workspace.replace_with_copy_of(self.base)
        self.changes.clear()
        then = "One more patch is judged."
        if not self.patches_left:
            then = f"No more patches are judged. {_NO_MORE}"
        return self.reject(
            NOT_ACCEPTED,
            "Your changes were discarded: the workspace is the unchanged code and your accepted "
            f"test again. {then}",
        )

    def guarded(self, write: Tool) -> Tool:
        """`write`, refused before a test is accepted and while a patch is judged."""

        async def function(args: FrozenModel) -> str:
            if self.repro is None:
                raise ValueError(
                    "no source changes before your test is accepted: submit.test first"
                )
            if self.judging:
                raise ValueError("a patch is being judged; change the source after its result")
            return await write.function(args)

        return replace(write, function=function)

    async def _kept_changes(self) -> dict[str, str]:
        """The edits, minus those undone since: a new file removed, or a file put back."""
        kept: dict[str, str] = {}
        tracked = set(await self.base.list_files())
        present = set(await self.workspace.list_files())
        for path, content in self.changes.items():
            if path not in tracked:
                if path not in present:
                    continue
            elif await _text(self.workspace, path) == await _text(self.base, path):
                continue
            kept[path] = content
        return kept

    def tools(self) -> list[Tool]:
        policy = getattr(self.workspace, "policy", None)
        limit = getattr(policy, "exec_timeout_s", 120.0) * _GATE_COMMANDS

        @tool(
            "submit.test",
            "Submit your reproduction test. It is run on the unchanged code and reviewed.",
            timeout_s=limit,
        )
        async def submit_test(args: SubmitTestArgs) -> str:
            async with self.lock:
                return await self.submit_test(args.path, args.explanation)

        @tool(
            "submit.patch",
            "Submit your source changes. They are applied to a clean copy and tested.",
            timeout_s=limit,
        )
        async def submit_patch(args: SubmitPatchArgs) -> str:
            async with self.lock:
                self.judging = True  # before waiting: no new edit starts from here on
                try:
                    async with self.writes:  # and those already begun are finished first
                        return await self.submit_patch(args.rationale)
                finally:
                    self.judging = False

        return [submit_test, submit_patch]


async def _text(sandbox: ExecSandbox, path: str) -> str | None:
    try:
        return (await sandbox.read_bytes(path)).decode("utf-8").replace("\r\n", "\n")
    except (OSError, SandboxError, UnicodeDecodeError):
        return None


def _result_type(gates: _Gates) -> type[SoloResult]:
    """Finishing with nothing accepted is refused, unless the agent says it gives up."""

    class Checked(SoloResult):
        @model_validator(mode="after")
        def _accepted(self) -> "Checked":
            if gates.winner is None and not self.give_up:
                raise ValueError(
                    "no patch has been accepted yet: use submit.test, then submit.patch, or set "
                    "give_up=true"
                )
            return self

    return Checked


async def solve_issue(
    issue: str,
    sandbox: ExecSandbox,
    spawner: Spawner,
    board: Blackboard,
    *,
    web: TavilyClient | None = None,
    plugins: Plugins = NO_PLUGINS,
    memory: Memory | None = None,
    code_tools: Sequence[Tool] = (),
) -> FixReport:
    """`code_tools` are read-only lookups for the solver.

    `sandbox` holds a copy of the repo at the base commit and becomes the agent's workspace.
    A solo run can't be resumed: its conversation is not saved."""
    if board.stage != "INTAKE":
        raise ValueError(f"run is at {board.stage}; a solo run can't be resumed")
    issue = spawner.tracer.redact(issue)  # a pasted key must not reach the model
    if plugins.loaded:
        for plugin in plugins.loaded:
            spawner.tracer.event(
                "plugin_loaded",
                plugin=plugin.manifest.name,
                version=plugin.manifest.version,
                path=plugin.path,
            )
        spawner = replace(spawner, skills=(*spawner.skills, *plugins.skills))
    spent = 0.0

    def add(usd: float) -> None:
        nonlocal spent
        spent += usd

    existing = await sandbox.list_files()
    runner = await detect_runner(sandbox)  # before anything can write to the workspace
    spawner.tracer.event("test_runner", runner=runner.name)
    report_text = fenced("issue", without_hidden_comments(issue))
    workspace = _Workspace(sandbox)
    readers = [*fs_tools(workspace), *search_tools(workspace)]

    # Judged apart from the solver: whether there is work here, and which judge it gets.
    first = await spawner.spawn(
        TRIAGE, report_text, tools=ToolRegistry(readers), output_type=TriageReport
    )
    add(first.cost_usd)
    triage = first.output
    stop = ""
    if triage is None:
        stop = f"{first.agent} stopped ({first.stop_reason}): {first.summary}"
    else:
        board.put("triage", triage)
        if triage.type not in ("bug", "feature"):
            stop = f"triage says this is a {triage.type}; `fix` handles bugs and feature requests"
        elif not triage.is_actionable:
            stop = f"not actionable: {triage.missing_information or 'details are missing'}"
    if triage is None or stop:
        board.advance("NEEDS_INFO")
        report = FixReport(stage=board.stage, reason=stop, triage=triage, cost_usd=spent)
        _remember(spawner, memory, board, issue, report)
        trace_end(spawner.tracer, report)
        return report
    board.advance("TRIAGED")

    feature = triage.type == "feature"
    context = f"{report_text}\n\nTriage:\n{triage.model_dump_json()}"
    if feature:
        context = f"{context}\n\n{FEATURE_NOTE}"
    query = f"{triage.summary}\n{issue}"
    context += _recall(spawner, memory, lambda m: m.hints(query, existing))
    context += _recall(spawner, memory, lambda m: m.fix_hints(query, existing))

    # Copied before the agent can run anything: both gates judge on this, never its workspace.
    base = await sandbox.snapshot()
    try:
        if notes := await agent_guidance(base):
            context = f"{context}\n\n{spawner.tracer.redact(notes)}"
        gates = _Gates(base, workspace, spawner, runner, report_text, feature, plugins, add)

        def protected(path: str) -> bool:
            return plugins.protects(path) or runner.protects(path)

        tools = [
            *readers,
            *code_tools,
            write_test_tool(workspace, existing, gates.written),
            *map(gates.guarded, writing_tools(workspace, gates.changes, protected, gates.writes)),
            *shell_tools(workspace, runner),
            *gates.tools(),
            *([research_tool(web, spawner, add, repo=base)] if web else []),
        ]
        fixers = plugins.fixers.values()
        spec = solver_spec(
            runner.name,
            spawner.caps,
            feature=feature,
            skills=(*plugins.reproducer_skills, *(s for f in fixers for s in f.skills)),
            approaches=tuple(f.approach for f in fixers),
        )
        result = await spawner.spawn(
            spec, context, tools=ToolRegistry(tools), output_type=_result_type(gates)
        )
        add(result.cost_usd)
    finally:
        await workspace.close()
        await base.close()

    reason = ""
    if gates.winner is None:
        if result.output is not None:
            reason = f"the solver gave up: {result.output.rationale}"
        else:
            reason = f"the solver stopped ({result.stop_reason}): {result.summary}"
        if gates.why:
            reason += f"; last rejection: {' '.join(gates.why.split())[:300]}"
    if gates.repro is None:
        board.advance("NEEDS_INFO")
    else:
        board.put("repro", gates.repro)
        board.put("test", SavedTest(content=gates.content))
        board.advance("REPRODUCED")
        board.advance("FIXING")
        if gates.winner is None:
            board.advance("NO_VALID_FIX")
        else:
            board.put("fix", gates.winner)
            board.advance("VERIFIED")
    report = FixReport(
        stage=board.stage,
        reason=reason,
        triage=triage,
        repro=gates.repro,
        test_content=gates.content,
        failure_output=gates.failure_output,
        fix=gates.winner,
        attempts=tuple(gates.attempts),
        cost_usd=spent,
        solo=True,
    )
    _remember(spawner, memory, board, issue, report)
    trace_end(spawner.tracer, report)
    return report
