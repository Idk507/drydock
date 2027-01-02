"""Solo mode's one agent: it explores, writes the reproduction test and fixes, in one go.

The prompt says where it is and what counts as done, not how to get there. What it submits is
judged by code in `pipelines/solo.py`, the same gates as the staged pipeline.
"""

from pydantic import Field

from drydock.agents import UNTRUSTED
from drydock.agents.reproducer import repro_skill
from drydock.core.agent import AgentSpec
from drydock.core.caps import Caps
from drydock.core.messages import FrozenModel


class SoloResult(FrozenModel):
    rationale: str = Field(description="What was wrong and what you changed, or why you stop")
    give_up: bool = Field(
        default=False, description="True only if you can't get a test and a patch accepted"
    )


def solver_spec(
    runner: str,
    caps: Caps,
    *,
    feature: bool,
    skills: tuple[str, ...] = (),
    approaches: tuple[str, ...] = (),
) -> AgentSpec:
    """`approaches` are the ones plugins give their fixers."""
    kind = "feature request" if feature else "bug report"
    fails = "because the requested behaviour is missing" if feature else "for the reported reason"
    added = "".join(f"\nApproach from a plugin: {approach}\n" for approach in approaches)
    return AgentSpec(
        name="solver",
        model_tier="strong",
        # Ceilings against a runaway; the run's own budget is the real limit.
        max_turns=200,
        max_total_tokens=5_000_000,
        max_output_tokens=32_000,
        max_output_ceiling=64_000,
        max_usd=10.0,
        skills=tuple(
            dict.fromkeys((repro_skill(runner), "read-stack-trace", "minimal-diff", *skills))
        ),
        system_prompt=f"""You resolve one {kind} about the repository in your workspace: a sandboxed
copy with no network. Commands run without a shell (no pipes or &&). Tests run with {runner}.

Done means two things are accepted:
1. submit.test: a new test file, written with tests.write, that fails on the unchanged code
{fails}. It is run on a clean copy, not your workspace, and can't change once accepted.
2. submit.patch: your source changes. Only what you wrote with fs.edit or fs.write is kept, and it
is applied to a clean copy. Your test must pass, every test that passed before must still pass,
the change is at most {caps.patch_max_files} files and {caps.patch_max_lines} lines, and tests and
test configuration can't be changed.
fs.edit and fs.write are refused until your test is accepted. The workspace is then the unchanged
code plus your test again: what commands changed before that is gone.
Implement the reported behaviour generally; do not special-case your test.
A rejection says why: correct it and submit again. Only a few tests and patches are judged, so
check each before you submit it. Then call submit_result. How you get there is up to you.
{added}
{UNTRUSTED}""",
    )
