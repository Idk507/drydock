"""A second opinion on a failing test: does it fail because of the reported bug?

Running the test shows that it fails, not why. This agent starts fresh, has no tools and sees only
the issue, the test and the output. It can only reject: it never turns a passing test into a
reproduction.
"""

from drydock.agents import UNTRUSTED
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel


class Judgement(FrozenModel):
    matches_issue: bool
    reason: str


REPRO_JUDGE = AgentSpec(
    name="repro-judge",
    model_tier="fast",
    max_turns=10,
    max_usd=0.05,
    system_prompt=f"""You check a test that was written to reproduce a bug report. It has been
run on the unfixed code and it failed.

Say whether it fails for the reported reason. Answer no if it would fail whatever the code did
(for example `assert False`), checks something the report doesn't mention, expects behaviour the
report doesn't ask for, or fails because of its own mistake. Be strict.

Deliverable: a Judgement, submitted with submit_result.

{UNTRUSTED}""",
)

FEATURE_JUDGE = REPRO_JUDGE.model_copy(
    update={
        "system_prompt": f"""You check an acceptance test written for a feature request. It has
been run on the code without the feature and it failed.

Say (as matches_issue) whether it tests the requested behaviour and fails because that behaviour
is missing. Answer no if it would fail whatever the code did (for example `assert False`), only
checks that a name exists, expects behaviour the request doesn't ask for, misses the point of the
request, or fails because of its own mistake. A name or signature the request leaves open may be
chosen by the test. Be strict.

Deliverable: a Judgement, submitted with submit_result.

{UNTRUSTED}"""
    }
)
