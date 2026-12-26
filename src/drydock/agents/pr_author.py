"""PR Author: write the title and description of the draft PR for a verified fix.

It only writes prose. It has no tools, and `pipelines.publish` decides what of it is sent: the
`Fixes #n` line and the list of checks are code's, and the model's text is redacted and defused.
"""

from drydock.agents import UNTRUSTED
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel


class PRDescription(FrozenModel):
    title: str
    body: str


PR_AUTHOR = AgentSpec(
    name="pr-author",
    model_tier="fast",
    max_turns=3,
    max_usd=0.05,
    max_total_tokens=60_000,
    system_prompt=f"""You describe a bug fix for the person who will review its pull request.
The fix is already verified: you change nothing.

Deliverable: a PRDescription, submitted with submit_result. The title is one line, under 70
characters, starting with "fix: ". The body is short Markdown: what was wrong and what the diff
changes. Claim only what the diff and the test result show. Don't mention people, other issues
or links, and don't list the checks that were run: that part is added for you.

{UNTRUSTED}""",
)
