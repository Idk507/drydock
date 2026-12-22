"""PR -> policy from its base commit -> path and size rules -> (maybe) a model -> a check run.

Fails closed: anything missing, unreadable, changed under us or broken means a human is needed.
"""

from collections.abc import Callable

from drydock.agents.approvals import (
    APPROVALS,
    POLICY_PATH,
    Assessment,
    Policy,
    PolicyError,
    parse_policy,
    rule_reasons,
)
from drydock.core.messages import FrozenModel
from drydock.core.subagent import Spawner
from drydock.core.tools import ToolRegistry
from drydock.core.trace import redact
from drydock.core.untrusted import MAX_CHARS, fenced, visible
from drydock.integrations.github_api import GitHub, GitHubError, PullFacts
from drydock.integrations.safe_text import safe_markdown

CHECK_NAME = "Drydock Approvals (observe)"
MAX_REASONS = 30
MAX_REASON_CHARS = 300


class Decision(FrozenModel):
    number: int
    head_sha: str
    base_sha: str
    needs_human: bool
    reasons: tuple[str, ...] = ()
    cost_usd: float = 0.0

    @property
    def title(self) -> str:
        if self.needs_human:
            return "Needs human review"
        return "The policy would not require human review"


async def assess_pull(
    hub: GitHub,
    number: int,
    spawner: Callable[[], Spawner] | None = None,
    *,
    secrets: tuple[str, ...] = (),
) -> Decision:
    """`spawner` is only called if the policy asks for a model and the rules pass. Raises
    `GitHubError` only if the PR itself can't be read, as there is then nothing to report on."""
    pull = await hub.pull_facts(number)
    reasons: list[str] = []
    cost = 0.0

    # Another branch's policy may be anyone's: only the default branch's rules are trusted.
    if pull.base_ref != pull.default_branch:
        reasons.append(f"the PR targets {pull.base_ref!r}, not the default branch")
    policy: Policy | None = None
    try:
        text = await hub.file_at(POLICY_PATH, pull.base_sha)
        if text is None:
            reasons.append(f"there is no {POLICY_PATH} on the base commit")
        else:
            policy = parse_policy(text)
    except GitHubError as error:
        reasons.append(f"the policy could not be read: {error}")
    except PolicyError as error:
        reasons.append(f"the policy is invalid: {error}")

    diff = ""
    try:
        files = await hub.pull_files(number)
        diff = await hub.pull_diff(number)
        # The list and the diff are of the PR as it is now, which may no longer be `pull`.
        if await hub.pull_facts(number) != pull:
            reasons.append("the pull request changed while it was being read")
        reasons += rule_reasons(pull, policy, files, diff)
    except GitHubError as error:
        reasons.append(f"the changes could not be read: {error}")

    if not reasons and policy is not None and policy.model_review:
        more, cost = await _ask_model(pull, diff, spawner, secrets)
        reasons += more

    return Decision(
        number=number,
        head_sha=pull.head_sha,
        base_sha=pull.base_sha,
        needs_human=bool(reasons),
        reasons=tuple(reasons),
        cost_usd=cost,
    )


async def _ask_model(
    pull: PullFacts, diff: str, spawner: Callable[[], Spawner] | None, secrets: tuple[str, ...]
) -> tuple[list[str], float]:
    """Reasons to add. It has no way to take one away."""
    if spawner is None:
        return ["the policy asks for a model review and none is available"], 0.0
    shown = redact(diff, secrets)
    if len(visible(shown)) > MAX_CHARS:
        return ["the diff is too long for the model to see all of it"], 0.0
    task = f"Title:\n{fenced('title', pull.title)}\n\nThe change:\n{fenced('diff', shown)}"
    try:
        result = await spawner().spawn(
            APPROVALS, task, tools=ToolRegistry([]), output_type=Assessment
        )
    except Exception as error:  # whatever went wrong, the answer is "a human"
        return [f"the model review failed ({type(error).__name__})"], 0.0
    if result.output is None:
        return [f"the model review did not finish ({result.stop_reason})"], result.cost_usd
    if not result.output.needs_human:
        return [], result.cost_usd
    said = [f"model: {reason}" for reason in result.output.reasons]
    return said or ["model: a human should look"], result.cost_usd


def render(decision: Decision, secrets: tuple[str, ...] = ()) -> str:
    """The check run's summary. Reasons hold file names and model prose, so they go in one code
    block, a line each, where nothing renders."""
    lines = [
        "Observe mode: this is a report. Drydock has not approved or merged anything.",
        "",
        f"**{decision.title}**",
        f"Head `{decision.head_sha[:12]}`, policy read from base `{decision.base_sha[:12]}`.",
    ]
    if decision.reasons:
        shown = [
            "- " + " ".join(visible(reason).split()).replace("`", "'")[:MAX_REASON_CHARS]
            for reason in decision.reasons[:MAX_REASONS]
        ]
        if (hidden := len(decision.reasons) - MAX_REASONS) > 0:
            shown.append(f"- and {hidden} more")
        lines += ["", "```text", *shown, "```"]
    return safe_markdown("\n".join(lines), secrets)


async def report_check(
    hub: GitHub, decision: Decision, secrets: tuple[str, ...] = ()
) -> str | None:
    """Create the check run. Returns why not, if this token isn't allowed to."""
    try:
        await hub.create_check_run(
            name=CHECK_NAME,
            head_sha=decision.head_sha,
            title=decision.title,
            summary=render(decision, secrets),
        )
    except GitHubError as error:
        if error.status not in (403, 404):
            raise
        return (
            "no check run was created. Only a GitHub App token can create one (in Actions, "
            "GITHUB_TOKEN with `checks: write`); personal access tokens can't. "
            f"{redact(str(error), secrets)}"
        )
    return None
