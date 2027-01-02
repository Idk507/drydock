"""The existing eval cases as the gate's case runner: seeded bugs for fixers and reproducers,
review cases for reviewers. Each run reads back from the trace what its agents were given."""

from collections.abc import Sequence
from itertools import count
from pathlib import Path

from drydock.config import Settings
from drydock.core.hooks import default_hooks
from drydock.core.learned import Learned, Role
from drydock.core.subagent import MeteredSpawner
from drydock.core.trace import Tracer, read_trace
from drydock.eval.review_cases import REVIEW_CASES
from drydock.eval.review_run import evaluate_reviews
from drydock.eval.run import SandboxFactory, evaluate
from drydock.eval.seeded_bugs import CASES
from drydock.improve.gate import CaseOutcome, CaseRunner
from drydock.llm.client import LLMClient

_BUGS = {f"fix:{case.name}": case for case in CASES}
_REVIEWS = {f"review:{case.name}": case for case in REVIEW_CASES}


def cases_for(roles: Sequence[Role], only: Sequence[str] = ()) -> tuple[str, ...]:
    """The cases that judge a skill for `roles`, or those of them named in `only`."""
    wanted: list[str] = []
    groups: list[dict[str, object]] = []
    if {"fixer", "reproducer"} & set(roles):
        groups.append(dict(_BUGS))
    if "reviewer" in roles:
        groups.append(dict(_REVIEWS))
    known = {name for group in groups for name in group}
    if unknown := sorted(set(only) - known):
        raise ValueError(f"no such case for this skill: {', '.join(unknown)}")
    for group in groups:
        chosen = [name for name in group if not only or name in only]
        if not chosen:
            raise ValueError("--case leaves one kind of agent with no case to be judged on")
        reviews = [_REVIEWS[name] for name in chosen if name in _REVIEWS]
        if reviews and all(case.defect_line is None for case in reviews):
            raise ValueError("--case needs a review case with a planted defect: sound ones alone")
        wanted += chosen
    return tuple(wanted)


def case_runner(
    client: LLMClient,
    tracer: Tracer,
    settings: Settings,
    create: SandboxFactory,
    workdir: Path,
) -> CaseRunner:
    numbers = count()

    async def run(name: str, learned: Learned, max_tokens: int) -> CaseOutcome:
        assert tracer.path is not None  # what an agent was given is read from the trace
        folder = workdir / str(next(numbers))  # a rerun must not find the last run's files
        before = len(read_trace(tracer.path)) if tracer.path.is_file() else 0
        spawner = MeteredSpawner(
            client,
            tracer,
            hooks=default_hooks(tracer),
            caps=settings.caps(),
            learned=learned,
            max_usd=settings.run_max_usd,
            max_seconds=settings.run_max_minutes * 60,
            max_tokens=min(max_tokens, settings.run_max_tokens),
        )
        if name in _BUGS:
            [fixed] = await evaluate(
                [_BUGS[name]], create, spawner, folder / "runs", folder / "repos"
            )
            passed, tokens, reason = fixed.resolved, fixed.tokens, fixed.reason
            important = False
            broke = fixed.stage == "ERROR" or reason.startswith("the hidden check could not run")
        else:
            [found] = await evaluate_reviews(
                [_REVIEWS[name]],
                create,
                spawner,
                folder,
                max_seconds=spawner.max_seconds,
                max_tokens=spawner.max_tokens,
                max_usd=spawner.max_usd,
            )
            caught = found.caught or not found.planted
            passed = found.complete and caught and not found.false_alarms
            tokens, reason = found.tokens, found.reason
            important, broke = found.important, False
        events = read_trace(tracer.path)[before:] if tracer.path.is_file() else []
        # A model that fails ends an agent, not the run, so the trace has to be asked.
        broke = broke or any(
            e["kind"] == "agent_end" and e.get("stop_reason") == "error" for e in events
        )
        return CaseOutcome(
            passed=passed,
            errored=broke and not passed,
            important=important,
            tokens=tokens,
            reason=tracer.redact(reason)[:300],
            injected=tuple(
                (str(e["agent"]), str(e["skill"]), str(e["digest"]))
                for e in events
                if e["kind"] == "skill_injected"
            ),
            cut=any(
                e["kind"] == "agent_refused"
                or (e["kind"] == "agent_end" and e.get("stop_reason") == "budget")
                for e in events
            ),
        )

    return run
