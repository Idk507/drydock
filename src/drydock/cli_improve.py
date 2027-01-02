"""`drydock improve`: learn from feedback on one target repository."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer
from pydantic import SecretStr, ValidationError

from drydock.cli_memory import BROKEN, PR_URL, fail, open_command, printable
from drydock.config import ConfigError, Settings
from drydock.core.learned import Learned
from drydock.core.skills import parse_skill
from drydock.core.trace import Tracer, new_run_id, redact
from drydock.improve.cases import case_runner, cases_for
from drydock.improve.collect import (
    Signal,
    patch_signals,
    pr_signals,
    read_signals,
    repo_runs,
    save_signals,
)
from drydock.improve.folder import check_outside, load_learned, repo_data
from drydock.improve.gate import CaseOutcome, GateResult, run_gate
from drydock.improve.proposal import (
    ROLES,
    Proposal,
    affected_roles,
    load_proposal,
    new_proposal,
    proposal_path,
    save_proposal,
    static_problems,
)
from drydock.integrations.github_api import GitHub, GitHubError
from drydock.llm.client import LLMError
from drydock.llm.factory import create_client
from drydock.memory.memory import Memory
from drydock.sandbox.base import ExecSandbox, SandboxError
from drydock.sandbox.policy import SandboxPolicy
from drydock.sandbox.select import create_sandbox

# Ten planted bugs took 0.9M to 1.2M tokens in one pass, and the gate runs them twice.
MAX_TOKENS = 4_000_000

RepoOption = Annotated[Path, typer.Option("--repo", help="The target repository")]

improve_app = typer.Typer(
    no_args_is_help=True, help="Learn from feedback on a repository: signals and learned skills."
)


def register_improve(app: typer.Typer) -> None:
    app.add_typer(improve_app, name="improve")


def _open(repo: Path) -> tuple[Memory, Settings, tuple[str, ...]]:
    """Refuses, before anything is read, a data folder the target repository could have made."""
    memory, settings, secrets = open_command(repo)
    try:
        check_outside(settings.runs_dir, repo, memory.repo)
    except (OSError, ValueError) as error:
        fail(printable(redact(str(error), secrets)))
    return memory, settings, secrets


def _ours(url: str, key: str) -> bool:
    """A PR of the repository `key` names. A checkout with no GitHub remote takes any."""
    match = PR_URL.fullmatch(url)
    return match is not None and (Path(key).is_absolute() or match[1].lower() == key.lower())


@improve_app.command()
def collect(
    repo: RepoOption = Path(),
    pr: Annotated[
        list[str] | None, typer.Option("--pr", help="Also read this PR's URL (repeatable)")
    ] = None,
) -> None:
    """Gather signals: trusted comments and outcomes of Drydock's PRs on this repository, and
    patches the gates rejected. No model is called."""
    memory, settings, secrets = _open(repo)
    key = memory.repo
    try:
        records = memory.store.all(key)
        runs = repo_runs(settings.runs_dir, key, (r.run_id for r in records if r.run_id))
    except BROKEN as error:
        fail(f"can't read earlier runs: {error}")
    urls: dict[str, str] = {}  # PR -> the run it came from
    for record in records:
        for url in (*record.earlier_prs, record.pr_url):
            if url:
                urls.setdefault(url, record.run_id)
    for run in runs:
        for url in run.pr_urls:
            urls[url] = run.run_id
    # A trace or a memory record is no better a source of URLs than --pr is.
    for url in [url for url in urls if not _ours(url, key)]:
        typer.echo(printable(f"Warning: not a pull request of this repository: {url}"), err=True)
        del urls[url]
    for url in pr or ():
        if not _ours(url, key):
            fail(f"not a pull request of this repository: {url}")
        urls.setdefault(url, "")
    found, failed = asyncio.run(_read_prs(urls, settings.github_token, secrets))
    found += [s for run in runs for s in patch_signals(run, secrets=secrets)]
    folder = repo_data(settings.runs_dir, key)
    try:
        total, new = save_signals(folder, settings.runs_dir, found)
        signals = read_signals(folder)
    except (OSError, ValueError) as error:
        fail(f"can't save the signals: {error}")
    for signal in signals:
        typer.echo(_line(signal))
    typer.echo(f"{total} signals, {new} new, in {folder}")
    if failed:
        raise typer.Exit(1)


@improve_app.command()
def draft(
    skill: Annotated[Path, typer.Argument(help="A skill file, outside the target repository")],
    for_role: Annotated[
        list[str], typer.Option("--for", help="fixer, reviewer or reproducer (repeatable)")
    ],
    repo: RepoOption = Path(),
    why: Annotated[str, typer.Option(help="The feedback it answers")] = "",
    signal: Annotated[
        list[str] | None, typer.Option("--signal", help="A signal id (repeatable)")
    ] = None,
) -> None:
    """Make a proposal from a skill you wrote, for `improve eval`. Nothing is applied."""
    memory, settings, secrets = _open(repo)
    if unknown := sorted(set(for_role) - set(ROLES)):
        fail(f"--for must be fixer, reviewer or reproducer, not {', '.join(unknown)}")
    try:
        if skill.resolve().is_relative_to(repo.resolve()):
            fail("the skill file is inside the target repository, which is not trusted")
        proposal = new_proposal(
            repo=memory.repo,
            skill=parse_skill(skill),
            roles=tuple(role for role in ROLES if role in for_role),
            why=redact(why, secrets),
            signals=tuple(signal or ()),
        )
        path = save_proposal(repo_data(settings.runs_dir, memory.repo), proposal)
    except (OSError, ValueError) as error:
        fail(printable(redact(str(error), secrets)))
    typer.echo(f"proposal {proposal.id} saved to {path}")


@improve_app.command(name="eval")
def eval_proposal(
    proposal_id: Annotated[str, typer.Argument(metavar="PROPOSAL", help="A proposal id")],
    repo: RepoOption = Path(),
    max_tokens: Annotated[
        int, typer.Option(min=1, help="Most tokens the whole evaluation may use")
    ] = MAX_TOKENS,
    case: Annotated[
        list[str] | None,
        typer.Option("--case", help="Only these, such as fix:pagination (repeatable)"),
    ] = None,
    image: Annotated[str, typer.Option(help="Sandbox image")] = "drydock-sandbox",
) -> None:
    """Compare the current learned skills with a proposal on the eval cases. Calls your model
    many times. It blocks or passes a proposal and never applies one."""
    memory, settings, secrets = _open(repo)
    data = repo_data(settings.runs_dir, memory.repo)
    try:
        proposal = load_proposal(data, proposal_id)
        current = load_learned(settings.runs_dir, repo, memory.repo)
        cases = cases_for(affected_roles(current, proposal), case or ())
        result_path = proposal_path(data, proposal.id, result=True)
    except (OSError, ValueError) as error:
        fail(printable(redact(str(error), secrets)))
    try:
        if static_problems(proposal, current):  # no model, no key, no sandbox
            result = asyncio.run(
                run_gate(proposal, current, cases, _no_case, max_tokens=max_tokens)
            )
        else:
            result = asyncio.run(
                _evaluate(proposal, current, cases, settings, secrets, image, max_tokens)
            )
        result_path.write_text(result.model_dump_json(indent=2), encoding="utf-8", errors="replace")
    except (ConfigError, ValidationError, LLMError, SandboxError, OSError, ValueError) as error:
        fail(printable(redact(str(error), secrets)))
    _show(proposal, result, result_path)
    if result.verdict != "passed":
        raise typer.Exit(1)


async def _no_case(*args: object) -> CaseOutcome:
    raise AssertionError("a proposal with static problems runs no case")


async def _evaluate(
    proposal: Proposal,
    current: Learned,
    cases: tuple[str, ...],
    settings: Settings,
    secrets: tuple[str, ...],
    image: str,
    max_tokens: int,
) -> GateResult:
    client = create_client(settings)
    policy = SandboxPolicy(
        image=image,
        exec_timeout_s=settings.exec_timeout_s,
        max_exec_timeout_s=settings.exec_max_timeout_s,
        lifetime_s=4 * 3600,
    )

    async def create(source: Path) -> ExecSandbox:
        return await create_sandbox(source, policy, backend=settings.sandbox)

    tracer = Tracer.for_run(settings.runs_dir, new_run_id(), secrets=secrets)
    typer.echo(f"trace: {tracer.path}", err=True)
    with TemporaryDirectory(prefix="drydock-improve-") as workdir:
        runner = case_runner(client, tracer, settings, create, Path(workdir))
        return await run_gate(proposal, current, cases, runner, max_tokens=max_tokens)


def _show(proposal: Proposal, result: GateResult, path: Path) -> None:
    for run in result.runs:
        verdict = "ERROR" if run.errored else "pass" if run.passed else "FAIL"
        typer.echo(printable(f"{verdict}  {run.arm:8}  {run.case}  {run.tokens} tokens"))
    if result.runs:
        names = ", ".join(result.compared) or "none"
        typer.echo(f"compared {len(result.compared)} of {len(result.cases)} cases: {names}")
    for reason in result.reasons:
        typer.echo(printable(f"blocked: {reason}"))
    typer.echo(f"{result.verdict.upper()}; {result.tokens_total} tokens; result: {path}")
    if result.verdict == "passed":
        typer.echo(
            "No harm shown on these cases; that it helps is unproven. Nothing was applied: "
            "read the skill before you add it."
        )
        typer.echo(printable(f"\n{proposal.body}"))


def _line(signal: Signal) -> str:
    about = signal.pr_url or signal.run_id
    text = " ".join(signal.text.split())
    return printable(f"{signal.id}  {signal.kind:14}  {about}  {text}")[:200]


async def _read_prs(
    urls: dict[str, str], token: SecretStr | None, secrets: tuple[str, ...]
) -> tuple[list[Signal], bool]:
    """The signals of each PR, and whether any PR could not be read."""
    found: list[Signal] = []
    failed = False
    for url, run_id in urls.items():
        match = PR_URL.fullmatch(url)
        if match is None:
            continue
        number = int(match[2])
        try:
            async with GitHub(match[1], token) as github:
                state = await github.pull_outcome(number)
                written = (*await github.comments(number), *await github.review_comments(number))
        except GitHubError as error:
            typer.echo(f"Warning: {url}: {redact(str(error), secrets)}", err=True)
            failed = True
            continue
        found += pr_signals(url, state, written, run_id=run_id, secrets=secrets)
    return found, failed
