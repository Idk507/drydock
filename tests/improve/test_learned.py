"""Learned skills per repository, and `fixer_skills`/`reviewer_skills` for plugins. Fakes only."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from drydock import cli
from drydock.agents.fixer import fixer_spec
from drydock.agents.repro_judge import REPRO_JUDGE
from drydock.agents.reproducer import REPRODUCER
from drydock.agents.reviewer import reviewer_spec
from drydock.agents.solver import solver_spec
from drydock.core.agent import Answer
from drydock.core.caps import Caps
from drydock.core.learned import NO_LEARNED, Learned
from drydock.core.plugins import load_plugins
from drydock.core.skills import Skill
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.tools import ToolRegistry
from drydock.core.trace import Tracer, read_trace
from drydock.improve.folder import load_learned, repo_data
from drydock.llm.fake import FakeLLMClient

OURS = Skill(name="our-names", description="How globals are named.", body="Name globals in CAPS.")


async def prompt_of(spec: object, **spawner_fields: object) -> tuple[str, Spawner, FakeLLMClient]:
    client = FakeLLMClient([FakeLLMClient.reply("done")])
    spawner = Spawner(client, **spawner_fields)  # type: ignore[arg-type]
    await spawner.spawn(spec, "task", tools=ToolRegistry(), output_type=Answer)  # type: ignore[arg-type]
    return client.requests[0].messages[0].text or "", spawner, client


async def test_a_learned_skill_reaches_the_fixer_and_is_traced(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "trace.jsonl")
    learned = Learned(fixer=(OURS,))

    prompt, _, client = await prompt_of(fixer_spec("minimal"), tracer=tracer, learned=learned)

    assert "Name globals in CAPS." in prompt
    [event] = [e for e in read_trace(tmp_path / "trace.jsonl") if e["kind"] == "skill_injected"]
    assert event["agent"] == "fixer-minimal" and event["skill"] == "our-names"
    assert len(event["digest"]) == 16
    # Advice only: no tool or budget comes with it.
    _, _, plain = await prompt_of(fixer_spec("minimal"))
    assert [t.name for t in client.requests[0].tools] == [t.name for t in plain.requests[0].tools]
    assert client.requests[0].max_tokens == plain.requests[0].max_tokens


@pytest.mark.parametrize(
    ("spec", "gets"),
    [
        (reviewer_spec("security"), "reviewer"),
        (REPRODUCER, "reproducer"),
        (solver_spec("pytest", Caps(), feature=False), "fixer reproducer"),
        (REPRO_JUDGE, ""),
    ],
)
async def test_each_agent_gets_only_its_own_kind(spec: object, gets: str) -> None:
    def skill(kind: str) -> tuple[Skill, ...]:
        return (Skill(name=kind, description="d", body=f"advice-for-{kind}"),)

    learned = Learned(
        fixer=skill("fixer"), reviewer=skill("reviewer"), reproducer=skill("reproducer")
    )

    prompt, _, _ = await prompt_of(spec, learned=learned)

    for kind in ("fixer", "reviewer", "reproducer"):
        assert (f"advice-for-{kind}" in prompt) == (kind in gets.split())


async def test_nothing_changes_without_learned_skills() -> None:
    with_none, _, _ = await prompt_of(fixer_spec("minimal"), learned=NO_LEARNED)
    plain, _, _ = await prompt_of(fixer_spec("minimal"))

    assert with_none == plain


def test_a_fresh_spawner_keeps_them() -> None:
    learned = Learned(fixer=(OURS,))
    offered = {"fixer": (OURS,)}
    spawner = MeteredSpawner(FakeLLMClient([]), learned=learned, offered=offered)

    assert spawner.fresh().learned == learned and spawner.fresh().offered == offered


def write_skill(folder: Path, name: str, body: str) -> None:
    (folder / "skills").mkdir(parents=True, exist_ok=True)
    (folder / "skills" / f"{name}.md").write_text(
        f"---\nname: {name}\ndescription: d\n---\n{body}\n", encoding="utf-8"
    )


def learned_folder(runs: Path, key: str, manifest: str = 'fixer_skills = ["our-names"]') -> Path:
    folder = repo_data(runs, key) / "learned"
    write_skill(folder, "our-names", "Name globals in CAPS.")
    (folder / "plugin.toml").write_text(
        f'name = "learned"\nversion = "1"\ndescription = "d"\n{manifest}\n', encoding="utf-8"
    )
    return folder


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    return root


def test_the_folder_of_a_repository_is_loaded(repo: Path, tmp_path: Path) -> None:
    assert load_learned(tmp_path / "runs", repo, "o/r") == NO_LEARNED
    learned_folder(tmp_path / "runs", "o/r")

    learned = load_learned(tmp_path / "runs", repo, "o/r")

    assert [s.body for s in learned.fixer] == ["Name globals in CAPS."]
    assert learned.reviewer == () and learned.reproducer == ()
    assert load_learned(tmp_path / "runs", repo, "o/other") == NO_LEARNED


@pytest.mark.parametrize(
    "manifest",
    [
        'protected_files = ["*.py"]',
        '[[fixers]]\nhint = "extra"\napproach = "a"',
        'fixer_skills = ["minimal-diff"]',
        'gates = "off"',
    ],
)
def test_a_learned_folder_can_only_give_advice(repo: Path, tmp_path: Path, manifest: str) -> None:
    learned_folder(tmp_path / "runs", "o/r", manifest)

    with pytest.raises(ValueError):
        load_learned(tmp_path / "runs", repo, "o/r")


def test_too_much_text_for_one_agent_is_refused(repo: Path, tmp_path: Path) -> None:
    folder = learned_folder(tmp_path / "runs", "o/r")
    write_skill(folder, "our-names", "x" * 2001)

    with pytest.raises(ValueError, match="2000"):
        load_learned(tmp_path / "runs", repo, "o/r")


def test_never_read_from_inside_the_target_repository(repo: Path) -> None:
    # A repository could ship its own `runs/improve/...`: those are its words, not ours.
    (repo / "sub").mkdir()
    learned_folder(repo / "runs", "o/r")

    for target in (repo, repo / "sub"):
        with pytest.raises(ValueError, match="inside the target repository"):
            load_learned(repo / "runs", target, "o/r")


async def test_plugins_offer_skills_to_fixers_and_reviewers(repo: Path, tmp_path: Path) -> None:
    folder = tmp_path / "plugin"
    write_skill(folder, "js-advice", "JS body.")
    (folder / "plugin.toml").write_text(
        'name = "p"\nversion = "1"\ndescription = "d"\n'
        'fixer_skills = ["js-advice"]\nreviewer_skills = ["js-advice"]\n',
        encoding="utf-8",
    )
    plugins = load_plugins([folder], repo=repo)
    offered = plugins.offered

    for spec in (fixer_spec("minimal"), reviewer_spec("tests")):
        prompt, _, client = await prompt_of(spec, offered=offered)
        assert "- js-advice: d" in prompt and "JS body." not in prompt  # listed, not injected
        assert "skills.load" in [t.name for t in client.requests[0].tools]
    prompt, _, _ = await prompt_of(REPRO_JUDGE, offered=offered)
    assert "js-advice" not in prompt


@pytest.mark.parametrize("mode", ["pipeline", "solo"])
@pytest.mark.parametrize("has_skills", [True, False])
def test_fix_loads_them_for_the_repository(
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    has_skills: bool,
) -> None:
    env = tmp_path / "test.env"
    env.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    if has_skills:
        learned_folder(tmp_path / "runs", str(repo.resolve()))
    seen: list[Learned] = []

    class Box:
        async def close(self) -> None:
            pass

    async def create(*args: object, **kwargs: object) -> Box:
        return Box()

    async def pipeline(issue: str, sandbox: object, spawner: Spawner, *a: object, **k: object):  # type: ignore[no-untyped-def]
        seen.append(spawner.learned)
        from drydock.pipelines.fix_issue import FixReport

        return FixReport(stage="NEEDS_INFO", reason="why")

    monkeypatch.setattr(cli, "create_client", lambda settings: FakeLLMClient([]))
    monkeypatch.setattr(cli, "create_sandbox", create)
    monkeypatch.setattr(cli, "fix_issue", pipeline)
    monkeypatch.setattr(cli, "solve_issue", pipeline)
    issue = tmp_path / "issue.md"
    issue.write_text("add is wrong", encoding="utf-8")

    result = CliRunner().invoke(
        cli.app, ["fix", "--repo", str(repo), "--issue-file", str(issue), "--mode", mode]
    )

    assert result.exit_code == 1, result.output
    assert [[s.name for s in learned.fixer] for learned in seen] == [
        ["our-names"] if has_skills else []
    ]
