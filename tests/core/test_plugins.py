"""Plugins: data only, never from the target repo, and they can only add restrictions."""

import asyncio
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from tests.eval.test_end_to_end import HostSandbox
from typer.testing import CliRunner

from drydock import cli
from drydock.agents.fixer import HINTS, fixer_spec, write_file_tool
from drydock.agents.reproducer import Repro
from drydock.core.agent import SUBMIT_TOOL
from drydock.core.blackboard import Blackboard
from drydock.core.messages import ToolCall
from drydock.core.plugins import Plugins, load_plugins
from drydock.core.skills import LOAD_TOOL
from drydock.core.subagent import MeteredSpawner
from drydock.core.tools import ToolRegistry
from drydock.core.trace import Tracer, read_trace
from drydock.llm.client import LLMResponse
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.fix_issue import FixReport, fix_issue

JS_PLUGIN = Path(__file__).resolve().parents[2] / "plugins" / "drydock-plugin-js"
MANIFEST = 'name = "p"\nversion = "1"\ndescription = "d"\n'
SKILL = "---\nname: {}\ndescription: d\n---\nbody\n"


def make(folder: Path, manifest: str = MANIFEST, skill: str = "") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plugin.toml").write_text(manifest, encoding="utf-8")
    if skill:
        (folder / "skills").mkdir(exist_ok=True)
        (folder / "skills" / f"{skill}.md").write_text(SKILL.format(skill), encoding="utf-8")
    return folder


def load(*folders: Path, repo: Path) -> Plugins:
    return load_plugins(folders, repo=repo, reserved_hints=HINTS)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "repo").mkdir()
    return tmp_path / "repo"


def test_the_js_plugin_loads(repo: Path) -> None:
    plugins = load(JS_PLUGIN, repo=repo)

    assert [s.name for s in plugins.skills] == ["jest-repro"]
    assert plugins.reproducer_skills == ("jest-repro",)
    added = plugins.fixers["javascript"]
    spec = fixer_spec(added.hint, added.approach, added.skills)
    assert spec.name == "fixer-javascript" and "JavaScript bug" in spec.system_prompt
    assert spec.skills == ("minimal-diff", "read-stack-trace", "jest-repro")
    assert spec.max_usd == fixer_spec("minimal").max_usd


@pytest.mark.parametrize("name", ["plugin", "PLUGIN", "."])
def test_a_plugin_inside_the_target_repo_is_refused(repo: Path, name: str) -> None:
    make(repo / "plugin")
    folder = repo / name if (repo / name).is_dir() else repo / "plugin"
    if name == ".":
        make(repo)

    with pytest.raises(ValueError, match="target repository"):
        load(folder, repo=repo)


def test_a_skill_linking_into_the_repo_is_refused(tmp_path: Path, repo: Path) -> None:
    folder = make(tmp_path / "p")
    (folder / "skills").mkdir()
    (repo / "evil.md").write_text(SKILL.format("evil"), encoding="utf-8")
    try:
        (folder / "skills" / "evil.md").symlink_to(repo / "evil.md")
    except OSError:
        pytest.skip("this system doesn't allow making links")

    with pytest.raises(ValueError, match="outside the plugin"):
        load(folder, repo=repo)


@pytest.mark.parametrize(
    "extra",
    [
        "hooks = []",
        "disable_hooks = true",
        'image = "x"',
        '[sandbox]\nnetwork = "allowlist"',
        '[[fixers]]\nhint = "x"\napproach = "a"\nmax_usd = 100.0',
        '[[fixers]]\nhint = "minimal"\napproach = "a"',  # a built-in fixer's name
        '[[fixers]]\nhint = "x"\napproach = "a"\nskills = ["nope"]',
        'reproducer_skills = ["nope"]',
        "not toml",
    ],
)
def test_a_manifest_can_only_add(tmp_path: Path, repo: Path, extra: str) -> None:
    folder = make(tmp_path / "p", MANIFEST + extra)

    with pytest.raises(ValueError, match="plugin"):
        load(folder, repo=repo)


def test_names_cannot_replace_built_ins_or_each_other(tmp_path: Path, repo: Path) -> None:
    with pytest.raises(ValueError, match="already taken"):
        load(make(tmp_path / "a", skill="minimal-diff"), repo=repo)
    one = make(tmp_path / "b")
    with pytest.raises(ValueError, match="already taken"):
        load(one, one, repo=repo)
    with pytest.raises(ValueError, match="not a directory"):
        load(tmp_path / "missing", repo=repo)


@pytest.mark.parametrize(
    "path", ["package.json", "web/Package.json", "src/a.test.js", "src/__tests__/a.js"]
)
async def test_protected_files_are_added_never_removed(repo: Path, path: str) -> None:
    plugins = load(JS_PLUGIN, repo=repo)
    changes: dict[str, str] = {}
    tool = write_file_tool(AsyncMock(), changes, plugins.protects)
    registry = ToolRegistry([tool])

    for target in (path, "tests/conftest.py"):
        call = ToolCall(id="1", name="fs.write", arguments={"path": target, "content": "x"})
        assert (await registry.run(call)).is_error

    assert changes == {} and not plugins.protects("src/math.js")


BUGGY = "exports.add = (a, b) => a - b;\nexports.double = (a) => a * 2;\n"
FIXED = BUGGY.replace("a - b", "a + b")


def js_repro() -> str:
    """The example from the skill itself, so the guide is what gets tested."""
    body = (JS_PLUGIN / "skills" / "jest-repro.md").read_text(encoding="utf-8")
    return body.split("```python\n")[1].split("```")[0]


def submit(**fields: object) -> LLMResponse:
    return FakeLLMClient.tool_call(SUBMIT_TOOL, **fields)  # type: ignore[arg-type]


async def fix_js_bug(tmp_path: Path, patch: str) -> tuple[FixReport, FakeLLMClient]:
    """The seeded JS bug, with real pytest and node on this machine and a scripted model."""
    source = tmp_path / "js"
    (source / "src").mkdir(parents=True)
    (source / "src" / "math.js").write_text(BUGGY, encoding="utf-8")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    place = {"path": "src/math.js", "lines": "1", "reason": "r", "confidence": 0.9}
    test = "tests/test_issue.py"
    client = FakeLLMClient(
        [
            submit(type="bug", severity="low", summary="s", is_actionable=True),
            submit(candidates=[place]),
            submit(ranked_locations=[place], root_cause_hypothesis="h"),
            FakeLLMClient.tool_call(LOAD_TOOL, skill="jest-repro"),
            FakeLLMClient.tool_call("tests.write", path=test, content=js_repro()),
            submit(test_path=test, explanation="add(1, 1) should be 2"),
            submit(matches_issue=True, reason="yes"),
            FakeLLMClient.tool_call("fs.write", path="src/math.js", content=patch),
            submit(rationale="fixed"),
            *[submit(rationale="fixed")] * 3,  # the rounds after a rejected patch
        ]
    )
    sandbox = HostSandbox(source, scratch)
    spawner = MeteredSpawner(client, Tracer(tmp_path / "trace.jsonl"))
    try:
        report = await fix_issue(
            "add(1, 1) returns 0",
            sandbox,
            spawner,
            Blackboard.open(tmp_path / "runs", "r"),
            strategies=("symbols",),
            hints=("javascript",),
            plugins=load(JS_PLUGIN, repo=source),
        )
    finally:
        await sandbox.close()
    assert spawner.spent  # the caller's tallies still count with plugins on
    return report, client


def test_a_repro_must_name_a_test_file_not_the_source() -> None:
    with pytest.raises(ValidationError, match="test_path"):
        Repro(test_path="src/math.js", explanation="e")


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@needs_node
async def test_the_js_plugin_fixes_a_seeded_js_bug(tmp_path: Path) -> None:
    report, client = await fix_js_bug(tmp_path, FIXED)

    system = client.requests[3].messages[0].text or ""  # the reproducer's first request
    assert system.index("- jest-repro:") < system.index("- python-pytest-repro:")
    assert report.stage == "VERIFIED", report.reason
    assert report.fix is not None and "+exports.add = (a, b) => a + b;" in report.fix.diff
    events = read_trace(tmp_path / "trace.jsonl")
    assert ("reproducer", "jest-repro") in [
        (e["agent"], e["skill"]) for e in events if e["kind"] == "skill_loaded"
    ]
    assert [e["plugin"] for e in events if e["kind"] == "plugin_loaded"] == ["drydock-plugin-js"]
    assert "fixer-javascript" in [e["agent"] for e in events if e["kind"] == "agent_start"]
    # The patched module really works, checked outside the pipeline.
    out = tmp_path / "check"
    out.mkdir()
    (out / "math.js").write_text(report.fix.changes[0].after, encoding="utf-8")
    done = await asyncio.to_thread(
        subprocess.run,
        ["node", "-e", "console.log(require('./math').add(1, 1))"],
        cwd=out,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.stdout.strip() == "2"


@needs_node
async def test_a_patch_that_exits_early_is_rejected(tmp_path: Path) -> None:
    report, _ = await fix_js_bug(tmp_path, "process.exit(0);\n" + BUGGY)

    assert report.stage == "NO_VALID_FIX"


def test_fix_refuses_a_plugin_in_the_repo_before_any_model_call(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make(repo / "plugin")
    issue = tmp_path / "issue.md"
    issue.write_text("broken", encoding="utf-8")
    create = AsyncMock()
    monkeypatch.setattr(cli, "create_client", create)

    result = CliRunner().invoke(
        cli.app,
        ["fix", "--repo", str(repo), "--issue-file", str(issue), "--plugin", str(repo / "plugin")],
    )

    assert result.exit_code == 2 and "target repository" in result.output
    assert not create.called
