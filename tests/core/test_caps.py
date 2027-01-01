"""Configurable caps: defaults unchanged, read from Drydock's side only, isolation untouched."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from drydock.agents.explorer import explorer_spec
from drydock.agents.fixer import fixer_spec, resolver_spec
from drydock.agents.localizer import LOCALIZER
from drydock.agents.repro_judge import REPRO_JUDGE
from drydock.agents.reproducer import REPRODUCER
from drydock.agents.review_checker import REVIEW_CHECKER
from drydock.agents.reviewer import reviewer_spec
from drydock.agents.solver import solver_spec
from drydock.agents.triage import TRIAGE
from drydock.config import CONFIG_FILE_VARIABLE, Settings
from drydock.core.agent import SUBMIT_TOOL, AgentSpec
from drydock.core.caps import AgentCaps, Caps
from drydock.core.messages import FrozenModel
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.tools import ToolRegistry
from drydock.llm.fake import FakeLLMClient


class Out(FrozenModel):
    text: str


def settings(**values: object) -> Settings:
    return Settings(_env_file=None, **values)


def write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    path = tmp_path / "drydock.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv(CONFIG_FILE_VARIABLE, str(path))


def test_defaults_are_the_former_constants() -> None:
    chosen = settings()

    assert chosen.caps() == Caps()
    assert (chosen.patch_max_files, chosen.patch_max_lines) == (5, 200)
    assert (chosen.review_max_checks, chosen.review_max_nits) == (20, 5)
    assert (chosen.exec_timeout_s, chosen.steward_max_attempts) == (600, 3)


def test_the_file_is_below_the_environment_which_is_below_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(
        tmp_path,
        monkeypatch,
        "[limits]\npatch_max_files = 9\npatch_max_lines = 900\nrun_max_usd = 7\n"
        "[agents.reproducer]\nmax_turns = 40\n",
    )
    monkeypatch.setenv("DRYDOCK_PATCH_MAX_LINES", "300")

    chosen = settings(run_max_usd=1.5)

    assert (chosen.patch_max_files, chosen.patch_max_lines, chosen.run_max_usd) == (9, 300, 1.5)
    assert chosen.agent_limits == {"reproducer": AgentCaps(max_turns=40)}


def test_a_file_in_the_current_directory_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "drydock.toml").write_text("[limits]\npatch_max_files = 99\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert settings().patch_max_files == 5


@pytest.mark.parametrize(
    "text",
    [
        "[limits]\nsandbox = 'openshell'\n",
        "[limits]\nnetwork = 'allowlist'\n",
        "[sandbox]\nmemory_mb = 9999\n",
        "[limits]\nexec_timeout_s = 99999\n",
        "[agents.nobody]\nmax_turns = 3\n",
        "[agents.fixer]\nmodel_tier = 'fast'\n",
    ],
)
def test_only_known_limits_can_be_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    write(tmp_path, monkeypatch, text)

    with pytest.raises((ValidationError, ValueError)):
        settings()


def test_an_agent_family_and_a_single_agent_can_be_capped() -> None:
    caps = Caps(agents={"fixer": AgentCaps(max_turns=50), "fixer-minimal": AgentCaps(max_usd=2)})

    spec = caps.apply(AgentSpec(name="fixer-minimal", system_prompt="s", max_turns=30))
    other = caps.apply(AgentSpec(name="fixer-root-cause", system_prompt="s", max_turns=30))

    assert (spec.max_turns, spec.max_usd) == (50, 2)
    assert (other.max_turns, other.max_usd) == (50, 0.5)
    assert caps.apply(REPRODUCER) == REPRODUCER


@pytest.mark.parametrize("metered", [False, True])
async def test_a_spawner_applies_agent_caps(metered: bool) -> None:
    client = FakeLLMClient([FakeLLMClient.tool_call("nothing"), FakeLLMClient.tool_call("nothing")])
    caps = Caps(agents={"triage": AgentCaps(max_turns=1)})
    spawner = MeteredSpawner(client, caps=caps).fresh() if metered else Spawner(client, caps=caps)
    spec = AgentSpec(name="triage", system_prompt="s", max_turns=9)

    result = await spawner.spawn(spec, "t", tools=ToolRegistry(), output_type=Out)

    assert result.stop_reason == "max_turns" and result.turns == 2  # one extra to submit
    assert SUBMIT_TOOL


def test_agents_have_room_to_finish() -> None:
    """The dollar and token budgets bound a run; a low turn limit only loses its work."""
    assert LOCALIZER.max_turns == 40
    for spec in (explorer_spec("symbols"), reviewer_spec("security"), REVIEW_CHECKER):
        assert spec.max_turns >= 40
    assert TRIAGE.max_turns >= 20 and REPRO_JUDGE.max_turns >= 10
    big = (
        fixer_spec("minimal"),
        solver_spec("pytest", Caps(), feature=False),
        REPRODUCER,
        resolver_spec("a"),
    )
    for spec in big:
        assert (spec.max_output_tokens, spec.max_output_ceiling) == (32_000, 64_000)


def test_the_output_ceiling_is_a_cap() -> None:
    caps = Caps(agents={"fixer": AgentCaps(max_output_ceiling=128_000)})

    assert caps.apply(fixer_spec("minimal")).max_output_ceiling == 128_000
