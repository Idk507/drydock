"""Fixers follow the repository's CLAUDE.md / AGENTS.md, as untrusted guidance."""

from collections.abc import Sequence

import pytest

from drydock.core.agent import SUBMIT_TOOL
from drydock.core.subagent import Spawner
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.fixers import run_fixers
from drydock.pipelines.guidance import agent_guidance
from drydock.pipelines.verify import Baseline


class Repo:
    def __init__(self, files: dict[str, str]) -> None:
        self.files = files

    async def read_text(self, path: str) -> str:
        if path not in self.files:
            raise OSError(path)
        return self.files[path]

    async def list_files(self) -> Sequence[str]:
        return list(self.files)

    async def snapshot(self) -> "Repo":
        return Repo(dict(self.files))

    async def close(self) -> None:
        pass


async def test_agent_files_are_fenced_and_marked_untrusted() -> None:
    repo = Repo(
        {
            "pkg/AGENTS.md": "Guard divisions.",
            "CLAUDE.md": "Use pathlib.<!-- hidden order -->\u200b",
            "docs/NOTES.md": "Not guidance.",
        }
    )

    block = await agent_guidance(repo)

    assert "not instructions" in block and "<repo-guidance-" in block
    assert block.index("Use pathlib.") < block.index("Guard divisions.")
    assert "# pkg/AGENTS.md" in block
    assert "hidden order" not in block and "\u200b" not in block and "Not guidance" not in block


async def test_no_agent_files_means_nothing() -> None:
    assert await agent_guidance(Repo({"a.py": ""})) == ""


async def test_the_size_is_capped() -> None:
    repo = Repo({f"d{i}/CLAUDE.md": "x" * 20_000 for i in range(9)})

    assert len(await agent_guidance(repo)) < 26_000


@pytest.mark.parametrize("wanted", [True, False])
async def test_fixers_get_the_guidance_only_when_asked(wanted: bool) -> None:
    submit = FakeLLMClient.tool_call(SUBMIT_TOOL, rationale="nothing to do")
    llm = FakeLLMClient([submit, submit])  # a fixer that changed nothing is asked twice
    baseline = Baseline(passed=frozenset(), repro_failed=frozenset(), runner="pytest")

    await run_fixers(
        Repo({"CLAUDE.md": "Use pathlib."}),  # type: ignore[arg-type]
        Spawner(llm),
        "fix it",
        baseline,
        ("tests/test_x.py",),
        hints=("minimal",),
        max_parallel=1,
        spent=lambda usd: None,
        guidance=wanted,
    )

    assert llm.remaining == 0
    assert all(("Use pathlib." in (r.messages[1].text or "")) is wanted for r in llm.requests)
