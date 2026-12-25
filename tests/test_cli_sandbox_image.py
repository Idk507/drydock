"""`drydock sandbox-image`: the real build steps, with `uv` and `docker` faked."""

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from drydock.cli import app
from drydock.sandbox import image
from drydock.sandbox.base import SandboxError

EXPORT = "idna==3.0 \\\n    --hash=sha256:00\n"


@dataclass
class Setup:
    repo: Path
    docker_error: str = ""
    builds: list[tuple[tuple[str, ...], str]] = field(default_factory=list)  # argv, Dockerfile
    exports: int = 0

    def run(self, *args: str) -> Result:
        return CliRunner().invoke(app, ["sandbox-image", "--repo", str(self.repo), *args])


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Setup:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "p"\n', encoding="utf-8")
    (tmp_path / "uv.lock").write_text("", encoding="utf-8")
    state = Setup(tmp_path)

    async def run(argv: tuple[str, ...], cwd: Path) -> str:
        if argv[0] == "uv":
            state.exports += 1
            return EXPORT
        if state.docker_error:
            raise SandboxError(state.docker_error)
        state.builds.append((argv, (cwd / "Dockerfile").read_text(encoding="utf-8")))
        return ""

    monkeypatch.setattr(image, "_run", run)
    return state


def test_builds_on_the_default_base_and_says_how_to_use_it(setup: Setup) -> None:
    result = setup.run()

    assert result.exit_code == 0, result.output
    ((argv, recipe),) = setup.builds
    name = argv[argv.index("--tag") + 1]
    assert name.startswith("drydock-sandbox-deps:")
    assert recipe.startswith("FROM drydock-sandbox\n")
    assert f"Built {name}. Use it with: --image {name}" in result.output


def test_the_base_and_tag_options_reach_docker(setup: Setup) -> None:
    result = setup.run("--base", "my-base", "--tag", "my-tag:1")

    assert result.exit_code == 0, result.output
    ((argv, recipe),) = setup.builds
    assert argv[argv.index("--tag") + 1] == "my-tag:1"
    assert recipe.startswith("FROM my-base\n")
    assert "--image my-tag:1" in result.output


def test_a_project_without_a_lock_file_exits_2_and_runs_nothing(setup: Setup) -> None:
    (setup.repo / "uv.lock").unlink()

    result = setup.run()

    assert result.exit_code == 2, result.output
    assert "uv.lock" in result.output
    assert (setup.exports, setup.builds) == (0, [])


def test_a_failed_build_exits_2_without_claiming_an_image(setup: Setup) -> None:
    setup.docker_error = "docker build failed: no daemon"

    result = setup.run()

    assert result.exit_code == 2, result.output
    assert "no daemon" in result.output
    assert "Built" not in result.output
