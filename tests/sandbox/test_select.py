"""Choosing the sandbox backend (`DRYDOCK_SANDBOX`). No Docker, OpenShell or model is used."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from drydock import cli
from drydock.config import Settings
from drydock.llm.fake import FakeLLMClient
from drydock.sandbox import select
from drydock.sandbox.base import SandboxError
from drydock.sandbox.docker_provider import DockerSandbox
from drydock.sandbox.openshell_provider import OpenShellSandbox
from drydock.sandbox.policy import SandboxPolicy


@pytest.fixture(autouse=True)
def _fresh_warning() -> None:
    select.warn_disk_gap.cache_clear()


@pytest.fixture
def providers(monkeypatch: pytest.MonkeyPatch) -> tuple[AsyncMock, AsyncMock]:
    docker, openshell = AsyncMock(), AsyncMock()
    monkeypatch.setattr(DockerSandbox, "create", docker)
    monkeypatch.setattr(OpenShellSandbox, "create", openshell)
    return docker, openshell


def test_docker_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DRYDOCK_SANDBOX", raising=False)

    assert Settings(_env_file=None).sandbox == "docker"


def test_openshell_is_opted_into_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_SANDBOX", "OpenShell")

    assert Settings(_env_file=None).sandbox == "openshell"


def test_an_unknown_backend_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_SANDBOX", "mxc")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


async def test_docker_gets_the_policy_and_no_warning(
    providers: tuple[AsyncMock, AsyncMock], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docker, openshell = providers
    policy = SandboxPolicy()

    await select.create_sandbox(tmp_path, policy, backend="docker", exclude=[tmp_path / "runs"])

    docker.assert_awaited_once_with(tmp_path, policy, exclude=[tmp_path / "runs"])
    openshell.assert_not_awaited()
    assert capsys.readouterr().err == ""


async def test_openshell_warns_about_the_disk_once(
    providers: tuple[AsyncMock, AsyncMock], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docker, openshell = providers
    policy = SandboxPolicy()

    await select.create_sandbox(tmp_path, policy, backend="openshell")
    await select.create_sandbox(tmp_path, policy, backend="openshell")

    openshell.assert_awaited_with(tmp_path, policy, exclude=(), accept_disk_gap=True)
    docker.assert_not_awaited()
    output = capsys.readouterr()
    assert output.err.count("Warning:") == 1 and "disk" in output.err
    assert output.out == ""  # `mcp-serve` speaks its protocol on stdout


async def test_a_policy_openshell_cannot_enforce_is_still_refused(tmp_path: Path) -> None:
    policy = SandboxPolicy(network="allowlist", allow_hosts=("pypi.org",))

    with pytest.raises(SandboxError, match="allowlist"):
        await select.create_sandbox(tmp_path, policy, backend="openshell")


async def test_a_dependency_image_that_fails_is_not_replaced(
    providers: tuple[AsyncMock, AsyncMock], tmp_path: Path
) -> None:
    docker, openshell = providers
    openshell.side_effect = SandboxError("openshell could not find the image")
    policy = SandboxPolicy(image="drydock-sandbox-deps:abc")

    with pytest.raises(SandboxError, match=r"drydock-sandbox-deps:abc.*DRYDOCK_SANDBOX=docker"):
        await select.create_sandbox(tmp_path, policy, backend="openshell")

    openshell.assert_awaited_once()
    docker.assert_not_awaited()


def test_a_command_uses_the_chosen_backend(
    providers: tuple[AsyncMock, AsyncMock], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker, openshell = providers
    openshell.side_effect = SandboxError("stop here")
    env = tmp_path / "test.env"
    env.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("DRYDOCK_SANDBOX", "openshell")
    monkeypatch.setattr(cli, "create_client", lambda settings: FakeLLMClient([]))

    result = CliRunner().invoke(cli.app, ["ask", "--repo", str(tmp_path), "q"])

    assert result.exit_code == 2 and "stop here" in result.output
    docker.assert_not_awaited()


def test_only_the_selector_creates_sandboxes() -> None:
    """A command that called a provider itself would silently ignore `DRYDOCK_SANDBOX`."""
    source = Path(select.__file__).parents[1]
    direct = {
        path.relative_to(source).as_posix()
        for path in source.rglob("*.py")
        if "DockerSandbox.create(" in path.read_text(encoding="utf-8")
    }

    # The provider's own docstring names it too. SWE-bench is Docker only, and says so.
    assert direct <= {"sandbox/select.py", "sandbox/docker_provider.py", "eval/swebench_lite.py"}
