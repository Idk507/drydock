import json
import re
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import mkdtemp

import httpx
import pytest
import structlog
import typer
from pydantic import SecretStr
from structlog.testing import capture_logs
from typer.testing import CliRunner, Result

from drydock import cli_steward
from drydock.cli_steward import _Run, register_steward
from drydock.core.agent import SUBMIT_TOOL
from drydock.integrations.github_api import GitHub, GitHubError
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.steward_pr import Checkout, unpack_archive
from drydock.sandbox.base import ExecSandbox
from drydock.sandbox.policy import SandboxPolicy

from .eval.test_end_to_end import HostSandbox
from .pipelines.test_steward_pr import BROKEN, FIXED, Fake, fixer

TOKEN = "not-a-real-token"  # secret-scan: allow


def settings_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / "empty.env"  # so the developer's own .env is never read
    env_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env_file))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("DRYDOCK_LLM_BASE_URL", "http://localhost:1")
    for tier in ("FAST", "STANDARD", "STRONG"):
        monkeypatch.setenv(f"DRYDOCK_MODEL_{tier}", "fake-model")


@pytest.fixture(autouse=True)
def reset_logging() -> Iterator[None]:
    structlog.reset_defaults()
    yield
    structlog.reset_defaults()


@pytest.mark.parametrize(
    ("level", "kept"),
    [
        (None, ["info", "warning", "error"]),
        ("debug", ["debug", "info", "warning", "error"]),
        ("WARNING", ["warning", "error"]),
        ("ERROR", ["error"]),
    ],
)
def test_log_level_setting_filters_structlog(
    level: str | None, kept: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_env(tmp_path, monkeypatch)
    monkeypatch.delenv("DRYDOCK_LOG_LEVEL", raising=False)
    if level is not None:
        monkeypatch.setenv("DRYDOCK_LOG_LEVEL", level)

    _Run("owner/name", "image", push=False)
    with capture_logs() as logs:
        log = structlog.get_logger("drydock.test")
        log.debug("debug")
        log.info("info")
        log.warning("warning")
        log.error("error")

    assert [entry["event"] for entry in logs] == kept


def test_logs_are_json_without_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings_env(tmp_path, monkeypatch)
    secret = "not-a-real-webhook-secret"  # secret-scan: allow
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", secret)

    _Run("owner/name", "image", push=False)
    log = structlog.get_logger("drydock.test")
    try:
        raise ValueError(f"boom {secret}")
    except ValueError:
        log.exception(f"failed {secret}", nested={"list": [secret]}, other=ValueError(secret))

    out, err = capsys.readouterr()
    record = json.loads(err)
    assert out == ""
    assert record["level"] == "error"
    assert record["event"].startswith("failed ")
    assert "boom" in record["exception"]
    assert record["timestamp"]
    assert secret not in err


class EchoingRefusal(Fake):
    """A 403 on every write, whose message repeats the token."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method in ("POST", "PATCH"):
            return httpx.Response(403, json={"message": f"Resource not accessible to {TOKEN}"})
        return super().__call__(request)


def wire_to_host(
    fake: Fake, client: FakeLLMClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """Fake GitHub and model, sandboxes on the host. Returns the images they were asked for."""
    settings_env(tmp_path, monkeypatch)
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    images: list[str] = []

    def checkout_on_host(github: GitHub, policy: SandboxPolicy) -> Checkout:
        @asynccontextmanager
        async def checkout(sha: str) -> AsyncIterator[ExecSandbox]:
            images.append(policy.image)
            folder = Path(mkdtemp(dir=tmp_path))
            unpack_archive(await github.archive(sha), folder)
            sandbox = HostSandbox(folder, Path(mkdtemp(dir=tmp_path)))
            try:
                yield sandbox
            finally:
                await sandbox.close()

        return checkout

    def github_client(repo: str, token: SecretStr | None = None) -> GitHub:
        return GitHub(repo, token, transport=httpx.MockTransport(fake))

    monkeypatch.setattr(cli_steward, "create_client", lambda settings: client)
    monkeypatch.setattr(cli_steward, "GitHub", github_client)
    monkeypatch.setattr(cli_steward, "docker_checkout", checkout_on_host)
    return images


def invoke_steward(*extra: str) -> Result:
    app = typer.Typer()
    register_steward(app)
    return CliRunner().invoke(app, ["steward", "--github", "o/r", "--pr", "4", "--push", *extra])


def steward_on_host(
    fake: Fake, client: FakeLLMClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Result:
    wire_to_host(fake, client, tmp_path, monkeypatch)
    return invoke_steward()


def test_a_refused_push_keeps_the_patch_and_tells_the_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = steward_on_host(EchoingRefusal(), fixer(), tmp_path, monkeypatch)

    assert result.exit_code == 2, result.output
    [patch] = (tmp_path / "runs").glob("*/pr-4.patch")
    assert "+    return n * 2" in patch.read_text(encoding="utf-8")
    assert "403" in result.stderr
    assert f"Patch saved to: {patch}" in result.stderr
    assert "cost " in result.stderr
    assert TOKEN not in result.output


def test_each_rejected_fixer_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = steward_on_host(Fake(), fixer(BROKEN + "# no change\n"), tmp_path, monkeypatch)

    assert result.exit_code == 1, result.output
    # The fixers share one scripted model, so which of them gets to edit varies.
    assert ": the reproduction test does not pass" in result.output
    verdicts = re.findall(r"^fixer (\S+): \S", result.output, re.MULTILINE)
    assert verdicts == ["minimal", "root-cause", "alternative"]


async def test_a_later_patch_does_not_replace_an_earlier_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = "def double(n):\n    return 2 * n\n"
    script = [
        call
        for content in (FIXED, other)
        for _ in range(3)
        for call in (
            FakeLLMClient.tool_call("fs.write", path="app.py", content=content),
            FakeLLMClient.tool_call(SUBMIT_TOOL, rationale="it added one"),
        )
    ]
    wire_to_host(EchoingRefusal(), FakeLLMClient(script), tmp_path, monkeypatch)
    run = _Run("o/r", "image", push=True)  # one for the whole server, as `steward-serve` has

    for _ in range(2):  # a refused push lets the same commit be tried again
        with pytest.raises(GitHubError, match="Patch saved to"):
            await run.steward(4)

    patches = [p.read_text(encoding="utf-8") for p in (tmp_path / "runs").glob("*/pr-4*.patch")]
    assert sorted("return 2 * n" in text for text in patches) == [False, True]
