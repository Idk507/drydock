from collections.abc import Iterator
from pathlib import Path

import pytest
import structlog
from structlog.testing import capture_logs

from drydock.cli_steward import _Run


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
    env_file = tmp_path / "empty.env"  # so the developer's own .env is never read
    env_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env_file))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("DRYDOCK_LLM_BASE_URL", "http://localhost:1")
    for tier in ("FAST", "STANDARD", "STRONG"):
        monkeypatch.setenv(f"DRYDOCK_MODEL_{tier}", "fake-model")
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
