"""Smoke tests: the package installs, imports, and the test tooling is wired up."""

import asyncio
import tomllib
from pathlib import Path

import drydock

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_version_matches_pyproject() -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]

    # A failure here usually means the version changed without a `uv sync`.
    assert drydock.__version__ == project["version"]


async def test_async_tests_run() -> None:
    # No marker needed: this only passes if `asyncio_mode = "auto"` is picked up.
    result = await asyncio.create_task(asyncio.sleep(0, result="done"))

    assert result == "done"
