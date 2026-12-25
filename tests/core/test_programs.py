"""A program Drydock starts is found on absolute PATH folders only, never in a checkout."""

import asyncio
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from drydock.core.programs import find_program
from drydock.sandbox import image
from drydock.sandbox.base import SandboxError
from drydock.sandbox.docker_provider import run_program

NAME = "drydock-probe"


def _temp_can_execute() -> bool:
    """False where the temporary folder is mounted noexec, as in Drydock's own sandbox:
    a program planted there is, correctly, not found."""
    if os.name == "nt":
        return True
    with tempfile.TemporaryDirectory() as folder:
        probe = Path(folder) / "probe"
        probe.write_text("#!/bin/sh\n", encoding="utf-8")
        probe.chmod(0o755)
        return os.access(probe, os.X_OK)


runs_programs = pytest.mark.skipif(not _temp_can_execute(), reason="temporary folder is noexec")


def plant(folder: Path) -> Path:
    folder.mkdir(exist_ok=True)
    if sys.platform == "win32":
        program = folder / f"{NAME}.exe"
        system = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
        shutil.copy(system / "whoami.exe", program)
    else:
        program = folder / NAME
        program.write_text("#!/bin/sh\n", encoding="utf-8")
        program.chmod(0o755)
    return program


@pytest.fixture
def current(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A current folder holding a planted program, searched as Windows does by default."""
    folder = tmp_path / "repo"
    plant(folder)
    monkeypatch.chdir(folder)
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
    monkeypatch.setenv("PATH", os.pathsep.join(["", "."]))
    return folder


def test_the_current_folder_and_relative_entries_are_not_searched(current: Path) -> None:
    assert find_program(NAME) is None


@runs_programs
def test_an_absolute_entry_is_searched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    program = plant(tmp_path / "bin")
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(tmp_path / "bin")]))

    assert find_program(NAME) == str(program)


@runs_programs
def test_a_program_inside_the_checkout_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant(tmp_path / "repo")
    wanted = plant(tmp_path / "bin")
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "repo"), str(tmp_path / "bin")]))

    assert find_program(NAME, outside=tmp_path / "repo") == str(wanted)


async def test_the_sandbox_runner_does_not_run_a_planted_program(current: Path) -> None:
    with pytest.raises(SandboxError, match="not found"):
        await run_program([NAME], None, 10, 1000)


def test_the_image_builder_does_not_run_a_planted_program(current: Path) -> None:
    with pytest.raises(SandboxError, match="not"):
        asyncio.run(image._run((NAME, "x"), current))
