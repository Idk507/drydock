from collections.abc import Sequence
from typing import cast

import pytest

from drydock.pipelines.tidy import lint_output, tidy
from drydock.sandbox.base import ExecResult, ExecSandbox

CONFIG = "[tool.ruff]\nline-length = 100\n"


class FakeRuff:
    """A file is unclean while it holds `messy`; fixing replaces that with `tidy`."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = dict(files)
        self.ran: list[tuple[str, ...]] = []

    async def list_files(self) -> list[str]:
        return sorted(self.files)

    async def read_text(self, path: str) -> str:
        return self.files[path]

    async def read_bytes(self, path: str) -> bytes:
        return self.files[path].encode()

    async def write_text(self, path: str, text: str) -> None:
        self.files[path] = text

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        self.ran.append(tuple(argv))
        path = argv[-1]
        if "invalid" in self.files.get("ruff.toml", ""):
            return ExecResult(exit_code=2, stdout="", stderr="")
        if path == ".":
            return ExecResult(exit_code=0, stdout="", stderr="")
        # `stubborn` is a finding with no safe fix.
        unclean = "messy" in self.files[path] or "stubborn" in self.files[path]
        if "--check" in argv or (argv[1] == "check" and "--fix" not in argv):
            return ExecResult(exit_code=int(unclean), stdout="", stderr="")
        self.files[path] = self.files[path].replace("messy", "tidy")
        return ExecResult(exit_code=int("stubborn" in self.files[path]), stdout="", stderr="")

    async def snapshot(self) -> "FakeRuff":
        copy = FakeRuff(self.files)
        copy.ran = self.ran
        return copy

    async def close(self) -> None:
        pass


async def run(
    files: dict[str, str], changes: dict[str, str]
) -> tuple[dict[str, str], tuple[str, ...], FakeRuff]:
    base = FakeRuff(files)
    originals = {path: text for path, text in files.items() if path in changes}
    tidied, failing = await tidy(cast(ExecSandbox, base), changes, originals)
    return tidied, failing, base


async def test_a_clean_file_and_a_new_one_are_left_clean() -> None:
    files = {"pyproject.toml": CONFIG, "app.py": "good\n"}

    tidied, _, base = await run(files, {"app.py": "messy\n", "tests/test_new.py": "messy\n"})

    assert tidied == {"app.py": "tidy\n", "tests/test_new.py": "tidy\n"}
    assert base.files == files  # only a copy was written to


async def test_a_file_that_was_already_unclean_is_not_restyled() -> None:
    files = {"ruff.toml": "", "app.py": "messy\n"}

    tidied, _, _ = await run(files, {"app.py": "messy, changed\n"})

    assert tidied == {"app.py": "messy, changed\n"}


async def test_nothing_runs_in_a_repository_without_ruff() -> None:
    tidied, _, base = await run({"pyproject.toml": "[project]\n"}, {"app.py": "messy\n"})

    assert tidied == {"app.py": "messy\n"}
    assert not base.ran


async def test_a_config_in_a_folder_above_the_file_counts() -> None:
    files = {"pyproject.toml": "[project]\n", "pkg/ruff.toml": ""}

    tidied, _, _ = await run(files, {"pkg/src/app.py": "messy\n"})

    assert tidied == {"pkg/src/app.py": "tidy\n"}


async def test_findings_without_a_safe_fix_are_reported_only_for_clean_or_new_files() -> None:
    files = {"ruff.toml": "", "app.py": "good\n", "old.py": "stubborn\n"}
    changes = {"app.py": "stubborn\n", "old.py": "stubborn, changed\n", "new.py": "stubborn\n"}

    _, failing, _ = await run(files, changes)

    assert failing == ("app.py", "new.py")


@pytest.mark.parametrize(("before", "failing"), [("", ("app.py",)), ("invalid", ())])
async def test_a_config_the_change_breaks_is_reported(
    before: str, failing: tuple[str, ...]
) -> None:
    files = {"ruff.toml": before, "app.py": "good\n"}

    _, reported, _ = await run(files, {"app.py": "better\n", "ruff.toml": "invalid"})

    assert reported == failing


@pytest.mark.parametrize(
    "config",
    ["[ tool.ruff.lint ]\nselect = []\n", "[tool]\nruff = { line-length = 100 }\n"],
)
async def test_the_config_is_found_however_the_toml_spells_it(config: str) -> None:
    tidied, _, _ = await run({"pyproject.toml": config}, {"app.py": "messy\n"})

    assert tidied == {"app.py": "tidy\n"}


async def test_stubs_are_tidied_too() -> None:
    tidied, _, _ = await run({"ruff.toml": ""}, {"app.pyi": "messy\n"})

    assert tidied == {"app.pyi": "tidy\n"}


async def test_lint_output_applies_the_whole_patch_before_ruff_runs() -> None:
    class ShowsConfig(FakeRuff):
        async def exec(self, argv: Sequence[str]) -> ExecResult:
            seen = f"{self.files['ruff.toml']} {self.files[argv[-1]]}"
            return ExecResult(exit_code=1, stdout=seen, stderr="")

        async def snapshot(self) -> "ShowsConfig":
            return ShowsConfig(self.files)

    base = ShowsConfig({"ruff.toml": "old-config", "app.py": "old"})
    changes = {"app.py": "new", "ruff.toml": "new-config"}

    assert await lint_output(cast(ExecSandbox, base), changes, "app.py") == "new-config new"
