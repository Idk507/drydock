from collections.abc import Sequence
from typing import cast

from drydock.pipelines.tidy import tidy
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
        unclean = "messy" in self.files[path]
        if "--check" in argv or (argv[1] == "check" and "--fix" not in argv):
            return ExecResult(exit_code=int(unclean), stdout="", stderr="")
        self.files[path] = self.files[path].replace("messy", "tidy")
        return ExecResult(exit_code=0, stdout="", stderr="")

    async def snapshot(self) -> "FakeRuff":
        copy = FakeRuff(self.files)
        copy.ran = self.ran
        return copy

    async def close(self) -> None:
        pass


async def run(files: dict[str, str], changes: dict[str, str]) -> tuple[dict[str, str], FakeRuff]:
    base = FakeRuff(files)
    originals = {path: text for path, text in files.items() if path in changes}
    return await tidy(cast(ExecSandbox, base), changes, originals), base


async def test_a_clean_file_and_a_new_one_are_left_clean() -> None:
    files = {"pyproject.toml": CONFIG, "app.py": "good\n"}

    tidied, base = await run(files, {"app.py": "messy\n", "tests/test_new.py": "messy\n"})

    assert tidied == {"app.py": "tidy\n", "tests/test_new.py": "tidy\n"}
    assert base.files == files  # only a copy was written to


async def test_a_file_that_was_already_unclean_is_not_restyled() -> None:
    files = {"ruff.toml": "", "app.py": "messy\n"}

    tidied, _ = await run(files, {"app.py": "messy, changed\n"})

    assert tidied == {"app.py": "messy, changed\n"}


async def test_nothing_runs_in_a_repository_without_ruff() -> None:
    tidied, base = await run({"pyproject.toml": "[project]\n"}, {"app.py": "messy\n"})

    assert tidied == {"app.py": "messy\n"}
    assert not base.ran


async def test_a_config_in_a_folder_above_the_file_counts() -> None:
    files = {"pyproject.toml": "[project]\n", "pkg/ruff.toml": ""}

    tidied, _ = await run(files, {"pkg/src/app.py": "messy\n"})

    assert tidied == {"pkg/src/app.py": "tidy\n"}
