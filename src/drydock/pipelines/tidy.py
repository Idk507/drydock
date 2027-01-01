"""Leave what a model wrote the way the repository's ruff wants it, so a fix that passes the
tests doesn't turn CI red on lint or formatting.

Only in a repository that configures ruff. A file is only tidied where it was clean before (or
is new), so a fix never restyles code it didn't write. Only ruff's safe fixes are applied, and
it runs inside the sandbox. If ruff can't run, the text is left as written.
"""

import tomllib
from collections.abc import Mapping
from pathlib import PurePosixPath

from drydock.sandbox.base import ExecSandbox, SandboxError

_CONFIG = ("ruff.toml", ".ruff.toml")
# (does the old text pass?, bring the new text in line)
_STEPS = (
    (("ruff", "check"), ("ruff", "check", "--fix", "--no-unsafe-fixes")),
    (("ruff", "format", "--check"), ("ruff", "format")),
)
_FLAGS = ("--no-cache", "--force-exclude", "--")  # "--": file names are not options


async def tidy(
    base: ExecSandbox, changes: Mapping[str, str], originals: Mapping[str, str]
) -> tuple[dict[str, str], tuple[str, ...]]:
    """`changes` as ruff leaves them, and the files that were clean before (or are new) but
    still fail `ruff check`. `originals` holds the old text of the files that existed."""
    paths = sorted(path for path in changes if path.endswith((".py", ".pyi")))
    if not paths or not await _uses_ruff(base, paths):
        return dict(changes), ()
    copy = await base.snapshot()
    try:
        # Judged before anything is written over the old text.
        clean = {
            (path, check): path not in originals or await _runs(copy, (*check, *_FLAGS, path))
            for path in paths
            for check, _ in _STEPS
        }
        # Ruff exits 2 when it can't load its config. That counts against a change only if it
        # could load it before.
        loaded = (await copy.exec((*_STEPS[0][0], *_FLAGS, "."))).exit_code != 2
        for path, content in changes.items():
            await copy.write_text(path, content)
        tidied = dict(changes)
        failing: list[str] = []
        for path in paths:
            for check, fix in _STEPS:
                if clean[path, check]:
                    await _runs(copy, (*fix, *_FLAGS, path))
            # Asked again after formatting. Exit 1 means findings; 2, a config the change
            # broke. Anything else means ruff couldn't run, which says nothing about the file.
            check = _STEPS[0][0]
            if clean[path, check]:
                code = (await copy.exec((*check, *_FLAGS, path))).exit_code
                if code == 1 or (code == 2 and loaded):
                    failing.append(path)
            tidied[path] = (await copy.read_bytes(path)).decode("utf-8")
        return tidied, tuple(failing)
    except (SandboxError, UnicodeDecodeError):
        return dict(changes), ()
    finally:
        await copy.close()


async def lint_output(base: ExecSandbox, changes: Mapping[str, str], path: str) -> str:
    """What `ruff check` prints for `path` on a throwaway copy of `base` with all of `changes`,
    as one of them may be ruff's own config."""
    copy = await base.snapshot()
    try:
        for name, content in changes.items():
            await copy.write_text(name, content)
        result = await copy.exec((*_STEPS[0][0], *_FLAGS, path))
        return f"{result.stdout}{result.stderr}".strip()[-800:]
    except SandboxError:
        return ""
    finally:
        await copy.close()


async def _runs(sandbox: ExecSandbox, argv: tuple[str, ...]) -> bool:
    result = await sandbox.exec(argv)
    return result.exit_code == 0 and not result.timed_out


async def _uses_ruff(sandbox: ExecSandbox, paths: list[str]) -> bool:
    """A ruff config in the root or in a folder above any of `paths`."""
    files = set(await sandbox.list_files())
    for folder in {parent for path in paths for parent in PurePosixPath(path).parents}:
        if any((folder / name).as_posix() in files for name in _CONFIG):
            return True
        pyproject = (folder / "pyproject.toml").as_posix()
        if pyproject in files:
            try:
                if "ruff" in tomllib.loads(await sandbox.read_text(pyproject)).get("tool", {}):
                    return True
            except (SandboxError, tomllib.TOMLDecodeError):
                pass
    return False
