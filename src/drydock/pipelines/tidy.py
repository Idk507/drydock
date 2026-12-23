"""Leave what a model wrote the way the repository's ruff wants it, so a fix that passes the
tests doesn't turn CI red on lint or formatting.

Only in a repository that configures ruff. A file is only tidied where it was clean before (or
is new), so a fix never restyles code it didn't write. Only ruff's safe fixes are applied, and
it runs inside the sandbox. If ruff can't run, the text is left as written.
"""

from collections.abc import Mapping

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
) -> dict[str, str]:
    """`changes` as ruff leaves them. `originals` holds the old text of the files that existed."""
    paths = sorted(path for path in changes if path.endswith(".py"))
    if not paths or not await _uses_ruff(base):
        return dict(changes)
    copy = await base.snapshot()
    try:
        # Judged before anything is written over the old text.
        clean = {
            (path, check): path not in originals or await _runs(copy, (*check, *_FLAGS, path))
            for path in paths
            for check, _ in _STEPS
        }
        for path, content in changes.items():
            await copy.write_text(path, content)
        tidied = dict(changes)
        for path in paths:
            for check, fix in _STEPS:
                if clean[path, check]:
                    await _runs(copy, (*fix, *_FLAGS, path))
            tidied[path] = (await copy.read_bytes(path)).decode("utf-8")
        return tidied
    except (SandboxError, UnicodeDecodeError):
        return dict(changes)
    finally:
        await copy.close()


async def _runs(sandbox: ExecSandbox, argv: tuple[str, ...]) -> bool:
    result = await sandbox.exec(argv)
    return result.exit_code == 0 and not result.timed_out


async def _uses_ruff(sandbox: ExecSandbox) -> bool:
    files = set(await sandbox.list_files())
    if not files.isdisjoint(_CONFIG):
        return True
    if "pyproject.toml" not in files:
        return False
    try:
        return "[tool.ruff" in await sandbox.read_text("pyproject.toml")
    except SandboxError:
        return False
