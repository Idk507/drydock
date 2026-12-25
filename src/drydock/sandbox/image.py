"""A sandbox image that holds a project's dependencies.

The sandbox has no network, so what the tests import must be in the image. The versions come
from the project's `uv.lock`, so only build from a checkout you trust (its base branch, not a
pull request's head). Nothing of the project is executed: only wheels whose hashes match the
lock are installed. The project itself isn't installed: tests run its code from the copy in the
sandbox. Only its name and version are recorded, for code that asks `importlib.metadata`.
"""

import asyncio
import hashlib
import re
import tomllib
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory

from drydock.core.programs import find_program
from drydock.sandbox.base import SandboxError

BASE_IMAGE = "drydock-sandbox"
IMAGE_NAME = "drydock-sandbox-deps"
TIMEOUT_S = 1800
_EXPORT = (
    "uv", "export", "--frozen", "--all-groups", "--all-extras",
    "--no-emit-project", "--no-emit-workspace", "--no-header", "--no-annotate",
)  # fmt: skip


def metadata(pyproject: str) -> tuple[str, str]:
    """The project's `.dist-info` folder name and METADATA, or two empty strings."""
    try:
        project = tomllib.loads(pyproject).get("project", {})
    except tomllib.TOMLDecodeError as error:
        raise SandboxError(f"pyproject.toml can't be read: {error}") from error
    name, version = project.get("name"), project.get("version")
    # Both go into a path and a Dockerfile line, so nothing unusual is let through.
    if not (isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name)):
        return "", ""
    if not (isinstance(version, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+!_]*", version)):
        return "", ""  # a dynamic version would need the build backend to run
    folder = f"{re.sub(r'[-_.]+', '_', name).lower()}-{version}.dist-info"
    return folder, f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"


def dockerfile(base: str, dist_info: str = "") -> str:
    record = (
        f"COPY METADATA /usr/local/lib/python3.12/site-packages/{dist_info}/METADATA\n"
        if dist_info
        else ""
    )
    return (
        f"FROM {base}\n"
        "USER 0:0\n"
        "COPY requirements.txt /tmp/requirements.txt\n"
        "RUN pip install --no-cache-dir --require-hashes --only-binary=:all: "
        "-r /tmp/requirements.txt\n"
        f"{record}"
        # As an editable install would, for tests that start another Python. A .pth entry goes
        # after site-packages, so the repository can't stand in for pytest or a dependency.
        "COPY workspace.pth /usr/local/lib/python3.12/site-packages/drydock_workspace.pth\n"
        "USER 1000:1000\n"
    )


def checked(requirements: str) -> str:
    """No pip option or local path may ride along: each entry is a pinned package."""
    for line in requirements.splitlines():
        if line.startswith(("-", ".", "/")):
            raise SandboxError(f"the lock file exports an entry that isn't a package: {line[:80]}")
    return requirements


async def _run(argv: tuple[str, ...], cwd: Path) -> str:
    missing = f"{argv[0]} is not installed or not on PATH"
    program = find_program(argv[0])
    if program is None:
        raise SandboxError(missing)
    try:
        process = await asyncio.create_subprocess_exec(
            program,
            *argv[1:],
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as error:
        raise SandboxError(missing) from error
    try:
        async with asyncio.timeout(TIMEOUT_S):
            out, err = await process.communicate()
    except (TimeoutError, asyncio.CancelledError):
        process.kill()
        raise
    if process.returncode:
        tail = err.decode("utf-8", "replace").strip()[-1500:]
        raise SandboxError(f"{argv[0]} {argv[1]} failed: {tail}")
    return out.decode("utf-8", "replace")


async def build_image(repo: Path, *, base: str = BASE_IMAGE, tag: str = "") -> str:
    """Build the image for `repo` and return its name."""
    with TemporaryDirectory(prefix="drydock-image-") as folder:
        context, name = await _context(repo, Path(folder), base)
        name = tag or name
        await _run(("docker", "build", "--tag", name, "."), context)
    return name


async def built_image(repo: Path) -> str:
    """The name of the image `build_image` already made for `repo`'s files, or "". The name is a
    digest of what goes into the image, so one made from other dependencies is never taken."""
    with TemporaryDirectory(prefix="drydock-image-") as folder:
        context, name = await _context(repo, Path(folder), BASE_IMAGE)
        found = await _run(("docker", "image", "ls", "--quiet", name), context)
    return name if found.strip() else ""


async def _context(repo: Path, work: Path, base: str) -> tuple[Path, str]:
    """What `docker build` is sent for `repo`, written under `work`, and the image's name."""
    missing = [name for name in ("pyproject.toml", "uv.lock") if not (repo / name).is_file()]
    if missing:
        raise SandboxError(f"{repo} has no {' or '.join(missing)}: only uv projects are supported")
    for name in ("pyproject.toml", "uv.lock"):
        copy(repo / name, work / name)
    requirements = checked(await _run(_EXPORT, work))
    dist_info, record = metadata((work / "pyproject.toml").read_text(encoding="utf-8"))
    recipe = dockerfile(base, dist_info)
    digest = hashlib.sha256((recipe + requirements + record).encode()).hexdigest()[:12]
    # A context of its own, holding only the list: nothing else of the project is sent.
    context = work / "context"
    context.mkdir()
    (context / "requirements.txt").write_text(requirements, encoding="utf-8", newline="\n")
    if record:
        (context / "METADATA").write_text(record, encoding="utf-8", newline="\n")
    (context / "workspace.pth").write_text("/workspace/src\n", encoding="utf-8", newline="\n")
    (context / "Dockerfile").write_text(recipe, encoding="utf-8", newline="\n")
    return context, f"{IMAGE_NAME}:{digest}"
