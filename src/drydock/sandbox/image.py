"""A sandbox image that holds a project's dependencies.

The sandbox has no network, so what the tests import must be in the image. The versions come
from the project's `uv.lock`, or, without one, are resolved from its `requirements*.txt` files
or `pyproject.toml`. Only build from a checkout you trust (its base branch, not a pull
request's head). Nothing of the project is executed: only wheels whose hashes were
locked or resolved are installed. The project itself isn't installed: tests run its code from
the copy in the sandbox. Only its name and version
are recorded, for code that asks `importlib.metadata`.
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
_COMPILE = (
    "uv", "pip", "compile", "--generate-hashes", "--only-binary=:all:", "--no-config",
    "--python-version=3.12", "--python-platform=linux", "--no-header", "--no-annotate",
    "requirements.in",
)  # fmt: skip
REQUIREMENT_FILES = (
    "requirements.txt",
    "requirements-dev.txt",
    "requirements_dev.txt",
    "dev-requirements.txt",
    "requirements-test.txt",
    "requirements_test.txt",
    "test-requirements.txt",
)
INPUT_FILES = ("pyproject.toml", "uv.lock", *REQUIREMENT_FILES)
# A name, extras, versions and markers: nothing that names a file, an address or an option.
# Spaces only, never `\s`: a second line could be `--no-binary`, and uv would then run a source
# package's build on the host.
_REQUIREMENT = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*[ \t]*(?:\[[A-Za-z0-9._, \t-]*\])?"
    r"[ \t]*[<>=!~0-9A-Za-z.*,+() \t]*(?:;[A-Za-z0-9._'\"<>=!~,() \t-]*)?"
)
_ARCHIVE = re.compile(r"(?i)\.(whl|zip|tar|gz|bz2|xz|tgz)$")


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


def unlocked_requirements(repo: Path) -> str:
    """What a project without a `uv.lock` asks for: its requirements files, else what its
    `pyproject.toml` lists. Only plain named packages pass; uv is never given the files
    themselves, so their options and indexes can't apply."""
    lines: list[str] = []
    files = [repo / name for name in REQUIREMENT_FILES if (repo / name).is_file()]
    try:
        for file in files:
            for line in file.read_text(encoding="utf-8-sig").splitlines():
                line = re.sub(r"(^|\s)#.*$", "", line).strip()
                # The project isn't installed, and the other listed files are read anyway.
                included = line.removeprefix("-r ").removeprefix("./").strip()
                if line != "-e ." and not (
                    line.startswith("-r ") and included in REQUIREMENT_FILES
                ):
                    lines.append(line)
        if not files:
            lines = _declared(repo / "pyproject.toml")
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise SandboxError(f"the dependency list can't be read: {error}") from error
    wanted = [line.strip() for line in lines if line.strip()]
    for line in wanted:
        if not _REQUIREMENT.fullmatch(line) or _ARCHIVE.search(line):
            raise SandboxError(f"only plain package requirements are supported, not: {line[:80]}")
    return "".join(f"{line}\n" for line in (wanted if files else sorted(set(wanted))))


def _declared(pyproject: Path) -> list[str]:
    if not pyproject.is_file():
        return []
    document = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = document.get("project", {})
    if "dependencies" in project.get("dynamic", ()):
        raise SandboxError("its dependencies are dynamic: add a uv.lock or requirements.txt")
    groups = [
        project.get("dependencies", []),
        *project.get("optional-dependencies", {}).values(),
        *document.get("dependency-groups", {}).values(),
    ]
    # A group may include another by a table; that other group is listed here anyway.
    return [line for group in groups for line in group if isinstance(line, str)]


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
        work = Path(folder)
        context, name = await _context(repo, work, base)
        if not (repo / "uv.lock").is_file():
            resolved = checked(await _run(_COMPILE, work))
            (context / "requirements.txt").write_text(resolved, encoding="utf-8", newline="\n")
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
    """What `docker build` is sent for `repo`, written under `work`, and the image's name.
    Without a lock file the list is still to be resolved, and the name comes from what was
    asked for, so a new release upstream doesn't change it."""
    locked = (repo / "uv.lock").is_file()
    if locked:
        if not (repo / "pyproject.toml").is_file():
            raise SandboxError(f"{repo} has a uv.lock but no pyproject.toml")
        for name in ("pyproject.toml", "uv.lock"):
            copy(repo / name, work / name)
        requirements = checked(await _run(_EXPORT, work))
    else:
        requirements = unlocked_requirements(repo)
        if not requirements:
            raise SandboxError(f"{repo} has no uv.lock and lists no dependencies to install")
        (work / "requirements.in").write_text(requirements, encoding="utf-8", newline="\n")
    pyproject = repo / "pyproject.toml"
    dist_info, record = (
        metadata(pyproject.read_text(encoding="utf-8")) if pyproject.is_file() else ("", "")
    )
    recipe = dockerfile(base, dist_info)
    source = recipe + requirements + record + ("" if locked else "unlocked")
    digest = hashlib.sha256(source.encode()).hexdigest()[:12]
    # A context of its own, holding only the list: nothing else of the project is sent.
    context = work / "context"
    context.mkdir()
    (context / "requirements.txt").write_text(requirements, encoding="utf-8", newline="\n")
    if record:
        (context / "METADATA").write_text(record, encoding="utf-8", newline="\n")
    (context / "workspace.pth").write_text("/workspace/src\n", encoding="utf-8", newline="\n")
    (context / "Dockerfile").write_text(recipe, encoding="utf-8", newline="\n")
    return context, f"{IMAGE_NAME}:{digest}"
