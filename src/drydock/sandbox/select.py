"""The one place a sandbox is created from a repository, so every command obeys
`DRYDOCK_SANDBOX` (`docker`, the default, or `openshell`).

Choosing OpenShell is what accepts its one gap: it can't cap a sandbox's disk. It is warned about
here. Everything else stays with the provider, which refuses what it can't enforce, and a failure
is never answered by falling back to the other backend or to another image.
"""

import sys
from collections.abc import Sequence
from functools import cache
from pathlib import Path

from drydock.config import SandboxBackend
from drydock.sandbox.base import SandboxError
from drydock.sandbox.docker_provider import DockerSandbox
from drydock.sandbox.image import BASE_IMAGE
from drydock.sandbox.openshell_provider import OpenShellSandbox
from drydock.sandbox.policy import SandboxPolicy

DISK_WARNING = (
    "Warning: DRYDOCK_SANDBOX=openshell: OpenShell can't cap a sandbox's disk use. The size is "
    "only checked after each command, so one command can fill the host's Docker disk. "
    "Use the Docker sandbox (the default) for code you don't trust with that."
)


@cache  # once per process: an eval creates many sandboxes
def warn_disk_gap() -> None:
    print(DISK_WARNING, file=sys.stderr)  # not stdout: `mcp-serve` speaks its protocol there


async def create_sandbox(
    repo: Path,
    policy: SandboxPolicy,
    *,
    backend: SandboxBackend,
    exclude: Sequence[Path] = (),
) -> DockerSandbox:
    """A sandbox holding a copy of `repo`. `OpenShellSandbox` is a `DockerSandbox` subclass."""
    if backend == "docker":
        return await DockerSandbox.create(repo, policy, exclude=exclude)
    warn_disk_gap()
    try:
        return await OpenShellSandbox.create(repo, policy, exclude=exclude, accept_disk_gap=True)
    except SandboxError as error:
        if policy.image == BASE_IMAGE:
            raise
        raise SandboxError(
            f"{error}\nThe OpenShell sandbox could not start with the image {policy.image!r}. It "
            "takes images from the Docker engine inside WSL, and a project's dependency image "
            "may not work with it. Set DRYDOCK_SANDBOX=docker to use that image."
        ) from None
