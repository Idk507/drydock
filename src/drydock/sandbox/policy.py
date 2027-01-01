"""What a sandbox may do. One description for every provider, deny by default.

A provider must enforce every field or refuse to start: a policy that is silently weakened is
worse than an error.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from drydock.core.messages import FrozenModel


class SandboxPolicy(FrozenModel):
    """Limits for one sandbox. The defaults are the strictest useful ones."""

    network: Literal["none", "allowlist"] = "none"
    allow_hosts: tuple[str, ...] = ()  # only with network="allowlist"
    memory_mb: int = Field(default=1024, ge=64, le=16_384)
    cpus: float = Field(default=1.0, gt=0, le=16)
    max_processes: int = Field(default=256, ge=16, le=4096)
    exec_timeout_s: float = Field(default=120.0, gt=0, le=3600)  # unless a call asks otherwise
    # The longest any command may run. Unset: 1800, or `exec_timeout_s` if that is longer.
    max_exec_timeout_s: float | None = Field(default=None, gt=0, le=3600)
    lifetime_s: int = Field(default=3600, ge=60, le=86_400)  # then the sandbox ends itself
    max_output_bytes: int = Field(default=5_000_000, ge=1_000, le=10_000_000)
    workspace_mb: int = Field(default=512, ge=16, le=8192)
    image: str = "drydock-sandbox"  # built from docker/sandbox.Dockerfile: Python, git, pytest

    @property
    def timeout_ceiling_s(self) -> float:
        """A set maximum caps. Without one, raising the default alone is enough."""
        if self.max_exec_timeout_s is not None:
            return self.max_exec_timeout_s
        return max(1800.0, self.exec_timeout_s)

    def command_timeout(self, asked_s: float | None) -> float:
        """The time limit for one command that asked for `asked_s`."""
        return min(self.exec_timeout_s if asked_s is None else asked_s, self.timeout_ceiling_s)

    @model_validator(mode="after")
    def _hosts_match_network(self) -> Self:
        if self.network == "allowlist" and not self.allow_hosts:
            raise ValueError('network="allowlist" needs allow_hosts')
        if self.network == "none" and self.allow_hosts:
            raise ValueError('allow_hosts has no effect with network="none"; set "allowlist"')
        return self

    @model_validator(mode="after")
    def _image_is_not_an_option(self) -> Self:
        # The image name lands on a command line.
        if not self.image or self.image.startswith("-") or any(c.isspace() for c in self.image):
            raise ValueError(f"not an image name: {self.image!r}")
        return self
