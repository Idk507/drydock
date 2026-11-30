"""Drydock: issue in, verified pull request out."""

from importlib.metadata import version

# pyproject.toml is the only place the version number is written.
__version__ = version("drydock")

__all__ = ["__version__"]
