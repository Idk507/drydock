"""Plugins: extra skills and fixers, as data, from folders the user names.

A plugin is a folder:

    plugin.toml      what it adds (below)
    skills/*.md      skills, in the same format as Drydock's own

    name = "my-plugin"
    version = "0.1.0"
    description = "One line."
    reproducer_skills = ["my-skill"]     # offered to the reproducer
    fixer_skills = ["my-skill"]          # offered to every fixer
    reviewer_skills = ["my-skill"]       # offered to every reviewer
    protected_files = ["*.test.js"]      # fixers can't write these, on top of the built-in list

    [[fixers]]                           # one more fixer, beside the built-in three
    hint = "javascript"
    approach = "How this fixer should go about it."
    skills = ["my-skill"]

**A plugin can only add.** No code from it is imported or run by Drydock, and there is no key for
hooks, tools, budgets, models, the sandbox policy or the image: an unknown key is an error.
Skills and approaches are instructions the model follows, so a plugin is as trusted as the person
who names it. It is never looked for in the target repository, and one inside it is refused.
"""

import tomllib
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Annotated

from pydantic import Field, StringConstraints

from drydock.core.messages import FrozenModel
from drydock.core.skills import Skill, builtin_skills, parse_skill
from drydock.sandbox.base import path_matches

MANIFEST = "plugin.toml"
MAX_FILE_BYTES = 100_000
MAX_SKILLS = 10
MAX_FIXERS = 3  # each one is a whole extra agent to pay for

Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=40)]
Line = Annotated[str, StringConstraints(min_length=1, max_length=200)]


class PluginFixer(FrozenModel):
    hint: Name
    approach: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    skills: tuple[Name, ...] = ()


class Manifest(FrozenModel):
    name: Name
    version: Line
    description: Line
    reproducer_skills: tuple[Name, ...] = ()
    fixer_skills: tuple[Name, ...] = ()
    reviewer_skills: tuple[Name, ...] = ()
    protected_files: tuple[Line, ...] = Field(default=(), max_length=30)
    fixers: tuple[PluginFixer, ...] = Field(default=(), max_length=MAX_FIXERS)


class Plugin(FrozenModel):
    path: str
    manifest: Manifest
    skills: tuple[Skill, ...] = ()


class Plugins(FrozenModel):
    """Every loaded plugin together. Empty by default, which changes nothing."""

    loaded: tuple[Plugin, ...] = ()

    @property
    def skills(self) -> tuple[Skill, ...]:
        return tuple(skill for plugin in self.loaded for skill in plugin.skills)

    @property
    def fixers(self) -> dict[str, PluginFixer]:
        return {fixer.hint: fixer for p in self.loaded for fixer in p.manifest.fixers}

    @property
    def reproducer_skills(self) -> tuple[str, ...]:
        names = (name for p in self.loaded for name in p.manifest.reproducer_skills)
        return tuple(dict.fromkeys(names))

    @property
    def offered(self) -> dict[str, tuple[Skill, ...]]:
        """The guides for existing fixers and reviewers, for `Spawner.offered`."""
        found: dict[str, dict[str, Skill]] = {}
        for plugin in self.loaded:
            known = {s.name: s for s in (*builtin_skills(), *plugin.skills)}
            manifest = plugin.manifest
            for role, names in (
                ("fixer", manifest.fixer_skills),
                ("reviewer", manifest.reviewer_skills),
            ):
                for name in names:
                    found.setdefault(role, {})[name] = known[name]
        return {role: tuple(skills.values()) for role, skills in found.items()}

    def protects(self, path: str) -> bool:
        """Whether some plugin keeps fixers from writing `path`. Case-insensitive."""
        lower = path.lower()
        name = lower.rsplit("/", 1)[-1]
        return any(
            path_matches(lower, pattern.lower()) or path_matches(name, pattern.lower())
            for plugin in self.loaded
            for pattern in plugin.manifest.protected_files
        )


NO_PLUGINS = Plugins()


def load_plugins(
    folders: Sequence[Path], *, repo: Path, reserved_hints: Collection[str] = ()
) -> Plugins:
    """Load the named folders. Raises `ValueError` rather than load part of a plugin.

    `repo` is the target repository: nothing is read from inside it."""
    loaded: list[Plugin] = []
    names: set[str] = set()
    skills = {skill.name for skill in builtin_skills()}  # a plugin can't replace one
    hints = set(reserved_hints)
    for folder in folders:
        try:
            plugin = _load(folder, repo)
        except (OSError, ValueError) as error:
            raise ValueError(f"plugin {folder}: {error}") from None
        _claim(names, plugin.manifest.name, "plugin", folder)
        for skill in plugin.skills:
            _claim(skills, skill.name, "skill", folder)
        for fixer in plugin.manifest.fixers:
            _claim(hints, fixer.hint, "fixer", folder)
        # Only its own skills or the built-in ones: not another plugin's, whatever the order.
        known = {s.name for s in (*builtin_skills(), *plugin.skills)}
        wanted = [*plugin.manifest.reproducer_skills]
        wanted += [*plugin.manifest.fixer_skills, *plugin.manifest.reviewer_skills]
        wanted += [name for fixer in plugin.manifest.fixers for name in fixer.skills]
        if unknown := sorted(set(wanted) - known):
            raise ValueError(f"plugin {folder}: unknown skill(s): {', '.join(unknown)}")
        loaded.append(plugin)
    return Plugins(loaded=tuple(loaded))


def _claim(taken: set[str], name: str, kind: str, folder: Path) -> None:
    if name in taken:
        raise ValueError(f"plugin {folder}: the {kind} name {name!r} is already taken")
    taken.add(name)


def _load(folder: Path, repo: Path) -> Plugin:
    if not folder.is_dir():
        raise ValueError("not a directory")
    root = folder.resolve()
    if _inside(root, repo):
        raise ValueError("it is inside the target repository, which is not trusted")
    manifest = Manifest.model_validate(
        tomllib.loads(_checked(root / MANIFEST, root, repo).read_text(encoding="utf-8-sig"))
    )
    files = sorted((root / "skills").glob("*.md"))
    if len(files) > MAX_SKILLS:
        raise ValueError(f"more than {MAX_SKILLS} skills")
    skills = tuple(parse_skill(_checked(path, root, repo)) for path in files)
    return Plugin(path=str(root), manifest=manifest, skills=skills)


def _checked(path: Path, root: Path, repo: Path) -> Path:
    """A plugin's file, refused if a link takes it out of the plugin or into the repository."""
    if not path.is_file():
        raise ValueError(f"no such file: {path.name}")
    real = path.resolve()
    if not real.is_relative_to(root) or _inside(real, repo):
        raise ValueError(f"{path.name} links to somewhere outside the plugin")
    if real.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path.name} is larger than {MAX_FILE_BYTES} bytes")
    return path


def _inside(path: Path, folder: Path) -> bool:
    # By identity, not by spelling: case, short names and mapped drives all name the same folder.
    return folder.is_dir() and any(part.samefile(folder) for part in (path, *path.parents))
