"""Where one target repository's signals, learned skills and proposals are kept: under
`DRYDOCK_RUNS_DIR`, never inside the target repository."""

import re
from hashlib import sha256
from pathlib import Path

from drydock.core.learned import NO_LEARNED, Learned
from drydock.core.plugins import load_plugins


def repo_data(runs_dir: Path, key: str) -> Path:
    """The folder for the repository `key` names (`memory.repo_key`). The hash keeps two
    repositories whose names read alike apart."""
    slug = re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")[-40:]
    digest = sha256(key.encode("utf-8", "replace")).hexdigest()[:8]
    return runs_dir / "improve" / f"{slug}-{digest}"


LEARNED = "learned"


def load_learned(runs_dir: Path, repo: Path, key: str) -> Learned:
    """The learned skills for the checkout `repo`: a plugin folder that may only name its own
    skills for fixers, reviewers and the reproducer. Raises `ValueError` rather than load part
    of it, or anything from inside the target repository."""
    folder = repo_data(runs_dir, key) / LEARNED
    if not folder.exists():
        return NO_LEARNED
    plugin = load_plugins([folder], repo=_checkout_root(repo)).loaded[0]
    manifest = plugin.manifest
    if manifest.fixers or manifest.protected_files:
        raise ValueError(f"{folder}: a learned folder can't add fixers or protected files")
    own = {skill.name: skill for skill in plugin.skills}
    wanted = (manifest.fixer_skills, manifest.reviewer_skills, manifest.reproducer_skills)
    if foreign := sorted({name for names in wanted for name in names} - set(own)):
        raise ValueError(f"{folder}: not a learned skill: {', '.join(foreign)}")
    fixer, reviewer, reproducer = (tuple(own[name] for name in names) for names in wanted)
    learned = Learned(fixer=fixer, reviewer=reviewer, reproducer=reproducer)
    learned.check_size()
    return learned


def check_outside(runs_dir: Path, repo: Path, key: str) -> None:
    """Raises `ValueError` if signals, proposals or traces would be read from inside the target
    checkout: a repository can ship its own `runs` folder."""
    root = _checkout_root(repo)
    for folder in (runs_dir, repo_data(runs_dir, key)):
        real = folder.resolve()  # through links
        # By identity, not by spelling: case and short names name the same folder.
        if any(part.is_dir() and part.samefile(root) for part in (real, *real.parents)):
            raise ValueError(
                f"{folder} is inside the target repository, which is not trusted: set "
                "DRYDOCK_RUNS_DIR to an absolute folder outside it"
            )


def _checkout_root(repo: Path) -> Path:
    """The whole checkout `repo` is in: a subfolder's neighbours are no more trusted than it.
    A repository at or above the home folder (dotfiles) is the user's own, not the target."""
    real = repo.resolve()
    home = Path.home().resolve()
    for part in (real, *real.parents):
        if (part / ".git").exists():
            return real if home.is_relative_to(part) else part
    return real
