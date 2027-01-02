"""Where one target repository's signals, learned skills and proposals are kept: under
`DRYDOCK_RUNS_DIR`, never inside the target repository."""

import re
from hashlib import sha256
from pathlib import Path


def repo_data(runs_dir: Path, key: str) -> Path:
    """The folder for the repository `key` names (`memory.repo_key`). The hash keeps two
    repositories whose names read alike apart."""
    slug = re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")[-40:]
    digest = sha256(key.encode("utf-8", "replace")).hexdigest()[:8]
    return runs_dir / "improve" / f"{slug}-{digest}"
