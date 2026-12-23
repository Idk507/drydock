"""Run the secret check before every push from every repository of this user.

    python scripts/install_global_hook.py              # install, or update the copied checker
    python scripts/install_global_hook.py --uninstall

It copies `check_secrets.py` under `~/.config/git-secret-guard` and points the global
`core.hooksPath` there. With that set, git ignores `.git/hooks`, so every hook installed here
hands over to the repository's own `.git/hooks/<name>`. A repository with its own local
`core.hooksPath` overrides the global one and is NOT covered.
"""

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

MARKER = "# installed by git-secret-guard"
CHECKER = "check_secrets.py"

# Left out on purpose: `push-to-checkout` and `proc-receive` change what git does merely by
# existing, and `fsmonitor-watchman` is found through `core.fsmonitor`, not the hooks path.
HOOKS = (
    "applypatch-msg",
    "pre-applypatch",
    "post-applypatch",
    "pre-commit",
    "pre-merge-commit",
    "prepare-commit-msg",
    "commit-msg",
    "post-commit",
    "pre-rebase",
    "post-checkout",
    "post-merge",
    "pre-push",
    "pre-receive",
    "update",
    "post-receive",
    "post-update",
    "reference-transaction",
    "pre-auto-gc",
    "post-rewrite",
    "sendemail-validate",
    "post-index-change",
    "p4-changelist",
    "p4-prepare-changelist",
    "p4-post-changelist",
    "p4-pre-submit",
)

# The repository's own hook: `--git-path hooks` would answer with the global directory.
FIND_REPO_HOOK = """common=$(git rev-parse --git-common-dir 2>/dev/null) || common=
repo_hook="$common/hooks/{name}"
"""


def hooks_dir() -> Path:
    return Path.home() / ".config" / "git-secret-guard" / "hooks"


def chain_script(name: str) -> str:
    return (
        f"#!/bin/sh\n{MARKER}\n"
        + FIND_REPO_HOOK.format(name=name)
        + '[ -n "$common" ] && [ -x "$repo_hook" ] || exit 0\nexec "$repo_hook" "$@"\n'
    )


def pre_push_script(python: str, checker: str) -> str:
    # Both the check and the repository's hook need the ref list, so stdin is saved first.
    return (
        f"#!/bin/sh\n{MARKER}\n"
        "refs=$(mktemp) || exit 1\n"
        "trap 'rm -f \"$refs\"' EXIT\n"
        'cat > "$refs" || exit 1\n'
        f'{shlex.quote(python)} -I {shlex.quote(checker)} < "$refs" || exit $?\n'
        + FIND_REPO_HOOK.format(name="pre-push")
        + '[ -n "$common" ] && [ -x "$repo_hook" ] || exit 0\n"$repo_hook" "$@" < "$refs"\n'
    )


def global_hooks_path() -> str | None:
    result = subprocess.run(
        ["git", "config", "--global", "--includes", "--get", "core.hooksPath"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode == 1:
        return None
    result.check_returncode()
    return result.stdout.rstrip("\n")


def is_ours(value: str) -> bool:
    return bool(value) and Path(value).expanduser().resolve() == hooks_dir().resolve()


def install() -> int:
    target = hooks_dir()
    existing = global_hooks_path()
    if existing is not None and not is_ours(existing):
        print(
            f"Not installed: the global core.hooksPath is already {existing!r}.\n"
            "Remove it yourself, or call the checker from your own pre-push hook.",
            file=sys.stderr,
        )
        return 1
    target.mkdir(parents=True, exist_ok=True)
    checker = target.parent / CHECKER
    shutil.copyfile(Path(__file__).resolve().with_name(CHECKER), checker)
    # The base interpreter, so that deleting a project's virtual environment doesn't break pushes.
    python = Path(getattr(sys, "_base_executable", None) or sys.executable).as_posix()
    for name in HOOKS:
        script = (
            pre_push_script(python, checker.as_posix())
            if name == "pre-push"
            else chain_script(name)
        )
        hook = target / name
        hook.write_text(script, encoding="utf-8", newline="\n")
        hook.chmod(0o755)
    subprocess.run(["git", "config", "--global", "core.hooksPath", target.as_posix()], check=True)
    print(f"Installed: global core.hooksPath is {target.as_posix()}")
    print(
        "Not covered: repositories with their own local core.hooksPath, which overrides this one.\n"
        "Find one with: git config --local --get core.hooksPath"
    )
    return 0


def uninstall() -> int:
    target = hooks_dir()
    existing = global_hooks_path()
    if existing is not None and is_ours(existing):
        subprocess.run(["git", "config", "--global", "--unset", "core.hooksPath"], check=True)
    elif existing is not None:
        print(f"Left the global core.hooksPath alone: it is {existing!r}, not ours.")
    for name in HOOKS:
        hook = target / name
        if hook.is_file() and MARKER in hook.read_text(encoding="utf-8", errors="replace"):
            hook.unlink()
    (target.parent / CHECKER).unlink(missing_ok=True)
    for folder in (target, target.parent):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    print("Uninstalled.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--uninstall", action="store_true", help="remove the global hook")
    return uninstall() if parser.parse_args().uninstall else install()


if __name__ == "__main__":
    sys.exit(main())
