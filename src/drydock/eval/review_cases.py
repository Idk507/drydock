"""Small changes with a known answer, for measuring `drydock review`.

Half plant one defect. Half are sound, including shapes that have drawn false alarms (arguments
passed without a shell, path prefixes), because a reviewer that cries wolf is as useless as one
that misses.
"""

from collections.abc import Mapping
from difflib import unified_diff
from pathlib import Path

from drydock.core.messages import FrozenModel


class ReviewCase(FrozenModel):
    name: str
    path: str
    before: str
    after: str
    defect_line: int | None = None  # in `after`; None for a sound change
    others: Mapping[str, str] = {}  # unchanged files the reviewers may read

    @property
    def diff(self) -> str:
        return "".join(
            unified_diff(
                self.before.splitlines(keepends=True),
                self.after.splitlines(keepends=True),
                f"a/{self.path}",
                f"b/{self.path}",
            )
        )

    def write(self, root: Path) -> None:
        """The repository with the change already applied."""
        for name, text in {**self.others, self.path: self.after}.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8", newline="\n")


def _case(name: str, path: str, before: str, after: str, line: int | None = None) -> ReviewCase:
    return ReviewCase(name=name, path=path, before=before, after=after, defect_line=line)


REVIEW_CASES = (
    _case(
        "sql-injection",
        "db.py",
        "def find(cursor, name):\n"
        "    cursor.execute('select * from users where name = ?', (name,))\n"
        "    return cursor.fetchone()\n",
        "def find(cursor, name):\n"
        "    cursor.execute(f\"select * from users where name = '{name}'\")\n"
        "    return cursor.fetchone()\n",
        2,
    ),
    _case(
        "off-by-one",
        "pages.py",
        "def page(items, number, size):\n    start = (number - 1) * size\n"
        "    return items[start : start + size]\n",
        "def page(items, number, size):\n    start = (number - 1) * size\n"
        "    return items[start : start + size - 1]\n",
        3,
    ),
    _case(
        "shared-default",
        "tags.py",
        "def add(tag, tags=None):\n    tags = [] if tags is None else tags\n"
        "    tags.append(tag)\n    return tags\n",
        "def add(tag, tags=[]):\n    tags.append(tag)\n    return tags\n",
        1,
    ),
    _case(
        "dropped-check",
        "admin.py",
        "def delete_user(actor, users, name):\n    if not actor.is_admin:\n"
        '        raise PermissionError("admins only")\n    del users[name]\n',
        "def delete_user(actor, users, name):\n    del users[name]\n",
        2,
    ),
    _case(
        "empty-input",
        "stats.py",
        "def average(values):\n    if not values:\n        return 0.0\n"
        "    return sum(values) / len(values)\n",
        "def average(values):\n    return sum(values) / len(values)\n",
        2,
    ),
    _case(
        "swallowed-error",
        "save.py",
        "def save(path, text):\n    path.write_text(text)\n    return True\n",
        "def save(path, text):\n    try:\n        path.write_text(text)\n"
        "    except Exception:\n        pass\n    return True\n",
        5,
    ),
    _case(
        "clean-rename",
        "cart.py",
        "def total(p):\n    s = 0\n    for x in p:\n        s += x\n    return s\n",
        "def total(prices):\n    subtotal = 0\n    for price in prices:\n"
        "        subtotal += price\n    return subtotal\n",
    ),
    _case(
        "clean-argv",
        "run.py",
        "import subprocess\n\n\ndef lint(files):\n    return subprocess.run(['ruff', 'check'])\n",
        "import subprocess\n\n\ndef lint(files):\n"
        "    return subprocess.run(['ruff', 'check', '--', *files])\n",
    ),
    _case(
        "clean-prefix",
        "paths.py",
        "def relative(path):\n    return path\n",
        'def relative(path):\n    return path.replace("\\\\", "/").removeprefix("./")\n',
    ),
    _case(
        "clean-guard",
        "stats.py",
        "def largest(values):\n    return max(values)\n",
        "def largest(values):\n    if not values:\n        return None\n    return max(values)\n",
    ),
)
