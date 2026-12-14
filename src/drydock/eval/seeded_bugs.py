"""Ten small projects, each with one planted bug, to measure how often `drydock fix` works.

Each case has buggy code, tests that pass despite the bug, the issue a user would file, the
correct code and a hidden check. The hidden check is never shown to any agent: a fix only counts
if it passes it, so an agent's own reproduction test can't inflate the score.
"""

from pathlib import Path

from drydock.core.messages import FrozenModel

HIDDEN_TEST = "tests/test_hidden_check.py"


class SeededBug(FrozenModel):
    name: str
    module: str  # file name of the code, without .py
    buggy: str
    fixed: str
    existing_test: str  # passes on the buggy code
    hidden_test: str  # fails on the buggy code, passes on the fixed one
    issue: str

    def write(self, root: Path, *, code: str | None = None, hidden: bool = False) -> None:
        """Write the project under `root` (`code` replaces the buggy module)."""
        files = {
            f"{self.module}.py": self.buggy if code is None else code,
            f"tests/test_{self.module}.py": self.existing_test,
            "README.md": f"# {self.name}\n",
        }
        if hidden:
            files[HIDDEN_TEST] = self.hidden_test
        for relative, text in files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")


def _case(
    name: str, module: str, issue: str, template: str, bug: str, fix: str, good: str, hidden: str
) -> SeededBug:
    """`template` holds `@@` where the faulty line goes; tests are bodies using `module`."""
    header = f"from {module} import *\n\n\n"
    return SeededBug(
        name=name,
        module=module,
        issue=issue,
        buggy=template.replace("@@", bug),
        fixed=template.replace("@@", fix),
        existing_test=f"{header}def test_usual_case():\n    {good}\n",
        hidden_test=f"{header}def test_reported_case():\n    {hidden}\n",
    )


CASES: tuple[SeededBug, ...] = (
    _case(
        "pagination",
        "paging",
        "page_count(20, 10) returns 3, but twenty items with ten per page is two pages.",
        "def page_count(total, per_page):\n    @@\n",
        "return total // per_page + 1",
        "return -(-total // per_page)",
        "assert page_count(25, 10) == 3",
        "assert page_count(20, 10) == 2 and page_count(0, 10) == 0",
    ),
    _case(
        "median",
        "stats",
        "median([1, 2, 3, 4]) gives 3. For an even count it should average the middle two: 2.5.",
        "def median(values):\n    s = sorted(values)\n    n = len(s)\n    @@\n",
        "return s[n // 2]",
        "return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2",
        "assert median([3, 1, 2]) == 2",
        "assert median([1, 2, 3, 4]) == 2.5",
    ),
    _case(
        "slugify",
        "slugs",
        'slugify("Hello   World") returns "hello---world". Runs of spaces should become one dash.',
        "def slugify(text):\n    @@\n",
        'return text.strip().lower().replace(" ", "-")',
        'return "-".join(text.lower().split())',
        'assert slugify("Hello World") == "hello-world"',
        'assert slugify("Hello   World") == "hello-world"',
    ),
    _case(
        "shared-default",
        "basket",
        "Items added to one new basket show up in the next new basket. Calling add('a') and then "
        "add('b') without a basket should give ['b'] the second time.",
        "def add(item, basket=@@\n",
        "[]):\n    basket.append(item)\n    return basket",
        "None):\n    basket = [] if basket is None else basket\n    basket.append(item)\n"
        "    return basket",
        "assert add('x', []) == ['x']",
        "add('a')\n    assert add('b') == ['b']",
    ),
    _case(
        "leap-year",
        "calendar_rules",
        "is_leap(1900) says True, but 1900 was not a leap year.",
        "def is_leap(year):\n    @@\n",
        "return year % 4 == 0",
        "return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
        "assert is_leap(2024) and not is_leap(2023)",
        "assert not is_leap(1900) and is_leap(2000)",
    ),
    _case(
        "chunking",
        "chunks",
        "chunk([1,2,3,4,5], 2) drops the last element: I get [[1,2],[3,4]].",
        "def chunk(items, size):\n    @@\n",
        "return [items[i:i + size] for i in range(0, len(items) - size + 1, size)]",
        "return [items[i:i + size] for i in range(0, len(items), size)]",
        "assert chunk([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]",
        "assert chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
    ),
    _case(
        "duration",
        "durations",
        'format_seconds(3605) prints "1:0:5". It should be "1:00:05".',
        "def format_seconds(total):\n    hours, rest = divmod(total, 3600)\n"
        "    minutes, seconds = divmod(rest, 60)\n    @@\n",
        'return f"{hours}:{minutes}:{seconds}"',
        'return f"{hours}:{minutes:02}:{seconds:02}"',
        "assert format_seconds(45296) == '12:34:56'",
        "assert format_seconds(3605) == '1:00:05'",
    ),
    _case(
        "unique",
        "dedupe",
        "unique([3, 1, 3, 2]) returns the items in a different order. It should keep the order "
        "of first appearance: [3, 1, 2].",
        "def unique(items):\n    @@\n",
        "return sorted(set(items))",
        "return list(dict.fromkeys(items))",
        "assert unique([1, 2, 2]) == [1, 2]",
        "assert unique([3, 1, 3, 2]) == [3, 1, 2]",
    ),
    _case(
        "discount",
        "pricing_rules",
        "A 100% discount still charges the customer. price_after(50, 100) should be 0.",
        "def price_after(price, percent):\n    @@\n",
        "if not 0 <= percent < 100:\n        return price\n"
        "    return price * (100 - percent) / 100",
        "if not 0 <= percent <= 100:\n        return price\n"
        "    return price * (100 - percent) / 100",
        "assert price_after(50, 10) == 45",
        "assert price_after(50, 100) == 0",
    ),
    _case(
        "word-count",
        "words",
        'word_count("The the THE") reports three different words. Case should be ignored.',
        "def word_count(text):\n    counts = {}\n    @@\n    return counts\n",
        "for word in text.split():\n        counts[word] = counts.get(word, 0) + 1",
        "for word in text.lower().split():\n        counts[word] = counts.get(word, 0) + 1",
        "assert word_count('a b a') == {'a': 2, 'b': 1}",
        "assert word_count('The the THE') == {'the': 3}",
    ),
)
