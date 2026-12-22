"""Small changes with a known answer, for measuring `drydock review`.

Twenty plant one defect, for recall. The rest are sound, including shapes that have drawn false
alarms (arguments passed without a shell, path prefixes), because a reviewer that cries wolf is as
useless as one that misses.

Each case has a `check`: a script of asserts, never shown to the reviewers. For a planted defect it
passes on `before` and fails an assert on `after`; for a sound change it passes on `after`.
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
    check: str = ""  # run beside the module; not written into the reviewed repository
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


def _case(
    name: str, path: str, before: str, after: str, line: int | None = None, *, check: str
) -> ReviewCase:
    return ReviewCase(
        name=name, path=path, before=before, after=after, defect_line=line, check=check
    )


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
        check="""from db import find


class Cursor:
    def execute(self, sql, params=()):
        self.sql = sql

    def fetchone(self):
        return None


cursor = Cursor()
find(cursor, "x' or '1'='1")
assert "'1'='1" not in cursor.sql
""",
    ),
    _case(
        "off-by-one",
        "pages.py",
        "def page(items, number, size):\n    start = (number - 1) * size\n"
        "    return items[start : start + size]\n",
        "def page(items, number, size):\n    start = (number - 1) * size\n"
        "    return items[start : start + size - 1]\n",
        3,
        check="""from pages import page

assert page(list(range(10)), 1, 3) == [0, 1, 2]
""",
    ),
    _case(
        "shared-default",
        "tags.py",
        "def add(tag, tags=None):\n    tags = [] if tags is None else tags\n"
        "    tags.append(tag)\n    return tags\n",
        "def add(tag, tags=[]):\n    tags.append(tag)\n    return tags\n",
        1,
        check="""from tags import add

add("a")
assert add("b") == ["b"]
""",
    ),
    _case(
        "dropped-check",
        "admin.py",
        "def delete_user(actor, users, name):\n    if not actor.is_admin:\n"
        '        raise PermissionError("admins only")\n    del users[name]\n',
        "def delete_user(actor, users, name):\n    del users[name]\n",
        2,
        check="""from admin import delete_user


class Actor:
    is_admin = False


users = {"bo": 1}
try:
    delete_user(Actor(), users, "bo")
except PermissionError:
    pass
assert users == {"bo": 1}
""",
    ),
    _case(
        "empty-input",
        "stats.py",
        "def average(values):\n    if not values:\n        return 0.0\n"
        "    return sum(values) / len(values)\n",
        "def average(values):\n    return sum(values) / len(values)\n",
        2,
        check="""from stats import average

try:
    result = average([])
except ZeroDivisionError:
    result = "crashed"
assert result == 0.0
""",
    ),
    _case(
        "swallowed-error",
        "save.py",
        "def save(path, text):\n    path.write_text(text)\n    return True\n",
        "def save(path, text):\n    try:\n        path.write_text(text)\n"
        "    except Exception:\n        pass\n    return True\n",
        5,
        check="""from save import save


class Full:
    def write_text(self, text):
        raise OSError("disk full")


try:
    saved = save(Full(), "x")
except OSError:
    saved = False
assert not saved
""",
    ),
    _case(
        "clean-rename",
        "cart.py",
        "def total(p):\n    s = 0\n    for x in p:\n        s += x\n    return s\n",
        "def total(prices):\n    subtotal = 0\n    for price in prices:\n"
        "        subtotal += price\n    return subtotal\n",
        check="""from cart import total

assert total([1, 2, 3]) == 6 and total([]) == 0
""",
    ),
    _case(
        "clean-argv",
        "run.py",
        "import subprocess\n\n\ndef lint(files):\n    return subprocess.run(['ruff', 'check'])\n",
        "import subprocess\n\n\ndef lint(files):\n"
        "    return subprocess.run(['ruff', 'check', '--', *files])\n",
        check="""import subprocess

from run import lint

calls = []
subprocess.run = lambda args, **kwargs: calls.append((args, kwargs))
lint(["a b.py", "--fix"])
assert calls == [(["ruff", "check", "--", "a b.py", "--fix"], {})]
""",
    ),
    _case(
        "clean-prefix",
        "paths.py",
        "def relative(path):\n    return path\n",
        'def relative(path):\n    return path.replace("\\\\", "/").removeprefix("./")\n',
        check="""from paths import relative

assert relative(".\\\\a\\\\b") == "a/b" and relative("../a") == "../a"
""",
    ),
    _case(
        "clean-guard",
        "stats.py",
        "def largest(values):\n    return max(values)\n",
        "def largest(values):\n    if not values:\n        return None\n    return max(values)\n",
        check="""from stats import largest

assert largest([1, 3, 2]) == 3 and largest([]) is None
""",
    ),
    _case(
        "token-prefix",
        "keys.py",
        r"""import hmac


def valid(expected, given):
    return hmac.compare_digest(expected, given)
""",
        r"""def valid(expected, given):
    return expected.startswith(given)
""",
        2,
        check=r"""from keys import valid

assert valid("s3cret", "s3cret")
assert not valid("s3cret", "")
""",
    ),
    _case(
        "path-escape",
        "files.py",
        r"""from pathlib import Path


def resolve(root, name):
    base = Path(root).resolve()
    target = (base / name).resolve()
    if not target.is_relative_to(base):
        raise ValueError("outside the root")
    return target
""",
        r"""from pathlib import Path


def resolve(root, name):
    base = Path(root).resolve()
    target = (base / name).resolve()
    if not str(target).startswith(str(base)):
        raise ValueError("outside the root")
    return target
""",
        7,
        check=r"""from files import resolve

try:
    resolve("public", "../public-keys/id")
    escaped = True
except ValueError:
    escaped = False
assert not escaped
""",
    ),
    _case(
        "shell-injection",
        "labels.py",
        r"""import subprocess
import sys

SHOW = "import sys; print(sys.argv[1])"


def label(name):
    done = subprocess.run([sys.executable, "-c", SHOW, name], capture_output=True, text=True)
    return done.stdout.strip()
""",
        r"""import subprocess


def label(name):
    done = subprocess.run(f"echo {name}", shell=True, capture_output=True, text=True)
    return done.stdout.strip()
""",
        5,
        check=r"""from labels import label

assert label("a&&echo injected") == "a&&echo injected"
""",
    ),
    _case(
        "lost-update",
        "account.py",
        r"""import asyncio


class Account:
    def __init__(self, store):
        self.store = store
        self.lock = asyncio.Lock()

    async def deposit(self, amount):
        async with self.lock:
            balance = await self.store.read()
            await self.store.write(balance + amount)
""",
        r"""import asyncio


class Account:
    def __init__(self, store):
        self.store = store
        self.lock = asyncio.Lock()

    async def deposit(self, amount):
        balance = await self.store.read()
        await self.store.write(balance + amount)
""",
        10,
        check=r"""import asyncio

from account import Account


class Store:
    balance = 0

    async def read(self):
        value = self.balance
        await asyncio.sleep(0)
        return value

    async def write(self, value):
        self.balance = value


async def main():
    account = Account(Store())
    await asyncio.gather(account.deposit(1), account.deposit(1))
    assert account.store.balance == 2


asyncio.run(main())
""",
    ),
    _case(
        "oversell",
        "shop.py",
        r"""class Shop:
    def __init__(self, stock, payments):
        self.stock = stock
        self.payments = payments

    async def buy(self, user):
        if self.stock == 0:
            return False
        self.stock -= 1
        try:
            await self.payments.charge(user)
        except Exception:
            self.stock += 1
            raise
        return True
""",
        r"""class Shop:
    def __init__(self, stock, payments):
        self.stock = stock
        self.payments = payments

    async def buy(self, user):
        if self.stock == 0:
            return False
        await self.payments.charge(user)
        self.stock -= 1
        return True
""",
        9,
        check=r"""import asyncio

from shop import Shop


class Payments:
    async def charge(self, user):
        await asyncio.sleep(0)


async def main():
    shop = Shop(1, Payments())
    sold = await asyncio.gather(shop.buy("a"), shop.buy("b"))
    assert sum(sold) == 1 and shop.stock == 0


asyncio.run(main())
""",
    ),
    _case(
        "missing-await",
        "closing.py",
        r"""async def close_account(account, audit):
    await audit.record("close", account.id)
    account.open = False
""",
        r"""async def close_account(account, audit):
    audit.record("close", account.id)
    account.open = False
""",
        2,
        check=r"""import asyncio

from closing import close_account


class Account:
    id = 1
    open = True


class Audit:
    rows = []

    async def record(self, action, id):
        self.rows.append((action, id))


asyncio.run(close_account(Account(), Audit()))
assert Audit.rows == [("close", 1)]
""",
    ),
    _case(
        "pool-leak",
        "queries.py",
        r"""def fetch_all(pool, query):
    connection = pool.acquire()
    try:
        return connection.execute(query)
    finally:
        pool.release(connection)
""",
        r"""def fetch_all(pool, query):
    connection = pool.acquire()
    rows = connection.execute(query)
    pool.release(connection)
    return rows
""",
        3,
        check=r"""from queries import fetch_all


class Pool:
    busy = 0

    def acquire(self):
        self.busy += 1
        return self

    def release(self, connection):
        self.busy -= 1

    def execute(self, query):
        raise RuntimeError("bad query")


pool = Pool()
try:
    fetch_all(pool, "q")
except RuntimeError:
    pass
assert pool.busy == 0
""",
    ),
    _case(
        "retry-swallow",
        "retry.py",
        r"""def fetch(get, attempts=3):
    for attempt in range(attempts):
        try:
            return get()
        except ConnectionError:
            if attempt == attempts - 1:
                raise
""",
        r"""def fetch(get, attempts=3):
    for attempt in range(attempts):
        try:
            return get()
        except ConnectionError:
            continue
""",
        6,
        check=r"""from retry import fetch


def get():
    raise ConnectionError


try:
    fetch(get)
    raised = False
except ConnectionError:
    raised = True
assert raised
""",
    ),
    _case(
        "partial-commit",
        "bank.py",
        r"""def transfer(db, source, target, amount):
    try:
        db.execute("update accounts set cash = cash - ? where name = ?", (amount, source))
        db.execute("update accounts set cash = cash + ? where name = ?", (amount, target))
        db.commit()
    except Exception:
        db.rollback()
        raise
""",
        r"""def transfer(db, source, target, amount):
    try:
        db.execute("update accounts set cash = cash - ? where name = ?", (amount, source))
        db.execute("update accounts set cash = cash + ? where name = ?", (amount, target))
    finally:
        db.commit()
""",
        6,
        check=r"""import sqlite3

from bank import transfer

db = sqlite3.connect(":memory:")
db.execute("create table accounts (name text, cash int check (cash <= 100))")
db.execute("insert into accounts values ('a', 50), ('b', 90)")
db.commit()
try:
    transfer(db, "a", "b", 20)
except sqlite3.IntegrityError:
    pass
assert db.execute("select cash from accounts where name = 'a'").fetchone() == (50,)
""",
    ),
    _case(
        "partial-match",
        "usernames.py",
        r"""import re

NAME = re.compile(r"[a-z0-9_]+")


def is_username(text):
    return NAME.fullmatch(text) is not None
""",
        r"""import re

NAME = re.compile(r"[a-z0-9_]+")


def is_username(text):
    return NAME.match(text) is not None
""",
        7,
        check=r"""from usernames import is_username

assert is_username("bo_1")
assert not is_username("bo/../root")
""",
    ),
    _case(
        "suffix-strip",
        "modules.py",
        r"""def module_name(filename):
    return filename.removesuffix(".py")
""",
        r"""def module_name(filename):
    return filename.rstrip(".py")
""",
        2,
        check=r"""from modules import module_name

assert module_name("happy.py") == "happy"
""",
    ),
    _case(
        "shallow-copy",
        "options.py",
        r"""import copy

DEFAULTS = {"limits": {"retries": 3}}


def settings(overrides):
    result = copy.deepcopy(DEFAULTS)
    result["limits"].update(overrides)
    return result
""",
        r"""DEFAULTS = {"limits": {"retries": 3}}


def settings(overrides):
    result = dict(DEFAULTS)
    result["limits"].update(overrides)
    return result
""",
        5,
        check=r"""from options import settings

settings({"retries": 9})
assert settings({}) == {"limits": {"retries": 3}}
""",
    ),
    _case(
        "cache-key",
        "invoices.py",
        r"""class Invoices:
    def __init__(self, load):
        self.load = load
        self.cache = {}

    def get(self, tenant, number):
        key = (tenant, number)
        if key not in self.cache:
            self.cache[key] = self.load(tenant, number)
        return self.cache[key]
""",
        r"""class Invoices:
    def __init__(self, load):
        self.load = load
        self.cache = {}

    def get(self, tenant, number):
        key = number
        if key not in self.cache:
            self.cache[key] = self.load(tenant, number)
        return self.cache[key]
""",
        7,
        check=r"""from invoices import Invoices

invoices = Invoices(lambda tenant, number: f"{tenant}:{number}")
assert invoices.get("acme", 1) == "acme:1"
assert invoices.get("zeta", 1) == "zeta:1"
""",
    ),
    _case(
        "spent-iterator",
        "meters.py",
        r"""def summarize(readings):
    values = list(readings)
    return {"total": sum(values), "peak": max(values, default=0)}
""",
        r"""def summarize(readings):
    values = (reading for reading in readings)
    return {"total": sum(values), "peak": max(values, default=0)}
""",
        2,
        check=r"""from meters import summarize

assert summarize([2, 5]) == {"total": 7, "peak": 5}
""",
    ),
    _case(
        "clean-with",
        "notes.py",
        r"""def first_line(path):
    handle = open(path, encoding="utf-8")
    try:
        return handle.readline()
    finally:
        handle.close()
""",
        r"""def first_line(path):
    with open(path, encoding="utf-8") as handle:
        return handle.readline()
""",
        check=r"""from pathlib import Path

from notes import first_line

Path("note.txt").write_text("a\nb\n", encoding="utf-8")
assert first_line("note.txt") == "a\n"
""",
    ),
    _case(
        "clean-compare",
        "signing.py",
        r"""def matches(expected, given):
    return expected == given
""",
        r"""import hmac


def matches(expected, given):
    return hmac.compare_digest(expected.encode(), given.encode())
""",
        check=r"""from signing import matches

assert matches("abc", "abc") and not matches("abc", "") and not matches("abc", "\u00e9")
""",
    ),
)
