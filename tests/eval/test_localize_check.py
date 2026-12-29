import json
import subprocess
from pathlib import Path

import pytest

from drydock.codegraph.scan import SourceFile
from drydock.eval.localize_check import (
    Ranker,
    issue_terms,
    main,
    patched_files,
    report,
)

FILES = {
    "shop/__init__.py": "",
    "shop/cart.py": "from shop.money import total\nclass Cart:\n    def checkout(self):\n"
    "        return total([])\n",
    "shop/money.py": "def total(items):\n    return sum(items)\n",
    "shop/words.py": "NOTE = 'checkout checkout'\n",
    "tests/test_cart.py": "from shop.cart import Cart\n\ndef test_checkout():\n    Cart()\n",
}
PATCH = (
    "diff --git a/shop/money.py b/shop/money.py\n--- a/shop/money.py\n+++ b/shop/money.py\n"
    "diff --git a/shop/new.py b/shop/new.py\nnew file mode 100644\n"
    "diff --git a/CHANGES.rst b/CHANGES.rst\n"
)


def sources() -> list[SourceFile]:
    return [SourceFile(path, text.encode()) for path, text in FILES.items()]


def test_issue_terms_keep_identifiers_and_drop_plain_words() -> None:
    terms = issue_terms("The `Cart.checkout` call returns the wrong value from shop/money.py")
    assert {"Cart", "checkout", "Cart.checkout", "money"} <= set(terms.words) | set(terms.dotted)
    assert "the" not in terms.words
    assert terms.paths == ("shop/money.py",)
    assert terms.words["Cart"] > terms.words["wrong"]


def test_patched_files_are_the_changed_python_files() -> None:
    assert patched_files(PATCH) == ("shop/money.py",)


def test_the_graph_ranks_a_definition_and_its_neighbour() -> None:
    ranker = Ranker(sources())
    terms = issue_terms("`checkout` is broken")
    baseline, graph = ranker.rank(terms, graph=False), ranker.rank(terms, graph=True)
    assert "tests/test_cart.py" not in baseline + graph  # tests are never the fix
    assert set(baseline) <= set(graph)
    assert graph.index("shop/cart.py") <= baseline.index("shop/cart.py")  # defines it
    # no word of the issue is in it: only the call from `checkout` leads there
    assert "shop/money.py" in graph and "shop/money.py" not in baseline


def test_report_counts_hits() -> None:
    text = report([("a", 1, 1), ("b", 7, 3), ("c", None, 11)])
    assert "hit@1" in text
    assert "baseline: hit@1 1/3, hit@5 1/3, hit@10 2/3" in text
    assert "graph: hit@1 1/3, hit@5 2/3, hit@10 2/3" in text


def git(root: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    done = subprocess.run(
        ["git", "-C", str(root), *identity, *args], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def test_the_check_runs_on_a_clone_and_leaves_it_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clone = tmp_path / "repos" / "o__shop"
    for path, text in FILES.items():
        target = clone.joinpath(*path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    git(clone, "init", "--quiet")
    git(clone, "add", ".")
    git(clone, "commit", "--quiet", "-m", "base")
    line = {
        "instance_id": "o__shop-1",
        "repo": "o/shop",
        "base_commit": git(clone, "rev-parse", "HEAD"),
        "problem_statement": "`total` in shop/money.py is wrong",
        "test_patch": "",
        "FAIL_TO_PASS": ["t"],
        "PASS_TO_PASS": [],
        "patch": PATCH,
    }
    absent = line | {"instance_id": "o__gone-1", "repo": "o/gone"}
    dataset = tmp_path / "lite.jsonl"
    dataset.write_text(f"{json.dumps(line)}\n{json.dumps(absent)}\n", encoding="utf-8")
    assert main([str(dataset), "--repos", str(tmp_path / "repos")]) == 0
    out = capsys.readouterr().out
    assert "o__shop-1" in out and "o__gone-1" not in out
    assert "baseline: hit@1 1/1" in out
    assert git(clone, "status", "--porcelain") == ""
