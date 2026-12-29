"""Does the code graph find the file to change more often than searching for names does?

    uv run python -m drydock.eval.localize_check lite.jsonl --repos C:\\swe\\repos

No model is called and no repository code runs. For each SWE-bench-Lite instance whose clone
exists, `base_commit` is checked out into a temporary folder and its Python files (test files
excluded) are ranked from `problem_statement` alone, two ways. The reference patch is used only
to score the rankings. The method and its constants were fixed before the first run.

Terms: identifiers in the issue, without common English words and Python keywords. One that looks
like code (has `_`, a digit, inner capitals, a dot, backticks, or is called) weighs 2, others 1.

Baseline ("grep"): BM25 (k1=1.2, b=0.75) over the whole identifiers of each file, so rare terms
count most; plus 2 x idf when a term is the file's name, 1 x idf when it is one of its folders;
plus a large bonus for a file the issue names by path (as in a traceback). Divided by the best.

Graph: the baseline score, plus
  0.5  x definitions: idf of each term the file defines (a class or function; dotted names
       narrow it), shared among the defining files, ignored above 5 of them; divided by the best;
  0.25 x neighbours: the sum of (score so far) over the 20 best files linked to it by an import,
       call or base class (weight 1 exact, 0.25 guess), over the square root of its own number of
       links so that hubs don't win; divided by the best.

hit@k: at least one changed file of the reference patch is in the first k. Files the patch adds
and files that are not Python can't be ranked and are not counted.
"""

import argparse
import asyncio
import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from drydock.codegraph.models import Confidence
from drydock.codegraph.parse import FileFacts, parse_source
from drydock.codegraph.resolve import is_test_path, resolve
from drydock.codegraph.scan import SourceFile, scan_repo
from drydock.eval.swebench_lite import Instance, checkout, has_commit, load_instances
from drydock.sandbox.base import SandboxError

K1, B = 1.2, 0.75
NAME_BONUS, FOLDER_BONUS, PATH_BONUS = 2.0, 1.0, 100.0
DEFINITION_WEIGHT, NEIGHBOUR_WEIGHT, GUESS_LINK = 0.5, 0.25, 0.25
MAX_DEFINING, SEEDS = 5, 20
CUTS = (1, 5, 10)

_STOP = frozenset(
    """
    about above after again all also an and any are as at be because been before being below
    between both but by can cannot could did do does doing down during each few for from further
    had has have having he her here hers him his how however if in into is it its itself just me
    more most my no nor not now of off on once only or other our out over own same she should so
    some such than that the their them then there these they this those through to too under until
    up use used uses using very was we were what when where which while who why will with would you
    your expected actual behavior behaviour bug issue example error version following code file
    python steps reproduce output result results like get set new one two see way need want work
    works working run running line call called
    false none true and as assert async await break class continue def del elif else except
    finally for from global if import in is lambda nonlocal not or pass raise return try while
    with yield self cls int str list dict print len
    """.split()  # noqa: SIM905
)
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_PATH = re.compile(r"[\w./\\-]+\.py\b")
_TICKED = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)
_CALLED = re.compile(r"([A-Za-z_]\w{2,})\(")
_DIFF = re.compile(r"^diff --git a/(.+?) b/(.+)\n(new file mode)?", re.MULTILINE)


@dataclass(frozen=True)
class Terms:
    words: dict[str, float]  # identifier -> weight
    dotted: tuple[str, ...]
    paths: tuple[str, ...]


def issue_terms(text: str) -> Terms:
    paths = tuple(dict.fromkeys(p.replace("\\", "/") for p in _PATH.findall(text)))
    dotted = tuple(dict.fromkeys(d for d in _DOTTED.findall(text) if not d.endswith(".py")))
    marked = {
        w for block in _TICKED.findall(text) if "\n" not in block for w in _WORD.findall(block)
    }
    marked |= set(_CALLED.findall(text))
    marked |= {part for name in dotted for part in name.split(".")}
    words: dict[str, float] = {}
    for word in _WORD.findall(text):
        if word.lower() in _STOP:
            continue
        code = word in marked or "_" in word.strip("_") or any(c.isdigit() for c in word)
        code = code or (any(c.isupper() for c in word[1:]) and not word.isupper())
        words[word] = 2.0 if code else 1.0
    return Terms(words, dotted, paths)


def patched_files(patch: str) -> tuple[str, ...]:
    """The existing Python files a patch changes."""
    return tuple(
        dict.fromkeys(
            old for old, _, added in _DIFF.findall(patch) if not added and old.endswith(".py")
        )
    )


class Ranker:
    def __init__(self, files: Sequence[SourceFile]) -> None:
        facts = {
            f.path: parse_source(f.data, is_test_file=is_test_path(f.path)) or FileFacts()
            for f in files
        }
        self.candidates = [f.path for f in files if not is_test_path(f.path)]
        self.counts = {
            f.path: Counter(_WORD.findall(f.data.decode("utf-8", errors="replace")))
            for f in files
            if not is_test_path(f.path)
        }
        self.lengths = {path: sum(c.values()) for path, c in self.counts.items()}
        self.average = sum(self.lengths.values()) / max(len(self.lengths), 1) or 1.0
        self.frequency = Counter(word for c in self.counts.values() for word in c)
        self.definitions: dict[str, list[tuple[str, str]]] = {}
        for path in self.candidates:
            for d in facts[path].defs:
                name = d.qualname.rpartition(".")[2]
                self.definitions.setdefault(name, []).append((path, d.qualname))
        self.links: dict[str, dict[str, float]] = {path: {} for path in self.candidates}
        for (kind, src, dst), confidence in resolve(facts).items():
            if kind in ("imports", "calls", "inherits"):
                self._link(src[0], dst[0], confidence)

    def _link(self, a: str, b: str, confidence: Confidence) -> None:
        if a == b or a not in self.links or b not in self.links:
            return
        weight = 1.0 if confidence == "exact" else GUESS_LINK
        for one, other in ((a, b), (b, a)):
            self.links[one][other] = max(weight, self.links[one].get(other, 0.0))

    def _idf(self, word: str) -> float:
        total, found = len(self.candidates), self.frequency.get(word, 0)
        return math.log(1 + (total - found + 0.5) / (found + 0.5))

    def _baseline(self, terms: Terms) -> dict[str, float]:
        scores: dict[str, float] = {}
        for path in self.candidates:
            counts, parts = self.counts[path], PurePosixPath(path).with_suffix("").parts
            norm = K1 * (1 - B + B * self.lengths[path] / self.average)
            score = 0.0
            for word, weight in terms.words.items():
                idf = weight * self._idf(word)
                if tf := counts.get(word, 0):
                    score += idf * tf * (K1 + 1) / (tf + norm)
                if word == parts[-1]:
                    score += NAME_BONUS * idf
                elif word in parts[:-1]:
                    score += FOLDER_BONUS * idf
            scores[path] = score
        scores = _scaled(scores)
        for named in terms.paths:
            tail = named.lstrip("./")
            # A traceback holds the path on someone's machine: match its longest ending.
            pieces = tail.split("/")
            for start in range(len(pieces)):
                ending = "/".join(pieces[start:])
                found = [p for p in self.candidates if p == ending or p.endswith(f"/{ending}")]
                if found:
                    if len(found) <= MAX_DEFINING:
                        for path in found:
                            scores[path] += PATH_BONUS / len(found)
                    break
        return scores

    def _defined(self, terms: Terms) -> dict[str, float]:
        scores: dict[str, float] = dict.fromkeys(self.candidates, 0.0)
        for word, weight in terms.words.items():
            found = self.definitions.get(word, [])
            # `Cart.checkout` picks that method among every `checkout`.
            for name in terms.dotted:
                owner, _, last = name.rpartition(".")
                if last == word:
                    suffix = f"{owner.rpartition('.')[2]}.{word}"
                    narrowed = [
                        (path, q)
                        for path, q in found
                        if q == suffix
                        or q.endswith(f".{suffix}")
                        or PurePosixPath(path).stem == owner.rpartition(".")[2]
                    ]
                    found = narrowed or found
            paths = {path for path, _ in found}
            if 0 < len(paths) <= MAX_DEFINING:
                for path in paths:
                    scores[path] += weight * self._idf(word) / len(paths)
        return _scaled(scores)

    def rank(self, terms: Terms, *, graph: bool) -> list[str]:
        """The candidates with any evidence, best first."""
        scores = self._baseline(terms)
        if graph:
            defined = self._defined(terms)
            first = {p: scores[p] + DEFINITION_WEIGHT * defined[p] for p in scores}
            near: dict[str, float] = dict.fromkeys(scores, 0.0)
            for seed in _order(first)[:SEEDS]:
                for other, weight in self.links[seed].items():
                    near[other] += min(first[seed], 2.0) * weight
            near = {p: v / math.sqrt(len(self.links[p]) or 1) for p, v in near.items()}
            near = _scaled(near)
            scores = {p: first[p] + NEIGHBOUR_WEIGHT * near[p] for p in first}
        return _order(scores)


def _scaled(scores: dict[str, float]) -> dict[str, float]:
    best = max(scores.values(), default=0.0)
    return {path: value / best for path, value in scores.items()} if best > 0 else scores


def _order(scores: dict[str, float]) -> list[str]:
    return sorted((p for p in scores if scores[p] > 0), key=lambda p: (-scores[p], p))


def _rank_of(ranking: list[str], gold: tuple[str, ...]) -> int | None:
    return next((i for i, path in enumerate(ranking, 1) if path in gold), None)


Row = tuple[str, int | None, int | None]  # instance, rank of the first changed file: both ways


def report(rows: Sequence[Row]) -> str:
    cuts = "  ".join(f"@{k}" for k in CUTS)
    lines = [
        "rank of the first changed file; hit@1, hit@5, hit@10 as y/.",
        f"{'instance':32} {'baseline':>8} {cuts:11}  {'graph':>6} {cuts}",
    ]
    for name, baseline, graph in rows:
        cells = []
        for rank in (baseline, graph):
            hits = "   ".join("y" if rank and rank <= k else "." for k in CUTS)
            cells.append((str(rank) if rank else "-", hits))
        lines.append(f"{name:32} {cells[0][0]:>8} {cells[0][1]:11}  {cells[1][0]:>6} {cells[1][1]}")
    for label, column in (("baseline", 1), ("graph", 2)):
        ranks = [row[column] for row in rows]
        totals = ", ".join(
            f"hit@{k} {sum(isinstance(r, int) and r <= k for r in ranks)}/{len(rows)}" for k in CUTS
        )
        lines.append(f"{label}: {totals}")
    return "\n".join(lines)


async def check(instances: Sequence[Instance], repos: Path) -> list[Row]:
    rows: list[Row] = []
    for instance in instances:
        clone = repos / instance.folder
        if not clone.is_dir() or not await has_commit(clone, instance.base_commit):
            continue
        # On Windows git's read-only pack files can outlive the cleanup: not worth failing for.
        with TemporaryDirectory(prefix="drydock-loc-", ignore_cleanup_errors=True) as folder:
            root = Path(folder) / "repo"
            await checkout(clone, instance.base_commit, root)
            scan = scan_repo(root)
            ranker = Ranker(scan.files)
        gold = tuple(p for p in patched_files(instance.patch) if p in ranker.counts)
        if not gold:
            print(f"{instance.instance_id}: no rankable file in the patch", file=sys.stderr)
            continue
        if scan.truncated or scan.skipped:
            print(f"{instance.instance_id}: not every file was read", file=sys.stderr)
        terms = issue_terms(instance.problem_statement)
        baseline, graph = (_rank_of(ranker.rank(terms, graph=g), gold) for g in (False, True))
        rows.append((instance.instance_id, baseline, graph))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m drydock.eval.localize_check",
        description="Compare file localization with and without the code graph. No model calls.",
    )
    parser.add_argument("dataset", type=Path, help="SWE-bench-Lite as JSONL")
    parser.add_argument("--repos", type=Path, required=True, help="folder of owner__name clones")
    args = parser.parse_args(argv)
    try:
        instances = sorted(load_instances(args.dataset), key=lambda i: i.instance_id)
        rows = asyncio.run(check(instances, args.repos.resolve()))
    except (OSError, ValueError, SandboxError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if not rows:
        print("Error: no instance has a clone here", file=sys.stderr)
        return 2
    print(report(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
