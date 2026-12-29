# Code graph for Drydock: research and approach (steps 1 and 2 built)

Written 2026-12-29. Figures below were read through a summarising fetch tool: check the source before
quoting one.

## Verdict

- **Worth trying, in a small form.** A graph mostly helps an agent find *where* to change code,
  especially across files. Gains in *fixed* issues are smaller and mixed, and cost can go up.
- **It will not fix our SWE-bench zero by itself.** That is held back first by the models and the
  free-tier quota we can use.
- **Build it only behind a switch, and keep it only if an A/B test shows a gain** (see "Go or no-go").

## What it is

A **code graph** stores a repository as things and the links between them.

| Nodes | Links |
|---|---|
| file, class, function, test, (later) issue, commit, PR | contains, imports, calls, inherits, tests, (later) fixed-by, changed-with |

So "who calls `total`?", "which tests reach this function?" and "what else changes when this does?"
become lookups instead of repeated text searches.

Related ideas that are often mixed up:

| Idea | Difference |
|---|---|
| Ontology | A formal schema of types, relations and rules, sometimes with inference. What tools call a "code graph" is usually a plain typed graph, not a true ontology |
| Code property graph (Joern) | Adds control and data flow. Made for security queries; heavier (needs a JDK) |
| LSP / SCIP index | Definitions and references, from a language-aware tool |
| Repo map (Aider) | A short ranked list of symbols put into the prompt |
| Embeddings | "Looks similar", with no explicit links |

## Evidence

| Study | What was measured | Result |
|---|---|---|
| [RepoGraph](https://arxiv.org/html/2410.14684v2) | SWE-bench Lite, added to four systems | Each resolved about 2 to 3 points more; cost up |
| [LocAgent](https://arxiv.org/html/2503.09089v2) | Finding the right files and functions | Top-5 files 94.2% against 90.2%. In its ablation, entity search mattered far more than walking links |
| [KGCompass](https://arxiv.org/html/2503.21710v3) | Graph including issues and PRs | 58.3% against 38.7% for the plain model (a weak baseline) |
| [Structural index](https://arxiv.org/html/2606.22417) | 91 tasks, index on or off | 50.4 against 41.9 resolved. Against a grep agent (45.3) the gain was not significant. The index also had semantic and keyword search |
| [TDAD](https://arxiv.org/html/2603.17973v2) | Test-to-code graph, 30B model | Test regressions 6.1% to 1.8%, but resolved fell 31% to 29% |
| [CodexGraph](https://arxiv.org/html/2408.03910v2) | SWE-bench Lite | Tied its baseline, with more tokens |
| [CodeGraph tool report](https://github.com/colbymchenry/codegraph/issues/3650) | Independent, not peer reviewed | One version: no gain, 8 to 12% more cost. A later one: small gain, fewer tokens |
| [Agentic grep](https://arxiv.org/html/2612.13150) | Locating code | Plain grep agents beat classic retrievers. No direct comparison with a graph |

Two limits matter for Python. Static call graphs miss many calls made at run time (dynamic dispatch,
`getattr`, fixtures, monkeypatching; one [study](https://arxiv.org/html/2610.39504) found about half
of observed edges), so **"no caller found" proves nothing**. I found no controlled study of what a
graph adds to PR review.

## Drydock today

- No graph, repo map or index. Agents search with `search.grep`, `fs.read` and `fs.list`.
- Four explorers (stack trace, symbols, tests, entry points) each have a $0.05 cap; a localizer ranks
  their candidates.
- The verifier runs the whole test suite for each patch.
- Memory recalls past fixes by file path.

## Proposed approach

**Build the index on the host from the files already copied into the sandbox**, using Python's `ast`.
Parsing does not run the repo's code, needs no new dependency and no image change. Store it in SQLite
beside the runs, keyed by file content, and re-parse only files that changed.

Offer it as extra tools next to grep, with short capped answers, and mark each link `exact`
(an import that resolves) or `guess` (matched by name only):

| Tool | Answers |
|---|---|
| `code.find(name)` | where a function or class is defined |
| `code.callers(symbol)` | who calls it |
| `code.related(path)` | what a file imports and what imports it |
| `code.tests_for(symbol)` | tests that reach it |

### What each feature would gain

| Feature | Use | Expected value | Risk |
|---|---|---|---|
| Explorers, localizer | find definitions, callers, tests | **Highest**: fewer turns, better candidates | a wrong `guess` link misleads a weak model |
| Fixers | see callers before changing a signature | Medium: fewer broken tests | more tokens per turn |
| Review | check callers the diff does not touch | Medium, unproven | false findings |
| Test running | run related tests first inside a fixer | Medium on speed (this repo's suite takes minutes) | **the verifier must still run everything** |
| Memory | attach lessons to a function, not only a file | Low to medium | extra complexity |
| Reproducer, judge, verifier | none | keep them independent | |

### Steps

1. **Index only**: parser, store, `drydock graph build|query`, unit tests. No agent uses it.
2. **Offline check, no model calls**: for SWE-bench instances we already have, can the graph plus the
   issue's names reach the files of the reference patch more often than name search alone?
3. **Tools for explorers and localizer**, behind `DRYDOCK_CODE_GRAPH`, off by default.
4. **A/B test**, then decide.
5. Only if it pays off: fixers and review, related-tests-first, then git co-change and issue/PR links.

Step 1 and 2 are small and cheap, and step 2 can stop the whole idea before any agent changes.

## Steps 1 and 2: built, and what step 2 showed

Built: `drydock graph build|query` (`src/drydock/codegraph/`) and
`python -m drydock.eval.localize_check`. No agent uses the graph.

Run once, 13 instances (every one with a local clone), method fixed beforehand, not tuned after:

| Ranking of the first changed file | hit@1 | hit@5 | hit@10 |
|---|---|---|---|
| Name search (BM25, file names, paths) | 6/13 | 10/13 | 10/13 |
| The same plus the graph | 5/13 | 10/13 | 10/13 |

Run again after a review fixed crashes and wrongly resolved imports (no scoring constant changed):
the same totals.

**The graph did not help here.** By the rule below this is not a reason to go on to step 3 as
planned. It is a small sample (3 repositories, mostly one-file patches) and it measures one fixed
way of adding graph evidence to a ranking, not an agent asking the graph questions.

On pylint (2,595 files) a first build takes about 47 s and an unchanged one about 7 s.

## How we measure it

The built-in `eval` cases are single-file, so a graph cannot help there. Use SWE-bench Lite, graph
off and on, **several runs each**. Record: right file found (top 1 and top 5), resolved, broken
tests, tool calls, tokens, time. Localization and tool-call counts are not in the reports today and
would be derived from the trace.

Without a stronger model we can measure step 2 and localization, but **not** a change in resolve rate.

## Go or no-go

Keep it only if, with the graph on, the right file is found noticeably more often **and** tokens do
not rise by more than about 10%, with no drop in resolved cases. Otherwise delete it: grep agents are
a strong baseline.

## Drawbacks

- More code to maintain, and an index that goes stale as fixers edit (needs refresh on write).
- Python only at first; other languages need tree-sitter.
- Hostile repos: the parser needs size and depth limits, and names taken from code must be treated as
  untrusted text, like every other file content.
- Small models may use extra tools badly or spend their budget on them.

## Not recommended now

Joern, a graph database, a hand-written ontology, and embeddings. Each adds setup or cost, and the
evidence above does not show they beat the small version for our use.
