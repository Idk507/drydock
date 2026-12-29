# Plan: cross-run memory and wider functionality

Status: 2026-12-29. Phases 1 to 4 are built in part (see the ROADMAP progress log); 5 and 6 are not.

## 1. Where Drydock is today

Flow: triage -> 4 explorers -> localizer -> reproducer (test must fail on base) -> up to 3 fixers ->
deterministic verifier -> review -> PR Author -> draft PR. `fix-ci`, `steward` and `review` reuse parts of it.

Each run saves `runs/<id>/state.json` and `trace.jsonl`. Nothing is read by a later run. For memory:

- `state.json` has no repo identity, base commit or issue text.
- Rejected patches, their reasons and `NEEDS_INFO` reasons are not saved.
- There is no index across runs.

## 2. What others do

| System | Idea we take |
|---|---|
| GitHub Copilot memory | A fact carries code citations (`file:line`), checked against the code before use |
| SWE-Exp | Learn from failed attempts too; inject few experiences (1 did better than 2 or 4) |
| ExpeRepair | Two stores: concrete past repairs, and short general insights (capped, edited over time) |
| MemGovern | Cards with a searchable index part and a detail part; the agent opens only what it needs |
| Greptile, CodeRabbit | Learn from review replies and reactions |
| Claude Ship | Repo rules (`REVIEW.md`); PR Steward also handles review comments and merge conflicts |

## 3. Memory design

**Host-side store** (never inside the target repo or sandbox): one SQLite file with FTS5 search, keyed by repo.
No new dependency and no extra model calls to search it.

Three kinds of record (Pydantic models):

| Kind | Content | Written when |
|---|---|---|
| `Episode` | issue summary, error type, files and symbols, repro test, winning patch, cost | a run is verified |
| `Pitfall` | approach tried and why the verifier rejected it; why a run ended `NEEDS_INFO` | a run fails |
| `Insight` | short repo fact with citations ("tests need `--extra dev`") | after any run, and from PR feedback |

**Feedback:** `drydock memory sync` reads each draft PR's outcome. Merged raises a record's weight,
closed lowers it, and review comments become insights.

**Recall:** rank by shared files, symbols, error type and text (BM25). Then:

1. Drop records whose cited file or symbol is gone.
2. Explorers and localizer get up to 5 past locations.
3. Fixers get 1 episode, up to 3 pitfalls and the repo's insights.
4. Reviewer gets insights. The reproduction judge gets nothing, so it stays independent.

All recalled text is fenced as untrusted data, because it comes from issues and model output.

**Automatic by default**, with no approval step. `drydock memory list | show | forget | add | export | import | sync`
lets you inspect and correct it. `--no-memory` turns it off.

**Backfill (not built):** rebuild episodes from old traces where possible.

## 4. Wider functionality (removing limits)

| Today | Change |
|---|---|
| pytest only | Test-runner interface; add `unittest`, then Jest/Vitest and `go test` |
| Fixed caps: 5 files, 200 lines, turns, tokens, $ and time | All configurable (`drydock.toml`, flags), current values as defaults |
| `fix` handles only type "bug" | Feature and refactor path with acceptance tests |
| Image needs `uv.lock` | Also `requirements.txt` and `pyproject.toml` |
| Steward fixes failing CI only | Also address review comments and resolve merge conflicts |
| Review rules: `REVIEW.md` | Also read `CLAUDE.md` / `AGENTS.md`, severity levels and inline comments |

Kept: sandboxing, fail-first repro, verifier checks and draft-only PRs. They make results trustworthy.

## 5. Build order

Each phase is one PR, test-first, with `FakeLLMClient`.

1. **Record:** save repo, commit, issue, attempts and outcomes per run.
2. **Store and recall:** `memory/models.py`, `memory/store.py`, `memory/recall.py`.
3. **Use:** inject into the pipeline, write after runs, add the `memory` commands.
4. **Feedback:** PR outcome and review comments.
5. **Measure:** same tasks with memory on and off (solve rate, turns, cost).
6. **Limits:** configurable caps, then test runners, then steward and review additions, then feature issues.

## 6. Risks and honest expectations

- **Wrong or planted memories:** repo scoping, citation checks, fencing, `forget`.
- **Misleading recall:** few records, lowered weight after a failed use.
- **Unfair benchmarks:** memory is off in `eval`, except in the on/off comparison.
- **SWE-bench:** memory will not fix it. It is blocked by the Gemini free-tier quota. Published gains from
  memory are a few points, on stronger models.
- **Measurement:** the planted bugs are too easy to show a gain; phase 5 needs repeated, related bugs.

## Sources

- <https://github.blog/ai-and-ml/github-copilot/building-an-agentic-memory-system-for-github-copilot/>
- <https://arxiv.org/html/2507.23361v2>
- <https://arxiv.org/html/2506.10484v1>
- <https://arxiv.org/html/2601.06789v2>
- <https://www.greptile.com/docs/how-greptile-works/memory-and-learning>
- <https://docs.coderabbit.ai/integrations/knowledge-base>
- <https://code.claude.com/docs/en/claude-ship.md>
- <https://code.claude.com/docs/en/pr-steward.md>
- <https://code.claude.com/docs/en/code-review-customize.md>
