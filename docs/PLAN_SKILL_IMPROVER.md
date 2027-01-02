# Plan: a scheduled skill improver with an eval gate

Status: phases 1 to 3 built and tested with fakes only (2027-01-02); no live, Docker or real-PR run.
Phases 4 and 5 not started. Based on Warp's two-skill loop
(https://claude.com/resources/articles/how-warp-builds-self-improving-agents-on-claude).

## 1. Goal

Feedback people give on Drydock's pull requests should change how Drydock works next time, through
a small, reviewable edit to a skill that has first shown it does no harm.

Warp's loop: agent runs with a skill, people comment, a scheduled improver proposes a small edit
as a PR, a person merges. The article describes no test of the edit. We add one.

## 2. What Drydock already has

| Need | Today | Where |
| --- | --- | --- |
| Skills | 4 Markdown files, loaded on demand | `skills/`, `core/skills.py` |
| Extra skills from a folder | Plugins: add only, never replace a built-in | `core/plugins.py` |
| Human feedback | `memory learn` reads merged/closed PRs and comments from trusted authors | `cli_memory.py`, `memory/` |
| What agents did | `trace.jsonl`, including `skill_loaded` | `core/trace.py` |
| Evals | 10 seeded bugs, 26 review cases, SWE-bench Lite runner | `eval/` |
| Draft PRs | Used by `fix` | `pipelines/publish.py` |

Missing: a proposer, a gate, a way to offer a learned skill to existing agents, and a schedule.

## 3. Two facts that shape the design

1. **Skills are rarely loaded.** The 56 local traces show 40 `skill_loaded` events
   (`python-pytest-repro` 25, `minimal-diff` 15, the other two 0) against 1,233 agent ends. Many of
   those agents are offered no skill, so this is not a load rate. It does mean an edit can have no
   effect at all, and an eval that does not check for the load proves nothing.
2. **Our evals are weak judges of small changes.** The seeded bugs are too easy (one fixer did as
   well as three). The SWE-bench cases cost 0.25M to 1.7M tokens each and vary run to run.

## 4. Design

```mermaid
flowchart LR
    F[PR comments and outcomes\nrejected patches in traces] --> C[collect]
    C --> S[(signals.jsonl)]
    S --> P[propose: one agent, no tools\nthat write or run]
    P --> D[proposal: one skill edit\n+ the signals behind it]
    D --> G{eval gate}
    G -- fails --> X[kept as rejected, with why]
    G -- passes --> H[person reviews the diff]
    H --> A[learned skill folder\nor PR to Drydock]
```

### 4.1 Collect

- Sources, in order of value: trusted reviewer comments (what and why), closed PRs, rejected
  patches with their reason.
- Reuses the `memory learn` filter: trusted authors only, no bots, secrets redacted.
- Each signal keeps its PR, author association, run id and the skills that run loaded.

### 4.2 Propose

- One agent, given the signals and the current skill. It returns a typed proposal: skill name,
  new body, the signal ids it answers, and why. Or "no change".
- One skill per proposal. Size cap on the diff. Needs at least 2 agreeing signals, or 1 from an
  owner.
- It cannot change pipelines, gates, protected files, budgets or sandbox policy.

### 4.3 Where learned skills live

- **About one target repo** ("this repo names globals like this"): a learned plugin folder in
  Drydock's data folder, per repo. Never inside the target repo.
- **General** ("write the failing test this way"): a PR to Drydock's `skills/`.
- Needed change: plugins can offer skills only to the reproducer or to an extra fixer. Add a
  `fixer_skills` / `reviewer_skills` manifest key so existing agents get them. Decide whether a
  learned skill is listed (loaded if the model chooses) or put straight into the prompt. Start with
  straight into the prompt, capped at about 2,000 characters, because of fact 1.

### 4.4 Eval gate

Compare the current skill (A) with the proposed one (B) on the same cases and model.

1. **Static checks** (free): parses as a skill, within size, no URLs or commands that fetch, no
   text telling the agent to skip tests, change gates or ignore instructions. A filter, not a
   proof: the person reading the diff is the real safeguard.
2. **It is used**: B's skill was loaded or injected in the runs.
3. **Target case**: a case built from the feedback, where A gets it wrong and B does not. Without
   one, the proposal is marked "unproven".
4. **No regression**: seeded bugs for fixer and reproducer skills, review cases for reviewer
   skills. A case that passes with A must pass with B. Rerun a failure up to 3 times before
   calling it a regression.
5. **Cost**: tokens within 20% of A.

The gate can block a proposal. It never applies one.

Target cases from feedback are the hard part. Start by having the person approve each case. Keep
some cases the proposer never sees, to catch a skill written to pass its own test.

### 4.5 Commands and schedule

```text
drydock improve collect  --repo <path>
drydock improve propose  --repo <path>
drydock improve eval     <proposal-id>
drydock improve apply    <proposal-id>     # after a person has read the diff
```

Schedule only `collect` and `propose` (Windows Task Scheduler, weekly). `eval` costs model tokens
and `apply` needs a person.

## 5. Risks

| Risk | Guard |
| --- | --- |
| A comment injects instructions into a skill | Trusted authors only, proposer cannot act, static checks, a person reads the diff |
| Wrong feedback | 2 signals or an owner; regression gate; `apply` keeps the old version to restore |
| Overfitting to one comment | Held-out cases; one small edit at a time |
| Skills grow without limit | Size cap; the proposer may also delete lines |
| Too little feedback | Likely today: one user and few real PRs. Report "no change" rather than invent one |

## 6. Phases

| Phase | Delivers | Model cost | Done when |
| --- | --- | --- | --- |
| 1 | `improve collect`, skills-loaded recorded per run | none | signals listed from a real PR |
| 2 | learned skill folder, manifest keys, injection | none | a hand-written skill reaches the fixer |
| 3 | eval gate for a hand-written edit (A/B) | yes | a deliberately harmful skill is blocked |
| 4 | `improve propose` and `apply` | yes | one proposal from real feedback, end to end |
| 5 | schedule, optional PR to Drydock | yes | weekly run produces a proposal or "no change" |

Build 1 to 3 first. A proposer without a working gate has nothing to hold it back.

As built (phases 1 to 3):

- `improve draft <skill.md> --for fixer|reviewer|reproducer` writes a proposal by hand.
- The gate uses only the existing eval cases. Target cases built from feedback (4.4 step 3) and
  held-out cases are not built, so a pass is always "unproven".
- The seeded bugs are judged in pipeline mode only.
- Only `fix` loads learned skills; steward, issue triggers and `mcp-serve` do not.
- `apply` does not exist: add a skill to the `learned` folder by hand (see the README).

## 7. Decisions needed

1. Decided: learned skills per target repository; built-in skills are not edited.
2. Token budget per `improve eval` run: 4,000,000 by default (`--max-tokens`). Not yet checked against a
   live run; the review cases' cost is not known.
