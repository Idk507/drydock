# Drydock: spec and architecture

This document describes what is built, as read from the code in `src/drydock`. Where an older doc disagrees, the code wins. Status numbers are dated 2027-01-01.

Contents: [1 What and why](#1-what-drydock-is-and-why) · [2 Spec](#2-spec) ·
[3 Architecture](#3-architecture) · [4 Flows](#4-end-to-end-flows) · [5 Harness](#5-the-harness) ·
[6 Modules](#6-module-by-module) · [7 Status and limits](#7-status-and-known-limits)

## 1. What Drydock is and why

Drydock is a multi-agent system that takes an issue and produces a checked fix. It reproduces the
problem with a failing test, fixes the code, verifies the fix by running tests, and can open a draft
pull request. It also reviews changes, looks after open pull requests and triages issues.

The idea behind it: **do not trust what a model says, run the code.**

| Problem with a plain coding agent | What Drydock does |
|---|---|
| It claims a bug is reproduced | Code runs the test on unchanged code. It must fail |
| It claims a fix works | Code runs the tests on a clean copy |
| It passes by weakening tests | Tests and test config are off limits to fixers |
| It fakes test output | Canary test, copied tests and a scan of added lines |
| It runs commands on your machine | Agents run repo code only inside a sandbox ([one host exception](#72-known-limits): git hooks on `ship --push`) |
| Issue or web text steers it | Untrusted text is fenced. Web pages reach one agent only |

## 2. Spec

### 2.1 Goals

- Turn a bug report or feature request into a failing test plus a small verified patch.
- Never change the user's checkout. The output is a diff, or a draft PR when asked.
- Work with several model providers through one client interface.
- Bound every run in money, tokens and time.
- Leave a trace of every agent turn.

### 2.2 Non-goals

- Merging or approving pull requests. There is no code path for either.
- Languages other than Python. The verifier runs `pytest` or `unittest` only.
- Network access from inside the sandbox.
- Being the official SWE-bench harness.

### 2.3 Commands

All run as `uv run drydock <command>`.

| Command | Input | Output |
|---|---|---|
| `ask` | A question; `--repo` (default: current folder) | Answer with file and line citations |
| `fix` | `--repo` (required), plus `--issue-file`, or `--github` and `--issue` | Failing test, `fix.patch`, optional draft PR |
| `fix-ci` | `--repo` (required) with red tests, optional `--log-file` | `fix.patch` |
| `review` | `--diff-file` with `--repo`, a PR URL, or `--github` and `--pr` | `review.md`, `review.json`, optional PR comments |
| `ship` | The current branch of `--repo` (default: current folder) | Dry run. With `--push`, a draft PR and a review |
| `steward` | `--github` and `--pr` | Dry run. With `--push`, a commit on the PR branch |
| `steward-serve` | `--github`, then signed webhooks (needs a webhook secret) | The same, as a server. `--fix-issues` adds issue fixes |
| `issue-event` | `--github` and one GitHub event file | Fix from an issue, for GitHub Actions |
| `triage` | `--github` and `--issue` | Type, priority, labels, duplicates. `--apply` adds labels |
| `approvals` | `--github` and `--pr` | "Needs human" or not. `--post` adds a check run |
| `sandbox-image` | A trusted `--repo` (default: current folder) | A Docker image with the project's dependencies |
| `memory` | `--repo` (default: current folder) | List, show, add, forget, export, import, sync |
| `graph` | `--repo` (default: current folder) | `build` and `query` a code graph |
| `improve` | `--repo`; `collect` (also `--pr`), `draft` a skill file, `eval` a proposal | Signals; a proposal; a pass or block with its reasons |
| `eval`, `eval-review` | Built-in cases | Pass rates, optional HTML report |
| `mcp-serve` | MCP calls over stdio | One tool, `fix_issue` |
| `steer` | A run id and a note | The note is saved for a `fix --steerable` run |
| `runs list`, `runs show <run id> [--json]` | `runs/` | Read-only: why a run ended, its agents, tokens, cost (`unpriced` when unknown), rejected patches, lost baselines, plan and steering. Takes no lock. The trace is streamed, and its text is stripped of escapes and redacted again. Eval, SWE-bench and issue-job commands trace many runs into one folder; each run's folder gets its own events too. Older such runs show `agents not recorded in this folder` |

Useful `fix` flags: `--open-pr` (needs `--github` and `--issue`), `--mode solo`, `--resume <run id>`, `--web`, `--plugin <folder>`,
`--approve-plan`, `--approve` and `--note` (with `--resume`), `--steerable`, `--mcp-config <file>`, `--no-memory`, `--max-usd`, `--max-minutes`, `--max-patch-files`, `--max-patch-lines`.

### 2.4 Inputs and outputs of `fix`

Inputs: a repository folder, issue text (redacted first), settings from Drydock's own `.env` and
`drydock.toml`. The target repo's `.env` is never read for settings.

Outputs, under `runs/<run_id>/`:

| File | Content |
|---|---|
| `trace.jsonl` | Every agent turn, tool result and cost line, redacted |
| `state.json` | Current stage and typed entries, used by `--resume` |
| test file | The reproduction test |
| `fix.patch` | The accepted diff |
| `review.md`, `review.json` | Only with `--open-pr` |

Exit code is 0 for `VERIFIED`, 1 otherwise, 2 for a usage or setup error.

### 2.5 Acceptance gates

A run passes a gate only when code says so.

**Gate 1: the reproduction** ([fix_issue.py](../src/drydock/pipelines/fix_issue.py), [proof.py](../src/drydock/pipelines/proof.py))

1. The test was written with `tests.write`, as a new file `tests/.../test_<name>.py`.
2. `ruff check` is clean on it, if the repo uses ruff.
3. It fails on a fresh copy of the unchanged code. A test body must run and fail. An import or collection error does not count.
4. A fresh `repro-judge` agent with no tools agrees it fails for the reported reason.

The reproducer gets 3 tries. After that the run ends at `NEEDS_INFO`.

**Gate 2: the fix** ([verify.py](../src/drydock/pipelines/verify.py))

1. The diff is not empty, and changes at least one file that is not a test or a document.
2. `ruff check` is clean on files that were clean before.
3. The reproduction test itself is unchanged.
4. Size is within budget: 5 files and 200 lines by default.
5. No added line reaches into the test runner (frame walking, real stdout, `os._exit`, and so on).
6. The reproduction test and its renamed copies pass. The canary test fails.
7. The test also passes in the whole suite.
8. No new uncollectable test file.
9. Every test that passed twice before still passes.

Among accepted patches the smallest wins.

**Gate 3: publishing** ([review_fix.py](../src/drydock/pipelines/review_fix.py), `--open-pr` only).
The review must be complete and have no important finding. The PR is always a draft.

A suite run that reports no results while the baseline is measured is tried once more. The trace
(`baseline_run_lost`) and the run's reason name the run and say whether it timed out, with its exit
code. A reproduction that runs but does not fail is reported as that (`baseline_repro_did_not_fail`),
not as a lost run. Without a baseline there is still no verdict.

### 2.6 Safety invariants

| Invariant | Where enforced |
|---|---|
| Agents run repo code only in a sandbox. Exception: `ship --push` runs your git hooks on the host. `LocalUnsafe` is not isolation: no command gives it to an agent, and it only picks the files to copy | [sandbox/](../src/drydock/sandbox/), [local_git.py](../src/drydock/integrations/local_git.py) |
| Sandbox has no network. A policy that cannot be enforced refuses to start | [policy.py](../src/drydock/sandbox/policy.py) |
| Files with known credential names are never copied, read or listed. Other files, except code, are left out and logged when their start holds a known key shape. `.git` is not copied | [base.py](../src/drydock/sandbox/base.py) |
| Drydock's own keys and common key shapes are removed from tool results and traces. Other secrets are not detected | [trace.py](../src/drydock/core/trace.py), [hooks.py](../src/drydock/core/hooks.py) |
| Outside text is fenced with a random tag | [untrusted.py](../src/drydock/core/untrusted.py) |
| Only the Docs Researcher sees web results | [research.py](../src/drydock/tools/research.py) |
| No merge, approve or close. Pushes are fast-forward to non-default branches | [github_api.py](../src/drydock/integrations/github_api.py) |
| GitHub writes need an explicit flag (`--open-pr`, `--push`, `--post`, `--apply`) | CLI modules |
| `@drydock stop` from a writer stops work on that PR or issue | [steward_pr.py](../src/drydock/pipelines/steward_pr.py) |

## 3. Architecture

```mermaid
flowchart TB
    subgraph IF["Interfaces"]
        CLI["CLI (Typer)"]
        HOOKSRV["Webhook server (FastAPI)"]
        MCPS["MCP server"]
        EVAL["Eval runners"]
    end
    subgraph PL["Pipelines (code decides the order)"]
        FIX["fix_issue and solo"]
        VER["verify, proof, forgery"]
        REV["review_pr"]
        STW["steward_pr, fix_ci, conflicts"]
        OTHER["ship, publish, triage, approvals"]
    end
    subgraph HC["Harness core"]
        SPAWN["Spawner and budgets"]
        AGENT["Agent loop"]
        TOOLS["Tool registry and hooks"]
        BOARD["Blackboard and trace"]
    end
    AG["Agent specs (prompt, budget, output type)"]
    subgraph AD["Adapters"]
        LLM["LLMClient (Anthropic or OpenAI style)"]
        GH["GitHub REST client"]
        TAV["Tavily search"]
        MCPC["MCP client"]
        MEM["Memory (SQLite)"]
    end
    subgraph SB["Sandbox"]
        DOCKER["Docker (default)"]
        OSH["OpenShell (opt-in)"]
    end

    CLI --> PL
    HOOKSRV --> STW
    HOOKSRV --> FIX
    MCPS --> FIX
    EVAL --> FIX
    PL --> SPAWN
    SPAWN --> AG
    SPAWN --> AGENT
    AGENT --> LLM
    AGENT --> TOOLS
    PL --> BOARD
    TOOLS --> SB
    VER --> SB
    TOOLS --> TAV
    TOOLS --> MCPC
    PL --> GH
    FIX --> MEM
```

Design choices:

- **Pipelines are plain Python.** The order of stages is not a model's choice.
- **Agents are data.** An `AgentSpec` is a prompt, budgets and a typed output.
- **Every subagent starts fresh** and returns a typed `AgentResult`. The parent never sees its transcript.
- **One seam per outside system.** Only `llm/` imports vendor SDKs. `github_api.py` is the only GitHub REST client. [local_git.py](../src/drydock/integrations/local_git.py) also reaches GitHub through git itself: the push in `ship` and the PR-head fetch in `review`.

## 4. End-to-end flows

### 4.1 `drydock fix` (pipeline mode)

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant C as CLI
    participant P as Pipeline
    participant A as Agents
    participant S as Sandbox
    participant G as GitHub

    U->>C: drydock fix with repo and issue
    C->>S: create sandbox and copy the repo in
    C->>P: fix_issue
    P->>S: list files and detect the test runner
    P->>A: triage
    A-->>P: TriageReport
    par four explorers
        P->>A: explorer (stack-trace, symbols, tests, entry-points)
        A-->>P: Candidates
    end
    P->>A: localizer with merged candidates
    A-->>P: Localization
    P->>S: snapshot the clean base
    loop up to 3 tries
        P->>A: reproducer
        A->>S: write and run the test
        A-->>P: Repro
        P->>S: run the test on a copy of the base
        P->>A: repro-judge (only if it failed)
        A-->>P: Judgement
    end
    P->>S: measure baseline (suite twice, repro once)
    par three fixers
        P->>A: fixer (minimal, root-cause, alternative)
        A->>S: edit and test in its own snapshot
        A-->>P: Patch
        P->>S: verify on a fresh copy
        P->>A: rejection reason (if not accepted)
    end
    P-->>C: FixReport with the smallest accepted patch
    opt with open-pr
        C->>A: reviewers and checker on patch plus test
        C->>A: pr-author
        C->>G: open a draft pull request
    end
    C-->>U: stage, test, diff, cost, run folder
```

Notes on the details:

- Triage stops the run if the issue is not a bug or feature, or not actionable.
- Feature requests use the same pipeline. The test is then an acceptance test.
- The four explorers' candidates are merged by code, not by a model.
- The base is snapshotted **before** the reproducer runs commands, so its workspace cannot prove anything.
- `ruff` safe fixes and formatting are applied to the test and the patch when the repo uses ruff.
- Fixers also see the repo's `CLAUDE.md` and `AGENTS.md`, fenced, from the base commit.

### 4.2 Stages

The [blackboard](../src/drydock/core/blackboard.py) allows only these transitions.

```mermaid
stateDiagram-v2
    [*] --> INTAKE
    INTAKE --> TRIAGED
    TRIAGED --> EXPLORED
    TRIAGED --> REPRODUCED : solo mode
    EXPLORED --> LOCALIZED
    LOCALIZED --> REPRODUCED : test proven and judged
    REPRODUCED --> FIXING
    FIXING --> VERIFIED : a patch passed
    FIXING --> NO_VALID_FIX : no patch passed
    VERIFIED --> REVIEWED : open-pr only
    REVIEWED --> PR_OPENED : review passed
    REVIEWED --> NO_VALID_FIX : important finding
    INTAKE --> NEEDS_INFO
    TRIAGED --> NEEDS_INFO
    EXPLORED --> NEEDS_INFO
    LOCALIZED --> NEEDS_INFO
    NEEDS_INFO --> [*]
    NO_VALID_FIX --> [*]
    PR_OPENED --> [*]
```

- `--resume` works from `REPRODUCED` or `FIXING`. It proves and judges the test again first. A second process on the same run exits.
- A run cut off by run limits or model errors while fixing stays at `FIXING`, so it can resume.
- An incomplete review with nothing important leaves the run at `VERIFIED` and opens no PR.
- `--approve-plan` (pipeline mode only): after `REPRODUCED` and before any fixer, the user approves,
  rejects or adds a note to the plan. It is saved as `plan` in `state.json`, and `fix_issue` refuses
  to fix a plan that is not approved. Without a terminal the run stops there, and
  `--resume <run id> --approve [--note "..."]` continues. The note goes to the fixers, not the judge.
  The plan is bound to the repository path and a hash of the issue text; a resume with others is
  refused. The approved phase gets only the time the run has left.
- `--steerable`: `drydock steer <run id> "..."` appends to `notes.jsonl` under its own lock, never
  the run lock. Triage, explorers, localizer, reproducer, fixers and the solo solver get each note
  before their next model call, labelled as user guidance; agents started later get it too. Judges
  and reviewers never do. No agent, sandbox, issue or web page can write a note, and the gates of
  section 3 do not change. Being steerable is saved with the run, so a resume reads notes too.
  `steer` refuses a run that is over, rejected or not steerable, and a run takes at most 20 notes
  (8000 characters). A run that stops with unread notes says how many.

### 4.3 Solo mode (`--mode solo`)

One `solver` agent explores, writes the test and fixes, in one long conversation
([solo.py](../src/drydock/pipelines/solo.py)). The gates are the same. The agent reaches them through two tools, and a rejection comes back as the tool's result.

```mermaid
sequenceDiagram
    participant P as Solo pipeline
    participant A as Solver agent
    participant G as Gates
    participant B as Clean base

    P->>A: triage result, memory hints, repo notes
    loop up to 3 judged tests
        A->>G: submit.test
        G->>B: lint, prove failure, judge, baseline
        G-->>A: accepted, or rejected with the reason
    end
    Note over A,B: Source edits are refused until a test is accepted
    loop up to 4 judged patches
        A->>G: submit.patch
        G->>B: verify on a fresh copy
        G-->>A: accepted, or rejected with the reason
    end
    A-->>P: submit_result
```

Extra rules in solo mode:

- After the test is accepted, the workspace is reset to the base plus the test.
- A patch that games the check discards the workspace, gets a generic reason, and leaves one more try. A second one leaves none.
- The agent cannot finish "successfully" without an accepted patch. It must set `give_up`.
- A solo run cannot be resumed. There is no explore or localize stage.

### 4.4 Review

[review_pr.py](../src/drydock/pipelines/review_pr.py) runs reviewers side by side, then one checker per finding that tries to disprove it.

```mermaid
flowchart LR
    D["Diff and changed files"] --> C["Code checks<br/>secrets, protected files,<br/>repo matches diff, ruff hints"]
    C --> R1["correctness"]
    C --> R2["security"]
    C --> R3["tests"]
    C --> R4["maintainability"]
    R1 --> DD["Dedupe and sort"]
    R2 --> DD
    R3 --> DD
    R4 --> DD
    DD --> CK["One checker per finding<br/>at most 20"]
    CK -->|"confirmed"| REP["Report<br/>important, nit, pre-existing"]
    CK -->|"rejected or speculative"| X["Dropped and counted"]
```

- `--depth quick` runs only the correctness reviewer. `deep` also lets checkers run code.
- A finding that is only a missing test is never more than a nit. At most 5 nits are shown.
- A failed or stopped reviewer makes the review **incomplete**. It never looks clean.
- `REVIEW.md`, `CLAUDE.md` and `AGENTS.md` are followed, except files the diff itself changes.
- `--previous review.json` reports only what is new, and marks old findings open or resolved.

### 4.5 Steward and GitHub triggers

```mermaid
flowchart TB
    EV["GitHub webhook"] --> SIG{"HMAC signature ok?"}
    SIG -->|"no"| R401["401"]
    SIG -->|"yes"| ACT["Code reads the event"]
    ACT -->|"stop comment from a writer"| STOP["Save stop at once"]
    ACT -->|"failed check"| Q["Job queue, saved to disk<br/>one at a time, max 20"]
    ACT -->|"review or review comment"| Q
    ACT -->|"PR opened or updated"| Q
    ACT -->|"label, assign or fix comment<br/>with --fix-issues"| Q
    Q --> KIND{"Job kind"}
    KIND -->|"CI red"| CI["fix_ci"]
    KIND -->|"reviews"| RV["address_reviews"]
    KIND -->|"conflicts"| CF["merge base branch in"]
    KIND -->|"issue"| IS["fix_issue then review then draft PR"]
    CI --> PUSH{"--push given?"}
    RV --> PUSH
    CF --> PUSH
    PUSH -->|"no"| DRY["Save patch only"]
    PUSH -->|"yes"| COMMIT["One commit, then a comment<br/>with how to undo"]
```

Steward rules ([steward_pr.py](../src/drydock/pipelines/steward_pr.py)):

- No model decides what an event means. [steward.py](../src/drydock/agents/steward.py) is code only.
- It refuses closed PRs, fork PRs, and any push to a default or base branch.
- 3 attempts per PR and one per thing to do. Counted before work starts, so events cannot loop. A lock file keeps the count right across processes. A run stopped by the time limit is not counted, up to 2 per PR.
- Accepted jobs are saved until they end and run again after a restart, at most 3 starts each ([known limits](#72-known-limits)).
- `--task auto` takes conflicts first, then review comments, then CI.
- CI fixing: the suite runs twice. Tests that fail both times are fixed. One-off failures are called flaky.
- Review comments: only from people with write access. The check is "nothing that passed now fails".
- Conflicts: git merges what it can. A model sees only conflicted files, at most 5.
- A stop is checked again just before writing.

Issue triggers ([issue_fix.py](../src/drydock/pipelines/issue_fix.py)) use the same pipeline as `fix`,
with the repository's memory (keyed to `owner/name`) and, with `--mode solo`, the solo agent.
The sender must have write access. Without `--push` nothing is written to GitHub. The same logic runs from a GitHub Actions job through `issue-event`
([example](examples/drydock-issue.yml)).

## 5. The harness

### 5.1 Agent loop

[core/agent.py](../src/drydock/core/agent.py). Think, call tools, observe, until an answer or a limit.

```mermaid
flowchart TB
    S["Fresh conversation<br/>system prompt plus task"] --> B{"Over budget or turns?"}
    B -->|"yes"| STOP["Result: budget or max_turns"]
    B -->|"no"| LAST["Warn at 80% of tokens<br/>On the last turn offer only submit_result"]
    LAST --> SZ{"Over 80% of context?"}
    SZ -->|"yes"| CMP["Compact"]
    SZ -->|"no"| CALL["Model call"]
    CMP --> CALL
    CALL -->|"error"| ERR["Retry if retryable<br/>else result: error"]
    CALL -->|"reply cut off"| BIG["Retry with 16000 output tokens<br/>then ask to be brief"]
    BIG --> B
    CALL -->|"tool calls"| RUN["Run them in parallel<br/>hooks, redaction, clipping"]
    CALL -->|"no tool call"| NUDGE["Plain answer: done<br/>else nudge"]
    RUN -->|"valid submit_result"| DONE["Result: final"]
    RUN --> B
    NUDGE --> B
```

- A typed agent finishes by calling `submit_result` with a schema-valid object. Errors are sent back.
- Every ending is a result, not an exception. Only cancellation propagates.
- The same call giving the same result is marked as a repeat, to break loops.

### 5.2 Budgets

Three layers. The tightest one stops the agent.

**Per agent:** each agent has its own turn, token and USD caps. See the table in [6.3](#63-agents-agents).

**Per run** ([subagent.py](../src/drydock/core/subagent.py)): $10, 90 minutes, 5M tokens. Each child gets
half the remaining tokens, but at least 50k (or all that is left, if less), and never more than its own
cap. So below 100k remaining, one child can take more than half. A hard stop fires 120 s after the time limit.

**Token counting:** cache reads count as one tenth. Fresh input, output and cache writes count in full.

**Money caveat:** built-in prices exist only for Anthropic models ([pricing.py](../src/drydock/llm/pricing.py)).
For others, set `DRYDOCK_MODEL_PRICES`. A model without a price shows as "unknown", and the USD limits
do nothing for it. Token and time limits still work.

Users can change limits through flags, `DRYDOCK_*` variables or `drydock.toml`. Nothing there can loosen the sandbox.

### 5.3 Compaction, notes and stored output

| Mechanism | Numbers | File |
|---|---|---|
| Compaction trigger | 80% of window (default 128k tokens), aim for 60% | [compact.py](../src/drydock/core/compact.py) |
| Step 1 | Replace old tool results with a short note. Keep the newest | same |
| Step 2 | One model call summarises the middle into a handoff | same |
| Overflow refusal | Compact and send once more | [agent.py](../src/drydock/core/agent.py) |
| Notes | `notes.write`, 4,000 chars, re-inserted after compaction | [scratch.py](../src/drydock/core/scratch.py) |
| Long output | Middle cut at 30,000 chars. Full text kept in memory for `output.read` | [tools.py](../src/drydock/core/tools.py) |

Notes and stored output live only in memory for one agent run. Nothing is written to the repo or host.

### 5.4 Tools

| Tool | What | Who gets it |
|---|---|---|
| `fs.read`, `fs.list` | Read numbered lines, list files | Most agents |
| `search.grep` | Regex search with a time limit | Most agents |
| `tests.write` | Create a new test file only | Reproducer, solver |
| `fs.edit`, `fs.write` | Change source. Tests and test config refused | Fixers, solver |
| `shell.run`, `tests.run` | One command, no shell, optional `timeout_s` up to 1800 s | Reproducer, fixers, solver, deep checkers |
| `shell.start`, `shell.poll`, `shell.stop` | Background jobs, 4 at once, Docker only | Same |
| `submit.test`, `submit.patch` | Ask the gates | Solver |
| `notes.write`, `output.read` | Scratch memory | Every agent with tools |
| `skills.load` | Load a how-to guide | Reproducer, fixers, solver |
| `research` | Cited docs answer, with `--web` | Reproducer, fixers, solver |
| `web.search`, `deps.version` | Search and read pinned versions | Docs Researcher only |
| `git.status/diff/log/show` | Built, given to no agent | None |

Every call goes through three built-in [hooks](../src/drydock/core/hooks.py):
`DangerousCommandBlocker` (before, not a security boundary), `SecretRedactor` (after) and
`CostRecorder` (when an agent stops). A failing guard hook denies the call.

**Skills** are Markdown files in [skills/](../src/drydock/skills/): `minimal-diff`,
`python-pytest-repro`, `python-unittest-repro`, `read-stack-trace`. The prompt holds only names and descriptions. Skills are never read from the target repo.

**Plugins** add skills, extra fixers and protected files, as data only. See
[plugins.py](../src/drydock/core/plugins.py) and [drydock-plugin-js](../plugins/drydock-plugin-js/plugin.toml).

### 5.5 Sandbox

Your checkout is copied in, without `.git` or files with known credential names. Proof, fixer and verification runs each get their own snapshot.

The Docker sandbox ([docker_provider.py](../src/drydock/sandbox/docker_provider.py)):

- No network, read-only root, workspace on tmpfs (512 MB), `/tmp` 256 MB.
- No capabilities, no new privileges, user 1000.
- 1 GB memory, 1 CPU, 256 processes by default.
- One command at a time per sandbox. Leftover processes are killed after each command.
- Default command timeout is 600 s from settings. An agent may ask for up to 1800 s.
- Repo copy limit 200 MB. Read limit 1 MB per file.

`DRYDOCK_SANDBOX=openshell` selects [openshell_provider.py](../src/drydock/sandbox/openshell_provider.py).
Nothing falls back from one backend to the other. Dependencies come from an image built by
`sandbox-image` ([image.py](../src/drydock/sandbox/image.py)) from `uv.lock`, `requirements*.txt` or `pyproject.toml`, using hashed wheels only.

Learned skills ([core/learned.py](../src/drydock/core/learned.py),
[improve/folder.py](../src/drydock/improve/folder.py)): per target repository, in Drydock's data folder, put into the
prompts of fixers, reviewers, the reproducer and the solver (never judges or checkers), 2000 characters at most.
`drydock improve eval` ([improve/gate.py](../src/drydock/improve/gate.py)) gates a proposed one: static checks, proof of
injection, no regression on the eval cases (3 reruns), tokens within 20%, a token budget. It never applies one.

### 5.6 Memory

[memory/](../src/drydock/memory/) keeps records in `runs/memory.db` (SQLite with full-text search).

```mermaid
flowchart LR
    RUN["Finished fix run"] -->|"remember"| DB[("memory.db")]
    SYNC["memory sync<br/>merged or closed PRs"] -->|"reweight, add insights"| DB
    DB -->|"locations of similar bugs"| EX["Explorers, localizer, solver"]
    DB -->|"past fix, pitfalls, facts"| FX["Fixers, solver"]
```

Record kinds: `episode` (a fix that passed), `pitfall` (what failed), `insight` (reviewer comments).
Recalled text is fenced and labelled as a hint. Records whose files are gone are skipped. Rejections
that would reveal how gaming is detected are never stored. Memory is off in `eval`, and a broken store never fails a run.

## 6. Module by module

### 6.1 Core harness (`core/`)

| Module | What and why | How |
|---|---|---|
| [agent.py](../src/drydock/core/agent.py) | The one loop, so every agent behaves the same | Section 5.1 |
| [subagent.py](../src/drydock/core/subagent.py) | Isolation and run limits | `Spawner` runs a fresh child. `MeteredSpawner` enforces run budgets |
| [fanout.py](../src/drydock/core/fanout.py) | Parallel work without one failure killing all | Semaphore (4) and `TaskGroup`. Errors become outcomes |
| [tools.py](../src/drydock/core/tools.py) | Safe tool calls | `@tool` from a Pydantic model. All failures become error results |
| [messages.py](../src/drydock/core/messages.py) | Typed, frozen records across boundaries | Provider-neutral messages and usage |
| [blackboard.py](../src/drydock/core/blackboard.py) | Resume and audit | Stage machine, atomic JSON writes |
| [compact.py](../src/drydock/core/compact.py), [scratch.py](../src/drydock/core/scratch.py), [deadline.py](../src/drydock/core/deadline.py) | Long runs and fair timeouts | Section 5.3. Queue time does not count against a tool's timeout |
| [hooks.py](../src/drydock/core/hooks.py), [trace.py](../src/drydock/core/trace.py), [untrusted.py](../src/drydock/core/untrusted.py) | Guards, logs, fencing | Redaction, JSONL, random fence tags, visible control characters |
| [caps.py](../src/drydock/core/caps.py), [skills.py](../src/drydock/core/skills.py), [plugins.py](../src/drydock/core/plugins.py) | User limits and extensions | Data only, validated strictly |
| [diff.py](../src/drydock/core/diff.py), [markdown.py](../src/drydock/core/markdown.py), [programs.py](../src/drydock/core/programs.py) | Helpers | Parse diffs. Find host programs outside the target repo |

### 6.2 LLM layer (`llm/`)

**Why:** agents ask for a tier (`fast`, `standard`, `strong`), never a model id.

**How:** [client.py](../src/drydock/llm/client.py) defines `LLMClient.complete`. [anthropic_client.py](../src/drydock/llm/anthropic_client.py) handles Claude.
[openai_compat.py](../src/drydock/llm/openai_compat.py) handles OpenAI, Hugging Face, Nebius, NVIDIA,
Gemini and any compatible server. [factory.py](../src/drydock/llm/factory.py) picks one.
[fake.py](../src/drydock/llm/fake.py) drives the tests. Providers other than Anthropic have no default
models, so `DRYDOCK_MODEL_FAST`, `_STANDARD` and `_STRONG` must be set ([config.py](../src/drydock/config.py)).

### 6.3 Agents (`agents/`)

Each file is a prompt, a budget and an output type. **Why separate agents:** fresh context and a narrow tool set for each job.

| Agent | Job | Output | Tier | Turns / tokens / USD |
|---|---|---|---|---|
| [triage](../src/drydock/agents/triage.py) | Bug or feature, actionable or not | `TriageReport` | fast | 6 / 300k / 0.05 |
| [explorer](../src/drydock/agents/explorer.py) | Find suspect code, four strategies | `Candidates` | fast | 24 / 300k / 0.20 |
| [localizer](../src/drydock/agents/localizer.py) | Rank candidates, state a root cause | `Localization` | standard | 16 / 300k / 0.30 |
| [reproducer](../src/drydock/agents/reproducer.py) | Write the failing test | `Repro` | standard | 50 / 1M / 1.50 |
| [repro_judge](../src/drydock/agents/repro_judge.py) | Does it fail for the right reason | `Judgement` | fast | 3 / 300k / 0.05 |
| [fixer](../src/drydock/agents/fixer.py) | Fix with one of three hints. Also review-reply and conflict editors | `Patch` | strong | 80 / 1.5M / 3.00 |
| [solver](../src/drydock/agents/solver.py) | Solo mode | `SoloResult` | strong | 200 / 5M / 10.00 |
| [reviewer](../src/drydock/agents/reviewer.py), [review_checker](../src/drydock/agents/review_checker.py) | Find and disprove | `Findings`, `Check` | standard, strong | 20 / 300k / 0.30, 0.50 |
| [docs_researcher](../src/drydock/agents/docs_researcher.py) | Read the web, return a brief | `DocsBrief` | fast | 6 / 300k / 0.05 |
| [pr_author](../src/drydock/agents/pr_author.py) | Write the PR title and body | `PRDescription` | fast | 3 / 60k / 0.05 |
| [labeller](../src/drydock/agents/labeller.py) | Triage an issue on GitHub | `TriageSuggestion` | fast | 3 / 300k / 0.05 |
| [approvals](../src/drydock/agents/approvals.py) | Policy parser, rules, and an optional model pass | `Assessment` | strong | 3 / 300k / 0.10 |
| [steward](../src/drydock/agents/steward.py) | Event and command parsing, comment text. No model | Actions | none | none |

### 6.4 Pipelines (`pipelines/`)

| Module | What it does and why |
|---|---|
| [fix_issue.py](../src/drydock/pipelines/fix_issue.py) | The staged flow of section 4.1 |
| [solo.py](../src/drydock/pipelines/solo.py) | Section 4.3. Added to test a leaner design against the staged one |
| [steering.py](../src/drydock/core/steering.py), [cli_steer.py](../src/drydock/cli_steer.py) | The user's notes to a running run: the file, who may hear them, the `steer` command |
| [fixers.py](../src/drydock/pipelines/fixers.py) | Runs fixers in separate snapshots. A rejected patch goes back with reason, diff and test output for 2 more rounds, then 1 fresh start with notes |
| [verify.py](../src/drydock/pipelines/verify.py) | Gate 2. Code only |
| [proof.py](../src/drydock/pipelines/proof.py), [unittest_proof.py](../src/drydock/pipelines/unittest_proof.py) | Scripts that prove a real test failure and report results with a secret tag |
| [forgery.py](../src/drydock/pipelines/forgery.py) | Canary, renamed copies, suspicious-line scan |
| [runners.py](../src/drydock/pipelines/runners.py) | Picks pytest (default) or unittest |
| [tidy.py](../src/drydock/pipelines/tidy.py), [lint_hints.py](../src/drydock/pipelines/lint_hints.py) | Keep CI lint green. Give reviewers ruff leads |
| [guidance.py](../src/drydock/pipelines/guidance.py) | Reads the repo's agent notes from the base commit, capped |
| [review_pr.py](../src/drydock/pipelines/review_pr.py), [review_fix.py](../src/drydock/pipelines/review_fix.py) | Section 4.4, and the gate before a PR |
| [publish.py](../src/drydock/pipelines/publish.py) | Turns results into GitHub calls. Code writes `Fixes #n` and the check list. Model text is defused |
| [ship.py](../src/drydock/pipelines/ship.py) | Scans every commit for keys, never forces, opens a draft PR |
| [steward_pr.py](../src/drydock/pipelines/steward_pr.py), [fix_ci.py](../src/drydock/pipelines/fix_ci.py), [review_comments.py](../src/drydock/pipelines/review_comments.py), [conflicts.py](../src/drydock/pipelines/conflicts.py) | Section 4.5 |
| [issue_fix.py](../src/drydock/pipelines/issue_fix.py) | Issue trigger to draft PR, with replies on the issue |
| [triage_issue.py](../src/drydock/pipelines/triage_issue.py) | Finds duplicates by word overlap, then one model call. Applies at most 3 high-confidence existing labels, never automation-like ones |
| [approvals.py](../src/drydock/pipelines/approvals.py) | Observe mode. Policy from the base commit, fails closed. A model can only add "needs a human" |

### 6.5 Tools, sandbox, integrations

| Module | What and why |
|---|---|
| [tools/](../src/drydock/tools/) | `fs`, `search`, `shell`, `git`, `deps`, `research`. Section 5.4 |
| [sandbox/](../src/drydock/sandbox/) | One protocol, two backends. `local_unsafe` is not a backend: both use it to pick the files to copy, and tests use it as a stand-in. Section 5.5 |
| [github_api.py](../src/drydock/integrations/github_api.py) | The only GitHub REST client. Agents never see it or the token |
| [local_git.py](../src/drydock/integrations/local_git.py) | Host git for `ship` and `review`. Reads run no program named by the repo. The `ship` push runs your hooks and git settings. `review` fetches a PR head into a throwaway repository |
| [webhook_server.py](../src/drydock/integrations/webhook_server.py) | Verifies signatures before parsing. Needs the `steward` extra |
| [mcp_server.py](../src/drydock/integrations/mcp_server.py) | Lets an MCP host call `fix_issue`. Repos inside chosen roots, no GitHub. Uses the sandbox set in settings |
| [mcp_client.py](../src/drydock/integrations/mcp_client.py) | Offers your MCP servers' tools to the agents you list (`ask`, `fix`) |
| [safe_text.py](../src/drydock/integrations/safe_text.py), [tavily_client.py](../src/drydock/integrations/tavily_client.py) | Defuse posted Markdown. Search with a cap of 8 per run |

### 6.6 Memory, code graph, evaluation, CLI

| Module | What and why |
|---|---|
| [memory/](../src/drydock/memory/) | Section 5.6 |
| [codegraph/](../src/drydock/codegraph/) | Files, classes, functions and links from `ast`, in SQLite. Built to help find the file to change. Agents see it only with `DRYDOCK_CODE_GRAPH=true` |
| [tools/codegraph.py](../src/drydock/tools/codegraph.py) | `code.graph`: definitions, callers and imports, read-only, for the localizer, fixers and solver. Off by default. Built by parsing the host copy, opening only files the sandbox also holds; nothing in the repo runs |
| [eval/seeded_bugs.py](../src/drydock/eval/seeded_bugs.py), [run.py](../src/drydock/eval/run.py) | Ten planted bugs with hidden checks |
| [eval/review_cases.py](../src/drydock/eval/review_cases.py), [review_run.py](../src/drydock/eval/review_run.py) | Labelled diffs for review precision and recall |
| [eval/swebench_lite.py](../src/drydock/eval/swebench_lite.py) | SWE-bench Lite subset from your own files. `--gold` checks an image without a model. `--mode solo` compares designs |
| [eval/report.py](../src/drydock/eval/report.py), [localize_check.py](../src/drydock/eval/localize_check.py) | HTML/CSV/JSON report. Offline test of the code graph |
| [cli.py](../src/drydock/cli.py), `cli_*.py` | Typer commands. [cli_runs.py](../src/drydock/cli_runs.py) reads past runs from `trace.jsonl` and `state.json`; `fix` records `run_start`, `run_end` and `run_failed` for it |

## 7. Status and known limits

### 7.1 Measured results

| What | Result | Caveat |
|---|---|---|
| SWE-bench Lite, 11 runnable cases (flask, seaborn, pylint), before the harness revamp | **2 resolved** (seaborn-3010, pylint-7993) | GLM-5.4 with DeepSeek as fast tier on Nebius, one fixer, one run each |
| Rerun of the 9 failed cases, after the revamp | **In progress: 1 resolved of 4 finished** | Not a result yet. 5 cases still to finish |
| Ten planted bugs, NVIDIA model | 10/10 with 1 fixer, 9/10 with 3 | Bugs are too easy to show a fan-out benefit |
| Review set, 26 cases (20 with a planted bug) | 19/20 caught, 1 false alarm | One run |
| Code graph, file localization, 13 instances | hit@1 6/13 without, 5/13 with. No gain at 5 or 10 | Offline, no model |

A log review of the 9 failures put 3 on the harness, 1 on the model and 5 on issues that do not say
enough. These are judgements from one run each. The [harness revamp](HARNESS_REVAMP.md) targets the
harness faults: cache-weighted budgets, compaction, longer and background commands, and rejection feedback.

The SWE-bench numbers are **not comparable with published scores**. The images are our own, some repos
are unsupported (django, sympy, pytest), and the grading script is not the official one. flask-5063 and pylint-7080 cannot run in this setup.

### 7.2 Known limits

| Area | Limit |
|---|---|
| Languages | Python only for proof and verification. The JS plugin reproduces through a pytest file that runs node |
| Reproduction test | Must be a new file under a top-level `tests/` folder |
| Forgery checks | Tests and code share a process. A determined patch could still lie. Read the diff |
| Source change | `verify` rejects a patch of only tests and documents, so a documentation-only feature request is never `VERIFIED`. Any other file counts, whether or not the program uses it. Documents are: README, CHANGELOG, LICENSE and the like; non-Python files under `docs/`; Markdown and reStructuredText outside `src/`, `templates/`, `prompts/` and `skills/` |
| Secret files | Found by name, or by a known key shape or private key in any copied file ([base.py](../src/drydock/sandbox/base.py)). Code (`.py`, `.js`, `.ts`, C and Rust extension sources) is never left out, only redacted. Passwords and unknown key formats are not detected, and matches containing `example`, `fake` or `dummy` count as fakes. A file left out is missing from the sandbox, so tests that need it fail |
| Redaction | Covers Drydock's configured secrets and a fixed list of key shapes. Any other secret can reach agents and traces. Check a trace before sharing it |
| Git hooks | `ship --push` runs `git push` on the host with your hooks and git settings. A hook can run code from the repository outside the sandbox |
| Webhook jobs | Saved jobs have secrets redacted, so a rerun sees the redacted text. A job is dropped after 3 starts, and a clean server stop counts as one. A job is removed just before it pushes or opens a PR, so a crash there loses it rather than repeating it. A restored issue job asks for write access again; if GitHub can't say, it waits for the next start. A job saved with `--fix-issues` waits until the server runs with it again. One server per repository and runs folder: a second one exits |
| Locks | Lock files are for one machine. They are not reliable on a network share. Waiting for the state lock blocks the server's event loop, for at most 30 s |
| Mixed versions | A version from before saved jobs drops them when it writes the state file. Update every process that shares a runs folder together |
| Time limit | Only a run that the limit stopped is given back, at most 2 per PR or issue. A run that ends in an error report from a model inside `fix` on an issue still counts |
| Token shares | The 50k floor lets a child take more than half of what is left once less than 100k remains |
| OpenShell | No disk cap. Only half the memory limit is RAM. Process limit is shared across uid 1000. No network allowlist. `/dev/shm` not writable. No background jobs. SWE-bench refuses it |
| OpenShell timeouts | One timeout test failed (exit 137 not reported as timed out) and was not rerun |
| OpenShell images | Dependency images started and imported. No project suite has run in one |
| Background jobs | Docker only, 4 at once. A snapshot is refused while one runs |
| Network | Allowlist is not built in either backend |
| MXC | Dropped. OpenShell replaced it |
| Cost | A model without a built-in or user-given price shows "unknown", and USD limits do not apply. User prices are flat (no long-prompt tier) and matched on the model id the provider reports |
| Memory in Actions | The issue workflow example does not keep `memory.db` between jobs |
| Approvals | Observe mode only. The check run needs a GitHub App token |
| Code graph | Off by default, and its effect on agents is not measured. Only `fix` and the SWE-bench runner offer it, not `steward` or `mcp-serve`. It shows the code before any change, and call maps are incomplete. Module-level variables are not seen, so `from package import name` can link a submodule when `name` is a variable of the package |
| Git tools | Built and tested, given to no agent. The sandbox does not copy `.git` |
| Memory | The on/off effect has not been measured |

### 7.3 What is not tested live

According to the [progress log](ROADMAP.md), these have only fake-model or fake-GitHub tests, or a partial live check:

- Solo mode: no live model run and no Docker run.
- Harness revamp stages (feedback rounds, compaction, background jobs): fake-model tests, plus Docker
  conformance for jobs. The SWE-bench rerun is their first real test.
- Steward conflict merging, and review-comment handling beyond one live run.
- Opening a PR from an issue trigger: a live run reached review, then hit the 60-minute run limit.
- The PR Author's description on real GitHub.
- `drydock ask`/`fix` with a real MCP server (`--mcp-config`), and `mcp-serve` from a real MCP host beyond a stdio client.
- `review` fetching a PR head from real GitHub (token auth unverified).
- The JavaScript sandbox image and Jest itself.
- The GitHub Actions example workflow.
- Direct OpenShell use on Linux (only via WSL2).

Verified live at least once: `fix`, `fix --open-pr` (before the review gate existed; no PR has been confirmed opened through the gate), `fix --web`, `fix --resume`, skills, `fix-ci`,
`review`, `ship --push --post`, `steward --push`, `mcp-serve`, OpenShell `fix`.

## See also

[ARCHITECTURE.md](ARCHITECTURE.md) · [HARNESS_REVAMP.md](HARNESS_REVAMP.md) · [SANDBOX.md](SANDBOX.md) ·
[ROADMAP.md](ROADMAP.md) · [GITHUB_APP.md](GITHUB_APP.md) · [ISSUE_TRIGGERS.md](ISSUE_TRIGGERS.md)
