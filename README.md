# Drydock 🛠️⚓

> **Issue in → verified pull request out.**
> An open-source, multi-agent harness that reproduces a GitHub issue inside a policy-locked sandbox,
> localizes the bug, fans out parallel fix attempts, verifies them, reviews them adversarially,
> and opens a draft PR, then can fix that PR's failing CI. It never merges.

A ship goes into a *drydock* to get repaired. A repository goes into Drydock to get fixed.

Inspired by **Claude Ship** (Anthropic, Nov 2026: Code Review → PR Steward → Claude Approvals, plus `/ship`)
and by the issue-to-PR workflow of coding agents like Claude Code. Drydock is a learning project and is not affiliated with Anthropic.

---

## Architecture

What `drydock fix` does, with the other commands around it:

```mermaid
flowchart TD
    I[Issue file or GitHub issue] --> T[Triage]
    T --> E["Explorers x4 (parallel)"]
    E --> L[Localizer]
    L --> R[Reproducer writes a test]
    R --> P{"Fails on an untouched copy,<br/>and the judge accepts it?"}
    P -- no --> N[Stop and report]
    P -- yes --> F["Fixers x3 (parallel, one sandbox each)"]
    F --> V{"Verifier (code only):<br/>repro passes, nothing else breaks,<br/>diff within budget"}
    V -- no --> N
    V -- yes --> D[Diff saved]
    D -- "--open-pr" --> PR[Draft pull request]

    PR -.-> RV["review: reviewers, then a checker per finding"]
    PR -.-> ST["steward: CI, review comments, conflicts"]
    PR -.-> AP["approvals: observe only"]

    subgraph sandbox [Docker sandbox: no network]
        R
        F
        V
    end
    LLM[(LLM provider via LLMClient)] --- E
    LLM --- F
    W[Docs Researcher and Tavily, on the host] -. "--web" .-> F
```

Agents exchange typed Pydantic results, not transcripts. Every tool call goes through hooks, and
each run writes a redacted trace to `runs/<run_id>/trace.jsonl`.

## Status

"Fakes" means a scripted model and, where relevant, a fake GitHub or sandbox. The numbers come
from the progress log in [`docs/ROADMAP.md`](docs/ROADMAP.md), from single runs on small sets:
they are not benchmarks.

| Part | State | Live numbers |
|---|---|---|
| `ask` | Run with a live model | 3 model calls, 2067 tokens in, 608 out |
| `triage` | Run with a live model on three local issues; GitHub side fakes only | Planted injection ignored |
| `fix-ci` | Run with a live model | One run, VERIFIED |
| `fix`, `eval` | Run with a live model on the planted bugs | 9/10 VERIFIED with the default 3 fixers, 10/10 with 1 (2026-12-24, one run each; [chart](#fan-out-ablation)) |
| `review`, `eval-review` | Run with a live model on the 26 cases | 19/20 bugs caught, 1 false alarm (precision 95%, recall 95%), 1 incomplete (one run; a checker tweak in it was removed afterwards) |
| `fix --web`, `fix --resume` | Each run live once on a toy project | Both VERIFIED |
| `ship` | Run against real GitHub with a live model: it opened and reviewed [PR 44](https://github.com/Idk507/drydock/pull/44) | One run on a docs change: no findings |
| `fix --open-pr` draft PRs | Run once against real GitHub | Correct fix; CI failed on lint, addressed since and not rerun live |
| `steward`, `steward-serve` | `steward --push` pushed a correct fix on a test PR; the server is tested with fakes only | Two pushed fixes on real PRs; the second is lint-clean. The small model is hit-or-miss: other live runs found no accepted fix |
| `approvals` | Fakes only; observe mode | None |
| `mcp-serve` | Driven by the MCP SDK client over stdio | One VERIFIED `fix_issue` |
| Plugins (JavaScript example) | Run with a live model on a seeded JavaScript bug | VERIFIED on the third run |
| Skills | Loading seen in a live trace | The JavaScript run did not load its skill |
| Docker sandbox | Conformance tests passed on real Docker | Not applicable |
| `git.*` tools | Tested against real git; given to no agent | None |
| OpenShell sandbox (`openshell_provider.py`) | Conformance tests passed on real OpenShell 0.1.7 (Windows with WSL2); opt-in with `DRYDOCK_SANDBOX=openshell`; no command has been run end to end on it | No hard disk cap (warned when selected); [gaps](docs/SANDBOX.md) |
| MXC sandbox | Dropped: OpenShell is used instead | None |
| Ablation switches (`eval --fixers N`, `eval --web`) | Run live once on the planted bugs; too easy to separate them | 1 fixer 10/10, 878k tokens; 3 fixers 9/10 (the miss was in triage), 1183k tokens |
| SWE-bench-Lite runner (`eval/swebench_lite.py`) | Tested on a toy repo with fakes; never run on the dataset or in Docker. Not the official harness | None |

The live provider used was NVIDIA (OpenAI-compatible). The Anthropic client has not been run live.

### Fan-out ablation

`eval --fixers 1` against `eval --fixers 3` on the ten planted bugs, 2026-12-24, NVIDIA model,
one run each.

```mermaid
xychart-beta
    title "Bugs VERIFIED, out of 10"
    x-axis ["1 fixer", "3 fixers"]
    y-axis "bugs" 0 --> 10
    bar [10, 9]
```

```mermaid
xychart-beta
    title "Tokens used (thousands)"
    x-axis ["1 fixer", "3 fixers"]
    y-axis "thousand tokens" 0 --> 1200
    bar [878, 1183]
```

| Fixers | VERIFIED | Time | Tokens |
|---|---|---|---|
| 1 | 10/10 | 1681 s | 878k |
| 3 | 9/10 | 1850 s | 1183k |

This cannot show whether fan-out helps: the bugs are too easy, so one fixer already solves them.
The one miss with 3 fixers was in triage, before any fixer ran. Its cause is unknown, and the case
passed when rerun alone; that rerun is not counted in the 9/10. So the charts show what three
fixers cost here, not that they do worse.

## What's in the harness

| Capability | What Drydock implements |
|---|---|
| Agent loop | Tool calls, typed output, turn, token, dollar and time budgets |
| Subagents | Fresh context each; the parent gets only a typed result |
| Fan-out / fan-in | Bounded `asyncio` task groups for explorers, fixers and reviewers |
| Sandbox | Docker: the repo is copied in, no network, no capabilities. `.git` and secret files are not copied |
| Hooks | Around every tool call: a command blocker and a redactor |
| Skills | `SKILL.md`-style Markdown: name and description first, body on demand |
| Plugins | TOML plus skill Markdown, add-only, refused inside the target repo |
| MCP | `mcp-serve` offers `fix_issue`; a client wrapper exists, used by no command yet |
| Web research | Tavily behind an isolated Docs Researcher that returns cited briefs |
| Observability | JSONL trace, cost ledger, HTML eval report |

Python 3.12, `uv`, Typer, Pydantic v2, asyncio, the Anthropic and OpenAI SDKs, `httpx`, the MCP SDK.

## Quick start (Windows, PowerShell)

Needs Python 3.12, `uv` and Docker Desktop.

```powershell
git clone https://github.com/Idk507/drydock; cd drydock
uv sync
docker build -t drydock-sandbox -f docker/sandbox.Dockerfile docker
copy .env.example .env
git config core.hooksPath .githooks   # once per clone: blocks pushing secrets
uv run drydock --help
```

In `.env`, set `DRYDOCK_LLM_PROVIDER` (`anthropic`, `openai`, `huggingface`, `nebius`, `nvidia`,
`gemini` or `openai_compatible`) and that provider's key. Providers other than Anthropic also need
`DRYDOCK_MODEL_FAST`, `DRYDOCK_MODEL_STANDARD` and `DRYDOCK_MODEL_STRONG`. Code and issue text
are sent to that provider.

## Commands

`uv run drydock <command> --help` lists every option.

### Ask about a repository

```powershell
uv run drydock ask --repo . "Where is the agent loop implemented?"
```

The repository is copied into the Docker sandbox and read there, so Docker must be running. It
changes nothing, and files that conventionally hold secrets are not copied. Also: `--image`,
`--tier`, `--max-turns`, `--max-usd`.

### Fix a bug or build a requested feature

```powershell
uv run drydock fix --repo C:\path\to\project --issue-file bug.md
uv run drydock fix --repo C:\path\to\checkout --github owner/name --issue 42 --open-pr
uv run drydock fix --repo C:\path\to\project --issue-file bug.md --web
uv run drydock fix --repo C:\path\to\project --resume <run id>
uv run drydock fix --repo C:\path\to\project --issue-file bug.md --approve-plan
uv run drydock fix --repo C:\path\to\project --issue-file bug.md --resume <run id> --approve --note "keep it small"
uv run drydock fix --repo C:\path\to\project --issue-file bug.md --steerable
uv run drydock steer <run id> "the bug is in the parser, not the CLI"    # from a second terminal
uv run drydock fix --repo C:\path\to\project --issue-file bug.md --mode solo    # one agent, same checks
uv run drydock fix --repo C:\path\to\project --issue-file bug.md --plugin C:\path\to\plugin
```

- Your repository is not changed: the fix is saved as a diff.
- `--open-pr` first reviews the patch and its test, as `drydock ship` does. An important finding or
  an incomplete review means no PR: you get the patch and the findings. Otherwise it pushes to a new
  `drydock/...` branch and opens a draft PR (`--base`, default `main`). Your CI will run that code.
- A feature request is handled the same way: the failing test is an acceptance test for the
  requested behaviour, with the same fail-before, verification, review and draft-PR (`feat:`) rules.
  Questions are turned down.
- `--max-usd`, `--max-minutes`, `--max-patch-files` and `--max-patch-lines` override the limits.
- `--web` sends the fixers' library questions to Tavily (needs `TAVILY_API_KEY`).
- `--resume` continues a run that stopped after reproducing the bug.
- `--approve-plan` stops after reproducing and shows the plan (cause, files, failing test) before
  any fixer runs. At a terminal you approve, reject or add a note. Without one, the run stops and
  `--resume <run id> --approve` (optionally `--note`) continues it. A rejected run stays rejected.
  The approval holds only for the same repository and issue text.
- `--steerable` lets `drydock steer <run id> "..."` add a note while the run goes on. The agent at
  work reads it before its next model call, marked as your guidance. The judges and reviewers never
  see it, and the checks are the same. Notes come only from that command. A resumed run keeps
  reading them. A run takes at most 20 notes (8000 characters), and says if it stopped with any
  unread.
- Read the test and the diff yourself: test code runs in the same process as the proof.

`fix` also shows its fixers the repository's `CLAUDE.md` and `AGENTS.md`, taken from the base
commit, fenced and marked as untrusted guidance (`fix-ci` does not: there the failing commit may
be someone else's change).

#### Your own MCP servers

`ask` and `fix` take `--mcp-config FILE`, a JSON file you write. It is never read from the target
repository. Each server's tools are offered only to the agents it names (`ask`, `triage`,
`explorer`, `localizer`, `reproducer`, `fixer`), and their results reach the model fenced as
untrusted text. A server runs on your machine, outside the sandbox, so list only ones you trust.

```json
{"servers": [{"name": "docs", "command": "C:/tools/docs-mcp.exe", "agents": ["fixer", "ask"]}]}
```

Long agent runs also stay small: past 240,000 characters, old tool results are replaced by a
short note saying which tool to call again.

### See why a run ended

```powershell
uv run drydock runs list                       # newest first: stage, cost, issue, reason
uv run drydock runs show <run id>              # agents, tokens, rejected patches; --json too
```

Both only read `runs/`, so they are safe beside a running command.

### Limits

The defaults can be changed with `drydock.toml` in Drydock's own folder (or the file named by
`DRYDOCK_CONFIG_FILE`), never from the repository being worked on. Environment variables
(`DRYDOCK_PATCH_MAX_LINES`, ...) override the file, and flags override both.

```toml
[limits]
patch_max_files = 10        # default 5
patch_max_lines = 500       # 200
review_max_checks = 30      # 20
review_max_nits = 10        # 5
exec_timeout_s = 1200       # 600, at most 3600
exec_max_timeout_s = 3600   # caps every command; unset, agents may ask for 1800
steward_max_attempts = 5    # 3
run_max_usd = 20            # 10; also run_max_minutes (90), run_max_tokens (5000000)

[agents.fixer]              # also triage, explorer, localizer, reproducer, reviewer, ...
max_turns = 120
max_usd = 5.0               # also max_total_tokens, max_output_tokens, max_output_ceiling, max_context_tokens
```

Sandbox isolation (network, memory, processes, disk) cannot be changed here.

### Prices for other models

Only Anthropic models have built-in prices. For others, cost shows as "unknown" and the USD limits
do nothing until you give prices, in USD per million tokens, keyed by the model id:

```powershell
$env:DRYDOCK_MODEL_PRICES='{"some-model": {"input": 1.0, "output": 2.0, "cache_read": 0.1}}'
```

Replace the example numbers with your provider's. `cache_write` is optional (default: the input price).

### Fix red tests

```powershell
uv run drydock fix-ci --repo C:\path\to\project --log-file ci.log
```

Runs the suite twice to separate real failures from flaky tests, then accepts a patch only if the
failing tests pass and nothing else breaks. It can't edit tests or configuration, and pushes nothing.

### Review a change

```powershell
git diff main... --output change.diff
uv run drydock review --repo . --diff-file change.diff
uv run drydock review https://github.com/owner/name/pull/7
uv run drydock review --github owner/name --pr 7 --post
```

- For a pull request, its head commit is fetched into a temporary folder; your checkout is not
  touched and nothing from the PR runs on your machine. A private repository needs `GITHUB_TOKEN`.
  With `--repo`, that checkout is reviewed instead.

- A second agent tries to disprove each finding; only what survives is reported.
- `--depth quick` runs one reviewer; `deep` lets the checker run code in the sandbox.
- Reviewers follow `REVIEW.md`, `CLAUDE.md` and `AGENTS.md` (the latter two also from folders
  above a changed file). A file the change itself edits is not used.
- `--previous runs\<id>\review.json` reports only what is new.
- `--post` only comments. It exits 1 if something is important or the review is incomplete.

### Ship a branch

```powershell
uv run drydock ship --repo C:\path\to\checkout           # dry run: shows what would be sent
uv run drydock ship --repo C:\path\to\checkout --push    # push, open a draft PR, review it, print the steward commands
```

It refuses the base branch, uncommitted changes, and commits that carry keys or credential files.
It never force-pushes or merges. `--push` needs `GITHUB_TOKEN`; `--post` also puts the review on
the PR as a comment. The review runs in Docker on the pushed commit.

### Triage and approvals

```powershell
uv run drydock triage --github owner/name --issue 42
uv run drydock approvals --github owner/name --pr 7
```

`triage --apply` only adds labels the repository already has. `approvals` reads
`.drydock/approvals.yml` from the base branch and says whether a human is needed; it never approves
or merges. `--post` reports it as a check run and needs a GitHub App token.

### Steward a pull request

```powershell
uv sync --extra steward   # for the server
uv run drydock steward --github owner/name --pr 12           # dry run: saves a patch
uv run drydock steward --github owner/name --pr 12 --push    # commit, push, comment
uv run drydock steward-serve --github owner/name
uv run drydock steward-serve --github owner/name --fix-issues   # also fix issues: docs/ISSUE_TRIGGERS.md
```

The sandbox has no network, so tests that import third-party packages need an image that holds
them. Build one from a checkout you trust: from its `uv.lock`, or else from its
`requirements*.txt` files or `pyproject.toml` (plain package names and versions, wheels only).
Tests run with pytest, or with `unittest` when the project has a `tests` package and nothing in
it points to pytest. Other languages are not supported. `fix-ci` takes the image as `--image`;
`steward` finds the one built for the PR's base branch by itself, and never builds one:

```powershell
git -C C:\path\to\checkout switch main
uv run drydock sandbox-image --repo C:\path\to\checkout
```

Without it, `fix-ci` and `steward` stop before calling a model and name the missing modules.

It fixes failing pytest tests on a PR, addresses review comments from people with write access and
merges the base branch in on a conflict (not yet tried against real GitHub). Read [`docs/GITHUB_APP.md`](docs/GITHUB_APP.md) before using
`--push`. GitHub commands that write, and private repositories, need `GITHUB_TOKEN`.

### Serve an MCP host

```powershell
claude mcp add drydock -- uv --directory C:\path\to\drydock run drydock mcp-serve --root C:\path\to\repos
```

One tool, `fix_issue(repo, issue)`, returns the failing test and the patch. It accepts only repos
under `--root`, runs one fix at a time under the run limits, and has no GitHub access. A run takes
minutes, so raise your host's MCP tool timeout (`MCP_TOOL_TIMEOUT` in Claude Code).

### Memory across runs

`fix`, fixes from issue triggers and the MCP server remember, per repository, fixes that passed and approaches that did not,
in `memory.db` under `DRYDOCK_RUNS_DIR`. Later runs get them as fenced hints. `eval` never does.

```powershell
uv run drydock memory list --repo C:\path\to\repo     # also show, forget, export, import
uv run drydock memory add "tests need the dev extra" --repo C:\path\to\repo
uv run drydock memory sync --repo C:\path\to\repo     # learn from merged or closed PRs
```

Turn it off with `--no-memory` (`fix`, `steward-serve`, `issue-event`) or `DRYDOCK_MEMORY=false`.

### Learning from feedback

```powershell
uv run drydock improve collect --repo C:\path\to\repo     # [--pr <url>]; no model is called
```

`collect` lists what was said about Drydock's work on that repository: comments by owners, members
and collaborators on its pull requests, pull requests closed unmerged, and patches the gates
rejected, each with the skills its run loaded. It is kept in `improve/` under `DRYDOCK_RUNS_DIR`
(set that to an absolute folder outside the target repository: every `improve` command refuses one
inside it).

**Learned skills.** `fix` (pipeline and `--mode solo`) loads a folder kept for the target
repository, `improve/<name>-<hash>/learned/` under `DRYDOCK_RUNS_DIR` (`collect` prints the parent):

```text
learned/plugin.toml        name, version, description, fixer_skills, reviewer_skills, reproducer_skills
learned/skills/<name>.md   a skill with its usual name/description header
```

The named skills are put into those agents' prompts, at most 2000 characters per agent, and traced
as `skill_injected`. The folder can't add agents, tools, protected files or budgets, and the gates
don't read it. With no folder nothing changes. It is never read from inside the target repository.
Plugins can also name `fixer_skills` and `reviewer_skills`; those are listed for the agent to load.

**The eval gate.** Test a skill you wrote before you add it:

```powershell
uv run drydock improve draft C:\drafts\our-names.md --for fixer --repo C:\path\to\repo
uv run drydock improve eval <proposal-id> --repo C:\path\to\repo     # --case, --max-tokens (default 4000000)
```

`eval` runs the current and the proposed skills on the seeded bugs (fixer, reproducer) or the review
cases (reviewer). It blocks the proposal on a failed static check (URLs, fetch or install commands,
words about skipping tests or rules, size), if the text never reached an agent, on a regression (a
failure is rerun 3 times first; a planted defect reported as important must stay important), on more than 20% extra tokens, or if the budget runs out. It calls
your model many times and never applies anything. A new text is judged for every kind of agent that already has
a skill of that name, a run that errors is not a baseline, and `--case` needs a review case with a
planted defect. A pass shows no harm on these cases, not that the
skill helps; the static checks are a filter, so read the skill yourself.

### Measure

These call your model many times, so start with one case.

```powershell
uv run drydock eval --case pagination
uv run drydock eval --report out\eval.html          # also writes eval.json and eval.csv
uv run drydock eval-review --report out\review.html   # runs all 26 review cases
uv run python -m drydock.eval.report one.json two.json -o compare.html
```

A SWE-bench-Lite subset needs your own JSONL of the dataset, clones named `owner__name` and
images with each project's dependencies. It is not the official harness, and `--gold` shows
whether an image can pass an instance before you pay for a model run.

```powershell
uv run python -m drydock.eval.swebench_lite lite.jsonl --repos C:\swe\repos --image "my-swe:{instance_id}" --report out\gold.html --gold
uv run python -m drydock.eval.swebench_lite lite.jsonl --repos C:\swe\repos --image "my-swe:{instance_id}" --report out\swe.html --limit 1
```

`DRYDOCK_RUN_MAX_USD`, `DRYDOCK_RUN_MAX_TOKENS` and `DRYDOCK_RUN_MAX_MINUTES` cap a run.

## Docs

- [`CLAUDE.md`](CLAUDE.md): rules for Claude Code while building this repo
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): components, data flow, state machine
- [`docs/AGENTS.md`](docs/AGENTS.md): every agent's contract (inputs, tools, outputs)
- [`docs/SANDBOX.md`](docs/SANDBOX.md): unified policy model and the three backends
- [`docs/ROADMAP.md`](docs/ROADMAP.md): phases → sessions → files
- [`docs/SESSION_PROMPTS.md`](docs/SESSION_PROMPTS.md): copy-paste prompts to start each Claude Code session
