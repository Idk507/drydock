# Drydock 🛠️⚓

> **Issue in → verified pull request out.**
> An open-source, multi-agent harness that reproduces a GitHub issue inside a policy-locked sandbox,
> localizes the bug, fans out parallel fix attempts, verifies them, reviews them adversarially,
> and opens a PR — then stewards that PR through CI and review.

A ship goes into a *drydock* to get repaired. A repository goes into Drydock to get fixed.

Inspired by **Claude Ship** (Anthropic, Nov 2026: Code Review → PR Steward → Claude Approvals, plus `/ship`)
and by the issue-to-PR workflow of coding agents like Claude Code. Drydock is a learning project and is not affiliated with Anthropic.

---

## What it does

```
GitHub Issue
   │
   ▼
┌──────────┐   ┌───────────────────────┐   ┌─────────────┐
│ Triage   │──▶│ Explorers ×N (fan-out)│──▶│ Localizer   │  (fan-in)
└──────────┘   └───────────────────────┘   └─────┬───────┘
                                                 │
            ┌────────────────────────────────────┘
            ▼
     ┌─────────────┐      must FAIL on main
     │ Reproducer  │──────────────────────────┐
     └─────────────┘                          │
            ▼                                 │
  ┌──────────────────────────┐                │
  │ Fixers ×K (fan-out),     │  each in its   │
  │ one sandbox per attempt  │  own sandbox   │
  └────────────┬─────────────┘                │
               ▼                              │
     ┌──────────────────┐   repro must PASS,  │
     │ Verifier (fan-in)│◀── suite must PASS ─┘
     └────────┬─────────┘
              ▼
  ┌───────────────────────────────┐
  │ Reviewers ×4 angles (fan-out) │──▶ Adversarial Checker (fan-in) ──▶ findings
  └───────────────────────────────┘
              ▼
       ┌────────────┐     ┌──────────────┐     ┌───────────────┐
       │ PR Author  │──▶  │ PR Steward   │──▶  │ Approvals     │
       └────────────┘     │ (CI, comments│     │ (policy file, │
                          │  conflicts)  │     │  observe mode)│
                          └──────────────┘     └───────────────┘
```

## Harness features (built from scratch, the way Claude Code does it)

| Capability | What Drydock implements |
|---|---|
| **Agent loop** | Tool-calling loop with budgets (tokens, turns, wall-clock), retries, structured outputs |
| **Subagents** | Isolated context per subagent; parent receives only a typed summary |
| **Fan-out / fan-in** | `asyncio` task groups; explorers, fixers and reviewers run in parallel and are merged by a reducer agent |
| **Sandbox** | One provider interface, three backends: **Docker** (baseline), **NVIDIA OpenShell**, **Microsoft Execution Containers (MXC)** |
| **Hooks** | `PreToolUse`, `PostToolUse`, `SubagentStart/Stop`, `SessionEnd`, can block, rewrite or log |
| **Skills** | `SKILL.md` folders loaded progressively (name + description first, body on demand) |
| **MCP** | Client (consume GitHub MCP / others) **and** server (expose Drydock as tools to Claude Code) |
| **Plugins** | Installable bundles of agents + skills + hooks + MCP servers |
| **Web research** | Tavily search + extract behind a read-only *Docs Researcher* subagent: version-aware, cited, cached, injection-isolated |
| **Observability** | Per-run JSONL trace, cost ledger, replayable transcripts, HTML run report |
| **Evaluation** | Resolve-rate on a SWE-bench-Lite subset + a custom "seeded bugs" set |

## Tech stack

Python 3.12 · `uv` · Typer (CLI) · Pydantic v2 · asyncio · Anthropic SDK + OpenAI-compatible client (OpenAI, Hugging Face, Nebius, any compatible endpoint) · Tavily (web search) ·
Docker / OpenShell / MXC · GitHub REST via `httpx` · MCP Python SDK · pytest · Rich

## Works today: ask about a repo (Phase 1)

```powershell
uv sync
uv run drydock ask --repo . --i-know-this-is-unsafe "Where is the agent loop implemented?"
```

It only reads. There is no sandbox yet, hence the flag, and file contents are sent to your LLM
provider (files that conventionally hold secrets, such as `.env` and `*.pem`, are refused).
Set `DRYDOCK_LLM_PROVIDER` and that provider's key in `.env`; providers other than Anthropic also
need `DRYDOCK_MODEL_FAST`, `DRYDOCK_MODEL_STANDARD` and `DRYDOCK_MODEL_STRONG`.
Each run writes a redacted trace to `runs/<run_id>/trace.jsonl`.

Once per clone, turn on the hook that blocks pushing secrets:

```powershell
git config core.hooksPath .githooks
```

## In progress: reproduce and fix a bug (`drydock fix`)

`fix` triages an issue, sends four explorers over the code in parallel, localizes the cause and
writes a failing test. The test only counts if Drydock runs it on an untouched copy of the repo
and sees it fail. Then three fixers try in parallel, and each patch is run: the new test must pass
and no passing test may break. You get a diff; your repository is not changed.

It needs Docker running, and the sandbox image built once:

```powershell
docker build -t drydock-sandbox -f docker/sandbox.Dockerfile docker
```

```powershell
uv run drydock fix --repo C:\path\to\project --issue-file bug.md
```

To measure it, run the ten planted bugs (start with one; every case calls your model many times):

```powershell
uv run drydock eval --case pagination
uv run drydock eval --report out\eval.html    # also writes eval.json and eval.csv
uv run python -m drydock.eval.report one.json two.json -o compare.html
```

The pipeline is tested end to end with real pytest and `git apply` and a scripted model, and the
sandbox passes on real Docker. It has not yet been run with a real model.

## Red tests in CI (`drydock fix-ci`)

```powershell
uv run drydock fix-ci --repo C:\path\to\project --log-file ci.log
```

Runs the suite twice to find what really fails (a test that failed once is reported as flaky, not
"fixed"), lets three fixers try, and accepts a patch only if those tests pass and nothing else
breaks. It can't edit tests or configuration, and it pushes nothing: you get a diff.

## Review a change (`drydock review`)

Four reviewers read a diff from different angles (correctness, security, tests, maintainability).
A second agent then tries to disprove each finding, and only what survives is reported, ranked
important, nit or pre-existing.

```powershell
git diff main... --output change.diff
```

```powershell
uv run drydock review --repo . --diff-file change.diff
```

- `--depth quick` runs one reviewer; `deep` lets the checker run code in the sandbox.
- `--previous runs\<id>\review.json` reports only what is new and says what was resolved.
- A `REVIEW.md` in the repository is followed, unless the diff itself changes it.
- Added lines that look like keys are reported by pattern and are not sent to the model.
- A reviewer that fails makes the review "incomplete", never clean.

Review quality has not been measured: that needs a real model and a labelled set of diffs.

## With GitHub

Needs `GITHUB_TOKEN` in your `.env` for anything that writes (and to read private repositories).

```powershell
uv run drydock fix --repo C:\path\to\checkout --github owner/name --issue 42 --open-pr
```

```powershell
uv run drydock review --repo C:\path\to\checkout --github owner/name --pr 7 --post
```

- Without `--open-pr` or `--post`, nothing is written to GitHub.
- A fix is committed to a new `drydock/...` branch and opened as a **draft** PR. It is refused if
  your checkout differs from the target branch in any file it changes.
- A posted review only comments. Drydock can't merge, approve, close or move a branch.
- Issue comments reach the agents only from the repository's owner, members and collaborators.

To sort an incoming issue (type, priority, labels, likely duplicates):

```powershell
uv run drydock triage --github owner/name --issue 42
```

`--apply` adds only labels the repository already has, at high confidence, at most three, and
never one that looks as if it starts automation (`auto-merge`, `deploy`, ...). It posts no comment.

This has been tested against a fake GitHub only.
## From an MCP host (`drydock mcp-serve`)

An MCP host such as Claude Code can ask Drydock to fix a bug in a local repository:

```powershell
claude mcp add drydock -- uv --directory C:\path\to\drydock run drydock mcp-serve --root C:\path\to\repos
```

One tool, `fix_issue(repo, issue)`: it returns the failing test and the patch, and changes nothing
in the repository. It runs only in the Docker sandbox, has no GitHub access, accepts only repos
under `--root`, runs one fix at a time and stops at `DRYDOCK_RUN_MAX_USD` / `_TOKENS` / `_MINUTES`.
A run takes minutes, so raise your host's MCP tool timeout (`MCP_TOOL_TIMEOUT` in Claude Code).

In the other direction, `drydock.integrations.mcp_client` wraps the tools of MCP servers you list
in your own config file into the tool registry. No command uses it yet. Tested in process with a
scripted model; not yet tried from a real host.

## Quick start (Windows, PowerShell)

Needs Python 3.12, `uv` and Docker Desktop.

```powershell
git clone https://github.com/Idk507/drydock; cd drydock
uv sync
docker build -t drydock-sandbox -f docker/sandbox.Dockerfile docker
copy .env.example .env   # set DRYDOCK_LLM_PROVIDER, its key and the DRYDOCK_MODEL_* names
uv run drydock fix --repo C:\path\to\checkout --issue-file bug.txt
```

| Command | What it does |
|---|---|
| `fix --repo . --issue-file bug.txt` | Reproduce a bug and propose a verified fix, saved as a diff |
| `fix --repo . --github owner/name --issue 42 --open-pr` | The same from a GitHub issue, then a draft PR (your CI will run it) |
| `fix ... --web` | Let the fixers look up library docs through Tavily |
| `fix ... --resume <run id>` | Continue a run that stopped after reproducing the bug |
| `fix-ci --repo .` | Make failing tests pass |
| `review --repo . --diff-file change.diff` | Review a change |
| `triage --github owner/name --issue 42` | Suggest type, priority, labels and duplicates |
| `eval`, `eval-review` | Measure fixing and reviewing on built-in cases |

## Docs

- [`CLAUDE.md`](CLAUDE.md): rules for Claude Code while building this repo
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): components, data flow, state machine
- [`docs/AGENTS.md`](docs/AGENTS.md): every agent's contract (inputs, tools, outputs)
- [`docs/SANDBOX.md`](docs/SANDBOX.md): unified policy model and the three backends
- [`docs/ROADMAP.md`](docs/ROADMAP.md): phases → sessions → files
- [`docs/SESSION_PROMPTS.md`](docs/SESSION_PROMPTS.md): copy-paste prompts to start each Claude Code session

## Resume bullets (fill in real numbers after Phase 9)

- Built **Drydock**, a multi-agent issue-to-PR system (11 specialized agents, parallel fan-out/fan-in) that resolved **__%** of a 50-task SWE-bench-Lite subset at **$__/task**.
- Designed a **sandbox abstraction** over Docker, NVIDIA OpenShell and Microsoft Execution Containers with a single deny-by-default policy model (filesystem, network, process).
- Implemented a Claude-Code-style **harness**: hooks, progressive-disclosure skills, plugins, MCP client + server, and replayable JSONL traces.
- Added **version-aware web research** (Tavily) through an isolated, citation-enforcing subagent; ablation showed **+__%** resolve rate on tasks involving recent library changes.
- Shipped an **adversarial code-review pipeline** (4 reviewer angles + verifier) that cut false-positive findings by **__%** on a labeled set.
