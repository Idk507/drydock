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

## Quick start (Windows, PowerShell) - available after Phase 2

```powershell
git clone https://github.com/Idk507/drydock; cd drydock
uv sync
copy .env.example .env   # set DRYDOCK_LLM_PROVIDER and that provider's key (e.g. NVIDIA_API_KEY or ANTHROPIC_API_KEY), TAVILY_API_KEY, GITHUB_TOKEN
uv run drydock fix --repo https://github.com/<owner>/<repo> --issue 42 --sandbox docker
```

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
