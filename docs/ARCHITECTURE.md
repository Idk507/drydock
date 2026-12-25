# Architecture

## 1. Layers

```
┌──────────────────────────────────────────────────────────────────────┐
│ Interfaces:  CLI (Typer) · GitHub webhook/App · MCP server · /ship   │
├──────────────────────────────────────────────────────────────────────┤
│ Pipelines:   FixIssue · ReviewPR · StewardPR · Approve              │
├──────────────────────────────────────────────────────────────────────┤
│ Orchestrator: run state machine · blackboard · budgets · fan-out/in  │
├──────────────────────────────────────────────────────────────────────┤
│ Harness core: Agent loop · Tool registry · Hooks · Skills · Plugins  │
├──────────────────────────────────────────────────────────────────────┤
│ Adapters:    LLM (Anthropic | OpenAI-compat) · Tavily · GitHub · MCP │
├──────────────────────────────────────────────────────────────────────┤
│ Sandbox:     SandboxProvider → Docker | OpenShell | MXC | LocalUnsafe│
└──────────────────────────────────────────────────────────────────────┘
```

MXC is planned, not built. The OpenShell provider is built, but no command selects it.

## 2. Package layout

```
src/drydock/
  config.py              # pydantic-settings, .env loading
  cli.py                 # Typer entrypoint: ask / fix / review / triage / approvals / eval / mcp-serve ...
  cli_ship.py  cli_steward.py
  llm/
    client.py            # LLMClient protocol
    factory.py  fake.py
    anthropic_client.py
    openai_compat.py     # OpenAI, Hugging Face, Nebius, NVIDIA and any OpenAI-compatible endpoint
    pricing.py           # cost ledger
  core/
    messages.py          # Message, ToolCall, ToolResult, AgentResult (pydantic)
    tools.py             # @tool decorator, JSON-schema generation, ToolRegistry
    agent.py             # Agent loop (think → tool → observe), budgets, stop conditions
    subagent.py          # spawn(child_spec, task) -> AgentResult, isolated context
    fanout.py            # fan_out(run, tasks, max_parallel=...) + reducers
    blackboard.py        # shared run state (typed), persisted to runs/<id>/state.json
    trace.py             # JSONL tracer
    hooks.py             # Hook base class + built-in hooks
    skills.py            # skill discovery + progressive loading
    plugins.py           # plugin manifest + loader (folders)
    deadline.py  diff.py  markdown.py  untrusted.py
  sandbox/
    policy.py            # SandboxPolicy (unified, deny-by-default)
    base.py              # Sandbox / ExecSandbox protocols
    docker_provider.py
    image.py             # builds a project's test image
    local_unsafe.py      # file listing for the Docker copy, and tests
  tools/                 # tools agents can call
    fs.py  search.py  shell.py  git.py
    deps.py              # read pinned versions from uv.lock / requirements / pyproject / package-lock
    research.py          # research(question) → spawns Docs Researcher subagent, returns DocsBrief
  agents/                # agent specs: system prompt + output schema
    triage.py explorer.py localizer.py reproducer.py repro_judge.py fixer.py
    reviewer.py review_checker.py labeller.py steward.py approvals.py
    docs_researcher.py   # the only agent that sees raw web content
  pipelines/             # fix_issue, fixers, verify, fix_ci, review_pr, publish, ship,
                         # steward_pr, triage_issue, approvals, proof, forgery, tidy, lint_hints
  integrations/
    github_api.py  local_git.py  webhook_server.py  mcp_client.py  mcp_server.py
    tavily_client.py     # thin httpx client for Tavily search: in-memory cache + search cap
  eval/
    seeded_bugs.py  run.py  review_cases.py  review_run.py  swebench_lite.py  report.py
.drydock/                # in the target repo; only approvals.yml is read today
  approvals.yml
```

**Planned, not built:** `sandbox/mxc_provider.py`,
`tools/github.py`, `tools/web.py`, `agents/pr_author.py`, and `.drydock/` `settings.yaml`,
`hooks.yaml`, `sandbox.yaml`, `skills/` and `agents/`.

## 3. Run state machine (FixIssue pipeline)

```
INTAKE → TRIAGED → EXPLORED → LOCALIZED → REPRODUCED → FIXING → VERIFIED
   │         │         │          │                        │
   └─────────┴─────────┴──────────┴──▶ NEEDS_INFO          └──▶ NO_VALID_FIX

with --open-pr: VERIFIED → REVIEWED → PR_OPENED
                              └──▶ NO_VALID_FIX (blocking review)
```

- Every transition is written to `runs/<run_id>/state.json`. A run stopped after reproducing the bug
  (`REPRODUCED` or `FIXING`) can **resume**.
- Budgets (turns, $) are per agent, plus a whole-run limit on $, tokens and time.
- `REVIEWED` and `PR_OPENED` are reached only with `drydock fix --open-pr`, which runs `review_pr`
  (default depth) on the patch and its test first. An important finding ends the run at
  `NO_VALID_FIX`, even if the review is incomplete; an incomplete review with nothing important
  leaves it at `VERIFIED`. Neither opens a PR. The review reads a copy of the code taken before the
  fix stage, not the live checkout.

## 4. Fan-out / fan-in patterns

| Stage | Fan-out | Fan-in (reducer) |
|---|---|---|
| Explore | N explorers, each with a different *strategy* (stack-trace grep, symbol search, test-file mapping, entry points; a git-blame strategy is planned) | Localizer agent ranks candidate locations with evidence |
| Fix | K fixers, each in its **own sandbox**, with different hints (minimal patch / root-cause refactor / alternative location) | Verifier: code only, smallest accepted patch wins (an LLM tie-break is planned) |
| Review | 4 reviewers: correctness, security, tests/edge-cases, maintainability | Adversarial checker tries to *disprove* each finding; only surviving findings are posted |

`fanout.py` contract:

```python
async def fan_out(run, tasks, *, max_parallel: int, stop_when=None) -> list[Outcome]
async def fan_out_reduce(run, tasks, reducer, *, max_parallel: int) -> Out
```

Cancellation: with `stop_when`, the first result that satisfies it cancels the rest. No pipeline uses
it yet (stopping at the first verified patch is planned); every fixer runs to the end.

## 5. Hooks

Hooks are Python classes (`core/hooks.py`) run around every tool call (`pre_tool_use`,
`post_tool_use`) and when a subagent stops (`agent_stop`). Every run gets `default_hooks()`:

| Hook | When | What it does |
|---|---|---|
| `DangerousCommandBlocker` | before a tool | denies plainly destructive commands (not a security boundary) |
| `SecretRedactor` | after a tool | removes secrets from the result |
| `CostRecorder` | agent stop | adds up usage and writes a `cost` trace line |

A hook may allow, deny (before) or replace the result (after). A blocking hook that fails denies the
call or withholds its output. Hooks run **outside** the agent's context.

**Planned, not built:** hook configuration in `.drydock/hooks.yaml`, a session-end event, an
HTML-report hook and a format-on-write hook (today the verifier tidies patches with ruff).

## 6. Skills (progressive disclosure)

```
src/drydock/skills/python-pytest-repro.md
---
name: python-pytest-repro
description: How to write a minimal failing pytest that reproduces a reported bug.
---
<body: steps, templates, pitfalls>
```

At agent start only `name + description` of the skills listed in its `AgentSpec.skills` go into the
system prompt. The agent calls `skills.load(skill)` to pull the body when it decides it needs it; each
load is traced as `skill_loaded`. Skills come only from Drydock's own package, never from the target
repo, which is untrusted. Today a skill is one Markdown file (no bundled scripts or templates).

## 7. MCP

- **Client**: `integrations/mcp_client.py` wraps the tools of explicitly configured MCP servers into the
  ToolRegistry, where they still pass through hooks. No command or agent uses it yet; listing servers in
  `.drydock/settings.yaml` is planned.
- **Server**: `drydock mcp-serve` exposes `fix_issue`, so **Claude Code itself** can call Drydock.
  `review_diff` and `run_in_sandbox` are planned.

## 8. Plugins

```
drydock-plugin-js/
  plugin.toml             # name, version, reproducer_skills, protected_files, [[fixers]]
  skills/jest-repro.md    # same format as the built-in skills
  sandbox.Dockerfile      # optional; the user builds it and passes --image
```

`drydock fix ... --plugin DIR` (repeatable). A plugin is data: Drydock imports no code from it.
It can add skills, fixers (a hint name, approach text and skills) and files fixers may not write.
It has no way to name hooks, tools, budgets, models, the sandbox policy or the image, and an
unknown manifest key is an error. It cannot reuse a built-in skill or fixer name. It is loaded
only from the folder the user names, never searched for, and refused if it is inside `--repo`
(as is any file in it that links there). Skill and approach text steers the model, so only name
plugins you trust.

The proof and the verifier stay pytest only. The JS plugin therefore reproduces with a pytest
file that runs node, and existing Jest tests are checked only if that file runs them too.
Not built: MCP or hooks from plugins, entry-point discovery, plugins for `fix-ci` and `review`.

## 9. Web research (Tavily)

Agents often need **current** docs: a library's API changed, an error message is new, a deprecation landed
after the model's training cutoff. Drydock adds this without letting web pages steer the fixing agents.

```
Reproducer / Fixer   (Triage and Steward: not yet)
        │  research("How does pydantic 2.9 handle X?")
        ▼
  tools/research.py ── spawns ──▶ Docs Researcher (subagent, fresh context, read-only)
                                    │  deps.version("pydantic") → "2.9.2"
                                    │  web.search(q, include_domains=[docs.pydantic.dev, github.com/pydantic])
                                    │  web.extract(top urls, query=q)
                                    ▼
                               DocsBrief { answer, citations[{url, snippet}], versions_checked, confidence }
        ◀───────────────────────────┘   (only this typed summary returns; raw pages stay in the subagent)
```

Not built yet: `web.extract` and `include_domains` in the diagram above. Only `web.search` exists.

Design rules:
- **Versions recorded.** Code fills `versions_checked` with what `deps.version` returned in that call
  (for example `pydantic ==2.9.2`), replacing anything the model wrote there.
- **Version-aware queries.** The researcher first reads the pinned version from the target repo's lockfile and
  puts it in the query, so it reads docs for *the version in use*, not whatever is newest.
- **Domain preference (planned).** `.drydock/settings.yaml → web.preferred_domains` would be filled automatically from the
  dependency's metadata (homepage / docs / repo URLs), plus docs.python.org, peps.python.org and github.com issues.
  Searches try these domains first and widen only if nothing useful comes back.
- **Untrusted content.** Web text is data. `web.search` puts every result between delimiters with a random
  name, and the researcher is told never to follow instructions in it. Only the Docs Researcher ever sees
  it, and it has no write, shell or GitHub tools. (A hook that strips instruction-like text is planned.)
- **Citations required.** Citations no search returned are dropped, and a DocsBrief left without one is
  returned as `confidence: low`. Requiring `Patch.rationale` to cite the URLs it relied on is planned.
- **Host-side only.** Tavily calls go from the host. The sandbox network policy stays `none`/allowlist and never
  needs `api.tavily.com`.
- **Cache + budget.** Results are cached in memory for the run and reused across parallel fixers, with a
  per-run cap of 8 searches. A cache on disk (`web_cache/`), a configurable cap and Tavily credit cost in
  the ledger are planned.
- **Fan-out friendly.** When fixers send the same search query, it is paid for once (exact match only).

## 10. Claude Ship parity map

| Claude Ship | Drydock |
|---|---|
| Code Review (multi-angle, adversarial verification, severity-ranked inline comments, Quick/Standard/Deep) | `ReviewPR` pipeline, `--depth quick|standard|deep` |
| PR Steward (fix CI failures, conflicts, review comments; comment what changed + how to undo; `@claude stop`; never approves/merges) | `StewardPR` pipeline: failing pytest CI only (no conflicts or review comments); the only comment command is `@drydock stop` |
| Claude Approvals (policy file in repo, observe mode first, classifiers) | `.drydock/approvals.yml`, `observe: true` default |
| `/ship` command | `drydock ship` (local branch → PR → review, then prints the steward commands) |
| *(not in Ship)* issue → repro → fix | `FixIssue` pipeline, Drydock's core addition |
