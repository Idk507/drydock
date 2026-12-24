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

## 2. Package layout (target)

```
src/drydock/
  config.py              # pydantic-settings, .env loading
  cli.py                 # Typer entrypoint: fix / review / steward / approve / mcp-serve / eval
  llm/
    client.py            # LLMClient protocol + factory
    anthropic_client.py
    openai_compat.py     # OpenAI, Hugging Face, Nebius, NVIDIA and any OpenAI-compatible endpoint
    pricing.py           # cost ledger
  core/
    messages.py          # Message, ToolCall, ToolResult, AgentResult (pydantic)
    tools.py             # @tool decorator, JSON-schema generation, ToolRegistry
    agent.py             # Agent loop (think → tool → observe), budgets, stop conditions
    subagent.py          # spawn(child_spec, task) -> AgentResult, isolated context
    fanout.py            # fan_out(specs, tasks, max_parallel) + reducers
    blackboard.py        # shared run state (typed), persisted to runs/<id>/state.json
    trace.py             # JSONL tracer, replay
    hooks.py             # HookBus + events + config loader
    skills.py            # SKILL.md discovery + progressive loading
    plugins.py           # plugin manifest + loader (entry points / folders)
  sandbox/
    policy.py            # SandboxPolicy (unified, deny-by-default)
    base.py              # SandboxProvider / Sandbox protocols
    docker_provider.py
    openshell_provider.py
    mxc_provider.py
    local_unsafe.py      # tests only
  tools/                 # tools agents can call (all routed through a Sandbox)
    fs.py  search.py  shell.py  git.py  tests.py  github.py
    web.py               # web.search / web.extract (Tavily), run on the HOST, never in the sandbox
    deps.py              # read pinned versions from uv.lock / requirements / pyproject / package-lock
    research.py          # research(question) → spawns Docs Researcher subagent, returns DocsBrief
  agents/                # agent specs: system prompt + tools + output schema
    triage.py explorer.py localizer.py reproducer.py fixer.py verifier.py
    reviewer.py review_checker.py pr_author.py steward.py approvals.py
    docs_researcher.py   # the only agent that sees raw web content
  pipelines/
    fix_issue.py  review_pr.py  steward_pr.py  approve_pr.py
  integrations/
    github_api.py  webhook_server.py  mcp_client.py  mcp_server.py
    tavily_client.py     # thin async wrapper over tavily-python (AsyncTavilyClient), cache + budget
  eval/
    swebench_lite.py  seeded_bugs.py  report.py
.drydock/                # per-target-repo config, like .claude/
  settings.yaml  hooks.yaml  approvals.yml  skills/  agents/
```

## 3. Run state machine (FixIssue pipeline)

```
INTAKE → TRIAGED → EXPLORED → LOCALIZED → REPRODUCED → FIXING → VERIFIED → REVIEWED → PR_OPENED
                                   │            │           │          │
                                   └──── NEEDS_INFO ◀───────┘          └── NO_VALID_FIX
```

- Every transition is written to `runs/<run_id>/state.json` so a run can **resume** after a crash.
- Each state has a budget (turns, tokens, $). Exceeding it moves to a terminal failure state with a report.

## 4. Fan-out / fan-in patterns

| Stage | Fan-out | Fan-in (reducer) |
|---|---|---|
| Explore | N explorers, each with a different *strategy* (stack-trace grep, symbol search, test-file mapping, git-blame on recent changes) | Localizer agent ranks candidate locations with evidence |
| Fix | K fixers, each in its **own sandbox**, with different hints (minimal patch / root-cause refactor / alternative location) | Verifier: deterministic test results first, then LLM tie-break on diff quality |
| Review | 4 reviewers: correctness, security, tests/edge-cases, maintainability | Adversarial checker tries to *disprove* each finding; only surviving findings are posted |

`fanout.py` contract:

```python
async def fan_out(spec: AgentSpec, tasks: list[Task], *, max_parallel: int, reducer: Reducer[T]) -> T
```

Cancelation: when a fixer produces a verified patch and `first_valid_wins=True`, the other tasks are cancelled.

## 5. Hooks

Configured in `.drydock/hooks.yaml`:

```yaml
PreToolUse:
  - match: { tool: "shell.run" }
    run: "drydock.hooks.builtin:block_dangerous_commands"   # can return {decision: block, reason}
PostToolUse:
  - match: { tool: "fs.write" }
    run: "drydock.hooks.builtin:ruff_format_changed_file"
SubagentStop:
  - run: "drydock.hooks.builtin:record_cost"
SessionEnd:
  - run: "drydock.hooks.builtin:write_html_report"
```

Hook result: `allow | block(reason) | modify(new_input)`. Hooks run **outside** the agent's context and output.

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

- **Client**: agents can use tools from any MCP server listed in `.drydock/settings.yaml` (e.g. GitHub MCP server).
  MCP tools are wrapped into the ToolRegistry, and they still pass through hooks.
- **Server**: `drydock mcp-serve` exposes `fix_issue`, `review_diff`, `run_in_sandbox` so **Claude Code itself** can call Drydock.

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

Design rules:
- **Version-aware queries.** The researcher first reads the pinned version from the target repo's lockfile and
  puts it in the query, so it reads docs for *the version in use*, not whatever is newest.
- **Domain preference.** `.drydock/settings.yaml → web.preferred_domains` is filled automatically from the
  dependency's metadata (homepage / docs / repo URLs), plus docs.python.org, peps.python.org and github.com issues.
  Searches try these domains first and widen only if nothing useful comes back.
- **Untrusted content.** Web text is data. A `PostToolUse` hook wraps every web result in
  `<untrusted_web_content source=...>` and strips anything that looks like instructions to the agent. Only the
  Docs Researcher ever sees it, and it has no write, shell or GitHub tools.
- **Citations required.** A DocsBrief without at least one citation is returned as `confidence: low`.
  The Fixer's `Patch.rationale` must cite the brief's URLs when it relied on one, and they go into the PR body.
- **Host-side only.** Tavily calls go from the host. The sandbox network policy stays `none`/allowlist and never
  needs `api.tavily.com`.
- **Cache + budget.** Results are cached in `runs/<id>/web_cache/` (keyed by query + params) and reused across
  parallel fixers. Per-run cap on searches and extracts (`budgets.web`), and the credit cost goes to the cost ledger.
- **Fan-out friendly.** When K fixers ask near-identical questions, `research.py` deduplicates by normalized query
  so you pay for one search.

## 10. Claude Ship parity map

| Claude Ship | Drydock |
|---|---|
| Code Review (multi-angle, adversarial verification, severity-ranked inline comments, Quick/Standard/Deep) | `ReviewPR` pipeline, `--depth quick|standard|deep` |
| PR Steward (fix CI failures, conflicts, review comments; comment what changed + how to undo; `@claude stop`; never approves/merges) | `StewardPR` pipeline, `@drydock` / `@drydock stop` |
| Claude Approvals (policy file in repo, observe mode first, classifiers) | `.drydock/approvals.yml`, `observe: true` default |
| `/ship` command | `drydock ship` (local branch → PR → review → steward loop) |
| *(not in Ship)* issue → repro → fix | `FixIssue` pipeline, Drydock's core addition |
