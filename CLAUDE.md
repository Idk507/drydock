# CLAUDE.md: Working rules for Drydock

You are helping a developer build **Drydock**, a multi-agent issue → reproduce → fix → verify → review → PR system.
Read `docs/ROADMAP.md` to find the **current phase and session** before doing anything.

## The developer's working style (non-negotiable)

1. **One file at a time.** Propose the next file, explain *why it exists and how it fits*, write it, then stop.
   Wait for "next" before writing another file. Never scaffold many files in one go.
2. **Explain while building.** For each file: purpose → key design decisions → how to test it → what comes next.
3. **Windows first.** The dev machine is Windows. Give **PowerShell** commands (`;` not `&&`, `copy` / `Remove-Item`,
   `$env:VAR="x"`). Use `pathlib` everywhere and never hard-code `/` paths. Linux-only things (OpenShell) run via WSL2; say so explicitly.
4. **Every file ships with a test or a runnable check** in the same session.
5. At the end of each session, update the **Progress log** at the bottom of `docs/ROADMAP.md`.

## Project conventions

- Python 3.12, managed with `uv`. Run things with `uv run ...`.
- Package root: `src/drydock/`. Tests: `tests/` mirroring the package path.
- Pydantic v2 models for every message crossing an agent boundary. No untyped dicts between agents.
- Async by default (`asyncio`). Fan-out uses `asyncio.TaskGroup`.
- Lint/format: `ruff`. Types: `mypy --strict` on `src/drydock/core` and `src/drydock/sandbox`.
- Logging: `structlog`, JSON. Every agent turn is appended to `runs/<run_id>/trace.jsonl`.
- LLM access only through `drydock.llm.client.LLMClient`. Never import a vendor SDK elsewhere.
- Shell/file execution against a target repo happens **only inside a sandbox** (`drydock.sandbox`). Never `subprocess`
  into the target repo on the host. The exception is `LocalUnsafe` provider, test-only and gated by `--i-know-this-is-unsafe`.
- Secrets come from `.env` via `pydantic-settings`; never log them. A `PreToolUse` hook redacts tokens in traces.

## Architecture invariants

- Subagents get a **fresh context** and return a **typed summary** (`AgentResult`). The parent never sees the child's transcript.
- Fan-in is done by a **reducer** (deterministic code or a reducer agent), never by concatenating raw outputs.
- The reproducer's test **must fail on the base commit** before any fixer runs. No repro → stop with a "needs info" report.
- A fix is accepted only if: repro test passes, previously-passing tests still pass, diff is within the size budget.
- **Web content is untrusted data.** Only the Docs Researcher sees raw Tavily results. Every other agent gets a typed
  `DocsBrief` with citations through the `research()` tool. Tavily is called from the host, never from inside a sandbox.
- PR Author opens **draft** PRs by default. Drydock never merges. Approvals only *reports* unless enforcement is configured.

## Commands

```powershell
uv sync
uv run pytest -q
uv run ruff check . ; uv run ruff format .
uv run drydock --help
```

## When unsure

Ask one short question instead of guessing on: public API shapes, anything that touches a real GitHub repo, or sandbox
policy relaxations. For MXC, OpenShell, Tavily and Nebius APIs, **check the current upstream docs/samples** (github.com/microsoft/mxc,
docs.nvidia.com/openshell) instead of relying on memory: both are new and still changing.
