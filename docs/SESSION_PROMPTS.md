# Session prompts for Claude Code

Paste one of these at the start of a Claude Code session in the repo root. Claude Code reads `CLAUDE.md` automatically.

## Generic opener (use every session)

```
Read CLAUDE.md and docs/ROADMAP.md. We're on Session <X.Y>.
Before writing anything, tell me: the files in this session in order, and for the FIRST file only:
its purpose, key design decisions, and how we'll test it. Then wait for my "go".
After each file: run its test, show me the PowerShell command, and wait for "next".
At the end, update the Progress log.
```

## Session 0.2: project scaffold

```
Session 0.2. Create pyproject.toml for a uv-managed Python 3.12 package "drydock" (src layout),
with deps: pydantic>=2, pydantic-settings, typer, rich, httpx, structlog, anthropic, openai, mcp, tavily-python;
dev deps: pytest, pytest-asyncio, ruff, mypy. Add a [project.scripts] entry drydock = "drydock.cli:app".
One file at a time: pyproject.toml first. Explain each section. Give Windows PowerShell commands.
```

## Session 1.2: LLM client

```
Session 1.2. Design LLMClient as a Protocol with one async method:
complete(messages, tools, model_tier, max_tokens) -> LLMResponse (text, tool_calls, usage).
Implement Anthropic first, then one OpenAI-compatible client for every other provider (OpenAI, Hugging Face,
Nebius, any compatible endpoint). Both read their connection from config.Settings.llm_endpoint().
Map model_tier fast/standard/strong to model ids per provider in config. No vendor types may leak out of llm/.
Tests use a FakeLLMClient. Check each provider's current docs for model ids instead of guessing.
```

## Session 1.4: agent loop

```
Session 1.4. Implement core/agent.py: an async loop of model → tool calls → results → model until
(a) the model returns a final answer matching output_schema, (b) budget exceeded, or (c) max_turns.
Tool errors are returned to the model as tool results, not raised. Every turn goes to core/trace.py (JSONL).
Write tests with FakeLLMClient scripts covering each stop condition.
```

## Session 2.1: Docker sandbox

```
Session 2.1. Start with sandbox/policy.py (pydantic model of docs/SANDBOX.md section 2), then base.py protocols,
then docker_provider.py using the docker CLI via asyncio subprocess (no docker SDK). It must refuse
to start if a policy rule can't be enforced. Then tests/sandbox/test_conformance.py, parametrized by provider.
I'm on Windows with Docker Desktop: handle Windows paths for bind mounts.
```

## Session 2.2 / 2.3: OpenShell and MXC

```
Session 2.2 (or 2.3). First, read the current upstream docs/samples for <NVIDIA OpenShell | Microsoft MXC>
and summarise for me: install steps on my machine (Windows; OpenShell via WSL2), how a policy is expressed,
and how to exec a command and get stdout/exit code. Only then propose the provider file. Map our
SandboxPolicy onto it and list any rules it cannot enforce.
```

## Session 3.2: fan-out

```
Session 3.2. Implement core/fanout.py: fan_out(spec, tasks, max_parallel, reducer, first_valid_wins=False)
using asyncio.TaskGroup and a Semaphore. Child failures become AgentResult(stop_reason="error", output=None), not crashes.
Support cancellation of siblings when first_valid_wins. Test with fake agents that sleep / fail / succeed.
```

## Session 3.5: web research with Tavily

```
Session 3.5. First read the current Tavily Python SDK docs (docs.tavily.com/sdk/python/reference) and summarise
the search() and extract() parameters we'll use (query, search_depth, max_results, include_domains,
include_raw_content; extract urls, query, extract_depth). Then, one file at a time:
1. integrations/tavily_client.py: AsyncTavilyClient wrapper, disk cache in runs/<id>/web_cache, per-run budget,
   credit usage into the cost ledger, TAVILY_API_KEY from config.
2. tools/web.py: web.search and web.extract tools. Results are wrapped as untrusted content.
3. tools/deps.py: read pinned versions + docs/homepage URLs from uv.lock, requirements*.txt, pyproject, package-lock.
4. agents/docs_researcher.py: read-only spec, output DocsBrief with citations; low confidence if uncited.
5. tools/research.py: research(question) spawns the researcher as a subagent, dedupes identical questions
   across parallel callers.
Tests must use a FakeTavilyClient: no real network in pytest.
Also confirm the Nebius model we use for this agent supports tool calling.
```

## Session 7.1: adversarial review

```
Session 7.1. Reviewer spec takes an `angle` (correctness | security | tests | maintainability).
Review checker receives each finding and must try to disprove it using the code and, if useful,
by running a test in the sandbox. Output CONFIRMED/REJECTED with evidence. Only CONFIRMED get posted.
```

## Closing prompt (end of every session)

```
Summarise what we built this session in 5 bullets, update the Progress log in docs/ROADMAP.md,
and suggest a conventional-commit message. Don't commit; I'll do it.
```
