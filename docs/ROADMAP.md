# Roadmap: phases → sessions → files

Rule: **one file per step, one session ≈ 2–4 files**. Each session ends with green tests and a Progress-log entry.
"✅ Done when" is the acceptance check for that phase.

---

## Phase 0: Plan & scaffold *(this phase)*
**Session 0.1**: `README.md`, `CLAUDE.md`, `docs/*` (these files)
**Session 0.2**: `pyproject.toml` → `.gitignore` → `.env.example` → `src/drydock/__init__.py` → `tests/test_smoke.py`
**Session 0.3**: `.github/workflows/ci.yml` (ruff + pytest on `windows-latest` and `ubuntu-latest`)
✅ Done when: `uv run pytest` is green locally and in CI; repo is public on GitHub with the README.

## Phase 1: Harness core (single agent)
**1.1** `config.py` → `core/messages.py` → tests
**1.2** `llm/client.py` → `llm/anthropic_client.py` → `llm/openai_compat.py` (OpenAI, Hugging Face, Nebius, any compatible endpoint) → `llm/pricing.py`
**1.3** `core/tools.py` (decorator + JSON schema + registry) → `tools/fs.py` → `tools/search.py`
**1.4** `core/agent.py` (loop, budgets, stop conditions) → `core/trace.py`
**1.5** `sandbox/local_unsafe.py` (temporary) → `cli.py` with `drydock ask --repo PATH "question"`
✅ Done when: one agent can answer "where is X implemented?" on a local repo, with a JSONL trace and cost printed.

## Phase 2: Sandbox layer
**2.1** `sandbox/policy.py` → `sandbox/base.py` → `sandbox/docker_provider.py` → `tests/sandbox/test_conformance.py`
**2.2** `sandbox/openshell_provider.py` (WSL2) + conformance run
**2.3** `sandbox/mxc_provider.py` (native Windows) + conformance run + `drydock sandbox learn`
**2.4** `tools/shell.py`, `tools/tests.py`, `tools/git.py` (all sandbox-routed); remove LocalUnsafe from default path
✅ Done when: the conformance suite passes on Docker and at least one of OpenShell/MXC; agent can run `pytest` in a sandbox.

## Phase 3: Multi-agent orchestration
**3.1** `core/subagent.py` → `core/blackboard.py`
**3.2** `core/fanout.py` (TaskGroup, max_parallel, cancellation, reducers) + tests with fake agents
**3.3** `agents/triage.py` → `agents/explorer.py` → `agents/localizer.py`
**3.4** `agents/reproducer.py` + `pipelines/fix_issue.py` (up to REPRODUCED) + state machine + resume
**3.5** Web research: `integrations/tavily_client.py` → `tools/web.py` → `tools/deps.py` → `agents/docs_researcher.py` → `tools/research.py`
✅ Done when: given a local repo + issue text, Drydock produces a failing repro test with 4 explorers running in parallel,
and the trace shows at least one `research()` call returning a cited DocsBrief for the pinned library version.

## Phase 4: Fix & verify
**4.1** `agents/fixer.py` (+ hint variants) → sandbox `snapshot()` fork per fixer
**4.2** `agents/verifier.py` (deterministic scoring + tie-break) → finish `fix_issue.py` to VERIFIED
**4.3** `eval/seeded_bugs.py`: 10 small repos with injected bugs → first resolve-rate number
✅ Done when: `drydock fix --local ./repo --issue-file bug.md` outputs a verified diff on ≥6/10 seeded bugs.
As built: `uv run drydock fix --repo C:\path\to\project --issue-file bug.md` (and `uv run drydock eval` for the seeded bugs).

## Phase 5: Hooks, skills, plugins
**5.1** `core/hooks.py` + builtin hooks (dangerous-command blocker, secret redactor, cost recorder)
**5.2** `core/skills.py` + 3 starter skills (`python-pytest-repro`, `minimal-diff`, `read-stack-trace`)
**5.3** `core/plugins.py` + example `plugins/drydock-plugin-js` (jest repro skill + JS fixer spec)
✅ Done when: a hook can block `rm -rf /`; a skill is loaded on demand (visible in trace); the JS plugin fixes a seeded JS bug.

## Phase 6: GitHub + MCP
**6.1** `integrations/github_api.py` → `tools/github.py` (get issue, create branch, push, open draft PR)
**6.2** `agents/pr_author.py` → finish `fix_issue.py` to PR_OPENED
**6.3** `integrations/mcp_client.py` (wrap MCP tools into registry, hooks still apply)
**6.4** `integrations/mcp_server.py`: `drydock mcp-serve` so Claude Code can call `fix_issue`
✅ Done when: `drydock fix --repo owner/name --issue N` opens a real draft PR on your own test repo; Claude Code can invoke Drydock over MCP.
As built: `uv run drydock fix --repo C:\path\to\checkout --github owner/name --issue N --open-pr`.

## Phase 7: Review agents (Code Review parity)
**7.1** `agents/reviewer.py` (4 angles) → `agents/review_checker.py` (adversarial)
**7.2** `pipelines/review_pr.py` with `--depth quick|standard|deep`, severity-ranked inline comments
**7.3** labeled review set (20 diffs with known bugs) → precision/recall numbers
✅ Done when: review runs on any PR URL and posts only CONFIRMED findings; you have a precision number.
Measured once on 26 cases, 20 with a planted bug: 19/20 caught, 1 false alarm, so precision 95% (19/20) and recall 95% (19/20).

## Phase 8: Steward, Approvals, `ship`
**8.1** `integrations/webhook_server.py` (FastAPI; check_run, issue_comment, pull_request events) + GitHub App setup doc
**8.2** `agents/steward.py` + `pipelines/steward_pr.py` (CI failure → fix → push → "what changed / how to undo"; `@drydock stop`)
**8.3** `agents/approvals.py` + `.drydock/approvals.yml` schema + observe mode → GitHub check run
**8.4** `drydock ship` command (local branch → push → PR → review → prints the steward commands; no steward loop)
✅ Done when: break CI on a test PR → Steward fixes it unattended; Approvals check shows the policy decision in observe mode.

## Phase 9: Evaluation, observability, polish
**9.1** `eval/swebench_lite.py`: 50-task subset runner (Docker backend), results CSV
**9.2** `eval/report.py`: HTML report (resolve rate, $/task, time/task, per-stage failure funnel, fan-out ablation K=1 vs K=3,
web-research ablation: research on vs off)
**9.3** README numbers, architecture diagram image, 3-minute demo video, blog post
✅ Done when: README shows real metrics and the ablation chart; demo video linked.

---

## Progress log
| Date | Session | Files | Notes |
|---|---|---|---|
| 2026-11-29 | 0.1 | README, CLAUDE.md, docs/* | Plan drafted |
| 2026-11-29 | 0.1 | ARCHITECTURE §9, AGENTS #13, ROADMAP 3.5 | Added Tavily web research (Docs Researcher subagent) |
| 2026-11-30 | 0.2 | pyproject.toml, uv.lock, .gitignore, .env.example, src/drydock/__init__.py, tests/test_smoke.py | 2 tests, ruff and `mypy --strict` green on Windows, Python 3.12.12 (CI is 0.3). Ruff skips `*.md`. `drydock` command fails until `cli.py` (1.5). 1.1: set `env_ignore_empty=True`. `mcp` locked at 2.3.0: check SDK docs before 6.3. |
| 2026-12-05 | 0.3 | .github/workflows/ci.yml | Windows + Ubuntu, `uv sync --locked`, ruff check/format, pytest; actions pinned by SHA (checkout v7.0.1, setup-uv v10.4.0), uv 0.11.32. The four commands pass locally on Windows; actionlint not run (download blocked), first CI run happens on the PR. mypy joins in 1.1. |
| 2026-12-05 | 0.3 | (PR #1 merged) | CI green on Windows + Ubuntu for the PR and on `main`. Phase 0 done. |
| 2026-12-05 | 1.1 | config.py, .env.example, core/messages.py, ci.yml (mypy), docs | Any LLM provider: `DRYDOCK_LLM_PROVIDER` = anthropic / openai / huggingface / nebius / openai_compatible, resolved by `Settings.llm_endpoint()`; two wire protocols (Anthropic, OpenAI Chat Completions). Base URLs checked 2026-12-05; Nebius AI Studio is now Nebius Token Factory (`api.tokenfactory.nebius.com`). Messages: ToolCall, ToolResult, Message, Usage, AgentResult[T] (output only when `final`). 54 tests; ruff and `mypy --strict` on core + config green on Windows; CI now runs mypy. 1.2: model ids per tier per provider, from current docs. |
| 2026-12-05 | 1.1 | config.py, core/messages.py, tests, SESSION_PROMPTS | Review fixes after PR #2: `.env` only from Drydock's own root (a target repo's `.env` can't redirect keys); base URL must be https, or http only to localhost/127.0.0.1/::1 (LAN servers need https or a tunnel); `Settings(llm_provider=...)` accepts field names without letting bare env names in; `ToolCall.arguments` deep-frozen (serialised back to plain JSON); `AgentResult` output must be a frozen model (`FrozenModel`) and is deep-copied; duplicate tool-call ids rejected; 3.2 prompt uses `stop_reason="error"`. 72 tests. |
| 2026-12-09 | 1.2 | llm/client.py, fake.py, anthropic_client.py, openai_compat.py, factory.py, pricing.py, config.py (nvidia preset), ci.yml (mypy), tests/llm | `LLMClient` Protocol (+ `LLMError`, `wire_name`: APIs allow no dots in tool names, so `fs.read` is sent as `fs__read` and mapped back); `FakeLLMClient` for all agent tests; Anthropic client (streaming, thinking-block replay, server-side fallbacks, refusals as normal results); one OpenAI-compatible client for OpenAI / Hugging Face / Nebius / NVIDIA / any Chat Completions server; `create_client(settings)` loads only the SDK in use; `pricing.py` price table (Anthropic page, 2026-12-09) + `CostLedger`, unpriced models flagged not guessed. New `nvidia` provider (`https://integrate.api.nvidia.com/v1`). 177 tests; ruff and `mypy --strict` on core + config + llm green. Live: one NVIDIA call OK (nemotron-3-nano-omni, plain text, 25 in / 30 out tokens). Not live-tested: tool calls on NVIDIA; Anthropic (account has no credits: 401 fixed by a valid key, then 400 credit balance). No price for NVIDIA models yet. 1.3 next: tool registry. |
| 2026-12-14 | 1.3–1.5 | core/tools.py, sandbox/base.py, sandbox/local_unsafe.py, tools/fs.py, tools/search.py, core/trace.py, core/agent.py, cli.py, scripts/check_secrets.py, .githooks, ci.yml | `@tool` + `ToolRegistry` (failures are error results); a read-only `Sandbox` protocol with a temporary `LocalUnsafe` provider (path confinement, secret files refused); `fs.read`, `fs.list`, `search.grep`; agent loop with turn/$/token budgets and `submit_result` for typed output; redacted JSONL trace; `drydock ask`. Secret scan in a pre-push hook and CI (tree + PR history). CI type-checks all of `src/drydock`. **Phase 1 done**: live NVIDIA run answered "where is ToolRegistry" with file:line citations using tools (3 model calls, 2067 in / 608 out tokens; no price for the model). |
| 2026-12-14 | 2.1, 2.4 (part) | sandbox/policy.py, sandbox/docker_provider.py, tools/shell.py, docker/sandbox.Dockerfile | Deny-by-default policy and a locked-down Docker provider; `shell.run`, `tests.run`. **Not verified on real Docker** (daemon off): conformance tests skip, image never built. Not done: 2.2 OpenShell, 2.3 MXC, `tools/git.py`, so Phase 2 is **not** done. |
| 2026-12-14 | 3.1–3.4 | core/subagent.py, core/blackboard.py, core/fanout.py, agents/*, pipelines/fix_issue.py, cli.py (`fix`) | Fresh-context spawn, bounded fan-out with cancellation, saved run state; triage, 4 explorers, localizer, reproducer; `drydock fix` up to REPRODUCED. The repro is proven on a copy taken before the reproducer ran. Tested with a fake model and sandbox only. Not done: resume of a half-finished run, `tools/tests.py` is inside shell.py, 3.5 web research. Phase 3's "done when" is **not** met yet. |
| 2026-12-14 | review fixes | sandbox, pipelines, llm | Two independent reviews and the PR bots. The repro proof now runs only the text given to `tests.write`, on an untouched copy, imports pytest before the repo is importable, counts only a failed test body, and a fresh `repro-judge` agent can reject a failure unrelated to the issue (not in the original plan). Containers no longer leak; the run folder is not copied into the sandbox. Test code still runs in the same process as the proof, so a person should read the test. |
| 2026-12-14 | 4.1, 4.2 | agents/fixer.py, pipelines/verify.py, pipelines/fix_issue.py | Three fixers with different hints, each in its own snapshot; only `fs.write` changes count and tests/test config are off limits. The verifier is code only (repro passes, passing tests still pass, size budget, smallest wins; no LLM tie-break yet). Fake-model and fake-sandbox tests only. 4.3 (seeded-bug eval) not started, so Phase 4 is **not** done. |
| 2026-12-14 | 4.3 | eval/seeded_bugs.py, eval/run.py, cli.py (`eval`) | Ten planted bugs with hidden checks (each proven real by tests), a runner and `drydock eval`. End-to-end test with real pytest and `git apply`, scripted model, unisolated test-only sandbox. **No resolve-rate number yet**: needs Docker and a model run. |
| 2026-12-14 | 2.1 check | (no code change) | First run on real Docker (29.2.1, Linux containers): `drydock-sandbox` built, all 7 conformance tests pass. A probe showed no processes or zombies left after background commands, a read beside a running command works, and the timeout and script execution work. Replaces the Docker "not verified" note above. `fix` and `eval` have still not run with a real model. |
| 2026-12-15 | gap analysis, 7.1, 7.2, 6.1, 6.2 (part) | docs/GAP_ANALYSIS.md, core/untrusted.py, core/diff.py, agents/reviewer.py, review_checker.py, labeller.py, pipelines/review_pr.py, publish.py, triage_issue.py, fix_ci.py, integrations/, cli.py | Compared with Claude Code, CodeRabbit and Copilot triage. Added: hardened prompt text and a whole-run budget; `review` with a checker per finding; GitHub reads, draft PRs and comment-only reviews; `triage`; `fix-ci`. **Tested with a scripted model and a fake GitHub only.** Not done: 6.3/6.4 MCP, 7.3 labelled review set, 8.1 webhooks, 8.3 Approvals, 8.4 `ship`, `tools/github.py` and the PR Author agent (code writes the PR text). |
| 2026-12-15 | verifier controls | pipelines/forgery.py, pipelines/verify.py | Answer to the open review thread on #8. A patch can't be stopped from lying in the process that reports the tests, so lies are made to show: each run adds a canary test that must fail, passes only if copies of the reproduction under random names also pass, and a patch is refused up front if it adds frame walking, the real stdout, pytest internals or `os._exit`. A faker that reads every test name from pytest's own session can still lie, so a person should still read the diff. |
| 2026-12-21 | 3.4 resume, 3.5, evaluation | pipelines/verify.py, core/subagent.py, eval/review_cases.py, eval/review_run.py, integrations/tavily_client.py, agents/docs_researcher.py, tools/research.py, pipelines/fix_issue.py, core/agent.py, tools/search.py | First live `triage` (three local issues, injection ignored) and `fix-ci` (VERIFIED). PRs #18-#23: final newline kept, run token cap, `eval-review` (live: 6/6 caught, 1 false alarm, 8/10 incomplete before #23), `fix --web`, `fix --resume`, agents told when their last turn comes. Not built: CI/comment watching, `ship`, MCP, approvals, OpenShell/MXC, learnings, more linters. |
| 2026-12-22 | audit fixes (#25-#27) | core/subagent.py, core/blackboard.py, pipelines/*, sandbox/base.py, sandbox/local_unsafe.py, eval/run.py, README.md | Two audits (security, correctness). A run stopped by its limit while fixing can be resumed; each agent gets at most half the remaining tokens (with a floor); review keeps secret findings for unread files; over-long CI commands are not judged; file names with control characters are refused; issue and report text is redacted; each `eval` case has its own limits and a hard time limit. 635 tests; ruff, `mypy --strict`, secrets check pass. Live on `main` before these fixes: `eval` 10/10 VERIFIED, `eval-review` 6/6 caught, 3 false alarms, 8/10 incomplete. Open: incomplete reviews; `fix --web` and `--resume` not run live end to end. |
| 2026-12-22 | 5.1, 7.3, review fixes (#29-#33 and the forced submit) | core/hooks.py, core/agent.py, llm/*, eval/review_cases.py | Hooks around every tool call with a command blocker and redactor; review set of 26 labelled diffs; 300s test timeout; the last reply is forced to `submit_result` on OpenAI-compatible servers. Live review eval on the original 10 cases: 6/6 caught, 3 false alarms, incomplete 8 before and 3 after #30; the forced submit then completed both max-turns cases rerun, with no false alarm in that rerun. Open: false alarms; one reply hit the output limit; the 26-case set has no live numbers; 5.2 and 5.3 not started. |
| 2026-12-22 | 8.1, 8.2 | integrations/webhook_server.py, agents/steward.py, pipelines/steward_pr.py, cli_steward.py, integrations/github_api.py, docs/GITHUB_APP.md | `drydock steward` and `steward-serve`: signed webhooks, `@drydock stop`, dry run unless `--push`, fast-forward only to same-repo PR branches, 3 attempts per PR and one per commit. FastAPI is the `steward` extra. Tested with a fake GitHub and a scripted model only: not run against real GitHub or Docker, so Phase 8's "done when" is not met. A later review fixed: stop commands missed (long comment lists, `_` logins, code fences), one commit's check matrix filling the queue, and API keys reaching the server log. |
| 2026-12-22 | 9.2 | eval/report.py, eval/run.py, eval/review_run.py, cli.py (`--report`) | `eval` and `eval-review` take `--report PATH.html` (plus .json and .csv beside it): rates, cost, tokens, time per task, failure funnel; unpriced is never shown as free. `python -m drydock.eval.report a.json b.json -o c.html` compares two saved runs. Fake-model tests only. There is no flag yet to vary fan-out or turn web research on in `eval`, so **no ablation numbers**; 9.1 not started. |
| 2026-12-22 | 6.3, 6.4 | integrations/mcp_client.py, integrations/mcp_server.py, cli.py (`mcp-serve`) | MCP server tools wrapped as registry tools (fenced, redacted, hooked, time-limited; explicit config only, never from the target repo; not yet used by any agent). `drydock mcp-serve` offers `fix_issue` over stdio: Docker sandbox only, roots-limited, no GitHub, one run at a time under the run limits. In-process fakes and a stdio tool listing only; not tried from a real MCP host or with a live model. |
| 2026-12-22 | 8.3 | agents/approvals.py, pipelines/approvals.py, integrations/github_api.py, cli.py (`approvals`) | Observe mode only: policy from the base commit, fail closed, rules before an opt-in model that can only tighten, always-neutral check run (needs a GitHub App token). Fake GitHub and scripted model only; no workflow or webhook wiring yet. |
| 2026-12-22 | 5.2 | core/skills.py, skills/*.md, core/agent.py, core/tools.py, core/subagent.py, agents/reproducer.py, agents/fixer.py, tests/core/test_skills.py | Skills: name + description in the system prompt, body through `skills.load` (traced as `skill_loaded`), only from Drydock's own folder. Reproducer and fixers use 3 starter skills. FakeLLMClient tests only; not tried with a live model. |
| 2026-12-22 | 5.3 | core/plugins.py, plugins/drydock-plugin-js, agents/fixer.py, pipelines/fixers.py, pipelines/fix_issue.py, cli.py (`fix --plugin`), tests/core/test_plugins.py | Declarative plugins (TOML + skill Markdown), add-only, refused inside the target repo. The seeded JS bug is fixed end to end with a scripted model, real pytest and node on the host (test-only sandbox). **Not verified:** the JS sandbox image (never built; the default image has no node), Jest itself, and a live model. The gate is still pytest only: existing Jest tests are checked only if the reproduction file runs them. |
| 2026-12-23 | 8.4 | cli_ship.py, pipelines/ship.py, integrations/local_git.py, integrations/github_api.py | `drydock ship`: dry run unless `--push`; scans every commit being sent for keys and credential files, never forces, never pushes a default or protected branch, opens a draft PR, reviews it (`--post` comments), then prints the steward commands. Tested with a local bare repo and a fake GitHub only: not run against real GitHub, Docker or a model. |
| 2026-12-23 | 2.4 (git), 9.3 (part) | tools/git.py, tests/tools/test_git.py, README.md | Read-only `git.status/diff/log/show`, sandbox only, no free-form options, secret files left out. Not given to any agent: the Docker sandbox does not copy `.git`. Tested with real git on a temporary repo, not inside Docker. README brought up to date; demo video and blog not done. |
| 2026-12-23 | 8.4 (live) | README.md, docs/ROADMAP.md | First real-GitHub run: `ship --push --post` opened and reviewed PR 44 on Idk507/drydock. The second review was incomplete (maintainability reviewer hit the 16000-token output limit). A `steward` dry run on that green PR returned NOT_FIXED: the sandbox image lacks the repo's dependencies, so test files fail there and fixers are started on an environment problem. Open. |
| 2026-12-23 | 2.4, 8.4 | sandbox/image.py, cli.py (`sandbox-image`), pipelines/fix_ci.py, pipelines/proof.py | Fixes the steward failure above: `fix-ci`/`steward` stop with `MISSING_DEPENDENCIES` before any model call; `sandbox-image` builds hashed wheels from `uv.lock`. On this repo in the built image: 1003 tests passed, 0 failed. |
| 2026-12-23 | security | scripts/check_secrets.py, scripts/install_global_hook.py, tests | The secret check now also blocks literal passwords, secrets in env/YAML files, passwords in URLs and Google, Groq, AWS, LangSmith and Slack keys. Deliberate fakes carry `secret-scan: allow`. `python scripts/install_global_hook.py` runs it before every push from any repository (not those with a local `core.hooksPath`). |
| 2026-12-23 | security | scripts/check_secrets.py, scripts/install_global_hook.py | Pre-push check also blocks hardcoded passwords; a global hook covers every repo without its own hooks path (PRs 47, 49). |
| 2026-12-23 | 3.5, 4.2, 5, 6.4 (live) | tools and fix pipeline | `fix --web`, `--resume`, skill loading, the JavaScript plugin (third try) and `mcp-serve` each passed a live run (PR 50). |
| 2026-12-23 | 7.3 (live) | core/agent.py | 26 review cases: 19/20 caught, 1 false alarm, 1 incomplete; one run (PR 52). |
| 2026-12-23 | 8 (live) | pipelines/tidy.py | `steward --push` and `fix --open-pr` produced correct fixes on real GitHub, but CI failed on ruff; fixers now tidy with ruff (PR 53). Not rerun live. |
| 2026-12-23 | 9.2 (ablation switches) | eval/run.py, eval/report.py, cli.py (`eval`) | `eval --fixers 1..3` and `eval --web`; the report header records the variant, so two saved runs can be compared. Fake-model tests only: **no ablation numbers yet**. |
| 2026-12-23 | 9.1 | eval/swebench_lite.py | Runner for a fixed 50-instance subset of a user-supplied SWE-bench-Lite JSONL, clones and images; HTML/CSV/JSON report; `--gold` checks an image without a model. django, sympy and pytest are left out. Tested with a toy repo and fakes only: **no Docker run, no dataset run, no numbers**. |
| 2026-12-24 | 9.2 (live ablation) | runs/ablation (not tracked) | One run each on the ten planted bugs, NVIDIA model: 1 fixer 10/10, 1681 s, 878k tokens; 3 fixers 9/10, 1850 s, 1183k. The miss was in triage, before fan-out (searches found no code; passed when rerun alone, cause unknown). The bugs are too easy to show a fan-out benefit. |
| 2026-12-24 | 9.3 (part) | docs/DEMO.md, docs/BLOG.md | Demo script and blog draft. The script has not been rehearsed; no video. |
| 2026-12-24 | 8 (self-CI) | pipelines/verify.py, tests/test_install_global_hook.py | `fix-ci` on this repo could not pass: hook tests can't run on the sandbox's `noexec` `/tmp` (now skipped there), and a patch that broke imports was reported as forged. In the sandbox image: 1097 passed, 0 failed. Still open: the model rewrites whole files and drops code; `steward` not rerun live (needs `GITHUB_TOKEN`). |
| 2026-12-24 | 3.4, 3.5 | tools/deps.py, tools/research.py, pipelines/fix_issue.py, agents/docs_researcher.py, agents/reproducer.py | The Reproducer gets `research()` under `fix --web`, and the Docs Researcher gets `deps.version` (offline, read from the unchanged copy of the repo). Fake model and fake web only: no live run yet. `DocsBrief` has no `versions_checked` field. |
| 2026-12-24 | 8 (live fix-ci) | none | Deliberate bug on this repo, NVIDIA Nemotron nano: the baseline now runs, only the 3 real failures are reported, and all 3 fixers edited just the one function with `fs.edit`. All 3 patches were logically wrong and were rejected (`NO_VALID_FIX`). An earlier run ended `CANNOT_JUDGE`, probably a timeout under load: the suite takes 396 s in the sandbox against a 600 s limit. |
| 2026-12-25 | 2.2 | sandbox/openshell_provider.py, sandbox/docker_provider.py (override hooks) | Verified on real `openshell` 0.1.7 (Windows, WSL2, Docker driver): 15 OpenShell cases pass (the 7 shared ones and 8 of its own) and the 7 Docker ones passed. Security review of PR 66 fixed (cleanup after a CLI-like error, leftover processes, atomic writes, cancelled create); the create cases are tested with fakes only. Gaps: no hard disk cap (needs `accept_disk_gap=True`), half of `memory_mb` is RAM, the process limit counts uid 1000 across the host, no network allowlist. **Not verified:** direct use on Linux, a dependency image, any agent pipeline (no command selects this backend), a gateway with a global policy. MXC (2.3) deferred by the user. |
| 2026-12-25 | 8.2 | pipelines/steward_pr.py | Live `steward --push` runs that got a GitHub 403 on the push used up the 3 attempts. A refused push now gives the attempt and the commit back, at most 2 times per PR, so a PR costs at most 5 paid push runs. |
| 2026-12-25 | 3.5 | agents/docs_researcher.py, tools/research.py, tools/deps.py | `DocsBrief.versions_checked` added, filled by code from `deps.version`. Fake model only. `REVIEWED` and `PR_OPENED` are still unreached: they need a decision on what reviews a fix before its PR. |
| 2026-12-25 | 6.2 | pipelines/review_fix.py, cli.py (`fix --open-pr`) | The patch and its test are reviewed before the draft PR (`VERIFIED` -> `REVIEWED` -> `PR_OPENED`); an important finding or an incomplete review opens none, and the review cost counts in the run. No `agents/pr_author.py`: the PR text is still a template. Fake model and fake GitHub only: no live run. |
