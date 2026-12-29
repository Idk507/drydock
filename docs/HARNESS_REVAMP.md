# Harness revamp: findings and design

Written 2026-12-30. Web figures were read through a summarising fetch tool: check the source before
quoting one.

## Why

On 11 SWE-bench Lite cases with GLM-5.4, Drydock resolved 2. Of the 9 failures, a log review put 3
on our harness, 1 on the model and 5 on issues that do not say enough (one run per case, so these are
judgements). Faults found:

| Fault | Effect seen |
|---|---|
| Cached tokens counted in full against budgets (about 72 to 77% of all tokens) | 13 agent runs cut off while their prompts were only 19k to 27k tokens |
| Compaction exists but starts at 240,000 characters | It never ran: the budget always tripped first |
| File cache dropped after any command, never set in snapshots | 15 search timeouts |
| Agent commands cannot import `src/` layouts, the verifier can | wasted turns |
| Fixer never learns why a patch was rejected | no second chance |
| Little passed between stages; no plan or notes inside a run | each agent starts cold |
| Tool output keeps only the head | test failures, at the tail, are lost |

## What others do

| Harness | Points that matter |
|---|---|
| [Codex](https://github.com/openai/codex) | loops until the model stops calling tools; compacts at 90% of the window into a handoff summary; plan tool; commands keep running in the background and are polled; shell-first |
| Claude Code ([loop](https://code.claude.com/docs/en/agent-sdk/agent-loop), [context](https://code.claude.com/docs/en/context-window)) | no turn or cost limit by default; clears old tool results, then summarises; reloads memory and plan after compaction; long output saved to a file |
| [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) | bash, files, search, todo, subagents; compacts at 90%; head-and-tail truncation; repeat-call reminders |
| [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) | bash only, 250 steps, $3: simple and competitive |
| [OpenHands](https://docs.openhands.dev/sdk/arch/condenser) | summarises the middle of history; stuck detector |
| [Aider](https://aider.chat/docs/usage/lint-test.html) | feeds test failures back, up to 3 times |
| [Ralph loop](https://ghuntley.com/ralph/) | fresh context each pass, state kept in plan files; its author suggests it for new projects, not existing code |

### Over-harnessing

Microsoft's [FreeHand](https://arxiv.org/html/2612.02442) (one shell tool, short prompt, model-set
timeouts, visible budget meter) beat vendor harnesses with frontier models at lower cost. **In the
same study some weaker models did worse with it**, the authors evaluate their own system, and it
does not include SWE-bench. [HarnessTax](https://arxiv.org/html/2612.05657) found harnesses changed
cost far more than success, and that compacting *early* hurt.

So: remove limits that only get in the way, and **measure** the leaner design against the current one
before making it the default.

## Principles

1. **Constrain outcomes, not method.** The gates that judge a result stay. How the model gets there
   opens up.
2. **Budgets are safety nets, not schedules.** Generous, cache-weighted, shown to the model, and
   ending in a wrap-up, never a silent cut.
3. **Nothing is lost to the context window.** Truncate with the full text retrievable, clear old
   results, then summarise, with notes pinned outside the summary.
4. **A failure is information.** Feed it back, then start fresh with notes.

Unchanged: sandbox isolation, secret exclusion, untrusted-content fencing, the reproduction test
failing on the base commit, the forgery checks, the "passing tests still pass" rule, draft-only PRs.
The "still pass" rule rejects 2 cases whose official fix rewrites tests; relaxing it is the user's
decision and is not part of this work.

## Stages

| # | Change | Done when |
|---|---|---|
| 1 | Cache-weighted budgets with a warning; higher limits; fast search after commands; same import path as the verifier; head-and-tail output; tolerate common argument slips | tests pass, CI green |
| 2 | Context: a notes/plan tool pinned across compaction; summarising compaction at about 80% of the model's real window; full long output saved where it can be read back | a long scripted run keeps its plan and issue after compaction |
| 3 | Shell: the model sets command timeouts up to a high ceiling; long commands can run in the background and be polled | a command longer than the old limit finishes |
| 4 | Loop: rejection reason fed back to the fixer, then a fresh attempt with notes; the fixer also gets the test's explanation and failure output | a rejected scripted patch is corrected |
| 5 | A "solo" mode: one persistent agent with shell and edit does explore, reproduce and fix; the same gates judge it | both modes run on the same cases |
| 6 | Rerun the failed cases, compare modes, pick the default | numbers recorded |

## Measuring

Same cases, same models, one fixer unless stated: resolved, stage reached, tokens (raw and weighted),
time, limit hits, search timeouts, compactions. Eleven cases can show failures being removed; they
cannot establish a few points of difference.
