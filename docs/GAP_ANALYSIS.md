# Gap analysis: Drydock against Claude Code, CodeRabbit and Copilot triage

> **Snapshot from 2026-12-15, not kept up to date.** The "Drydock" column and "Where Drydock stood"
> describe that day. Much of it has been built since: see the status table in the
> [README](../README.md) and the progress log in [ROADMAP](ROADMAP.md).

Written 2026-12-15 from public product documentation. It records what those products do that
Drydock does not, and the order in which Drydock should close the gaps. Claims about other
products are from their docs and posts, not from using them.

## Where Drydock stood

A local issue file in, a reproduced bug and a verified diff out. No review, no GitHub, no
triage beyond one internal classification, no CI auto-fix.

One thing Drydock does that none of the pages read describes: it refuses to fix anything until a
test fails on the unchanged code. Keep that.

## Gaps

| Capability | Claude Code | CodeRabbit | Copilot | Drydock | Plan |
|---|---|---|---|---|---|
| Untrusted input hardening | writers only, base-branch rules | sandboxed | hidden-content stripping, read-only agent, safe outputs | a prompt line | **1** |
| Whole-run budget | spend cap | plan limits | limits | per agent only | **1** |
| Review with each finding verified | yes | yes | yes | none | **2** |
| Severity, noise cap, repo review rules | yes | yes | instruction files | none | **2** |
| Incremental re-review | yes | yes | partial | none | **2** |
| Secret scan and protected files on diffs | security review | SAST tools | CodeQL, secret scan | none | **2** |
| Read issues, post reviews, open draft PRs | yes | yes | yes | none | **3** |
| Labels, priority, duplicates, with confidence | via Actions | yes | yes | type and severity, unused | **4** |
| CI watching, auto-fix, `ship` | yes | yes | iterates on comments | none | 5 |
| Linters and SAST as reviewer hints | partial | 40+ tools | CodeQL, linters | none | 6 |
| Code graph, co-change history | agent search | yes | semantic search | text search | later |
| Learnings across runs, human approved | REVIEW.md | yes | yes | none | later |
| Run resume | sessions | n/a | sessions | state saved, not resumed | later |

## Rules taken from the research

- **Agents never write to GitHub.** They return typed results; code applies an allow-listed set
  of operations. The token stays in the host process.
- **A PR must not rewrite its own reviewer.** Review rules come from the base branch.
- **Nothing is posted unverified.** A second agent with a fresh context tries to disprove each
  finding first.
- **Low confidence suggests, high confidence applies**, and applying is opt-in.
- **No merge, no approve.** Neither operation exists in the client.

## Not verifiable offline

Review precision and triage accuracy need a real model and a labelled set (roadmap 7.3, 9.1).
GitHub writes are tested against a fake transport; running them against a real repository is the
owner's call.

## Sources

- Claude Code: `code.claude.com/docs/en/` (`ship-command`, `code-review`, `code-review-pull-requests`,
  `code-review-customize`, `github-actions`)
- CodeRabbit: `docs.coderabbit.ai` (`pr-reviews/`, `finishing-touches/`, `issues/`),
  `coderabbit.ai/blog`
- GitHub: `docs.github.com/en/copilot/concepts/agents/`, `github.github.com/gh-aw/`,
  `github.blog` changelog
