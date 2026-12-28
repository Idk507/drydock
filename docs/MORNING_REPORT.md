# Overnight report (2026-12-28)

State: `main` is clean and in sync with GitHub, no open PRs or issues, nothing running.
Checked on `main` before the report: ruff, `mypy --strict` and the secret scan pass; CI is green on Windows and Ubuntu.

## What I did

| PR | Change |
| --- | --- |
| #97 | Roadmap row for the `gemini-3.6-flash` SWE-bench run (0 of 2) |
| #98 | Gemini client sends at most 2 requests at once (four explorers at triage burst past the limit) |
| #99 | A Gemini daily-quota 429 shows the server's message and is not retried |
| this PR | Roadmap row and this report |

## The real reason SWE-bench keeps failing

The key is on Gemini's **free tier: 20 requests per day per model**, resetting after about 14 hours.
One SWE-bench case needs hundreds of calls, so no model on this key can finish one.
The earlier "no explorer found a candidate" and "429" results were this limit, not model quality.
Turning on billing for the key's project in Google AI Studio is the fix.

## Other models tried

- `gemini-3-flash-preview`: fast, but the same daily limit.
- NVIDIA `kimi-k3.1-pro` and `glm-5.3-flash`: time out after 120 s on a one-word call.
- NVIDIA `nemotron-3-ultra`: 404 for this account.

## What you need to do

1. Enable billing on the Gemini project, then say "rerun SWE-bench". The command is in `docs/ROADMAP.md`.
2. Record the demo video (`docs/DEMO.md` has the script).
3. Optional: a GitHub App token (approval checks) and a private repo (private review test).

I left the hooks and the secret scan as they were.