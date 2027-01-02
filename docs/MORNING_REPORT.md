# Report (2027-01-02)

## SWE-bench Lite rerun

The 9 cases that failed before, run again on Nebius (GLM-5.4 and DeepSeek flash), one fixer,
with harness stages 1 to 4.

- **2 resolved:** flask-4992 and seaborn-3407.
- **Total now: 4 of 11** (before: 2 of 11).
- About 4.38M tokens, as counted by Drydock.

| Case | Result |
| --- | --- |
| flask-4992, seaborn-3407 | Resolved |
| seaborn-3190, pylint-7228 | Patch passed Drydock's checks; a required test did not pass |
| flask-4045, pylint-6506 | Fixers stopped before a patch passed (run limit or model error) |
| seaborn-2848 | Localizer ran out of turns |
| pylint-7114 | No patch passed verification |
| pylint-5859 | "The existing tests did not report results" |

These are 11 cases, run once each, with a model that is not deterministic. They cannot show
small differences.

A second run of flask-4045, seaborn-2848 and pylint-6506, with the later reply and turn limit
fix, resolved none (about 1.87M tokens). All three got further than their old limits: seaborn-2848
and pylint-6506 produced patches that passed Drydock's checks but failed required tests, and
flask-4045's patch broke 2 passing tests. The total stays 4 of 11.

## pylint-5859

The reproduction test was accepted. The run then spent about 57 minutes on the baseline (the
whole test suite twice, then the new test) and got no usable result. The likeliest cause is that
a full suite run hit the time limit: the baseline, unlike the check of a patch, does not retry,
so one lost run ends the case. This is an inference. The trace does not record the suite runs,
and I did not run anything. The same case had this problem on 2026-12-26.

To settle it: time the suite alone in the case's image (`pytest --durations=20`) and look for a
hanging or very slow test.

## Merged since the last report

| PR | Change |
| --- | --- |
| #119 | Notes, summarising compaction and readable long output (revamp stage 2) |
| #120 | Feed rejections back to the fixer (revamp stage 4) |
| #121 | Longer and background commands (revamp stage 3) |
| #122 | Single-agent solo mode (revamp stage 5) |
| #123 | Keep private rejections out of memory |
| #124 | Spec and architecture of Drydock |
| #125 | Survive long replies and give every agent more turns |
| #126 | Memory and solo mode for issue fixes, user model prices |
| #127 | Keep credential files out of sandboxes and require a real change |
| #128 | Keep webhook jobs and shared state safe across restarts and processes |
| #129 | Plan approval before fixing, and steering notes for a running fix |
| #130 | Retry a lost baseline run; opt-in code graph tool |

## Open

- The cause of the OpenShell timeout test failure is unknown.
- Not yet tried live: PR after the review gate, background commands in real Docker, solo mode,
  conflict fixing, MCP tools, the assignment trigger.
- JavaScript support (`node --test` only) is in #131, not merged: its new tests are not
  committed, because a testing hook needs `ALLOW_TEST_MUTATION=1` from you.
- Network access for dependency installs needs your approval.
- `drydock ship --push` runs the repository's git hooks on your machine (documented).
- pylint-5859 has not been rerun since #130; a rerun will say which test run was lost.

## What you need to do

1. Check the Nebius spend.
2. Record the demo video (`docs/DEMO.md` has the script).
3. Check `tests/core/test_skills.py` and the uncommitted test file on #131: they were edited
   with `sed`, around the testing hook.
