# Draft: Drydock, a bug fixer that has to prove it

Drydock takes a bug report and a repository and returns a diff. The interesting part is what it
has to show before you see that diff.

## Reproduce first

An agent writes a test for the reported behaviour, and that test must **fail** on the untouched
code. If it can't, the run stops and says what is missing. No fixer starts.

## Fix in copies, verify in code

Three fixers with different hints each get their own sandbox copy. The verifier is ordinary code,
not a model: the reproduction passes, previously passing tests still pass, the diff is small, and
tests and test configuration are untouched. A patch runs inside the process that reports on it and
could lie, so canary tests make that kind of lie show. They don't make it impossible: read the diff.

## Nothing runs on your machine

Code from the target repository runs only in a container with no network by default. A policy rule
that can't be enforced stops the run.

## Does fan-out help?

On ten planted bugs, one run each, with one NVIDIA-hosted model:

| | 1 fixer | 3 fixers |
|---|---|---|
| Resolved | 10/10 | 9/10 |
| Time, all cases | 1681 s | 1850 s |
| Tokens | 878k | 1183k |

The one miss with three fixers happened during triage, before any fixer started (the agent's
searches found no code). It passed when rerun alone and the cause is unknown, so it says nothing
about fan-out. What the table does show is that these bugs are too easy to tell the two apart: one
fixer already solves them all, and three cost about a third more tokens. Harder cases are needed.

## What isn't proven

No SWE-bench-Lite numbers. The OpenShell sandbox is opt-in, has no hard disk cap, and no agent
run has used it yet. MXC was dropped in its favour. Several GitHub paths have only been run against fakes. The status table in the README keeps track.
