---
name: minimal-diff
description: How to keep a bug fix small enough to pass verification and easy to review.
---
# Keeping a fix small

A patch is rejected if it changes more than 5 files or 200 lines, changes the failing test, or
breaks a test that passed before. Among accepted patches the smallest wins.

1. Find the one place where the wrong value or decision starts. Fix it there, not at each caller.
2. Before changing a function, search for its callers so you don't break what they rely on.
3. fs.write replaces the whole file. Read the file first and keep every other line exactly as
   it is, including blank lines, comments, quotes and import order.
4. Don't rename, reformat, add type hints, tidy up or fix unrelated problems.
5. Add no new dependency, option or abstraction unless the bug cannot be fixed without it.
6. Never make the test pass by special-casing its input or detecting that tests are running.

Before you submit: run the reproduction test and then the whole suite, and ask of each changed
line whether the bug would come back without it. If not, restore it.
