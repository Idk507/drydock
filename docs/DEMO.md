# Demo script (about 3 minutes)

Needs Docker running, the `drydock-sandbox` image and a model set up in `.env`.
Model calls are live, so run each command once beforehand. A single `fix` takes 2 to 4 minutes:
record it, then cut the wait.

## 0. Set up a toy bug (off camera)

```powershell
New-Item -ItemType Directory -Force $env:TEMP\demo\tests
```

```powershell
Set-Content $env:TEMP\demo\stats.py "def median(values):`n    s = sorted(values)`n    return s[len(s) // 2]"
```

```powershell
Set-Content $env:TEMP\demo\tests\test_stats.py "from stats import median`n`ndef test_odd():`n    assert median([3, 1, 2]) == 2"
```

```powershell
Set-Content $env:TEMP\demo\issue.md "median([1, 2, 3, 4]) gives 3. For an even count it should average the middle two: 2.5."
```

## 1. The problem (20 s)

Show `stats.py` and `issue.md`. The existing test passes, so the bug is invisible to it.

## 2. Fix it (90 s)

```powershell
uv run drydock fix --repo $env:TEMP\demo --issue-file $env:TEMP\demo\issue.md
```

Point out, in order: the reproduction test **fails** on the original code; three fixers work in
separate sandbox copies; a patch is accepted only if the reproduction and the old tests pass; your
folder is unchanged and the fix is a diff.

## 3. Review a change (40 s)

```powershell
uv run drydock review --repo . --github Idk507/drydock --pr 44
```

Each finding has to survive a second agent that tries to disprove it.

## 4. The evidence (30 s)

Open an `eval --report` page. Say what it is: ten planted bugs, single runs, not a benchmark.
