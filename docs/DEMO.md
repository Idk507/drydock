# Demo script (about 3 minutes, waits cut)

Needs Docker running, the `drydock-sandbox` image and a model set up in `.env`. Run every command
from the Drydock folder. Model calls are live, so run each command once beforehand: a single `fix`
takes about 4 minutes and the `review` about 2. Record them, then cut the wait.

## 0. Set up (off camera)

A toy bug:

```powershell
New-Item -ItemType Directory -Force $env:TEMP\demo\tests
```

```powershell
Set-Content $env:TEMP\demo\stats.py "def median(values):", "    s = sorted(values)", "    return s[len(s) // 2]"
```

```powershell
Set-Content $env:TEMP\demo\tests\test_stats.py "from stats import median", "", "def test_odd():", "    assert median([3, 1, 2]) == 2"
```

```powershell
Set-Content $env:TEMP\demo\issue.md "median([1, 2, 3, 4]) gives 3. For an even count it should average the middle two: 2.5."
```

A change for the review, with a slip in it (`//` where `/` belongs):

```powershell
New-Item -ItemType Directory -Force $env:TEMP\demo-review
Set-Content $env:TEMP\demo-review\stats.py "def median(values):", "    s = sorted(values)", "    return s[len(s) // 2]"
git -C $env:TEMP\demo-review init -q
git -C $env:TEMP\demo-review add stats.py
git -C $env:TEMP\demo-review commit -qm base
Add-Content $env:TEMP\demo-review\stats.py "", "", "def mean(values):", "    return sum(values) // len(values)"
git -C $env:TEMP\demo-review diff --output=$env:TEMP\demo-review\change.diff
```

The page for step 4. This runs all ten cases and takes about 30 minutes, so do it well ahead:

```powershell
uv run drydock eval --report runs\demo-eval\eval.html
```

## 1. The problem (20 s)

```powershell
Get-Content $env:TEMP\demo\stats.py, $env:TEMP\demo\issue.md
```

The existing test passes, so the bug is invisible to it.

## 2. Fix it (90 s)

```powershell
uv run drydock fix --repo $env:TEMP\demo --issue-file $env:TEMP\demo\issue.md
```

Point out, in order: the reproduction test **fails** on the original code; three fixers work in
separate sandbox copies; a patch is accepted only if the reproduction and the old tests pass; your
folder is unchanged and the fix is a diff.

## 3. Review a change (40 s)

```powershell
Get-Content $env:TEMP\demo-review\change.diff
uv run drydock review --repo $env:TEMP\demo-review --diff-file $env:TEMP\demo-review\change.diff --depth quick
```

Each finding has to survive a second agent that tries to disprove it. The command exits 1 when it
finds something important, as it should here.

To review a real pull request instead, pass its URL (or `--github owner/name --pr N`); its head is
fetched into a temporary folder. A private repository needs `GITHUB_TOKEN`; without one GitHub
answers 404.

## 4. The evidence (30 s)

```powershell
Start-Process runs\demo-eval\eval.html
```

Say what it is: ten planted bugs, single runs, not a benchmark.
