# Workshop 1. The test that fails on someone else's machine

**Start after Chapter 4, before M1.** You need the terminal and Git from §0.4, the computation graph in §4.3, broadcasting in §4.6 and the gradient check in §4.9. If you cannot compute the gradient of $h + h^2$ with $h = x^2$ by hand (§4.3), do that on paper first.

**Allow 12 hours** across two weeks: 9 hours for steps 1 to 5, 3 hours for the handoff and the delayed attempt in step 6. The time for each step includes failed attempts and notes. Waiting for a peer is not included. These numbers are estimates until learners record real times: log your time and the hints you opened in PROGRESS.md.

A teammate's change broke a test. A second report says the mean of an array has a wrong gradient. A third person proposes a new operation with a test that passes. And when your classmate installs the package, it does not import. You will find each cause, prove it with a test, repair it and hand the package to someone who was not there.

You need network access the first time you install packages. Work under §0.3: write the tests, fixes and review yourself. Keep a file `AI_USE.md` in the root of the workshop repository and commit it. List any help from AI or people there, or write "None". At M1 you repeat this process with your own engine written from an empty file. Keep the two repositories separate.

Run `init_workshop.py`, but do not read it, `probe.py` or `mutants.py` before you finish. They contain the puzzle and the answers.

**Commands.** The blocks below are for PowerShell on Windows. In bash (Linux, macOS, Git Bash) only these lines change:

| PowerShell | bash |
|---|---|
| `$book = (Get-Location).Path` | `book=$(pwd)` |
| `$homeDir = Split-Path $book` | `homeDir=$(dirname "$book")` |
| `$repo = Join-Path $homeDir "labdiff-work"` | `repo="$homeDir/labdiff-work"` (same for the other paths) |
| `$py = Join-Path $envDir "Scripts/python.exe"` | `py="$envDir/bin/python"` (Git Bash: `Scripts/python.exe`) |
| `& $py -m pytest` | `"$py" -m pytest` |
| `Set-Location $repo` | `cd "$repo"` |
| `Select-String -Path F -Pattern P` | `grep -n "P" F` |
| `Get-Content F` | `cat F` |
| `New-Item -ItemType Directory src` | `mkdir src` |
| `Add-Content F 'TEXT'` | `echo 'TEXT' >> F` |
| `$bad = Read-Host "Paste the first bad hash"` | `read -r -p "Paste the first bad hash: " bad` (then use `$bad` the same way) |

## 1. Reproduce the report (1 hour)

Open PowerShell in the book folder, with Python 3.12 and Git available. Git records an author for every commit. The starter's commits belong to a fictional teammate. Yours should carry your own name, so set it once if `git config --global user.name` prints nothing:

```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

A relative path starts in the current folder, so save absolute paths now. Then the commands still mean the same thing after you change folders. The names `labdiff-work` and `labdiff-dev` must not exist yet next to the book folder.

```powershell
$book = (Get-Location).Path
$homeDir = Split-Path $book
$repo = Join-Path $homeDir "labdiff-work"
$envDir = Join-Path $homeDir "labdiff-dev"
python workshops/w1/init_workshop.py $repo
python -m venv $envDir
$py = Join-Path $envDir "Scripts/python.exe"
& $py -m pip install numpy pytest
Set-Location $repo
git log --oneline --decorate
git rev-parse --short HEAD
& $py -m pytest -q
```

The `&` runs the program at a path. Using `$py` every time means you always use this one environment, even if another is active. Keep this shell open.

The initializer creates a local repository with 11 commits and no remote. The hash must be `6f1be0b`: everyone gets the same history. If yours differs, stop and report it (§0.7).

Read the last line of the pytest output first: `1 failed, 4 passed`. The failure is `test_shared_input`, with a relative error of about 0.447317. An assertion error means the test ran and found a wrong number.

Now predict: will the same tests run from the parent folder? Then try it.

```powershell
Set-Location $homeDir
& $py -m pytest "$repo/tests"
Set-Location $repo
& $py -c "import labdiff; print(labdiff.__file__)"
```

Outside, pytest stops while collecting: `ModuleNotFoundError: No module named 'labdiff'`. `python -m` puts the current folder on Python's search path, `sys.path` (§0.4). Inside the repository that folder contains `labdiff/`, so the import works by accident. Outside, nothing provides it, because the package was never installed. Your classmate has the same problem. Keep this failure in mind for step 4. If both runs work for you, print `labdiff.__file__` from both folders and look for an old install or a `PYTHONPATH` variable.

## 2. Which change broke it? (2 hours)

A commit is a snapshot of all files. A branch is a name that moves forward when you commit. A tag such as `v0.1` is a name fixed on one snapshot. `HEAD` is the snapshot you have checked out.

`git log --oneline` shows ten commits after `v0.1`. One of them made `test_shared_input` fail. Testing them one by one takes ten runs. `git bisect` does a binary search instead. How many runs should it need?

First check that the old end of the range is really good, with the **same test**. `--detach` checks out the tagged snapshot without moving a branch. `-k test_shared_input` runs only the tests whose name contains that text.

```powershell
git switch --detach v0.1
& $py -m pytest -q -k test_shared_input
git switch main
git bisect start HEAD v0.1
& $py -m pytest -q -k test_shared_input
```

Git has checked out a snapshot between the two ends. Tell it what you saw with `git bisect good` or `git bisect bad`, run the same test again, and repeat until Git names the first bad commit. At each snapshot read the last lines before you decide.

Do the search once with a careless rule: every run that does not pass is `bad`. Write down the commit Git names and read it with `git show`. Could that change make a gradient wrong? Then type `git bisect reset` and start again with `git bisect start HEAD v0.1`.

This time, look at how each run fails. `1 failed` with an `AssertionError` in `test_shared_input` means the regression is there: `bad`. `errors during collection` means the tests could not even start, so this snapshot says nothing about gradients. The cause is in the environment or in the code around the test: here a half-finished change. Type `git bisect skip` and Git picks a neighbour. The same applies when pytest is missing from the environment: fix the environment, do not blame a commit. If only skipped commits are left, Git lists them all. Report that range honestly instead of guessing.

```powershell
$bad = Read-Host "Paste the first bad hash"
git show $bad
git bisect reset
git switch -c fix/engine
```

Stay on the branch `fix/engine` for the rest of this step and for steps 3 and 4.

Read the removed and added lines of the bad commit. Predict the derivative of $x \cdot x + x$ at $x = 2$ by counting paths in the graph. Write a test in `tests/test_core.py` that builds this expression with `Array`, calls `backward()` and compares `grad` with your number. Run it and see it fail. Then repair the code and run all tests.

Before you commit, compare `git diff` with `git diff --cached`. The first shows changes not yet staged, the second shows what the next commit will contain. Stage only the files you changed with `git add` followed by their paths, check `git diff --cached` again, then `git commit -m "..."` with a message that says what was wrong.

## 3. Stop inside the backward pass (1.5 hours)

Read `BUG_REPORT.md`. Save its Python block as `debug.py` in the repository root. Use an editor and save it as UTF-8. Do not create it with `>` in Windows PowerShell 5.1: that writes UTF-16, and Python stops with `SyntaxError: Non-UTF-8 code starting with '\xff'`. If you write it from the shell, end the command with `| Out-File debug.py -Encoding utf8` instead.

Run `& $py debug.py`. Expect about 0.2 instead of a number below 1e-8.

Predict on paper first. The input is 2 by 3. `mean(axis=0)` gives 3 column means. What is the derivative of the **sum** of the three column means with respect to one entry? And of the mean of all six entries? Which input shape would hide the difference?

```powershell
Select-String -Path labdiff/core.py -Pattern "g / divisor"
& $py -m pdb debug.py
```

The first command prints a line number N. At the `(Pdb)` prompt type `b labdiff/core.py:N` to set a breakpoint, then `c` to run until it is reached. Type `p self.shape, g.shape, out_size, divisor` to print four values, and `where` to see which calls led here. Expect `(2, 3)`, `(1, 3)`, `3` and `3`. Why is `g` 2-dimensional here, when `mean(axis=0)` returned 3 numbers? Type `q` to leave.

In `tests/test_mean.py` add tests that fail now: `axis=0` and `axis=1`, with `keepdims` both `True` and `False`, on an input that is not square. Check the values and the gradients. Give each output a different upstream weight, so that a mixed-up axis shows. Use a fresh `Array` for each `backward()`. Then repair `mean`. It must be right for any nonempty array, for `axis=None` or one integer axis (negative axes too), and for both values of `keepdims`.

Write `DIAGNOSIS.md` with:

- the first bad commit of step 2 (at least seven characters of its hash), what it changed and why `test_shared_input` failed;
- why `mean` along an axis was wrong: your predictions, the four debugger values and what they mean;
- the commands you ran before and after each repair, with their results.

Commit. `debug.py` may stay untracked: the checker ignores untracked files and lists them as a warning.

## 4. What actually ships? (2.5 hours)

```powershell
New-Item -ItemType Directory src
git mv labdiff src/labdiff
& $py -m pytest
```

You moved the package out of the folder that Python searched by accident. Predict the result, then confirm the collection error. Now the tests can only pass if the package is installed.

A wheel is an archive of the files you distribute. Tell pip how to build one in a file `pyproject.toml`, saved as UTF-8 without a byte-order mark (in Windows PowerShell 5.1, `Out-File` and `Set-Content` with `-Encoding utf8` add one, so use an editor). The build part is:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"
```

Under `[project]` set `name = "labdiff"`, a `version` string, `requires-python = ">=3.11"` and `dependencies = ["numpy>=1.26"]`. Under `[project.optional-dependencies]` add `dev = ["pytest>=8"]`. Under `[tool.setuptools.packages.find]` set `where = ["src"]`.

`dependencies` is what every user gets. `dev` is only for people who run the tests. Anything the package imports must be in `dependencies`.

pip builds the package in a separate temporary environment. The first time, it downloads setuptools, so you need network access.

```powershell
& $py -m pip install -e ".[dev]"
Set-Location $homeDir
& $py -c "import labdiff; print(labdiff.__file__)"
& $py -m pytest "$repo/tests"
Set-Location $repo
```

`-e` is an editable install. Python finds the package through a link to `src`, so a new process sees your edits at once. A regular install copies a built snapshot into the environment. Predict what a regular install does after you edit `src`, then test it in a second environment:

```powershell
$regDir = Join-Path $homeDir "labdiff-reg"
python -m venv $regDir
$reg = Join-Path $regDir "Scripts/python.exe"
& $reg -m pip install $repo
Add-Content src/labdiff/__init__.py 'NOTE = "edited"'
Set-Location $homeDir
& $py -c "import labdiff; print(labdiff.NOTE)"
& $reg -c "import labdiff; print(labdiff.NOTE, labdiff.__file__)"
& $reg -m pip install $repo
& $reg -c "import labdiff; print(labdiff.NOTE)"
Set-Location $repo
git restore src/labdiff/__init__.py
```

The regular copy fails with `AttributeError` until you reinstall. After `git restore` it is stale again in the other direction: it still has the line you removed. If you test a regular install, reinstall after every repair, or you test yesterday's code.

Write both workflows in the README: how a user installs and imports the package, and how a developer installs it to run the tests. Write them so they work from a new, empty environment. Commit the move, `pyproject.toml` and the README.

## 5. Review a patch that passes its test (2 hours)

Your teammate wrote `patches/add_clamp.diff` for the `src` layout, so start from `fix/engine` after step 4:

```powershell
git switch -c review/clamp
Get-Content patches/add_clamp.diff
git apply --check patches/add_clamp.diff
git apply patches/add_clamp.diff
& $py -m pytest
```

If `git apply --check` refuses because your repairs changed the lines around the hunk, add the teammate's method and test file by hand, exactly as written. Your review must start from their version, not from a corrected one.

For finite `lo < hi`, `clamp(lo, hi)` returns the nearest point of the interval $[lo, hi]$ for each entry. It must not change the array it is called on. At the two corners `lo` and `hi` the derivative is not defined, so keep test points away from them. On paper, draw the function and its slope. Why does a test with only interior points pass?

**The public interface.** The checker runs your tests against its own correct copy of labdiff and against copies with one defect each. Your tests may use only this interface, and only behaviour this brief defines:

- `from labdiff import Array, gradcheck`;
- `Array(data, requires_grad=False)` with `.data`, `.grad`, `.shape` and `.backward()`, called once per new graph;
- `+`, `-` and `*` with arrays or numbers, `@`, `.tanh()`, `.sum(axis=None, keepdims=False)`, `.mean(axis=None, keepdims=False)` and `.clamp(lo, hi)`;
- `gradcheck(f, *arrays)`, which returns the worst relative error.

You may reorganize the code behind this interface as you like.

In `tests/test_clamp.py` use the input `[-0.5, 0.5, 1.5]` with bounds 0 and 1. Keep a separate copy of the input array and check after the call that the input still equals it. Then compute `gradcheck(lambda a: a.clamp(0.0, 1.0), np.array([-0.5, 0.5, 1.5]))`. The patch gives about 0.320575.

Be careful: when clamp changes its input, it also changes the points where `gradcheck` measures, so the number can mislead. Check one gradient by hand as well: for `a * a.clamp(lo, hi)` on a new input, work out the gradient on paper and compare. Repeat with other bounds, for example -2 and 0.25. Then show that each defect is caught by a test on its own: repair one, run, put it back, repair the other, run.

Write `REVIEW.md`. For each defect give the file, the line, a failing input, the expected result and the change you suggest. Then repair, test and commit on `review/clamp`. Merge into `main` and run the checker:

```powershell
git switch main
git merge --no-ff review/clamp -m "Merge reviewed engine fixes"
git log --oneline --graph
git status
Set-Location $book
python workshops/w1/check.py $repo
```

`--no-ff` keeps a merge commit, so the history shows that the fixes arrived as one reviewed branch.

Run the checker only on your own work. It downloads packages, so it needs network access. It takes the committed `main`, not your working folder: uncommitted changes stop it and untracked files are listed and ignored. In a temporary environment it then

1. installs with `pip install .` (no extras) and imports labdiff from outside the repository;
2. checks derivatives against values it computes with NumPy alone, on random inputs (it prints the seed, so you can rerun a failure with the environment variable `W1_PROBE_SEED`);
3. installs `.[dev]` and runs your tests;
4. runs your tests against a correct copy of labdiff (they must pass) and against four copies with one defect each (each must make a test fail). It names any defect your tests miss.

If an install fails, read the first error, then follow your README in a new, empty environment. A check that does not finish stays open.

## 6. Hand over and repeat (3 hours)

- **Handoff.** In the repository run `git bundle create labdiff.bundle --all`. The bundle is one file that contains the whole history. Give it to a peer. They run `git clone labdiff.bundle labdiff-peer` in an empty folder, follow only your README, install the package with a regular install (no `-e`) in a new environment, print the import path from outside the repository and run the tests. Ask them to comment on one of your diffs. Record their commands, the outcome, their comments and your response in `REVIEW.md`. Commit any changes and run the checker again. If no peer is available, the handoff stays open: a check of your own does not replace it.
- **Delayed attempt.** After a week, without AI or notes, create a fresh starter in a different folder with `init_workshop.py`. Find the regression with `git bisect`, including the skip, and write a new direct derivative test. Then explain out loud: why can a correct derivative come with a wrong forward value? Why can an editable and a regular install of the same code behave differently?
- If a step fails, repeat that section. Three days later try again with a different expression and input. Keep the failed attempt in your notes.

**Done when** the automated check passes, a peer has completed the handoff and you have answered their comments, and you can repeat the diagnosis without help. The checker cannot judge your review, your diagnosis notes or the delayed attempt. Record all three in PROGRESS.md. Then go to M1 in §4.16 with your own engine.
