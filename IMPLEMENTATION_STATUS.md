# Implementation status

**Steps 1, 2 and 3 complete (2026-12-22). Step 4 waits for the user's go-ahead.** Main checkout at 371de62, local changes only. No commits or pushes authorized. Keep the two approved inputs and the three independent reviews unchanged. Reports are in ../ml-prep-book-review. Read REVIEW_DECISIONS.md for dispositions and open report ranges.

## Step 1 record, before the inference amendment

- Migrated the outline, STATUS, README, Chapter 0, existing forward references, M1, Chapter 5 follow-up and A1 scheduling. Chapters 0–8 retain their IDs. Chapter 7's reference to chapters of an external textbook deliberately keeps its original numbering.
- Eight parts, 37 essential numbered chapters plus setup and four S chapters. Both workshops, A2/A3 and all later work remain planned. Added the data gate and updated M1–M12 and Gates 1–4. No new stage registered.
- Expanded PROGRESS without changing original entries. Updated author, reviewer and part instructions. Added tools/test_curriculum.py. No changes to student solutions or browser storage.
- Workload arithmetic checked. 600 study and checks + 265 building + 75 outside + 60 reserve = 1,000 hours before depth work. One extension plus all S chapters gives 1,085. These are unmeasured allowances. The four week examples total 15, 15, 2 and 10 hours. No learner timing, graduation date or actual capacity was available.

## Step 1 verification

System Python, bytecode and pytest cache writes disabled, one OpenBLAS and OpenMP thread.

- python -B -m pytest -q -p no:cacheprovider code exercises projects --solutions passed 305 tests, including timed, challenge and checker tests.
- python -B -m pytest -q -p no:cacheprovider tools/test_curriculum.py passed 4 more. Direct pytest invocation passed too.
- python -B -X utf8 tools/build.py all exited 0. Nine PDFs, nine chapter pages and index with 716 searchable entries. MiKTeX warned about update checks. No packages installed. Checked schedule and M1 in PDF text and schedule in HTML. No full visual page review.
- Scanned 39 HTML files and search targets for local files and anchors, zero missing. Verified planned entries 9–41, 60 distinct progress keys and every original PROGRESS line retained in order. Search data contains svd, sql, pipeline, tree, ridge, gradient, auc, calibration, forecast and serving. No interactive browser or live external link test.
- Checked the diff, forward references and git diff --check. Generated outputs are ignored. No figure sources or executable chapter examples changed.

## Step 2 completed

- First review register covers 69 findings plus four replication questions. Chapter 8 review decisions include math, teaching, grader vulnerabilities, the investigation, two uncertain claims and all 15 prior-fix follow-ups. See REVIEW_DECISIONS.md. Reviews and the existing local REVISION_PLAN.md amendment were left unchanged.
- Corrected reference behavior, numerical assumptions, exercises, hints and tests. Rerun the updated timed sets and Chapters 6–8. The original nine intentional faults across repairs 6.6, 7.4 and 8.5 were retained.
- Added the 60-minute test in §5.17, answers in solutions/part2/SKIP_TEST.md, the M2 box and catch-up and readiness checks in §§8.15–8.16. Linked them from the index. Existing browser keys and original progress entries retained. No student milestone marked complete.
- Reflected the approved inference additions in OUTLINE.md and the budget checks. Unmeasured allowance now 1,010 hours (607 study and checks, 268 building, 75 outside and 60 reserve). One 25-hour extension, four 15-hour S chapters and the optional 5-hour additions bring the illustrated extended path to 1,100. Re-estimate after learner trials.

## Step 2 verification

- System Python with single-thread BLAS and OpenMP, bytecode and pytest cache disabled. The first full run caught an indentation error in timed02. Fixed it and reran the three affected tests. Final python -B -m pytest -q -p no:cacheprovider --solutions code exercises projects tools passed 326 tests including challenge, timed and project checks. After the final Chapter 7 coverage example, 63 Chapter 7 and curriculum tests passed again. All Python sources compiled in memory.
- In-memory wrong-answer trials rejected 35/36 older variants and 12/12 Chapter 8 variants. All nine isolated repair bugs failed separately. Quadratic sorted-list insertion can pass the timing check. The timed07 prompt now requires a manual complexity argument.
- Ran python tools/replay_part2.py with 6, 7 and 8. Recomputed the 60-seed repair results and training-only router grouping (.602834). The final replay script reorganizes output and includes that additional split. Source comparison and fresh runs support the reported findings. Historic unspecified seeds cannot be recovered. Reviewed existing references without repeating the external literature search.
- python tools/build.py all succeeded. Rebuilt changed chapters and index after corrections. Nine chapter PDFs, 40 local web pages including the index, 62 progress keys. Checked local paths, fragments, ten search terms and milestone labels. Visually inspected the new assessment and closing pages, and recomputed the key numerically. No full visual audit of unchanged pages or interactive browser test. MiKTeX warned that updates have not been checked. No installs.
- git diff --check passed. The pre-existing REVISION_PLAN.md working-tree change is still present. No commit or push.

## Next action

Step 3 complete on 2026-12-22 (see the A3 sections at the end). Claude reviews the revised workshop drafts next. See the verification record below. Remaining in Step 3: trial Project A2 (`after A1 and 5`) and Project A3 (`after Workshop 2`) separately with real `I_I4166_data.xlsx` and local models before registering A2/A3 or closing M2. Preserve the original question mix and report harder diagnostic questions separately. Step 4 starts with Part 3 and Project D. No engine installation without permission. A separate final review remains due at the end of the revision.

## Review of steps 1 and 2 by Claude, 2026-12-15

A separate reviewer read `git diff 6d2d221 d3800b2`, recomputed the changed numbers and ran wrong variants. Most fixes held. Confirmed and fixed:

- Timed 2.2: the scaling for values near 1e308 rounds subnormal floats, so `closest_pair([1.5e-323, 3e-323, 5e-323, 5.4e-323, 5e307], 8e-323)` returned (0, 3) instead of (1, 2). The prompt now excludes subnormal values.
- Section 8.8: "24 discordant pairs" was presented as known; it is the worst case. The code block now prints the smallest case the type counts allow (14: +2.4 to +9.6) instead of 12, which they rule out.
- Exercise 8.5: the docstring named two of the three leaks. Removed; the hints and tests still cover them.
- `test_ex7_positive_floor_can_lower_likelihood` now asserts the drop directly.
- Wording: "stream challenge" in SKIP_TEST.md, "after launch" for the 56% in the Chapter 8 investigation, "flagging nothing" in 8.8 answers.

Kept on purpose: Exercise 8.6 asks for exactly `steps` EM updates (stated in the prompt). Open, minor: Section 6.6 does not state the ridge penalties of its two experiments; Section 8.16 repeats the skip-test questions; challenge08 now treats data that starts on the last training day as not later (suspected over-promise, no failing case built).
Not reviewed: Chapters 0 to 4 beyond renumbered references, the build templates, projects/a/STAGE1.md, and whether every finding of the first review is addressed.
Checks: 326 passed with --solutions; 209 blank exercise tests fail as intended; Chapter 8 rebuilt.


## Step 3 workshop handoff, 2026-12-18

Both drafts revised for independent review by Claude. W1 follows Chapter 4. W2 remains a preview until A2. Do not start A3 or mark M2 released. The earlier 1,010-hour estimate is superseded by 1,021 essential (618 study and checks, 268 projects, 75 outside, 60 reserve) or 1,111 extended. Workshop estimates of 11 and 16 include peer work and delayed recall. These are editorial estimates.

### Verification by the revising author

- Windows, Python 3.12.10, single-thread BLAS and OpenMP. Used temporary repositories outside the book, local Git histories for the exercises and offline wheels for editable and ordinary installs (NumPy 2.5.5 and pytest 9.2.0 in the trial). No changes to the book's Python environment. No private solution in the book.
- W1 started with two passes and one failure. Confirmed the import failure from the parent. An initial missing pytest made automated bisect blame mean. After fixing the environment the first bad change was the backward overwrite. At the debugger breakpoint the two shapes were (2, 3) and (1, 3), output size 3, divisor 3. Repaired both, applied the diff, tested the mutation and mask faults separately and reran from a regular install. Seven trial tests and independent probes passed.
- W2 started with two green units and 3/4. The new integration assertion failed, then passed after the loader repair. Isolated both batch bugs. A clean environment with only pytest failed on importing evalsvc. A fresh clone with the regular dev install passed seven tests. Verified config changes, cutoff counts, logs and real service startup at 0.05 and 0.35. Corrected a Windows launcher cleanup failure and reran successfully. Each empty config, server and integration file failed validation. A no-op test and a test that calls run_eval without checking its output both failed the sensitivity check. The trial suite caught the false 3/4.
- Built a local image from python:3.12-slim and ran it on a loopback-only dynamic host port. Health, unknown route, malformed requests, threshold scoring and truncation passed. Removed the trial container and image. No remote push or hosted Actions run. Local CI is evidence for the commands only. No human peer sign-off, student time measurement or delayed learner attempt.
- System Python with bytecode and pytest cache disabled. `python -B -m pytest -q -p no:cacheprovider --solutions code exercises projects tools workshops` passed 351 tests. The workshops and curriculum subset passed 31. Rechecked both private submissions with the final checkers. The suite uses generated starters, synthetic controls and bad variants. It does not distribute the private solutions or run Docker by default.
- `python -B -X utf8 tools/build.py all` rebuilt nine chapters. MiKTeX reported pending update checks. Rebuilt the index after final brief edits. Verified 44 HTML pages, 724 search entries, ten workshop terms, 64 distinct progress keys, 25 collapsed hints and no missing local targets or fragments. Checked generated markup, not interactive browser behavior or every PDF page. Git whitespace check passed with Windows line-ending warnings.

### Next for Claude

Copy the working tree including untracked workshops to scratch. A Git clone alone omits them. Solve each brief before opening hints or reading probes. Try an alternate valid solution, a package missing its installed module, an integration test with no assertion, a server that exits immediately and both batch faults separately. Compare the automatic verdict with the manual evidence. Check installation paths, time assumptions and the A2 gate. Keep the separate research proposal untouched. Continue with the separate A2 and A3 trials only after review.


## Workshop 1 revised after Claude's review, 2026-12-19

Changed: `workshops/w1/` (WORKSHOP.md, HINTS.md, init_workshop.py, probe.py, check.py, test_check.py, new mutants.py), `workshops/workshop_check.py` (backward compatible: new optional `after`, `untracked_ok`, `env`, `run_code`; install without extras before the probe for both workshops), one paragraph in §0.4. Decisions and evidence: REVIEW_DECISIONS.md, "Workshop 1 review by Claude, 2026-12-19".

- Starter: 11 commits, HEAD `6f1be0b`, v0.1 `d89e46c`, identical on two regenerations. Regression at commit 5, uncollectable rename at commit 2, fixed fictional identity through the git environment, `.gitattributes` with LF.
- Trial by Claude in a fresh scratch folder, following the brief literally in Windows PowerShell 5.1, Python 3.12.10, Git 2.56: every quoted value reproduced (1 failed 4 passed, 0.447317; collection error from the parent; careless bisect blames `02a7c8a`, with skip `f8d3a3c` in 4 runs; debug.py 0.2; pdb `(2, 3) (1, 3) 3 3`; 0.320575; editable vs regular behaviour; bundle clone). One recovery on the way: a guessed breakpoint line stopped before `divisor` existed; the printed line worked.
- Full checker (network for pip): own solution, the independent reviewer's solution ported to the new starter, and two other valid solutions pass. Wrong submissions fail: runtime dependency only in `dev`, no assertions, no tests, starter tests only, square-only mean tests, no AI_USE.md, DIAGNOSIS.md untracked. An untracked `debug.py` only warns. DIAGNOSIS with only the hash still passes (manual judgment).
- W2: `workshops/w2/test_check.py` 14 passed; a full W2 check on a clone of the W2 reviewer's solution passed with the new shared module.
- Tests: `python -B -m pytest -q -p no:cacheprovider workshops` 61 passed; `python -B -m pytest -q -p no:cacheprovider --solutions code exercises projects tools workshops` 387 passed (351 before; the difference is the new W1 tests); `tools/test_curriculum.py` 6 passed; `git diff --check` clean.
- Not rebuilt: `dist/notes/workshop-w1*.html`, `dist/notes/outline.html` and `index.html` still show the old brief. Run the build.
- Estimate 11 to 12 hours, not yet propagated. Files that quote 11 or totals that include it: OUTLINE.md lines 144 (Workshop 1 11, setup and workshops 32), 154 (1,021 total, 618 study and checks, 69 weeks) and 156 (1,111 extended); IMPLEMENTATION_STATUS.md "Step 3 workshop handoff" (1,021 and 1,111); REVIEW_DECISIONS.md rows "§3 early engineering" and "F. Sequence and time" (historical, superseded by the new section); `dist/notes/outline.html`, `dist/notes/workshop-w1.html` (generated). PROGRESS.md, README.md and STATUS.md do not quote it.
- Still unverified: a human peer handoff, a learner's real times and delayed recall, bash on Linux or macOS (table written, not run), PowerShell 7, other Git versions' bisect output. W2's initializer still writes a fictional identity into repository config (not changed: outside this review).

### Workshop 2 fixes by Claude, 2026-12-19

Changed: `workshops/w2/` (WORKSHOP.md, HINTS.md, init_workshop.py, probe.py, check.py, test_check.py, new mutants.py; sensitivity.py removed) and `workshops/workshop_check.py` (process trees through Job Objects or process groups, output to files, leak report, `ignore_cleanup_errors`; the evalsvc-only block moved to `w2/check.py`; W1 behaviour unchanged, its 47 tests pass). Decisions and evidence: REVIEW_DECISIONS.md, "Workshop 2 review by Claude, 2026-12-19".

- Starter: HEAD `b86e8e9`, identical on two regenerations; fictional identity and date through the git environment, no local `user.name`.
- Trial by Claude in a fresh scratch folder (copy of `workshops/` as the book folder), Windows PowerShell 5.1, Python 3.12.10: `ran 4 got 3`; failing integration test `assert 3 == 4`; BOM failure reproduced; clean clone `collected 0 items / 4 errors`, `ModuleNotFoundError: No module named 'evalsvc'`; second clone 19 passed; documented command printed `8000`, health ok, pair `correct False`, bad body `400`; full checker passed; with `--docker` it reported Docker not running and passed; one recovery (untracked file refused, then removed).
- Full checker with real pip on 20 mutants of the reviewer's solution: l1, l2, l3 and the solution pass; k01, k02, m01 to m11 and n01 to n04 fail, each for its own reason. The old checker passed 13 of the 17 wrong ones, rejected k01 and k02, crashed on m10 and m11 with `WinError 5` while leaving their servers running, and rejected the valid l3.
- Tests: `python -B -m pytest -q -p no:cacheprovider workshops` 110 passed (W1 47, W2 63); `python -B -m pytest -q -p no:cacheprovider --solutions code exercises projects tools workshops` 466 passed; `git diff --check` clean.
- Docker: daemon not running (`docker info` failed). No image or container was built or run; step 6 Docker evidence and the `--docker` path stay unverified.
- Estimate 16 to 19 hours, not yet propagated. Files that quote 16 or totals that include it: OUTLINE.md line 144 (Workshop 2 16; setup and workshops 32), line 154 (1,021 total and the week count), line 156 (1,111 extended); IMPLEMENTATION_STATUS.md line 58 ("Workshop estimates of 11 and 16", 1,021 and 1,111); REVIEW_DECISIONS.md rows "§3 early engineering" and "F. Sequence and time" (historical); `dist/notes/outline.html` and `dist/notes/workshop-w2.html` (generated, rebuild).
- Still unverified: real Docker build and `docker stop` timing, hosted CI, a human peer, learner times and delayed recall, bash commands on Linux or macOS, process groups on POSIX.

## Workload propagated by Claude, 2026-12-19

Workshop 1 11 → 12, Workshop 2 16 → 19 (including 1 hour to install Docker Desktop), A2 10 → 12, all unmeasured. OUTLINE.md now gives 1,027 essential hours (622 study and checks, 270 building, 75 outside, 60 reserve; 69 active weeks at 15 hours) and 1,117 extended. `tools/test_curriculum.py` checks the new sums. The earlier entries above that quote 1,021 and 1,111 are history. RESEARCH_TRACK_PLAN.md still quotes 1,010 and 1,100: it is a proposal awaiting approval and is left unchanged; add 17 hours to its totals if approved.
Chapter 5 now ends with the A2 box; Chapter 8's M2 box and OUTLINE line 7 say A1 and A2 are available.


## A3 trial and registration by Claude, 2026-12-22

- Trial (private log and project in the session scratch folder, not shipped): B of stage 2, `qwen3.5:9b` `56671c2ab938…`, think off, temperature 0, seed 0, 2,500 tokens, server 0.40.25 for every sealed answer. Plan committed before the first sealed answer. Sealed: version 1 579/600, version 2 576/600, paired −0.5 points (−2.4 to +1.4), 15 fixed, 18 broken, 0 cut, decision keep. `count` (named slice) +6.7 (+0.2 to +13.1). Of 18 broken: 14 wrong cells, 4 `compare` answers ranked by points instead of percent (version 2 never divided in 86 of 120 sealed `compare` answers; 23 of 40 on development already, hidden by a 39 → 40 score). Rescore from empty results, fresh clone fingerprint and Docker image all reproduce the report; a hand-edited decision makes the container exit 1. Stage-3 checker on the trial project: all seven steps ok.
- Brief: times filled (17.5 own hours, plan 18; laptop 5 to 7 hours, about 4 for the sealed runs); Step 3 now asks to read answers of every type, not only scores (the trial's failure). `projects/a/TRIAL3.md` written. A3 15 → 18 hours: OUTLINE 1,030 essential (273 building), 1,120 extended; `tools/test_curriculum.py` updated.
- Workshop 1 probe: faults now exit with the shared `PROBE_FAILED` code and one `PROBE FAILED:` line, so the checker reports "Check failed" instead of "Check incomplete". New test runs the probe as the checker does, on a correct and a defective engine.
- Docker Desktop started for this check: the W2 checker with `--docker` passed on the valid solution (image built, /health, malformed request refused). Starting Docker also restarted two of the user's own containers with restart policies (`mbn-assistant`, `oracle-free`); left running.
- Load-sensitive tests: `exercises/ch07/test_ch07.py::test_ex6_search_is_fast` and `workshops/w2/test_check.py::test_http_probe_passes_on_reference_and_strict_server` failed once while the GPU run and the full suite shared the laptop; both pass alone. The W2 one could fail on a slow learner machine: review its timeout.
- Independent review of A3 (80/100) and fixes: REVIEW_DECISIONS.md, "A3 review by an independent reviewer, 2026-12-22". After the fixes: Project A tests 98 passed; full suite 537 passed; trial project still passes all eight stage-3 checks.
- Step 3 is complete apart from human evidence: a peer run and post review for A3, learner times, hosted CI. Step 4 (Part 3, Project D) waits for the user's go-ahead.

## Step 4, started 2026-12-22

- Part 3 briefs are in STATUS.md. `tools/build.py` accepts `{.sql .run}` blocks (tested by Chapter 9). `.venv` now also has pandas 3.1.2, pyarrow 27.0.0 and duckdb 2.0.1. Chapters 10 and 11 are tested and built with `.venv`.
- **Chapter 9 finished.** Written, read in full by the editor, independently reviewed (84/100) and fixed: REVIEW_DECISIONS.md, "Chapter 9 review". Tests: `code/ch09` 10 passed, `exercises/ch09` 37 passed on solutions, 37 failed on starters. 121 wrong answers tried by the writer and 34 by the reviewer. 25 PDF pages inspected. Not verified: a learner's time, difficulty.
- **Project D private trial finished** on the real file (audit, second source, database with crash tests, features, backtest, sealed period, monthly run, broken files, restore, data gate, checker prototype). The log and code are in `dist/private-trials/d` (ignored by Git, a solution: never publish or link). A copy of the A3 trial is beside it.
- **Chapter 10 written, 2026-12-23.** The draft code of the stopped writer was read and kept; the editor wrote Sections 10.4 to 10.15, exercises, tests, investigation, timed problems and challenge. `code/ch10` 16 passed (.venv, skips without duckdb/pyarrow), `exercises/ch10` 19 passed on solutions and 19 failed on starters, 60 wrong answers tried (two survivors turned into regressions), all outputs compared with the text, 22 pages looked at. **Not independently reviewed yet.** Agents that the user stopped are not restarted without an explicit request.
- **Chapter 11 written, 2026-12-23**, with the Part 3 test (Section 11.17, `solutions/part3/SKIP_TEST.md`) and a link to it in Section 8.16. `code/ch11` 7 passed, `exercises/ch11` 22 passed on solutions (.venv and system Python) and 22 failed on starters, 54 wrong answers tried (five survivors turned into tests), all outputs compared with the text, 19 pages looked at. **Not independently reviewed yet.**
- **Project D, public side, written 2026-12-23.** `projects/d/`: STAGE1 to STAGE3 (1,400 to 1,700 words each), HINTS1 to HINTS3, `check.py` (three stages and `--operations`) with 269 tests, `make_gate.py` with 23 tests, `GATE.md` for the reviewer. Every field and file that the checker reads is named in the briefs (compared by script). The briefs were searched for results of the private trial; one hint of a result was removed. There is no trial page: the results stay in `dist/private-trials/d`. The gate keeps no answer key on disk: `--check SEED FOLDER` computes it again.
- Registered in `tools/build_index.py` (several stages per chapter are possible now): D1 after Chapter 10, D2 and D3 after 11, then the data gate and the Part 3 test. Progress keys of older steps are unchanged. OUTLINE, PROGRESS, README, STATUS and `tools/test_curriculum.py` updated. D stays at 41 hours.
- **Verification, 2026-12-23**, `.venv`, in parallel groups: Chapters 1 to 5 138 passed, 6 to 8 166, 9 to 11 111, Project A with tools and gate 127, Project D checker 225 and 44, Workshop 1 49, Workshop 2 80. Together 940 passed, none failed. With the system Python, Chapter 10's code tests skip (no duckdb or pyarrow) and the rest passes. Index: 12 chapters, 1,025 entries.
- **Independent review of Chapters 10 and 11, Project D and the gate by Astra, 2026-12-23**, a targeted one: 11 findings, all confirmed and fixed. See REVIEW_DECISIONS.md, "Part 3 review by Astra". Chapters 9 to 11 rebuilt.
- **Recheck by Astra, 2026-12-23:** two minor edge cases (10.3 overflow, 11.4 integers above 2**53), both fixed with tests. **Part 3 is closed and step 4 is complete.** Committed locally on `revision`, not pushed.
- Not verified by anyone: a learner's time and difficulty, a human reviewer running the gate, the release calendar of the statistical office, every figure and source a second time. Hosted CI and a peer run for A3 are still open from step 3.
- Next: Part 4 (Chapters 12 to 16, deep learning with PyTorch), only when the user asks. Briefs first, one chapter at a time, each with an independent review.
