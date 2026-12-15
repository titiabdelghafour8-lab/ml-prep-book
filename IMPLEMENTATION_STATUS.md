# Implementation status

**Steps 1 and 2 complete. Resume with step 3.** Main checkout at 371de62, local changes only. No commits or pushes authorized. Keep the two approved inputs and the three independent reviews unchanged. Reports are in ../ml-prep-book-review. Read REVIEW_DECISIONS.md for dispositions and open report ranges.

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

Begin step 3 with Workshop 1 after Chapter 4. Trial packaging, terminal diagnosis, Git workflow and a peer-reviewed change before publishing. Trial A2, then Workshop 2 and A3. Do not register stages until their briefs, hints and tested checkers exist. Preserve the original question mix and report harder diagnostic questions separately. Keep the M2 milestone pending. Step 4 starts with Part 3 and Project D. No engine installation without permission. A separate final review remains due at the end of the revision.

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

