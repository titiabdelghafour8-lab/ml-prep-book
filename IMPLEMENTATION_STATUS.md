# Implementation status

**Step 1 complete. Resume at step 2.** Main checkout at 6d2d221, local changes only. No commits or pushes authorized. Keep the two approved inputs and the three independent reviews unchanged. Reports are in ../ml-prep-book-review. Read REVIEW_DECISIONS.md for dispositions and open report ranges.

## Completed

- Migrated the outline, STATUS, README, Chapter 0, existing forward references, M1, Chapter 5 follow-up and A1 scheduling. Chapters 0–8 retain their IDs. Chapter 7's reference to chapters of an external textbook deliberately keeps its original numbering.
- Eight parts, 37 essential numbered chapters plus setup and four S chapters. Both workshops, A2/A3 and all later work remain planned. Added the data gate and updated M1–M12 and Gates 1–4. No new stage registered.
- Expanded PROGRESS without changing original entries. Updated author, reviewer and part instructions. Added tools/test_curriculum.py. No changes to student solutions or browser storage.
- Workload arithmetic checked. 600 study and checks + 265 building + 75 outside + 60 reserve = 1,000 hours before depth work. One extension plus all S chapters gives 1,085. These are unmeasured allowances. The four week examples total 15, 15, 2 and 10 hours. No learner timing, graduation date or actual capacity was available.

## Verification

System Python, bytecode and pytest cache writes disabled, one OpenBLAS and OpenMP thread.

- python -B -m pytest -q -p no:cacheprovider code exercises projects --solutions passed 305 tests, including timed, challenge and checker tests.
- python -B -m pytest -q -p no:cacheprovider tools/test_curriculum.py passed 4 more. Direct pytest invocation passed too.
- python -B -X utf8 tools/build.py all exited 0. Nine PDFs, nine chapter pages and index with 716 searchable entries. MiKTeX warned about update checks. No packages installed. Checked schedule and M1 in PDF text and schedule in HTML. No full visual page review.
- Scanned 39 HTML files and search targets for local files and anchors, zero missing. Verified planned entries 9–41, 60 distinct progress keys and every original PROGRESS line retained in order. Search data contains svd, sql, pipeline, tree, ridge, gradient, auc, calibration, forecast and serving. No interactive browser or live external link test.
- Checked the diff, forward references and git diff --check. Generated outputs are ignored. No figure sources or executable chapter examples changed.

## Continuation

1. Start at REVIEW_ASTRA_CH08.md lines 19–27. Reproduce default and grouped router results, weekly denominators and matched controls before editing the guide. Then work through the remaining technical queue in REVIEW_DECISIONS.md. Log findings individually, including the first review's uncertain recipes, add discriminating tests, update ERRATA and rerun affected checks. The prior independent review exists. Green tests alone do not close these findings.
2. Close Part 2 with skip test, catch-up table, checks for Part 3 and M2 box. Keep unreleased stages clearly marked.
3. Trial and publish the two workshops and A2/A3 in prerequisite order. Step 4 begins with real data and Project D. Trial stages privately before publication. Finish with full verification and independent review per the brief.
