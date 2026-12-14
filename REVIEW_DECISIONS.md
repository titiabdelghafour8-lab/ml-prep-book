# Review decisions

See IMPLEMENTATION_STATUS.md for execution. Line numbers below refer to the unchanged reports in ../ml-prep-book-review. A decision about scope does not certify a fix.

## Initial dispositions

- Curriculum §§1–7. Accept the scheduling conflict. Two 15-hour chapter weeks plus 10–12 project hours would require 40–42 hours before M1. Reject the proposed 44-week ceiling and cuts for that ceiling under the approved plan. Separate study, build, external work and reserve.
- REVIEW_ASTRA.md and REVIEW_ASTRA_CH08.md. Retain both as technical evidence. The second report challenges several earlier fixes. Recheck claims against current sources before closing individual items. No blanket acceptance based on a green suite.

## Curriculum review, step 1

| Recommendation | Disposition and cost | Location and check |
|---|---|---|
| §§1,7 calendar and first two weeks | Accept separate budgets, measured pace and flexible exam/catch-up weeks. Reject a fixed finish date. Setup 5 plus Chapter 1 study 15 plus Chapter 2 start 10 fits the first example fortnight. | Chapter 0, PROGRESS and OUTLINE. A1 steps independently sum to 11.5–12.5 hours. Allow 13, track the delayed rewrite. |
| §2 prediction project and §5 practical test | Accept D, separate batch decision and baseline defense. Modify next-month horizon to a release-aware pilot. The approved plan's preliminary snapshot cannot establish historic availability. Budget 35 build hours, 6 for operation and 90 minutes inside checks. | OUTLINE Part 3, STATUS, progress operating log. Audit source rights, vintages and an additional messy input in step 4. No project registration yet. |
| §3 early engineering | Accept both 8-hour workshops. Move first CI requirement to Workshop 2 so M1 needs only terminal, Git, packaging, tests and review. | Chapter 4 M1, Chapters 0 and 5, OUTLINE A. Delivery deferred to step 3. |
| §3 practical tooling | Accept one main stack with DuckDB, pandas, Parquet and versioned artifacts. Require a hand vs library check, gradient parity, checkpoint recovery and fixed-load serving comparison. | OUTLINE 9–15, 32–37 and C. Included in study and project budgets. |
| §4 difficult work and overlap | Accept delayed practice, one timed problem on a heavy week with others deferred, B as reproduction, reuse of CI, one cloud, smaller pilots and optional kernels, low-level rewrites, multiple machines and Lean. Reject cutting PPO, DPO or GRPO because of SQL flagship prerequisites. | OUTLINE 19, 26–29 and 31–38, Chapter 0. B includes reproduction in 45 hours. Four S chapters cost an estimated 60 extra. |
| §§3–5 external evidence | Accept peer review, three months of D, incident and rollback, benchmarked C, outside contributions and real feedback. A merge depends on others. Judge the response. | M1–M12, gates, PROGRESS, 75 outside hours, C maintenance inside 50. |
| §6 release bar | Accept all five checks. Require prompt-first solving, three wrong variants, isolated repair bugs, boundary checks, reproducible experiments and learner timing. Wall-clock speed alone cannot certify complexity. | CHAPTER_GUIDE and both agent instructions. Author QA is outside learner hours. Real learner observations pending. |
| §7 learner action | Accept immediate work from released files only. Run setup, baseline and Exercise 1.1. Graduation capacity unknown. | Chapter 0 and progress log. Preserve existing ticks and answers. |

## Technical queue for step 2

The line ranges below identify each source finding before renumbering. Verification from Astra is evidence for triage. Reproduce individually and replace open status with disposition, source path, reason, regression and command. Do not infer correctness from the build.

| Report and lines | Scope | Status |
|---|---|---|
| REVIEW_ASTRA 9–23, 27–29 | Timed 1–5 and §5.9 | Check f563346 against each mutation. Cross-check CH08 91–95 on ranges and null directions. |
| REVIEW_ASTRA 35–59 | Linear model claims, solutions and grading | Check f563346 and the three remaining contracts at CH08 96–98. |
| REVIEW_ASTRA 65–105 | Trees, ensembles, clustering, exercises and graders | Check f563346 and CH08 99–105 including both surviving test variants. |
| REVIEW_ASTRA 109–114 | Four uncertain replication recipes | Open. Reconstruct deterministic runs. |
| REVIEW_ASTRA_CH08 19–27,130–131 | Investigation and newer benchmark control | Open. Compare pooled and weekly denominators, latent vs inferred groups and matched controls. |
| REVIEW_ASTRA_CH08 35–47 | Evaluation claims, teaching and written answers | Open. Recompute each boundary and ratio independently. |
| REVIEW_ASTRA_CH08 55–66 | Ranking, calibration, figures and exercise contracts | Open. Reproduce dtype, scale, small-sample and convergence cases. |
| REVIEW_ASTRA_CH08 74–81,126 | Passing incorrect solutions and stream challenge | Open. Replay mutations and test all original leaks separately. |

## Step 1 verification

Four curriculum regressions and 305 existing tests passed. The index produced all 33 planned chapters in sequence and no local link errors. The schedule sums to 1,000 before depth work. A capacity forecast remains conditional on actual study logs. See IMPLEMENTATION_STATUS.md for commands and verification limits. Technical items above remain open for step 2.
