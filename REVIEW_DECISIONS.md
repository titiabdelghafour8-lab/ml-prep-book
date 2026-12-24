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
| §3 early engineering | Accept both workshops. Revised estimates are 11 and 16 hours. Move first CI requirement to Workshop 2 so M1 needs only terminal, Git, packaging, tests and review. | Chapter 4 M1, Chapters 0 and 5, OUTLINE A. Step 3 drafts ready for independent review. A2 still gates Workshop 2. |
| §3 practical tooling | Accept one main stack with DuckDB, pandas, Parquet and versioned artifacts. Require a hand vs library check, gradient parity, checkpoint recovery and fixed-load serving comparison. | OUTLINE 9–15, 32–37 and C. Included in study and project budgets. |
| §4 difficult work and overlap | Accept delayed practice, one timed problem on a heavy week with others deferred, B as reproduction, reuse of CI, one cloud, smaller pilots and optional kernels, low-level rewrites, multiple machines and Lean. Reject cutting PPO, DPO or GRPO because of SQL flagship prerequisites. | OUTLINE 19, 26–29 and 31–38, Chapter 0. B includes reproduction in 45 hours. Four S chapters cost an estimated 60 extra. |
| §§3–5 external evidence | Accept peer review, three months of D, incident and rollback, benchmarked C, outside contributions and real feedback. A merge depends on others. Judge the response. | M1–M12, gates, PROGRESS, 75 outside hours, C maintenance inside 50. |
| §6 release bar | Accept all five checks. Require prompt-first solving, three wrong variants, isolated repair bugs, boundary checks, reproducible experiments and learner timing. Wall-clock speed alone cannot certify complexity. | CHAPTER_GUIDE and both agent instructions. Author QA is outside learner hours. Real learner observations pending. |
| §7 learner action | Accept immediate work from released files only. Run setup, baseline and Exercise 1.1. Graduation capacity unknown. | Chapter 0 and progress log. Preserve existing ticks and answers. |

## Step 1 verification

Four curriculum regressions and 305 existing tests passed. The index produced all 33 planned chapters in sequence and no local link errors. The schedule sums to 1,000 before depth work. A capacity forecast remains conditional on actual study logs. See IMPLEMENTATION_STATUS.md for commands and verification limits. The following sections record step 2.

## Step 2 working record

Accepted the missing recipes (first review 109–114). New seeded experiments replace untraceable figures. Ran all three replay commands.

### Reproductions and investigation decisions

- First review 109–114 accepted as replication gaps. Chapter 6 and solutions/ch06/INVESTIGATION now use tools/replay_part2.py 6. New medians .524/.649/1.117 and 508.78 at rank 36. Retire the unsupported 2% scaling claim. Observed 1.35519 vs 1.35272. Selected-noise MSE .52179. Chapter 7 now runs the bias comparison in place. Replay 7 gives 1.764 full, 2.654 without serial, .976 humidity effect after removal. Updated solutions/ch07/INVESTIGATION. Original unspecified random streams remain unknown.
- CH08 19–22 accepted. solutions/ch08/INVESTIGATION uses 210/238 vs 581/924 for seed 0. One known row in week four rules out the weekly precision claim. Verified 237 groups, 12 overlaps across a 14-day gap and 1,646 correct by exhaustive thresholds. exercises/ch08/investigation08 now checks every distinct cut. Restricted detector claims to the measured model.
- CH08 25–27 and 130 accepted as a need for controls and a fixed recipe. Seeds 0–2 yielded 64.68/74.53/66.20/73.95 percent for frozen, updated, excluded and matched-size. The observed 65.27 vs 67.13 on fresh groups cannot support a universal claim. Replay 8 specifies period and coin labels and grouped comparisons. Differences from earlier averages do not prove calculation errors.

### CH08 code and test decisions

- 55–57 accepted. code/ch08/ranking.py reverses ascending order and accumulates integer indicators. Previously uint8 produced AUC 0 and float labels broke cost indexing. calibration.py now states the actual exponential limits. figures_ch08.py points to §8.6. Regression in test_ch08_code.py.
- 58 accepted. solutions/ch08/ex2_auc_groups.py rescales within class before forming pair products. Two equal tiny weights previously gave NaN. 59–60 accepted. Count row encoding and fold tie sorting in the ex3 prompt. Encode observed labels before combining indices to avoid mixed uint64 promotion.
- 61 accepted. ex4_ask_a_human compares normalized costs with the global no-ask optimum. The 1e−9 change of units previously altered decisions.
- 62–64 accepted. ex5_broken_report requires five texts and both training classes. Include +infinity for the all-negative rule. Correct smoothed coefficient. Four texts gave NaN and the single negative at .707253 could not be rejected. Keep all three intended starter leaks.
- 65 accepted. ex6_no_labels now asks for fixed EM updates. One update gives .4 where maximizing .8+.8s requires 1. Explain nonidentifiability. 66 accepted. ex7_cheap_judge now specifies approximate coverage, independence and the rare-outcome failure. A constant judge is unbiased even at finite n.
- 74–81 accepted. Replayed 5/95 percentiles, absolute groups, int8 folds, integer miss costs, rounded scores, global scaling, test-label tie breaking, last tie, 50-step cap, rounded rise and merge and heapq.merge in memory. All passed the original tests. New tests target these behaviours. Percentiles use a discrete tail of probability 1/27 without mandating a random-number implementation.
- 126 accepted. challenge08 treats equal dates as contemporaneous, skips empty test folds and reports unsupported training histories. The supplied same-day case trained on zero rows before the change.

### Prior review recheck (CH08 91–105)

- 91–94 accepted. Timed 2 rescales large sums, 3 caps a rounded draw below the positive total, 4 carries a binary exponent, 5 halves large middle values first. Inputs from the report now appear in exercises/ch02–05/test_timedNN.py. Intermediate overflow is distinct from an unrepresentable final result.
- 95–96 accepted. §5.9 restricts the polar target since zero times a polynomial remains zero. Exercise 6.1 requires nonzero columns and positive penalties. ANSWERS includes the zero solution.
- 97–98 accepted as conditioning limits. The one-decomposition and no-solve constraints are instructional. Exercise 6.2 excludes leverage near one, 6.3 bounds squared norm relative to lambda. References now flag the reported inf and zero cases instead of silently returning nonsense. No grading requirement on out-of-contract inputs.
- 99–101 accepted. int8 100+110 wrapped to −46. Half each endpoint before addition and verify the partition in cart and ex2. Public boost and helper reject nonpositive penalties since empty bins can give 0/0. Clarify hand calculation and K centers vs occupied groups in Chapter 7.
- 102–103 accepted. Discarding 101 vertical contributions of 162 can leave 242/206 vs 16604/206. Updated ex5 prompt and solution. Additive jitter is not exact maximization. Updated book, ex7 solution, hint and tests including the measured 2.06e−7 fall.
- 104 accepted. With alternating labels both children have mean .5. Nonconstant zero-gain test rejects the surviving >= variant. 105 partly accepted. Sorted list insertion still shifts N(N−1)/2 entries for reversed processing of increasing times. Require an oral cost check in timed07 instead of a machine-specific speed cutoff.
- CH08 grading replay after changes rejected all 12 reported variants and each isolated Exercise 8.5 leak. Over 60 seeds with +infinity included, honest/row/share/threshold/all accuracies are .53042/.67608/.72067/.63610/.79704. Updated the rounded summary.

Updated the 60-seed means in solutions/ch08/ex5_broken_report.py.

### CH08 mathematics decisions

All locations below are in book/08-evaluation.md and solutions/ch08/ANSWERS.md unless indicated.

- 35–36 accepted. One always-positive trial gives expected F1 .5 vs population 2/3. State unbiasedness for fixed row means and measure overlap instead of assuming users recur.
- 37–38 accepted. A Binomial(100,.725) tail at 74 is .418. The preparation and group code in leaks.py actually changes tables or training rows, so attribute only part of the difference to sampling.
- 39–40 accepted. One tied pair contributes .5. Equal decisions on scores .01 and .91 need no equality between .1 and .5 cutoffs.
- 41 accepted. Distinguish occupied bins, population calibration and sampling noise. Constant .8 fills one bin with expected absolute error .01426 at N=500.
- 42–43 accepted. The two hard types give 75−62=13 out of 80. Separate diagnostic selection from the target mix. The lower bound 1.3 fails a predeclared 3-point threshold. Require new product groups.
- 44–45 accepted. Constant majority predictions survive label shuffling. Exercise 8.1 now proves both sides of the expected-count threshold and explicitly computes the reversed finite comparison .817 vs .850.
- 46–47 accepted. Alarm cost 990 can beat missing 100 at 20 each. Absolute-loss ties at .5 pay −.5 and the mixed-rate difference is 22.5 points. CH08 131 accepted as a caution, since difficulty can confound a newer benchmark.

### Part 2 and plan synchronization

The nine-question test at §5.17 has an independent solution key. Chapter 8 separates readiness for SQL from the later damaged-file assessment. M2 depends on Workshop 2 and A3 and stays open. No project stage was published. The existing approved inference amendment adds 7 essential study hours, 3 for C and 5 optional hours as an editorial estimate. This supersedes the step 1 estimate. No engine was installed or selected.

### Regression replay

- First review 9–23, 53–59 and 97–105. Replayed 36 substitutions against current code. All except the bisect implementation failed. Sorted-list insertion is covered by the explicit oral cost check. See detailed register below.
- Isolated the three intended bugs in each of 6.6, 7.4 and 8.5. All nine substitutions failed their corresponding tests. No starter repair was copied from a solution.
- Chapter 7 bias estimates now use the actual preceding draws in the chapter. The first build produced 20.82396 and 1.61702 with variance .16528 and 1.29404. Replaced approximate historical values with two-decimal results. The calibration check gave .0142605 and the honest binomial tail .417745. The revised Chapter 6 numerical guards raised the intended exceptions.

## First Astra review, line-by-line register

The line number identifies the original finding and file. Accept means the counterexample applies to the old text or code. Retain means the earlier correction already resolves it. A scope change is explicit in the prompt. Mutation checks ran against current test functions with in-memory variants. See the CH08 sections above for overlapping numerical cases.

| Line | Disposition | Evidence or distinguishing test |
|---|---|---|
| 9 | Accept, retain | Literal-space splitting invented a token. Rejected by same_words. |
| 10 | Accept, retain | closest_pair rejects both integer casts on fractional inputs. |
| 11 | Accept, retain | Negative-only windows reject a zero clamp. |
| 12 | Accept, retain | A multicharacter token is indivisible. The joined-counter variant fails. |
| 13 | Accept, fixed | Scaling by a power of two protects the 9e307 pair comparison. |
| 14 | Accept, fixed | At the smallest subnormal the draw rounded up to the total. Cap below total. |
| 15 | Accept, retain | Integer target fails fractional cumulative boundaries. |
| 16 | Accept, retain | Duplicate samples and live-object counting reject both simplifications. |
| 17 | Accept, retain | A single self-dependency rejects the off-by-one cycle check. |
| 18 | Accept, fixed | Round-trip conversion through 1e400 now preserves a finite endpoint. |
| 19 | Accept, retain | Both losing zero and truncating a fractional amount failed. |
| 20 | Accept, retain | Alphabetic and deduplicated rankings both lose the frequent late word. |
| 21 | Accept, fixed | Large positive and negative medians and subnormal pairs tested. |
| 22 | Accept, retain | Truncating inserts fails the fractional stream. |
| 23 | Accept, retain | Stringifying unlike tokens fails the edit oracle. |
| 27 | Accept, retain | The convex inequality on a segment excludes extrapolation at theta=2. |
| 28 | Accept, retain | The entropy gain at zero dominates linear changes, curvature is negative in the interior and tied logits have equal probabilities. |
| 29 | Accept, extended | Finite Muon steps approximate the target. A null singular direction stays null. |
| 35 | Accept, retain | The signed augmented rows give multipliers 1/11 and 5/11. Input-space margins 1.556 and 1.581 differ, so the homogeneous qualification matters. |
| 36 | Accept, retain | Fitting .01 times the identity returned all negative logits, despite a separator. |
| 37 | Accept, retain | Solving the reported 2-by-2 ridge system gives (0,1). Coordinatewise shrinkage would be false. |
| 38 | Accept, retain | The example gives 1+25/24. The D=2 case gives 3. The statement now refers to this experiment. |
| 39 | Accept, retain | Recomputed −4.435 on the 500-point grid, within the new −4.7 limit. |
| 40 | Accept, retain | Integer targets [2,3] on the identity yielded [1,2]. |
| 44 | Accept, clarified | With c=0 and positive noise the risk decreases. Distinguished zero noise and singular directions. |
| 45 | Accept, narrowed | The third column changes the partial residual. The task now uses only two identical nonzero columns with positive penalty. |
| 46 | Accept, narrowed | Reported leave-one-out case now raises ArithmeticError. Refit oracle covers the supported domain. |
| 47 | Accept, narrowed | Reported online case now raises ValueError. Normal-scale add/remove matches direct solves. |
| 48 | Accept, retain | An absent class has positive finite intercept derivative. The prompt requires class presence and a positive penalty. |
| 49 | Accept, retain contract | Training spread can be zero despite global variation. The task excludes that case in every fold. |
| 50 | Accept, retain | Cross-kernel evaluation includes O(MND) work for M predictions. |
| 54 | Accept, retain | Sorting strengths fails the refit oracle. |
| 55 | Accept, retain | Clearing the inverse fails reuse after emptying. |
| 56 | Accept, retain | Count minus one and ignored tolerance both fail the sweep trace. |
| 57 | Accept, retain | Squeezed output fails the single-feature case. |
| 58 | Accept, retain | Always picking index zero fails final predictions. |
| 59 | Accept, retain | Truncated losses and invalid singleton indices both fail. |
| 65 | Accept, retain | The centered two-point gain is .5 even after a 1e8 shift. |
| 66 | Accept, extended | Adjacent floats require a lower-endpoint fallback. Added int8 realized-partition checks. |
| 67 | Accept, qualified | Uncovered OOB rows are explicitly NaN under guarded division. At N=2 their probability is (.75)^B. |
| 68 | Accept, retain | Constant targets give zero total gain. Zero importance vector is documented. |
| 69 | Accept, retain | Three-vote error 27/32 can exceed 3/4. The variance argument applies to averaging under squared loss. |
| 70 | Accept, retain | With H=−4 and penalty 1 the quadratic opens down. Positive regularized curvature is necessary. |
| 71 | Accept, narrowed | Zero penalty stays valid in the nonempty hand calculation. Public histogram booster rejects it. |
| 72 | Accept, retain | Orthogonal matrices can have determinant −1. Text includes reflections. |
| 73 | Accept, retain | Gaussian differences have unbounded support. The text describes unlikely combinations. |
| 74 | Accept, retain | Changed category schemas can raise errors. The text now avoids a universal library claim. |
| 78 | Accept, retain | Mean .5 of integer inputs needs floating centers. Covered by the code suite. |
| 79 | Accept, extended | Duplicated vectors need spare codewords when distance mass vanishes. Explain empty centers. |
| 80 | Accept, clarified | Exact EM maximizes the bound. Distinguish roundoff and a modified objective. |
| 81 | Accept, retain | Equal distances and shares give equal responsibilities at every positive variance. |
| 82 | Accept, retain | Identical components remain identical. No guarantee of a local maximum remains. |
| 83 | Accept, retain | In (1,±10) the leading direction remains vertical. Dominance depends on relative scale. |
| 84 | Accept, retain | The held-out linear classifier scored 54.2% vs 99.8% on eight vs nine components. |
| 88 | Accept, retain | Constant-target guard prevents spurious tiny positive gain. |
| 89 | Accept, retain contract | Half of two rows leaves only one. The task now requires a subsample of at least two. |
| 90 | Accept, clarified | Lost directions can make projected variance arbitrarily low. Verified 1.175 instead of 80.60. |
| 91 | Accept, retain | Full Gaussian formula supplied. For diag(4,9) the density at the mean is 1/(12π). |
| 92 | Accept, fixed | Positive jitter case reproduced and covered by history values in test_ch07.py. |
| 93 | Accept, retain | −9/(3+1) differs from −3. Written answer now says lambda=0. |
| 97 | Accept, extended | Both infinite sentinel and non-strict gain rejected, including nonconstant zero gain. |
| 98 | Accept, retain | Fixed lambda and forced eight leaves each fail the nondefault settings. |
| 99 | Accept, retain | Extra patience produces one excess unsuccessful round. Rejected. |
| 100 | Accept, retain | Retaining batch copies in a list fails the memory test. |
| 101 | Accept, retain | Signed lookup cast fails on codes above 127. |
| 102 | Accept, retain | Removing the floor and freezing history each fail the independent likelihood calculation. |
| 103 | Accept, retain | Stripping whitespace changes bracket positions. Rejected. |
| 104 | Accept, retain | Early None on empty sizes misses the empty solution at total zero. Rejected. |
| 105 | Partial | Fractional finish-time test rejects truncation. Insertion passes timing. Require analysis of shifts by hand. |

## Step 2 closure

The technical register and the Chapter 8 decisions above supersede the provisional triage. All 326 tests passed. After the last coverage edit the Chapter 7 and curriculum subset passed 63 tests. OOB reporting now gives the fraction of rows with votes. The one unresolved automated distinction is the asymptotic cost of sorted-list insertion in timed07. Grade the shift count orally. Historical seeds were replaced by specified experiments. The new admission test checks separate bias and variance, ridge shrinkage, nesting, split gain, covariance, PCA, costs, tied ranks and joint group/time validation. Independent numeric checks returned 6, (2,1.8), 64, (3,3,7,7), 1.12, singular values (20,2), cost 90 and area .875 under both class mixes. Maintained all existing progress keys. No evidence yet on actual learner hours or unbuilt project stages.

## Step 3 workshop decisions, 2026-12-18

Astra revised Gemini's drafts. Claude's independent review is pending. Keep A2 and A3 separate. Neither workshop completes a student's milestone.

| Finding | Decision and evidence | Where to verify |
|---|---|---|
| A. Shared default | Accept the objection. The original function only read the dictionary. At truth 6.7 and reply 6.9%, default, 0.3 and default scored 0, 1, 0 as expected. The new patch consumes a setting. Two calls with the same dictionary now produce 1 then 0 before repair. A missing raw reply independently reduces n from 2 to 1. | w2 initializer, step 4, hints and batch probes |
| B. Empty submission | Accept. Empty modules and an empty integration test previously passed file and runtime checks. Require nonempty committed artifacts, execute installed code on new data and inspect the log. In a second process change the returned perfect count to 3 and require the student's integration test to fail. This samples one assertion. A peer still reviews the rest. | workshop_check.py, w2/probe.py and sensitivity.py |
| C. Server never started | Accept. The old fixture exited successfully before serving. Exercise the actual module at two thresholds on OS-assigned ports. Check startup, health, success, invalid input, a subsequent valid request and cleanup. Test the container separately. | w2 steps 3 and 6, probe.py |
| D. Packaging | Accept. Remove injected source paths. Build committed files in a clean temporary venv and run from outside. Use editable installs during development and rebuild for handoff. The checker executes trusted student code and may need pip downloads. | Both briefs and shared checker |
| E. Teaching | Accept. Add diagnosis before repair, a minimal HTTP example, concrete data contracts, independent derivative checks, staged hints, review evidence, oral defense and delayed retries. Remove published solved fixtures. A successful automatic run cannot certify a peer, hosted workflow, image or independent recall. | Both briefs, hints and tests |
| F. Sequence and time | Accept. Chapter 4 → W1 → M1. Chapter 8 plus A2 and W1 → W2 → A3 → M2. Preview access does not waive A2. Allow 11 and 16 hours instead of 8 each for setup, failed runs, handoff and recall. Estimated total rises by 11 to 1,021 essential and 1,111 extended. No learner timings yet. The separate research proposal retains its historical baseline. | OUTLINE, STATUS, PROGRESS, README, Chapters 4 and 8, index and curriculum tests |
| G. Numbers | Clarify. With the starter's seeded weights, the shared expression gives 0.447317, the two-by-three axis-0 mean 0.200000 and standalone clamp 0.320575. The elementwise product gives 0.329854 and its sum 0.273953. Mutation also invalidates the finite difference reference. Grade against direct derivatives. | w1 steps 1–5 and probe.py |

Verification complete for this draft. The full local suite passed 351 tests. Both trial repositories passed their installed checks. Hosted Actions, peer evidence, delayed recall, learner timings and Claude’s independent review remain open. See IMPLEMENTATION_STATUS.md for the replay record.


## Workshop 1 review by Claude, 2026-12-19

Independent reviewer: solved W1 from the brief, attacked the checker with mutants (scratch `step3/rev_w1`). Fixes and re-verification by Claude (scratch `step3/fix_w1`, evidence in `fix_w1/evidence`). "Old" means Astra's checker of 2026-12-18; "new" means the files now in `workshops/w1` and `workshops/workshop_check.py`.

| # | Location | What was wrong | Evidence | Severity | Decision | Correction | Regression check |
|---|---|---|---|---|---|---|---|
| 1 | `workshop_check.py` `check` | Installed `.[dev]` only, so a runtime dependency listed under `dev` was hidden | Reviewer repo `depdev` (numpy moved to `dev`) passed the old checker; the same change on the new starter fails: `ModuleNotFoundError: No module named 'numpy'` after `pip install .` | Serious | Accept | `pip install .` with no extras, import from outside the repository, run the probe; only then install `.[dev]` and run the tests. W2 unchanged otherwise: its probe needs no dev package; a full W2 run on a clone of the W2 reviewer's solution still passes | `test_install_without_extras_comes_before_probe`; full runs `depdev` (fails), own solution and three alternatives (pass) |
| 2 | `w1/check.py` | The student's own tests were never assessed: suites with no assertions or no tests passed | Reviewer repos `noassert` and `notests` passed the old checker | Serious | Accept | `mutants.py` builds a correct labdiff and four copies with one defect each (overwrite, mean divisor, clamp changes input, clamp slope outside). The student's `tests/` run against each copy through `PYTHONPATH` with an isolated `pytest.ini` and a guard plugin that proves which copy was imported. Must pass on the correct copy and fail on each defect; misses are named. Public interface stated in WORKSHOP.md step 5 | `test_good_suite_catches_every_defect`, `test_weak_suite_is_named` (3 cases), `test_suite_without_tests_or_outside_interface`; full runs: `noassert`, `notests`, `starter_tests` (misses mean and both clamp defects), `square_mean` (misses mean) fail; own, reviewer's ported, `alt_refactor` (dict backward, mean via sum, clamp via `where`, helper module renamed), `alt_packaging` (explicit package list, `tests/__init__.py`, conftest fixture, `pythonpath = ["src"]`) pass |
| 3 | `w1/probe.py` | Accumulation checked only at a shared leaf | Mutant `acc_leaves_only` passed the old probe | Serious | Accept | Added `y = x*x; (y + y*y).sum()` (gradient 2x(1+2x²), the §4.3 example) and `(y + tanh y).sum()` | `test_probe_rejects_wrong_engines[leaves_only-*]`; 30 random seeds: rejected 30/30 |
| 4 | `w1/init_workshop.py`, WORKSHOP.md step 2 | Bisect trivial (3 commits, message named the cause); no untestable commit, so "environment vs regression" and `git bisect skip` were only narrated; identity written into repo config | Old history | Serious (teaching) | Accept | Ten neutral commits after v0.1. Regression "Extract graph ordering into a helper" is commit 5; commit 2 "Rename gradcheck module to numcheck" cannot be collected. Bisect visits it on its second step. A careless search (every non-pass is bad) blames the rename; with `skip` it finds the regression in 4 runs. Fixed author, committer and dates in the git subprocess environment, `commit.gpgsign=false` for the fictional commits only; no local `user.*`. Brief teaches `git config --global user.name/email` and the careless-then-correct search | `test_history_is_reproducible_and_matches_the_brief` (pins HEAD `6f1be0b` quoted in the brief), `test_untestable_commit_fails_to_import`, `test_skip_finds_regression_and_careless_rule_blames_rename`; regenerated twice: identical hashes |
| 5 | WORKSHOP.md step 6 | "Clone your local repository" impossible for a remote peer | Read | Moderate | Accept | `git bundle create labdiff.bundle --all`, peer runs `git clone labdiff.bundle labdiff-peer`; `*.bundle` ignored in the starter | Done in the trial: clone has main, both branches and v0.1; regular install, import from outside, 13 tests pass |
| 6 | WORKSHOP.md step 4 | Editable vs regular install asserted, never shown; network need stated late | Read | Moderate | Accept | Second environment, regular install, add a line, predict, observe `AttributeError`, reinstall, `git restore`, observe the stale copy in the other direction. Network stated where pip first builds the package | Trial output matched each sentence |
| 7 | WORKSHOP.md step 5 | "Preserve both proposed implementations" referred to nothing | Read | Minor | Accept | "Add the teammate's method and test file by hand, exactly as written" | Reread |
| 8 | `init_workshop.py` | Repo config set a fictional identity for the learner's own commits | Old starter | Moderate | Accept | See 4 | Test asserts no local `user.name`; trial commits carried the learner's identity |
| 9 | WORKSHOP.md, §0.4 | PowerShell only; `pytest` vs `python -m pytest` unexplained | Read | Moderate | Accept | Table of bash equivalents; one paragraph in §0.4 | Reread; bash lines not executed on Linux or macOS |
| 10 | `workshop_check.py` `snapshot` | Untracked optional `debug.py` failed with "Commit your changes first" | Old `snapshot` on repo with untracked `debug.py` | Moderate | Accept | `untracked_ok` (W1 only; W2 keeps the strict rule): untracked files are listed as a warning. `AI_USE.md` required, committed, in the repository root. Missing committed files now say "X is not committed" | `test_patch_needs_src_layout_and_untracked_files_only_warn`; full runs `untracked_debug` passes with warning, `untracked_required` and `no_ai_use` fail |
| 11 | WORKSHOP.md, starter | PowerShell 5.1 `>` writes UTF-16; CRLF diffs | Ran: `SyntaxError: Non-UTF-8 code starting with '\xff'` | Moderate | Accept | Brief says how to save `debug.py` (editor or `Out-File -Encoding utf8`); starter `.gitattributes` `* text=auto eol=lf`; BOM warning kept and extended to `Out-File` | Trial: a CRLF append gave a 7-line diff; test checks `.gitattributes` |
| 12 | `probe.py` | Fixed public inputs | An engine right only when the last side is 4 passed the old probe | Moderate | Accept | New seed each run, printed, `W1_PROBE_SEED` to repeat; mean on two shapes with distinct sides and different last sides; random clamp bounds and points away from corners; oracle uses NumPy only | `test_probe_rejects_wrong_engines[mean_last_side_4-*]`, `test_probe_seed_changes_and_is_printed`; overfit engine rejected on 200/200 seeds, reference passes 200/200 |
| 13 | WORKSHOP.md | Confusions: undefined `x` in step 5, "both causes", branch for steps 3 to 5 unstated, no hint for step 3 tests | Read | Minor | Accept | Explicit `np.array` input; DIAGNOSIS.md contents listed; `fix/engine` for 2 to 4, `review/clamp` from it for 5; hint 3.3 is a question | Reread |
| 14 | WORKSHOP.md intro (found by Claude) | Prerequisite line named the rule "add, never overwrite", which gives away step 2 | Read | Minor | Accept | Removed | Reread |
| 15 | `w1/check.py` (found by Claude while fixing 2) | First draft called `write_package(work / defect)` without the defect, so every copy was correct | `test_good_suite_catches_every_defect` failed: all four "MISSED" | Serious, caught before release | Fixed | Pass the defect | Same test now passes |
| 16 | Git wording (found by Claude) | Git 2.56 prints "is the first 'bad' commit" | Ran | Minor | Accept | Brief says "until Git names the first bad commit" | Bisect test matches both spellings |

Known survivors and limits: `hashonly` (DIAGNOSIS.md with only the hash, REVIEW.md "x") still passes; the checker cannot judge notes, the review or the peer. A clamp that rebinds `self.data` to an equal copy passes and is harmless. The mutation step trusts that tests use only the stated interface; a test of behaviour the brief does not define fails on the correct copy and is reported as such.

Estimate: W1 rises from 11 to 12 hours (bisect with a skip and a careless first search, about 0.5 hour; the regular-install experiment, about 0.5 hour). Unmeasured until a learner logs time. Files that quote 11 hours or the totals that include it are listed in IMPLEMENTATION_STATUS.md; they were not edited in this review.

## Workshop 2 review by Claude, 2026-12-19

Independent reviewer (score 70/100): solved W2 from the brief and attacked the checker with mutants (scratch `step3/rev_w2`). Fixes and re-verification by Claude (scratch `step3/fix_w2`; mutant results in `fix_w2/results_A.txt`). "Old" is the checker of 2026-12-18 (copy in `fix_w2/old`); "new" is the code now in `workshops/w2` and `workshops/workshop_check.py`. Every mutant was applied to the reviewer's solution plus the new provenance fields, then run through both checkers with a real pip install. The reviewer's solution and its alternatives l1 (scorer-side fix, thread test, `--host=` CMD, `pip install -e '.[dev]'` CI), l2 (wsgiref server) and l3 (rejects unknown fields) pass the new checker.

| # | Location | What was wrong | Evidence | Severity | Decision | Correction | Regression check |
|---|---|---|---|---|---|---|---|
| 1 | `w2/check.py`, `sensitivity.py`, brief step 3 | No live test was required; the only sensitivity run changed 4 to 3. Brief said "test the actual entrypoint" but allowed an in-thread test | m04 (HTTP test deleted) old rc 0, new rc 1: lax, tolerance and stuck copies MISSED | Serious | Accept. Decision: the live test may use `make_server` in a thread or the module command in a subprocess; the brief now says so and that the thread way cannot see a `main()` that exits, which the probe covers (k02 fails old and new) | New `mutants.py`: a correct evalsvc and four copies with one defect each (loader adds %, 200 on malformed, configured tolerance ignored, every request after a 400 fails). `tests/test_integration.py` runs against each, with the student's package uninstalled and a guard plugin; `sensitivity.py` removed | `test_good_integration_tests_catch_every_defect[process, thread]`, `test_weak_integration_test_is_named` (4 cases) |
| 2 | `w2/check.py` preflight | Dockerfile and CI that cannot work passed | m06 (no install, `python evalsvc.server`) and m07 (`workflow_dispatch`, `if: false`, `|| true`, `--collect-only`) old rc 0, new rc 1 in under 1 s; n04 (`continue-on-error`) old 0, new 1 | Serious | Accept | CI: push or pull_request trigger, no `|| true`, `continue-on-error` or `if: false`, a project install that provides pytest, then a pytest step (block `run: |` allowed). Dockerfile: one stage, WORKDIR, COPY of pyproject, README and src (or `.`) before a RUN that pip-installs the project, CMD/ENTRYPOINT running `python -m evalsvc.server` with `--host 0.0.0.0` (exec or shell; shell form warns about PID 1). Prints "Docker and CI files were inspected, not executed." Optional `--docker`: build, run on a random loopback port, probe `/health` and a 400, remove the container by ID and the image by the checker's own unique tag (so an identical image the student tagged survives); skipped with a message when `docker info` fails | 22 preflight cases in `test_check.py`; `test_docker_is_optional_and_cleans_up` (fake docker). Real Docker unverified: daemon not running on this PC |
| 3 | `probe.py` | Validation gaps | Reviewer's lax server; m05 old rc 0, new rc 1 (`answer` 6.5 as a number got 200) | Serious | Accept | Probe sends a numeric answer, unknown and missing `type`, a JSON string, and raw-socket requests with Content-Length 0, -1, `abc`, empty and 65,537 (padded valid body, so a lax server answers 200 instead of hanging); 400 required (a reset before the reply is accepted for the oversize case) | `test_http_probe_catches` (7 cases) |
| 4 | `probe.py`, brief | Probe sent an undocumented `question` field | l3 old rc 1 (`400 unexpected fields`), new rc 0 | Moderate | Accept | Probe sends only documented fields. Brief: extra fields may be ignored or rejected, state which in README | `test_http_probe_passes_on_reference_and_strict_server` |
| 5 | Brief steps 2, 3, 6 | PS 5.1 writes a BOM; no way to read a 400 in PS; no bash | Ran in PS 5.1: `Out-File -Encoding utf8` then `json.loads` gives `Unexpected UTF-8 BOM`; `[IO.File]::WriteAllText` file starts with `{` | Moderate | Accept: give no-BOM commands; `utf-8-sig` optional, checker never sends a BOM | BOM failure shown first, then `WriteAllText((Join-Path $repo ...))` (.NET ignores `Set-Location`), `try {...} catch { $_.Exception.Response.StatusCode.value__ }`, bash/curl table | Trial: pair gave `correct False`, bad body printed `400` in PS 5.1 |
| 6 | `probe.py`, brief step 2 | Config errors and defaults never probed | m01 (silent fallback, default 0.5) old 0, new 1; m08 (server default 1.0, port 0) old 0, new 1; n03 (`true` accepted) old 0, new 1 | Serious | Accept. Rules stated: exactly one key, number not bool, finite, at least 0, integers allowed; unknown or missing key is an error; given file must be valid | Probe: missing file, `{`, NaN, Infinity, negative, `true`, `"0.1"`, unknown key, `{}`, list; `run_eval` without config pinned to 0.1 by truths 6.62 and 6.5; server without `--config` pinned by 6.58 and 6.7; server with invalid config must exit non-zero; default port 8000 checked when free | `test_pipeline_probes_catch` (9 faults), `test_server_that_exits_or_accepts_bad_config` |
| 7 | `probe.py` | Caller dicts mutated, texts in logs, swallowed errors, `str` paths | m03 old 0/new 1; m02 old 0/new 1 (`'Index in Fes?'`); m09 old 0/new 1; n01 old 0/new 1 | Serious | Accept | Deep-compare pairs after batch; batch must raise on a question without `answer`; all `evalsvc` log text scanned for question texts, `Answer:` and `not available`, every message must be JSON; `run_eval` called with `str` and `Path` | `test_batch_probe_catches` (3), `test_pipeline_probes_catch[leak, text log, str path]` |
| 8 | `workshop_check.py`, `probe.py` | `taskkill /T /F` on a PID; venv launcher children survive | Reviewer `launcher_kill.py` | Serious | Accept | `ProcessTree`: on Windows the child is created suspended, put in a Job Object (kill on close) and resumed; elsewhere a new process group. Kill by job/group only, never by name or port | `test_tree_kill_reaches_the_grandchild` |
| 9 | `workshop_check.py` | Leaked student servers crashed the checker and stayed running | m10, m11 old: `WinError 5 Access is denied ... python.exe`, and 12 server trees were left running (stopped by PID afterwards); new: "Your code left 4 process(es) running ... The checker stopped them" | Serious | Accept | After each command, remaining job members are reported and stopped; temp dirs use `ignore_cleanup_errors=True` | `test_leftover_processes_are_reported_and_stopped`, `test_integration_test_that_leaks_a_server` |
| 10 | `workshop_check.run_code` | Timeout did not hold when a grandchild kept the pipe | `timeout_hang.py`: old still blocked after 20 s (killed by the outer timeout); new `TimeoutExpired after 3.0s` | Serious | Accept | Output goes to temp files; on timeout the whole tree is stopped | `test_timeout_holds_when_a_grandchild_keeps_the_output` |
| 11 | `test_check.py`, brief | No positive control; manual items unstated; network need unstated | Read | Moderate | Accept | End-to-end control on a full correct repository (real git, snapshot, probe, tests, sensitivity, leak checks; only pip replaced by a copy so it runs offline, about 15 s). Mechanical checks added: sample, runner and original tests unchanged, merge commit on main. Brief lists what is checked by people (review, CI_FAILURE.md, peer, hosted CI, Docker unless `--docker`) and says pip needs network | `test_positive_control_full_repository`, `test_mechanical_checks`, `test_preflight_says_nothing_was_executed` |
| 12 | Brief, `init_workshop.py` | Student-facing faults | Read; trial | Moderate | Accept | Step 1 calls `run_eval('data/sample.jsonl')` (works before and after step 2); hand-made files live in `examples/` and are committed, `git status` must be empty; reader-thread deadline taught as hint 3.2; Docker Desktop/WSL 2 listed with 1 hour; no `COPY data`; exec-form CMD plus SIGTERM handler explained (`--init` mentioned); starter identity and date via environment, `.gitattributes` instead of repo config, hash `b86e8e9` stated | `test_starter_is_reproducible_and_matches_the_brief` (two builds, no local `user.name`), `test_starter_reports_three_of_four` |
| 13 | Brief step 2, `probe.py` | No provenance for A3 and M2 | n02 (no `data_sha256`) old 0, new 1 | Moderate | Accept | Summary must carry `data_sha256`, `config_path`, `model` "mock", `mode`, `git_rev` (40 hex or null); one short paragraph says why. Model-call timeouts and retries named and deferred to A3 (the mock cannot hang) | `test_pipeline_probes_catch[no hash]` |
| 14 | `probe.py` (found by Claude) | A server that printed its port and exited failed with a bare `ConnectionRefusedError` | k02 new run | Minor | Fixed | Message "The server printed its port and then exited. It must keep serving." | k02 rerun |

Estimate: 16 hours rises to 19 (1 hour Docker Desktop with WSL 2 before starting; step 2 from 2.5 to 3 for the config rules and provenance; step 3 from 3.5 to 5, inside the reviewer's 4 to 6, for the stricter validation, the length rules and the deadline thread). Unmeasured until a learner logs time. Not propagated: see IMPLEMENTATION_STATUS.md.

Known limits: the checker trusts that `tests/test_integration.py` uses only `run_eval`, `make_server` and the command. A student test that starts the server with `-I` fails on the correct copy, with a message. Process-group handling on Linux and macOS was written but not run. The CI and Dockerfile preflight reads simple recipes, not all YAML or Dockerfile syntax. Real Docker builds, `docker stop` timing and the PID 1 statement were not run here (daemon not running); the PID 1 behaviour is taken from Docker's `--init` documentation.

## A3 review by an independent reviewer, 2026-12-22 (80/100)

Report kept outside the repository (session scratch, `a3_review.md`). Accepted and fixed:
- Checker: Git now required (also for a project inside a subfolder of a repository); the plan's last commit must precede the first sealed answer (`at` in the raw files) and the commit adding them; the sealed file must have exactly one commit, before the plan; the look log may only grow across commits; exact repeated looks are checks; a sealed look must cover the whole sealed set; raw sealed files must match the results, use the plan's version alone, and be the only sealed raw files; results must follow the sealed file's order; `expected_slice` (a sealed type), `fix_in_words` and `interrupted_runs` required; the decision uses the recomputed low end. New versions tried on development after the sealed result are allowed (they may not meet this sealed set).
- Brief: invented headline sentence no longer mirrors the trial; Rule 4 separates looks from checks; Step 1 says where the disagreement rate comes from; stage-2 version names kept; raw file names and fields given; `sealed` block wording; format fixes may add a parser; laptop 5 to 6 hours; question 3 no longer refers to a next stage; the fix example no longer gives away the trial's fix.
- Trial: ceiling 1.5 points (the plan's 2 counted a wrong cell); "at least 4 of 12"; the server updated during the harder development run; the sealed disagreement rate (5.5% against 3.5% planned) added as a lesson.
Not changed: a resumed run named in `interrupted_runs` is not checked against a log (no log format is prescribed); N instead of N−1 at N = 600 is not detectable and needs no fix; hint 5.2 and question 2 stay, as general cases of slice against total.

## Chapter 9 review by an independent reviewer, 2026-12-22 (84/100)

Every finding was reproduced before the fix. Report kept outside the repository (session scratch, `rev09_report.md`).
- **Wrong, fixed.** Section 9.7 "change the future" only added versions 99 months later, so a query that reads one month too far passed with 0 series moved although it lowers the error by 31%. The section now shows this leak pass the first test, then removes the future (`DELETE ... published > :now`), which catches all three. ANSWERS 9.7 and question 6 changed. The tests of exercise 9.4 caught an origin + 1 leak already.
- **Wrong, fixed.** The challenge's step limit rejected a correct query and the starter stated no cost: now 5,000 rows.
- **Wrong, fixed.** PostgreSQL accepts a column outside `GROUP BY` when the group is the table's primary key.
- **Medium, fixed.** The reference of 9.8 read `0.5` as 0 and 5 and ignored constants of the schema. Two regressions added; 8 seeds find all 15 differences.
- **Confusing, fixed.** Parameters, correlated inner queries, `UNION ALL`, `SELECT DISTINCT` for copies, joins on `<=` (hint).
- **Minor, fixed.** Aggregates and NULL, what `with bank:` rolls back, skip-scan after `ANALYZE`, lowercase `create index`. The clock cannot separate O(sqrt N) from O(log N) in `RangeSums`: the text asks for the cost out loud.

## Part 3 review by Astra, 2026-12-23 (Chapter 10 80/100, Chapter 11 82/100, Project D and gate 76/100, provisional)

All 11 findings were reproduced (finding 1 by reading the code first, then by a test) and accepted. Each one has a regression test, except the two that only concern text.

| Finding | Decision and change |
|---|---|
| 1. A forecast for no planned city passed D3 | Fixed. The run needs a row for every place and code of the plan that has a value by then. STAGE3 says so. Four tests with fresh hashes: a city, a good, one series, only the country |
| 2. Unit changes invented and missed | Fixed, and the task was ambiguous: "wrong by any factor" allows two explanations of one series. Now a wrong value is wrong by a factor of 4 or more, which makes the answer unique. New solution from neighbouring steps. Both examples and their mirror images are tests, and random steps go up to a factor of 1.98. Hints rewritten |
| 3. Unsigned integers wrap in 11.4 | Fixed, with tests for `uint8` and `int8` |
| 4. An empty training column broke the export in 11.6 | Fixed: names, fills and weights follow the columns that the imputer kept. Tested for the first and a middle column, with an unseen kind |
| 5. The gate accepted changed input files | Fixed: header and rows of all four files are compared. Three tests |
| 6. One part with a key twice was never compacted | Fixed in the solution, the brief and the tests, with kills at every step and a third call without changes |
| 7. The answer key took the median for constant | Fixed in question 5, its answer (with the counterexample), Section 10.5 and the answers of Chapter 10. The alarm has a threshold now |
| 8. Week 0 with unsigned origins in 11.2 | Fixed, also for empty input |
| 9. Reversed or mixed ends of an interval | Fixed: low may not be above high, and both ends must fit the same method |
| 10. A `#` in a path opened another database | Fixed with `as_uri()` in Section 9.9. The test checks the file that was opened and the refusal to write |
| 11. The limit of 10.2 was impossible for short lists | Fixed: 20 bytes on top of each limit |
| Unsure: baseline without error in 11.4 | Clarified: on every date the baseline has some error |

The old solutions were run against the new tests: all are caught. Not covered by this review, in its own words: every derivation, every exercise solved blind, every figure, every source, a learner's time.

**Recheck by Astra, 2026-12-23.** Two minor cases were left, both reproduced and fixed with tests:
- 10.3 overflowed for values such as 1e-300 and 1e300: the solution now subtracts logarithms and never divides.
- 11.4 lost integers above 2**53, so a gain of 50% was reported as 100%: integer errors are computed exactly, also for a mix of signed and unsigned types.

## Part 4 review by Astra, 2026-12-24 (Chapter 12 89/100, 13 82/100, 14 90/100, 15 83/100, 16 86/100)

A second review, of version acc9c28. All 21 findings were reproduced and accepted. Every corrected solution has a test that the old one fails (for finding 6 only the brief changed, for finding 7 only the text).

| Finding | Decision and change |
|---|---|
| 1. A loss equal to the entropy does not prove that the input is ignored | Fixed in Section 15.2, question 10 of the Part 4 test, 15.1 (c), 15.7 (1) and the spoken answers. New experiment `code/ch15/uses_input.py`: with shuffled inputs the healthy model goes from 1.78 to 4.9, the two broken ones stay at 2.931. The counterexample is a test |
| 2. The shape does not decide whether `reshape` copies | Fixed: question 4 gives the tensor and asks if the shape is enough |
| 3. The size of the signal needs random, centred weights | Fixed in question 7 and its answer, with the counterexample |
| 4. The border of the convolution was missing in question 13 | Fixed: stride, border and biases are given. The other layout is accepted for earlier attempts |
| 5. Small number types in 12.2 | Fixed, tested with `float16` and `int8` |
| 6. The best share of two almost equal models | The brief promised too much. Now: any share within 1e-12 of the smallest loss is right |
| 7. Cost of the suggestions in timed coding 12 | Fixed in the solution: sorting and L(L+1)/2 copied letters |
| 8, 9. The evaluation needed a parameter, and overflowed with 16 bits | Fixed, with tests for no parameters, buffers only, 16 bits, and 64 bits that stay 64 bits |
| 10. One large step from small batches is not always possible | Fixed in the brief, the table and the spoken answer: each example alone, no random numbers, no changing state |
| 11. The step monitor said 0 for a step of 50% | Fixed: 64 bits. Four number types and sizes tested |
| 12, 13. Models that change their input in place | Fixed in 15.2 and 15.8. The same mistake was in 15.4 (not in the review) and is fixed too |
| 14. The group loss changed for very short vectors | Fixed. Tested from 1e-30 to 1e25, with gradients |
| 15. `0[...]` with an enormous inside | Fixed: a part that is repeated 0 times is skipped |
| 16. Three checks looked for words | Fixed with `exercises/used.py`, which reads the calls and has its own tests. Also used in 2.4 and Challenge 13, which had the same weakness |
| 17. Registered, trained, moved, saved: four different things | Fixed in Section 13.4 |
| 18. 255 opponents is an upper limit | Fixed in Section 16.8, the investigation and its replay |
| 19. A kernel of 1 never ends | Fixed: `ValueError`. The test stops an endless loop |
| 20. A loss of 3.4 does not prove that the weights were not loaded | Fixed in 13.7 (4): names first, then the raw scores of one batch |
| 21. The plan for the number of runs promises too much for 2 or 3 pairs | Fixed in Section 15.8 with a simulation (71%, 74%, and 79% for 15 pairs), and in the brief |

After the changes: 1,106 tests pass, and all 84 blank exercises of Chapters 12 to 16 fail.

Not covered, in its own words: every exercise solved blind, every derivation, every source and figure, three wrong answers for every exercise, the trainings on the GPU, a clean installation, a learner's time.
