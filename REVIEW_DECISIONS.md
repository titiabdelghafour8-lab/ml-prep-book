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
