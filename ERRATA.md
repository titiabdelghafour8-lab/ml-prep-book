# Errata

Found a mistake? Add a line: date, section, what is wrong, and your evidence.

## Corrected on 2026-12-13, after a full review of Part 1
| Where | It said | Correct |
|---|---|---|
| 4, out loud 5 | divide each small loss by the number of batches | only when all batches have the same size. Otherwise weight each one by its share of the examples |
| Solution 1.2 | same strides as NumPy on axes of length 1 | they differed. The solution now agrees, and the tests accept any value there |
| Solution 2.2 | works for any directions | it crashed when they were integers |
| Solution 3.6 | handles padding | it returned `nan` when padding held probability 0. This is now the fourth bug to find |
| Exercise 3.5 | the grouped interval is honest | it needs many groups, none dominant. With a few large ones it covers about 89%, not 95% |
| 5.15 | the contest can be won with the chapter | it needed methods the chapter did not teach. Section 5.9 now has them |

The tests of 2.4 and 3.5 accepted some wrong solutions. If you solved them before this date, run them again.

## Corrected on 2026-12-12, after a second review of the math in chapters 1 to 5
| Where | It said | Correct |
|---|---|---|
| 1.7 | 50 blocks of rows are enough for 50,000 x 50,000 pairs | each block would need 40 GB. Use blocks of 50 rows (2 GB) |
| 1, out loud 5 | subtracting a mean from `uint8` wraps around | only integer arithmetic does. A mean is a float |
| 3.10 | perplexity depends on bits or nats | it does not. Only the cross-entropy does |
| Solution 3.5 | the error in the sample mean was "negligible" | it is the quantity being estimated. The derivation was rewritten |
| 3, out loud 5 | standard error 1.3 points | 1.2 |
| 5.3 | SGD's cloud has a *size* proportional to the rate | its *variance* is |
| 5.4, 5.10 | adding momentum requires a rate 10 times smaller, or training diverges | that keeps the same effective step. On a bowl, momentum raises the stability limit |
| 5.9 | a minimum needs all eigenvalues positive | none may be negative |
| Solution 5.4 | forgetting Adam's `t` makes the first steps too large | it makes them up to 7 times too small |

About 20 statements also received a missing condition, for example finite variance for the central limit theorem.


## Revision of 2026-12-14

- Timed 2–5. Extreme finite numbers could overflow pair comparisons, select a zero-weight item, overflow a conversion path or overflow a median. Rerun the timed tests. Explain sorted-list insertion costs separately in timed 7.
- §5.9 and Chapter 6. Zero singular directions stay zero. The duplicate-column exercise now specifies nonzero inputs. Exercises 6.2 and 6.3 state the scale limits of their formulas. Simulations now have replay commands.
- Chapter 7. Narrow integer midpoints could create an empty child. Histogram boosting requires a positive leaf penalty. Centers can be empty, streaming PCA can lose substantial variance and the jittered mixture update can lower likelihood.
- Chapter 8. A sample can exceed population accuracy. F1 of expected counts differs from expected sample F1. Count half of tied pairs in AUC and use occupied bins for calibration. Compare changes on a fixed mix and distinguish diagnostic questions.
- Exercises 8.2–8.7 and the challenge. Rerun the strengthened tests. The repaired evaluation must allow no positives and must ignore test labels even when validation scores tie. The mixing proportions are finite EM iterates and judge intervals are approximate. The router investigation now shows weekly denominators and size-matched controls.
