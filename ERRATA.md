# Errata

Found a mistake? Add a line: date, section, what is wrong, and your evidence.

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
