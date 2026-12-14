# Part 2 test answers

Use the questions at the end of Chapter 5. Award a point only if the reasoning and every requested answer are present. Keep both attempts in PROGRESS.md.

## Chapter 6

1. Mean prediction 4. Squared bias (4 − 3)² = 1. Variance ((2 − 4)² + (6 − 4)²)/2 = 4. Independent noise adds 1, so the test error is **6**. Check directly by averaging 1 and 9 and adding 1. Review §6.2.
2. With squared length a and least-squares coefficient b, the derivative is a(w − b) + w. Thus w = ab/(a + 1). The weights are **2 and 1.8**. The loss changes less in the shorter direction so the same penalty shrinks it more. Review §6.4.
3. Reserve independent outer test rows. For each inner split learn scaling and feature selection on inner training rows alone. Pick the penalty using only inner validation results. Refit the whole procedure on the outer training set and evaluate once on its held-out rows. Pool outer held-out losses if repeating this in folds. The winning validation score is optimistic. Review §§6.6 and 8.2. A single untouched test set also suffices.

## Chapter 7

4. Mean 5 gives squared error 25 + 9 + 9 + 25 = 68. Child means 1 and 9 give error 4, a **64** reduction. Residual means −4 and 4 give updated predictions **3, 3, 7, 7**. Half-squared loss would report gain 32. Review §§7.2 and 7.4.
5. The sum has 25 variance terms of 4 and 25 × 24 covariance terms of 1. Divide by 625 to get **1.12**. The limit is **1**. Averaging leaves shared variation and does not correct a common bias. Review §7.3.
6. Centering changes nothing. The covariance is diagonal with entries 100 and 1. The horizontal direction wins, with either sign. Both projected values have one label of each kind, so best accuracy is **50%** under equal sampling. Review §7.9.

## Chapter 8

7. Predict yes when 1 − p ≤ 9p, or **p ≥ 0.1**. Either action is optimal at equality. Always saying no gets 990/1,000 = **99%** and costs **90** in total. Review §§8.4–8.5.
8. The first positive wins twice. The second wins once and ties once. Area **3.5/4 = 0.875**. Repetition multiplies both pair counts by ten. Precision falls from **2/3 to 2/12**. Review §8.4.
9. Simulate the prediction date. Use only earlier, already available features and labels. Keep the next month's new products out of training entirely. Verify disjoint product IDs and that perturbing later data leaves earlier features unchanged. Bootstrap whole independent products with all their rows. This gives uncertainty conditional on the month. To assess month-to-month variation, repeat at several origins and account for dependence. Review §§8.2–8.3 and Exercise 8.2.

With three points on a chapter, also pass its delayed challenge before skipping the text. Always do the investigation. With two points revisit the missed material and solve the exercises. Otherwise study the chapter in order.
