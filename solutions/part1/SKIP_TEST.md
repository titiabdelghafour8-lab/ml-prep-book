# Part 1 test: answers

**Chapter 1**
1. **666.** The slice `a[:, ::2]` is a view, so 6 elements gain 100: 66 + 600. `a[[0, 2]]` is a copy, so setting it to 0
   does not change `a`.
2. With (8, 5) it raises an error: (8, 5) and (8,) do not line up. With (5, 5) it runs, and divides column j by the sum of
   *row* j, which is wrong. Correct: `x / x.sum(axis=1, keepdims=True)`.
3. 300 - 256 = **44**. And **16,777,216**: above 2^24, `float32` can no longer represent every integer.

**Chapter 2**

4. w = (1 * 1 + 2 * 3) / (1 + 4) = **1.4**. Residuals: 1 - 1.4 = -0.4 and 3 - 2.8 = 0.2. Check: 1 * (-0.4) + 2 * 0.2 = 0.
5. Singular values **3 and 2**, condition number **1.5**, closest rank-1 matrix [[0, 3], [0, 0]].
6. The normal equations square it: 10^10. `float32` has about 7 digits, so expect **none**. `lstsq` in `float64`: about 16 - 5 = **11**.

**Chapter 3**

7. 0.1 * 0.9 = 0.09 against 0.9 * 0.1 = 0.09: **50%**.
8. Cross-entropy: 1/2 * 3 + 1/2 * 0.19 = **1.6 bits**. The entropy is 1 bit, so KL is about **0.6 bits**.
9. The difference is 12 / 400 = 3 points. Its variance per question is 48/400 - 0.03^2 = 0.119, so the standard error is
   sqrt(0.119 / 400) = 1.7 points. The interval is about **[-0.4, +6.4] points**. It contains 0: not shown.

**Chapter 4**

10. s = ab + a = 8 and L = 64. The adjoint of s is 2s = 16. Then **dL/da = 16 (b + 1) = 64** and **dL/db = 16 a = 32**.
11. Predicted minus true: **(0.7, -0.8, 0.1)**.
12. X_bar = Y_bar W^T and W_bar = X^T Y_bar. There is one output (the loss) and millions of inputs: one backward pass gives
    all derivatives, while forward mode needs one pass per input.

**Chapter 5**

13. Largest: 2 / 50 = **0.04** (strictly below). Best: 2 / 52 = **0.0385**. Factor: (25 - 1) / (25 + 1) = **0.92**.
14. **(-0.01, +0.01)**: the rate times the sign, against the gradient, whatever its size.
15. (2x, 6y) = lambda (1, 1), so x = 3y. With x + y = 4: **x = 3, y = 1**, and lambda = 6.
