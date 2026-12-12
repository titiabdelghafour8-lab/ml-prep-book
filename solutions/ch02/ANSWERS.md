# Answers for chapter 2

## Exercise 2.1
A^T A = [[5, 3], [3, 5]], with eigenvalues 8 for (1, 1)/sqrt(2) and 2 for (1, -1)/sqrt(2).

- sigma_1 = 2 sqrt(2), about 2.83, and sigma_2 = sqrt(2), about 1.41. The condition number is 2.
- u_1 = A v_1 / sigma_1 = (1, 0) and u_2 = A v_2 / sigma_2 = (0, -1).
- Closest rank-1 matrix: sigma_1 u_1 v_1^T = [[2, 2], [0, 0]]. Its error is sigma_2.

The signs of a pair (u_i, v_i) may both be flipped.

## Explain it out loud
1. **Normal equations.** The reachable points X w form a subspace. At the closest one to y, the residual is
   orthogonal to that subspace, otherwise moving inside it would reduce the distance. Orthogonal to
   every column of X means X^T (y - X w) = 0.
2. **SVD.** Every matrix is a rotation or reflection, a stretch along the axes, and another rotation or
   reflection. The unit circle becomes an ellipse: the sigma_i are its half-axes, the u_i their directions,
   and the v_i the inputs that land there.
3. **Link.** X = U S V^T gives X^T X = V S^2 V^T. The right singular vectors are eigenvectors of X^T X, and its
   eigenvalues are the squared singular values. Computing the SVD of X is more accurate than forming X^T X.
4. **Condition number.** The ratio of the largest to the smallest singular value. It bounds how much a relative
   error in the data can grow in the solution. Examples: regression on nearly identical features, and
   gradient descent, which needs many more steps when the curvature differs a lot between directions.
5. **Cosine 0.2.** It depends on the dimension, and on how the embeddings are distributed. Random directions in
   D = 1000 have a typical cosine of 0.03, so 0.2 would stand out. But real embeddings often share a common
   direction, which raises every cosine. Compare with the cosines of random pairs from the same data.
6. **LoRA.** It trains two factors with k (M + N) numbers instead of M N, so gradients and optimizer state are
   small too. It assumes that the *change* needed for the task is close to low rank, not that the weights are.
7. **Huge opposite weights.** Two features are nearly the same, so only the sum of their weights is
   determined by the data, and noise decides the rest. Options: drop or merge one feature, add ridge
   regularization, or collect data where the two differ. Predictions may still be fine. Do not interpret
   the weights.
