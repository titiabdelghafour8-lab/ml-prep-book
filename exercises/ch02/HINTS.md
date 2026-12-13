# Hints for chapter 2

Read one hint, then try again for at least ten minutes.

## 2.1 SVD by hand
1. Start with the eigenvalues of A^T A. Both eigenvectors have the form (1, 1) or (1, -1), scaled.
2. u_i = A v_i / sigma_i. The closest rank-1 matrix is sigma_1 u_1 v_1^T.

## 2.2 Remove directions
1. Subtracting the directions one after the other fails. Try it with (1, 0) and (1, 1).
2. You need an orthonormal basis of their span. Which decomposition gives one?
3. Dependent directions produce singular values near 0. Drop those, with a tolerance relative to the largest.

## 2.3 Top eigenpairs
1. Find the first one with power iteration, then search among vectors orthogonal to it.
2. Project out what you have found at every step, not only at the start.
3. The eigenvalue has a sign. The length of A v does not.

## 2.4 Householder
1. H = I - 2 v v^T with |v| = 1. To send a to a multiple of e1, take v proportional to a + s |a| e1 with s = +1 or -1.
2. Choose s to be the sign of a[0], so that nothing cancels. Never build H: apply it as a - 2 v (v^T a).
3. After step j, only rows j and below change. At the end, solve from the last unknown to the first.

## 2.5 Ridge path
1. Replace X by U S V^T in (X^T X + lambda I) w = X^T y.
2. What does each coordinate of V^T w equal? Section 2.7 has the formula.
3. Compute U^T y once, then broadcast over the lambdas.

## 2.6 Broken compressor
1. Print the eigenvalues in the order in which they arrive.
2. Check whether cov @ directions[0] is a multiple of directions[0].
3. Try data whose mean is far from 0.

## 2.7 Conjugate gradient
1. Solving A x = b is the same as minimizing 1/2 x^T A x - b^T x. The negative gradient is the residual r.
2. Along a direction p, the best step is (r^T r) / (p^T A p).
3. New direction: the new residual plus (new r^T r / old r^T r) times the old direction.

## Timed coding
1. `closest_pair`: Start with the smallest and the largest. If the sum is too small, which of the two can never be useful again?
2. `sliding_max`: When a new value arrives, which older values can never be a maximum again? Keep the others in a deque.
3. `shortest_span`: Move the right end until the span is complete, then move the left end until it is not. Count what is missing.

## Stream challenge
1. Fix V. Which rows of V matter for user i? Only those of the films that user i rated.
2. Solve (F^T F + reg I) u_i = F^T r_i for each user, where F holds those rows.
3. For the films, call the same function on the transposed table.
