# Answers for chapter 7

## Exercise 7.1
(a) Wrong answers: split A makes 10 + 10 = 20, split B makes 20 + 0 = 20. A tie. Gini, with 2 p (1 - p) for two classes: A gives 2 x 0.25 x 0.75
= 0.375 on both sides. B gives 2 x (1/3) x (2/3) = 0.444 on 60 of the 80 rows and 0 on the others, so 0.333 on average. Entropy in nats:
0.562 for A, and 0.75 x 0.637 = 0.477 for B. Both prefer B. B has finished with 20 rows, and the next splits can work on the rest. The
share of wrong answers does not see this, because it changes in a straight line until the majority changes. Gini and entropy are curved, so
every split that changes the shares has a positive gain.

(b) The variance is 1 + 3/B, and its limit is 1. 3/B <= 0.05 needs B >= 60. The other setting has the limit 0.125 x 6 = 0.75. It saves
0.25 of variance and costs 0.4 of squared bias, so with many trees it is worse.

(c) A piece of length a holds a share a of the points, with variance a^2 / 12, so the cost per point is the sum of a_k^3 / 12. The lengths
add up to 1, and the sum of cubes is smallest when all are equal (a Lagrange multiplier gives 3 a_k^2 = constant). So the best cost is
1 / (12 K^2): 0.083, 0.021, 0.009, 0.005. It falls by 75% from one group to two, then by less and less. That looks like an elbow, and there are
no groups.

## Exercise 7.8
(a) G = sum of (p - y) = 5 - 8 = -3 and H = 10 x 0.25 = 2.5. With lambda = 0 the value is 3 / 2.5 = 1.2, with lambda = 2 it is 3 / 4.5 = 0.67. The true
minimum makes p = 0.8, and the log-odds go from 0 to ln 4 = 1.39. The formula replaces the loss by a parabola with the curvature at p = 0.5. But the
curvature p (1 - p) falls on the way, from 0.25 to 0.16, so the true minimum is further away. The penalty then shrinks the value on purpose.
With a learning rate and many rounds, the difference does not matter: the next tree starts from new derivatives.

(b) Take the best split of the categories in two groups, with means a and b of the targets, a < b. (If a = b the gain is 0, and nothing needs to
be proved.) A category with n rows and mean m costs (a constant) + n (m - v)^2 when its group predicts v. So move every category to the side
whose value is nearer to its own mean: the cost cannot rise. Then replace a and b by the new means: the cost cannot rise either. These are
the two steps of k-means. After the move, all categories with m < (a + b) / 2 are on the left, and the others on the right. (Neither side is empty:
a is an average of means of its categories, so one of them has m <= a, and in the same way one has m >= b.) So among the best splits there
is one that cuts the list of categories *sorted by their mean*. A list of 20 has 19 cuts. Compute the means on training rows
only. With rare categories they are noisy, so libraries smooth them.

(c) Center the data. Replace each row by its center, and call this matrix M. The cost of k-means is |X - M|^2, summed over all entries. The means of the
groups, weighted by their sizes, add up to 0, because the data is centered. So one center is a combination of the others, and all rows
of M lie in a space of dimension at most K - 1. For any such space, the nearest points are the projections, and Section 7.9 shows that PCA with
K - 1 components has the smallest error of all. So the cost of k-means is at least as large.

## Explain it out loud
1. **Best split.** Sort the rows by the feature, then move one row at a time to the left and keep two running sums. The gain needs only the sums and
   the counts. The tree takes the best split now. In XOR the first split gains nothing, although the next one would gain everything.
2. **Forest.** B variances and B (B - 1) covariances, divided by B^2: rho s^2 + (1 - rho) s^2 / B. More trees remove the second part. Random
   features lower rho, but they also make each tree weaker, so s^2 and the bias go up. Averaging never changes the bias.
3. **Boosting.** The predictions are the variables. For the squared error, minus the gradient is the residual. The tree turns a step for the
   training rows into a function that also moves new rows. With second derivatives, the loss in a leaf is G w + (H + lambda) w^2 / 2, so
   w = -G / (H + lambda), and the gain is half of the change in G^2 / (H + lambda). For the squared error and lambda = 0: the mean residual, and half of the drop in
   squared error.
4. **Trees and networks.** Not true any more. On tables of about 10,000 rows, the 2022 study supported it. Later studies found small differences on many
   tables, and in a 2026 benchmark pretrained networks were as good or better up to 100,000 rows. There, trees and ordinary networks stayed ahead on
   larger tables and grouped rows. Averages over benchmarks do not decide your table: validate both, and count the cost of a prediction.
5. **customer_id.** Which importance? If it is split importance, the rank can come from the number of distinct values. Replace the column by random
   numbers and see if it ranks the same. Shuffle it on new rows. If the score stays high there, ask what the number stands for: a date, a region, or
   the same customer in both sets.
6. **k-means.** The nearest center cannot be worse than the old one, and the mean is the best center of a group. So the cost never rises, and there are
   finitely many assignments. It stops, but often in a local minimum: four corners of a long rectangle, with both centers on one short side.
7. **EM.** ln p(x) = bound + KL(r || true probabilities of the groups). The E step makes the KL 0, so the bound touches. The M step raises the bound. The
   likelihood is never below the bound, so it is at least what it was. Adding a floor to the fitted variance can instead reduce the bound.
8. **PCA.** By Pythagoras, the squared length of a centered point is the kept part plus the error. The total does not depend on the direction, so
   keeping more is the same as losing less.
