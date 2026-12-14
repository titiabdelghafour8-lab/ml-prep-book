# Hints for chapter 7

Read one hint, then try again for at least ten minutes.

## 7.1 On paper
1. (a) Weight each child by its share of the rows. Then ask: which rows still need work after each split?
2. (b) What is the variance with infinitely many trees? Compare the sums of variance and squared bias.
3. (c) The variance of a uniform distribution on an interval of length a is a^2 / 12.

## 7.2 Missing values
1. The missing rows form one block. For a threshold, the block is added to the left side or to the right side. What do you need to know about it?
2. Subtract the mean of y first. The two sums are then equal up to the sign, and the gain becomes one short fraction.
3. "Known left, missing right" is the last position of the walk through the sorted rows. Give it the threshold np.inf.

## 7.3 Leaf-wise booster
1. When you open a leaf, search its best split once and store it next to the leaf. Then the next leaf to split is the stored one with the largest gain.
2. The module `heapq` returns the smallest entry. And what happens when two gains are equal and Python compares the next fields of the tuples?
3. The best constant f gives everybody the same p. For which p is the sum of p - y equal to 0?

## 7.4 Broken booster
1. After 50 trees, compare `predict(x)` on the training rows with the array `f` inside `fit`. Should they differ?
2. Give it a feature with two values and look at the split it chooses.
3. Compare the length of `stumps` with the position of the smallest value in `errors`.

## 7.5 PCA of a stream
1. Which small set of rows has the same directions and variances as everything you saw so far?
2. Two groups with different means: the spread around the common mean is larger than the sum of the spreads around their own means. By how much?
3. Write that extra part as one more row.

## 7.6 Vector search
1. Write |q - c|^2 as a sum over the pieces. How many different values can each term take for one query?
2. Fancy indexing does the lookups: row[codes[:, p]] gives the distances of piece p for all vectors at once.
3. If the neighbours are poor, compute the error of `decode` for each piece. Are some entries of a codebook never used?

## 7.7 Few labels
1. First write the E step for one class: the log of a Gaussian density with a covariance matrix. Section 2.5 tells you when a matrix has a "square root". For this one, use np.linalg.cholesky: C = L L^T with L triangular. Then ln det C is twice the sum of the logs of the diagonal of L.
2. Never compute a density. Add the logarithms, then use logsumexp over the classes.
3. A positive floor can reduce likelihood. For an unexpected drop, check the order: new means first, then the covariance around the new means.

## 7.8 On paper
1. (a) Section 6.7 gives g and h. For the true minimum, which p makes the sum of p - y zero when all 10 examples share one score?
2. (b) Take the best split, with means a < b. Move each category to the side whose mean is nearer to its own. Where have you seen this step before?
3. (c) Replace every point by its center. What is the rank of this matrix, when the data is centered?

## Timed coding
1. `first_error`: Keep the positions of the brackets that are still open. Which one must the next closing bracket match?
2. `fewest_batches`: If you knew the answer for every smaller total, how would you find the answer for this one? To recover the list, store the last size you used.
3. `overtaken`: Sort each half, then merge. When you write an element of the left half, what do you know about the elements of the right half that are already written?

## Stream challenge
1. Look at the standard deviation of each column before you compute a distance.
2. Run your k-means ten times and print the lowest cost of each run. Are they equal?
3. Which row of a group is the safest one to ask about?
