# Hints for chapter 3

Read one hint, then try again for at least ten minutes.

## 3.1 On paper
1. (a) Use odds, and multiply by the evidence ratio once for each filter.
2. (b) Write the log-likelihood of the three counts. Which terms depend on lambda?
3. (c) log2(1/2 divided by 1/4) = 1. Keep log2(3) as 1.585.

## 3.2 Gumbel trick
1. NumPy has `rng.gumbel`. The code is one line, so the work is the proof.
2. Start with P(G <= t) = exp(-exp(-t)). What is P(z + G <= t)?
3. For j to win at height t, every other one must be below t. Multiply those probabilities: the exponents add up.

## 3.3 Disks
1. A failed disk contributes log(rate) - rate * t. What does a working one contribute?
2. Add them all. The rate multiplies the sum of all the times, failed or not.

## 3.4 Gaussian KL
1. KL = E[log p1(x) - log p2(x)], with x drawn from the first Gaussian.
2. E[(x - m2)^2] = var1 + (m1 - m2)^2. Show it by adding and subtracting m1.
3. Coordinates are independent, so their KLs add up.

## 3.5 Groups
1. m - E[m] is a sum over texts. Which quantities are independent?
2. `np.unique(..., return_inverse=True)` turns any ids into 0, 1, 2, ...
3. Sum d - m inside each group *before* squaring. Do not average per text: a text with more questions counts more.

## 3.6 Broken metric
1. What should a uniform guess among 50 tokens score?
2. Count how many entries of `real` are True for a document of length 2.
3. Try one very short and one long document. Which of the two decides the result?
4. Put 0 in the padding. What is 0 times infinity?

## 3.7 Importance weights
1. Work with log-weights. Subtract the maximum before the exponential.
2. Dividing by the sum makes any constant in log_p cancel.

## 3.8 Planning
1. (a) Only the 24 questions with exactly one right answer carry information. What is d? Then use the formula of Section 3.8.
2. (b) Expand the variance of a sum of 5 values. How many pairs are there, and what is the covariance of each?
3. (c) Solve the same formula for the gain. The small squared term can be ignored.

## Timed coding
1. `pick`: You want the first position whose cumulative sum is strictly larger than u times the total.
2. `reservoir`: Item number n must be kept with probability k / n. Which of the kept ones should it replace?
3. `smallest_limit`: Turn it around: for a given limit, how many workers do you need? Then search for the limit.

## Stream challenge
1. Store counts per class, the total number of words per class, and the vocabulary.
2. The score of a class is log P(class) plus the sum of log P(word | class).
3. To return probabilities, subtract the largest score, take exponentials, then normalize.
