# Answers for chapter 3

## Exercise 3.1
(a) Odds 1/99, times 19 for each filter: 361/99. Probability 361 / 460 = 78%. This needs the two filters to make
*independent* errors given the class. Two models trained on similar data usually do not.

(b) log L = -3 lambda + (3 + 5 + 4) log lambda + constant. Derivative: -3 + 12 / lambda = 0, so lambda = 4, the mean.

(c) KL(p || q) = 1/2 log2(2) + 1/2 log2(2/3) = 0.5 - 0.292 = 0.208 bits.
KL(q || p) = 1/4 log2(1/2) + 3/4 log2(3/2) = -0.25 + 0.439 = 0.189 bits.

## Exercise 3.8
(a) d = 24 / 200 = 0.12 and delta = 0.01: N = 2.8^2 * (0.12 - 0.0001) / 0.0001 = 9,401 (rounded up). The pilot is small, so d
is uncertain too: plan for more.

(b) The sum of 5 differences with variance s^2 and correlation r has variance 5 s^2 + 5 * 4 * r s^2 = 5 s^2 (1 + 4 r). With
independent questions it would be 5 s^2. So the variance grows by 1 + 4 * 0.3 = 2.2. You need 9,401 * 2.2 = 20,683 questions,
or 4,137 texts. More questions about the same texts help much less than more texts.

(c) Solve delta = 2.8 sqrt(d / N), ignoring the small delta^2: 2.8 * sqrt(0.12 / 2000) = 0.0217, about 2.2 points.

## Explain it out loud
1. **Rare disease.** It depends on the base rate. If 1 person in 1,000 is ill, then among 1,000 people there is about 1 true
   positive and 10 false ones, so the probability is about 9%. Repeat the test, ideally with another method.
2. **Three views.** The average of -log q(x_i) over the data is the cross-entropy between the empirical distribution and
   the model. It is minus the average log-likelihood. It equals H(p) + KL(p || q), and H(p) does not depend
   on the model.
3. **Squared error.** It is maximum likelihood under Gaussian noise of constant variance, and its best constant prediction is the
   mean. It is bad with outliers (heavy-tailed noise), when the noise level varies a lot, or when the target
   is a class or a count.
4. **Directions of KL.** Forward KL(p || q), used when training on data, punishes missing any part of p, so q spreads out.
   Reverse KL(q || p) punishes going where p is small, so q concentrates on some modes.
5. **0.7 points on 1,000 questions.** The standard error of each score is about 1.2 points, so this says very little
   as two separate tests. Ask for the result of each question and compute a paired interval. Ask how many
   variants were tried, whether the questions are independent, and whether the sampling of answers was repeated.
6. **95% interval.** A procedure that, over many repetitions of the experiment, produces intervals containing the true value 95%
   of the time. It is not a 95% probability about this one interval, unless you add a prior.
7. **Best of 50.** Its score is biased upward. Run that prompt and the baseline on fresh questions, compare them in pairs,
   and report that result only.
