# Answers for chapter 6

## Exercise 6.1
(a) Write a for a positive squared singular value, c for the true coefficient, v for the noise variance and t for lambda. The error is
E(t) = (t^2 c^2 + v a) / (a + t)^2. Its derivative has the sign of 2 t c^2 (a + t) - 2 (t^2 c^2 + v a) = 2 a (t c^2 - v).
So E falls until t = v / c^2 and rises after it: the best strength is the noise variance divided by the squared coefficient. It does not
depend on a, that is, on how well the data determine this direction. Check with Section 6.2: c = 1, v = 1, a = 1 gives t = 1 and a factor
of 1/2. It is also what MAP gives for a prior of variance c^2 (Section 3.4).
If c = 0 and v > 0, the risk decreases toward zero as t grows. If both are zero every strength has zero risk. A direction with a = 0 carries no information and the positive-penalty estimate is always zero.

(b) For a zero column either positive penalty would force both weights to zero. Let x be the nonzero column, a = |x|^2, and s = w1 + w2. The predictions depend only on s.
Ridge: for a given s, w1^2 + w2^2 is smallest when w1 = w2 = s/2, where it is s^2/2. So there is one solution, with two equal weights. The
penalty on s is only half as strong: s = x.y / (a + lambda/2).
Lasso: |w1| + |w2| = |s| for every split in which the weights do not have opposite signs, and it is larger otherwise. So s = S(x.y, lambda) / a,
and every split w1 = k s, w2 = (1 - k) s with 0 <= k <= 1 is a solution. Coordinate descent from 0 gives everything to the first
copy. Change the order of the columns, and the other one gets it.

(c) The training error is v (1 - 40/100) = 0.6 v, so v = 1.5 / 0.6 = 2.5. New data: 2.5 (1 + 40/59) = 4.19, almost three times the
training error. With N = 200: training 2.5 (1 - 40/200) = 2.0, new data 2.5 (1 + 40/159) = 3.13. More data makes the *training* error go up.

## Exercise 6.8
(a) Keeping 1 negative in 20 multiplies the odds by 20. The model says odds of 1, so the true odds are 1/20 and p = 1/21 = 4.8%. In
log-odds: true = model - ln 20. So only the intercept is shifted, by ln 20 = 3.00, and the weights estimate the same thing as before. This
assumes that the logistic model is right, that negatives are dropped at random, and that any penalty is weak. The 1% was not needed.

(b) With s = w x, the four losses are ln(1 + e^(-2w)) for x = -2, ln(1 + e^w) for x = -1, ln(1 + e^w) for x = 1, and
ln(1 + e^(-2w)) for x = 2. The total is L(w) = 2 ln(1 + e^w) + 2 ln(1 + e^(-2w)). When w goes to plus infinity, the first term grows
without limit. When w goes to minus infinity, the second does. L is continuous, so it has a minimum at a finite w. Each term is strictly
convex, so there is only one. (It is w = 0.42.) In general: if every direction makes some example wrong, that example stops the growth.

(c) Let P be the probabilities and Y the one-hot labels, one row per example. At the minimum, X^T (P - Y) + lambda W = 0, with one column for
each class. Each row of P and each row of Y adds up to 1, so each row of P - Y adds up to 0. Add the columns of the equation:
0 + lambda (sum of the w_c) = 0. So the penalty picks one model among all those that give the same probabilities. With two classes,
w_1 = -w_0.

## Explain it out loud
1. **Decomposition.** Write y - g = noise + (f - m) + (m - g), where m is the average prediction over training sets. Square and average.
   The cross terms vanish because the last part has mean 0, and because the noise of a new example is independent of the model. On a
   training example it is not independent, and the training error is too low.
2. **0.5 and 2.0.** Overfitting first: compare the number of weights with the number of rows, add a penalty chosen by cross-validation, or
   get more rows. But also check that both sets come from the same source, that the same scaling was applied, and that the test set is large
   enough. For a correct least squares model, 1 - D/N and 1 + D/(N - D - 1) predict the size of the gap.
3. **Exact zeros.** Near 0, the data pull on the weight with some force z. The slope of lambda |w| jumps from -lambda to +lambda at 0, so it
   can balance every z between them. The slope of lambda w^2 / 2 is 0 at 0, so any pull, however small, moves the weight.
4. **Double descent.** The error on new data peaks when the model has barely enough weights to fit every example, and can fall again beyond.
   At the peak there is one solution, usually huge. Beyond it, least squares picks the smallest of many. It proves that counting weights is
   not enough. It does not prove the colleague's claim: useless features can keep the second part above the first minimum, and a good penalty
   removes the peak and is at least as good everywhere in our experiment.
5. **Scaling and intercept.** The held-out fold plays the role of new data, so nothing may be computed from it. For scaling the
   damage is small, for steps that look at y it is large. Punishing the intercept pulls every prediction towards 0, and the model then
   depends on the arbitrary zero of y.
6. **Negative experience.** Look for correlated columns first, such as age or a job title: the weight compares people who agree on all the
   others. Check the coding of the label and the units. Resample the rows and see if the sign is stable. Ask who is in the data: perhaps only
   people who passed a first filter. Even a stable sign is not the effect of gaining a year.
7. **Probe.** Nothing yet: with more features than rows, almost any labels can be fitted. Measure accuracy on new examples with an interval,
   choose the penalty by cross-validation, run the same probe on shuffled labels, and compare with simple inputs such as word counts.
