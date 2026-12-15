# Answers for chapter 8

## Exercise 8.1
(a) Cost per answer at a 10% rate: A misses 40% of the positives and raises a false alarm on 10% of the negatives. 0.1 x 0.4 x 5 + 0.9 x 0.1 x 1 = 0.29. B: 0.1 x 0.2 x 5 +
0.9 x 0.3 = 0.37. A is cheaper, although B finds more. (Always "no" costs 0.5.) With a miss that costs r, A costs 0.04 r + 0.09 and B costs 0.02 r + 0.27. They are equal
at r = 9. For the second part, use A with probability 1 - t and B with probability t for each example, by a coin. Both rates are averages, so you get
(0.1 + 0.2 t, 0.6 + 0.2 t), which is the segment. So a model whose point lies below a segment between two others is never needed. At r = 9 every
mixture costs the same.

(b) Take the positives with 0.9 and 0.4, and the negatives with 0.6 and 0.1. Three of the four kinds of pairs are in the right order, and 0.4 against 0.6 is not. With equal
numbers the AUC is 0.75. Each language alone has 1. The ranking inside a language is perfect, but the scores of the two languages are not on the same scale. If one threshold serves
both, 0.75 is the honest number, and you should calibrate each language separately. If each has its own threshold, report one AUC per language.

(c) Use the ratio of expected counts F = 2 TP / (Y + P), where Y is the number predicted positive
and P the sum of positive probabilities. Predicting yes on one more row adds 2p to the numerator and 1 to
the denominator. Cross multiplication gives a strict gain exactly when 2p > F. Removing a positive prediction
helps when 2p < F. Thus at the optimum we can include every row above F/2, exclude every row below and
break ties either way.

For 1 and .45, predicting both gives 2.9/3.45 = .841 versus 2/2.45 = .816 for the first alone.
For the realized ratio, the second label is zero with probability .55. Predicting both then scores 2/3,
otherwise 1. The expectation is .55 × 2/3 + .45 = .817. Predicting only the first gives
.55 + .45 × 2/3 = .850. Averaging the ratio reverses the decision.

## Exercise 8.8
(a) Answering gives p - w (1 - p) on average, and silence gives 0. So answer when p > w / (1 + w). For 0.75, w = 3. With w = 0 a model gains by guessing at any
p > 0. For the second part, the expected reward of reporting p when the truth is q is -(q (1 - p) + (1 - q) p) = -q - p (1 - 2q). It is a straight line in p, so the best report
is at an end: 1 if q > 0.5 and 0 if q < 0.5. At q = 0.5 every report earns −0.5. Otherwise the reward favors certainty. The squared error -(y - p)^2 has its best report at p = q.

(b) 1. Target leak: the reminders are sent after the customer stops paying. Control: rebuild the column as it was on the day of the decision, or remove it. 2. Duplicates. The
questions were reworded, so a search for equal text finds nothing. Control: accuracy on questions written after the training data was collected, against the old ones. Match difficulty and inspect actual overlaps. A harder new set could also lower accuracy. 3. Reuse:
the prompt was chosen on these 200 questions. Control: 200 new questions, used once. 4. Preparation, but it never looked at a label. The damage is often small, as with scaling
in Section 6.6. Do not guess: fit the PCA inside the training part and compare. 5. Duplicates, through the prompt: for a test question, the nearest stored
example is the question itself, with its answer. Control: remove it from the store, and near copies too.

(c) A: 0.1 x 0.95 + 0.9 x 0.60 = 63.5%. B: 0.9 x 0.90 + 0.1 x 0.50 = 86%. A is better on easy and on hard questions, and 22.5 points worse in total, only because it was given the hard
ones. Give both the same questions, and compare them question by question (Section 3.8). If that is impossible, compare inside each slice and use the
same mix for both: with half easy and half hard, A has 77.5% and B has 70%. That needs the routing to depend only on what defines the slices. If the router sent A the
hardest of the hard ones, the slices are not comparable either.

## Explain it out loud
1. **What a test set promises.** If its rows are drawn like those of the real use, and played no part in any choice, a fixed per-row mean is unbiased. A ratio such as sample F1 can be biased. Match uncertainty to the sampling unit. It promises nothing about other questions, later times, or the scorer.
2. **Ninety-four percent.** Who made the split, and what do rows share (text, user, day, source)? How many versions were scored on this test? What does a trivial rule
   get? How was an answer marked right? May I see 20 rows marked right and 20 marked wrong?
3. **AUC.** Lower the threshold past one example at a time. A positive moves the curve up, a negative moves it right. Each step to the right adds a column, as tall
   as the share of positives already passed. The area is the average of that share over the negatives: the chance a random positive is above a random negative when scores differ. A tied block draws a diagonal. Its trapezoid adds half the tied positive share, so count ties as half wins.
4. **Rare positives.** ROC divides by the number of real positives and real negatives, so the share of positives cancels. Precision mixes the two classes. At 1%, a
   false alarm rate of 10% gives about ten false alarms for each positive. Whether that is worthwhile depends on capacity and costs. With 100 positives all caught and 990 false alarms, unit alarm cost and miss cost 20, the filter costs 990 versus 2,000 for flagging nothing.
5. **Balancing.** It multiplies the odds by the factor of the resampling. The ranking barely moves, the probabilities are now wrong, and the threshold moved to a place that
   counts of rows chose, not costs. Keep the data, calibrate, and compute the threshold from the costs. Reasons to sample: too many negatives to train on (then
   correct the odds), or a system whose threshold is fixed at 0.5.
6. **Calibrated and useless.** Always say the population base rate. This separates nothing. Population ECE is zero but empirical ECE fluctuates. So report a proper score, which rewards both, and use the ECE to say where the error is.
7. **Log loss is proper.** The expected loss for reporting p when the truth is q is H(q) + KL(q || p), and KL is 0 only for p = q. Accuracy only cares about which side of
   the threshold you are on, so 0.51 and 0.99 get the same reward.
8. **The worst slice.** With 20 slices of 50 answers and one true accuracy of 80%, the worst slice shows about 69%. Test that slice on new answers before you
   work on it, and compute what a complete repair would add to the total.
