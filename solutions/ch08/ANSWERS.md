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

(c) With TP expected right "yes" answers, Y answers "yes" and P positives in total, F = 2 TP / (Y + P). Say yes to one more example of probability p: the expected numerator
grows by 2 p and the denominator by 1. A ratio a/b grows when you add u/v to it with u/v > a/b, so it helps exactly when 2 p > F. At the best
threshold no change helps, so the threshold is half of the best F1. A model with a best F1 of 0.3 should say yes from 0.15, and a threshold of 0.5
would be far off. It also shows what F1 does: it chooses a cost ratio for you, and the ratio depends on the model.

## Exercise 8.8
(a) Answering gives p - w (1 - p) on average, and silence gives 0. So answer when p > w / (1 + w). For 0.75, w = 3. With w = 0 a model gains by guessing at any
p > 0. For the second part, the expected reward of reporting p when the truth is q is -(q (1 - p) + (1 - q) p) = -q - p (1 - 2q). It is a straight line in p, so the best report
is at an end: 1 if q > 0.5 and 0 if q < 0.5. Such a judge would learn to be always certain. The squared error -(y - p)^2 has its best report at p = q.

(b) 1. Target leak: the reminders are sent after the customer stops paying. Control: rebuild the column as it was on the day of the decision, or remove it. 2. Duplicates. The
questions were reworded, so a search for equal text finds nothing. Control: accuracy on questions written after the training data was collected, against the old ones. 3. Reuse:
the prompt was chosen on these 200 questions. Control: 200 new questions, used once. 4. Preparation, but it never looked at a label. The damage is often small, as with scaling
in Section 6.6. Do not guess: fit the PCA inside the training part and compare. 5. Duplicates, through the prompt: for a test question, the nearest stored
example is the question itself, with its answer. Control: remove it from the store, and near copies too.

(c) A: 0.1 x 0.95 + 0.9 x 0.60 = 63.5%. B: 0.9 x 0.90 + 0.1 x 0.50 = 86%. A is better on easy and on hard questions, and 22 points worse in total, only because it was given the hard
ones. Give both the same questions, and compare them question by question (Section 3.8). If that is impossible, compare inside each slice and use the
same mix for both: with half easy and half hard, A has 77.5% and B has 70%. That needs the routing to depend only on what defines the slices. If the router sent A the
hardest of the hard ones, the slices are not comparable either.

## Explain it out loud
1. **What a test set promises.** If its rows are drawn like those of the real use, and played no part in any choice, the score is right on average, and the
   interval says how far it may be off. It promises nothing about other questions, later times, or the scorer.
2. **Ninety-four percent.** Who made the split, and what do rows share (text, user, day, source)? How many versions were scored on this test? What does a trivial rule
   get? How was an answer marked right? May I see 20 rows marked right and 20 marked wrong?
3. **AUC.** Lower the threshold past one example at a time. A positive moves the curve up, a negative moves it right. Each step to the right adds a column, as tall
   as the share of positives already passed. The area is the average of that share over the negatives: the chance that a random positive is above a random negative.
4. **Rare positives.** ROC divides by the number of real positives and real negatives, so the share of positives cancels. Precision mixes the two classes. At 1%, a
   false alarm rate of 10% gives about ten false alarms for each positive. The AUC is the same, and the filter is useless.
5. **Balancing.** It multiplies the odds by the factor of the resampling. The ranking barely moves, the probabilities are now wrong, and the threshold moved to a place that
   counts of rows chose, not costs. Keep the data, calibrate, and compute the threshold from the costs. Reasons to sample: too many negatives to train on (then
   correct the odds), or a system whose threshold is fixed at 0.5.
6. **Calibrated and useless.** Always say the base rate. Its ECE is 0 and it separates nothing. So report a proper score, which rewards both, and use the ECE to say where the error is.
7. **Log loss is proper.** The expected loss for reporting p when the truth is q is H(q) + KL(q || p), and KL is 0 only for p = q. Accuracy only cares about which side of
   the threshold you are on, so 0.51 and 0.99 get the same reward.
8. **The worst slice.** With 20 slices of 50 answers and one true accuracy of 80%, the worst slice shows about 69%. Test that slice on new answers before you
   work on it, and compute what a complete repair would add to the total.
