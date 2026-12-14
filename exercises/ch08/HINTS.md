# Hints for chapter 8

Read one hint, then try again for at least ten minutes.

## 8.1 On paper
1. (a) Write the cost per example as: share of positives x missed x cost, plus share of negatives x false alarms x cost. To reach a point between the two models, what can you do with a coin?
2. (b) There are four kinds of pairs of a positive and a negative. Count them separately.
3. (c) You have already said yes to some examples. Say yes to one more, with probability p. Use expected counts throughout. What happens to the top and to the bottom of 2 TP / (yes + positives)?

## 8.2 AUC with groups
1. Replace each score by its position in the list of distinct scores. Then count the positive and the negative weight at each position.
2. What does a positive at position i win? Split the negatives into those below and those at the same position.
3. Drawing a group three times is the same as giving its rows the weight 3. What do you not need to compute again?

## 8.3 Folds
1. First build a small table: one row per group, one column per class.
2. Sixty rows of a common class and sixty rows of a rare class do not weigh the same. In which unit do they?
3. Place the groups one after the other, each where it hurts least. Which groups should come first, the ones that are easy or hard to place?

## 8.4 Ask a human
1. Compute two lists over the distinct scores: the cost of saying "no" below position i, and the cost of saying "yes" from position j on.
2. The rows between i and j cost `ask` each. Write their number as a difference of two terms, one with i and one with j.
3. Now the total is (something of i) + (something of j) with i <= j. Walk over j. What must you remember?

## 8.5 Broken report
1. Change the labels of some test rows only, and run it again. Which outputs move? Which ones are allowed to?
2. Count the texts that appear in more than one part.
3. Two arguments of `best_threshold` come from one part, and one from another. Which labels decide the winner, even for a tie? What limit rejects every row?

## 8.6 No labels
1. Write Bayes' rule for P(class | x) under the old shares and under the new ones, and divide. Which unknown disappears?
2. You do not know the new shares. Pretend that you do, correct p, and look at the mean of the result. Section 7.8 has the same two steps.
3. For `forecast`: if 10 rows have a largest probability of 0.8, how many right answers do you expect?

## 8.7 Cheap judge
1. Take expectations first. Which two means estimate the same number?
2. mean(human) and mean(judge_same) come from the same answers, so they are correlated. mean(judge_rest) is independent of both. Use the rules of Section 3.2.
3. The variance is a parabola in w. For the interval, look at the scores human - w * judge_same as one list of numbers.

## 8.8 On paper
1. (a) Compute the expected reward of answering, and compare it with 0. For the judge: the expected reward is a straight line in p. Where is the highest point of a line on [0, 1]?
2. (b) Ask for each story: at the moment of real use, what would not be there?
3. (c) How many easy and hard questions did each model get?

## Timed coding
1. `best_rise`: You stand at checkpoint j. Which single earlier position is the best partner?
2. `merge_shards`: The next number is one of the K numbers in front. Which container gives the smallest of them quickly? What must you store beside a number to know where to read next?
3. `largest_job`: When the number of free GPUs falls, some jobs can no longer grow. Compute them now. Which container gives you the tallest open block first?

## Stream challenge
1. Compare `user_new` with `user`, and `day_new` with `day`. There are four possible answers.
2. Write one function that returns a mask for training and a mask for testing, for each situation.
3. If the users are new AND the time is later: may a held-out user appear in the earlier days?
