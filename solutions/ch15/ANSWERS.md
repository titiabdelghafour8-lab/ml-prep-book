# Answers for chapter 15

## Exercise 15.1
(a) Knows nothing: $\ln 3 = 1.099$. Ignores the input: $-(0.7\ln 0.7 + 0.2\ln 0.2 + 0.1\ln 0.1) = 0.802$.

(b) For A, the best chances are 3/4 for target 1 and 1/4 for target 2. Three rows cost $-\ln 0.75 = 0.288$, one costs $-\ln 0.25 = 1.386$. B costs nothing. Together $(3 \cdot 0.288 + 1.386)/8 = 0.281$.

(c) The first loss is $50^2 + 16 = 2516$. The best constant prediction is the mean, and its loss is the variance: 16. If the loss falls from 2516 to 16 and stays there, the model is as good as one constant number, and probably it has learned just that. It is not proved. For the targets 46 and 54, the predictions 42 and 58 also have the loss 16, and they follow the input. Look at some predictions, and measure again with shuffled inputs.

(d) The best that the model can return is 1 and 0. The second softmax gives $e/(e+1)$, so the loss cannot go below $\ln(e + 1) - 1 = 0.313$. At the start both chances are 1/2, and the second softmax leaves them equal: $\ln 2 = 0.693$. So the first loss looks right.

(e) The mean is 0.025. The deviations are 0.005, -0.015, -0.005 and 0.015, so $s = \sqrt{0.0005/3} = 0.0129$. Half the width is $3.182 \cdot 0.0129/2 = 0.0205$. The interval goes from 0.004 to 0.046.

## Exercise 15.7
1. **Spam.** The entropy of 5% and 95% is 0.199. So probably the model gives every e-mail the chance 5%, and ignores the text. Look at the chances of 20 e-mails: are they all near 5%? Shuffle the texts against the labels: does the loss stay the same? If both are true, read a batch as the model sees it: is the text there, and does it belong to its label? An accuracy of 95% would mean nothing here.
2. **Sales.** The whole gain comes from one column. The stock in the evening is the stock in the morning minus the sales of the day: the answer is in the input. Tomorrow morning, nobody knows it. "On new days" does not help, because the new days have the same column. Check for every input: at what time is it known?
3. **Better than possible.** A loss below the lowest possible one cannot come from learning. In this batch, equal inputs have different targets, and the model tells them apart. So it sees more than the input of one example: the examples influence each other, or the target is hidden in the input. (The healthy program stops at the lowest possible loss, and the mixed examples go to 0.)
4. **Six changes.** One pair of runs gives no interval at all. With a standard deviation of 0.005 you need 15 pairs to find a real gain of 0.004 in 80% of the cases. With 9 pairs, the interval is just narrow enough, but it finds the gain in only 56%. And even a proven gain says nothing about the six single changes: one of them can be an error. Take them in one at a time.
5. **More wrong texts after a repair.** The repair can still be right. The check sees every error that makes wrong texts, so it is red for a second reason, and the number is not a measure of progress. Ask narrower questions: are the stored pairs right? Are the pairs still right after the drawing? In our program this happens with the gap and the rows drawn twice.

## Explain it out loud
1. First the landmarks: is the loss "knows nothing", "ignores the input", or something between? Second, I read 20 examples as the model gets them. Third, I run the quick checks: each example alone, all weights move, one batch by heart, the rate, two evaluations. I do not change the model before that.
2. $\ln$ of the number of classes: the model knows nothing, and the training should start there. The entropy of the frequencies: the model is as good as one that ignores the input. Whether it does ignore it, I see when I shuffle the inputs. The loss of a simple method, such as counting: a network must beat it. The lowest loss of one batch: 0, or more if equal inputs have different targets.
3. The loss expects scores and gets chances between 0 and 1. The largest possible difference between two of them is 1, so with $K$ classes the right one gets at most $e/(e + K - 1)$. The gradient for the scores goes through the additional softmax. When all $K$ chances are equal, its derivative is $\frac1K(I - \frac1K \mathbf 1\mathbf 1^\top)$. The gradient that arrives sums to 0, so the second part gives nothing, and the gradient is multiplied by $1/K$. For 28 characters: 28 times smaller.
4. It proves that the model has enough freedom, and that the loss, the gradient and the step work together. It does not test the drawing of the batches, the match of input and target, the influence between examples, the evaluation or the plan of the rate.
5. I replace one example and look at the outputs of the others, or I take the gradient of one output with respect to all inputs. It is allowed for batch normalization while training, and for models whose task is to compare examples. In use, it is almost always an error.
6. A second error covers it. I look at a check that sees only the first error: it was red and is now green. I keep the repair and search on. If my check sees both errors, it stays red, and I need a narrower one.
7. If the same seed gives both the same batches, I take the three differences, and the interval with the factor 4.30. I do not use 1.96: with three values, such an interval contains the truth in only 81% of the cases. If the interval contains 0, I say "not decided", and compute how many runs I need.
8. That none of the errors I have thought of is there. In this chapter, the same checks found nine of ten errors that they were made for, and five of ten others.
