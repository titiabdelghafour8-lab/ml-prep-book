# Investigation 12. What a strong report contains

All numbers come from `python solutions/ch12/replay12.py`.

**What we see.** Program A: 2.00 while training, 1.99 on new names. Program B: 1.70 while training, 2.79 on new names. A bigram table gets 2.39. So B is worse than a table that looks at one character.

**Test the team's idea first.** If B had memorized the names, it would still be good on them *at the end*. Measure the loss of the finished weights on all training names:

| | while training, last 200 batches | all training names, at the end | new names |
|---|---:|---:|---:|
| Program A | 2.00 | 1.97 | 1.99 |
| Program B | 1.70 | **2.78** | 2.79 |

B is just as bad on the names it has trained on. **That is not memorizing. It is forgetting.** The loss while training is measured just before each step, on the batch of that moment. It says how well the model does *now, here*. It is not the loss of the final model on all the data.

**The cause.** Look at the examples in the order in which each program reads them. The first letter of every 2,500th name in B: a a a c h i l n o t t. The file is sorted. For hundreds of batches, B sees only names that start with *ait*. It learns that, and gets a very low loss. Then come the next names, and it learns those instead.

**The trace in the errors.** B ends with the names on *z*. New names that start with *z* get 1.94, those with *a* get 3.01. No idea about the size of the model explains that.

**One change.** Shuffle the same examples and leave everything else as it is. That is program A. Section 5.3 showed that a random batch gives the right gradient on average. A sorted batch is the gradient of another problem.

**Other explanations.**
- *The last names are simply easier.* No. Judge the last 200 batches of B again, with the finished models. A gets 2.09 there, so they are a little harder than the average. B gets 2.45, although it had 1.70 on them while training. It forgets even within 200 batches.
- *The model is too large.* With 20 hidden units instead of 100, B gets 1.80 while training and 2.71 on new names. The gap stays.
- *Too many steps.* After one pass instead of two it is 1.73 and 2.85. Stopping earlier does not help.
- *The rate is too high.* This is half right. With a rate of 0.05, B gets 2.55 on new names. Smaller steps forget less. But at 0.005, it has not learned enough yet: 2.54 on the training names and 2.55 on new ones. A low rate hides the problem, and does not repair it.

**What to change.** Shuffle, with a new order in every pass. If the data is too large for that, mix files and keep a large buffer from which you draw at random. And report the loss of a fixed set of examples at fixed moments, never only the loss of the current batch.

**What stays open.** How much shuffling is enough? With real text, neighbouring examples come from the same document. Try shuffling only within blocks of 1,000 names, and measure.

## Grid

One point each:
1. You measured the finished model on its own training names, and rejected memorizing.
2. You explained what the loss while training measures, and why it can be lower than the loss of the model.
3. You found the order of the examples, and showed it.
4. You changed one thing only, and predicted the result before.
5. You tested at least one other explanation, and said what you still do not know.
