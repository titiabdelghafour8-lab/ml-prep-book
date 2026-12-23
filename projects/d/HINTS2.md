# Project D, stage 2: hints

Work for 30 minutes before you open one. None of them contains code to copy, and none tells you which model wins.

## 1. The months

1. Draw a line of months. Mark one run, its last known month and its target. How far apart are the last two?
2. On the day of the first sealed run, which target is the newest one that was published? What does this mean for the end of the development part?

## 2. The features

1. Let one function return the table as it was known, and give no other function access to the data.
2. In the future test, what do you compare: the whole table of features, or one column at a time? What does each of them tell you?
3. A planted leak that moves nothing: does your test table contain the case that this feature reacts to? Think of features that are 0 almost everywhere.
4. If a feature uses the same month a year ago, how far must a leak reach before it matters?

## 3. The backtest

1. For which rows was the target published on the day of the run? The last known month does not only cut the features.
2. If all models lose, print the mean forecast and the mean truth for each month. Are they wrong for single goods, or for whole months together?
3. How many different months does the training hold? Compare that with the number of your settings and features.
4. A model has seen only a few shocks. What does it do in one that it has never seen, and what does the last value do?

## 4. The rule

1. What does one index point mean for your user, in money or in trouble? Which gain would they notice?
2. Write the sentence for each of the three cases: interval above the limit, around it, below it.

## 5. The interval

1. First one number per month. Then blocks. How long is the overlap of two neighbouring forecasts?
2. How many blocks fit into the sealed months? Say this number beside the interval.

## 6. After a win, or a loss

1. Replace the targets inside each month by a shuffled copy. What should be left of the gain?
2. Split the gain by good, then by year. Does one of them carry most of it?
3. If your rule says "keep the last value" and you do not like it: what did you know when you wrote the rule, and what do you know now that is not in the sealed months?
