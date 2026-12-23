# Hints for chapter 11

Read one hint, then try again for at least ten minutes.

## 11.1 On paper
1. (a) Draw a line of months. Mark the forecast, its target and the newest known month. When does the target of a training row come out?
2. (b) Multiply the naive variance by the number of months that a change reaches over.
3. (d) Write down the loss of each library, and multiply it until the first term is the same as yours.

## 11.2 Refits
1. Which of the two arrays decides about the training, and which one about the test?
2. What does `nan <= 5` give in NumPy?

## 11.3 Target mean
1. Write one function that learns from any set of rows. `fit` needs it once, and `fit_transform` needs it several times.
2. The overall mean also contains the row's own target. From which rows must it come?
3. After the loop over the parts, what must `transform` know for new rows?

## 11.4 Relative gain
1. Reduce the data to two numbers per date first. Then no row is needed any more.
2. Draw the dates once per round, and use them for both numbers.

## 11.5 Broken backtest
1. Change the hours of the last weeks, and see which earlier forecasts move.
2. Write down for week t = 30: the newest known week, and the origin of the newest row with a published target.
3. One leak is outside the loop. What did that line learn, and from which rows?

## 11.6 Ridge as numbers
1. Write the forecast of one row as a formula on paper: fill, subtract, divide, multiply, add.
2. `model["columns"].named_transformers_` gives you the fitted steps. The weights are in the order of the columns that come out: numbers first, then the kinds.

## 11.7 On paper
1. For each story ask: what is one independent piece of evidence here? Who would have known what, and when?

## 11.8 Capacity
1. For q: compare buying c and buying one unit more. In which cases does the extra unit help?
2. For the linear program: y = f + low - high, with low >= 0 and high >= 0. What does each unit of low cost?
3. The unknowns are the weights (free) and two numbers per row.

## Timed coding
1. `find_rotated`: Cut the list in the middle. One of the halves is sorted. How do you see which one?
2. `rebuild`: The first number of `before` is the root. Keep the nodes whose right side is still open on a stack. When does `between` say that the left side of the top node is finished?
3. `fair_split`: Place the largest job first. Two workers with the same load are the same worker. When is a half-finished plan already hopeless?

## Stream challenge
1. Write four or five very simple rules, each in one line. Which one is right for each kind of world?
2. The history itself can tell you which rule works. How would each of them have done, at every month of the past?
3. The best of five rules looks better than it is. What does that mean for your choice when nothing works?
