# Hints for chapter 12

Read one hint, then try again for at least ten minutes.

## 12.1 On paper
1. (a) Write the shapes first: two embeddings side by side, one hidden number, two scores.
2. (a) The two places of the context get different gradients, because their weights differ.
3. (b) What are the two standardized numbers for u = (1, 3)? And for u = (1, 4)?

## 12.2 Pair gradient
1. How many different gradients can the examples with the same first character have?
2. Look at the small calculation with (3, 1, 0) in Section 12.3.
3. Which numbers are too large for `exp`, and what may you subtract from a row?

## 12.3 Tied
1. Pretend that the model has two tables, one for each use. What are their two gradients?
2. In Section 4.3, what happens when a value is used twice?

## 12.4 By hand
1. Go in the order of the list. For each array, look at all lines of `forward` that *read* it.
2. An array of shape (hidden,) was copied to every row. A mean over the rows is a sum, divided by N.
3. `d` is read by two lines. So its gradient has two terms.
4. For the short way: write the two terms of `d` with s and r only. Then ask what the mean of the second term over the batch is.

## 12.5 Broken step
1. Do not read, measure. Copy p, take one step, and compare (before - after) / rate with differences, array by array.
2. Which arrays are wrong? The first wrong array on the way back is close to the error.
3. When one array is right and the one behind it is wrong, look at what stands between them.

## 12.6 Mixture
1. On paper: what is the second derivative of -log(a straight line in w)?
2. Where is the slope zero, and what if it never is?

## 12.8 Skip-grams
1. Simplify the derivative of -log s(t) before you write code.
2. `np.logaddexp(0, t)` is log(1 + exp(t)) without overflow. Can you get s(t) from it?
3. In which places can the same word occur twice?

## Challenge
1. Keep the input of every layer in a list. Nothing else is needed on the way back.
2. Which layers have no tanh behind them? Which arrays came out of a tanh?

## Timed coding
1. Suggester: do the work before the first call. Which beginnings does a name have?
2. Spaces: what is the best cut of the first i letters, if you know it for all shorter beginnings?
3. Pattern: keep a list of the lengths of the name that the pattern so far can cover. What does each sign do to that list?
