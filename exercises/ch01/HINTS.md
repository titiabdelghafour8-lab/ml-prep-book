# Hints for chapter 1

Read one hint, then try again for at least ten minutes.

## 1.1 Shapes and strides
1. Start with the strides of `a`: the last axis jumps 4 bytes. Each earlier axis jumps over everything after it.
2. An integer index removes its axis. `None` adds an axis of length 1. A step of 2 doubles the stride.
3. When two index arrays are separated by a slice, NumPy puts their common axis first.

## 1.2 Broadcasting
1. Pad the shorter shape with 1s on the left. Then each axis is an independent question.
2. Is `max(p, q)` right for every pair? Try 0 and 1.
3. What stride makes every index along an axis read the same place?

## 1.3 Batches
1. Write the table of indices for `starts = [0, 5]` and `length = 3`. How does each row differ from its start?
2. That table is a sum of something of shape (B, 1) and something of shape (T,).
3. For the windows, look at `np.lib.stride_tricks.sliding_window_view`.

## 1.4 Group means
1. You need a sum and a count per group. The counts are one NumPy call.
2. `sums[labels] += x` is wrong. Section 1.10 says why, and names the alternative.
3. `np.divide` accepts `out=` and `where=`.

## 1.5 Running statistics
1. Store the count, the mean, and S, the sum of squared distances to the mean. Never a sum of squares.
2. Join two groups. The new mean is a weighted average. Write it as `m_a + something * (m_b - m_a)`.
3. For S, write x - m = (x - m_a) + (m_a - m) and expand. The cross term vanishes. Why?
4. `update` is only a merge with the statistics of the batch.

## 1.6 Broken pipeline
1. Print the dtype after each line.
2. Run it on 10 images instead of 64.
3. Give it labels 0, 1, 2, ... and check which image ended up next to which label.

## 1.7 Mini array
1. `slice.indices(n)` handles negative and missing bounds for you.
2. An integer moves the offset and removes the axis. A slice moves the offset, multiplies the stride and keeps the axis.
3. `reshape` may only relabel memory that is already in row-major order. Compare the strides with the ones that order would have, ignoring axes of length 1.

## Timed coding
1. `same_words`: Two texts belong together when they have the same key. Sorting the words gives one.
2. `longest_streak`: Use a set. Only start counting at a day whose previous day is absent.
3. `count_spans`: A span is the difference of two running sums. While you scan, count the running sums already seen.

## Stream challenge
1. Get a view of all patches first: one call, with `axis=(2, 3)`.
2. Apply the stride by slicing that view.
3. Give each of the six axes of the view a letter, then decide which letters must disappear.
