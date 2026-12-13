# Hints for chapter 4

Read one hint, try again for 10 minutes, then read the next.

## 4.1 On paper
1. Name the nodes: `p = ab`, `t = tanh(p)`, `q = a/b`, `L = t + q`.
2. Both `a` and `b` are used twice, so each adjoint has two terms.

## 4.2 VJP rules
1. Division: differentiate `a * b**-1` with respect to each input.
2. Sigmoid: the derivative can be written with the output `s` alone.
3. Maximum: build a 0/1 mask of the winners, then think about what a tie should do to it.

## 4.3 Pairwise distances
1. Expand ||x - y||^2 into three terms. Which one is a matrix product?
2. For the gradient, fix one point x[i]. Which entries of d depend on it?
3. Write dL/dx[i] as a sum over j, then split it into a part with x[i] and a part with y[j].

## 4.4 Ordering
1. A node is ready when every node that uses it has been emitted.
2. Count the uses of each node first. Beware: one node can use the same parent twice.
3. This is Kahn's algorithm. Only count uses by nodes reachable from the root.

## 4.5 Cross-entropy
1. Work only on the rows you keep, then write the result back into a zero array.
2. Subtract the row maximum before `exp`. Compute log-probabilities, not probabilities.
3. Divide by the number of kept rows, not by N.

## 4.6 Broken engine
1. Write a failing example for each of these cases: one operation, a value used twice, a branching graph.
2. One bug is in an operation. Two are in `backward`.
3. Compare the two rules at the end of Section 4.3 with the code, one at a time.

## 4.7 Layer normalization
1. Split it into steps: mean, centering, variance, division, scale and shift.
2. Every `x[i, j]` affects the whole row through the mean and the variance.
3. The centered values sum to zero in each row. That makes one of the terms vanish.

## 4.8 Checkpointing
1. Build the output with plain tensors that do not require gradients. What does the engine record then?
2. Inside the VJP, run `f` again on fresh tensors that do require gradients.
3. `backward()` needs a scalar, and you have an incoming gradient `g`. Which scalar has gradient `g`?

## Timed coding
1. `count_groups`: Start a search at each document that has not been seen. Use an explicit stack, not recursion.
2. `finish_time`: This is the ordering of Section 4.5 again. A job starts when the last of its needs ends. What is left over if there is a cycle?
3. `convert`: Units are nodes and rates are edges. Carry the converted amount along while you search.

## Stream challenge
1. Softplus for large x is almost x. For very negative x it is almost 0. Factor out the large part.
2. log(1 + e^x) = max(x, 0) + log(1 + e^-|x|).
