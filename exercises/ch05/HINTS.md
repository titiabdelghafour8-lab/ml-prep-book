# Hints for chapter 5

Read one hint, then try again for at least ten minutes.

## 5.1 On paper
1. (a) Only the smallest and the largest curvature matter.
2. (b) Keep v exact: after two steps it is 0.001999, and the correction factor is 1 - 0.999^2 = 0.001999.
3. (c) Count four numbers per weight.

## 5.2 Largest stable rate
1. The limit is 2 / lambda_max. Section 2.5 finds the largest eigenvalue from products only.
2. H v is how the gradient changes when w moves along v. Section 4.2 has the formula.

## 5.3 Accumulation
1. A piece of 1 example and a piece of 8 must not count equally. What weight gives the mean over all 17?
2. Clip the total, once, with one norm for all arrays.

## 5.4 Restart
1. List every variable of the optimizer that changes during a step. There are three.
2. Returning `self.m` returns the live arrays. What happens to the snapshot at the next step?

## 5.5 Newton
1. The gradient is X^T (p - y) / N + reg w, where p is the sigmoid of the scores.
2. The derivative of the sigmoid is p (1 - p). So the Hessian is X^T S X / N + reg I, with S diagonal.
3. To multiply by S, scale the rows of X. For large scores, write the sigmoid with exp(-|z|).

## 5.6 Broken AdamW
1. Take one step with a huge gradient and no decay. By how much should each weight move?
2. Give it two parameters with constant gradients. Do they move equally?
3. Set the gradient to 0 and the decay to 0.1. What should remain of the weight?

## 5.7 Newton-Schulz
1. Put x = U S V^T into x x^T x, and simplify with U^T U = I.
2. Plot 1.5 s - 0.5 s^3 for s between 0 and 1.
3. The Frobenius norm is never smaller than the largest singular value.

## 5.8 Convexity and constraints
1. (a) Call the maximum h. Bound f in the middle using values of h at the two ends. Do the same for g.
2. (b) Write the loss as a function of one number, s = -y w^T x, and differentiate twice.
3. (c) Follow the softmax example of Section 5.9. Only the derivative of the penalty changes.

## Timed coding
1. `top_words`: Count first. One sort key can hold both rules: (minus the count, the word).
2. `RunningMedian`: Keep the smaller half in one heap and the larger half in another. The median is at their tops.
3. `edit_distance`: Let D[i][j] be the distance between the first i items of a and the first j of b. What was the last operation?

## Stream challenge
1. Write backtracking first, along d = -gradient. Test it on the valley: it goes down, but slowly.
2. Now keep B and correct it after each step (end of Section 5.9). The accepted trial already gave you the next gradient, so do not ask for it twice.
3. B = I has the wrong scale. Make the very first step no longer than 1. Before the first correction, multiply I by (s^T y) / (y^T y).
