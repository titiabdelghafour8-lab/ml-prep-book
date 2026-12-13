# Answers for chapter 4

## Exercise 4.1
Nodes: `p = ab = 2`, `t = tanh(p)`, `q = a/b = 0.5`, `L = t + q`.
Let `s = 1 - tanh(2)^2 = 0.070651`.

- dL/dt = 1, dL/dq = 1
- dL/dp = s = 0.070651
- dL/da = s * b + 1/b = 0.141302 + 0.5 = 0.641302
- dL/db = s * a - a/b^2 = 0.070651 - 0.25 = -0.179349

## Explain it out loud
1. **Reverse or forward mode.** With n inputs and m outputs, forward mode needs n passes for the full
   Jacobian and reverse needs m. Training has one output and millions of inputs. Forward mode is better
   with few inputs and many outputs, or when you only need the derivative along one direction. It also
   does not need to save the forward values.
2. **Memory.** The backward pass starts at the last layer but needs values from the first, so they are
   all kept. Training also stores gradients and optimizer state. To reduce it: checkpointing, smaller
   batches with gradient accumulation, lower precision, or splitting the model across devices.
3. **Softmax cross-entropy.** L = -z_y + log sum_k exp(z_k). The derivative of the first term is -1 for
   j = y. The derivative of the second is exp(z_j) / sum_k exp(z_k) = p_j. Result: p_j - 1[j = y].
4. **Matrix product.** dL = <Cbar, dA B> = tr(Cbar^T dA B) = tr(B Cbar^T dA) = <Cbar B^T, dA>,
   so Abar = Cbar B^T.
5. **Accumulation.** Within one pass, a value used several times needs the sum of its contributions.
   Across calls, adding lets you split a large batch into small ones: run backward on each, then take one
   optimizer step. If each small loss is a mean, weight it by its share of the examples.
   Dividing by the number of small batches is right only when they all have the same size (Exercise 5.3).
6. **Failed check.** Float64? Reasonable h, near 1e-5? Inputs away from kinks and ties? Is the function
   deterministic (no dropout, fixed seed)? Then test one operation at a time, starting with
   those that broadcast or reuse a value.
7. **Constant predictions.** Suspect a shape mismatch, (N, 1) against (N,), which broadcasts to (N, N).
   The minimum of that loss is the mean of the targets. Print the shapes, then compare with the loss
   of always predicting the mean.
