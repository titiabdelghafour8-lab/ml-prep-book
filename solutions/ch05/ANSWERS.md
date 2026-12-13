# Answers for chapter 5

## Exercise 5.1
(a) Largest stable rate: 2/9, about 0.222. Best rate: 2 / (1 + 9) = 0.2. The error is multiplied by 0.8 each step, so
ln(1000) / ln(1 / 0.8) = 30.96, that is 31 steps.

(b) Step 1: m = 0.1, v = 0.001, so m_hat = 1, v_hat = 1 and w = -0.1. Step 2: m = 0.9 * 0.1 - 0.1 = -0.01 and
v = 0.999 * 0.001 + 0.001 = 0.001999. So m_hat = -0.01 / 0.19 = -0.0526, v_hat = 1, and w = -0.1 + 0.0053 = -0.0947.
The two gradients disagree, so the average is close to 0: weak signal, small step.

(c) 4 numbers of 4 bytes per weight: 3e9 * 16 = 48 GB, without activations.

## Exercise 5.8
(a) Let h = max(f, g) and m = (1 - t) a + t b. Then f(m) <= (1 - t) f(a) + t f(b) <= (1 - t) h(a) + t h(b), and the same bound
holds for g(m). The larger of the two is h(m), so h(m) <= (1 - t) h(a) + t h(b).

(b) Let s = -y w^T x, which is linear in w, and L(s) = ln(1 + e^s). Then L'(s) = e^s / (1 + e^s) = p and L''(s) = p (1 - p) >= 0,
so L is convex in s. A convex function of a linear function is convex. Directly: the Hessian is p (1 - p) x x^T, because
y^2 = 1, and z^T x x^T z = (x^T z)^2 >= 0. The loss over a dataset is a sum of such terms, so it is convex too.

(c) The objective is sum p_i r_i - beta sum p_i ln(p_i / q_i). With the constraint sum p_i = 1, the condition is
r_i - beta (ln(p_i / q_i) + 1) = lambda, so p_i = q_i e^(r_i / beta) / Z, where Z makes the sum 1. The objective is concave in p,
so this is the maximum. Very large beta: p = q, the model does not move. Very small beta: all the probability goes to the best
reward among the answers with q_i > 0, which is how a flawed reward gets exploited. An answer with q_i = 0 stays at 0.

## Explain it out loud
1. **Divergence.** Near a minimum, the error along an eigenvector of the Hessian is multiplied by 1 - eta * lambda at
   each step. It shrinks only if |1 - eta * lambda| < 1, so eta < 2 / lambda_max. Above that, each step
   overshoots by more than the previous error.
2. **Condition number.** The steepest direction limits the rate and the flattest one sets the time, so the number of
   steps grows with kappa. Remedies: scale the inputs, use normalization layers or better initialization,
   momentum (sqrt(kappa)), per-weight scaling such as Adam, or second-order methods.
3. **Momentum.** A decaying sum of past gradients. Opposite components cancel and consistent ones add up, to 1 / (1 - beta)
   times the gradient. With beta = 0.9 the steps are 10 times longer, so divide the rate by 10 to keep the same
   effective step. Then tune again: on a bowl, momentum also raises the stability limit to 2 (1 + beta) / lambda_max.
4. **Bias correction.** The averages start at 0. For a constant gradient, m_t = (1 - beta^t) g. Dividing by 1 - beta^t removes
   the bias. It matters most for v, because beta2 = 0.999 needs about 1,000 steps to warm up.
5. **AdamW.** With L2, the term lambda * w goes through the averages and the division by sqrt(v), so weights with large gradients
   decay less. AdamW multiplies the weight by 1 - eta * lambda outside that, so all decay equally.
6. **Flat and noisy.** Both reduce the noise floor, which is proportional to eta / B. Lowering the rate is free, and is usually
   the first thing to try. The bigger batch costs more per step, and is useful if hardware is idle. Check
   first that the plateau is noise and not the limit of the model: lower the rate and see if the loss drops.
7. **Double batch.** Try doubling the rate, and keep a warmup. With Adam, a factor closer to sqrt(2) is also common. There are
   half as many steps per epoch, so the schedule must be adapted. It fails when the rate reaches the
   stability limit: beyond some batch size, larger batches no longer save steps.
