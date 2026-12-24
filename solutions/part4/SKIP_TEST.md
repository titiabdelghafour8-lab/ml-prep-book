# Part 4 test answers

Use the questions at the end of Chapter 16. Award a point only if the reasoning and every requested answer are present. Keep both attempts in PROGRESS.md.

## Chapter 12

1. Hidden layer $h = \tanh(xW + b)$, scores $s = hV + c$, loss $L$. The gradient of the scores is $(p - y)/N$, with $p$ the softmax. Then $V$: $h^\top \delta_s$, $c$: the sum over the rows, $h$: $\delta_s V^\top$. Through tanh: $\delta_z = \delta_h (1 - h^2)$. $W$: $x^\top \delta_z$, $b$: the sum over the rows. Review §12.6.
2. **ln 27 = 3.30.** A loss of 9 means that the network is very sure, and wrong: the scores at the start are much too large. Multiply the last weights by a small number (or divide the scores), and check the first loss again. Review §12.8.
3. A row that is used twice gets **two** parts, and they must be added. `E[x] += de` keeps only one of them. Use `np.add.at(E_gradient, x, de)`. To prove it, move one number of the table by a small step in both directions, and compare the change of the loss with the gradient. A batch with a repeated character is needed. Review §§12.6 and 12.7.

## Chapter 13

4. `m.T` shares the memory and has the strides (1, 4). `m.T.reshape(12)` must **copy**, since its numbers do not lie in this order. `m[[0, 2]]` copies too. Changing the first one changes `m`, changing the others does not. Review §13.2.
5. `zero_grad` is missing or stands between `backward` and `step`; the model is measured in training mode, so dropout or batch normalization still works; the loss is kept as a tensor with its graph, so the memory grows (`loss.item()`). Any three real errors count, each with a symptom. Review §§13.6 and 13.11.
6. The GPU gets its work in a queue, and the clock stops before the work is done. Call `torch.cuda.synchronize()` before each reading of the clock, warm up first, and repeat. The network may be too small: then starting each operation costs more than computing it. Use larger batches, or compile. Review §13.8.

## Chapter 14

7. Each layer multiplies the variance by $n \cdot \text{Var}(w)$ for a linear network. Here $400 \cdot 0.0016 = 0.64$, so the size falls by the factor **0.8** per layer, and after 20 layers $0.8^{20} = 0.012$. Weights of the size $1/\sqrt{400} = $ **0.05** keep it. With ReLU, half of the square is lost, so $\sqrt 2/\sqrt{400} = 0.071$. Review §§14.3 and 14.4.
8. Batch normalization uses the numbers of the batch in training, and stored averages in use. With one example, or with other data, the two differ. Layer normalization uses only the example itself, so it does the same in both. Dropout also differs: off in use, and in training the rest is divided by $1 - p$. Review §§14.7 to 14.9.
9. The same number of trials for both, also for the rate. The same number of weights. Several starts, with paired differences. Names that were not used for the choices. And the price in time. Review §14.9.

## Chapter 15

10. First, $\ln 10 = 2.30$: knows nothing. The entropy of the shares, here **2.0**: ignores the input. The loss stands exactly there, so the model does not use its input. Look at what the model gets: are inputs and labels still in the same order after shuffling? Is the input constant, or cut off by a `detach` or a zero? Review §15.2.
11. It proves that model, loss, gradient and step work together. It does not see a wrong match of input and label, a wrong measurement or a wrong plan of the rate. It also stays green, and is even reached faster, when the examples influence each other. Review §§15.3 to 15.5.
12. The differences are 0.004, 0.010 and 0.001, mean 0.005, $s = 0.0046$. Half the width is $4.30 \cdot 0.0046/\sqrt 3 = 0.0114$. The interval goes from **−0.006 to 0.016**: not decided. Run more pairs. Review §15.8.

## Chapter 16

13. $5 \cdot 5 \cdot 3 \cdot 8 + 8 = $ **608** weights, for every size of the image. A full layer needs $30{,}000 \cdot 80{,}000$, **2.4 billion**, and 80,000 more. The convolution assumes that a pattern means the same everywhere, and that near pixels belong together. Review §16.2.
14. Each step back multiplies the gradient by the weight and by the slope of tanh. Here the factor is 0.8, and after 30 steps $0.8^{30} = 0.0012$. Gates that stay almost open bring it close to 1, if they *start* open. For the simple network, start with a matrix that only turns vectors: it keeps their length. A tree of convolutions shortens the way from 30 steps to at most 5 moves. Any two of these are right. Review §§16.3 to 16.5.
15. If all vectors are equal, every pair has the distance 0. The other examples of the batch must push: the right partner competes with them in a softmax. With 8 candidates, guessing costs $\ln 8 = $ **2.08**. A split by pairs puts spellings of one place into both parts. Split by whole groups. Review §§16.8 and 16.9.
