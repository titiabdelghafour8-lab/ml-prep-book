# Answers for chapter 13

## Exercise 13.1
(a) `m` has the strides (4, 1).

| | shape | strides | shares the memory of `m` |
|---|---|---|---|
| `m[:, 1]` | (3,) | (4,) | yes |
| `m.T` | (4, 3) | (1, 4) | yes |
| `m[[0, 2]]` | (2, 4) | (4, 1) | no: a list of rows is always copied |
| `m.reshape(4, 3)` | (4, 3) | (3, 1) | yes |
| `m.T.reshape(12)` | (12,) | (1,) | no: 0, 4, 8, 1, ... has no single step |

(b) For the way back, `a.detach()` is the fixed number 6. So $b = 6w$ gives 6. And $c = 2w^2$ gives $4w = 12$. Together 18. The value of $b + c$ is $4w^2$, and its derivative is 24. `detach` has cut one of the ways from `w` to the result, so its part is missing.

(c) $w = 3 - 0.1 \cdot 18 = 1.2$. The new gradient is $2 \cdot 1.2 + 4 \cdot 1.2 = 7.2$, and it is added to the old one: 25.2.

## Exercise 13.7
1. **Three evaluations, three results.** Something random is still active, most likely dropout in training mode. Check `model.training` and call `model.eval()`. If that is not it, look for random changes of the data, or for batch normalization that still updates its averages.
2. **0.1 ms.** Probably the time to put the work into the queue. Ask for `torch.cuda.synchronize()` before both readings of the clock, some calls to warm up, and the size of the input.
3. **A faster GPU, the same speed.** The GPU was not the slowest part. Look at how busy it is, then measure one pass over the data without any model. Look for `item()` or `print` in every step, too.
4. **3.4 after loading.** That is near ln 28 = 3.33, the loss of a model that knows nothing. So the first suspicion: the weights were not loaded. `strict=False` ignores names that do not fit, for example with a prefix like `module.`. Read the list of missing names that `load_state_dict` returns, and use `strict=True`. If no name is missing, the loss alone does not say where the error is. Compare the raw scores before and after, in `eval()` mode, for one saved batch. If they are equal, the weights are fine. Then look at the rest: the numbering of the characters, the preparation of the data, the names used for the evaluation.
5. **1.7766 and 1.7762.** Nothing is wrong. The random numbers and the order of the sums differ between the devices, and training makes small differences larger. Our four starts differ by more than that. Do not draw a conclusion from 0.0004.

## Explain it out loud
1. When no strides can describe the new shape in the old memory, for example after a transpose. It matters when you write into the result: sometimes the original changes, and sometimes not. And a copy costs time and memory.
2. The values that the rules of the way back need: inputs of products, outputs of tanh, the numbers of a look-up. They are released when `backward()` has used them, or when nothing refers to the graph any more. A loss in a list keeps its graph alive, but after `backward()` this graph is nearly empty. The memory grows only if `backward()` is never called, for example in an evaluation that records.
3. `eval()` sets a flag in all modules, so that dropout and batch normalization work as in use. `inference_mode()` stops the recording. Each does only its own job, and an evaluation needs both.
4. The module registers it. So its weights are found by the optimizer, moved to the GPU and saved. Layers in a Python list are used in `forward`, but nobody else knows them. They keep their random weights. Use `nn.ModuleList`.
5. Load the same weights into both. Use one batch, 64 bits, and no dropout. Compare the output of each layer, the loss, every gradient, and one step. The first difference shows the place. Rounding gives about 1e-15, a mistake gives much more.
6. Each operation has a fixed cost to start it, some microseconds. For small arrays, this cost is larger than the work, and the thousands of cores have nothing to do. Use larger batches, or stay on the CPU.
7. Some calls to warm up, then synchronize, read the clock, many repetitions, synchronize, read the clock. Without the second one, you measure how fast Python fills the queue.
8. Split it, call `backward()` for each part, and make one step at the end. Gradients add up. Be careful with the mean: divide the sum of each part by the number of targets in the *whole* batch. The mean of the means is wrong when the parts have different sizes. This works only if the scores of an example do not depend on its neighbours. Batch normalization in training mode takes mean and variance from the small parts, so its scores are others, and no weighting repairs that. Dropout draws other numbers, too.
