# Answers for chapter 1

## Exercise 1.1
`a` has shape (4, 6, 5) and 4-byte numbers.

| Expression | Shape | Strides | Shares memory with `a` |
|---|---|---|---|
| `a` | (4, 6, 5) | (120, 20, 4) | yes |
| `a[1]` | (6, 5) | (20, 4) | yes |
| `a[:, ::2]` | (4, 3, 5) | (120, 40, 4) | yes |
| `a.transpose(2, 0, 1)` | (5, 4, 6) | (4, 120, 20) | yes |
| `a[:, None, 3]` | (4, 1, 5) | (120, 0, 4) | yes |
| `a + np.ones((6, 1))` | (4, 6, 5) | | no, and it is float64 because `np.ones` is |
| `a[[0, 0, 1], :, [1, 2, 3]]` | (3, 6) | | no, it is a copy |

The stride of an axis of length 1 is never used, so any value there is fine. In the last line the two
lists are paired: (0, 1), (0, 2), (1, 3). A slice sits between them, so NumPy puts the paired axis first.

## Explain it out loud
1. **Speed.** A Python loop looks up types and creates objects for every element. NumPy decides once, then
   runs compiled code over contiguous memory, with several numbers per instruction. It is not faster for
   very small arrays, where the fixed cost of a call dominates, nor when you loop over the array in
   Python, nor when the vectorized version needs huge temporary arrays.
2. **Strides.** The number of bytes to jump for one step along each axis. A transpose reverses shape and
   strides and leaves the data alone. Flattening the transpose needs the elements in an order that no
   single stride describes, so NumPy has to copy them.
3. **View or copy.** Slices give views, because start, stop and step can be expressed as an offset and
   strides. Index arrays and boolean masks give copies, because arbitrary positions cannot.
4. **Broadcasting.** Align on the right, lengths must match or be 1, and length 1 is stretched. It hides a bug
   when `p / p.sum(axis=1)` runs on a square matrix and divides columns, or when (N, 1) minus (N,) gives
   (N, N).
5. **Dark images.** Integer arithmetic on uint8: subtracting an integer such as 128 wraps around. Check dtypes before and
   after each step, and plot images after preprocessing, not before. Then check that dark images are
   present in the training data.
6. **All pairs.** The N x M x D temporary array does not fit in memory. With 100,000 x 100,000 even the
   result takes 80 GB in float64. Use blocks, keep only what is needed per block (the nearest few), use
   a matrix product instead of explicit differences, and consider an approximate index.
7. **Resumable loader.** Make the order a pure function of (seed, epoch). Save the epoch and the batch number
   with the model. On restart, rebuild the order and skip the batches already used.
