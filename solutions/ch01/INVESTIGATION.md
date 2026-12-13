# Investigation 1: what a strong report contains

**The cause.** A cache is divided into sets, and part of an address decides which set a block goes to. Reading down
a column jumps by n * 8 bytes. When n is a power of two, these jumps hit only a few sets. They overflow while the rest of
the cache stays empty, so blocks are evicted before they are used again. With n + 1, the jumps spread over all sets.

**Evidence that separates this from other ideas**
- "Bigger is slower" fails: n + 1 is faster than n.
- "Powers of two are slow in general" fails: a plain copy without the transpose is not slower at 1024.
- Padding test: take a 1024 x 1024 view inside a 1024 x 1032 array. Same data, other strides. The penalty should mostly go.
- Other sizes that contain a large power of two, such as 1536 = 3 * 512, should be slow as well.

**Fixes:** pad the rows, or copy in small blocks (for example 64 x 64), which finishes a block before it is evicted.

**Grade yourself**
- 1 point: several runs per size, with the spread reported, not one timing
- 1 point: a prediction written *before* a measurement, and at least one that could have failed
- 1 point: the padding test or an equivalent one that changes only the strides
- 1 point: a fix, measured
- 1 point: one honest sentence on what you could not explain (your processor's numbers will differ from others')
