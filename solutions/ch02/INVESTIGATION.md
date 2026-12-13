# Investigation 2: what a strong report contains

**The cause.** All vectors share a large common direction, and two more directions vary a lot but have nothing to do with the topic.
They dominate every dot product. The average cosine between random pairs is about 0.79.

| Treatment | Precision at 10 |
|---|---|
| raw | 0.18 |
| subtract the mean | 0.24 |
| subtract the mean, remove 1 top direction | 0.65 |
| remove 2 | 0.92 |
| remove 3 | 0.87 |
| remove 10 | 0.36 |

The singular values of the centered data explain the best choice: 1655 and 1203, then 116, 112, ... After the first two, the next
directions carry the topics. Removing them destroys the signal.

**Grade yourself**
- 1 point: you looked at the cosines of random pairs before changing anything
- 1 point: you plotted or printed the singular values and used them to explain the result
- 1 point: the mean and directions were computed on seed 0 and tested on another seed
- 1 point: you showed that removing too many directions hurts
- 1 point: you said when this fix would be wrong, for instance if the dominant direction carried the information you need
