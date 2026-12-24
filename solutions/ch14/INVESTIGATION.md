# Investigation 14. What a strong report contains

The numbers come from `python solutions/ch14/replay14.py` and from the program itself.

**What we see.** While it trains, the model is right on 90% of the readings. In use, it is right on 56%, where guessing gives about 50%. Four times as many readings change nothing.

**First question the team's explanation.** A model that has learned its training data by heart is good *on its training data*. So measure the finished model there, in use mode: 0.548. The same model, the same data, and 0.90 a moment before. So it is not a question of old and new data. The two *modes* differ. And dropout, the repair that the team wants, gives 0.548 on new readings.

**What differs between the modes?** Only batch normalization. While training, it uses mean and variance of the batch. In use, it uses the running averages. Now use the batch on *new* readings too:

| new readings, normalized with | right |
|---|---:|
| the running averages (in use) | 0.555 |
| a batch of 50 from **one** machine | 0.896 |
| a batch of 50 from **mixed** machines | 0.564 |

So the model works on new readings, but only if a batch comes from a single machine.

**The cause.** The readings are stored machine after machine, and only the order of the *batches* is random. So each batch in training comes from one machine. Every machine has its own normal level. Subtracting the mean of the batch takes this level away, and what remains is the change that decides about the repair. The model has learned to rely on this help. In use, the running averages mix the levels of all machines. The help is gone.

**Other explanations.**
- *The running averages are too slow, or still near their starting values.* Then the statistics of a real, mixed batch would work better. They do not: 0.564. So even the *right* averages over all machines do not help.
- *The batches are too small.* 50 readings are enough for a good mean: with one machine per batch, new readings work.

**Repairs, and what they bring.**

| Change | while training | in use |
|---|---:|---:|
| no normalization, one machine per batch | 0.710 | 0.688 |
| layer norm, one machine per batch | 0.695 | 0.688 |
| batch norm, mixed batches | 0.752 | 0.767 |
| batch norm, mixed batches, 30 passes | 0.802 | 0.814 |
| layer norm, mixed batches, 30 passes | 0.841 | 0.826 |
| **level of each machine taken away**, mixed batches | 0.899 | 0.908 |

Mixing the batches repairs the *honesty*: both numbers now agree. But the model is worse than the 0.90 that we saw, because the level of the machine is now a disturbance. The last row does on purpose what batch norm did by accident: it computes the level of each machine from old readings, and takes it away before the model. This also works in use, for a single reading. With only 20 old readings per machine, it still gives 0.876.

**What stays open.** A new machine has no old readings. How many do you need before the model is useful? And is the level of a machine stable for years? Plan a check.

## Grid

One point each:
1. You measured the finished model on its own training data, in use mode.
2. You named the difference between the two modes, and tested it with batches of new readings.
3. You looked at how the batches are made, and saw that each has one machine.
4. Your repair closes the gap between training and use, and you showed both numbers.
5. You asked why the honest number is lower than 0.90, and used the level of the machine in a way that also works for one reading.
