# Investigation 5: what a strong report contains

**Reasoning from the symptom.** The spikes come every 50 steps. One epoch is 1600 / 32 = 50 batches, and the data are not shuffled. So the
same batch causes the damage each time: step 22 of each epoch, rows 704 to 735. Six rows there have inputs 8 times too large
and targets with the wrong sign.

**Proof, not only suspicion**
- Print the loss per row in that batch: six rows stand far above the others.
- Remove those six rows: the spikes disappear.
- Remove six random other rows: they do not.

**Why the loss stays high for a while.** Momentum keeps the bad gradient alive: its effect fades by 0.9 per step, and the weights then need
time to return.

**What about the "fixes" that hide it?** Shuffling spreads the spikes over random steps. A smaller rate makes them smaller. Clipping limits each one. All
three are good practice, and none removes the bad rows. In a real project you would also ask how those rows got there, and whether
other files have the same problem.

**Grade yourself**
- 1 point: you noticed the period and linked it to the epoch
- 1 point: you located the exact rows
- 1 point: you had a control experiment (removing other rows)
- 1 point: you compared the true weights with the learned ones, with and without the bad rows
- 1 point: you explained what shuffling and clipping would have hidden
