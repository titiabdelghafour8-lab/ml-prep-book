# Investigation 13. What a strong report contains

The numbers come from `python solutions/ch13/replay13.py` and from the program itself.

**What we see.**

| workers | loss while training | loss on new examples | right answers on new examples |
|---:|---:|---:|---:|
| 0 | 0.456 | 0.447 | 0.849 |
| 2 | 0.424 | 0.513 | 0.771 |
| 8 | 0.245 | 0.839 | 0.666 |

A better loss while training, and a worse one on new examples: that looks like overfitting. But how can a model learn examples by heart if no example comes twice?

**So ask the data, not the model.** Count how many different examples come out:

| workers | after one pass of 4,000 | after two passes |
|---:|---:|---:|
| 0 | 4,000 | 8,000 |
| 1 | 4,000 | 4,000 |
| 2 | 2,000 | 2,000 |
| 8 | 500 | 500 |

**The cause.** Each worker gets a copy of the dataset, and the copy contains the random generator with its state. All copies start at the same state, so all workers make the same examples. That explains the division by 2 and by 8. The second table column shows a second effect: for every pass, new workers are started from the original object in the main process. Its generator has never moved. So every pass repeats the first one, already with a single worker.

**The proof.** Take the workers away and keep the repetition. With 0 workers, and the same 500 examples again and again, the model gets 0.658 right on new examples, about the same as with 8 workers. With the same 4,000 examples in every pass it gets 0.827. So the workers do no harm. The missing examples do.

**Other explanations.**
- *The batches arrive in another order.* The DataLoader returns them in order, whatever the number of workers. And another order would not reduce the number of different examples.
- *The training is not repeatable.* Then the result would change from run to run, not in one direction with the number of workers. Run it with two other seeds.

**The repair.** The random numbers of an example must depend on *which* example it is, and not on who makes it:

```python
rng = np.random.default_rng((seed, pass_number, i))
```

The main process sets `pass_number` on the dataset before each pass, before the workers start. Check it: with 8 workers there are 4,000 different examples in the first pass and 8,000 in two. And the first batch is the same, number by number, with 0 and with 8 workers.

A repair with `worker_init_fn` that gives each worker its own seed is also possible. It brings back the variety. But the examples then depend on the number of workers, so you cannot repeat a run on another machine. If the seed is the same in every pass, the second effect also remains.

**What stays open.** With 8 workers, the same batch comes eight times in a row. In our control, the 500 examples come in another rhythm, and the loss while training is lower, 0.10 instead of 0.25. Does the rhythm matter for new examples? Design the experiment.

## Grid

One point each:
1. You noticed that learning by heart should be impossible here, and asked why it happens.
2. You counted the different examples, or compared them between two workers.
3. You found both effects: between the workers, and between the passes.
4. You separated the workers from the repetition with a control.
5. Your repair gives the same examples for any number of workers, and you checked it.
