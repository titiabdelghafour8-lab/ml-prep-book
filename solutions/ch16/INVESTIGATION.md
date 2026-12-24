# Investigation 16: findings

Run `python solutions/ch16/replay16.py` to repeat the numbers (about two minutes). Yours will differ a little: 1 or 2 points are possible.

**What the program shows.** The new version has a loss of 0.5 instead of 0.8, and finds the partner in 87% to 89% of the cases instead of 84%. The user searches among thousands of names. The log measures something else.

**Find the difference between the versions.** It is one number: the size of the batch, 16 instead of 256. This changes the model, and it also changes the *exam*. In a batch of 16, the right partner has up to 15 opponents. In a batch of 256, it has up to 255. (A place that is drawn twice, or shares a spelling, is left out: usually none, sometimes a few.) A model that guesses has a loss of about $\ln 16 = 2.8$ in the one case, and about $\ln 256 = 5.5$ in the other. So the two losses in the log cannot be compared.

**The experiment that decides.** Give both versions the same exam: the same number of candidates, once with training places, once with new ones.

| Version | 16 candidates, known / new | 256 candidates, known / new | All spellings, known / new |
|:---|---:|---:|---:|
| old, seed 0 | 95% / 91% | 86% / 80% | 83.3% / 78.9% |
| old, seed 1 | 95% / 92% | 86% / 80% | 82.9% / 78.3% |
| new, seed 0 | 90% / 89% | 76% / 73% | 72.2% / 70.6% |
| new, seed 1 | 90% / 89% | 77% / 74% | 73.1% / 71.8% |

With the same exam, the new version is worse everywhere. The users are right.

**And learning by heart?** Then the new version would be better on the known places and worse on the new ones. It is worse on both. The distance between known and new is even *smaller* than for the old version (1 to 2 points instead of 4 to 5). So the idea of the team predicts something that does not happen.

**Why is it worse?** Two things have changed together: each example has fewer opponents, and in 400 steps the model has seen 16 times fewer pairs. To separate them, change one at a time. Blocks give 256 pairs per step, but at most 15 opponents for each. (`replay16.py causes`, about eight minutes.)

| Pairs per step | Opponents, at most | Steps | Whole search, new places |
|---:|---:|---:|:---|
| 256 | 255 | 400 | 78.9%, 78.3% |
| 256 | 15 | 400 | 75.7%, 76.2% |
| 16 | 15 | 400 | 70.6%, 71.8% |
| 16 | 15 | 6,400 | 76.5%, 76.8% |

Here both count: about 3 points come from fewer opponents, and about 5 from fewer pairs. The last row has seen as many pairs as the first one, and still has the fewer opponents. It ends where the second row is.

**A repair.** Go back to the old batch. Above all, repair the measurement: after each training, search with *new* spellings among *all* spellings, and decide by this number.

## Grid

One point each:
1. You saw that a loss over 16 candidates and a loss over 256 are two different exams, and named the values for guessing.
2. You compared both versions with the same number of candidates.
3. You compared known and new places, and used it against the idea of the team.
4. You measured the whole search, as the user meets it.
5. You named both possible reasons, fewer opponents and fewer pairs seen, and an experiment that changes only one of them.
