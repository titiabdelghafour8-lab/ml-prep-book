# Investigation 8. What a strong report contains

**The puzzle.** Run `python tools/investigate.py 8`. Random rows and whole users both give 86%. After launch a frozen router scores 78%, 73%, 60% and 61%. After launch, always sending to the larger model would agree with 56% of the labels. Even the best single-column threshold on the training rows gets only 1,646 of 2,470 (66.6%).

**Can the router recognize a question?** For each training row find the nearest other embedding. Over 99% are within 0.5. About 92% of these nearest neighbours have a different user and 84% agree on the label. Compare that with about half for unrelated pairs. Holding out users still lets the forest see very similar questions.

Link pairs closer than 0.7 and take connected components, as in Chapter 4. On all rows there are 237 groups. At 0.6 and 0.8 there are 238 and 234. The median span is 13 days. Call these groups proxies for a common source. Distance alone cannot tell you whether two questions came from one document. After finishing the investigation, inspect the generator. It uses 240 latent topics, so the grouping even merges some topics.

**Could we have predicted the fall?** Group training rows alone before splitting. On one five-fold split (seed 0) accuracy falls to about 60% without waiting for launch. For the retrospective comparison below freeze the proxy groups computed on all embeddings. Use no later labels for fitting.

| Check before day 60 | Accuracy |
|---|---:|
| Random rows | 86.5% |
| Whole users | 86.2% |
| Whole proxy groups | 62.8% |
| First row of each of 171 groups, random folds | 63.9% |
| Train before day 46, test days 46–59 | 72.3% |
| Train before day 32, same test | 67.8% |

Even the 14-day gap leaves 12 test rows linked to earlier training rows. For a new-source claim check overlap directly and hold out entire groups.

**Separate the mix from the accuracy.** Fix “known” at launch. Here are counts for the default forest. For example the first week has 247 correct, of which 170 are on known groups.

| Week | Known, correct / total | Other, correct / total | Known share |
|---|---:|---:|---:|
| 1 | 170/194 | 77/124 | 61% |
| 2 | 38/41 | 170/244 | 14% |
| 3 | 2/2 | 176/297 | 0.7% |
| 4 | 0/1 | 158/259 | 0.4% |

Pooled accuracy is 210/238 (88%) on known groups and 581/924 (63%) on others. This mix can explain much of the fall. One known question in week four cannot establish stable accuracy within groups. The generator uses a fixed label law given topic and embedding. A team seeing only the observations could still suspect slower changes.

**A control for the drift detector.** Predict whether each row predates launch. A constant majority rule scores 68%. The forest scores 94.8% on random folds and 60.9% on grouped folds. Now give each group a random bit as label. The same forest scores 99.5% and 49.5%. It can remember a group even when its label is meaningless. A weak grouped detector leaves drift unresolved.

**Would weekly fitting help?** Assume earlier labels arrive before each new week. Over weeks 2–4 frozen accuracy is 64.7% and weekly accuracy is 74.5%. Excluding all earlier rows linked to the coming week drops this to 66.2%. That removes 434, 273 and 394 examples. Keeping equally many rows at random instead gives 73.9%. This retrospective control uses the coming week's embeddings. It is a diagnostic, not a deployment policy.

On groups absent from *all* previous weeks, frozen and updated scores are 65.3% and 67.1%. The large advantage appears concentrated on repeats. Do not promise a gain or rule one out on first encounters. Record source IDs, report both accuracies with counts and compare weekly fitting against a lookup before paying for it.

**Replay.** Run `python tools/replay_part2.py 8`. The data seed is 7. The weekly count table uses seed 0. Aggregated controls use seeds 0–2, with a fixed forest seed 0 for cross-validation. Average row accuracies across seeds, giving weeks equal weight for the weekly experiment. The script fixes draw order. Compare to within 0.1 percentage point with the same generator and numerical stack. Repeated fits do not increase the number of independent questions.

**Grade yourself**
- 1 point: you found that rows come in tight groups, by looking at distances between rows and not at columns
- 1 point: you explained why splitting by user did not help
- 1 point: you reproduced the low score *inside* the training period, so that time is not needed as a cause
- 1 point: you compared known and new sources within the same week
- 1 point: you tested weekly retraining with a size-matched control and stated what remains uncertain
