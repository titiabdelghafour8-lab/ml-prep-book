# Project A, stage 2: our trial

Read this only when your own analysis and your 20 lines are written. Our questions follow the same rules as yours, but they are not the same questions, so your numbers will differ.

**Setup.** RTX 4070 Laptop, 8 GB. Ollama 0.40.24. A = `ministral-3:8b` (digest `1922accd5827…`), B = `qwen3.5:9b` (`56671c2ab938…`, thinking off). Temperature 0, seed 0, 2,500 tokens, the stage-1 prompt. The 200 original answers are those of stage 1, scored again with the same scorer: nothing had changed.

**The original 200.**

| | lookup | change | compare | count | missing | all 200 |
|:---|---:|---:|---:|---:|---:|---:|
| A right | 40 | 40 | 37 | 25 | 40 | 182 |
| B right | 40 | 39 | 39 | 36 | 40 | 194 |
| only A | 0 | 1 | 1 | 2 | 0 | 4 |
| only B | 0 | 0 | 3 | 13 | 0 | 16 |

B − A = +6.0 points, paired 95% interval +1.7 to +10.3. As two separate tests: +1.4 to +10.6. Pairing made the interval only 7% narrower, because only 2 questions beat both models: their mistakes almost never coincide. Grouping by product (72 products) moved the ends by less than 0.1 point. By type, only `count` excludes 0 (+10.3 to +44.7), the slice that stage 1 had already pointed to, so it confirms an old suspicion rather than finding a new one. `lookup` and `missing`: no disagreement in 40.

**The harder set**, 120 questions, 40 of each type, seed 1, reported apart:

| | largest | count2 | average | all 120 |
|:---|---:|---:|---:|---:|
| A right | 11 | 38 | 3 | 52 (43.3%, 34.8 to 52.3) |
| B right | 26 | 39 | 12 | 77 (64.2%, 55.3 to 72.2) |
| cut, A / B | 25 / 13 | 0 / 0 | 0 / 0 | 25 / 13 |

B − A = +20.8 points, paired interval +12.2 to +29.5; as two separate tests +8.5 to +33.2. Here pairing made the interval 30% narrower, because 39 questions beat both models. `count2` was the type that was not harder: 38 and 39 of 40. Requiring two conditions did not trouble the models that missed increases in stage 1.

Four things were worth more than the totals:

1. **Our scorer changed a conclusion.** We first copied the 0.1 of `change` to `average`. Reading the disagreements showed answers marked right whose sums were wrong. With the true mean, rounded either way at an exact tie, `average` fell from 8 to 3 for A and from 14 to 12 for B, and its slice interval moved from −7.8 to +37.8 points (includes 0) to +4.6 to +40.4 (excludes 0). Both systems were scored again from the saved text. The numbers above are the second version.
2. **Merging would have doubled the gap.** With the 120 harder questions added, A would have 73.1% and B 84.7%, a gap of 11.6 points instead of 6.0. No model changed; only the mix did.
3. **Cut answers are a finding.** On `largest`, A wrote out every monthly ratio of every city and reached the limit in 25 of 40 questions. Counted as wrong, as they must be. A larger limit for A alone would have compared two different systems.
4. **The disagreements are one mistake, mostly.** Of the 20 on the original set, 14 are a missed increase in `count`: 13 by A, 1 by B, with lines such as "98.6 < 98.4, no". The rest: 3 wrong cells (B), 2 "not available" after A had computed a small rise itself, 1 wrong maximum (A). Of 10 harder disagreements drawn with a seed, 5 were A's cut answers, 4 wrong sums and 1 wrong cell. Every fault was the model's. Our own checker caught one line where we had swapped A and B.

**Size.** The systems disagreed on 20 of 200, so $d = 0.10$, and seeing 3 points 80% of the time needs $7.84 \times 0.0991 / 0.0009 = 864$ questions. For the interval to exclude 0 only half the time, $1.96^2$ instead of $2.8^2$ gives 424. With our 200 questions, the gain we would see 80% of the time is 6.1 points: our +6.0 sat right at that edge. We sealed 600 questions (seed 2026, 0 shared with the development files), which would see 3.6 points at the same $d$. We did not run any model on them.

**Failure and recovery.** We stopped the harder run of A after 8 of 120 answers. The ninth question was lost, and asked again: the restart printed "8 already done, 112 to go", and the file ended with 120 lines and 120 ids. Then we cut the last line of a copy by hand. Our runner crashed on the next start with a `JSONDecodeError` and no word about the cause. Yours should do better.

**What this does not show.** Two models, one prompt, one data file, questions written by one generator. The harder types are ours: other hard types could rank the models differently. The sealed set says nothing yet: it is for stage 3.
