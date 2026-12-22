# Project A, stage 3: our trial

Read this only when your own report and analysis are written. Our questions follow the same rules as yours, but they are not the same questions, so your numbers will differ.

**Setup.** RTX 4070 Laptop, 8 GB. `qwen3.5:9b` (`56671c2ab938…`, thinking off), the system B of stage 2. Temperature 0, seed 0, 2,500 tokens, the stage-2 scorer unchanged. We improved B because our stage-2 rule chose it: improving the loser would answer a question nobody asked.

**The mistake and its ceiling.** On the original 200, B made 6 mistakes, 4 of them in `count`. Three of those were lines such as "113.2 < 110.3, no" and "102.9 = 102.1": the model copies the right numbers and then misjudges which one is larger. The fourth, and the two outside `count`, were wrong cells. A complete fix of that cause gives at most 3 of 200, 1.5 points. Our plan said 2 points, because we counted all four `count` misses, the wrong cell too: an error in our favour, which our reviewer caught. Our sealed set of 600 sees about 2.1 points 80% of the time at the disagreement rate we measured. So the ceiling sat at the edge of what the measurement could show, and we wrote that into the plan.

**The fix.** One sentence added to the prompt, so version 2: before deciding whether one number is higher than another, write the subtraction with its result, and call it higher only if the result is above zero. The model still does all the arithmetic, so the system is the same model with a new prompt.

**Development, three looks.**

| Look | Questions | Version 1 | Version 2 | only 1 / only 2 |
|:---|:---|---:|---:|---:|
| 1 | original `count`, 40 | 36 | 39 | 1 / 4 |
| 2 | original, all 200 | 194 | 199 | 1 / 6 |
| 3 | harder, 120 | 77 | 101 | 6 / 30 |

Version 2 won all four `count` questions that B had missed. A script that checked every subtraction in the 40 `count` answers found 353 of them, no arithmetic error, and no verdict that contradicted its sign: the one question that version 2 lost was a wrong cell, copied before any subtraction. On the harder set, `average` rose from 12 to 40 of 40, a side effect that we did not aim at. And `largest` fell from 26 to 22: its answers grew from a median of 1,698 to 2,371 tokens, and 18 instead of 13 reached the limit. That was our failure, found before the sealed run. The sealed set has no `largest`, so it could not measure it. We wrote it into the plan as a known risk and froze version 2.

**Plan.** Committed at 10:29 on the second day, before the first sealed answer: ship version 2 if the lower end of the paired 95% interval on all 600 is above 0; `count` named as the slice to watch; cut answers wrong for both; every sealed disagreement read.

**The sealed run, once.** Version 1 was right on 579 of 600 (96.5%, Wilson 94.7 to 97.7), version 2 on 576 (96.0%, 94.1 to 97.3). Fix − baseline = −0.5 points, paired 95% interval −2.4 to +1.4. It fixed 15 answers and broke 18. No answer was cut. Our rule asked for a lower end above 0, so we **kept version 1**.

| | lookup | change | compare | count | missing |
|:---|---:|---:|---:|---:|---:|
| version 1 right, of 120 | 120 | 117 | 115 | 107 | 120 |
| version 2 right | 118 | 113 | 112 | 115 | 118 |
| only 1 / only 2 | 2 / 0 | 5 / 1 | 5 / 2 | 4 / 12 | 2 / 0 |
| paired interval, points | −4.0 to +0.6 | −7.3 to +0.6 | −6.8 to +1.8 | **+0.2 to +13.1** | −4.0 to +0.6 |

The fix worked where we aimed it: `count`, the slice named in the plan, gained 6.7 points, and its interval excludes 0. The four other slices each lost a little. None of them excludes 0 alone, but together they lost 11 answers net, more than the 8 that `count` won net.

**We read all 33 disagreements**, the broken ones first.

- **14 of the 18 broken answers were wrong cells**: 2 in `lookup`, 5 in `change`, 1 in `compare`, 4 in `count`, and 2 in `missing`, where the model gave a value from the next column instead of "not available". A new prompt changes the text of every answer, so copying mistakes move in both directions. On the 200 development questions this cost one answer, and we read it as bad luck. On 600 it cost 14.
- **The other 4 were in `compare`**, "in which city did the index rise the most, in percent?". Version 2 obeyed its new sentence too well: it wrote the subtractions and ranked the cities by them, without dividing by the starting value. In 86 of the 120 sealed `compare` answers, version 2 never divided; version 1 divided in all 120. Ranking by points instead of percent gives the same city most of the time, and the wrong one when two cities start from very different levels.
- Of the 12 `count` questions that only version 2 got right, at least 4 show the mistake we aimed at in version 1, such as "100.4 < 100.1". Most of the others were wrong cells that version 2 happened to copy right.

**Our failure.** The `compare` damage was visible before the plan, and we missed it. On the development set, 23 of the 40 `compare` answers of version 2 had already stopped dividing. Their score still rose from 39 to 40, because on those tables both ways named the same city. We checked scores on every type, not methods. Step 3 of the brief now asks you to read answers of every type, not only their scores.

**Size, as planned.** The ceiling of our cause was 1.5 points, and we expected 600 questions to see about 2.1 points 80% of the time. We wrote before the run that the total might not exclude 0 even if the fix worked. It did not, and the slice shows why the plan named one. The planning number was optimistic too: on the development questions the two versions disagreed on 7 of 200, 3.5%, but on the sealed set on 33 of 600, 5.5%. At that rate 600 questions see about 2.7 points. A small pilot gives a rough rate, and a new prompt can disagree with the old one more often than 200 questions show. If you want to fix only the comparison step, the next version must name it, for example "when you compare two values of the same month, write the subtraction", and it needs a new sealed set. This one is spent: version 1 and version 2 have each met it once.

**Failure and recovery.** The baseline run stopped three times: on purpose after 15 answers, then when our session ended, after 259 answers and one retry on a server error, then overnight at 331. Each start printed what was done and what was left. The log shows all three, and the file ended with 600 lines and 600 ids. The server was 0.40.25 for every sealed answer. It had updated itself from 0.40.24 in the middle of the harder development run, after 105 of 120 answers: version 1 gave the same text on 10 questions before and after. Scored from an empty results folder, both runs gave the same numbers. A fresh clone kept the sealed fingerprint `8a2fad5ae426…`, and the container rebuilt the report from the committed raw answers. With the decision in the report changed by hand, the container stopped with an error.

**Time.** The two sealed runs took 126 and 109 minutes of answering. The first was slower because other work shared the laptop for part of it.

**What this does not show.** One model, one prompt change, questions from one generator. A different wording of the same idea might have spared `compare`. We cannot test it on these 600 questions any more.
