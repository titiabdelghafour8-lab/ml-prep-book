# Project A, stage 2: is the difference real?

**You are ready if** the checker accepts your stage 1, you still have all 200 raw answers, you have done Exercises 3.5 and 3.8, and you can answer out loud question 5 of Chapter 3 without notes.

**Time estimate.** About 11.5 hours of your own time: 10.5 for the nine steps below and 1 for the rewrite a week later. Your laptop also runs models for 3 to 5 hours while you do something else. Plan 12 project hours. If you need longer, log the overrun.

## What you will build

In stage 1 you measured one model. Now a second system answers the same 200 questions, and you decide whether the difference is real, how large it is, and how many questions it would take to see a smaller one. You also build harder questions that the models can fail, and you lock away a set of questions for stage 3.

At the end you can say a sentence like this one, and defend every word of it: "On the same 200 questions, B is right 4 points more often than A, with a paired 95% interval from +0.4 to +7.6. They disagree on 14 questions, and 9 of those are the same kind of mistake. To see a gain of 3 points reliably, we would need about 600 questions."

These numbers are invented. Yours come from your own files.

**Predict before you run.** Write three guesses in your README now, with the date. Which system wins? By how many points? Will the paired interval be much narrower than the one for two separate tests, or about the same? You will check all three.

## Rules

1. **The same as stage 1.** You write the code alone. AI may explain an idea or review a finished file. One line in `AI_USE.md` each time. Do not reopen `code/ch03/intervals.py`: derive the paired interval again from Section 3.8, then check it with the numbers in Step 3.
2. **Do not improve the prompt.** Both systems get the stage-1 prompt, word for word. Improving it is stage 3, on questions that you have not seen yet. If you find a bug in your scorer, fix it, score *both* systems again from the saved text, and write down how much each number moved.
3. **Change one thing.** The two systems differ in the model and in nothing else: same questions, same prompt, same temperature, seed and word limit, same scorer.
4. **Write the rule first.** Before the second run, write in your README which result would make you switch, for example: "B replaces A if the lower end of the paired 95% interval is above +3 points." Section 8.8 shows the full form, but this one line is enough now.
5. **Never open the sealed file** that you make in Step 8. Not to look, not to test your code, not once.

## Step 1. Freeze what you have (30 minutes)

Your stage-1 answers count as system A only if nothing changed since. Record, in your README:

- the SHA-256 of the data file and of `questions.jsonl`;
- for each model, its full digest. `ollama list` shows the first 12 characters, and `http://localhost:11434/api/tags` shows all 64;
- the temperature, the seed, the word limit (`num_predict`) and whether thinking is on.
- the version of Ollama (`http://localhost:11434/api/version`). It can update itself overnight: ours did, between two runs.

If one of these changed since stage 1, run A again. Then choose B: a second local model that fits in your GPU memory. Run one model at a time, and close other programs that use the GPU.

- [ ] Before the run of B, your rule (Rule 4) is in the README, with the date, and committed.

## Step 2. Run B, and break the run on purpose (45 minutes of your time)

Run B on the 200 questions with your stage-1 runner. Save `done_reason` for every answer. On our laptop, 200 questions took 34 to 42 minutes.

After about ten answers, **stop the program** with Ctrl+C. Start it again. It must continue, not begin again, and the file must end with 200 lines, 200 different ids. Write in the report which run you interrupted.

Then make a copy of the results file, cut its last line in the middle by hand, and start the runner on the copy. This is what a power cut does while a line is being written. What happens? Your runner should stop with a clear message, or repair the line, but never skip it in silence and never crash on the next start without saying why.

A cut answer (`done_reason` is `length`) and a crash are results, and they count as **wrong**, for both systems. Leaving them out would raise the score of the system that fails more often.

## Step 3. Pair the answers (2 hours)

For each question, each system is right or wrong. Count the four cases:

| | B right | B wrong |
|:---|---:|---:|
| **A right** | both | only A |
| **A wrong** | only B | neither |

Only the two middle cells can show a difference. Two systems that are right on the same 190 questions tell you nothing on those 190. The disagreements are the whole evidence.

Now take, for each question, $d_i = b_i - a_i$, which is $-1$, $0$ or $1$. The difference is their mean, $(\text{only B} - \text{only A}) / N$, and its 95% interval comes from their standard deviation, as in Section 3.8. Divide by $N - 1$ in the standard deviation, as `std(ddof=1)` does in the book's code. Check your function before you use it:

| only A | only B | N | B - A | 95% paired interval |
|---:|---:|---:|---:|:---|
| 5 | 15 | 200 | +0.050 | +0.007 to +0.093 |
| 12 | 12 | 200 | 0.000 | -0.048 to +0.048 |
| 3 | 11 | 40 | +0.200 | +0.025 to +0.375 |
| 0 | 0 | 40 | 0.000 | 0.000 to 0.000 |

Then compute the interval that ignores the pairing, as if the two systems had answered different questions. Compare the widths with your guess from the start.

Two warnings, both shown by the table:

- **Pairing helps only when the systems fail together.** The variance of $B - A$ falls by twice their covariance (Section 3.8). If they never fail on the same question, the covariance is negative and the paired interval is *not* narrower. Count your `neither` cell before you explain the widths.
- **0 to 0 is not certainty.** The last row has no disagreement at all, so the formula returns an interval of width zero. It does not prove that the systems are equal on such questions. It says that 40 questions could not show a difference. Write "no disagreement in 40" in your README instead of an interval. In the JSON report, the slice still stores `low` and `high` as 0.0, so that a program can read it.

**Then split by type.** For each of the five types, give both scores, the two disagreement counts, and the paired interval. Five slices give five chances for chance. If the two systems were equal everywhere, each independent slice would exclude 0 with probability 0.05, so none of the five would with probability $0.95^5 = 0.77$, and at least one would look significant about 23% of the time. This is the "best of many" problem of Section 3.7. Before you look at the slices, write down the one you expect to matter. Use stage 1 to choose it. Treat any other slice that looks different as a question for stage 3, not as a finding.

The questions are not quite independent either: up to five share one product. Compute the grouped interval of Exercise 3.5 for the total as well, and say whether it changes your conclusion.

## Step 4. Harder questions, version 2 (2.5 hours)

In stage 1, several types were at or near 40 of 40 for both models. Such questions cannot show which system is better, and they cannot show that your next prompt is worse. So build a second, harder set. Keep it **separate** for ever.

Write a generator for `questions_harder.jsonl`: at least 100 questions, of 2 or 3 new types, at least 30 of each, with a new seed. Each question has the same fields as in stage 1, an `id` that cannot be confused with a stage-1 id (for example `h017`), and a `type` with a new name. Three ideas to start from:

| `type` | The question asks for | Answer |
|:---|:---|:---|
| `largest` | the city with the largest rise in percent from one month to the next, over *all* cities and all consecutive months of the table | a city |
| `count2` | in how many cities the index was higher in month 2 than in month 1, *and also* higher in month 3 than in month 2 | a whole number |
| `average` | the average index of one city over the 12 months shown, to one decimal | a number |

Harder for you is not always harder for a model. One of these three was not harder at all in our trial. Guess which before you run.

All five rules of stage 1 still apply: one right answer, no free points, no copies, at most 5 questions per product, and the score of a fool. Add one more: **a harder question must fail a lazy method**. For `count2`, reject a table in which the answer equals the count for the first condition alone. Otherwise a model that ignores the word "also" gets it right.

Decide the scorer for each new type *before* the run, and write down why. The 0.1 allowed in `change` exists because a model may round on the way. If a type has no rounding on the way, allowing 0.1 accepts wrong answers.

Solve 10 harder questions by hand before any model sees them. They take longer than in stage 1, and that is the point.

**Why never merge them?** The headline answers one question: how good is the system on the original mix? Added hard questions would make it depend on how many you added, so report the harder set in its own block, with its own intervals.

## Step 5. Run both systems on the harder set (30 minutes of your time)

Run A, then B, with the same runner and settings. Before you start, write down your guess for each type and each system.

Expect long answers. A model that computes 100 ratios before it answers can reach the word limit. Do not raise the limit for one system only, and do not drop the cut answers: count them, per system, and read some. If most answers of one type are cut, that is a finding about the type, and you report it.

## Step 6. Read the disagreements (2 hours)

Read at least 20 questions where exactly one system was right, from both sets, or all of them if there are fewer. If there are more, draw them at random with a seed. For each one, write a line in `results/disagreements.jsonl` with `set` (`original` or `harder`), `id`, `right` (`A` or `B`), `fault` and `cause`. As in stage 1, `fault` is `question`, `scorer` or `model`.

Cover both answers first and solve the question yourself. Then read both. Then group the causes and count them. A difference of 6 points is one number; "11 of the 14 questions that only B gets right are the same slip by A" is a finding.

Also read five questions that both systems got wrong. A blind spot that two models share does not show up in any difference, and it may be the most useful thing for stage 3.

## Step 7. How many questions would settle it? (45 minutes)

Suppose stage 3 must show a gain of 3 points. Section 3.8 gives the number of questions needed to see a gain $\delta$ in 80% of trials, with 5% false alarms:

$$N \geq \frac{2.8^2\,(d - \delta^2)}{\delta^2}$$

where $d$ is the share of questions on which the systems disagree. Take $d$ from your original 200. A worked example with invented numbers: if the systems disagree on 24 of 200, $d = 0.12$, and

$$N \geq \frac{7.84 \times (0.12 - 0.0009)}{0.0009} \approx 1{,}037.5, \text{ so } 1{,}038 .$$

Turn it around too: with your 200 questions, which gain would you see 80% of the time? Solve the same formula for $\delta$. Write both numbers in the report.

Two limits. Your $d$ is itself an estimate from 200 questions. And in stage 3 you will compare two prompts of one model, not two models, so the share of disagreements may be different. This is a pilot number, the best you have now.

## Step 8. Seal questions for stage 3 (30 minutes)

In stage 3 you will try to fix a frequent mistake. You will test ideas on the questions you have already seen, the original 200 and the harder set. That is development. The final measurement must be on questions that played no part in any choice (Sections 3.7 and 8.2). Make them now, before you are tempted.

Run your stage-1 generator with a **new seed**, so that the five types and the rules are those of the original mix. Make as many questions as Step 7 asks for, but at most 600: with at most 5 per product, there are not many more good tables, and two runs of 600 questions of one model take 3.5 to 4 hours on our laptop. Write them straight to `sealed/questions_sealed.jsonl`, and let the program print only two things: the number of questions and the file's SHA-256. Write both in the report, with the seed, and commit the file. First add a file `.gitattributes` with the line `* -text`: Git on Windows may otherwise change the line endings when someone clones the repository, and the fingerprint with them. In our trial, a clone changed it.

Then check, with code that prints only a count, that no sealed question is also in your development files. A sealed question may use the same product, and even the same table, as a development question, if it asks something else: its answer is new, and you never tune on tables, only on prompts. The same question asked again is a copy, and it is not allowed.

The fingerprint can prove that the file did not change, never that you did not read it: that part is your honesty.

## Step 9. The report (1 hour)

Score every run into `results/original_a.jsonl`, `original_b.jsonl`, `harder_a.jsonl` and `harder_b.jsonl`, with `id`, `raw`, `parsed`, `correct` and `done_reason`. Then write `results/stage2.report.json`:

| Field | Contains |
|:---|:---|
| `systems` | an object `{"A": {"model": ..., "digest": ...}, "B": {...}}` |
| `prompt_version` | the same as in stage 1 |
| `data_sha256`, `questions_sha256`, `harder_sha256` | the fingerprints of the data and of both question files |
| `original`, `harder` | one block each, see below |
| `plan` | `gain` (for example 0.03), `disagreement` ($d$ of the original set) and `questions_needed` |
| `sealed` | `file`, `seed`, `n` and `sha256` |
| `interrupted_runs` | the runs you stopped and resumed, for example `["original_b"]` |

Each block has `n`, `a_correct`, `b_correct`, `only_a`, `only_b`, `a_cut`, `b_cut` (answers that did not end with `stop`), `difference` (B − A), `low` and `high` (the paired 95% interval), all three as fractions like `gain` (0.06, not 6), and `by_type`, where each type has `n`, `a_correct`, `b_correct`, `only_a`, `only_b`, `difference`, `low` and `high`.

Run the checker. It reads your files, not your code. It recomputes every count and interval from your results, checks that the harder questions stay out of the original block, that cut answers are wrong, that the sealed file still matches its fingerprint, and that each line you read was really a disagreement.

```powershell
python projects/a/check.py --stage 2 PATH_TO_YOUR_PROJECT
```

Finally write one page in your README, in this form. The lines are explained in Section 8.8. If you have not read Chapter 8 yet, the line names say enough.

```text
QUESTION     Which local model answers questions about price tables better?
RULE         (written before the run, Rule 4)
SYSTEMS      A = ..., B = ..., digests, settings
DATA         200 questions of 5 types; data file SHA-256
LOOKS        how many times you looked at results on these questions
SCORER       version, and what changed since stage 1
RESULT       A and B with Wilson intervals; B - A with the paired interval
BY TYPE      both scores per type, the slice you named in advance
HARDER       the harder set, in its own line, never added to RESULT
MISTAKES     the disagreement causes, counted
PLAN         questions needed for 3 points; the gain that 200 can show
SEALED       n, seed, SHA-256
NOT SHOWN    what this comparison cannot tell
DECISION     what you do, by your rule
```

## Done when

- [ ] The checker says that all files are consistent.
- [ ] Your three predictions are in the README, dated before the runs, and you wrote next to each one whether it was right.
- [ ] You interrupted a run, resumed it, and saw what a cut last line does to your runner.
- [ ] You can explain each of your 20 disagreements without notes.
- [ ] The harder set has its own block in every file and line where you report numbers.
- [ ] The sealed file is committed, and you have never opened it.
- [ ] You kept one disagreement where your first explanation was wrong, with both explanations.
- [ ] One week later, you rewrote the paired analysis (counts, interval, questions needed) from an empty file, without AI, and it gives the same numbers on your files.

## Say it out loud

1. The paired interval for the total excludes 0. The one for `compare` alone includes 0. May you write "B is better at `compare`"? What may you write?
2. Why did pairing narrow your interval by a lot, or by little? What would make it narrow it more?
3. Your harder set shows a gap of 20 points between the systems. Why is that not a better headline than the original mix?
4. You need 860 questions to see 3 points, and you have 200. What can you still say honestly, and what not?
5. In stage 3 you will measure on the sealed set once. Why once? What do you do if the result disappoints you?
6. After a resume, your results file has 201 lines. What happened, and which numbers in your report are now wrong?

## Next

**Workshop 2** comes after Chapter 8 and this stage. It turns your project into something that others can run: configuration, logs, an API, a test from the loader to the score, Docker and CI. It asks for your rule for unfinished answers, which you set in Step 2. Keep the sealed file sealed through the workshop.

**Stage 3** (`projects/a/STAGE3.md`) comes after the workshop. You choose one frequent mistake from Step 6, try to fix it on the development questions, and then measure the fix once on the sealed set, with the paired interval and the size you planned in Step 7. You report the result even if the fix fails.

## Our trial

When your own analysis and your 20 lines are written, compare them with [our trial](TRIAL2.md). Not before: it shows what we found, and it would choose your slice and your causes for you.
