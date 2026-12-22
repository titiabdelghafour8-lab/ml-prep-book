# Project A, stage 1: build your own test for a language model

**You are ready if** the stream challenge of Chapter 3 passes and you can answer its out loud questions 5 and 6.

**Time estimate.** The seven steps add up to 11.5 to 12.5 hours. Reserve 13 project hours separately, for example 12 in a project week and one the following week for the delayed rewrite. If you need longer, log the overrun and postpone chapter work.

## What you will build

Labs need to know whether a model is good, how sure they are, and where it fails. You will build the smallest honest version of that: 200 questions about Moroccan prices, with answers that your code computes from official data, and a program that asks a model on your own computer and scores it.

At the end you can say a sentence like this one, and defend every word of it: "On 200 questions of five types, the model gets 74% right, with a 95% interval from 68% to 80%, and most of its mistakes are of this kind."

Each question comes with a small table, and the model must answer from the table alone:

```text
Consumer price index (2017 = 100) for (0117) LEGUMES

month   | Fès   | Rabat | Safi
2021-02 | 98.1  | 103.4 | 99.0
2021-04 | 104.7 | 101.2 | 99.0

By what percentage did the index change in Fès from 2021-02 to 2021-04?
Round to one decimal.
```

These numbers are invented. Work out the answer now, by hand, with a calculator. That is the job of your code, 200 times.

## Rules

1. **You write the loader, the questions, the scorer and the statistics alone.** AI may explain an idea, or review a file once you have finished it. Keep a file `AI_USE.md` with one line each time.
2. **Start from an empty folder** outside this book, with its own Git repository. Commit at every step.
3. **Do not open** the code of *Morocco by the Numbers*: its loader reads the same file, and reading it would take the exercise away. The data file itself is fine.
4. Do not reopen `code/ch03/intervals.py` either. Derive the interval again from Section 3.6, then check it with the numbers below.

## Step 1. Set up (30 minutes)

In your new folder, create a virtual environment and install what you need. `openpyxl` reads Excel files.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install openpyxl pytest
```

Download `I_I4166_data.xlsx` (1.1 MB) by hand from [the dataset's page on data.gov.ma](https://data.gov.ma/data/fr/dataset/data_i4166). It is the monthly consumer price index of the HCP, the national statistics office. Its licence is the ODbL: you may use it if you credit the HCP and data.gov.ma, so put that in your README now.

The file is replaced when new months come out. Save the date of your download and the file's SHA-256, a fingerprint that changes if a single byte changes. Without it, you will not know next month whether the model changed or the data did.

```powershell
Get-FileHash I_I4166_data.xlsx
```

You also need Ollama, the program that runs models locally, and one model. `ollama list` shows those you already have.

## Step 2. The loader (2 hours)

Write a function that turns the file into numbers you can look up by city, product and month. Then write tests for it. Look at the raw rows first: the file has at least three surprises.

Check your loader against these values, from the file published on 30 October 2026:

| City | Product | Month | Index |
|:---|:---|:---|---:|
| National | (GR) GENERAL | January 2017 | 99.4 |
| Agadir | (0111) PAIN ET CEREALES | January 2020 | 101.6 |
| Fès | (01), all food and soft drinks | August 2025 | 135.6 |
| Dakhla | (01), all food and soft drinks | August 2026 | 124.7 |

You should find 19 places (the country and 18 cities), 148 products, 116 months and 2,744 series. If you have fewer products, look for names that appear twice, such as `(022) TABAC` and `(0220) TABAC`. If you have fewer than 148 in some cities, that is correct: not every city has every product.

**What does the number mean?** Every series is 100 on average in 2017. So 135.6 in Fès and 124.7 in Dakhla do *not* say that food costs more in Fès. They say how much prices have moved *in each city* since 2017. Never write a question that gets this wrong. This is the first thing an economist would check.

## Step 3. The questions (3 hours)

Write a generator that produces `questions.jsonl`, one JSON object per line, always the same for the same seed. Make 40 questions of each type:

| `type` | The question asks for | Answer |
|:---|:---|:---|
| `lookup` | one number from the table | a number |
| `change` | a change in percent between two months | a number, one decimal |
| `compare` | the city where the index rose most between two months, in percent | a city |
| `count` | in how many of the cities shown the index was higher in one month than in another | a whole number |
| `missing` | a city or a month that is *not* in the table | `not available` |

Each object needs `id`, `type`, `product`, `question`, `context` (the table, as text) and `answer`. Show the product's code as well as its name.

Five rules make the difference between a test and a toy:

1. **One right answer.** In `compare`, reject a table where the first two cities are tied or nearly tied. Rounding would decide.
2. **No free points.** Many prices did not move for years. In our first draft, 213 of 400 `change` questions had the answer 0.0. Reject tables in which nothing happens.
3. **No copies.** Two questions about the same table stand or fall together, so they count for less than two (Section 3.2). Use at most 5 questions per product.
4. **Know the score of a fool.** For each type, work out what a program gets that always gives the most common answer. A model must beat that, not zero. Look for rules, not only for answers: in our first draft, one type asked for the month with the highest index, and "the last month shown" was right 19 times out of 40, because prices tend to rise.
5. **Hard enough to fail.** With tables of 5 cities and 6 months, a model of 8 billion parameters got 89 of the first 90 questions right. A test that everyone passes measures nothing. Use 10 cities and 12 months, and look at your first 50 results, some of each type, before you go on.

**Now do 20 questions by hand**, four of each type, with a calculator and the table, before you run any model. If your answer and the file disagree, find out who is right. Almost every test set has wrong answers in it, and this is the cheapest moment to find yours.

## Step 4. The runner (2 hours)

Write a program that sends each question to the model and saves everything it says. Ollama listens on `http://localhost:11434/api/chat`. [Its documentation](https://docs.ollama.com/api/chat) shows the format, and Python's `urllib` or the `requests` package is enough.

- Use `"stream": false`, temperature 0 and a fixed seed, and write both in the report. Some models can "think" before they answer. Decide whether that is on, and write it down too.
- Tell the model to finish with one line of a fixed form, such as `Answer: ...`, and what to say when the table does not contain the answer.
- Save the **raw text** of every answer. You will change your scorer several times, and you should never have to ask the model again for that.
- The program will stop in the middle at least once. Starting it again must continue, not begin again.
- A crash or a cut answer is a result, and it counts as wrong. Leaving it out would raise the score. But make sure that the model ran out of words, and not your program. We first stopped every answer at 600 tokens. After 105 questions the model had 8 mistakes, all in `compare`, and all 8 were answers that we had cut. With a limit of 2,500 it got 7 of those 8 right. Ollama tells you in `done_reason`: `stop` means that the model finished, `length` means that it was cut. Save that field, and count the cut answers in your report.

Try 10 questions first. On our laptop (RTX 4070, 8 GB of GPU memory) they take about a minute. All 200 took 34 minutes with `ministral-3:8b` and 42 minutes with `qwen3.5:9b`. Close other programs that use the GPU first: a 3D editor made the same model many times slower.

## Step 5. The scorer (2 hours)

The scorer reads the raw text, finds the final answer, and compares it with the truth. It is a measuring instrument, so test it before you trust it. Decide what it should say for each line below *before* you write it. These are the choices that this brief recommends:

| True answer | The model's last line | Score |
|:---|:---|:---|
| 6.7 | `Answer: 6.7%` | right |
| 6.7 | `Answer: **+6,7 %**` | right |
| 6.7 | `Answer: 6.8` | right: 0.1 is allowed, for rounding on the way |
| 6.7 | `Answer: -6.7` | wrong |
| 6.7 | `Answer: between 6 and 7` | wrong |
| 6.7 | `The change is 6.7` | wrong, and counted apart: it ignored the form |
| Fès | `Answer: Fes` | right |
| Fès | `Answer: Fès or Rabat` | wrong |
| not available | `Answer: Not available.` | right |
| not available | `Answer: 101.2` | wrong, and the most serious kind: it invented a number |

For `lookup` and `count`, allow no difference at all.

Write each result to `results/stage1.jsonl` with `id`, `raw`, `parsed` (the answer you found, or `null`) and `correct` (`true` or `false`).

## Step 6. The report (1 hour)

Write `results/stage1.report.json` with `model`, `prompt_version`, `data_sha256`, `n`, `correct`, `accuracy`, `low`, `high`, and `by_type`, where each type has its `n` and `correct`. `low` and `high` are the 95% Wilson interval. Check your function:

| Right | Questions | Interval |
|---:|---:|:---|
| 148 | 200 | 0.675 to 0.796 |
| 32 | 40 | 0.652 to 0.895 |
| 40 | 40 | 0.912 to 1.000 |
| 3 | 40 | 0.026 to 0.199 |

Then run the checker from the book's folder. It reads your files, not your code:

```powershell
python projects/a/check.py PATH_TO_YOUR_PROJECT
```

**Look at the interval for one type alone.** With 40 questions, it is more than twice as wide as the one for all 200. So be careful with a sentence such as "it is better at `compare` than at `count`".

## Step 7. Read the mistakes (1 to 2 hours)

This is the step that people skip, and the one that interviewers ask about. Draw 20 wrong answers at random, with a seed, or take them all if there are fewer. For each one write a line: what went wrong, and **whose fault it was**.

- **The question's:** ambiguous, or the stored answer is wrong.
- **The scorer's:** the model was right and you marked it wrong.
- **The model's:** what did it do? It read the wrong row, calculated badly, invented a number, or ignored the form.

Correct the first two kinds, score again from the saved text, and write down how much the number moved. Then also read 10 answers marked *right*, because scorers fail in both directions.

**Our trial, for comparison.** Read it only when your own 20 lines are written. Our questions follow the same rules as yours, but they are not the same questions, so your numbers will differ.

| | lookup | change | compare | count | missing | all 200 | 95% interval |
|:---|---:|---:|---:|---:|---:|---:|:---|
| `ministral-3:8b` | 40 | 40 | 37 | 25 | 40 | 182 | 0.862 to 0.942 |
| `qwen3.5:9b` | 40 | 39 | 39 | 36 | 40 | 194 | 0.936 to 0.986 |

Three things were worth more than the two totals:

1. **The mistakes have a pattern.** In `count`, the two models made 19 mistakes, and all 19 answers were too *low*. The models copy the right numbers from the table, and then write lines such as "108.5 < 108.2, no" or "113.2 < 110.3, no". They miss increases. You cannot see this in an accuracy. You see it after reading five answers.
2. **The scorer can decide who wins.** `ministral-3:8b` writes "3.5%" where the file says 3.5. A scorer that compares the text exactly marks all 40 of its `change` answers as wrong, and gives it 142 instead of 182. `qwen3.5:9b` writes the number alone and keeps its 194. The gap between the models would look like 26 points, and it is 6.
3. **Most of the test measures nothing.** Three of the five types are at or near 40 of 40 for both models. They cannot show which model is better, and they cannot show that your next prompt is worse. Keep a few as a check that nothing is broken, and make the rest harder in version 2 of your questions: for example, the largest change over *all* cities and months, or a count with a condition on two months.

## Done when

- [ ] The checker says that all files are consistent.
- [ ] The loader and the scorer have tests, and you have seen each test fail once.
- [ ] You solved 20 questions by hand, and every disagreement is explained.
- [ ] You have read at least 20 wrong answers (or all), and can explain each one without notes.
- [ ] Someone can clone the repository, follow the README, and get the same `questions.jsonl`.
- [ ] The README gives the result with its interval, the model, the date, the credit for the data, and what the test does **not** show.
- [ ] One week later, you rewrote the scorer or the loader from an empty file, without AI. Toss a coin to choose which.

## Say it out loud

1. Why does your interval say nothing about questions of another kind, or about another month of the dataset?
2. You changed the scorer, and the accuracy rose by 4 points. Is the model better?
3. You have improved the prompt six times on these 200 questions. What is wrong with the final score? (Section 3.7)
4. Your `missing` questions have a much lower score than the rest. Why is that worse than a low score on `change`?

## Keep as evidence

The repository, the number with its interval, one wrong answer in *your own* test that you found and fixed, and one decision you can defend, such as the 0.1 allowed for rounding.

## Next

Stage 2 (`projects/a/STAGE2.md`) comes after Chapter 5: a second system answers the same questions, and you decide whether the difference is real. Keep every raw answer and its `done_reason`, because you will need them. Do not improve the prompt yet. That is stage 3, and it needs questions that you have not looked at.
