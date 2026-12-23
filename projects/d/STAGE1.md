# Project D, stage 1: a table that you can trust

**You are ready if** you have finished Chapters 9 and 10, Exercises 9.4, 9.5, 10.5 and 10.6 are green, and your loader of Project A, stage 1, still reads the price file.

**Time estimate.** About 14 hours of your own time. This is an estimate, not a measurement. If you need longer, log it.

## What you will build

In three stages you build a forecast of food prices in Moroccan cities, and then you *run* it, every month, for at least three months. Stage 1 has no model. You find out what the price file really says, look for a second source, and write an import that survives a crash and refuses a wrong file.

At the end you can say a sentence like this one, and defend every word of it: "My table holds 41,300 values from two releases. Of the last file, 212 values are in quarantine, for three reasons. I killed the import at five points, and the values after the rerun were the same. I assume that a month is published after so many months, for these two reasons, and here is what could be wrong with each."

These numbers are invented. Yours come from your own files.

**Predict before you look.** Write three guesses in your README, with the date. What share of the prices does not change from one month to the next? After how many months is a month published? Has the office ever changed an old value?

## Rules

1. **You write the core alone**: SQL, checks, import, later the cutoffs, features and the rerun. AI may explain an idea or review a finished file. One line in `AI_USE.md` each time. Reuse your loader of Project A.
2. **Raw files are never edited, and never published.** Read the licence in the metadata of the dataset. Put a script and a hash into Git, not the file. The metadata file can hold e-mail addresses of staff: keep it out too.
3. **Leave the newest months alone.** In stage 2 you seal the last 18 months or more. So look at *values* only up to an earlier month, and write it down (`audited_to`). Counting rows of the later months is allowed. Plotting them, or listing their largest changes, is not.
4. **A tool writes every time and every count.** Never type them.

## Step 1. The decision (1 hour)

Name one real kind of user, such as somebody who plans the food budget of a school canteen. Write down: which decision they take, when, what they do today without you, and what a wrong forecast costs them in both directions. The forecast will be for the month **three months after the month in which you run it**. If your user needs something else, choose another user.

## Step 2. Audit the price file (3 hours)

Answer with queries and numbers, not with impressions:

- What is one row, and what is one value? Which labels are places, and which one is not a city?
- Do the labels of the goods form levels? Would an average over all rows count some prices more than once?
- What is the unit? What does 104 mean, and may you compare two cities by it?
- How many series and months? What is missing, and *how* is it missing: an empty cell, or a row that does not exist?
- Which share of the monthly changes is exactly 0? What does that mean for a model that is judged by its MAE (Section 11.7)?

**When is a month published?** This number decides what your model may know (Section 11.2), so do not guess it. Collect at least two pieces of evidence, and write the weakness of each beside it. The date in the metadata is one observation, and perhaps only the day of an upload. Look for the release calendar of the statistical office, open it, and note what it says. Then choose a lag in months, and call it an assumption.

**Were old values ever changed?** Search for an older version of the file: your own from Project A, the Git history of your projects, a colleague. Compare value by value. If you find none, the honest answer is "not visible", and not "none". From today on, keep every release.

## Step 3. A second, messier source (3 hours)

The price file is unusually clean. Real work is not. Find a public source that could plausibly say something about food prices, and that is a mess: many files, daily numbers, people who typed them. Weather, water, transport and market reports are places to look.

Load it, and count its faults: at least three kinds, each with a number and an example. Then decide whether it may enter your forecast. Ask three questions: would it have been there in time, on each date of the past? Does it cover your cities? Is there evidence that it helps, apart from a story? **A justified "no" earns full credit.** So does a "yes".

## Step 4. The database and the import (4 hours)

Design the tables so that every version of a value is kept with the day on which it was published (Section 9.7). Then write one command that imports a release:

- it stores the raw file under its hash, and lists it in a manifest (Section 10.4)
- it refuses a file that is wrong as a whole, and puts single values into quarantine with a reason (Section 10.5)
- it is all or nothing, and running it again changes nothing (Sections 9.9 and 10.6)
- it accounts for every value: added, late, revised, unchanged or in quarantine

"Late" is a value for an old month that you did not have. "Revised" is a new value for a month that you had. You have only one real release today, so build others for the test: cut the real file at an earlier month, and call it a drill in its name. Never mix drills into your real table.

## Step 5. Break it (3 hours)

**Kill it.** Stop the import at three different steps at least, with a process that dies (`os._exit`), not with a friendly exception. Run it again, and compare the hash of the *values*. Import the same file twice, and compare again.

**Plant faults.** For each fault below, make a broken copy of a drill file, and write a test that expects the right reaction. Write down what your import did *before* you repaired it. We would be surprised if all six were right at once. Ours were not.

| `fault` | `expected` |
|:---|:---|
| `renamed column` | `refuse` |
| `changed unit` | `refuse` |
| `duplicate key` | `quarantine` |
| `unseen category` | `quarantine` |
| `late value` | `accept` |
| `revised value` | `accept` |

Think about "changed unit" for a while. It can happen to the whole file, to one series, or only to the new month. Section 10.5 shows why one check does not see all three. For this table, test a change that touches the whole new month.

## Step 6. The files for the checker

| File | Contains |
|:---|:---|
| `export/values.csv` | `place,code,month,published,value`: every version of every value in your table. `month` as `2024-03`, `published` as a day, `2024-05-31`. Keep it out of Git |
| `releases/manifest.csv` | `file,published,evidence,sha256`, in the order of `published`. `evidence` says how you know the day |
| `audit.json` | `user`, `decision`, `error_cost`, `grain`; `snapshot` (the `published` day of the release that you audited); `audited_to`; `series`, `months`, `values`, `first_month`, `last_month`, `missing_values`; `unchanged_share` (a fraction, up to `audited_to`); and the five objects below |
| `lag` | `months`; `evidence`: a list of `source`, `date`, `shows`, `weakness`; `calendar`: `source`, `opened`, `says` |
| `revisions` | `visible` (true or false), `searched` (a list), `conclusion` |
| `licence` | `id`, `stated_in`, `attribution` |
| `second_source` | `name`, `publisher`, `faults`: a list of `fault`, `count`, `example`; `verdict`: `yes` or `no`; `reasons`: at least two, with numbers |
| `results/imports.jsonl` | one line per release: `sha256`, `published`, `delivered`, `added`, `late`, `revised`, `unchanged`, `quarantined` |
| `results/quarantine.csv` | `sha256,line,values,reason`: `values` is how many values this entry excludes |
| `results/import_drill.json` | `uninterrupted_sha256`, `same_file_twice_sha256`, `kills`: a list of `step`, `after_rerun_sha256` |
| `results/planted.jsonl` | one line per fault: `fault`, `expected`, `got`, `test` (the test file), `before_repair` |

**The hash of the values.** Take the lines of `export/values.csv` without the header, up to the day of the snapshot, exactly as they are in the file. Sort them as text, end each one with a line feed, and take the SHA-256 of all of it in UTF-8. No file name and no time goes in.

```powershell
python projects/d/check.py --stage 1 PATH_TO_YOUR_PROJECT
```

The checker recomputes the counts, the balance and the hash. It cannot judge your user, your evidence for the lag, or whether you looked at the newest months. A person does that: give your `audit.json` to a peer, and ask them to attack the lag.

## Done when

- [ ] The checker says that all files are consistent.
- [ ] Your three guesses are in the README, each marked right or wrong.
- [ ] You killed the import and it recovered, and you saw each planted fault pass or fail with your own eyes.
- [ ] A peer attacked your evidence for the lag, and you wrote down what they said.
- [ ] One week later, you rewrote the as-of query and the balance of an import from an empty file, without AI.

## Say it out loud

1. What is the grain of your main table, and which three columns are not enough as a key?
2. How do you know when a month was published? What would change your mind?
3. A new file has the same columns, and all values of the new month are 10% too high. What does your import do?
4. Your second source: why yes, or why no?
5. The laptop dies during an import. What is on the disk, and what does the next run do?

## Next

**Stage 2** (`projects/d/STAGE2.md`) comes after Chapter 11. You build features and models, test them at rolling origins, and open the sealed months once.
