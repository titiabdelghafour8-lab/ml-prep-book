# Project D, stage 3: run it every month

**You are ready if** the checker accepts your stage 2, and you can explain out loud what your import does when it is killed.

**Time estimate.** About 10 hours for the six steps, 3 for the data gate with its preparation, and then about 1 hour a month. These are estimates, not measurements.

## What you will build

One command that makes the forecast of this month from a clean checkout: import, train, forecast, store. A wrong file changes nothing. An earlier forecast can be brought back in one step. Then you operate it for at least three months, while you study Part 4 and later.

If your stage 2 chose the last value, you run the last value. The machine around it is the same, and the work counts the same.

At the end you can say a sentence like this one, and defend every word of it: "On 30 June my command made run 2026-06-30-a1b2, for September. A clean checkout gives the same forecast. In July the file had a renamed column, the import refused it in a second, and the June forecast stayed in place. I repaired the import, and a test keeps the case."

These numbers are invented. Yours come from your own files.

**Predict before you start.** In your README, with the date: what will go wrong first when somebody else runs your project from a fresh clone? Which month will be your first real incident?

## Rules

1. **A run is never edited.** If it was wrong, make a new one.
2. **Compare values, not bytes.** The hash of a forecast is the hash of its file, written in a fixed order and format. Do not compare model files: they can differ when nothing important has changed (Section 11.10).
3. **A refused file is a success** of your import. Do not make a check weaker so that a file passes. If a check was wrong, write down why, and change it in its own commit.
4. **A month that was missed stays missed.** Never fill in the log later.

## Step 1. One command (3 hours)

The command takes a day, `asof`, and does everything that belongs to it: import what has arrived, build the table as it was known on that day, train the model that stage 2 decided on, and forecast every series for the month three months after `asof`. It writes a new folder `runs/RUN_ID/`:

| File | Contains |
|:---|:---|
| `run.json` | `run_id` (the name of the folder), `made_at`, `asof`, `last_known` (the newest month that was published by then), `target`, `snapshot_sha256` (the hash of stage 1, for all values published by `asof`), `config`, `code_commit`, `model`, `preprocessing` (a list of the steps), `metrics` (numbers, such as the recent error of your model and of the last value), `forecast_sha256`, `model_sha256`, `versions` |
| `forecast.csv` | `place,code,last_known,target,last_value,forecast,method`, one row per series. **Every** city and good of your plan that has a value by then needs a row. More series are allowed. `method` is your model, or `last_value` where the model could not be used |

If a series has no value for the newest month, what do you forecast? Decide it, and let `method` say so. No forecast may be empty.

Then `current.json` says which run is valid: `run_id` and `forecast_sha256`. It changes last (Section 10.6). A run that dies half-way must not leave a folder that confuses the next one: how will you make a folder appear all at once?

Refuse to run with uncommitted code. Otherwise `code_commit` is a lie.

## Step 2. The same result again (2 hours)

Run the command twice in your folder. Then clone your repository into a new folder, add the raw file by its hash, follow your own README word by word, and run it there. Write one line for each into `results/reruns.jsonl`: `run_id`, `at`, `where` (`same folder` or `clean checkout`), `snapshot_sha256`, `forecast_sha256`.

If the clean checkout gives something else, look for: line endings that Git changed, a file that was never committed, the number of threads, a time or a path inside a hash.

## Step 3. A broken release (2 hours)

Make a drill release for the next month, in a separate state. Break its layout: rename a column, or move one. Run the command. The import must refuse the file and say why. No new run appears, and `current.json` is as before.

Then change a unit in some rows only. Did anything ring? If not, you have found your next check. **Keep each break as a regression test.**

## Step 4. Go back (1 hour)

Suppose that a wrong run is already current. Write a second command that makes an earlier run valid again. Before it loads the old model, it checks the stored hash. Then it lets the model forecast once more, and compares with the stored forecast.

Write both cases into `results/incidents.jsonl`, one line each: `at`, `kind` (`drill` or `real`), `fault`, `action` (`refused` or `restored`), `found_by` (which check, or which person), `run_before`, `run_after`, `forecast_sha256_after`, `test`.

## Step 5. The checker and a stranger (1 hour)

```powershell
python projects/d/check.py --stage 3 PATH_TO_YOUR_PROJECT
```

It compares every run with your table, checks that no run was changed after its commit, that the first run uses the decision of stage 2, and that the incidents ended where they should. Then ask a peer to make a forecast from your README alone. Fix every step that needed your help, and keep their notes.

## Step 6. One page (1 hour)

In your README, for your user: what the forecast says, for which month, how wrong it usually is, and what it cannot know. Use the form of Section 11.9. Name the source and the licence. Say "retrospective backtest" for the past, and "forecast" only for months that nobody knew yet.

## The data gate (90 minutes, and 20 of questions)

Take it after your first run, and before Part 4. A reviewer gives you an unseen, damaged file with synthetic prices, and a contract. You repair or quarantine, make a forecast, run everything again, and defend release or rollback. The reviewer needs `projects/d/GATE.md` and chooses the seed. **Do not read `GATE.md` or `make_gate.py` yourself.** You may bring the code of this project. To prepare, run your import on your own planted faults once more, against the clock.

## Three months of operation

Once a month, on a day that you fix now, look for a new release and run the command. Add one line to `results/operations.jsonl`, and commit it in the same week: `month`, `at`, `outcome` (`new forecast`, `no new release` or `refused`), `run_id` (the run that is current afterwards), `note`.

When the target month of an old forecast is published, score it, whatever comes out. Add a line to `results/scores.jsonl`: `run_id`, `scored_with` (the `published` day of the release that you used), `series` (how many cities and goods, without the country), `mae`, `mae_last_value`. These are the only numbers in the whole project that no choice of yours can have seen.

Somewhere in these months, fulfil **one request from another person**: another city, a clearer page, a file format. Note who asked, what you changed, and whether it helped.

```powershell
python projects/d/check.py --operations PATH_TO_YOUR_PROJECT
```

Gate 3 asks for these records.

## Done when

- [ ] The checker says that all files are consistent, for stage 3 now and for the operations after three months.
- [ ] A clean checkout and a peer both got your forecast.
- [ ] A broken file changed nothing, and an earlier run was brought back.
- [ ] You passed the data gate, and the result is in `PROGRESS.md`.
- [ ] One week later, you rewrote the monthly command's order of steps from an empty file, without AI: what is written when, and what a crash leaves at each point.

## Say it out loud

1. What is on the disk if your command dies after training, before the last step?
2. The new forecast is very different from last month's. How do you find out whether it is wrong?
3. When do you go back to an old run, and when do you only refuse a file?
4. Your live error after three months is twice the error of the backtest. What do you conclude from three numbers?
5. Your user asks: "Can I trust it?" Answer in four sentences, without the word "model".

## Next

Part 4 begins with Chapter 12. The project goes on beside it: put the day of your monthly run into your calendar now.
