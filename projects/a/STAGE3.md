# Project A, stage 3: fix one mistake, measure it once, ship it

**You are ready if** the stage-2 checker accepts your project, the Workshop 2 checker accepts your service, your sealed file still has the SHA-256 that you wrote in stage 2, and you can answer question 5 of stage 2 out loud without notes.

**Time estimate.** About 17.5 hours of your own time: 16.5 for the seven steps below and 1 for the rewrite a week later. Your laptop also runs the model for 5 to 6 hours while you do something else: 1 to 2 on development questions and about 4 for the two sealed runs. Plan 18 project hours. If you need longer, log the overrun.

## What you will build

In stage 2 you found what goes wrong. Now you try to repair one frequent mistake of the system you would ship, on the questions you have already seen, and then measure the repair once, on 600 questions that played no part in any choice. Then you ship: one command that anyone can run from a clean checkout, a one-page report, and a short post.

At the end you can say a sentence like this one, and defend every word of it: "On 600 sealed questions, the new prompt is right 2.5 points more often than the old one, paired 95% interval +0.9 to +4.1. It fixed 19 answers and broke 4, two of them in a type we did not aim at. We ship it: our rule asked for a lower end above +0.5 points."

These numbers are invented. Yours come from your own files.

**Predict before you run.** Write three guesses in your README now, with the date. How many points will the fix gain on the sealed set? How many sealed answers will it break? Will the interval exclude 0?

## Rules

1. **The same as before.** You write the code alone. AI may explain an idea or review a finished file. One line in `AI_USE.md` each time.
2. **Develop on development questions only.** The original 200 and the harder set are for trying ideas, as often as you like. The sealed file stays closed until Step 5.
3. **Change one thing.** Same model and digest, same settings, same scorer, same questions. Only the fix differs between the two systems. A format fix may need a parser for its new format: then that parser is part of the fix, and you say so.
4. **Count your looks.** Every time a program shows you a score that you have not seen before, that is a look. Your tool writes it down, not your memory. A rerun that reproduces a score exactly is a check, not a look.
5. **Plan, commit, then run once.** The rule, the analysis and the two versions are committed before the first sealed answer exists. Each version runs on the sealed set once, and you report what comes out, also when the fix fails.

## Step 1. Choose the mistake (1 hour)

Take the system that your stage-2 rule chose. Go back to your disagreement lines and your 20 wrong answers, and count its mistakes by cause, on the original mix only. The harder set may show bigger causes, but the sealed set has the five original types, so a fix for a harder type cannot show there.

For the cause you choose, compute the **ceiling** (Section 8.7): if every one of these mistakes vanished, how many points would the system gain on the original mix? Put it next to the gain that 600 sealed questions can see. That gain depends on how often the baseline and the fix will disagree, which you do not know yet: take the rate between your two models in stage 2 as a first guess, and compute it again in Step 4 from your development runs. If the ceiling is below that gain, the sealed run can still show a large slice effect and rule out harm, but it cannot show a gain on the total. Write that down now, not after the result.

## Step 2. Bring Workshop 2 into your project (3 hours)

Your stage-2 code ran. Now it must run for someone else, and explain every number. Apply what the workshop taught to your own repository:

- **A config file** with the model, its full digest, the options and the URL. The prompt lives in versions: the stage-1 prompt keeps its name from stage 2 (`prompt_version`), word for word, and you never edit a version, you add one.
- **A structured log** of each run, one JSON line per event, with the time, the git commit, the server version, the prompt version and the question file. In stage 3 you will need it to show which runs were interrupted.
- **Timeouts and retries.** A request that reached the server and failed, after its retries, is a result and counts as wrong. A server that is not running is not: the runner must stop and record nothing. In our trial the model server stopped between two runs, and our runner wrote 14 "crashed" answers in three minutes before we noticed. Without the change they would have counted as 14 mistakes of the model.
- **A test from the loader to the score** on a few saved answers, with one cut answer that looks right.
- **Exact bytes.** Clone your repository into a new folder: the sealed file must keep its fingerprint (stage 2, Step 8).

## Step 3. Develop the fix (3 hours of your time, 1 to 2 hours of laptop)

Read five wrong answers of your cause again, from the end. At which line does each one go wrong? Write a fix for that line. Most fixes are one of three kinds:

| Kind | Example | The system is now |
|:---|:---|:---|
| a prompt | "name the row and the column of each value before you use it" | the same model, a new prompt version |
| a format | the model must give a table of cities and values first | the same model, a new format and a new parser |
| a tool | your code does the comparison that the model got wrong | model plus calculator |

All three are allowed. Say which one you built, in one sentence that names the new system. If code does the arithmetic, you no longer measure what the model can do, and a reader must know it.

Try the fix on the development questions. First on the questions of your cause, then on **all** of them, original and harder: a fix can harm another type, and make answers longer, so that more get cut. Read ten answers of each other type as well, not only their scores: a fix can change *how* the model works and still give the right answer on your development questions, until it meets a question where the new way fails. Each time your tool prints a score, it appends a line to `results/looks.jsonl`:

```json
{"look": 3, "at": "2026-12-20T09:40:12+00:00", "set": "original", "prompt_version": "2", "n": 200, "correct": 195}
```

`set` is `original`, `harder` or `sealed`. A rerun that gives the same numbers is a check, not a new look. Never delete a line: a look you regret is still a look.

Stop when the fix does what you meant on the development questions and harms nothing that you can see. Every extra round makes its development score a little more optimistic (Section 3.7). That is why the score that counts comes from the sealed set.

## Step 4. Write the plan, and commit it (1 hour)

Write `plan3.json` before the sealed run:

| Field | Contains |
|:---|:---|
| `written_at` | now, in ISO form with the zone, such as `2026-12-20T10:00:00+00:00` |
| `model`, `digest` | the system you improve, as in stage 2 |
| `baseline`, `fix` | the two prompt versions; the baseline is your stage-2 prompt, with its stage-2 name |
| `fix_in_words` | one sentence that names the new system: what changed, and who does the arithmetic |
| `sealed_sha256` | the fingerprint of the sealed file, computed now |
| `ship_if_low_above` | your rule as a number: ship the fix if the lower end of the paired interval on all sealed questions is above it |
| `rule` | the same rule in words, with what you do in each case |
| `expected_slice` | the one type of the sealed set that you expect to move |

Add the disagreement rate between the two versions on your development questions, and the gain that 600 questions can see at that rate. Add anything else that you will be tempted to choose later: which interval (paired, on all sealed questions), what happens to cut answers (wrong, for both), how many disagreements you will read. Then commit it. Stage 3 needs Git, and the checker reads its history: the last commit that changed `plan3.json` must come before the commit that adds the sealed answers, and before the time of the first sealed answer. The sealed file must have one commit, from stage 2, and none since. A plan in a file with a date proves nothing. A plan in a commit before the result is evidence.

Make your runner refuse to touch the sealed file unless the plan is committed and the version is one of its two.

## Step 5. Run the sealed set, once (1 hour of your time, about 4 hours of laptop)

1. Compute the SHA-256 of the sealed file. It must equal the one in stage 2 and in the plan.
2. Run the baseline on all sealed questions, then the fix, into `raw/sealed_base.jsonl` and `raw/sealed_fix.jsonl`: one line per answer with `id`, `raw`, `done_reason`, `prompt_version` and `at`, the time the answer arrived. Same runner, same settings. Do not score the first run while the second one is running: there is nothing you could do with that number, except be tempted.
3. Stop one of the two runs on purpose and resume it. The log must show it.
4. When both are complete, score both, once, with one command. Compute the SHA-256 again.

Write `results/sealed_base.jsonl` and `results/sealed_fix.jsonl` with `id`, `raw`, `parsed`, `correct` and `done_reason`, one line for every sealed question, in the order of the sealed file. Then delete both results files and score again from the raw text: the numbers must not move.

## Step 6. Analyse it (2.5 hours)

Write `results/stage3.report.json`:

| Field | Contains |
|:---|:---|
| `model`, `digest` | as in the plan |
| `baseline`, `fix` | `{"prompt_version": ...}` each |
| `development_looks` | the number of looks in your log that are not on the sealed set; exact repeats count once |
| `sealed_sha256_before`, `sealed_sha256_after` | the two fingerprints of Step 5 |
| `sealed` | one block with the fields of `original` in stage 2: A is the baseline, B is the fix, all fractions |
| `decision` | `ship` or `keep`, by your rule |
| `interrupted_runs` | the sealed runs that you stopped and resumed: `sealed_base`, `sealed_fix` or both |

The headline is the paired difference on all sealed questions, with its interval. Nothing else decides. Then:

- **By type.** Give the five slices with their intervals. Your expected slice is a test, because you named it before. The other four are questions: if one of them excludes 0, that happens by chance about one time in five even when nothing changed (stage 2, Step 3).
- **Fixed and broken.** Read every sealed question that only one system got right, or 30 drawn with a seed if there are more. Read the broken ones first. Are they the same mistake in a new place, a new mistake, or noise?
- **Cut answers.** Count them for both systems. A fix that writes more can run into the word limit.
- **The failure.** Find the one thing that went worse, and explain it. If nothing went worse, look harder: in the slices, the cut answers, the time per answer.

Run the checker. It recomputes the counts and the paired intervals from your files, checks the fingerprints, that both runs cover the same sealed questions, that the results match the raw answers, that cut and crashed answers are wrong, that the sealed file never changed in Git, that the plan was committed before the first sealed answer, that each version met the sealed set once and no other version met it, that your look log only grew, that your decision follows your rule, and that your development looks are reported.

```powershell
python projects/a/check.py --stage 3 PATH_TO_YOUR_PROJECT
```

It cannot judge whether your look log is complete, whether your one sentence names the system honestly, or your post. Those are checked by people.

## Step 7. Ship (5 hours)

**One command.** A stranger with your repository and Docker, but without your GPU, must get your numbers. Build an image that runs the final comparison from the committed raw answers and prints the same report: scoring and statistics, not the model. Write the command in the README, for example:

```powershell
docker build -t a3 .
docker run --rm a3
```

Make the comparison fail loudly if it does not reproduce `results/stage3.report.json`. Then clone your repository into a new folder and run the command there. Write the Python command without Docker as well. Ask a peer to run it from the README, as in Workshop 2, and fix every step that needed your help.

**The one page.** Write it in your README in the form of Section 8.8:

```text
QUESTION     Does the fix make the shipped system more often right?
RULE         from plan3.json, with the commit that holds it
SYSTEMS      model and digest; baseline = the stage-2 prompt; fix = fix_in_words
DATA         600 sealed questions, seed, SHA-256 before and after
LOOKS        development looks, counted; sealed looks: one per version
SCORER       unchanged since stage 2
RESULT       both scores with Wilson intervals; fix - baseline, paired interval
BY TYPE      the five slices; the one named in advance
MISTAKES     fixed and broken, counted by cause
FAILURE      what went worse
NOT SHOWN    what this cannot tell
DECISION     ship or keep, by the rule
```

**The post** (Milestone M2, Section 8.15). One page for a reader who knows nothing about your project: the question, the baseline, the paired change with its interval, the sampling unit (a question, and up to five questions share a product), one failure, and why you ship the change or keep the baseline. Link the repository and the command. Have someone read it before you publish it, and keep their comments.

## Done when

- [ ] The checker says that all files are consistent.
- [ ] Your three predictions are in the README, dated before the sealed run, each marked right or wrong.
- [ ] The plan was committed before the first sealed answer, and you never opened the sealed file.
- [ ] You interrupted a sealed run and resumed it, and you rescored both runs from the raw text with the same numbers.
- [ ] A clean clone gives the same sealed fingerprint, and the documented command prints your report.
- [ ] A peer ran the command from the README. Their notes and your answers are in `REVIEW.md`.
- [ ] The one page and the post report the failure, and the decision follows the rule, whatever it is.
- [ ] One week later, you rewrote the sealed comparison (counts, paired interval, decision) from an empty file, without AI, and it gives the same numbers.

M2 needs more than this list: Section 8.15 says what. The checker never marks it done.

## Say it out loud

1. Your fix gained 9 points on the development questions and 1.5 on the sealed set. Name two reasons, and say which one your look log supports.
2. The interval on the total includes 0, and the one for your expected slice does not. What may you write, and what decision does your rule give?
3. Another slice, which you did not name, excludes 0 in the wrong direction. What do you do with it now, and what would you need before you call it a finding?
4. Your fix moved the arithmetic into code. Is the comparison with stage 2 still about the model? What would you write in SYSTEMS?
5. A friend proposes to run the sealed set again with a small change, "just to see". What would that cost, and what would you need instead?
6. Your server stopped during the run, and 30 answers are marked as crashed. Are they mistakes of the model? How does your runner decide?

## Next

Milestone M2 (Section 8.15) asks for the container, the peer's run and the post. Project A ends here. Keep the repository, the plan's commit, the raw answers of both sealed runs and the post: later chapters refer to them.

## Our trial

When your report and your analysis are written, compare them with [our trial](TRIAL3.md). Not before: it would choose your fix for you.
