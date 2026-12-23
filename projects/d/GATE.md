# The data gate: for the reviewer

The gate comes after Chapter 11 and the first run of Project D, and before Part 4. It shows whether the student can handle a file that nobody has prepared for them. You need no knowledge of machine learning to run it, only this page. A friend who programs is enough. **If you are the student, stop reading here.**

## Before

1. Choose a number that the student does not know. This is the seed. Write it down.
2. In the folder of the book, run `python projects/d/make_gate.py SEED A_NEW_FOLDER`. It needs numpy. The student may bring their own code from Project D, the documentation of Python and of the libraries, and nothing else. No AI, no notes, no book.
3. Let them read `CONTRACT.md` aloud, and answer questions about the rules, not about the solution. Then start the clock: 90 minutes.

## After 90 minutes

Run the check. It says which file is wrong and by how many rows. It never shows the answers.

```powershell
python projects/d/make_gate.py --check SEED THE_FOLDER
```

Then watch the student run their program once more, and run the check again. Nothing may change.

## Twenty minutes of questions

Ask all of them. A good answer names rows, files or numbers, not only principles.

1. How many rows did the damaged file have, and where is each of them now? *(Rows in the file = accepted + quarantine. The student should count it in front of you.)*
2. Show me one value that came late. May a forecast for an earlier month use it, when you test your model on the past? *(No. It was published today. A test has to use what was known on each date.)*
3. Why do both rows of a conflict stay out? What would you do if the buyer needs the number today? *(Nobody knows which one is right. Use the last known value, say so, and ask the sender.)*
4. What did the forecast do for the series in quarantine? *(It kept an older value. `last_known` shows it.)*
5. Release, or go back to the last good forecast? Defend it. *(Both can be right. Listen for: how many series are affected, what a wrong number costs, and who is told.)*
6. Your model has the same average error as last month. Which of today's faults would that number not have shown? *(All of them can hide: a few wrong series, copies, an unknown product that was dropped. The targets are also not known yet.)*
7. The power fails while your program writes. What is on the disk, and what does the next run do?

## Passed or not

A pass needs **every** line. There is no partial pass.

- [ ] The check finds nothing wrong, before and after the second run.
- [ ] Every row that stayed out has a line number and the right reason.
- [ ] The last good forecast was reproduced from the history alone.
- [ ] The student explained why a late value may not enter an older forecast.
- [ ] The decision was defended with numbers, and question 6 was answered.
- [ ] No AI and no help, within the time.

If something is missing, write down which line, and what went wrong in one sentence. The student repeats Sections 9.4 to 9.7 or 10.5 to 10.7 for a failed import, and Sections 8.3 and 11.6 for questions 2 and 6. Try again after three days at the earliest, with a **new seed**.

Record the date, the seed, the result and your name in the table of gates in `PROGRESS.md`.
