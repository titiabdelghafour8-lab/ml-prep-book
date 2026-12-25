---
pagetitle: "Chapter 0. Start Here"
lang: en
---

# Chapter 0. Start Here

**Keep `index.html` open while you study.** It sits in the book's folder and links every chapter, exercise, hint and practice problem. It also remembers which steps you have done. If the file is missing, you have a fresh copy of the book: run `python tools/build.py all` once. That needs pandoc and XeLaTeX.

Read this chapter once, in one evening. It explains how to use the book, sets up your computer, and finds out which chapters of Part 1 you can skip.

## 0.1 What the book does, and what you do

The book explains, shows tested code, sets problems and checks your answers. It cannot do the part that makes you good: solving without help, building, and letting other people criticize your work. Reading alone gives a feeling of understanding that disappears in front of an empty file. So every chapter ends in front of an empty file.

## 0.2 How to study a chapter

1. **Read with the computer open.** When the text prints a result, change one thing and predict the new result before you run it.
2. **Do the exercises.** Work for 15 minutes before opening a hint, and read only one hint at a time. Read the solution after you pass the tests, or after the last hint. Then compare it with yours.
3. **Do the open investigation.** It has no tests, because real problems do not come with any.
4. **Do the three timed coding problems**, one per day. They have little to do with the chapter. Coding interviews often use problems like these, and speed comes from regular practice. Say your plan and its cost before you type.
5. **Answer the questions out loud**, standing, without notes. If you get stuck, you have found what to reread.
6. **Wait three days, then do the stream challenge** from an empty file. The wait is the point: it tests what stayed.
7. **Write three lines in `PROGRESS.md`**: what you can do now, what is still weak, and how many hours it took.

### Plan one week at a time

Start with the hours university leaves you. These are examples in hours. A project replaces study time. Give an unfinished chapter another week. Use the reserve in the outline when debugging or exams delay you.

| Week | Read | Solve | Investigate | Timed | Recall | Build | Outside | Total |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 4 | 4 | 2 | 3 | 2 | 0 | 0 | 15 |
| Project | 0 | 0 | 0 | 1 | 1 | 12 | 1 | 15 |
| Exams | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 2 |
| Catch-up | 1 | 3 | 1 | 1 | 2 | 1 | 1 | 10 |

Read includes derivations and running code. Solve includes debugging. Timed includes practice problems. Recall includes oral answers and the delayed challenge. Build includes tests, reports and maintenance. Outside includes papers, applications, reviews and interviews. Move time between columns for a deadline and keep the total fixed for that week. A project week can carry one timed problem and a due challenge. Schedule the other two later.

**First two weeks at this pace.** In week one spend five hours on setup, the test below and checking your answers. Use ten for Chapter 1. Read Sections 1.2 to 1.9, predict the views in 1.1, implement Exercise 1.2, and start the other core exercises. Try the first timed problem. In week two use five hours to finish the core work including repair 1.6, investigate, finish timed practice and answer out loud. Leave three days before the challenge. Use the other ten hours for Chapter 2 through conditioning and the first exercises. Carry unfinished work forward. If you pass a skip test, use the saved reading time on its investigation and weak points.

**Each week** redo one exercise from the previous chapter and one from a month ago when available. Start from an empty file. After two chapters replace the estimates with actual times in `PROGRESS.md`. Track the reason for each overrun. Check the remaining work against your graduation date and exam calendar.

**Read the outline before a project.** E means essential and S means specialization. The data gate after Chapter 11 asks you to restore a forecast after a bad import. Keep evidence of each failure and fix. Later gates test training, a transformer, systems and interviews. Check the status file for material still being written.

## 0.3 Using AI without fooling yourself

You will be interviewed and judged on what you can do alone. But AI tools are part of the job, and refusing them would also be a mistake. The line is simple:

| Situation | Allowed |
|:------------------------------------------------|:-------------------------------------------|
| Exercises, investigations, timed coding, stream challenges | no AI at all |
| A passage you do not understand, after two readings | ask for another explanation, then close it and write your own |
| After you finish an exercise | ask for a critical review of *your* code |
| Projects | you write the core alone; AI may explain ideas, review finished code and help with setup files |

One test settles the doubtful cases: *could I write this again tomorrow, alone?* Work that fails the test can still be useful, but it is not evidence of your skill. If you show it, say that AI made it.

## 0.4 Set up

`SETUP.md` shows how to install the book on Windows, macOS and Linux. After it, the folder `.venv` contains the Python environment of this book. Turn it on in every new terminal, from the book's folder. In Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS, write `source .venv/bin/activate`. Then check that everything works:

```bash
pytest code                          # should pass: this is the book's code
pytest exercises --solutions         # should pass: the reference solutions
pytest exercises/ch01                # should FAIL: these are yours to write
```

Everything up to Chapter 13 runs on a CPU. Section 13.1 shows how to use an NVIDIA GPU if you have one. Budget local model runs for Project A separately.

Open a terminal in the folder containing this book. Run `git status` to check your starting point. Create a branch for your answers and use `git diff` to inspect edits before saving a change in Git. Keep the book private.

```bash
git switch -c my-answers
```

::: {.note title="Windows"}
If `pytest` is not found, write `python -m pytest` instead. If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. It changes only the terminal you are in.
:::

The two commands are not identical: `python -m pytest` also puts the current folder on Python's search path `sys.path`, so it can import a package from that folder that plain `pytest` cannot find. Workshop 1 (step 1) depends on this difference.

## 0.5 Which chapters can you skip?

Take this test before you start: 90 minutes, pen and paper, no computer and no notes. There are three questions per chapter. Answers are in `solutions/part1/SKIP_TEST.md`.

**You may skip a chapter's text if** its three answers are all right *and* you pass its stream challenge within the time limit. Do its open investigation anyway. With two right answers, read only the sections you missed, then do the exercises.

Keep your answer sheet. Repeat the test after Part 1 and compare. A low first score is normal, and it is the best record of progress you will have.

```{=latex}
\newpage
```

**Chapter 1**

1. What is `a.sum()` at the end?

```python
a = np.arange(12).reshape(3, 4)
b = a[:, ::2]
b += 100
c = a[[0, 2]]
c[:] = 0
```

2. `x` has shape `(8, 5)`. What does `x / x.sum(axis=1)` do? And when `x` has shape `(5, 5)`? Write the correct line.
3. Two `uint8` values are 200 and 100. What is their sum in `uint8`? And what is $16{,}777{,}216 + 1$ in `float32`?

**Chapter 2**

4. Fit $y = wt$, without intercept, to the points $(1, 1)$ and $(2, 3)$ by least squares. Show that the residual is orthogonal to the inputs.
5. Give the singular values of $\begin{pmatrix} 0 & 3 \\ 2 & 0 \end{pmatrix}$, its condition number, and the closest matrix of rank 1.
6. The condition number of $X$ is $10^5$. About how many correct digits can you expect from the normal equations in `float32`? And from `lstsq` in `float64`?

**Chapter 3**

7. A detector flags 90% of bad items and 10% of good ones. One item in ten is bad. An item is flagged. What is the probability that it is bad?
8. The truth is $(\frac12, \frac12)$ and you believe $(\frac18, \frac78)$. Compute the cross-entropy and the KL divergence in bits. You may use $\log_2 \frac87 \approx 0.19$.
9. Two models answer the same 400 questions. On 30 of them only A is right, and on 18 only B. Is A better?

**Chapter 4**

10. Let $L = (ab + a)^2$ with $a = 2$ and $b = 3$. Find both derivatives by going backwards through the graph.
11. A softmax outputs $(0.7, 0.2, 0.1)$ and the correct class is the second. What is the gradient of the cross-entropy with respect to the logits?
12. $Y = XW$ and you are given $\bar Y = \partial L / \partial Y$. Write $\bar X$ and $\bar W$. Why does training use reverse mode?

**Chapter 5**

13. A bowl has curvatures 2 and 50. What is the largest stable learning rate, the best one, and the factor by which the best one shrinks the error at each step?
14. Adam starts with learning rate 0.01 and its first gradient is $(100, -0.001)$. What is the first update?
15. Minimize $x^2 + 3y^2$ subject to $x + y = 4$.

## 0.6 If you fall behind

You will have exams, illness and bad weeks. Do not try to catch up by reading faster. Use the short version of Part 1 instead, and come back for the rest later. Before Part 2 also pass the four checks in Section 5.16. Schedule the workshop and project separately.

| | Sections | Exercises | Plus |
|:-----|:---------------------------|:-----------------------|:------------------------|
| 1 | 1.3 to 1.6, 1.9 | 1.3, 1.6 | challenge |
| 2 | 2.4, 2.6, 2.7 | 2.1, 2.6 | out loud 1 to 4 |
| 3 | 3.2, 3.4 to 3.6, 3.8 | 3.1, 3.6 | investigation |
| 4 | 4.3 to 4.9 | 4.1, 4.3, 4.6 | challenge, Workshop 1 then M1 |
| 5 | 5.2, 5.4 to 5.7 | 5.1, 5.6 | investigation |

If you have been away for more than two weeks, start again with the stream challenge of the last chapter you finished. Use its stated time limit. Return to deferred core work before claiming mastery.

## 0.7 When the book is wrong

It will be, somewhere. If a step does not convince you, check it with numbers first: most claims in Part 1 can be tested in ten lines of Python. If the book is still wrong, write it in `ERRATA.md` with the section and your evidence. Finding a real error is worth more than an exercise.
