# Workshop 1. Hints

Try for 15 minutes before you open a hint. Each hint is an experiment or a question: do it before you read the next one.

## 1. Where is Python looking?

1. Print `sys.path` with the same interpreter in the two folders: `& $py -c "import sys; print(sys.path)"`. Which entry differs? An empty string stands for the current folder.
2. Change one thing at a time. If you change the folder and the interpreter together, you cannot tell which change mattered.

## 2. What makes a commit bad?

1. At each snapshot, read the last line of pytest before you type anything. Does it name `test_shared_input` and an `AssertionError`, or does it say `errors during collection`?
2. The careless search named a commit. Open it with `git show`. Does it touch any line that computes a gradient? What did the test really fail on at that snapshot?
3. Draw the graph of $x \cdot x + x$. Three edges arrive at $x$. Label each with its contribution at $x = 2$. In the bad commit's loop, which labels survive?

## 3. Where did the factor come from?

1. In pdb, `n` runs the current line and `s` steps into a call. Stop inside the nested `vjp` function, before its `return`. A stop at the outer `print` is too late to see its local variables.
2. Six inputs give three column means. How many inputs went into each mean? Now take the means along the other axis and count again. Which of the four debugger values should equal your count?
3. For your tests: with weights $w_1, w_2, w_3$ on the three column means of a 2 by 3 input, what is the derivative of $\sum_j w_j m_j$ with respect to the entry in row 1, column 2? Which divisor would give the same number on a 3 by 3 input but not on a 2 by 3 input?

## 4. Why is the installed copy stale?

1. Ask each interpreter for `labdiff.__file__` in a fresh process. Where does the editable install point? Where does the regular one point?
2. If pip succeeds but the import fails, run `& $py -m pip show -f labdiff`. Is there a file `labdiff/__init__.py` in the list? A package can install its metadata and no code. Check `[tool.setuptools.packages.find]`, then reinstall in a new environment.

## 5. What did the interior test miss?

1. Make a table for the inputs -1, 0.5 and 2 with bounds 0 and 1. For each input, write the value of `x > lo`, `x < hi`, the patch's mask and the slope you drew. Where do they disagree?
2. Keep a copy of the input before the call and compare right after the forward pass. If they differ, fix that first: `gradcheck` measures at the points it is given, and those points have changed.
3. If the checker says a defect was missed: which of your tests would fail if only that defect were present? If none would, what input and what expected value would make one fail?

## 6. What can another person reproduce?

1. Clone the bundle yourself into an empty folder and compare `git ls-files` with your working folder. Does the README rely on a file that is not committed?
2. Give the peer only the README and one diff. Each time you have to tell them a command, add it to the README and ask them to try again.
