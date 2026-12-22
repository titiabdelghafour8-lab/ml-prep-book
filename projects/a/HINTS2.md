# Project A, stage 2: hints

Work for 30 minutes before you open one. The first hint of each list is small, the last one almost gives the idea away. None of them contains code to copy.

## 1. Freezing and resuming

1. Which three things must be equal for a stage-1 answer to count as an answer of system A today? Where did you write each one down?
2. Your runner skips the ids that are already in the file. What does it do with a line that is not valid JSON? Try it on a copy before you decide what it *should* do.
3. A line is either whole or missing only if you write it in one piece and flush it. When is a half-written line still possible, and what is the cheapest safe reaction to it?

## 2. Pairing

1. Put the two result files side by side by `id`, not by line number. What goes wrong if one file was resumed and is in a different order?
2. You need only three numbers from the whole table to get the difference and its interval. Which three?
3. Your interval is much narrower than the one for two separate tests, or not narrower at all. Look at the `neither` cell. What does it say about the covariance in Section 3.8?
4. A slice with no disagreement gives a standard deviation of 0. Is the formula wrong, or is it being asked something that it cannot answer?

## 3. Harder questions

1. Take one stage-1 type that both models solved 40 times. What would a person need to do that the model did not need to do? Make the question demand that.
2. For each new type, write the lazy method that a model might use instead of the real one. Then reject every table in which the lazy method gives the right answer.
3. Count the answers of each new type before any model runs. If one answer covers a third of them, what does a fool score?
4. Where does your scorer's tolerance come from in `change`? Does the same reason exist for your new numeric type?

## 4. Reading the disagreements

1. Cover both answers and solve the question yourself first. Then read the wrong answer from the end: where does its last correct line stop?
2. If a model wrote the right number in its working and still answered wrong, whose fault is it, and what kind of fault?
3. Before you blame the model, read three answers that your scorer marked *right* on the same type. Are they really right?

## 5. Size and seal

1. In the formula of Section 3.8, which quantity comes from your data, and which one comes from your decision?
2. Solve the same formula for the gain when $N$ is fixed. Check it: put the gain back in and see that you get $N$ again.
3. How can a program write a file, compute its fingerprint and tell you how many lines it has, without ever showing you a line? Where must the seed be written so that stage 3 can make the same file again if it is lost?
4. Checking for overlap needs the sealed questions in memory. What may the check print, and what not?
