# Hints for chapter 10

Read one hint, then try again for at least ten minutes.

## 10.1 On paper
1. (a) How many bits tell 50 values apart? For the shuffled column: how often does a row have the same value as the one before?
2. (b) A group is skipped only if ALL its rows lie on one side of the day. Its 3 late rows come from random days, so about half of them lie on the wrong side.
3. (c) In pandas a missing key matches every missing key. Use the formula for the size of a join from Section 9.4.

## 10.2 Integers
1. Write down the differences between neighbours for each of the three kinds of columns.
2. A byte has 8 bits. If one of them says "more bytes follow", how large a number fits in one byte?
3. Differences can be negative. Find a rule that gives 0, -1, 1, -2, 2 the numbers 0, 1, 2, 3, 4. For the counter, all differences are equal: Section 10.3 has a method for that.

## 10.3 Units
1. In one unit, a step between two neighbours is a factor between 1/2 and 2. Between which two numbers does it lie if the unit changes by 10? By 100?
2. A wrong value also makes a large step. What does the series do right after it?
3. Test your idea on 1, 1, 1.9, 3.61, 3.61, 3.61. Did the unit change?

## 10.4 Totals
1. When a newer amount for a key arrives, what is already in the sum, and must go out?
2. Think of an old delivery that comes after a withdrawal. What must you still know about the key?

## 10.5 Broken import
1. Send a corrected file under its old name. Then send an old file again under a new name.
2. Kill the program between any two changes, and list the files on the disk. Which file promises something?
3. There are two calls that write. Do both of them leave the old content if they are interrupted?

## 10.6 Agreement
1. Make a list of texts that Python's int() and float() accept, and the agreement does not.
2. Work in three rounds: the file, each line alone, then the lines that are left together.

## 10.7 On paper
1. (1) Multiply 2,000 by 150.
2. (2) What is `float("nan") == float("nan")`?
3. (3) Which day does the job handle on the night after the power cut?
4. (4) When is a move a renaming, and when is it a copy?

## 10.8 Journal
1. One record per line. How do you see that the last line is not complete, whatever the value contains?
2. After a crash the file may end with half a record. What happens to the next one that you append?
3. A half record is at the end, and has no newline. A damaged one in the middle has. What could each record carry so that you notice a changed byte?

## Timed coding
1. `short_names`: Sort the commands. Which ones can share a long beginning with a given command?
2. `parse_csv`: Write one loop that reads exactly one cell. What decides whether another cell, another row or the end follows? Try "a," and "" on paper.
3. `cheapest_copy`: Imagine the map twice, one floor above the other. Using the voucher is a stair.

## Stream challenge
1. List who may still need the old parts after you have written the new manifest.
2. So the old parts cannot go in this call. When can they? How does the next call know which files these are?
3. What happens to a temporary file of a call that was killed?
