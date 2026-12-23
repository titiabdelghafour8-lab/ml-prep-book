# Project D, stage 1: hints

Work for 30 minutes before you open one. The first hint of each list is small, the last one almost gives the idea away. None of them contains code to copy.

## 1. The audit

1. Sort the labels of the goods by their code. What do labels with the same beginning have in common?
2. If one good is the average of three others in the file, what happens to an average over all rows?
3. To find missing values, first write down how many there should be. Which numbers do you multiply?
4. An index is 100 in some base period, for each series. What can you then say about two cities that both show 120?

## 2. The lag

1. Which dates in the metadata say when something was *uploaded*, and which say when it was *published*? Look at other datasets of the same office: do they share the date?
2. What would you have seen if you had opened the site one month ago? Does anything on your disk know that?
3. A release calendar tells you what is planned. What would tell you what happened?

## 3. The second source

1. Before you load anything, list the files with their names and sizes. What is irregular already?
2. Count empty cells, texts in number columns, days that do not exist, and files without the information that their name promises.
3. For each past month, ask on which day this number was on the web. If you cannot show it, may a backtest use it?

## 4. The import

1. How many values does the file hold? Write that number down first. Every other count must add up to it.
2. For one value, there are four questions: is it allowed, do I know the key, do I know the month, is the value new? Draw them as a tree.
3. Which single step makes the release count? What is on the disk just before it?

## 5. Breaking it

1. A friendly exception runs `finally` and closes files. A dead process does not. Which one do you want to test?
2. If your hash changes although the values are equal, print the first line that differs. Is there a file name, a time or an order in it?
3. For a changed unit in the new month only: what do you know about the new month before you see it? How large is a usual step, and how many prices usually do not move at all?
