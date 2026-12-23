# Project D, stage 3: hints

Work for 30 minutes before you open one. None of them contains code to copy.

## 1. The run

1. List everything that can change the forecast: data, code, settings, random numbers, versions. Where is each one written down?
2. Write the files of a run into a folder with a temporary name. Which single step makes it a run?
3. A name for the run: what must be in it so that the same run gets the same name, and another one does not?
4. For a series without the newest month, which simple forecast is always possible?

## 2. The clean checkout

1. Compare the two folders file by file with hashes. The first difference usually explains the rest.
2. `git ls-files --eol` shows what Git does to line endings. Which line in `.gitattributes` stops it?

## 3. The broken file

1. At which moment do you know that the file is wrong? What has already been written by then?
2. A change in some rows only: which of your checks looks at each series, and which one looks at the whole file?
3. If a very large part of a file goes to quarantine, is it still the same file?

## 4. Going back

1. Going back changes one small file. What must be checked before it?
2. The stored model forecasts again, and one number differs in the last digit. Is that a fault? Decide the tolerance before you see it.

## 5. Operating

1. Put the date into your calendar, and the command into your README. What else would you need if you had forgotten everything?
2. After three scores you can say very little about the error, and quite a lot about your process. What?
