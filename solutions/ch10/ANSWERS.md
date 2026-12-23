# Answers for chapter 10

## Exercise 10.1
(a) 50 values need $\lceil \log_2 50 \rceil = 6$ bits: $6 \cdot 10^6 / 8 = 750{,}000$ bytes, plus the list. There are $10^6 / 25 = 40{,}000$ runs of 8 bytes: 320,000 bytes. Runs win for an average
length above $64 / 6 \approx 10.7$ rows. After a shuffle, a row equals the one before with probability 1/50 (if the values are equally frequent), so there are about 980,000 runs, or 7.8 MB. That is
more than ten times the dictionary.

(b) A group from before the day can be skipped if none of its late rows is on or after the day. About half of the 3 late rows are, so their number has mean 1.5, and the chance of none is
$e^{-1.5} = 22\%$. The same holds for the groups after the day. So three rows in 20,000 destroy the use of the footer for 78% of the groups: the smallest and the largest value only need one stranger.
Sort again, or keep late rows in their own file.

(c) SQL: only the key 1 matches, $2 \cdot 1 = 2$ rows. Pandas also matches missing with missing: $2 \cdot 1 + 2 \cdot 1 = 4$. The outer join adds the key 2 of `right`: 5.

(d) Idempotent: set to 5, maximum with 5, and "delete, then insert" if it runs to the end. Adding and appending are not. The last one needs a transaction around both steps. Killed in between, the day is gone.

## Exercise 10.7
1. **Missing keys matched each other.** $2{,}000 \cdot 150 = 300{,}000$ extra rows, exactly the surplus. Proof: count the missing keys on both sides, or merge again without them. Repair: drop the
   empty lines of the price list, use `validate="many_to_one"`, and give the 2,000 calls without a name a reason of their own. `validate` alone would already have stopped the merge, since the missing key occurs 150
   times on the right side.
2. **The check cannot ring.** `nan == nan` is false, so the count is always 0. Proof: put one missing value into a copy of the table, and run the check. Repair: `df["tokens"].isna().sum()`, and a test
   that plants the fault. A check that has never been seen failing is no evidence.
3. **Two steps, and nobody comes back.** The rows were deleted, and the power failed before the insert. The next night handled the next day. Proof: count the rows per day against a calendar. Repair: delete and
   insert in one transaction, and let the job compute which days are missing or incomplete, in place of "yesterday".
4. **A move between two disks is a copy.** Renaming works only inside one file system. Otherwise the tool copies the bytes, and a reader can open the half copy. Proof: compare the devices of the two folders
   (`os.stat(path).st_dev`), or call `os.replace`, which fails between two disks. Repair: write the temporary file into the folder of the target.

## Explain it out loud
1. **Labels.** Pandas adds values with the same label, not in the same position. Labels that exist on one side only give NaN. Typical cause: one side was filtered, sorted and renumbered, or it comes from
   another file. Join on a real key, or drop the labels with `to_numpy()` if the order is the same for sure.
2. **Parquet.** Only the needed columns are read. They are encoded and compressed, because neighbours look alike. And the footer holds the smallest and largest value of each row group, so most groups are skipped. The
   last one needs sorted rows, and compression profits from them too.
3. **Raw files.** The clean table is the raw data *plus my rules of today*. If a rule was wrong, or a new question needs a column that I dropped, I can only go back with the raw files. They also prove what the sender sent.
4. **The median.** It can miss every fault in fewer than half of the rows, if the values in the middle lie close together: one series in another unit, a missing region, a doubled file. And a fault in new rows, if the median also covers the old ones. Look at each series, in its new
   rows, and count the rows.
5. **Idempotent.** Running it again changes nothing. Way one: remember what is done, and write that note in the same atomic step as the result. Way two: make the operation itself harmless to repeat, such as a maximum over
   versions, or "set" in place of "add".
6. **The manifest.** It is the only file that readers trust, so its renaming is the commit. One step before, the raw copy, the part and a temporary manifest are on the disk. No manifest names them, so the table is the old
   one. The next run writes them again.
7. **Not proved.** A power cut, where the system loses or reorders writes that my program believes are done. Two imports at the same time. A full disk or a disk with errors. Faults in the data itself. And changes that
   do not go through the class that kills.
8. **Five percent.** I believe that my checks see only what I thought of. Find the smallest place where the two sources differ: compare them per day, then per region and model. A constant factor in all series points to a unit or a price, a
   gap on some days to files, a gap in some series to a filter. Then look at the raw rows of that place. I do not multiply by 1.05.
