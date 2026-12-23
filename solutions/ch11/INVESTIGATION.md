# Investigation 11. What a strong report contains

All numbers come from `python solutions/ch11/replay11.py` (data seed 3).

**What we see.** On the file of month 60, the rule beats the last value by 5.4%, in 33 of 34 months. Live it loses 6.2%, and wins in 3 of 18. The test has no error in the code, and no number from the future in the features. So look at which *rows* were tested.

**One detail in the screen.** In the test, every month has 332 shops. Live, the number falls: 332, 323, 312, 304. Shops close. In the past no shop ever closed? Compare the files:

| File of month | 24 | 36 | 48 | 60 | 72 | 80 |
|---|---:|---:|---:|---:|---:|---:|
| Shops in it | 547 | 465 | 394 | 332 | 296 | 267 |

Of the 547 shops of month 24, only 332 are in the file of month 60. **The file holds the shops that are open today.** All others are gone, with their whole past. The team tested on the survivors. This is called **survivorship bias**.

**Why it helps this rule.** Look at what follows a loss, with the files as they were at the time:

| Loss within three months | Shop-months | Closed three months later | Sales of the others, against before the loss |
|---|---:|---:|---:|
| below 10% | 12,573 | 1.0% | 102% |
| 10% to 25% | 1,577 | 2.1% | 85% |
| 25% and more | 832 | 56.2% | 88% |

After a large loss, 56% of the shops close, and the others mostly come back. The rule "it comes back" is right for the second group and very wrong for the first. In the file of month 60 there are 229 such losses, and *all* of these shops were still open in month 60. The failures were deleted, so the rule could not fail.

**Test it as it was.** Use for each month m the file that was written in month m, and count a closed shop as 0 sales.

| Same rule, same months | Gain | Better in |
|---|---:|---:|
| File of month 60 (the team) | +5.4% | 33 of 34 |
| For each month, the file of that month | −8.4% | 0 of 34 |

The past months alone reproduce the failure. No change of the market is needed.

**The control in the other direction.** Take the *live* months, where the rule failed, and keep only the shops that are open in month 80. The gain is +4.6%, in 16 of 18 months. The same market, the same rule, and only the choice of the shops turns a loss into a win.

**Other explanations.**
- *The market changed.* Then the old months, tested with their own files, would show a gain. They show a loss in all 34.
- *A leak in the features.* The rule uses two numbers, m and m − 3, both published. But there is a leak: "is in the file" is a fact from month 60. It is a feature that nobody wrote down.
- *Bad luck.* 0 of 34 against 33 of 34 is not luck, even with overlapping months.

**What to change.** Keep every export (Chapter 10), and build the test from the files of each date. Ask of every table: *who is not in it, and since when?* If the old files are gone, the past cannot be tested honestly, and only live forecasts can. And the question itself changes: the useful forecast after a large loss is the chance that the shop closes. For half of the cases, neither of the two rules is close.

**What stays unknown.** We do not know why shops close, and whether the company closes them *because* of the bad quarter. If so, the forecast could change the decision, and then the future data.

**Grade yourself**
- 1 point: you noticed that the number of shops is constant in the test and falls live
- 1 point: you compared two files, and found that closed shops lose their whole past
- 1 point: you showed what happens after a loss, separately for shops that close and shops that stay
- 1 point: you repeated the test with the file of each month, and it lost in the past too
- 1 point: you ran a control that brings the gain back in the live months, by choosing survivors only
