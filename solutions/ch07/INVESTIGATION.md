# Investigation 7: what a strong report contains

**What you see.** The serial number ranks first (0.32 of the split importance), above the load of the machine. The ticket number (0.10) ranks above two
real columns, the age and the training of the operator. And the average cost climbs steadily with the serial number, from 10.8 to 14.4.
Both numbers look like identifiers, so it is tempting to treat them the same way. They are two different cases.

Run `python tools/replay_part2.py 7`. Average the controls over training and forest seeds 0–4 with 500 rows and 2,000 new rows at seed 100 + training seed. One shuffle per control per table, in script order. Compare within 0.01. Correlations use the initial table. The squared error of the full model on new rows is 1.76.

| Change | Error on new rows | Difference |
|---|---|---|
| nothing | 1.76 | |
| ticket replaced by new random numbers | 1.77 | +0.005 |
| ticket removed | 1.74 | -0.02 |
| serial removed | 2.65 | +0.89 |
| serial shuffled *inside each plant* | 1.75 | -0.012 |
| serial replaced by the plant | 1.74 | -0.02 |

**The ticket number is noise.** Shuffled on new rows, it costs 0.00. Shuffled on the *training* rows it costs 0.39, because the trees memorized it
there. Replace the column by fresh random numbers, and its split importance stays at 0.09. So its rank says nothing about tickets. It comes from
the number of possible thresholds. Two controls prove it: round the column to two values, and the importance falls to 0.02. Or demand 20 rows per
leaf, and it falls to 0.02 as well, because the trees no longer reach the level of the noise.

**The serial number is not noise.** Shuffled on new rows, it costs 2.04. Remove it, and the error rises by 0.89. The first explanation does not
work here, and a report that stops at "identifiers have many values" is wrong about the more important column.

**But it is not a cause either.** The table contains serial numbers in six ranges, and `plant` tells you why: each plant has its own range. Shuffle the
serial numbers *inside* each plant, so that the plant stays the same and the order of the machines is lost. The change is small. Within a
plant, the correlation between serial number and cost is between -0.07 and 0.21, against 0.56 overall, and with about 80 rows per plant chance
alone gives values of that size. These observations do not establish that newer machines within a plant cost more. What differs is the plant. The
serial number is a stand-in for it.

**The part that most reports miss.** What is different about the plants? Look at the humidity. Its permutation importance is 0.07, the lowest of the real
columns, so the team could delete it too. Remove the serial number, and it jumps to 0.98. The plants differ in how damp they are. The sensor measures that
with a large error, and the serial number gives the plant exactly, so the forest prefers it. This is trap 2 of Section 7.6: the score of a column
depends on which other columns are there. Average the humidity per plant, and compare with the average cost per plant: they rise together.

**Advice to the team.** Delete the ticket number. Replace the serial number by the plant: the error is the same, and the model says what it uses. Keep the
humidity, and improve the sensor. Do not blame the supplier. And ask what the model should do for a seventh plant: a serial number or a plant code
that it never saw tells it nothing reliable, while the humidity still does.

**Grade yourself**
- 1 point: you separated the two columns, and did not give one explanation for both
- 1 point: you proved that the ticket number is noise with a control (random numbers, fewer values, or larger leaves), and not only with new rows
- 1 point: you showed that the serial number does help on new rows
- 1 point: you shuffled inside the plants, or an equivalent test, and concluded that the plant matters and not the age of the serial number
- 1 point: you noticed that the humidity looks useless only because of the serial number

**Still open.** The data cannot say that dampness *causes* the cost. The plants may differ in other ways that nobody recorded. Only a change in one plant,
such as drying the air, would show it.
