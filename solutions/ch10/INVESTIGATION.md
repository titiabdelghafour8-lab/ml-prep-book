# Investigation 10. What a strong report contains

All numbers come from `python solutions/ch10/replay10.py` (data seed 5, control seed 0).

**What we see.** Days 1 to 14 agree with the invoice, except for 900 tokens on day 1. From day 15 on, 2.28% of the tokens are missing, more on busy days. Two things happened on day 15: the traffic doubled, *and* the gateway was updated. The team looks at the first one only.

**Did the lines arrive?** Test this first, because it decides where to look. Each line carries its batch and its position, so (batch, position) names one call. Count each call once, and add up its tokens: the result equals the invoice on all 28 days. **Nothing was lost on the way.** A larger gateway would change nothing. The tokens disappear inside our import.

**What does the import remove?** Lines that are equal in day, time, client and tokens.

| | Days 1-14 | Days 15-28 |
|---|---:|---:|
| Lines sent twice | 2.00% | 2.37% |
| Calls removed although they were sent once | 0.00% | 2.20% |

Look at the raw times. Until day 14 they have milliseconds, such as `12:00:03.415`. From day 15 on they end with the second. Two calls of the same client, in the same second, with the same number of tokens are now equal in all four columns. The import takes them for one line that was sent twice.

**Who loses?** Of the missing tokens, 80% belong to `monitor` and 20% to `tagger`. The monitor always asks the same question, so all its lines have 900 tokens: it loses 9.5% of its calls. The tagger has only four possible sizes, and loses 1.9%. The other four clients lose almost nothing, because their sizes hardly ever agree.

**Why more on busy days?** If the equal calls arrive at random with $\lambda$ per second, a second holds a Poisson number of them, and the import keeps one if there is any. It keeps $1 - e^{-\lambda}$ of $\lambda$ calls. For small $\lambda$ it removes a share of about $\lambda / 2$. So the share grows with the traffic: 1.2% of the calls of these two clients at 9 o'clock, 5.3% at 11, 8.1% at 13.

**The controls.** Traffic and update came together, so change one at a time.

| Experiment | Calls or tokens removed |
|---|---:|
| Old days, old traffic, but the milliseconds cut off | 1.29% of the tokens |
| New days, all calls | 2.20% of the calls |
| New days, a random half of the calls | 1.14% |
| New days, a random quarter | 0.56% |

The first line shows the loss *without* the new customer: the shorter time is enough. With half of the traffic the loss is halved, as the formula says, but it does not vanish. So the update is the cause, and the traffic makes it larger. Even with milliseconds the key was never right: the 900 tokens of day 1 are one pair of monitor calls in the same millisecond.

**What to change.** Remove copies by the *identity* of a call, not by its looks: (batch, position). It exists in every line, and it repairs the past too, because the raw lines were kept. Only a batch as a whole was ever sent twice: in no batch do some lines arrive once and others twice. Then add two checks: compare with the invoice every day, and compare the share of removed lines with the share that the gateway reports as sent twice (2%). The second one rose to about 4.6% from day 15 on and would have rung.

**What stays unknown.** We do not know why the update shortened the time, and what else it changed. If a batch number were used twice, for example after a restart of the gateway, the new key would fail in the same way. Test that it is unique per day.

**Grade yourself**
- 1 point: you showed that every call arrived, before you looked for the reason
- 1 point: you found that the time lost its milliseconds on day 15, the same day as the traffic doubled
- 1 point: you explained why the loss sits in two clients, and why it grows on busy days
- 1 point: you separated the two causes with a control that changes only one of them
- 1 point: you proposed a key that identifies a call, repaired the past with it, and said when it would fail
