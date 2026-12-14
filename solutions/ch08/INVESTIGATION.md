# Investigation 8: what a strong report contains

**What you see.** Cross-validation says 86%, and the same when no user is in both sets. Online, the accuracy goes 78%, 73%, 60%, 61%. Always answering "send it
to the large model" would be right 56% of the time. No single column gets above 66% on its own training rows. And the fall looks like ageing.

All numbers below are averages over 3 to 5 seeds of the folds or of the forest.

**The team has good evidence, and it is wrong.** The usual test for drift is a classifier that tries to tell old rows from new ones. With random
folds it succeeds 95% of the time, when guessing gives 68%. That looks like a world that changed completely. Keep this result in mind.

**Look at pairs of rows, not at columns.** For each online question, compute the distance to the nearest training question. Most distances are
either below 0.6 or above 0.8, with little in between. Nearly every training question has another one closer than 0.5. In 92% of the cases that neighbour
comes from a *different user*, and in 84% it has the same label, when two random rows agree half of the time. So several users ask about the same thing: many
questions share one source, and nobody recorded it. Splitting by user does not help, because the copies belong to different users.

**Rebuild the missing column.** Link all rows closer than 0.7 (with `cdist`, and the groups of linked rows of the timed problem in Chapter 4). That gives 237
sources of about 16 questions each. Between 0.6 and 0.8 the number hardly changes: 238 to 234. Half of the sources live for 13 days or less.

| Test, on the rows before day 60 only | Accuracy |
|---|---|
| random folds | 87% |
| folds by user | 86% |
| folds by *source* | 61% |
| one row per source (171 rows), random folds | 64% |
| train on days 0 to 45, test on days 46 to 59 | 72% |
| the same, with a gap of 14 days before the test | 68% |

**The control.** Folds by source give 61% without a single day passing. The online rows with a source that the router knew get 89%, and the others 63%, in week 1 as in
week 4. So nothing aged. What changed is the share of known sources: 61%, 14%, 1%, 0%. The router learned which *documents* are hard, and little about questions.

**The drift detector has the same leak.** With folds by source, it is right 59% of the time, below the 68% of guessing. It had learned which
sources are old. A stronger control: give each source a coin flip as its label. With random folds, a forest predicts these meaningless labels 99% of the time.
Every classifier that you test on these rows with random folds will look excellent.

**The part that most reports miss.** Would training every week help? Yes: over weeks 2 to 4, the accuracy rises from 65% to 75%. But the reason is not a
changing world. Train every week on all rows *except* the sources that appear in that week, and most of the gain is gone: 66%. Fresh rows help
because they contain the sources that are in use now. The difference matters for what you build: a lookup of the results for each known source may do better than
a new router, and neither will help on the first question about a new source.

**Advice to the team.** Report two numbers: about 89% for known sources and about 62% for new ones, with the share of each. Record the source of each
question. Split by source, or by time with a gap longer than most sources live. Do not write "drift" in the report before the detector passes the
test with a meaningless label.

**Grade yourself**
- 1 point: you found that rows come in tight groups, by looking at distances between rows and not at columns
- 1 point: you explained why splitting by user did not help
- 1 point: you reproduced the low score *inside* the training period, so that time is not needed as a cause
- 1 point: you compared known and new sources within the same week
- 1 point: you said that weekly training helps, and for which reason, with a control

**Still open.** We grouped the rows with a distance, so we cannot prove that a group is one document. Opening ten pairs of neighbours and reading the questions
would show it in five minutes, and it should have been the first step. The order of rows inside a group could also hide a slower real drift that is too small to see here.
