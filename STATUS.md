# Status of the book

For whoever continues the writing (a person or an AI). Update it after every step. The process is in `.claude/skills/write-part/SKILL.md`.

| Part | Chapters | Written | Independent review | Closed |
|---|---|---|---|---|
| 1 | 0 to 5 | yes | reviewed and regression checked | yes |
| 2 | 6 to 8 | yes | all three reviewed and corrected; the corrections reviewed by Claude, 2026-12-15 | yes, M2 release pending |
| 3 | 9 to 11 | yes, with Project D and the data gate | all reviewed by a second reader and corrected; corrections rechecked by Astra, 2026-12-23 | yes |
| 4 | 12 to 16 | yes, with the Part 4 test | each reviewed by an independent agent, then all five by Astra (82 to 90/100), 2026-12-24; everything corrected | yes |
| 5 | 17 to 25 | planned | pending | no |
| 6 | 26 to 30 | planned | pending | no |
| 7 | 31 to 38 | planned | pending | no |
| 8 | 39 to 41 | planned | pending | no |

Allowed by the user on 2026-12-13: PyTorch with GPU support, the usual libraries, small open models (up to about 3 GB each) and small text datasets, about 10 GB in total, in `.venv` and `data/` inside this folder. Nothing else is installed without asking. The private repository on GitHub (`ml-prep-book`) remains private. Commit or push only on explicit request.

## Revision in progress

The user approved REVISION_PLAN.md and started the implementation. Follow REVISION_BRIEF.md with its no-fixed-hours amendment. See IMPLEMENTATION_STATUS.md for current verification and REVIEW_DECISIONS.md for all three reports. OUTLINE.md controls chapter numbers, prerequisites, milestones, gates and estimates. The original plan and brief are historical inputs.

1. Step 1 completed. Curriculum, workload and written references migrated and tested. Preserve chapter IDs 0–8, existing progress and the browser storage key.
2. Step 2 completed. Part 2 closes with the entry and exit test in §5.17, solutions/part2/SKIP_TEST.md and §§8.15–8.16. M2 is a student release milestone. A1, A2 and A3 now exist; M2 itself stays open until a learner's peer run and post are done. The inference addendum is reflected in OUTLINE.md. No engine has been installed.
3. Step 3 completed on 2026-12-22. Workshops 1 and 2 were reviewed independently and fixed; W2's Docker path was run. A2 (trialled 2026-12-19) and A3 (trialled 2026-12-20 to 22: one model, two prompt versions, 600 sealed questions, decision keep) have briefs, hints, our trials and tested checkers, and are registered in the index; A3 was reviewed independently and fixed. Hosted CI, a human peer and learner times remain unverified.
4. Step 4: Part 3 is written, Project D is trialled privately and its briefs, checker and data gate are written (2026-12-23). Astra reviewed Chapters 10 and 11, Project D and the gate on 2026-12-23, and all 11 findings are fixed. Astra rechecked the fixes and named two last edge cases, fixed the same day. Part 3 is closed. Next: Part 4 (Chapters 12 to 16), when the user asks. Before writing D check release lags, rights, data vintages and a messier source. Never publish the trial solution. The local PyTorch environment is .venv/Scripts/python.exe for the 8 GB GPU.

## Part 2 briefs

Part 2 uses numpy, scipy and matplotlib. scikit-learn may appear only to check our own code against it, never as the solution.

### Chapter 6. Linear models that generalize (`06-linear-models`)
**Question of the chapter:** why does a model that fits the training data well fail on new data, and what can we do about it?
**Builds on:** least squares 2.4, SVD 2.6, conditioning 2.7, ridge path (Exercise 2.5), maximum likelihood and MAP 3.4, the intervals of 3.6, Newton for logistic regression (Exercise 5.5), convexity 5.9. Do not derive these again.
**Must contain**
- Training error against error on new data, seen on one small example. Bias, variance and noise: derive the decomposition, then measure all three by simulation and compare.
- Least squares: expected training error $\sigma^2(1 - D/N)$ and the matching formula for new data with Gaussian inputs. Derive the first, state the second honestly, check both. What happens at $D \approx N$, and beyond it with the minimum-norm solution (double descent). What this does and does not say about large networks.
- Ridge as shrinkage per singular direction. Lasso: why corners give zeros, soft thresholding derived for one coordinate, then coordinate descent. When each is the right choice.
- Choosing the strength with cross-validation. Standardize inside the fold, do not punish the intercept.
- Logistic regression from log-odds: reading the coefficients, and how correlated features make that reading fail. Separable data: why the weights grow forever, and what stops them. Several classes.
- Linear models in modern work: baselines, and linear probes on embeddings (Chapter 30).
**Investigation idea:** adding training data makes the test error worse. The hidden cause is $N \approx D$. Controls: a little ridge, or noise-free targets.
**Exercise ideas:** leave-one-out error from a single fit (hat matrix); ridge updated one example at a time without solving again; elastic net with warm starts; a broken regression pipeline with three bugs; on paper, the best ridge strength for one coordinate; on paper, coefficients of two copies of the same feature under L2 and L1.
**Belongs elsewhere:** metrics, calibration, leakage in general, nested cross-validation (Chapter 8).

### Chapter 7. Trees, boosting and unsupervised learning (`07-trees-clusters`)
**Question:** how do we get strong predictions from weak rules, and find structure without labels?
**Builds on:** entropy 3.5, variance of an average 3.2, gradient descent 5.2, bias and variance (Chapter 6), eigenvalues 2.5, SVD 2.6, maximum likelihood 3.4.
**Must contain**
- One tree: impurity (Gini, entropy, squared error), the best split found in sorted order with running sums and its cost, why greedy is not optimal (XOR), why one tree has high variance.
- Bagging and random forests: the variance of an average of correlated trees, derived ($\rho\sigma^2 + (1-\rho)\sigma^2/B$), then measured. Out-of-bag error.
- Gradient boosting as gradient descent on predictions. Second order: the leaf value $-G/(H + \lambda)$ and the gain formula derived, histogram bins. Learning rate against number of trees, early stopping. Trees against networks on tables, with the evidence stated carefully and recent sources. ("Trees always win" is out of date: see Section 7.5, checked on 2026-12-13.)
- Feature importance and its traps (many distinct values, correlated features), with permutation importance.
- k-means: both steps lower the same cost, bad starts and k-means++, what it assumes (shape, scale), choosing k honestly. Its relation to mixtures of Gaussians and EM, with EM for a one-dimensional mixture derived.
- PCA: the two views (largest variance, smallest reconstruction error) shown equal, centering, scaling, reading the spectrum, what PCA cannot see. Whitening.
**Investigation idea:** a forest ranks an identifier-like or noisy feature first. Find out why, prove it.
**Exercise ideas:** the split search in O(N log N) with missing values sent to the better side; a leaf-wise booster for logistic loss; product quantization or k-means vector search on embeddings; power iteration PCA on a stream of batches; a broken gradient booster with three bugs.

### Chapter 8. Evaluation you can trust (`08-evaluation`)
**Question:** when someone shows you a score, how do you know that it is true, and that it is the right score?
**Builds on:** intervals 3.6, paired comparison 3.8, Bayes and base rates 3.3, cross-entropy 3.5, Chapter 6 and 7 models.
**Must contain**
- What a test set promises, and what each reuse costs. Splits that match the real use: random, by group, by time. Cross-validation, its variance, and nested cross-validation, with the optimism of the non-nested one measured.
- Metrics from a confusion table: precision, recall, F1, ROC and AUC (derive AUC = strict win probability plus half the tie probability), precision-recall curves, what imbalance does to each. Averages over classes.
- Decisions: the threshold from costs, derived. Why not resample by reflex.
- Calibration: reliability diagram, ECE and its bias with bins, the Brier score and its decomposition, temperature scaling. Proper scoring rules with a short proof for log loss.
- Leakage: five forms, each shown by a small experiment where the score is too good (target leakage, preprocessing on all data, duplicates, groups, time).
- Error analysis: slices, a table of causes, what the best possible fix could gain, and the danger of many slices (3.7). Regression metrics in brief.
- A one-page evaluation report that the reader can reuse in Project A.
**Investigation idea:** a model is excellent offline and poor online. The cause is a group or time leak that is not visible in any single column.
**Exercise ideas:** AUC in O(N log N) with ties, and its interval by bootstrap over groups; a grouped, stratified splitter; the best threshold under costs with an abstain option; a broken evaluation script with three leaks; estimating accuracy on new data from confidence.
**Closes Part 2:** milestone M2, and the checks before Part 3.

## Part 3 briefs (kept as a record; the chapters are written)

**The thread of the part.** Every program in it runs without an error, and some of them are wrong. Each chapter teaches how a wrong answer looks from the outside, and the check that exposes it. One synthetic price world serves all three chapters (`code/ch09/pricebook.py`, seeded, no real data): series (city, product), one observation per series and month, publication dates, revisions, late rows, missing months. The shape resembles the reader's own Project A file, and nothing in it helps to solve Project D. Months are integers, `12 * year + month - 1`, so that a difference is a number of months.

**Rights and installs.** Chapter 9 uses only the standard library (`sqlite3`, 3.49 here) and numpy. Chapter 10 needs `duckdb` and `pyarrow`, Chapter 11 a boosting library: put them in `.venv`, and say in the chapter how the reader installs them.

### Chapter 9. SQL and databases (`09-sql`)
**Question of the chapter:** how do you ask a question of a million records, and how do you know that each fact was counted once, and that it was known at the time?
**Builds on:** groups and hashing by hand (Chapter 1), counting and expectations (3.2), leaks (8.3), the readiness check of 8.16. The reader wrote no SQL in this book yet. Teach it from zero, but fast, and go as deep as an interview at a top lab.
**Must contain**
- The problem: one small question, a few queries that all run, different answers. The reader sees which are wrong only at the end of the chapter.
- What one row means (the *grain*), keys, foreign keys, constraints, why a fact is stored once. SQLite traps, shown: foreign keys are off by default, a text primary key accepts several NULLs, types are loose without `STRICT`.
- SELECT to HAVING in the order in which it is evaluated. NULL and three-valued logic, shown failing: `<>`, `NOT IN` with a NULL, `count(*)` against `count(x)`, `avg`.
- Joins from first principles: a filtered product. Derive the size $\sum_v n_A(v)\,n_B(v)$ with a small example first, then what a duplicate key does to a SUM (fan-out), and two one-to-many joins from one parent. Write a nested-loop and a hash join in Python (the core from scratch, as everywhere in this book), count the comparisons, then compare with SQLite. Left, semi and anti joins. A condition in `WHERE` that turns a left join into an inner one. The checks: rows before and after, and uniqueness of the key.
- CTEs to name steps. A recursive CTE that builds the calendar of months.
- Window functions: partition, order, frame. How they differ from GROUP BY. Ties and the default frame (`RANGE`), shown giving a wrong running total. `row_number` for the latest version. **`lag` returns the previous row, not the previous month**: show the wrong change across a missing month, then two repairs (join on month - 1, or the calendar), and when each is right.
- What was known on a date: as-of queries over revisions. Build a small training table with lags, each known at its origin. Test it by changing the future: no earlier feature may move. Measure what the leak is worth in this world. This is the "time" leak of 8.3 in the form in which it reaches real projects.
- Why a query is slow: pages and B-trees, the height derived, `EXPLAIN QUERY PLAN` read line by line, composite index order (leftmost prefix), covering index, a function around a column, what an index costs on writes, when a scan is the right plan. Measure work with the progress handler (virtual machine steps: repeatable), not with a clock, and say what steps do not measure (disk reads).
- Writing safely: a transaction interrupted half-way with and without `with db:`, upsert, parameters against injection, a read-only connection for SQL that a model wrote. Mention that isolation between writers comes in Chapter 33.
- A mistakes table, and "in production": rows against columns (Chapter 10), other dialects (say what differs in PostgreSQL only after opening its documentation), migrations, least privilege.
**Investigation:** *prices always start to fall last month.* A dashboard reads the latest rows of each month. Every month it shows a drop in the newest months, and a month later the drop is gone. The hidden cause: rows arrive late, and the ones with a rise arrive later, so the missing rows are not random. The reader must rebuild what the dashboard showed on past dates, separate a real fall, fewer rows at random, a change in the mix of series, and arrival that depends on the value, and propose a remedy with its cost. A matched-series comparison must not be enough to repair it. Do not tell them that dates of publication matter.
**Exercise ideas (change them if a better one appears):** on paper, join sizes, NULL truth tables, tree heights and a plan to read; five queries against random databases with a Python oracle; the longest run without a gap in each series (gaps and islands); a point-in-time training table, tested by changing the future; a broken monthly report with three independent bugs (fan-out, a left join undone, a lag across a gap); choose at most two indexes so that four given queries stop scanning; on paper, read three stories and name the grain, the bug and the check; hard: given a schema and two queries, find a small database on which they disagree (the idea behind checking generated SQL on several databases, needed by the flagship).
**Stream challenge:** one new schema, such as events of users in an application. Sessions with a time limit, features known at the end of each session, and a label from after it, in one query. Exact duplicates are in the data. The tests change the future and use random databases.
**Sources to open:** the SQLite documentation (NULL handling, window functions, query planner, foreign keys, STRICT tables, limits), PostgreSQL where named, *Use The Index, Luke*, the paper on distilled test suites for text-to-SQL (Zhong et al., 2020). TensorTonic has SQL problems (joins, self join, NULL handling, conditional aggregation, row number, lag and lead, running totals, subqueries, lag features).
**Belongs elsewhere:** dataframes, Parquet, DuckDB, validation of files, snapshots, incremental imports (10), models, rolling backtests (11), replication and isolation (33), the text-to-SQL environment (flagship).

### Chapter 10. Reliable pipelines (`10-pipelines`)
**Question:** a new file arrives every month. How do you know that the table is still right, and that running the import twice, or half of it, changes nothing?
**Builds on:** Chapter 9 (keys, grain, transactions, as-of), Workshop 2 (configuration, logs), fingerprints (Project A).
**Must contain:** pandas for someone who knows NumPy and SQL (index alignment, `merge` with `validate=`, long and wide, missing values and types, the pandas 3 rules on copies, checked on the installed version); column storage derived from what a query reads, Parquet (row groups, statistics, dictionary encoding) measured against CSV; DuckDB on files. Checks on a file: schema, types, units, duplicates, ranges, gaps, volume, and quarantine with a reason for every excluded row. A schema change and a silent change of unit. Snapshots by content hash and a manifest, raw data never edited. An import that is atomic and idempotent, killed at each step and run again: prove equal output by hash. Backfill of a late row. Lineage from a number back to its file.
**Belongs elsewhere:** models (11), drift monitoring and schedulers in production (36), queues and retries (33).

### Chapter 11. Applied ML and forecasting (`11-forecasting`)
**Question:** your model beats the last value by 5%. Is that true, would it have been true last year, and is it worth running?
**Builds on:** ridge and cross-validation (6), boosting (7.4), evaluation (8), as-of tables (9.7), snapshots (10).
**Must contain:** scikit-learn `Pipeline` and `ColumnTransformer`, what each step learns and where; the reader's ridge of Chapter 6 against `Ridge`, reconciled to rounding (scaling, intercept, the penalty with and without N); unseen categories; a boosting library against the booster of Chapter 7, its defaults, missing values, early stopping without a leak. Forecasting: horizon and release delay, direct and recursive, seasonal baselines, level against change as a target, rolling origins, MAE and what it rewards when most changes are zero, uncertainty over dates when windows overlap (blocks of origins). When keeping the baseline is the right decision, and how to write it. Saving a model with its preprocessing, and loading it safely.
**Belongs elsewhere:** Project D's own data and results (never shown), networks (12 on), online experiments (36).
**Closes Part 3:** skip test and catch-up table, the data gate, the link to Project D.

## Part 4 briefs

Started on 2026-12-24 at the user's request, with three additions so that the part goes at least as deep as Karpathy's course "Neural Networks: Zero to Hero" on the same ground:

1. **One small language model grows through Chapters 12 to 16** and is handed to Chapter 18. It invents names of Moroccan places, one character at a time. Same data, same split and same measure (nats per character on held-out names) in every chapter, so each step can be compared with the last.
2. **One whole backward pass by hand**, through embeddings, batch normalization and cross-entropy. Written and checked numerically in Chapter 12, compared with PyTorch array by array in Chapter 13.
3. **Plots of what happens inside**: activations, gradients and update sizes per layer during training. Built in Chapter 14, used for diagnosis in Chapter 15.

### Chapter 12. Backprop by hand and a first language model (`12-backprop-mlp`)
**Question:** what exactly flows backward through a network, and can you write it without an engine?
**Builds on:** engine and rules of Chapter 4, optimizers of Chapter 5, likelihood 3.4, cross-entropy 3.5, splits and duplicates of Chapter 8, bootstrap 3.6. NumPy only.
**Must contain:** the data and its duplicates, counting (bigram) with smoothing, the same model as one matrix trained by gradient descent, why longer tables fail, embedding and MLP, the backward pass line by line, the lookup whose gradient must add up, a check by differences and by our own engine, training, an honest comparison on held-out names.
**Belongs elsewhere:** modules and GPU (13), why batch normalization helps and good starting weights (14), attention (18), tokenization (17).

### Chapter 13. PyTorch (`13-pytorch`)
**Question:** what does the framework do for you, and what does it hide?
**Must contain:** tensors, dtype, device, views; autograd against our engine; modules, data loading, seeds; one step equal to NumPy to rounding; the model of 12 and its hand-written gradients compared array by array; CPU against GPU timed with synchronization; saving and loading.

### Chapter 14. Training craft (`14-training-craft`)
**Question:** why does a deeper network fail to train, and what fixes it?
**Must contain:** variance through layers derived, starting weights, batch and layer normalization and what differs at prediction time, residual connections, dropout and weight decay, the plots of addition 3, mixed precision measured, a checkpoint that resumes exactly. The language model gets deeper.

### Chapter 15. Debugging training (`15-debugging`)
**Question:** training fails without an error message. What do you do first, second and third?
**Must contain:** a fixed procedure, one batch learned by heart, plants found from the plots of 14, one change at a time, proof of the repair with seeds.

### Chapter 16. Representations (`16-representations`)
**Question:** how does the structure of a model match the structure of the data?
**Must contain:** convolution derived and counted, a tree of convolutions on the language model, a recurrent network and its vanishing gradient, embeddings, contrastive learning on a held-out task, the comparison of all models since Chapter 12, and what is still missing (attention, Chapter 18). Part 4 test.
