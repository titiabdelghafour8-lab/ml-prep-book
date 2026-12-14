# Status of the book

For whoever continues the writing (a person or an AI). Update it after every step. The process is in `.claude/skills/write-part/SKILL.md`.

| Part | Chapters | Written | Independent review | Closed |
|---|---|---|---|---|
| 1 | 0 to 5 | yes | yes, all of it | yes |
| 2 | 6 to 8 | 6 and 7 done and checked, 8 is next | 6 and 7 yes (GPT-6.3 Astra, 2026-12-14), 8 not yet | |
| 3 | 9 to 13 | | | |
| 4 | 14 to 21 | | | |
| 5 | 22 to 26 | | | |
| 6 | 27 to 34 | | | |
| 7 | 35 to 37 | | | |

Allowed by the user on 2026-12-13: PyTorch with GPU support, the usual libraries, small open models (up to about 3 GB each) and small text datasets, about 10 GB in total, in `.venv` and `data/` inside this folder. Nothing else is installed without asking. The private repository on GitHub (`ml-prep-book`) gets every finished, tested chapter. Keep it private.

## Next steps
1. Chapter 8, with the brief below. One writer, then a full read and the tests. Its investigation must differ from the one of Chapter 7, where a serial number stands in for the plant.
2. Independent review of Chapter 8. (Chapters 6 and 7, Section 5.9 and all timed problems were reviewed by GPT-6.3 Astra. Each finding was
   reproduced, then fixed. Left out on purpose: results that overflow near 1e308, and weights near 5e-324.)
3. Close Part 2: `solutions/part2/SKIP_TEST.md`, catch-up table, checks before Part 3, milestone M2 box after Chapter 8.
4. Project A: the brief of stage 1 is complete, with the results of our own trial. Write the briefs of stages 2 and 3. The trial says that `lookup`, `change` and `missing` are too easy for models of 8 billion parameters, so stage 2 should ask for harder questions.
5. Parts 3 to 7. The environment for PyTorch is ready: `.venv/Scripts/python.exe` (torch 2.14.1, CUDA 13.0, RTX 4070 with 8 GB).

**Cost.** One chapter takes about a third to a half of a 5-hour limit and 5 to 8 percent of a weekly limit, on the Pro plan. A short conversation is
cheaper than a long one, so start a new session in this folder for each part.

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
- Linear models in modern work: baselines, and linear probes on embeddings (Chapter 26).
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
- Metrics from a confusion table: precision, recall, F1, ROC and AUC (derive AUC = P(score of a positive > score of a negative)), precision-recall curves, what imbalance does to each. Averages over classes.
- Decisions: the threshold from costs, derived. Why not resample by reflex.
- Calibration: reliability diagram, ECE and its bias with bins, the Brier score and its decomposition, temperature scaling. Proper scoring rules with a short proof for log loss.
- Leakage: five forms, each shown by a small experiment where the score is too good (target leakage, preprocessing on all data, duplicates, groups, time).
- Error analysis: slices, a table of causes, what the best possible fix could gain, and the danger of many slices (3.7). Regression metrics in brief.
- A one-page evaluation report that the reader can reuse in Project A.
**Investigation idea:** a model is excellent offline and poor online. The cause is a group or time leak that is not visible in any single column.
**Exercise ideas:** AUC in O(N log N) with ties, and its interval by bootstrap over groups; a grouped, stratified splitter; the best threshold under costs with an abstain option; a broken evaluation script with three leaks; estimating accuracy on new data from confidence.
**Closes Part 2:** milestone M2, and the checks before Part 3.
