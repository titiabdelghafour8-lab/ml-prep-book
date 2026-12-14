# Revision plan, approved by the user on 2026-12-14

Planning is done. Nothing below is implemented yet. The rules are in `REVISION_BRIEF.md` (no commit or push unless asked, the two review files stay as they are).
Suggested start: after the weekly limit resets on 2026-12-19 at 14:00.

**"Complete" means:** the student takes records they have never seen and a real decision, finds the leaks, beats or defends a simple baseline,
hands over a system that someone else can run, recovers it after a failure, and explains every choice without AI. A topic that does not serve this stays out.

## Chapters: 37 become 41, in 8 parts
E = essential, S = specialization. Chapters 0 to 8 keep their numbers.

| New | Old | Title | Label |
|---|---|---|---|
| 0 to 5 | same | Part 1, Foundations | E, written |
| 6 to 8 | same | Part 2, Classical ML | E, written |
| 9 | new | **Part 3, Real data.** SQL and databases | E |
| 10 | new | Reliable data pipelines: dataframes, Parquet, DuckDB, validation, schema changes, versions, safe reruns | E |
| 11 | new | Applied ML with libraries: scikit-learn pipelines, features, boosting libraries, forecasting and backtests | E |
| 12 to 16 | 9 to 13 | Part 4, Deep learning | E |
| 17 to 19 | 14 to 16 | Part 5, LLMs: tokenization, transformer, pretraining | E |
| 20 | 17 | Modern architectures | S |
| 21 to 24 | 18 to 21 | Inference, evaluation, applied systems, agents | E |
| 25 | new | Diffusion and multimodal models | S |
| 26 to 29 | 22 to 25 | Part 6, Post-training: fine-tuning, RL basics, PPO and reward models, DPO and GRPO | E |
| 30 | 26 | Safety and interpretability | S |
| 31 to 33 | 27 to 29 | Part 7, Systems: professional code, concurrency and profiling, distributed systems | E |
| 34 | 30 | GPU performance and kernels | S |
| 35 | 31 | Distributed training (concepts essential, several machines optional) | E |
| 36 | 32 | Operating ML: monitoring, drift, rollback, incidents, online experiments (the pipeline part moves to Chapter 10) | E |
| 37, 38 | 33, 34 | Serving and cloud, ML system design | E |
| 39 to 41 | 35 to 37 | Part 8, Research, papers and open source, interviews | E |

**Two workshops (E, new):** one after Chapter 4 (terminal, Git, packaging, debugging), before M1.
One before Project A stage 3 (configuration, logs, code review, Docker, CI).

## Projects
| Project | When | Label |
|---|---|---|
| A. Testing a language model | Chapters 3 to 8 | E |
| D. Price forecast, run every month (new) | after Chapter 11 | E |
| B. GPT from scratch, also the paper reproduction | Part 5 | E |
| C. Model server | Part 7 | E |
| Flagship: RL for SQL | after Chapter 29 | E (Lean part: S) |

Project D ends with a 90-minute test without AI: repair a damaged monthly file (duplicate key, late observation, unseen category),
rerun without duplicates, defend the decision. Then the student runs the system for at least three months.

## Inference additions, approved by the user on 2026-12-14
Chosen after comparing the plan with a public roadmap for inference engineers. No new chapter, nothing removed. Rough guess: 10 to 15 extra hours of study.
The test for each topic: does it teach an idea that lasts, or only the name of a tool?

| Where | Add | Label |
|---|---|---|
| Chapter 21, Inference | prefill and decode, paged attention, prefix caching, time to first token and tokens per second | E |
| Chapter 21, Inference | the idea behind AWQ, GPTQ and EAGLE, briefly, without a full implementation | S section |
| Chapter 32, Concurrency and profiling | the roofline model: is memory or compute the limit? | E |
| Chapter 34, GPU performance | FlashAttention in depth, profiling with Nsight | S |
| Chapter 35, Distributed training | parallelism for serving, and prefill and decode on separate machines (ideas only, one GPU cannot show it) | S section |
| Chapter 37, Serving and cloud | one page on Kubernetes and Ray: what they do, and when you need them | E |
| Project C | compare the student's server with one real engine (vLLM or llama.cpp) on the same GPU and workload, and explain the gap | E |

Left out: CUTLASS, Dynamo, and a tour of every engine. Installing an engine needs the user's approval first. Check that vLLM runs on this
Windows laptop before the brief of Project C names it. `OUTLINE.md` does not have these additions yet: add them when the revision resumes.

## Price data for Project D: suitable, with conditions
Quick test on 2026-12-14, file `I_I4166_data.xlsx`: 2,744 series, January 2017 to August 2026, 116 months, no missing month or value.
70% of monthly changes are exactly zero. Mean absolute error in index points, 266 food series, rolling origins:

| Horizon | Last value | Ridge | Boosted trees | Gain of trees, 2 standard errors | Trees better in |
|---|---:|---:|---:|---:|---:|
| 1 month | 2.23 | 2.15 | 2.13 | 0.10 ± 0.07 | 18 of 24 months |
| 3 months | 4.37 | 4.23 | 4.13 | 0.24 ± 0.21 | 18 of 23 months |

- On all series at 3 months, no model clearly beats the last value (trees: 0.03 ± 0.03).
- The 3-month windows overlap, so that interval is too narrow. The models were not tuned.
- August was published on 30 October, so about 3 months ahead is the realistic horizon.
- The file is too clean: add a messier source (the daily rainfall files of the Souss-Massa basin agency are candidates, not checked yet) and planted faults.
- Only the latest version exists, so past revisions are invisible: say "retrospective backtest", and keep each new monthly file from now on.
- Do the whole project in a scratch folder before publishing the brief. Do not publish the models or these numbers as a solution.

## Decisions on the reviews
- **Accepted:** SQL, the forecasting project, the damaged-file test, engineering skills taught earlier, stricter tests for the book, project time kept apart from chapter time (weeks 4 and 5 were overbooked).
- **Changed:** PPO, DPO and GRPO stay essential, because the flagship needs them.
- **Rejected:** the 44-week table and the cuts made only to fit it. The user wants no fixed number of hours.
- **Technical review:** findings fixed in `f563346`, except results near 1e308 and weights near 5e-324. Still to check: the items it lists as "Unsure" (simulation recipes and seeds).
- The full record, finding by finding, goes in `REVIEW_DECISIONS.md` during the implementation.

## Time
A rough, unmeasured guess: 900 to 1,000 hours (600 for chapters, 265 for projects, 75 or more for papers, applications and open source).

## Order of work
1. `OUTLINE.md`, Chapter 0, `PROGRESS.md`, milestones M1 to M12, gates, `CHAPTER_GUIDE.md`, `STATUS.md`, and every mention of Chapters 9 to 37 or Parts 3 to 7 in the written files.
2. Independent review of Chapter 8, then close Part 2 (skip test, catch-up table, checks before Part 3, M2 box).
3. The two workshops and Project A stages 2 and 3.
4. Part 3 and Project D, then Parts 4 to 8.
