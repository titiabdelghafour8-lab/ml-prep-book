# ML preparation, outline v0.7

Can you take unfamiliar records, define the decision, find a leak, defend a baseline, hand over a running system, restore it after a failure and explain your choices without AI? Keep the tests, failures and feedback that answer this question.

**E** means essential. **S** means specialization. Do E in order. Choose one depth extension after Part 5. You can skip any S chapter without losing a prerequisite. Within chapters do the core exercises first. Optional problems add depth. Plan for one RTX 4070 Laptop GPU with 8 GB of memory. Shrink the model or task before cutting controls.

Chapters 0 through 13, both workshops, Project A and Project D exist. Later chapters and the other project stages are specifications. See STATUS.md before starting. The index registers a project stage only after a full trial, a brief, hints and a tested checker.

## How to work

Follow Chapter 0. Predict numbers, derive results, implement the core yourself, then compare with a library. Each chapter has an investigation, a broken program, three timed coding problems, oral questions and a challenge after three days. Review one recent and one older exercise each week. Use each part's skip test and catch-up plan when available. Take the test again at the end. A missed core problem stays in your log until you can redo it.

## Part 1. Foundations

0. E Start here: setup, study method, AI rules, baseline and progress log
1. E Python and NumPy: broadcasting, vectorization, types, tests and a broken loader
2. E Linear algebra: projections, eigenvalues, SVD and conditioning
3. E Probability and statistics: Bayes, likelihood, entropy, KL, intervals and paired comparisons
4. E Autograd: chain rule, computational graphs and gradient checks
5. E Optimization: SGD, momentum, AdamW, schedules and constrained optimization

**Workshop 1 (E), after 4 and before M1.** Use the terminal, Git branches, diffs and a debugger to isolate a failing test. Package the engine with declared dependencies. A peer installs it in a clean environment and reviews a change. Before this workshop use the setup in Chapter 0 for Git and tests.

## Part 2. Classical ML

6. E Linear models: regularization, bias, variance, logistic regression and probes
7. E Trees and clusters: forests, boosting, importance, k-means, mixtures and PCA
8. E Evaluation: splits, leakage, decisions, calibration and error analysis

**Project A: evaluate a model on questions about prices.**

- A1 after 3. Write a loader, generate 200 questions with computed answers and score a local model. Report an interval and explain 20 mistakes. Use projects/a/STAGE1.md. Treat the AI-built Morocco by the Numbers assistant as a black box. Never copy its loader, questions or checks.
- A2 after A1 and 5. Compare two systems on identical questions, estimate paired uncertainty and inspect disagreements. Keep the original mix separate from harder questions. Estimate the sample size needed to resolve a useful difference. Seal held-out questions for A3 by SHA-256 and resume one interrupted run. Use projects/a/STAGE2.md.
- **Workshop 2 (E)** after 8 and A2. Add configuration, logs, an API, a loader-to-scorer integration test, Docker and CI. Review a change, reproduce a failure locally and in CI, and have a peer follow the setup.
- A3 after Workshop 2. Fix a frequent error on development questions with counted looks. Commit the plan, then evaluate once on the sealed questions. Report the paired effect and uncertainty even if the fix fails. Ship at M2. Use projects/a/STAGE3.md.

## Part 3. Real data

9. E SQL and databases: after 1 and 3, define keys and cardinality, join price records, write a CTE and a window query unaided, inspect a query plan and expose a lag that crosses a missing month
10. E Reliable pipelines: after 9, use pandas, Parquet and DuckDB to validate units, duplicates, gaps and schema changes, version snapshots, interrupt an incremental import and verify an identical rerun
11. E Applied ML and forecasting: after 6–10, compare a scikit-learn pipeline with hand ridge, reconcile scaling, intercepts and penalties, then fit a boosting library and test rolling cutoffs with delayed features

**Project D: run a monthly price forecast.** Stage 1 (projects/d/STAGE1.md) after 10, stages 2 and 3 after 11. Reuse your A1 loader. Name the user, release date, horizon, allowable inputs and cost of error. Audit publication lag, revisions, missing series and redistribution rights before choosing data. Test a three-month horizon against actual release dates. Label a latest-only history a retrospective backtest. Archive every new vintage. Trial a second, messier source and inject known faults.

Keep whole dates together. Tune on earlier origins, seal the last period and perturb future records to test every earlier feature. Compare last available value, regularized linear regression and boosted trees by MAE in index points. State weighting, city and category errors and uncertainty across dates allowing for overlapping windows. Keeping the baseline earns full credit with evidence.

From a clean checkout rerun ingestion, training, scoring and scheduled batch prediction. Save snapshot, configuration, code version, preprocessing, model, metrics and forecast date. Replay a schema break and restore the previous model. Pass the data gate below. Operate for at least three months during later study. Record one outside request, an incident or drill, a rollback and a regression test. Start a new run only when the previous output can be identified and restored.

## Part 4. Deep learning

12. E Backprop and an MLP: rebuild from 2, 4 and 5, check gradients numerically, start a small language model with counts and an MLP, and write one whole backward pass by hand, through cross-entropy and batch normalization
13. E PyTorch: tensors, modules, loading and seeds, reproduce a NumPy step, move the language model of 12 and compare its hand-written gradients array by array
14. E Training craft: compare initialization, normalization and regularization, plot activations, gradients and update sizes while the language model gets deeper, measure mixed precision and resume a checkpoint
15. E Debugging: overfit one batch, name a planted training failure from the plots of 14 before the loss shows it, isolate it and prove the repair
16. E Representations: compare convolutional and sequence models on the language model of 12 to 15, embeddings and contrastive learning on a held-out task

## Part 5. Large language models

17. E Tokenization and data: implement BPE, filter and deduplicate, audit contamination
18. E Transformer: implement attention, RoPE and norms, verify masks and shapes
19. E Pretraining: estimate compute and memory, measure a small scaling experiment
20. S Modern architectures: compare mixture of experts, long context and efficient attention
21. E Inference: from 18–19, separate prefill and decode, test KV and prefix caches, explain paged attention, benchmark sampling, batching, quantization and speculative decoding by time to first token and tokens per second. S section on the ideas of AWQ, GPTQ and EAGLE
22. E Evaluation: build benchmarks, audit judge errors and paired effects using 8
23. E Applied systems: test retrieval, structured output and tool calls with untrusted inputs
24. E Agents: implement a bounded loop with isolated tools and evaluate long-task failures
25. S Diffusion and multimodal models: from 16 and 18, implement a small denoising experiment and compare aligned and shuffled inputs

**Project B: GPT from scratch.** Choose one paper result and a question by 19. Follow the reproduction protocol below. Build your own model and training loop. Include a baseline, ablations, repeated seeds and a public explanation of the gap. Use this same study at M5.

## Part 6. Post-training and reinforcement learning

26. E Fine-tuning: from 18–19, compare LoRA and QLoRA, curate and audit synthetic examples
27. E Reinforcement learning: derive policy gradients from MDPs and value functions, measure variance reduction
28. E PPO and reward models: use 27 to explain RLHF and expose a reward failure
29. E DPO, GRPO and verifiable rewards: compare objectives on a small controlled example and test the reward
30. S Safety and interpretability: compare oversight methods, probes and sparse autoencoders against controls, critique published lab work

**Flagship (E).** After 22 and SQL, build an isolated read-only question-to-SQL environment with resource limits and a tested reward. Check each answer against several database instances. After 29 pass M8 before training. Pilot a complete small run on 8 GB, recording time and peak memory. Reduce model size or sequence length as needed. Report a baseline, at least three ablations, several seeds, failed runs, tests and a public write-up. Lean proofs are an optional extension.

## Part 7. Software engineering and systems

31. E Professional code: read an unfamiliar codebase, test and refactor it, review a human and an AI-generated patch
32. E Concurrency and profiling: benchmark threads, processes and asyncio, use a roofline model to distinguish memory and compute limits and locate latency bottlenecks. Rust or C++ rewrite optional
33. E Distributed systems: test queues, retries, replication, consistency and idempotency under failure
34. S GPU performance: trace memory traffic, profile with Nsight, derive FlashAttention and compare torch.compile and custom CUDA or Triton kernels
35. E Distributed training: from 14, 19 and 33, reason about DDP, FSDP/ZeRO, tensor and pipeline parallelism, test checkpoint recovery locally. Several machines optional. S section on serving parallelism and separate prefill and decode workers, concepts only
36. E Operating ML: use the pipeline from 10, track models and features, detect drift and degradation, run an incident, rollback and design an online experiment
37. E Serving and cloud: deploy on one stack with Docker, AWS, Terraform, CI/CD, observability, cost limits and tested teardown. Explain when Kubernetes or Ray would help in one page
38. E ML system design: defend trade-offs and failure handling across ten worked designs

**Project C: serve a small language model.** Build the queue, batching, limits and cache after 21 and 33. Use 36–37 to monitor and release it. Measure latency percentiles, throughput, memory and cost under a fixed load, change one bottleneck and repeat. Roll back a failed deploy. Run locally first, then deploy a small version with a spending limit and one-command teardown. Maintain it through a user-requested change. Reuse A's CI. Compare with one established engine on the same GPU, model, precision, prompts, output lengths and concurrency. Explain the gap. Before naming vLLM or llama.cpp in the brief, verify Windows compatibility and seek permission before installing an engine.

## Part 8. Research and interviews

39. E Research practice: challenge a baseline, choose ablations and seeds, explain uncertainty and rewrite the flagship results
40. E Papers and open source: audit a reproduction, respond to review and sustain contributions
41. E Interviews: timed coding, oral theory, system design, project defense, behavioral answers and resume review

## What counts as yours

Write the core without AI. For A that includes loader, questions, scoring and statistics. For D it includes SQL, validation, cutoffs, features and the rerun logic. For B, C and the flagship it includes the components named above. AI may explain an idea, review finished work and help with setup files. Disclose all help in the README. Label earlier AI-built work. After a week rebuild a random core component from an empty file without help and defend your choices for 20 minutes.

## Milestones and outside work

Start with one or two active repositories. Read contribution instructions, reproduce an issue and agree on scope before proposing a change. Return for M6 and M9. Keep the review and your response. A reviewed change counts even if a maintainer declines to merge it. If nobody replies, seek an independent review and record the outcome honestly.

From Part 4 read a paper regularly. Before M5 record the claim, data split, baseline, metric, seed list and compute limit before running anything. Reproduce one figure or table at small scale, show individual runs and explain discrepancies. Chapter 40 revisits this work.

| Milestone | Unlock | Evidence |
|---|---|---|
| M1 | 4 and Workshop 1 | Publish a tested autograd package. A peer installs it and reviews a change. Diagnose a failing test from a terminal. |
| M2 | 8, Workshop 2 and A3 | Publish the Docker command and technical post with paired effect, interval and one failure. |
| M3 | 13 | Submit documentation, a test or a small fix. Record a review and response. |
| M4 | 15 | Give three verified answers to real training questions. Keep reproductions. |
| M5 | 19 and B experiment | Show the paper's number, your number and a defensible explanation of the gap. |
| M6 | 22 | Submit a tested ML library change or evaluation task and respond to feedback. |
| M7 | 24 and B | Have a person review your resume, run a mock interview and send five tailored applications. |
| M8 | 29 and tested SQL environment | Write a one-page proposal with baseline, metric, controls and stopping rule. Pass the memory pilot. |
| M9 | 32 | Contribute a performance change with a repeatable before/after benchmark. No kernel work required. |
| M10 | 37 and running C | Five people use it. Fix one reported problem and confirm the fix with a user. |
| M11 | 40 and flagship | Publish code and results and respond to two outside reviews. |
| M12 | Gate 4 | Send tailored applications to eligible programs and labs with your strongest evidence. |

Track real deadlines from the start. After 5 list 15 internships, check location and work authorization against current postings and send the first five applications using M1 when available. Include software and ML teams outside the labs. Refresh monthly and apply earlier when deadlines require it. A milestone records evidence and never delays an application.

## Readiness gates

Closed book, timed, without AI. If you miss a condition, log it, repeat the indicated work and retry on a fresh case. A pass requires every item.

- **Data gate after 11 and D, before 12.** In 90 minutes a reviewer gives you an unseen file with a duplicate key, late observation and unseen category. Inspect, repair or quarantine, score only eligible records, rerun and defend release or rollback. Show no future leakage or duplicate outputs, account for every exclusion, reproduce the last good result and explain what an accuracy test would miss. Revisit 9–11 for a failed import or 8 and 11 for evaluation.
- **Gate 1 after Part 4.** In 90 minutes write backprop and an MLP from memory, check gradients and repair a broken run. Repeat 12–15 as needed.
- **Gate 2 after Part 5.** In 90 minutes write a small transformer with mask tests, then defend B for 20 minutes. Repeat 17–19 and 22.
- **Gate 3 after Part 7.** In 90 minutes solve a concurrency problem and defend a system design. Demonstrate a deployed C and rollback, plus D's three monthly operating records. Repeat 32–38 as relevant, skipping S.
- **Gate 4 after Part 8 and M11.** Complete two 60-minute interviews with a person, one coding and theory, one design and project defense. Have them check correctness, tests, trade-offs and failure recovery. Resolve each missed criterion in a fresh interview. Revisit 39–41 and the underlying weak chapter.

## Workload estimate

These are unmeasured planning allowances. Allocate each hour once. A project report or reproduction inside B belongs to its build budget. Outside work covers separate reading and interactions. Recalculate after two chapters and every project. University exams pause the schedule.

| Activity | Hours | Basis |
|---|---:|---|
| Chapter study | 555 | 37 essential numbered chapters after 0 at 15 each including exercises, investigation, timed work and recall |
| Setup and workshops | 36 | Chapter 0 and entry test 5, Workshop 1 12, Workshop 2 19 (including 1 to install Docker), peer handoff and delayed recall |
| Checks and retries | 24 | Part tests, data gate, Gates 1–3 and retries |
| M1 and A | 50 | Package 7, A1 13, A2 12, A3 18 |
| D | 41 | Stage 1 14, stage 2 14, stage 3 10, three monthly runs at 1 each. The data gate is under checks |
| B and C | 95 | B 45 including reproduction, C 50 including deployment and maintenance |
| Flagship | 84 | Environment 16, pilot 8, experiments 40, analysis and publication 20 |
| Outside work | 75 | Papers 20, open source 20, external feedback and writing 12, applications 15, mocks including Gate 4 and follow-up 8 |
| Inference additions | 10 | Extra essential study 7 and Project C comparison 3 |
| Reserve | 60 | Debugging overruns, interruptions and delays |

**Total estimate 1,030 hours** including 622 study and checks, 273 building, 75 outside and 60 reserve. At 15 available hours this is 69 active weeks rounded up before specialization. It says nothing about your graduation date. Compare remaining hours with real capacity and flag a shortfall early.

Choose a depth track after Part 5. Budget another 25 hours for reading, three harder exercises and one extension in evaluation, RL, interpretability or inference. Add 15 per S chapter taken (20, 25, 30, 34). Allow another 5 hours for all inference specialization additions. One extension with all four S chapters and those additions gives 1,120 hours. Price extra hardware, Lean or multi-machine work separately after a pilot. No exercise here replaces real cluster experience, mentors or external review.
