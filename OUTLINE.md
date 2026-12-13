# Outline (draft v0.4)

**Purpose:** a guide to becoming a great ML and software engineer, with frontier labs as the bar.
**The book's job:** explain, show, test, and point to the next step.
**Your job:** solve without AI, build, ship, defend your decisions, and get feedback from people.

Setup: English, 43 working weeks at 15 h/week, one RTX 4070 Laptop GPU (8 GB VRAM).
Size: quality decides the length. About 550 pages expected, with no hard limit. Sections are marked **core** (about 350 pages) or **optional**.

## Quality rules
- Every paragraph must teach, show, test or warn. If removing it loses nothing, remove it.
- Never skip a step that a reader needs in order to follow a derivation or run the code.
- One good example beats three similar ones. Explain each idea once, then link back to it.
- No filler: no motivational padding, no history unless it explains a design, no repeated summaries.
- A chapter is done when its code and tests pass, its math has had a second review, its sources
  were opened and checked, and a cutting pass has removed what is not needed.
- Corrections go in an errata page. Fast-changing chapters carry a "last checked" date.

## Teaching tools
- **Skip tests** before each part, so you do not study what you already master.
- **Stepped hints** for each exercise: small hint, bigger hint, then the solution. Kept in the repo.
- **Catch-up plan** for each part: the minimum version that keeps you moving after a bad month.

## Every chapter contains
1. The problem it solves, and the intuition
2. The math that matters, derived step by step
3. Working code, run and tested
4. Common mistakes, and how to spot them
5. An engineering note: how this looks in production code
6. Exercises with pytest tests (solutions kept apart)
7. Interview questions to answer out loud
8. Matching TensorTonic problems, and exact further reading
9. A stream challenge: goal, time limit, pass mark

## Part 0. Start here (before week 1)
0. Study method, AI-use rules, environment, baseline test, progress tracker

## Part 1. Foundations (5 weeks)
1. Python and NumPy for ML: vectorization, broadcasting, typing, tests
2. Linear algebra: projections, eigenvalues, SVD, conditioning
3. Probability, statistics and information theory: MLE, Bayes, entropy, KL, confidence intervals
4. Autograd from scratch: chain rule, computational graphs, gradient checking *(sample chapter)*
5. Optimization: SGD, momentum, Adam, AdamW, schedules

## Part 2. Classical ML (3 weeks)
6. Linear and logistic regression, regularization, bias and variance
7. Trees, random forests and gradient boosting; k-means and PCA
8. Evaluation: splits, metrics, calibration, imbalance, leakage, error analysis

**Project A: Morocco data system.** Ingestion, features, model, API, Docker, CI, monitoring.

## Part 3. Deep learning (5 weeks)
9. Backprop by hand and an MLP from scratch
10. PyTorch properly: tensors, autograd, modules, data loading, reproducibility
11. Training craft: initialization, normalization, regularization, mixed precision
12. Debugging neural networks: a set of broken training scripts to repair
13. CNNs, sequence models, embeddings and contrastive learning

## Part 4. Large language models (9 weeks)
14. Tokenization and text data: BPE, filtering, deduplication, contamination
15. The transformer line by line: attention, RoPE, norms, masking, shape checks
16. Pretraining: objectives, scaling laws, compute and memory estimates
17. Modern architectures: mixture of experts, long context, efficient attention
18. Inference: KV cache, sampling, batching, quantization, speculative decoding
19. Evaluation: benchmarks, building eval sets, LLM judges, statistical significance
20. Applied LLM systems: RAG, tool use, agents, structured output, prompt injection

**Project B: GPT from scratch**, with ablations and a write-up.

## Part 5. Post-training and reinforcement learning (5 weeks)
21. Supervised fine-tuning: LoRA, QLoRA, data curation, synthetic data
22. RL foundations: MDPs, value functions, policy gradients, variance reduction
23. PPO and reward models: RLHF, reward hacking
24. DPO, GRPO and RL with verifiable rewards
25. Safety and interpretability: red-teaming, oversight, probing, sparse autoencoders.
    Includes a reading guide to published lab work, with prompts to form your own view

## Part 6. Software engineering and systems (7 weeks)
26. Professional code: design, testing, refactoring, code review, reading large codebases
27. Concurrency and performance: threads, processes, asyncio, profiling, memory
28. Distributed systems: queues, replication, consistency, failures, idempotency
29. GPU performance: memory hierarchy, bottlenecks, torch.compile, CUDA and Triton kernels
30. Distributed training: DDP, FSDP/ZeRO, tensor and pipeline parallelism, checkpointing
31. Data pipelines and MLOps: feature stores, tracking, registries, drift, rollback
32. Serving and cloud: Docker, AWS, Terraform, CI/CD, observability, cost
33. ML system design: a method and 10 worked designs

**Project C: LLM app on AWS**, with evals, cost and latency tracking, and one-command teardown.

## Part 7. Research and interview craft (3 weeks, practised throughout)
34. Research skills: choosing questions, baselines, ablations, seeds and noise, writing results
35. Reading and reproducing papers; becoming a regular open-source contributor
36. Interviews: timed coding, theory out loud, project deep-dives, behavioral, resume

## Flagship project (6 reserved weeks, started during Part 5)
Post-train a small model with RL on a task whose answers can be checked automatically
(Lean 4 proofs, math or code; to be decided). Must include: a baseline, at least three ablations,
several seeds, an honest failure analysis, tests, and a public write-up.

## Threads that run through the whole book
- **Software engineering:** from week 1, all code in files is typed, tested and reviewed. Part 6 goes deeper, it does not start it.
- **Timed coding:** three general interview problems per chapter (`timedNN.py`), no AI, about 100 in total. The tests also check the speed.
- **Review:** spaced repetition weekly, and a closed-book test after each part.
- **Open source:** a ladder that starts at milestone M3 and climbs through M6 and M9.
- **Papers:** one a week from Part 3, first reproduction at milestone M5.

## Choose one depth track (from Part 5)
Each track has a reading path, three harder exercises and a project extension:
post-training and RL / evals / interpretability and safety / inference and GPU performance.

## Milestones: "you are ready to..."
Gates test what you know. Milestones send you out to use it. Each one appears in the book as a
full-page box right after the chapter that unlocks it, with: a readiness check, the exact steps,
what done looks like, common mistakes, and what to record as evidence for your resume.

| # | Unlocked after | About week | You are ready to... | Done when |
|---|---|---|---|---|
| M1 | Ch. 4 | 4 | Publish your first repo: a tiny autograd with tests and a README | A stranger can install it and run the tests |
| M2 | Ch. 8 | 8 | Ship Project A and write your first technical post | The API runs from Docker; the post explains one decision and one failure |
| M3 | Ch. 10 | 10 | Make your first open-source contribution: docs, a failing test or a small bug | A pull request is open and you answered the review |
| M4 | Ch. 12 | 12 | Help others debug: answer real training questions on a forum or issue tracker | Three useful, verified answers |
| M5 | Ch. 16 | 17 | Reproduce one result from a paper, at small scale | Your number, theirs, and an explanation of the gap |
| M6 | Ch. 19 | 20 | Contribute code to an ML library: a bug fix, a test or an eval task | A code pull request is merged, or reviewed with clear feedback |
| M7 | Ch. 20 | 22 | Start applying for internships, and do your first mock interview | Resume reviewed by a person; first five applications sent |
| M8 | Ch. 24 | 26 | Start the flagship, with a one-page research proposal | Question, baseline, metric and stop rule are written down |
| M9 | Ch. 29 | 31 | Make a performance contribution, backed by a benchmark | Before and after numbers that others can reproduce |
| M10 | Ch. 32 | 33 | Deploy Project C for real users | Five people used it, and you fixed something they found |
| M11 | Ch. 35 + flagship | 41 | Publish the flagship and ask experts for criticism | Write-up is public; at least two outside reviews answered |
| M12 | Gate 4 | 43 | Apply to your top labs, fellowships and residencies | Tailored applications sent, each with your best evidence |

**Open-source ladder:** docs or test (M3), small fix (M6), performance or feature (M9), regular contributor.
Stay with one or two projects, because maintainers remember people who come back.
The book gives a method for picking a project and a first issue, plus a list of candidates checked
for recent activity when that chapter is written.

**If you are not ready:** the box names the chapters to revisit. Being late is fine; skipping a milestone is not.
A merge depends on maintainers, so a well-made pull request that got a real review also counts.

## Readiness gates
Closed-book, timed, no AI. If you fail one, the book lists what to repeat.
- **Gate 1 (after Part 3):** write backprop and an MLP from memory; repair a broken training script
- **Gate 2 (after Part 4):** write a transformer from memory; defend Project B for 20 minutes
- **Gate 3 (after Part 6):** one full system design; one concurrency problem; Project C deployed
- **Gate 4 (after Part 7):** two mock interviews with a real person; flagship write-up published

## What this book cannot do
Give you experience on large clusters, replace mentors and reviewers, or promise an offer.
It says so, and tells you where to look for those things.

## Time check
5 + 3 + 5 + 9 + 5 + 7 + 3 = 37 weeks, plus 6 for the flagship and delays = 43.

## Open decisions
1. Flagship task: Lean 4, math or code
2. Depth track (decide after Part 4)
3. Project C topic: something you would really use
