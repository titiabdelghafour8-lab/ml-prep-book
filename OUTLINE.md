# Outline (draft v0.6)

**Purpose:** a guide to becoming a great ML and software engineer, with frontier labs as the bar.
**The book's job:** explain, show, test, and point to the next step.
**Your job:** solve without AI, build, ship, defend your decisions, and get feedback from people.

Setup: English, 44 working weeks at 15 h/week, one RTX 4070 Laptop GPU (8 GB VRAM).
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

**Project A: an evaluation tool for question answering, written by you.** It starts after Chapter 3, not here.
The first stage has its brief: `projects/a/STAGE1.md`.
Every stage starts from an empty folder or from your own code. "What counts as yours", below, sets the rules.

| After | You build | Done when |
|---|---|---|
| Ch. 3 | A loader for one public dataset (Moroccan consumer prices), 200 questions with answers computed by your code, and a runner that scores a small local model | You report accuracy with a confidence interval, and can explain every wrong answer in a sample of 20 |
| Ch. 5 | A paired comparison of two systems on the same questions, and their mistakes sorted by type | You can say whether the difference is real, and how many questions it would take to be sure |
| Ch. 8 | A fix for the largest type of mistake, tested on questions you had not looked at; a small API, Docker and CI | Someone else can run it with one command, and the write-up is public |

The Morocco by the Numbers assistant was made with AI, so it is not your project. Here it has one role:
it can be one of the systems you test, from the outside. Do not copy its loader, its questions or its checks.

Chapter 7 stays theory and exercises. Classical models have no project of their own.

## Part 3. Deep learning (5 weeks)
9. Backprop by hand and an MLP from scratch
10. PyTorch properly: tensors, autograd, modules, data loading, reproducibility
11. Training craft: initialization, normalization, regularization, mixed precision
12. Debugging neural networks: a set of broken training scripts to repair
13. CNNs, sequence models, embeddings and contrastive learning

## Part 4. Large language models (10 weeks)
14. Tokenization and text data: BPE, filtering, deduplication, contamination
15. The transformer line by line: attention, RoPE, norms, masking, shape checks
16. Pretraining: objectives, scaling laws, compute and memory estimates
17. Modern architectures: mixture of experts, long context, efficient attention
18. Inference: KV cache, sampling, batching, quantization, speculative decoding
19. Evaluation: benchmarks, building eval sets, LLM judges, statistical significance
20. Applied LLM systems: retrieval, structured output, tool calls, prompt injection
21. Agents: the loop, tools and environments, context, sandboxes, evaluating long tasks, failures

**Project B: GPT from scratch.** Many people have built one, so the code alone proves little to others.
Yours must answer one question of your own, with ablations, several seeds and a write-up.

## Part 5. Post-training and reinforcement learning (5 weeks)
22. Supervised fine-tuning: LoRA, QLoRA, data curation, synthetic data
23. RL foundations: MDPs, value functions, policy gradients, variance reduction
24. PPO and reward models: RLHF, reward hacking
25. DPO, GRPO and RL with verifiable rewards
26. Safety and interpretability: red-teaming, oversight, probing, sparse autoencoders.
    Includes a reading guide to published lab work, with prompts to form your own view

## Part 6. Software engineering and systems (7 weeks)
27. Professional code: design, testing, refactoring, code review, reading large codebases,
    directing and reviewing code written by AI
28. Concurrency and performance: threads, processes, asyncio, profiling, memory,
    and one hot loop rewritten in Rust or C++
29. Distributed systems: queues, replication, consistency, failures, idempotency
30. GPU performance: memory hierarchy, bottlenecks, torch.compile, CUDA and Triton kernels
31. Distributed training: DDP, FSDP/ZeRO, tensor and pipeline parallelism, checkpointing
32. Data pipelines and MLOps: feature stores, tracking, registries, drift, rollback
33. Serving and cloud: Docker, AWS, Terraform, CI/CD, observability, cost
34. ML system design: a method and 10 worked designs

**Project C: a model server, written by you.** It serves a small language model to several users at once:
request queue, batching, KV cache, limits, metrics, and load tests before and after each improvement.
It runs on your GPU first. A small version goes on AWS, with cost tracking and one-command teardown.

## Part 7. Research and interview craft (3 weeks, practised throughout)
35. Research skills: choosing questions, baselines, ablations, seeds and noise, writing results
36. Reading and reproducing papers; becoming a regular open-source contributor
37. Interviews: timed coding, theory out loud, project deep-dives, behavioral, resume

## Flagship project (6 reserved weeks; the environment is started during Part 4)
Post-train a small model with RL to turn questions into SQL. Answers are checked by running them.
Must include: a baseline, at least three ablations, several seeds, an honest failure analysis, tests,
and a public write-up.

- **After Chapter 19, build the environment:** databases, questions, a safe SQL runner and the reward.
  Run every query on several versions of the data, so a wrong query cannot win by luck.
- **After Chapter 25, train.** A model of about 1.5 billion parameters should fit in 8 GB with a
  memory-saving library. Test this with a one-hour run before planning the experiments.
- Lean 4 proofs are the harder second task, if time allows.

## What counts as yours
Labs will question you on your projects, without AI. So a project counts as evidence only if:
1. **You wrote the core.** For A: loader, scoring and statistics. For B: the model and training loop.
   For C: queue, batching and cache. For the flagship: environment, reward and experiments.
2. **AI had a limited role:** explaining ideas, reviewing code you had finished, and setup files such as Docker and CI.
3. **You can rebuild it.** One week later, rewrite one core part from an empty file, chosen at random, with no AI.
4. **You can defend it** for 20 minutes to someone who asks why after every answer.
5. **The README says what AI did.** This includes older work: show an AI-made project only with that label.

## Threads that run through the whole book
- **Software engineering:** from week 1, all code in files is typed, tested and reviewed. Part 6 goes deeper, it does not start it.
- **Timed coding:** three general interview problems per chapter (`timedNN.py`), no AI, about 110 in total. The tests also check the speed.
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
| M2 | Ch. 8 | 8 | Ship Project A and write your first technical post | The tool runs from Docker; the post gives your measured gain, its interval and one failure |
| M3 | Ch. 10 | 10 | Make your first open-source contribution: docs, a failing test or a small bug | A pull request is open and you answered the review |
| M4 | Ch. 12 | 12 | Help others debug: answer real training questions on a forum or issue tracker | Three useful, verified answers |
| M5 | Ch. 16 | 17 | Reproduce one result from a paper, at small scale | Your number, theirs, and an explanation of the gap |
| M6 | Ch. 19 | 20 | Contribute code to an ML library: a bug fix, a test or an eval task | A code pull request is merged, or reviewed with clear feedback |
| M7 | Ch. 21 | 23 | Second round of applications, with Project B as evidence, and your first mock interview | Resume reviewed by a person; five tailored applications sent |
| M8 | Ch. 25 | 27 | Start training for the flagship, with a one-page research proposal | The environment is tested; question, baseline, metric and stop rule are written down |
| M9 | Ch. 30 | 32 | Make a performance contribution, backed by a benchmark | Before and after numbers that others can reproduce |
| M10 | Ch. 33 | 34 | Deploy Project C for real users | Five people used it, and you fixed something they found |
| M11 | Ch. 36 + flagship | 42 | Publish the flagship and ask experts for criticism | Write-up is public; at least two outside reviews answered |
| M12 | Gate 4 | 44 | Apply to your top labs, and to the programs you are eligible for | Tailored applications sent, each with your best evidence |

**Open-source ladder:** docs or test (M3), small fix (M6), performance or feature (M9), regular contributor.
Stay with one or two projects, because maintainers remember people who come back.
The book gives a method for picking a project and a first issue, plus a list of candidates checked
for recent activity when that chapter is written.

**Check eligibility before M7, not at M12.** On 2026-12-13, the Anthropic Fellows Program required work
authorization in the US, UK or Canada, and did not sponsor visas. Anthropic said it does sponsor visas for
full-time jobs, but not for every role or candidate. Rules change, so read the current posting.

**Internships have their own calendar.** Many close months before they start, so do not wait for M7. After Chapter 5,
in January 2027 if you follow the plan, list 15 internships with their deadlines and what they ask for. Send the first
five applications that month, with M1 as evidence. Include ML and software teams outside the top labs: experience counts.
Update the list on the first day of each month.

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
5 + 3 + 5 + 10 + 5 + 7 + 3 = 38 weeks, plus 6 for the flagship and delays = 44.

## Open decisions
1. The question that Project B will answer (decide after Chapter 16)
2. Depth track (decide after Part 4)
