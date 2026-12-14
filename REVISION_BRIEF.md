# Revision brief, received 2026-12-14

Planning done and approved by the user on 2026-12-14: see `REVISION_PLAN.md`. The implementation has not started.

**Third review, added by the user on 2026-12-14:** `REVIEW_ASTRA_CH08.md`, in `Development/ml-prep-book-review` (Chapter 8, and a recheck of the earlier fixes).
It is in scope with the two others, and it is not read yet. Reported: score 78/100; 167 targeted tests passed; mathematical inaccuracies, defects in reference
solutions, weak conclusions in the investigation, wrong answers that pass the tests; 34 of 36 earlier wrong answers are now rejected; some numerical issues remain.
For every finding: reproduce the counterexample, accept, partly accept or reject it with a reason, fix it with a regression test, and search the whole book for
similar mistakes. Keep mathematics, teaching and code consistent across chapters. Do not modify the report. Start only when the user says so.
The message also said "preserve the 660-hour budget". Asked about it, the user confirmed the same day: no fixed hours.

**Change by the user, later on 2026-12-14. It replaces the 660 hours, the 44 weeks and the 15 hours per week below:**
"there is no need to fix a number of hours I just want the book to be complete". So do not cut or make optional a topic only to fit a number
of hours. Still give honest time estimates, a good order, and say what is essential and what is specialization. The quality rules stay: no filler.

You are the principal author, technical editor, curriculum designer and
engineering lead of this book.

Read these two independent reviews in full:

- REVIEW_ASTRA.md
- CURRICULUM_REVIEW_FOR_CLAUDE.md

Your assignment is to critically evaluate both reviews and IMPLEMENT
the changes that genuinely improve the book, curriculum and supporting
codebase.

This is an implementation task. Do not stop after producing an assessment,
recommendations or a proposed plan.

============================================================
1. THE ULTIMATE OBJECTIVE
============================================================

The purpose of this book is to help me become an exceptional ML and
software engineer by graduation, with frontier AI labs as the long-term
standard.

I want to graduate capable of:

- Understanding and deriving the mathematics behind ML.
- Implementing fundamental algorithms independently.
- Building reliable ML systems from messy real-world data.
- Designing trustworthy experiments and evaluations.
- Debugging unfamiliar code and training failures.
- Developing, deploying, monitoring and maintaining production systems.
- Reading research papers and reproducing results.
- Contributing meaningfully to existing engineering projects.
- Defending technical decisions under serious questioning.
- Working independently without depending on AI.

Preserve the ambition of the book while making the path realistic,
coherent and executable.

The existing constraints are:

- 44 working weeks.
- Approximately 15 hours per week.
- 660 total hours.
- One RTX 4070 Laptop GPU with 8 GB of VRAM.
- A student balancing this preparation with university.

Do not silently violate these constraints.

============================================================
2. UNDERSTAND THE ENTIRE REPOSITORY FIRST
============================================================

Before editing, inspect the entire repository and understand its
architecture, conventions and dependencies.

Read all relevant authoring instructions, including:

- CLAUDE.md and applicable .claude instructions
- OUTLINE.md
- CHAPTER_GUIDE.md
- README.md
- STATUS.md
- PROGRESS.md
- ERRATA.md
- Existing chapters
- Project briefs
- Exercise and solution conventions
- Test infrastructure
- Build scripts
- Index generation and progress tracking
- Existing milestone and readiness-gate mechanisms
- Both review documents

Identify where information is duplicated, generated or dependent on
another file.

Understand the distinction between material already implemented and
material that exists only in the outline.

Do not assume the reviews understand every design decision.

============================================================
3. CRITICALLY EVALUATE BOTH REVIEWS
============================================================

Treat each review as an independent expert opinion that may itself
contain mistakes.

For EVERY finding in REVIEW_ASTRA.md:

- Locate the relevant source.
- Reproduce the reported defect independently.
- Redo the mathematics yourself.
- Run the counterexample where applicable.
- Check the original source or paper when necessary.
- Determine whether the example satisfies the stated input contract.
- Evaluate the educational importance of the defect.
- Decide whether to accept, partially accept or reject it.

For EVERY recommendation in CURRICULUM_REVIEW_FOR_CLAUDE.md:

- Evaluate its usefulness against the graduation objective.
- Determine whether existing or planned content already addresses it.
- Estimate its time cost and prerequisites.
- Consider what must be shortened, combined, moved or made optional.
- Evaluate whether it improves practical competence.
- Consider whether there is a better way to achieve the same outcome.

Do not blindly agree with either reviewer.

Do not dismiss a genuine issue merely because the original design was
intentional or the existing tests pass.

Distinguish between:

- Mathematical or factual errors.
- Incorrect or incomplete implementations.
- Tests that accept incorrect solutions.
- Ambiguous specifications.
- Missing prerequisites.
- Numerical edge cases.
- Pedagogical weaknesses.
- Curriculum design problems.
- Unnecessary complexity.
- Subjective preferences.

Maintain a decision record covering every finding and recommendation,
with the decision, reasoning, relevant files and verification performed.

Do not spend the entire task writing this record. Implement the accepted
changes as you proceed.

============================================================
4. IMPLEMENT THE TECHNICAL CORRECTIONS
============================================================

Correct every independently verified defect from REVIEW_ASTRA.md in
the appropriate source files.

This includes, where applicable:

- Mathematical derivations and assumptions.
- Incorrect universal statements.
- Missing conditions and boundary cases.
- Numerical stability.
- Reference implementations.
- Exercise specifications.
- Hints and model answers.
- Automated tests.
- Worked examples.
- Figures and captions.
- Investigation guides.
- Stream challenges.
- Timed coding problems.
- Citations and factual claims.

For numerical edge cases, use engineering judgment. When a sophisticated
numerical solution would distract from the lesson, explicitly define a
reasonable input contract and explain the limitation.

Do not complicate beginner code unnecessarily.

For test weaknesses:

- Reproduce the incorrect solution that currently passes.
- Add a meaningful regression test that rejects it.
- Verify that the correct reference solution still passes.
- Check for nearby weaknesses beyond the exact reported example.
- Avoid tests that reject valid alternative implementations.
- Use independent oracles wherever practical.
- Do not claim that a timing test proves asymptotic complexity.

For repair exercises, preserve the intended bugs in the starter files.
Verify that leaving each individual intended bug unfixed causes the
appropriate test to fail.

Never accidentally solve a student exercise in its starter file.

When correcting a defect, search for the same misconception or faulty
pattern throughout the repository and correct verified occurrences.

============================================================
5. IMPROVE THE CURRICULUM
============================================================

Critically assess and implement the curriculum improvements.

Pay particular attention to:

A. Practical data engineering

- SQL, joins, CTEs and window functions.
- Relational databases and query plans.
- Data extraction and transformation.
- Pandas or Polars.
- Parquet and DuckDB where appropriate.
- Data validation and schema changes.
- Missing, duplicated and inconsistent records.
- Data versioning and reproducibility.
- Reliable incremental pipelines.

B. End-to-end classical machine learning

Evaluate the proposal for a compulsory classical ML project using
real-world data.

The student should experience:

- Defining the prediction problem.
- Working with imperfect raw data.
- Establishing a credible baseline.
- Feature engineering.
- Preventing leakage.
- Choosing an appropriate validation strategy.
- Comparing models fairly.
- Using established ML libraries.
- Performing error analysis.
- Packaging a reproducible pipeline.
- Deploying or operating the resulting system.
- Detecting failures and recovering from them.

Consider reusing the student's Moroccan price data infrastructure if
it supports a genuinely useful and statistically defensible project.

Verify dataset suitability before committing to the project design.

C. Software engineering throughout the book

Introduce engineering practices progressively from the beginning:

- Git and collaboration.
- Linux and terminal skills.
- Python packaging.
- Dependency management.
- Type hints.
- Testing.
- Logging.
- Configuration.
- Debugging.
- Code review.
- Reading unfamiliar codebases.
- APIs.
- Docker.
- CI/CD.

Make these observable requirements in exercises and projects rather
than simply mentioning them in prose.

D. Practical ML tooling

Preserve from-scratch implementations while connecting them to mature
libraries used in real engineering work.

Students should understand library defaults, assumptions, trade-offs,
failure modes and discrepancies with their own implementations.

E. Production experience

Require at least one system to be maintained over an extended period.

Include realistic operational exercises involving:

- Data quality failures.
- Changing schemas.
- Model degradation.
- Performance bottlenecks.
- Failed deployments.
- Monitoring.
- Rollbacks.
- Reproducibility.
- User feedback.

F. Collaboration and external validation

Strengthen the existing internship, open-source, technical writing,
external feedback and collaborative engineering milestones.

G. Research and specialization

Preserve the path toward frontier-lab research engineering.

Determine which advanced LLM, RL, GPU and distributed systems topics
belong in the compulsory curriculum and which belong in optional
specialization tracks.

Avoid sacrificing fundamental engineering competence for excessive
breadth in advanced topics.

============================================================
6. MAKE THE SCHEDULE HONEST
============================================================

Reconstruct the complete schedule using actual workload estimates.

Account for:

- Reading and derivations.
- Running code.
- Exercises.
- Timed coding.
- Open investigations.
- Stream challenges.
- Spaced repetition.
- Projects.
- Debugging.
- Research papers.
- Open-source contributions.
- Technical writing.
- Applications.
- Mock interviews.
- Maintenance.
- Unexpected delays.

The total must reconcile with 660 hours.

Do not assign 15 hours of chapter work and then add projects on top
of those same 15 hours.

Create realistic weekly schedules for:

- An ordinary learning week.
- A project-heavy week.
- An exam or university-heavy week.
- A catch-up week.

Distinguish clearly between core and optional work.

If the objectives cannot realistically fit within the constraints,
explain the conflict, implement the strongest feasible core curriculum,
and provide a clearly separated extended track.

Do not pretend that an untested time estimate is proven.

============================================================
7. MAINTAIN CONSISTENCY ACROSS THE ENTIRE BOOK
============================================================

This is a critical requirement.

The repository must read and function as one deliberately designed
curriculum after the changes.

Whenever you change something, identify every dependent location and
update it accordingly.

Audit and synchronize:

- Chapter numbering and ordering.
- Part numbering and ordering.
- Section references.
- Prerequisites.
- Learning objectives.
- Mathematical notation.
- Terminology.
- Code interfaces.
- Examples and printed outputs.
- Figures and captions.
- Exercise numbering.
- Starter files.
- Reference solutions.
- Hints.
- Tests and test commands.
- Difficulty labels.
- Time estimates.
- Skip tests.
- Catch-up plans.
- Projects and their stages.
- Project prerequisites.
- Milestones M1–M12.
- Readiness gates.
- Specialization tracks.
- Weekly schedules.
- Progress tracking.
- The generated index.
- Build scripts and templates.
- Documentation.
- Status and errata.
- Authoring and reviewer instructions.

Preserve existing chapter identifiers and file paths where reasonable.
If renumbering is genuinely necessary, perform a complete and verified
migration.

Do not leave references pointing to obsolete content.

Do not introduce concepts into an exercise or project before the
required knowledge has been taught, unless explicitly identified as
an independent research task with adequate guidance.

Preserve existing student progress and user-authored work.

Update the authoring guidelines so future chapters automatically follow
the improved standards.

============================================================
8. PRESERVE THE BOOK'S BEST QUALITIES
============================================================

Keep the existing teaching philosophy:

- Clear, direct English.
- Intuition followed by rigorous mathematics.
- Small numerical examples before general proofs.
- Working, tested code.
- Independent implementations.
- Open-ended investigations.
- Broken-code repair exercises.
- Delayed stream challenges.
- Timed coding practice.
- Oral explanations.
- Spaced repetition.
- Independent work without AI.
- Progressive difficulty.
- Real evidence of mastery.

Do not turn the book into an encyclopedia, a collection of tutorials
or a checklist of technologies.

Prefer depth, coherence and transferable understanding.

Every addition should justify the time it takes from the student.

============================================================
9. IMPLEMENT NEW MATERIAL PROPERLY
============================================================

For existing written chapters, implement the accepted changes directly
and completely.

For future chapters, update the outline, dependencies, learning
objectives, required exercises, project connections and authoring
specifications so the improvements are part of the actual plan.

For newly required foundational material or project stages, create
the necessary briefs, teaching material, hints, checkers and tests
according to the repository's conventions.

Follow the existing rule of independently completing a project stage
in a scratch environment before publishing its brief.

Do not publish scratch solutions to projects that the student is
supposed to design independently.

Do not claim that planned content has been written or verified when
it has not.

Do not attempt to rush all remaining chapters merely to claim that
the book is complete.

============================================================
10. VERIFY EVERYTHING
============================================================

After implementation, perform a full verification pass.

At minimum:

- Run all existing code tests.
- Run all reference solution tests.
- Run the relevant timed coding tests.
- Run challenge tests.
- Run project checker tests.
- Run new regression tests.
- Verify corrected mathematical derivations independently.
- Recompute affected numerical examples.
- Regenerate affected figures through their source scripts.
- Verify that figures communicate the intended result.
- Check internal links, numbering and cross-references.
- Verify prerequisite ordering.
- Verify that every project is achievable with the knowledge available
  at the point where it is introduced.
- Recalculate every schedule total.
- Check that the build and index generation still work.
- Inspect generated outputs where the environment permits.
- Review the complete diff for accidental changes.

Use the existing system Python and environment wherever possible.
Do not install unnecessary dependencies.

If a check cannot be performed, document precisely why and what
remains unverified.

Never hide a failing check or weaken a valid test to make the suite
green.

============================================================
11. INDEPENDENT FINAL REVIEW
============================================================

After implementing the changes, perform another skeptical review.

Use independent reviewer agents if available, following the project's
reviewer conventions.

Separate the reviews into:

1. Mathematical and factual correctness.
2. Code correctness and adversarial test coverage.
3. Curriculum completeness and graduation readiness.
4. Workload realism and prerequisite ordering.
5. Repository-wide consistency and editorial quality.

Have reviewers challenge the changes rather than merely confirm them.

Investigate their findings, correct verified problems and rerun the
affected checks.

Repeat until the remaining issues are either resolved or explicitly
documented with a defensible explanation.

============================================================
12. EXECUTION AND DELIVERABLES
============================================================

Work autonomously in sensible phases.

You may modify the book, code, exercises, solutions, tests, project
briefs, build tools, documentation and authoring instructions as
necessary to implement the accepted improvements.

Do not modify the two original review documents. Preserve them as
independent historical records.

Do not discard unrelated existing changes or student work.

Do not commit or push changes unless explicitly requested.

Maintain these deliverables:

1. REVIEW_DECISIONS.md
   Every review finding and recommendation, its disposition, reasoning,
   affected files and verification.

2. IMPLEMENTATION_STATUS.md
   Completed work, remaining work, verification results and any genuine
   blockers. Keep this updated as you work so that an interrupted session
   can resume without losing progress.

3. The actual revised and internally consistent repository.

If context or usage limits approach, prioritize preserving completed
work and an exact continuation point. Resume from that point when
instructed to continue.

Do not stop after writing the plan or the tracking documents.
Continue implementing the accepted changes.

At the end, give me:

- A concise summary of what changed.
- What you accepted and rejected from each review, and why.
- The revised curriculum and verified workload.
- The most important improvements to my graduation readiness.
- Test and build results.
- Any remaining limitations.
- Your honest assessment of the revised book.
- The next concrete thing I should study or build.

============================================================
FINAL STANDARD
============================================================

Be intellectually independent, technically rigorous and demanding.

Do not optimize for agreeing with the reviewers.
Do not optimize for maximizing the number of chapters.
Do not optimize for making the book look impressive.
Do not add complexity simply because a technology is popular.

Optimize for the engineer I will become after completing this book.

A student who genuinely masters this curriculum should be able to
take an unfamiliar problem, understand the mathematics, work with
real data, build a reliable solution, measure whether it works,
deploy it, maintain it and defend every important decision.

Use that standard to guide every change.
