---
name: write-part
description: Write the next part of the ML preparation book, chapter by chapter, with an independent review before the next part starts. Use when asked to continue, extend or finish the book.
---

# Write the next part

The standard is `CHAPTER_GUIDE.md`. The plan is `OUTLINE.md`. The state is `STATUS.md`: read it first, update it after every step.

1. **Plan the part.** Write one brief per chapter in `STATUS.md` or in the prompt: goals, what it builds on (section numbers), the experiments, the exercise ideas, what belongs to a neighbouring chapter. Check E and S prerequisites, workshops, project trials, milestones, gates and the separate budgets in OUTLINE.md.
2. **Write.** One `chapter-writer` per chapter, one after the other: each needs the previous chapter. Sonnet-class models are not enough for this; use the session's model.
3. **Check it yourself.** Read the chapter in full, run the tests, look at the pages. Fix what you can, and send the rest back to the same writer.
4. **Review the part.** One `chapter-reviewer` that wrote none of it. Verify each finding before you act on it. Fix every "wrong" and "confusing" finding, log errors in `ERRATA.md`, and test the fixes.
5. **Close the part.** Skip test and answers in `solutions/partN/`, catch-up table, the end-of-part checks, milestone boxes and project briefs that the part unlocks, `python tools/build.py all`, the whole test suite, ten searches in the index, then record the verification in STATUS.md. Commit and push only when explicitly requested. Never make it public.
6. Check the usage limit before each chapter. Stop between chapters, never inside one, and say what is done and what is not.
