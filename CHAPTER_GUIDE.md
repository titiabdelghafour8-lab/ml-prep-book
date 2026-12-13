# How a chapter is made

## Files for chapter NN
- `book/NN-name.md`, figures in `book/figures/chNN-*.{svg,pdf}` made by `code/chNN/figures_chNN.py`
- `code/chNN/` code shown in the book, with `test_*.py`. Regions shown are marked `# [snip:name]` ... `# [/snip]`
- `exercises/chNN/` starter files `exK_name.py`, `challengeNN.py`, `test_chNN.py`, `HINTS.md`, and `investigationNN.py`
- `solutions/chNN/` same file names, plus `ANSWERS.md` and `INVESTIGATION.md` (findings and a 5-point grid)
- Each part also needs a skip test, a catch-up table (see chapter 0) and answers in `solutions/partN/`
- Module names must be unique across chapters: every chapter folder is on `sys.path`
- Build: `python tools/build.py book/NN-name.md`. `{{snip path#name}}` inserts code, ` ```{.python .run} ` runs a block and prints its real output

## Section order
Opening and "After this chapter you can" / the problem / theory, small numeric example before each general proof /
code in explained pieces / mistakes table / in production / exercises / explain it out loud /
practice and further reading / stream challenge / milestone if one is unlocked

## Review checklist (from the chapter 4 review)
1. Every general result has a small worked example with real numbers first.
2. Every rule is shown failing when broken.
3. New terms are linked to where the idea first appeared.
4. No code listing over about 35 lines without explanation around it.
5. Exercises ask for something new, not for code the reader has just read.
6. Claims about behaviour ("X fails", "Y is faster") were run, not assumed.
7. Tests pass on solutions, fail on the blank files. Repair exercises: each bug alone is caught.
8. Only cite sources that were opened. Say what each one is good for.
9. TensorTonic: link each problem, after opening its page (their sitemap.xml lists them all).
10. Read every printed output against the sentence next to it: two examples in Part 1 did not show what the text said.
11. Pages checked by eye: labels, page breaks, overflow.
12. A separate reviewer redoes every derivation. Errors go to `ERRATA.md`. In Part 1 this found 8 errors that tests could not see.
13. Each test file is tried with plausible wrong answers, not only with a blank file.

## Known build limits (MiKTeX on this PC)
`fancyvrb`, `fvextra`, `tcolorbox` and `unicode-math` do not work, so `tools/` avoids them.
Code lines must stay under 89 characters.
