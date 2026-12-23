# ML Preparation: Top Labs

A self-contained, project-driven book for becoming a strong ML and software engineer.
Status: **outline v0.7, eight parts. Chapters 0–11 written and independently reviewed. Part 2 includes an entry test in §5.17 and readiness checks in §8.16. Both workshops and Project A (A1–A3) are written, trialled and independently reviewed. Project D and the data gate are written, trialled and independently reviewed. Chapters 12–41 and the other projects are planned.** **Open `index.html`**: it links everything and tracks your progress. After a fresh clone, create it with
`python tools/build.py all`.
See `STATUS.md` for availability and `OUTLINE.md`, `PROGRESS.md` (your log), `ERRATA.md` and `CHAPTER_GUIDE.md`.

| Folder | Content |
|---|---|
| `book/` | chapters in Markdown, and figures |
| `code/` | the tested code shown in the chapters |
| `exercises/` | starter files, hints and tests |
| `solutions/` | reference solutions and answers |
| `projects/` | project briefs, hints and checkers. Your own project lives in its own repository |
| `workshops/` | workshop briefs, hints, starter initializers and checkers |
| `tools/` | build script and styles |
| `dist/` | generated PDF and web page (not in Git) |

```
python -m pytest tools/test_curriculum.py  # curriculum, workload and stage checks
python -m pytest workshops             # offline checks of the workshop tooling
pytest code                           # the code shown in the book
pytest exercises/ch04                 # your answers (they fail until you solve them)
pytest exercises/ch04 --solutions     # the reference solutions
python tools/replay_part2.py 8         # instructor replay after solving the investigation
python tools/investigate.py 5           # start the open investigation of chapter 5
python tools/build.py book/04-autograd.md
```

Needs Python 3.12 with numpy, scipy, matplotlib and pytest, plus pandoc and XeLaTeX for the build.
