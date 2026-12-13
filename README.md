# ML Preparation: Top Labs

A self-contained, project-driven book for becoming a strong ML and software engineer.
Status: **outline v0.6; chapters 0 to 7 of 37 written; Part 1 (0 to 5) reviewed independently.** **Open `index.html`**: it links everything and tracks your progress. After a fresh clone, create it with
`python tools/build.py all`.
See also `OUTLINE.md`, `PROGRESS.md` (your log), `ERRATA.md` and `CHAPTER_GUIDE.md`.

| Folder | Content |
|---|---|
| `book/` | chapters in Markdown, and figures |
| `code/` | the tested code shown in the chapters |
| `exercises/` | starter files, hints and tests |
| `solutions/` | reference solutions and answers |
| `projects/` | project briefs, hints and checkers. Your own project lives in its own repository |
| `tools/` | build script and styles |
| `dist/` | generated PDF and web page (not in Git) |

```
pytest code                           # the code shown in the book
pytest exercises/ch04                 # your answers (they fail until you solve them)
pytest exercises/ch04 --solutions     # the reference solutions
python tools/investigate.py 5           # start the open investigation of chapter 5
python tools/build.py book/04-autograd.md
```

Needs Python 3.12 with numpy, scipy, matplotlib and pytest, plus pandoc and XeLaTeX for the build.
