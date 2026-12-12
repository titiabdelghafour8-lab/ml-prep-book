# ML Preparation: Top Labs

A self-contained, project-driven book for becoming a strong ML and software engineer.
Status: **outline v0.4; Part 1 (chapters 1 to 5) written.** See `OUTLINE.md` and `CHAPTER_GUIDE.md`.

| Folder | Content |
|---|---|
| `book/` | chapters in Markdown, and figures |
| `code/` | the tested code shown in the chapters |
| `exercises/` | starter files, hints and tests |
| `solutions/` | reference solutions and answers |
| `tools/` | build script and styles |
| `dist/` | generated PDF and web page (not in Git) |

```
pytest code                           # the code shown in the book
pytest exercises/ch04                 # your answers (they fail until you solve them)
pytest exercises/ch04 --solutions     # the reference solutions
python tools/build.py book/04-autograd.md
```

Needs Python 3.12 with numpy, matplotlib and pytest, plus pandoc and XeLaTeX for the build.
