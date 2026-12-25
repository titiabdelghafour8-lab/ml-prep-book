# ML Preparation: Top Labs

A self-contained, project-driven book for becoming a strong ML and software engineer.
Status: **outline v0.7, eight parts. Chapters 0–11 written and independently reviewed. Part 4 (Chapters 12 to 16) written, reviewed twice and corrected. Part 2 includes an entry test in §5.17 and readiness checks in §8.16. Both workshops and Project A (A1–A3) are written, trialled and independently reviewed. Project D and the data gate are written, trialled and independently reviewed. Chapters 17–41 and the other projects are planned.**

See `STATUS.md` for availability and `OUTLINE.md`, `PROGRESS.md` (your log), `ERRATA.md` and `CHAPTER_GUIDE.md`.

## Start here

**[SETUP.md](SETUP.md) shows every step for Windows, macOS and Linux.** In short: install [uv](https://docs.astral.sh/uv/), get this folder, open a terminal in it, and run:

```
uv run setup_book.py
```

This installs Python 3.12 and the packages inside the folder, builds the book, and opens `index.html`. That page links everything and tracks your progress. Start with Chapter 0: it explains how to study and which chapters you can skip.

- **After an update of the book**, run the same command again.
- **`Missing Python packages`** means that you used another Python than the one in `.venv`.
- **PDFs** need XeLaTeX, from [MiKTeX](https://miktex.org/download) or TeX Live, and `python tools/build.py all`, which runs the code of every chapter (about 20 minutes). If a LaTeX file is not found (`File ... .sty not found`), install that package, in MiKTeX with `miktex packages install NAME`.

## What is inside

| Folder | Content |
|---|---|
| `book/` | chapters in Markdown, and figures |
| `code/` | the tested code shown in the chapters |
| `exercises/` | starter files, hints and tests |
| `solutions/` | reference solutions and answers |
| `projects/` | project briefs, hints and checkers. Your own project lives in its own repository |
| `workshops/` | workshop briefs, hints, starter initializers and checkers |
| `built/` | the chapters with the results of their code, written by the build |
| `tools/` | build script and styles |
| `dist/` | generated PDF and web page (not in Git) |

Turn the environment on first (Windows: `.\.venv\Scripts\Activate.ps1`, macOS and Linux: `source .venv/bin/activate`), then:

```
python -m pytest tools                # checks of the study plan and the build
python -m pytest workshops             # offline checks of the workshop tooling
pytest code                           # the code shown in the book
pytest exercises/ch04                 # your answers (they fail until you solve them)
pytest exercises/ch04 --solutions     # the reference solutions
python tools/replay_part2.py 8         # instructor replay after solving the investigation
python tools/investigate.py 5           # start the open investigation of chapter 5
python tools/build.py book/04-autograd.md
```
