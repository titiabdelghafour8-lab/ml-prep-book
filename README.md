# ML Preparation: Top Labs

A self-contained, project-driven book for becoming a strong ML and software engineer.
Status: **outline v0.7, eight parts. Chapters 0–11 written and independently reviewed. Part 4 (Chapters 12 to 16) written, reviewed twice and corrected. Part 2 includes an entry test in §5.17 and readiness checks in §8.16. Both workshops and Project A (A1–A3) are written, trialled and independently reviewed. Project D and the data gate are written, trialled and independently reviewed. Chapters 17–41 and the other projects are planned.**

See `STATUS.md` for availability and `OUTLINE.md`, `PROGRESS.md` (your log), `ERRATA.md` and `CHAPTER_GUIDE.md`.

## Start here

You need [Git](https://git-scm.com), [Python 3.12](https://www.python.org/downloads/) and [pandoc](https://pandoc.org/installing.html). For the PDFs you also need XeLaTeX, from [MiKTeX](https://miktex.org/download) or TeX Live. Without it you still get every web page. In Windows PowerShell:

```powershell
git clone https://github.com/titiabdelghafour8-lab/ml-prep-book.git
cd ml-prep-book
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python tools\build.py all
start index.html
```

On Linux or macOS, write `.venv/bin/python` for `.\.venv\Scripts\python` and open `index.html` yourself. The repository is private, so Git asks you to sign in. The build takes a few minutes, because it runs the code of every chapter.

`index.html` links everything and tracks your progress. Start with Chapter 0: it explains how to study and which chapters you can skip.

- **After `git pull`**, run the `pip install` and the build lines again.
- **`Missing Python packages`** means that you used another Python than the one in `.venv`.
- **A LaTeX file is not found** (`File ... .sty not found`): install that package, in MiKTeX with `miktex packages install NAME`.

## What is inside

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

Turn the environment on first (`.\.venv\Scripts\Activate.ps1`), then:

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
