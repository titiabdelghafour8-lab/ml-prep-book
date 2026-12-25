# Set up the book

Three steps, the same on Windows, macOS and Linux. You need about 3 GB of free space and an internet connection. You do not need to install Python: step 3 does it.

| Your computer | What works |
|---|---|
| Windows 10 or 11 (Intel or AMD) | everything |
| Mac with an Apple chip (M1 or later), macOS 14 or later | everything |
| Linux (Ubuntu, Fedora, Debian and others) | everything |
| Mac with an Intel chip | all pages, and the exercises of Chapters 1 to 12. PyTorch, which Chapters 13 to 16 use, no longer supports these Macs |
| Windows on ARM (Snapdragon) | not supported: one of the packages does not exist for it |

A graphics card is not necessary.

## 1. Install uv

[uv](https://docs.astral.sh/uv/) is a small program that installs Python and packages. Open a terminal and paste one line.

**Windows** (open *PowerShell* from the Start menu):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS** (open *Terminal*) **and Linux:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then **close the terminal and open a new one**. Otherwise it does not find `uv`.

## 2. Get the book

The book is private. Accept the invitation that GitHub sent you by e-mail, and stay signed in.

**With GitHub Desktop (Windows and macOS).** This is the best way, because you can get new chapters later. Install [GitHub Desktop](https://desktop.github.com), sign in, then choose *File > Clone repository > ml-prep-book*.

**With a terminal (Linux, or if you prefer it).** Install [Git](https://git-scm.com/downloads) and [GitHub CLI](https://cli.github.com), then:

```bash
gh auth login
gh repo clone titiabdelghafour8-lab/ml-prep-book
```

**Without Git.** On the page of the repository, click *Code > Download ZIP* and unpack it. This is enough to start.

The workshops use Git in the terminal, so install [Git](https://git-scm.com/downloads) before the first one, after Chapter 4.

## 3. Run the setup

Open a terminal **in the folder of the book**, the one that contains `setup_book.py`. In GitHub Desktop: *Repository > Open in Terminal* (or *Command Prompt*, or *PowerShell*). Then:

```
uv run setup_book.py
```

It installs Python 3.12, the packages and pandoc inside this folder, and builds the pages. When it is done, the book opens in your browser. Next time, open `index.html` in the same folder.

**Start with Chapter 0.** It explains how to study and what you may skip.

## Do the exercises

Any editor works. The links "Open in VS Code" need [VS Code](https://code.visualstudio.com). In every new terminal, turn the environment on first:

| System | Command |
|---|---|
| Windows (PowerShell) | `.\.venv\Scripts\Activate.ps1` |
| macOS and Linux | `source .venv/bin/activate` |

Then write your answer in `exercises/ch01` and test it:

```
python -m pytest exercises/ch01
```

The tests fail until you solve the exercises. That is normal.

Keep your answers on a branch of your own, on your computer. Please do not push to the shared repository. In GitHub Desktop: *Branch > New branch*, with the name `my-answers`. In a terminal:

```
git switch -c my-answers
```

## Get new chapters

In GitHub Desktop: commit your answers, click *Fetch origin*, then *Branch > Update from master*. In a terminal:

```
git add -A
git commit -m "My answers"
git fetch origin
git merge origin/master
```

Then run `uv run setup_book.py` again, to build the new pages.

With a ZIP, unpack the new one in a new folder and copy your answers into it.

## If something goes wrong

| You see | Do this |
|---|---|
| `uv` is not recognized, or command not found | Close the terminal and open a new one |
| `setup_book.py` is not found | The terminal is in another folder. Go to the folder of the book with `cd` |
| *This step failed* | Read the lines above it, often a lost connection. Run the same command again: it continues |
| PowerShell refuses to run `Activate.ps1` | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then try again |
| GitHub shows page 404 | You are not signed in, or you have not accepted the invitation |

**You want PDFs?** Install XeLaTeX, from [MiKTeX](https://miktex.org/download) or TeX Live. Then turn the environment on and run `python tools/build.py all`. It runs the code of every chapter, so it takes about 20 minutes.

**You have an NVIDIA graphics card?** `uv run setup_book.py --gpu` installs the version of PyTorch for it, a download of several GB. No exercise needs it.
