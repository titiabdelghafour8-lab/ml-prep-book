"""Build a chapter to HTML and PDF.

    python tools/build.py book/04-autograd.md
    python tools/build.py all          run the code of every chapter, about 20 minutes
    python tools/build.py ready        web pages only, from the results in `built/`, without running code

The first two also update `built/`, which belongs in Git.

Chapter files can use:
  {{snip code/ch04/value.py#value}}   insert a marked region of a tested source file
  ```{.python .run}                   run the block, then show what it printed
  ```{.sql .run}                      run one SQL statement on `db` with the chapter's `show(db, sql)`

Without XeLaTeX only the web pages are built.
"""
import contextlib
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = {"scikit-learn": "sklearn"}  # packages with another name in Python
READY = ROOT / "built"  # each chapter with the results of its code. In Git, so that readers need not run it


def use_own_pandoc() -> None:
    """If setup_book.py installed pandoc in this environment, use that one before any other."""
    if package := importlib.util.find_spec("pypandoc"):
        folder = Path(package.origin).parent / "files"
        os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"


def math_option() -> str:
    """Formulas as MathML. Older versions of pandoc know only the short option."""
    known = subprocess.run(["pandoc", "--help"], capture_output=True, text=True, encoding="utf-8").stdout
    return "--math-method=mathml" if "--math-method" in known else "--mathml"


def missing(ready: bool = False) -> str:
    """What the build needs and cannot find, as a message for the reader. Empty if all is there."""
    wanted = re.findall(r"^([\w-]+)==", (ROOT / "requirements.txt").read_text(encoding="utf-8"), flags=re.M)
    absent = [name for name in wanted if importlib.util.find_spec(MODULES.get(name, name)) is None and not ready]
    lines = []
    if absent:
        python = r".\.venv\Scripts\python" if sys.platform == "win32" else ".venv/bin/python"
        lines += [f"Missing Python packages: {', '.join(absent)}.", f"This is {sys.executable}.",
                  "Use the book's own environment, from the book's folder:"]
        lines += [] if (ROOT / ".venv").exists() else ["  python -m venv .venv"]
        lines += [f"  {python} -m pip install -r requirements.txt", f"  {python} tools/build.py all"]
    if shutil.which("pandoc") is None:
        lines += ["Missing program: pandoc. Install it from https://pandoc.org/installing.html,",
                  "then open a new terminal."]
    return "\n".join(lines)


def pandoc(arguments: list[str]) -> bool:
    """Run pandoc and show its messages, without MiKTeX's reminder to look for updates. True if it worked."""
    done = subprocess.run(["pandoc", *arguments], stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    for line in done.stderr.splitlines():
        if "you have not checked for MiKTeX updates" not in line:
            print(line, file=sys.stderr)
    return done.returncode == 0


def installer_option() -> list[str]:
    """MiKTeX must not stop to ask about missing packages. Other TeX systems do not know the option."""
    version = subprocess.run(["xelatex", "--version"], capture_output=True, text=True, errors="replace").stdout
    return ["--pdf-engine-opt=--disable-installer"] if "MiKTeX" in version else []


def snippet(match: re.Match) -> str:
    path, name = match.group(1), match.group(2)
    text = (ROOT / path).read_text(encoding="utf-8")
    found = re.findall(rf"# \[snip:{name}\]\n(.*?)\n# \[/snip\]", text, flags=re.S)
    if len(found) != 1:
        raise SystemExit(f"{path}#{name}: expected one region, found {len(found)}")
    return f"```python\n{found[0]}\n```\n\n::: source\n`{path}`\n:::"


def run_blocks(text: str, namespace: dict) -> str:
    def run(match: re.Match) -> str:
        language, code, out = match.group(1), match.group(2), io.StringIO()
        with contextlib.redirect_stdout(out):
            if language == "sql":
                namespace["show"](namespace["db"], code)
            else:
                exec(compile(code, "<chapter>", "exec"), namespace)
        shown = f"```{language}\n{code}```\n"
        return shown + (f"\n```{{.output}}\n{out.getvalue()}```\n" if out.getvalue() else "")

    return re.sub(r"```\{\.(python|sql) \.run\}\n(.*?)```\n", run, text, flags=re.S)


def navigation(src: Path) -> str:
    """Links to the index and to the neighbouring chapters, for the web page only."""
    chapters = sorted((ROOT / "book").glob("[0-9]*.md"))
    i = chapters.index(src)
    links = ['<a href="../index.html">Index</a>']
    links += [f'<a href="{c.stem}.html">{word}: Chapter {int(c.stem[:2])}</a>'
              for word, j in (("Previous", i - 1), ("Next", i + 1)) if 0 <= j < len(chapters) for c in [chapters[j]]]
    return f'<p class="top">{" ".join(links)}</p>'


def with_results(src: Path) -> str:
    """The text of a chapter with its code run and the results shown."""
    chapter = re.match(r"\d+", src.stem).group()
    sys.path[:0] = [str(p) for p in sorted((ROOT / "code").glob("ch*"), key=lambda p: p.name != f"ch{chapter}")]
    text = src.read_text(encoding="utf-8")
    text = re.sub(r"\{\{snip (\S+)#(\w+)\}\}", snippet, text)
    return run_blocks(text, {"__name__": "chapter"})


def main(source: str, ready: bool = False) -> None:
    src = ROOT / source
    if ready:
        text = (READY / src.name).read_text(encoding="utf-8")
    else:
        text = with_results(src)
        READY.mkdir(exist_ok=True)
        (READY / src.name).write_text(text, encoding="utf-8")

    for line in re.findall(r"```(?:python|sql|\{\.output\})\n(.*?)```", text, flags=re.S):
        for row in line.splitlines():
            if len(row) > 88 and not ready:
                print(f"warning: long code line ({len(row)}): {textwrap.shorten(row, 60)}")

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    merged = dist / src.name
    merged.write_text(text, encoding="utf-8")
    common = [str(merged), "-f", "markdown", "--standalone",
              f"--resource-path={ROOT / 'book'}", f"--lua-filter={ROOT / 'tools' / 'boxes.lua'}"]
    nav = dist / "nav.tmp"
    nav.write_text(navigation(src), encoding="utf-8")
    web = pandoc(common + ["-o", str(dist / f"{src.stem}.html"), f"--include-before-body={nav}", math_option(), "--toc",
                             "--toc-depth=2", "--embed-resources",
                             "--default-image-extension=svg",
                             f"--css={ROOT / 'tools' / 'book.css'}"])
    nav.unlink()
    if not web:
        raise SystemExit(f"{source}: pandoc could not build the web page, see the message above")
    if ready:
        return
    if shutil.which("xelatex") is None:
        print(f"built {src.stem}.html, without a PDF: XeLaTeX is not installed")
        return
    pdf = dist / f"{src.stem}.pdf"
    fresh = dist / f"{src.stem}.new.pdf"
    made = pandoc(common + ["-o", str(fresh), "--pdf-engine=xelatex", *installer_option(),
                             "--default-image-extension=pdf",
                             f"--include-in-header={ROOT / 'tools' / 'book.tex'}",
                             f"--template={ROOT / 'tools' / 'template.tex'}"])
    if not made:
        raise SystemExit(f"{src.stem}.html is built, but its PDF is not. See the message above. If a LaTeX package is "
                         "missing in MiKTeX, install it with: miktex packages install NAME")
    try:
        fresh.replace(pdf)
        print("built", pdf)
    except PermissionError:
        print(f"{pdf.name} is open in another program, so the new version is {fresh}")


def build(sources: list[str], ready: bool = False) -> list[str]:
    """Build each chapter in its own process, so that chapters cannot share variables. Return those that failed."""
    failed = []
    for i, source in enumerate(sources, 1):
        print(f"[{i}/{len(sources)}] {source}", flush=True)
        if subprocess.run([sys.executable, __file__, "--ready" if ready else "--one", source]).returncode:
            failed.append(source)
    return failed


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("--one", "--ready"):
        main(sys.argv[2], ready=sys.argv[1] == "--ready")
        sys.exit()
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    use_own_pandoc()
    ready = sys.argv[1] == "ready"
    if problem := missing(ready):
        sys.exit(problem)
    every = [f"book/{path.name}" for path in sorted((ROOT / "book").glob("[0-9]*.md"))]
    failures = build(every if sys.argv[1] in ("all", "ready") else [sys.argv[1]], ready)
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_index.py")], check=True)  # once, at the end
    if failures:
        sys.exit("Not complete: " + ", ".join(failures) + ". The messages are above.")
