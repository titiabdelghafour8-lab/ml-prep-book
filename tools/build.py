"""Build a chapter to HTML and PDF.

    python tools/build.py book/04-autograd.md
    python tools/build.py all

Chapter files can use:
  {{snip code/ch04/value.py#value}}   insert a marked region of a tested source file
  ```{.python .run}                   run the block, then show what it printed
  ```{.sql .run}                      run one SQL statement on `db` with the chapter's `show(db, sql)`
"""
import contextlib
import io
import re
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


def main(source: str) -> None:
    src = ROOT / source
    chapter = re.match(r"\d+", src.stem).group()
    sys.path[:0] = [str(p) for p in sorted((ROOT / "code").glob("ch*"), key=lambda p: p.name != f"ch{chapter}")]
    text = src.read_text(encoding="utf-8")
    text = re.sub(r"\{\{snip (\S+)#(\w+)\}\}", snippet, text)
    text = run_blocks(text, {"__name__": "chapter"})

    for line in re.findall(r"```(?:python|sql|\{\.output\})\n(.*?)```", text, flags=re.S):
        for row in line.splitlines():
            if len(row) > 88:
                print(f"warning: long code line ({len(row)}): {textwrap.shorten(row, 60)}")

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    merged = dist / src.name
    merged.write_text(text, encoding="utf-8")
    common = ["pandoc", str(merged), "-f", "markdown", "--standalone",
              f"--resource-path={ROOT / 'book'}", f"--lua-filter={ROOT / 'tools' / 'boxes.lua'}"]
    nav = dist / "nav.tmp"
    nav.write_text(navigation(src), encoding="utf-8")
    subprocess.run(common + ["-o", str(dist / f"{src.stem}.html"), f"--include-before-body={nav}", "--math-method=mathml", "--toc",
                             "--toc-depth=2", "--embed-resources",
                             "--default-image-extension=svg",
                             f"--css={ROOT / 'tools' / 'book.css'}"], check=True)
    nav.unlink()
    pdf = dist / f"{src.stem}.pdf"
    fresh = dist / f"{src.stem}.new.pdf"
    subprocess.run(common + ["-o", str(fresh), "--pdf-engine=xelatex",
                             "--pdf-engine-opt=--disable-installer",
                             "--default-image-extension=pdf",
                             f"--include-in-header={ROOT / 'tools' / 'book.tex'}",
                             f"--template={ROOT / 'tools' / 'template.tex'}"], check=True)
    try:
        fresh.replace(pdf)
        print("built", pdf)
    except PermissionError:
        print(f"{pdf.name} is open in another program, so the new version is {fresh}")


if __name__ == "__main__":
    if sys.argv[1] == "all":  # one process each, so that chapters cannot share variables
        for path in sorted((ROOT / "book").glob("[0-9]*.md")):
            subprocess.run([sys.executable, __file__, f"book/{path.name}"], check=True)
    else:
        main(sys.argv[1])
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_index.py")], check=True)
