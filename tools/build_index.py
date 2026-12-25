"""Build index.html, the front door of the book, from the chapters that exist.

    python tools/build_index.py        (tools/build.py also runs it after each chapter)

Everything is read from the built chapters, so a new chapter appears here by itself.
"""
import html
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DIST, NOTES = ROOT / "dist", ROOT / "dist" / "notes"
# Bold words that are emphasis, not terms worth looking up
NOT_TERMS = set("""all every local not once one right row columns properties relative paired increasing
steps done when keep as evidence from the left always log you are ready if symmetric shape cosine""".split())

# Project stages and workshops that start after a chapter:
# chapter -> list of (folder, stage, short title) for projects; (folder, short title) for workshops
PROJECTS = {3: [("a", 1, "Build your own test for a language model")],
            5: [("a", 2, "Compare two models on the same questions")],
            8: [("a", 3, "Fix one mistake, measure it once, ship it")],
            10: [("d", 1, "A price table that you can trust")],
            11: [("d", 2, "Does a model beat the last value?"), ("d", 3, "Run the forecast every month")]}
STAGES = [stage for stages in PROJECTS.values() for stage in stages]
TOPICS = {"a": "evaluation evals benchmark ollama local model questions project",
          "d": "price forecast forecasting time series pipeline import backtest operations project"}
WORKSHOPS = {4: ("w1", "Terminal, Git, debugger and packaging (draft)"),
             8: ("w2", "Configuration, logs, API, Docker and CI (preview after A2)")}

# What a reader may type -> part of the title that answers it
ALIASES = {"mle": "maximum likelihood", "ab test": "is model a better", "a/b test": "is model a better",
           "hypothesis test": "tests, and how to fool", "not learning": "loss barely moves", "dot product": "length, angle",
           "not decreasing": "loss barely moves", "loss not going down": "loss barely moves",
           "cosine similarity": "length, angle", "vanishing gradient": "open investigation: where do the gradients",
           "exploding gradient": "open investigation: where do the gradients", "seed": "randomness you can repeat",
           "gradient checking": "check that it works", "overfitting": "chapter 6", "confidence interval": "how sure are you",
           "line search": "learn the curvature", "svd": "singular value decomposition", "pca": "where ml uses them",
           "batch size": "noise: stochastic", "reverse mode": "why go backwards"}


def plain(fragment: str) -> str:
    fragment = re.sub(r"<annotation.*?</annotation>|<style.*?</style>", "", fragment, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def vscode(path: Path) -> str:
    return "vscode://file/" + quote(path.as_posix().lstrip("/"), safe="/:")


def rows(fragment: str) -> list[list[str]]:
    """Cells (inner HTML) of the first table in the fragment, without its header."""
    table = re.search(r"<table.*?</table>", fragment, flags=re.S)
    body = re.search(r"<tbody>(.*?)</tbody>", table.group(), flags=re.S).group(1) if table else ""
    return [re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S) for row in body.split("</tr>") if "<td" in row]


def note(source: str, name: str, title: str, hints: bool = False) -> str:
    """Render a Markdown note with the book's style. Return its address from the index."""
    NOTES.mkdir(parents=True, exist_ok=True)
    out = NOTES / f"{name}.html"
    nav = NOTES / "nav.tmp"
    nav.write_text('<p class="top"><a href="../../index.html">Index</a></p>', encoding="utf-8")
    subprocess.run(["pandoc", str(ROOT / source), "-f", "gfm", "-t", "html", "--standalone", "--embed-resources",
                    "--metadata", f"pagetitle={title}", f"--include-before-body={nav}",
                    f"--css={ROOT / 'tools' / 'book.css'}", "-o", str(out)], check=True)
    nav.unlink()
    if hints:  # one closed box per hint, so that opening one does not show the next
        text = out.read_text(encoding="utf-8")
        text = re.sub(r'<h2 id="[^"]*">(\d+)\.(\d+)', r'<h2 id="ex\1-\2">\1.\2', text)

        def close(match: re.Match) -> str:
            items = re.findall(r"<li>(.*?)</li>", match.group(1), flags=re.S)
            return "\n".join(f"<details><summary>Hint {i}</summary><p>{item}</p></details>"
                             for i, item in enumerate(items, 1))

        out.write_text(re.sub(r"<ol[^>]*>(.*?)</ol>", close, text, flags=re.S), encoding="utf-8")
    return f"dist/notes/{name}.html"


def read_chapter(source: Path) -> dict:
    number, stem = int(source.stem[:2]), source.stem
    nn, page = f"{number:02}", (DIST / f"{stem}.html").read_text(encoding="utf-8")
    page = page[page.index("</nav>"):] if "</nav>" in page else page
    url = f"dist/{stem}.html"
    fresh = DIST / f"{stem}.new.pdf"  # exists only while the PDF is open in another program
    nn_timed = ROOT / "exercises" / f"ch{nn}" / f"timed{nn}.py"
    chapter = {"n": number, "url": url, "pdf": next((f"dist/{p.name}" for p in (fresh, DIST / f"{stem}.pdf") if p.exists()), ""),
               "title": plain(re.search(r"<h1[^>]*>(.*?)</h1>", page, flags=re.S).group(1)).split(". ", 1)[1],
               "sections": [], "terms": {}, "symptoms": [], "exercises": [], "problems": [], "timed": [],
               "timed_file": vscode(nn_timed), "bodies": []}

    parts = re.split(r'(?=<h[23] id=")', page)[1:]
    for part in parts:
        head = re.match(r'<h[23] id="([^"]+)"[^>]*>(.*?)</h[23]>', part, flags=re.S)
        title, link = plain(head.group(2)), f"{url}#{head.group(1)}"
        if "Open investigation" in title:
            chapter["investigation"] = (title.split(": ", 1)[1], link)
        if "Stream challenge" in title:
            bold = re.search(r"<strong>(.*?)</strong>", part[head.end():], flags=re.S)
            chapter["challenge"] = (plain(bold.group(1)).rstrip(".:"), link)
        if "Explain it out loud" in title:
            chapter["aloud"] = link
        if "Mistakes you will make" in title:
            chapter["symptoms"] = [(cells[0], cells[1], link) for cells in rows(part)]
        if title.endswith("Exercises"):
            chapter["exercises"] = [{"id": plain(c[0]), "html": c[1], "level": plain(c[2])} for c in rows(part)]
        if title == "On TensorTonic":
            chapter["problems"] = [(*re.search(r'href="([^"]+)"[^>]*>(.*?)</a>', c[0], flags=re.S).groups(),
                                    plain(c[1]), plain(c[2])) for c in rows(part)]
        if title == "Timed coding":
            chapter["timed"] = [(plain(c[0]), plain(c[1])) for c in rows(part)]
        chapter["sections"].append((title, link))
        chapter["bodies"].append((title, link, plain(part[head.end():])))
        for term in re.findall(r"<strong>(.*?)</strong>", part, flags=re.S):
            name = plain(term)
            skip = name[-1:] in ".:?," or len(name.split()) > 3 or set(name.lower().split()) <= NOT_TERMS
            if number and not skip and not re.search(r"[\d%=`\[]", name) and name.lower() not in chapter["terms"]:
                chapter["terms"][name.lower()] = (name, link)

    folder, solved = ROOT / "exercises" / f"ch{nn}", ROOT / "solutions" / f"ch{nn}"
    for exercise in chapter["exercises"]:
        k = exercise["id"].split(".")[1]
        found = sorted(folder.glob(f"ex{k}_*.py"))
        exercise["file"] = vscode(found[0]) if found else ""
        exercise["command"] = f"pytest exercises/ch{nn} -k ex{k}" if found else ""
    if folder.exists():
        chapter["hints"] = note(f"exercises/ch{nn}/HINTS.md", f"hints-{nn}", f"Hints {number}", hints=True)
        chapter["answers"] = note(f"solutions/ch{nn}/ANSWERS.md", f"answers-{nn}", f"Answers {number}")
        chapter["grid"] = note(f"solutions/ch{nn}/INVESTIGATION.md", f"investigation-{nn}", f"Investigation {number}")
        chapter["code"], chapter["solved"] = vscode(folder), vscode(solved)
    box = re.search(r"<strong>Milestone (M\d+): ([^<]+)</strong>", page)
    chapter["milestone"] = plain(box.group(2)) if box else ""
    return chapter


def read_outline() -> list[dict]:
    parts, text = [], (ROOT / "OUTLINE.md").read_text(encoding="utf-8")
    for block in re.split(r"^## Part ", text, flags=re.M)[1:]:
        name, body = block.split("\n", 1)
        body = re.split(r"^## ", body, flags=re.M)[0]
        chapters = [(int(n), t.split(":")[0].replace("*(sample chapter)*", "").strip())
                    for n, t in re.findall(r"^(\d+)\. (.+)$", body, flags=re.M)]
        project = re.search(r"\*\*(Project \w+: [^*.]+|Project \w+: [^*]+)\.?\*\*", body)
        parts.append({"name": name.strip(), "chapters": chapters, "project": project.group(1).rstrip(".") if project else ""})
    return parts


def step(key: str, label: str, body: str) -> str:
    return (f'<li><input type="checkbox" id="{key}" data-step aria-label="Done: {html.escape(label)}">'
            f"<div>{body}</div></li>")


def chapter_html(c: dict) -> str:
    n, nn, e = c["n"], f"{c['n']:02}", html.escape
    read = f'<a class="go" href="{c["url"]}">Read the chapter</a>'
    read += f' <a class="side" href="{c["pdf"]}">PDF</a>' if c["pdf"] else ""
    if not c["exercises"]:
        steps = step(f"c{n}-read", "read", read)
        steps += step("c0-test", "test", f'<a class="go" href="{c["url"]}#which-chapters-can-you-skip">Take the '
                      '90-minute test on paper</a> <a class="side" href="dist/notes/skip-test.html">Answers</a>')
    else:
        table = "".join(
            f'<tr><td>{x["id"]}</td><td>{x["html"]}<div class="tools">'
            + (f'<a href="{x["file"]}">Open in VS Code</a><button data-copy="{x["command"]}">Copy test command</button>'
               if x["file"] else "<span>On paper</span>")
            + f'<a href="{c["hints"]}#ex{x["id"].replace(".", "-")}">Hints</a></div></td><td>{x["level"]}</td></tr>'
            for x in c["exercises"])
        problems = "".join(f'<li><a href="{u}">{t}</a> <span>{e(l)}, after {e(a[0].lower() + a[1:])}</span></li>'
                           for u, t, l, a in c["problems"])
        timed = "".join(f"<li>{e(t)} <span>{m} minutes</span></li>" for t, m in c["timed"])
        title, link = c["investigation"]
        goal, where = c["challenge"]
        steps = (step(f"c{n}-read", "read", read)
                 + step(f"c{n}-ex", "exercises", f'<details><summary>{len(c["exercises"])} exercises</summary>'
                        f'<div class="wide"><table>{table}</table></div></details>')
                 + step(f"c{n}-inv", "investigation", f'<a class="go" href="{link}">Investigate {e(title)}</a> '
                        f'<button data-copy="python tools/investigate.py {n}">Copy command</button>')
                 + step(f"c{n}-timed", "timed coding", f'<details><summary>{len(c["timed"])} timed coding problems</summary>'
                        f'<ul class="problems">{timed}</ul><div class="tools"><a href="{c["timed_file"]}">Open in VS Code</a>'
                        f'<button data-copy="pytest exercises/ch{nn} -k timed">Copy test command</button>'
                        f'<a href="{c["hints"]}#timed-coding">Hints</a></div></details>')
                 + step(f"c{n}-tt", "TensorTonic", f'<details><summary>{len(c["problems"])} TensorTonic problems</summary>'
                        f'<ul class="problems">{problems}</ul></details>')
                 + step(f"c{n}-loud", "out loud", f'<a class="go" href="{c["aloud"]}">Answer the questions out loud</a>')
                 + step(f"c{n}-ch", "challenge", f'<a class="go" href="{where}">Stream challenge</a>, three days later: '
                        f'{e(goal[0].lower() + goal[1:])} <button data-copy="pytest exercises/ch{nn} -k challenge">'
                        "Copy test command</button>"))
        if n == 5:
            steps += step("c5-part2", "Part 2 test",
                          f'<a class="go" href="{c["url"]}#part-2-test">Part 2 test, 60 minutes</a> '
                          '<a class="side" href="dist/notes/skip-test-2.html">Answers</a>')
        if n == 11:
            steps += step("c11-part3", "Part 3 test",
                          f'<a class="go" href="{c["url"]}#part-3-test">Part 3 test, 60 minutes</a> '
                          '<a class="side" href="dist/notes/skip-test-3.html">Answers</a>')
        if n == 16:
            steps += step("c16-part4", "Part 4 test",
                          f'<a class="go" href="{c["url"]}#part-4-test">Part 4 test, 75 minutes</a> '
                          '<a class="side" href="dist/notes/skip-test-4.html">Answers</a>')
            steps += step("c16-g", "milestone", f'<b class="mile">Gate 1:</b> <a class="go" href="{c["url"]}#gate-1">'
                          "90 minutes: a network from an empty file, and a broken run</a>")
        if n in WORKSHOPS:
            folder, goal = WORKSHOPS[n]
            name = f"dist/notes/workshop-{folder}"
            steps += step(f"c{n}-w", "workshop", f'<b class="mile">Workshop {folder[1:]}:</b> '
                          f'<a class="go" href="{name}.html">{e(goal)}</a><div class="tools"><a href="{name}-hints.html">Hints</a>'
                          f'<button data-copy="python workshops/{folder}/init_workshop.py $repo">Copy init command</button>'
                          f'<button data-copy="python workshops/{folder}/check.py $repo">Copy check command</button></div>')
        for i, (folder, stage, goal) in enumerate(PROJECTS.get(n, [])):
            name = f"dist/notes/project-{folder}{stage}"
            steps += step(f"c{n}-p" + (str(i + 1) if i else ""), "project", f'<b class="mile">Project {folder.upper()}, stage {stage}:</b> '
                          f'<a class="go" href="{name}.html">{e(goal)}</a><div class="tools"><a href="{name}-hints.html">Hints</a>'
                          f'<button data-copy="python projects/{folder}/check.py {f"--stage {stage} " if stage > 1 or folder != "a" else ""}">'
                          'Copy check command</button></div>')
        if n == 11:  # the brief of the gate is for the reviewer, so there is no link
            steps += step("c11-g", "milestone", '<b class="mile">Data gate:</b> 90 minutes with a reviewer, who reads '
                          "<code>projects/d/GATE.md</code> and chooses the file. Do not open it yourself")
        if c["milestone"]:  # after the project stage, which the milestone needs (A3 before M2)
            if n == 8:
                where = c["url"] + "#milestone-m2"
            steps += step(f"c{n}-m", "milestone", f'<b class="mile">Milestone:</b> <a class="go" href="{where}">{e(c["milestone"])}</a>')
        steps += (f'<li class="after"><details><summary>Answers, for after you have tried</summary>'
                  f'<a href="{c["answers"]}">Written answers</a> <a href="{c["grid"]}">Investigation report</a> '
                  f'<a href="{c["solved"]}">Solution code in VS Code</a></details></li>')
    return (f'<details class="chapter" id="chapter-{n}"><summary><span class="num">{n}</span>'
            f'<span class="name">{e(c["title"])}</span><span class="count" data-count></span></summary>'
            f'<ul class="steps">{steps}</ul></details>')


def main() -> None:
    chapters = [read_chapter(p) for p in sorted((ROOT / "book").glob("[0-9]*.md"))
                if (DIST / f"{p.stem}.html").exists()]
    note("solutions/part1/SKIP_TEST.md", "skip-test", "Part 1 test: answers")
    note("solutions/part2/SKIP_TEST.md", "skip-test-2", "Part 2 test answers")
    note("solutions/part3/SKIP_TEST.md", "skip-test-3", "Part 3 test answers")
    note("solutions/part4/SKIP_TEST.md", "skip-test-4", "Part 4 test answers")
    note("ERRATA.md", "errata", "Errata")
    note("OUTLINE.md", "outline", "Outline")
    for folder, stage, _ in STAGES:
        label = f"Project {folder.upper()}, stage {stage}"
        brief = note(f"projects/{folder}/STAGE{stage}.md", f"project-{folder}{stage}", label)
        note(f"projects/{folder}/HINTS{stage}.md", f"project-{folder}{stage}-hints", f"{label}: hints", hints=True)
        if (ROOT / "projects" / folder / f"TRIAL{stage}.md").is_file():  # our trial, linked from the brief's end
            note(f"projects/{folder}/TRIAL{stage}.md", f"project-{folder}{stage}-trial", f"{label}: our trial")
            page = ROOT / brief
            page.write_text(page.read_text(encoding="utf-8").replace(
                f'href="TRIAL{stage}.md"', f'href="project-{folder}{stage}-trial.html"'), encoding="utf-8")
    for folder, _ in WORKSHOPS.values():
        label = f"Workshop {folder[1:]}"
        note(f"workshops/{folder}/WORKSHOP.md", f"workshop-{folder}", label)
        note(f"workshops/{folder}/HINTS.md", f"workshop-{folder}-hints", f"{label}: hints", hints=True)
    e, written = html.escape, {c["n"] for c in chapters}

    search = []  # kind, text shown, address, extra words to match, detail
    for c in chapters:
        tag = f"Chapter {c['n']}"
        skip = ("Exercises", "Explain it out loud", "Practice and further reading", "On TensorTonic", "Timed coding", "To go deeper",
                "The problem", "Mistakes you will make", "In production", "Stream challenge")
        hidden = ("Exercises", "On TensorTonic", "Timed coding", "To go deeper")
        search += [["Term", name, link, "", tag] for name, link in c["terms"].values()]
        search += [["Section", t, link, "", tag] for t, link in c["sections"] if not t.endswith(skip)]
        for folder, stage, goal in PROJECTS.get(c["n"], []):
            search.append(["Project", f"Project {folder.upper()}, stage {stage}: {goal}", f"dist/notes/project-{folder}{stage}.html",
                           TOPICS[folder],
                           f"After {tag}" + (" and Workshop 2" if c["n"] in WORKSHOPS else "")])
        if c["n"] in WORKSHOPS:
            folder, goal = WORKSHOPS[c["n"]]
            search.append(["Workshop", f"Workshop {folder[1:]}: {goal}", f"dist/notes/workshop-{folder}.html",
                           "workshop git pdb packaging terminal bisect" if folder == "w1" else
                           "workshop docker ci api logging http configuration",
                           f"After {tag}" + (" and A2" if folder == "w2" else "")])
        search += [["Symptom", plain(s), link, plain(cause), plain(cause)] for s, cause, link in c["symptoms"]]
        search += [["Exercise", f'{x["id"]} {plain(x["html"])}', f"#chapter-{c['n']}", "", tag] for x in c["exercises"]]
        search += [["Coding", t, f"#chapter-{c['n']}", "timed coding interview", f"{m} minutes, {tag}"] for t, m in c["timed"]]
        search += [["Text", t, link, body, tag] for t, link, body in c["bodies"] if not t.endswith(hidden)]
        search += [["TensorTonic", plain(t), u, "", f"{l}, {tag}"] for u, t, l, _ in c["problems"]]

    symptoms = "".join(f'<tbody><tr><th colspan="2">{e(c["title"])}</th></tr>' + "".join(
        f'<tr><td>{s}</td><td><a href="{link}">{cause}</a></td></tr>' for s, cause, link in c["symptoms"]) + "</tbody>"
        for c in chapters if c["symptoms"])

    later, ready = "", ""
    for part in read_outline():
        here = [c for c in chapters if c["n"] in dict(part["chapters"])]
        if here:
            ready += f"<h2>Part {e(part['name'])}</h2>\n" + "\n".join(map(chapter_html, here)) + "\n"
        left = [(n, t) for n, t in part["chapters"] if n not in written]
        search += [["Later", f"Chapter {n}: {t}", "#later", "", "Not written yet"] for n, t in left]
        if left:
            later += (f"<section><h3>Part {e(part['name'])}</h3><ol>"
                      + "".join(f'<li value="{n}">{e(t)}</li>' for n, t in left) + "</ol>"
                      + (f"<p><b>{e(part['project'])}</b></p>" if part["project"] else "") + "</section>")

    for entry in search:  # words that readers type and the book writes differently
        entry[3] += "".join(f" {alias}" for alias, text in ALIASES.items() if text in entry[1].lower())

    page = (ROOT / "tools" / "index_template.html").read_text(encoding="utf-8")
    data = json.dumps(search, ensure_ascii=False).replace("</", "<\\/")
    for key, value in {"CHAPTERS": ready, "SYMPTOMS": symptoms, "LATER": later,
                       "SEARCH": data, "PROGRESS": vscode(ROOT / "PROGRESS.md"), "FOLDER": vscode(ROOT),
                       "PATH": e(str(ROOT))}.items():
        page = page.replace("{{" + key + "}}", value)
    (ROOT / "index.html").write_text(page, encoding="utf-8")
    print(f"built index.html: {len(chapters)} chapters, {len(search)} searchable entries")


if __name__ == "__main__":
    main()
