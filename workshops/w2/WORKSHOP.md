# Workshop 2. When two passing tests give the wrong score

**Start after Chapter 8, A2 and Workshop 1.** Until A2 is available, treat this as a preview. Bring your A2 rule for unfinished answers, the A1 data contract, §8.15 and your clean-install notes from Workshop 1. This is a four-row rehearsal before A3. Keep the real held-out questions sealed.

**Allow 19 hours** over two or three weeks: 1 hour to install Docker Desktop before you start, and 18 hours for steps 1 to 6. Each step's time includes failed attempts and notes. Waiting for a peer or for access is not included. These numbers are estimates until learners record real times: log your time and the hints you opened in PROGRESS.md. Work under §0.3. Write the implementation, the tests and the first review yourself, and record any help in `AI_USE.md`.

Your colleague sees two green ticks. You see three correct answers out of four on an example that ought to be perfect. Before you touch the model, ask what the two tests actually saw.

**What you need.** Python 3.12, Git and network access for pip, as in Workshop 1. For step 6, Docker Desktop with the WSL 2 backend (Windows) or Docker Engine (Linux). Installing it needs administrator rights and usually a restart, so do it before you start. No model download or API key is needed: the model is a deterministic function.

Run `init_workshop.py`, but do not read it, `probe.py` or `mutants.py` before you finish. `mutants.py` contains a working service.

**Commands.** The blocks are for Windows PowerShell 5.1. In bash (Linux, macOS, Git Bash) these lines change:

| PowerShell | bash |
|---|---|
| `$book = (Get-Location).Path` | `book=$(pwd)` |
| `$parent = Split-Path $book` | `parent=$(dirname "$book")` |
| `$repo = Join-Path $parent "evalsvc-work"` | `repo="$parent/evalsvc-work"` (same for the other paths) |
| `$py = Join-Path $dev "Scripts/python.exe"` | `py="$dev/bin/python"` (Git Bash: `Scripts/python.exe`) |
| `& $py -m pytest` | `"$py" -m pytest` |
| `Set-Location $repo` | `cd "$repo"` |
| `New-Item -ItemType Directory examples` | `mkdir examples` |
| `[IO.File]::WriteAllText((Join-Path $repo "F"), 'TEXT')` | `printf '%s' 'TEXT' > "$repo/F"` |
| `Invoke-RestMethod "$url/health"` | `curl -s "$url/health"` |
| `Invoke-RestMethod "$url/score" -Method Post -ContentType "application/json" -InFile F` | `curl -s -H "Content-Type: application/json" --data-binary @F "$url/score"` |
| `ConvertTo-Json -Compress` at the end of an `Invoke-RestMethod` line | leave it out: `curl -s` prints the JSON as it came |
| `try { ... } catch { $_.Exception.Response.StatusCode.value__ }` | add `-o /dev/null -w "%{http_code}\n"` to the curl command |
| `Get-Content F` | `cat F` |

## 1. Follow one answer through the system (1.5 hours)

Open PowerShell in the book folder. The names `evalsvc-work` and `evalsvc-dev` must not exist yet next to the book folder.

```powershell
$book = (Get-Location).Path
$parent = Split-Path $book
$repo = Join-Path $parent "evalsvc-work"
$dev = Join-Path $parent "evalsvc-dev"
python workshops/w2/init_workshop.py $repo
python -m venv $dev
$py = Join-Path $dev "Scripts/python.exe"
Set-Location $repo
git rev-parse --short HEAD
git switch -c fix/service
& $py -m pip install -e ".[dev]"
& $py -m pytest -q
& $py -c "from evalsvc.pipeline import run_eval; run_eval('data/sample.jsonl')"
```

The hash must be `b86e8e9`: everyone starts from the same commit. Your own commits use your own Git identity, as in Workshop 1.

Both unit tests pass. The last command prints `ran 4 got 3`. All four questions arrived. Which one was scored wrong?

For the failing row, make a table: the text in the file, the Python value the loader returns, the mock reply and the parsed answer, with the type of each value. Compare them with what the unit test passes to the scorer. Where do the two sides disagree? Decide what the value that crosses from loader to scorer must look like, and write that rule in a docstring.

Before you repair, write `tests/test_integration.py`. Call `evalsvc.pipeline.run_eval` on the sample file and assert that `correct` is 4. Find the file from the test's own location, `Path(__file__).resolve().parents[1] / "data" / "sample.jsonl"`, because the checker runs your tests from another folder. See it fail, fix the cause and commit. Keep `data/sample.jsonl`, `src/evalsvc/runner.py` and the two original tests unchanged: the checker compares them with the starter. Then answer in your notes: which unit test could have caught the mistake earlier?

## 2. Make a run explain itself (3 hours)

Yesterday's result was 75% and today's is 100%. The code and the questions are the same. What else could have changed?

A configuration file names the choices that can change between runs. Here it holds one choice, `change_tol`: how far a change answer may be from the truth, in **percentage points**. Put the parsing in `src/evalsvc/config.py` and use the same loader for local runs and for the service in step 3. The rules:

- The file is UTF-8 JSON with exactly one key, for example `{"change_tol": 0.05}`. An unknown key, such as a typo, is an error, and so is a missing `change_tol`.
- The value is a finite number, 0 or more. Integers are allowed. `true` and `false` are rejected, and so are `NaN` and `Infinity`. Write a test for each of these values before you write the parser.
- No file means 0.1. A file that is given but missing, unreadable or invalid raises an exception. It must never fall back quietly to 0.1.

Keep this public interface, so that another team can call your work. Inside the package the design is yours.

```python
# evalsvc.pipeline
run_eval(questions_path, *, config_path=None, mode="good")
```

This replaces the starter's `run_eval`: the questions path has no default any more, and the `print("ran", ...)` line goes, because the summary log below replaces it and a library should not write to stdout. Accept paths as strings or `Path` objects. Pass `mode` to the supplied runner. Return a dictionary with the integers `n`, `correct` and `cut_count`; other keys are your choice. Count every row. A reply cut for length is wrong even if its text looks right. Before you run `mode="truncated"` on the sample, write the three counts you expect in your notes. After your run, compare with the check in HINTS.md, section 2.

**Write a config file without a byte-order mark.** Windows PowerShell 5.1 adds a byte-order mark (BOM) with `Out-File -Encoding utf8` and with `Set-Content -Encoding utf8`, and `>` writes UTF-16. See what that does:

```powershell
'{"change_tol": 0.05}' | Out-File bom.json -Encoding utf8
& $py -c "import json, pathlib; json.loads(pathlib.Path('bom.json').read_text('utf-8'))"
Remove-Item bom.json
New-Item -ItemType Directory examples
[IO.File]::WriteAllText((Join-Path $repo "examples/run.json"), '{"change_tol": 0.05}')
```

The first file fails with `JSONDecodeError: Unexpected UTF-8 BOM`. `WriteAllText` writes UTF-8 without a BOM. Give it a full path: .NET does not follow `Set-Location`. Write every JSON file in this workshop this way or with an editor. Reading with `encoding="utf-8-sig"` would also accept a BOM; that is your choice, and the checker never sends one.

**Logs.** A structured log lets a program read the counts without parsing an English sentence. Try a small example in a separate interpreter:

```python
import json
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("evalsvc")
log.info(json.dumps({"event": "loaded", "n": 7}))
```

The caller decides where logs go, so the library never calls `basicConfig`. Inside the library, log one INFO message on the `evalsvc` logger: JSON with `event` equal to `summary`, the three counts and the `change_tol` that was used. Every message on that logger must be JSON. Keep question texts, true answers and model replies out of the logs.

**Where a number came from.** In A3 you will compare two runs, and a number is only useful if you can rerun what produced it. Add to the summary:

| Field | Value |
|---|---|
| `data_sha256` | SHA-256 of the bytes of the questions file (`hashlib.sha256(...).hexdigest()`) |
| `config_path` | the config path as a string, or `null` without one |
| `model` | `"mock"` |
| `mode` | the mode that was passed |
| `git_rev` | the full commit hash of the project's own work tree, or `null` (rule below) |
| `git_dirty` | `true` when that work tree has changes that are not committed, untracked files included, `false` when it has none, `null` when `git_rev` is `null` |

`git rev-parse HEAD` answers for whatever work tree contains the folder it runs in. Run it in the current folder, and a run started inside the book records the book's commit. Run it in the package's folder, and an installed copy can still lie inside a work tree: a virtual environment created inside your clone, or inside the book, is one. Both give a hash that did not produce the number. So the rule is: record a commit only when the package's own folder, `Path(__file__).resolve().parent`, is `src/evalsvc` directly under the top of a Git work tree, and that top holds `pyproject.toml`. This is the case after `pip install -e` and when you import from `src`. After a regular install, wherever the environment lives, both fields are `null`: the installed copy does not know where it came from, and that `null` is honest. A hash alone also hides edits made after the last commit: that is what `git_dirty` is for.

Before you write this, predict both fields for three runs: your editable install with uncommitted work, the same after a commit, and a regular install into an environment inside your clone. Then check each one. A real model call would also need a timeout and a limited number of retries, and each question must be counted once however often it was retried. The mock cannot hang, so that waits for A3.

**Test it.** In a pytest test use `caplog.set_level(logging.INFO, logger="evalsvc")` and decode each message with `json.loads(record.getMessage())`. Compare with counts you worked out by hand. Then make a temporary one-row file whose change truth is 6.5. The mock replies 6.7%. Predict both scores at tolerances 0.05 and 0.35, then write one test that runs both in the same process. Add tests for the config rules above. Which defect would a test of the config parser alone miss? Commit the tests, `examples/run.json`, the config module and the pipeline.

## 3. Cross a real HTTP connection (5 hours)

A client sends a method, a path, headers and sometimes a body of bytes. The status code says whether the server could handle the request. It says nothing about whether the model's answer was right. A malformed request must never look like a successful evaluation.

Try this throwaway server from a temporary script outside the repository. In a second PowerShell window run `Invoke-RestMethod http://127.0.0.1:8000/clock`. Predict what another path gives, then try it. Stop the server with Ctrl+C.

```python
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Clock(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/clock":
            self.send_error(404)
            return
        body = b'{"ticks": 1}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

with ThreadingHTTPServer(("127.0.0.1", 8000), Clock) as server:
    server.serve_forever()
```

Now build a local teaching service in `src/evalsvc/server.py`. It is for trusted local clients only. It needs two entry points:

- `make_server(host, port, change_tol)` returns a server that is bound but not yet serving, with `server_address`, `serve_forever()`, `shutdown()` and `server_close()`, like `ThreadingHTTPServer`.
- The command `python -m evalsvc.server --host HOST --port PORT --config FILE`, parsed with `argparse`. Defaults: host `127.0.0.1`, port 8000, and tolerance 0.1 without `--config`. An invalid config file stops the program with an error before it serves. Port 0 asks the operating system for a free port. After binding, print the bound port alone on the first line of stdout with `flush=True`. Send request logs to stderr. Serve until stopped and close the socket on the way out.

| Request | Response |
|---|---|
| GET /health | 200 and `{"status": "ok"}` |
| POST /score with a valid pair | 200 and JSON with a boolean `correct` from the configured scorer |
| Any invalid request below | 400 |
| Unknown path | 404 |

A valid body is one JSON object with two objects, for example:

```json
{"question": {"id": "a", "type": "change", "answer": "6.5"},
 "result": {"id": "a", "raw": "Answer: 6.7%", "done_reason": "stop"}}
```

The question needs string fields `id`, `type` and `answer`, and `type` is one of the four types in the sample. The result needs string fields `id`, `raw` and `done_reason`, and the two `id`s are equal. Anything else is invalid: `"answer": 6.5` as a number, an unknown or missing `type`, a list instead of an object, broken JSON. Extra fields are your choice: ignore them or answer 400, and write which in the README. The checker sends only these fields. A valid `length` reply scores false.

Check `Content-Length` before you read the body. It must be a whole number from 1 to 65,536; a missing, empty, negative, non-numeric or larger value gives 400. Then read exactly that many bytes, decode, validate and only then score. A programming error inside the scorer is not the client's fault: let it show as an error, not as a 400.

Run the documented command and make a good and a bad request by hand. Expect `8000` on the first line, `correct` false at tolerance 0.05, and 400 for the bad body.

```powershell
& $py -m evalsvc.server --config examples/run.json
```

In the second window, opened in the book folder like the first. A new window does not know the variables of the first one, so define them again:

```powershell
$book = (Get-Location).Path
$parent = Split-Path $book
$repo = Join-Path $parent "evalsvc-work"
Set-Location $repo
[IO.File]::WriteAllText((Join-Path $repo "examples/pair.json"), @'
{"question": {"id": "a", "type": "change", "answer": "6.5"},
 "result": {"id": "a", "raw": "Answer: 6.7%", "done_reason": "stop"}}
'@)
[IO.File]::WriteAllText((Join-Path $repo "examples/bad.json"), '{"question": {}}')
$url = "http://127.0.0.1:8000"
Invoke-RestMethod "$url/health" | ConvertTo-Json -Compress
Invoke-RestMethod "$url/score" -Method Post -ContentType "application/json" `
    -InFile examples/pair.json | ConvertTo-Json -Compress
try {
    Invoke-RestMethod "$url/score" -Method Post -ContentType "application/json" `
        -InFile examples/bad.json | ConvertTo-Json -Compress
} catch { $_.Exception.Response.StatusCode.value__ }
```

`Invoke-RestMethod` turns each JSON reply into an object. Without `ConvertTo-Json`, PowerShell 5.1 shows the second object of a block under the columns of the first, so the `/score` reply appears as an empty row and you never see `correct`. `ConvertTo-Json -Compress` prints each reply as one line of JSON. In bash, `curl -s` prints the reply as it came. `Invoke-RestMethod` treats 400 as an error, so the last command prints the status from the error. Stop the server with Ctrl+C.

To send another body by hand, write it to a file with `WriteAllText` and use `-InFile`, as above. Windows PowerShell 5.1 does not send a `-Body` string as UTF-8, so a name such as "Fès" in a `compare` question arrives as other bytes and a correct server answers 400. If you prefer `-Body`, give it bytes: `-Body ([Text.Encoding]::UTF8.GetBytes($text))`.

**The live test.** Extend `tests/test_integration.py` with a test that talks to a real server over a socket. Choose one of two ways:

- Call `make_server("127.0.0.1", 0, tol)`, run `serve_forever` in a thread, and in `finally` call `shutdown()`, `server_close()` and join the thread.
- Start `[sys.executable, "-m", "evalsvc.server", ...]` with `subprocess.Popen` and `--port 0`, read the port from its first line with a deadline, and in `finally` terminate the process and wait for it.

Use `http.client` or `urllib.request` with a timeout. Check health, the example pair at tolerances 0.05 and 0.35, a cut reply, a malformed request, and then a good request again. In this file use only `run_eval`, `make_server` and the command: the checker runs this file against its own correct copy of evalsvc and against four copies with one defect each. Each defective copy must make a test fail. A test that leaves a server running is reported as a failure.

The thread way does not run the command, so it cannot see a `main()` that exits before serving. The checker starts your command itself, but run it by hand too. Commit the service, the test and `examples/`.

## 4. Review a proposed batch scorer (1.5 hours)

```powershell
Get-Content patches/add_batch.diff
git apply --check patches/add_batch.diff
git apply patches/add_batch.diff
```

The contract for `evalsvc.batch_helper.score_batch(pairs, config=None)`: `pairs` is a list of (question, result) tuples and `config` an optional dictionary with `change_tol`, default 0.1. Return at least `n` and `correct`. Never change the caller's dictionaries, neither the config nor the pairs. If a stopped reply has no `raw`, count it as one wrong answer and go on. Any other error, for example a question without `answer`, must reach the caller. At the HTTP boundary the same missing field gets a 400. Why do these two decisions make sense together?

Before you edit, write small experiments against the patch: one that would expose a defect in what happens to the caller's data, and one that would expose a defect in how errors are handled. Find two defects, and write down what each does to the reported accuracy. For each, write in `REVIEW.md` the file, the line, the counterexample, the expected and the observed result, and the repair. Add tests that fail, show each defect alone, repair and commit.

## 5. Reproduce the clean-run failure (2 hours)

Continuous integration (CI) runs a recipe on a new machine whenever a change arrives. Read `.github/workflows/ci.yml`. Which command from step 1 never runs on that machine? Before you edit the workflow, reproduce the failure in a clean clone of your branch:

```powershell
$clone = Join-Path $parent "evalsvc-ci-red"
git clone --local --branch fix/service $repo $clone
Set-Location $clone
python -m venv .venv
& ./.venv/Scripts/python.exe -m pip install pytest
& ./.venv/Scripts/python.exe -m pytest
Set-Location $repo
```

In `CI_FAILURE.md`, write the module that could not be imported, which test files failed because of it, and the missing command. The workflow steps are given because YAML syntax is not the skill here; finding why a clean machine fails is. Keep the checkout and Python setup steps. Use separate single-line `- run:` steps: first `python -m pip install ".[dev]"`, then `python -m pytest`. A failing command must fail the job, so do not add `|| true` or `continue-on-error`, and keep the `push` and `pull_request` triggers. Commit, then repeat in a **different** fresh clone with the corrected steps. Record the interpreter version and the results.

For hosted evidence, use an authorized private repository with Actions enabled. Run the broken and the repaired revision in order, save both job links and explain the difference. Never upload credentials, private data or the book. If access is blocked, record the local result and leave hosted CI open.

## 6. Ship, hand over and retry (5 hours)

An image contains the installed program. A container runs the image's start command. If that command exits, the image still builds, but clients have nothing to reach.

The recipe is given because Dockerfile syntax is not the skill here; the start command, the bind address and the signal are. Write a single-stage `Dockerfile`: `FROM python:3.12-slim`, `WORKDIR /app`, COPY `pyproject.toml`, `README.md` and `src` (the install needs all three; the service needs no data), RUN `python -m pip install --no-cache-dir .`, and a CMD that runs the module with `--host 0.0.0.0`, so that the forwarded port reaches it.

Write the CMD in exec form, `CMD ["python", "-m", "evalsvc.server", ...]`. In shell form `/bin/sh` starts first and does not pass signals on. In exec form Python itself is process 1 in the container. Linux ignores a signal sent to process 1 unless the program has a handler for it, and Python has none for SIGTERM. So `docker stop` waits 10 seconds and then kills the container. Add one in `main()` with `signal.signal(signal.SIGTERM, ...)` that ends `serve_forever` the way Ctrl+C does. (`docker run --init` is the other fix.)

```powershell
docker build -t evalsvc .
docker run --rm --name evalsvc-test -p 127.0.0.1:8000:8000 evalsvc
```

Keep the published port on loopback: this is for local use. From the second window repeat the three requests of step 3. Expect a healthy service, `correct` false at the default tolerance and 400 for the bad body. Then predict how long `docker stop evalsvc-test` takes with and without your handler, and measure it. If the container exits early, read its output, run the module outside Docker and compare the bind address with both sides of the port mapping. If Docker is unavailable, keep this step open.

Write the README: install, tests, launch, the probes with their expected responses, your rule for extra fields, and how to stop the service. Ask a peer to follow it from a clean clone. Record their feedback and your response in `REVIEW.md`. Then merge and check. `git status` must print nothing: commit everything you want checked and delete scratch files. The checker refuses uncommitted or untracked files.

```powershell
git status
git switch main
git merge --no-ff fix/service -m "Merge reviewed scoring service"
Set-Location $book
python workshops/w2/check.py $repo
```

Run the checker only on your own work. It needs network access for pip. It takes the committed `main` and in a temporary environment it

1. checks that `data/sample.jsonl`, `runner.py` and the two original tests are unchanged and that `main` contains a merge commit;
2. reads the workflow and the Dockerfile for the rules of steps 5 and 6. Docker and CI files are inspected, not executed;
3. installs with `pip install .` and probes the installed package: the batch contract, `run_eval` with config files and without, the summary log, the `git_rev` rule (an installed copy run from inside another repository, a copy inside another repository, a clean work tree and one with an edit), then your command at two tolerances, without `--config`, with an invalid config and on the default port 8000 if it is free;
4. installs `.[dev]` and runs your tests;
5. runs `tests/test_integration.py` against a correct copy of evalsvc and four copies with one defect each, and names any defect your test misses.

`Check failed:` is followed by one line that says what the checker expected and what your work did: start there. `Check incomplete:` means a command could not finish, usually network access for pip, Git or a time limit. Fix that and run again: it is not a verdict on your work.

Add `--docker` at the end to also build your image, run it, ask `/health` and send a malformed request; the checker removes its container and its image tag afterwards. Without Docker running, that part is skipped and stays open.

A green check cannot judge your review, `CI_FAILURE.md`, the peer's handoff, a hosted CI run or your explanation. Those are checked by people.

**Before marking done**, show the peer your failing and passing tests, a captured summary, the CI runs, the container responses and the review. Ask them to change one tolerance and restore one defect without telling you which. Explain the first signal you trust and why. Record the evidence in PROGRESS.md.

**One week later**, without AI or notes, write a loader-to-score test from an empty file using a new truth and a truncated reply. Explain why 200 can mean a wrong answer, how dropping failures distorts accuracy and why local imports can fool CI. If you miss one, return to that section and try a fresh case three days later. Leave pending work visible. Go on to A3 only after A2 and this workshop are complete. There you choose the change on development data and evaluate once on untouched questions.
