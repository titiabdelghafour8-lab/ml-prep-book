# Workshop 2. Hints

Try for 15 minutes before you open a hint. Each hint is an experiment or a question: do it before you read the next one.

## 1. A green unit test

1. Trace q2 twice, first from the file and then from the scorer test. Print `repr` of both true values. Are they the same string?
2. Which side of the comparison is supposed to carry a percent sign? Pass each string to `float` and read what happens.
3. Write the true value of q2 as the loader gives it and as the unit test gives it, side by side. What rule does each side follow? Which rule should the value that crosses from loader to scorer follow, and where else would a change have to be made?

## 2. A configuration with no effect

1. Pick a reply that lies strictly between your two tolerances. Why can an exact answer not tell them apart?
2. Follow the value from the file to the argument of the scorer. Logging the tolerance you meant to use does not prove that the scorer used it. What would?
3. What does `json.loads('{"change_tol": NaN}')` return? And `isinstance(True, float)`, `isinstance(True, int)`?
4. Your test finds no record. Which logger did `caplog.set_level` watch, and which logger wrote the message?
5. Check your counts, only after your own run: with `mode="truncated"` the sample gives `n` 4, `correct` 3 and `cut_count` 1. If yours differ, which row did you count differently, and which rule in the brief decides it?
6. `git_rev` names a commit that did not produce your number. Install without `-e` into an environment inside your clone, print `evalsvc.__file__`, and run `git rev-parse --show-toplevel` in that folder. Which work tree did Git find? Which folder would the package have to be in for the commit to describe the code that ran?
7. `git_dirty` says false while you have edits. Which Git command lists changes that are not committed, and what does it print for a clean tree? Does it list a new file that you have not added yet?

## 3. A client that hangs

1. Is the process alive? Did the port line reach the pipe, or is it still in a buffer? Did the server loop start?
2. Your test waits forever on `proc.stdout.readline()` when the server never prints. Which object in `threading` can wait for something with a time limit? What should the test do when the limit passes?
3. The server waits forever inside a request. How many bytes did it try to read, and how many did the client send? What does `rfile.read(-1)` wait for?
4. With a thread, which call must already be running before `shutdown()` can return? In which thread do you call it?
5. A JSON list is valid JSON. Is it a valid pair? Check the shape and the field types before you index the body.

## 4. A score that improves after an error

1. Copy the config before calling the batch helper and compare afterwards. Now repeat with a fresh dictionary for each call. Why might that hide the failure?
2. Compare the length of the input with `n` when one result has no `raw`. Which exception did the scorer raise, and which line swallowed it? Handle the one expected case by name.

## 5. A workflow that works only on your laptop

1. Print the Python executable and the installed packages in each environment. Which of your step 1 commands made `evalsvc` importable?
2. Test the corrected steps in a new clone. Why can a rerun inside an already repaired environment not tell you what the next runner will see?

## 6. A healthy image with no response

1. Run the start command outside Docker. Does it print a port and keep running? Defining a handler starts no listener.
2. Inside the container, `127.0.0.1` is the container itself. Compare the server's bind address, the right-hand port of `-p` and the port your client uses.
3. `docker stop` takes 10 seconds. Which process is process 1 in the container, and what does it do with SIGTERM?
4. The checker says files are untracked. Which of them should another person get with the repository, and which were scratch?

## Reading the checker

1. `Check failed:` names one expectation and what your work did. Can you repeat that one case by hand, against a regular install and not your source folder? What do you see?
2. The line names a request and a status. Send the same bytes yourself with `http.client` or `curl`. Which status did you expect, and where in your handler is the decision made?
3. `Check incomplete:` came with a pip or network message. Does `pip install .` work for you in a new environment? Until it does, the checker has not judged your work yet.
