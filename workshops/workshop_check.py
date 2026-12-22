"""Shared release check for the two student repositories. Run only trusted work."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile

WINDOWS = os.name == "nt"
PROBE_FAILED = 3  # exit code of a probe that found a fault in the learner's work
PROBE_MARK = "PROBE FAILED: "


class CheckFailed(ValueError):
    """The learner's work does not meet the brief. Not a problem of the environment."""


class CommandFailed(ValueError):
    """A command exited with a code other than 0. The message is its output."""

    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


class ProcessTree:
    """A process started by the checker, together with everything it starts.

    On Windows the process is created suspended, put in a new Job Object and
    then resumed, so even a grandchild started in its first millisecond
    belongs to the job. Elsewhere it leads a new process group. Only these
    processes are ever stopped: never anything found by name or by port.
    """

    def __init__(self, args, cwd=None, env=None, stdout=None, stderr=None):
        self.job = None
        if WINDOWS:
            self.proc = subprocess.Popen([str(a) for a in args], cwd=cwd, env=env,
                                         stdin=subprocess.DEVNULL, stdout=stdout,
                                         stderr=stderr, creationflags=_SUSPENDED)
            try:
                self.job = _Job()
                self.job.adopt(self.proc.pid)
            finally:
                _resume(self.proc.pid)
        else:
            self.proc = subprocess.Popen([str(a) for a in args], cwd=cwd, env=env,
                                         stdin=subprocess.DEVNULL, stdout=stdout,
                                         stderr=stderr, start_new_session=True)

    @property
    def pid(self):
        return self.proc.pid

    def poll(self):
        return self.proc.poll()

    def wait(self, timeout=None):
        return self.proc.wait(timeout)

    def leftover(self):
        """Number of descendants still running after the first process ended."""
        if self.job is not None:
            return self.job.active()
        try:
            os.killpg(self.proc.pid, 0)
        except (ProcessLookupError, PermissionError):
            return 0
        return 1  # at least one; a process group does not report a count

    def kill(self):
        """Stop the process and every descendant that is still in the tree."""
        if self.job is not None:
            self.job.terminate()
        else:
            try:
                os.killpg(self.proc.pid, 9)
            except (ProcessLookupError, PermissionError):
                pass
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(10)
        if self.job is not None:
            deadline = time.monotonic() + 10
            while self.job.active() and time.monotonic() < deadline:
                time.sleep(.05)

    def close(self):
        if self.job is not None:
            self.job.close()  # kill-on-close stops anything still inside
            self.job = None


if WINDOWS:
    import ctypes
    from ctypes import wintypes

    _SUSPENDED = 0x00000004
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.OpenProcess.restype = wintypes.HANDLE
    _ntdll = ctypes.WinDLL("ntdll")

    class _Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _Extended(ctypes.Structure):
        _fields_ = [("Basic", _Basic), ("Io", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    class _Accounting(ctypes.Structure):
        _fields_ = [("Times", ctypes.c_int64 * 4),
                    ("TotalPageFaultCount", wintypes.DWORD),
                    ("TotalProcesses", wintypes.DWORD),
                    ("ActiveProcesses", wintypes.DWORD),
                    ("TotalTerminatedProcesses", wintypes.DWORD)]

    def _check(ok):
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())
        return ok

    def _open(pid):
        # PROCESS_TERMINATE | PROCESS_SET_QUOTA | PROCESS_SUSPEND_RESUME
        return _check(_k32.OpenProcess(0x0001 | 0x0100 | 0x0800, False, pid))

    def _resume(pid):
        handle = _open(pid)
        try:
            _ntdll.NtResumeProcess(wintypes.HANDLE(handle))
        finally:
            _k32.CloseHandle(wintypes.HANDLE(handle))

    class _Job:
        def __init__(self):
            self.handle = _check(_k32.CreateJobObjectW(None, None))
            info = _Extended()
            info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            _check(_k32.SetInformationJobObject(wintypes.HANDLE(self.handle), 9,
                                                ctypes.byref(info), ctypes.sizeof(info)))

        def adopt(self, pid):
            handle = _open(pid)
            try:
                _check(_k32.AssignProcessToJobObject(wintypes.HANDLE(self.handle),
                                                     wintypes.HANDLE(handle)))
            finally:
                _k32.CloseHandle(wintypes.HANDLE(handle))

        def active(self):
            info = _Accounting()
            _check(_k32.QueryInformationJobObject(wintypes.HANDLE(self.handle), 1,
                                                  ctypes.byref(info),
                                                  ctypes.sizeof(info), None))
            return info.ActiveProcesses

        def terminate(self):
            _k32.TerminateJobObject(wintypes.HANDLE(self.handle), 1)

        def close(self):
            _k32.CloseHandle(wintypes.HANDLE(self.handle))


def clean_env(env=None):
    """The environment for a command: no inherited Python paths."""
    full = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTEST_ADDOPTS",
                "PIP_TARGET", "PIP_USER", "PIP_PREFIX"):
        full.pop(key, None)
    full.update(PYTHONUTF8="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    full.update({k: str(v) for k, v in (env or {}).items()})
    return full


def run_code(cwd, *args, timeout=90, env=None):
    """Run a command without inherited Python paths; return (exit code, output).

    Output goes to files, not pipes, so a grandchild that keeps a pipe open
    cannot hold the checker past the timeout. On timeout the whole process
    tree is stopped. Processes still running after the command ends are
    stopped and reported.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        out_path, err_path = Path(tmp) / "out", Path(tmp) / "err"
        with out_path.open("wb") as out, err_path.open("wb") as err:
            tree = ProcessTree(args, cwd=cwd, env=clean_env(env), stdout=out, stderr=err)
            try:
                try:
                    code = tree.wait(timeout)
                except subprocess.TimeoutExpired:
                    tree.kill()
                    raise subprocess.TimeoutExpired(
                        [str(a) for a in args], timeout,
                        output=out_path.read_bytes()[-2500:]) from None
                left = tree.leftover()
                if left:
                    tree.kill()
            finally:
                tree.close()
        text = (out_path.read_bytes() + err_path.read_bytes()).decode("utf-8", "replace")
    if left:
        raise CheckFailed(f"{text[-1500:]}\nYour code left {left} process(es) running "
                         "after it finished, for example a server that was never "
                         "stopped. The checker stopped them. Stop every process you "
                         "start in a finally block and wait for it.")
    return code, text.strip()


def run(cwd, *args, timeout=90, env=None):
    code, output = run_code(cwd, *args, timeout=timeout, env=env)
    if code:
        raise CommandFailed(output[-2500:] or str(args), code)
    return output


def require(condition, message):
    if not condition:
        raise CheckFailed(message)


def probe_verdict(output):
    """The one line a probe printed about the fault it found."""
    lines = [line for line in output.splitlines() if line.startswith(PROBE_MARK)]
    return lines[-1][len(PROBE_MARK):] if lines else output[-1500:]


def snapshot(repo, work, name, untracked_ok=False):
    """Export committed HEAD. With untracked_ok, untracked files only warn."""
    def git(*args):
        return run(repo, "git", *args)

    require((repo / ".git").exists(), "Give the root of your workshop repository")
    status = git("status", "--porcelain").splitlines()
    loose = [line[3:] for line in status if line.startswith("??")]
    changed = [line[3:] for line in status if not line.startswith("??")]
    if untracked_ok:
        if loose:
            print("Warning: not committed, so not checked:", ", ".join(loose))
        loose = []
    require(not changed + loose, "Commit your changes first: " + ", ".join(changed + loose))
    require(git("branch", "--show-current") == "main", "Return to main after merging")
    if name == "labdiff":
        git("merge-base", "--is-ancestor", "v0.1", "HEAD")
        require(git("log", "--merges", "--oneline", "v0.1..HEAD"),
                "Keep the reviewed branch with a --no-ff merge")
    archive = work / "head.zip"
    git("archive", "--format=zip", "-o", archive, "HEAD")
    with zipfile.ZipFile(archive) as z:
        z.extractall(work / "source")
    return work / "source"


def check(source, work, name, files, probe, after=None):
    for path in ("README.md", "REVIEW.md", "pyproject.toml", *files):
        require((source / path).is_file(), f"{path} is not committed")
        require((source / path).read_text(encoding="utf-8").strip(), f"Empty {path}")
    meta = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))
    require(meta["project"]["name"] == name, f"Expected project {name}")
    require((source / "src" / name).is_dir() and not (source / name).exists(),
            f"Keep {name} under src/")
    run(work, sys.executable, "-I", "-m", "venv", "clean")
    py = work / "clean" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    # A user installs without extras: everything the package imports at run
    # time must come from [project] dependencies.
    run(source, py, "-I", "-m", "pip", "install", ".", timeout=240)
    try:
        run(work, py, "-I", "-c",
            f"from pathlib import Path; import {name}, sys; "
            f"assert Path({name}.__file__).resolve().is_relative_to("
            f"Path(sys.prefix).resolve())")
    except ValueError as e:
        raise CheckFailed(f"{e}\nAfter 'pip install .' with no extras, {name} did not "
                         "import from the environment. Does [project] dependencies "
                         "list everything the package imports?") from None
    # Neither the probe nor the tests run from the source tree.
    try:
        print(run(work, py, "-I", probe, source, timeout=180))
    except CommandFailed as e:
        if e.code == PROBE_FAILED:
            raise CheckFailed(probe_verdict(str(e))) from None
        raise
    run(source, py, "-I", "-m", "pip", "install", ".[dev]", timeout=240)
    try:
        print(run(work, py, "-I", "-m", "pytest", "-q", source / "tests", timeout=180))
    except CommandFailed as e:
        if e.code in (1, 2, 5):  # failed, could not be collected, or none found
            raise CheckFailed(f"{e}\nYour tests do not pass in a clean environment "
                              "with a regular install.") from None
        raise
    if after is not None:
        after(source, work, py)


def main(name, files, probe, extra, after=None, untracked_ok=False):
    if len(sys.argv) != 2:
        sys.exit("Give the path to your own trusted workshop repository")
    repo = Path(sys.argv[1]).resolve()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            work = Path(tmp)
            source = snapshot(repo, work, name, untracked_ok)
            extra(repo, source)
            print("Building the committed package in a temporary environment...")
            check(source, work, name, files, probe, after)
    except CheckFailed as e:
        sys.exit(f"Check failed: {e}")
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as e:
        sys.exit(f"Check incomplete: {e}\nA command could not finish. This is usually "
                 "the environment (network access for pip, Git) or a time limit, not "
                 "a verdict on your work. Fix it and run the checker again.")
    print("Automated checks passed. Finish the manual evidence and recall in the brief.")
