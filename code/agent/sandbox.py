"""Run model-written Python in an isolated process, and turn the result into the text the model reads.

The text (the observation, inserted inside ```output ... ```) follows the executor of Qwen2.5-Math's evaluation code
(github.com/QwenLM/Qwen2.5-Math, evaluation/python_executor.py and math_eval.py; MIT licence, Copyright (c) 2024
Zhibin Gou; derived from ToRA's), the format our Qwen2.5-Math-based model learned from:
- the program's stdout, stripped, when it ran cleanly and printed something;
- "Done" when it ran cleanly and printed nothing;
- the last line of the traceback when it raised (its stdout is dropped, as in Qwen's executor);
- "Timeout Error" when it ran out of time;
- any of these longer than 400 characters: the first 200, "...", and the last 200.
Two deliberate differences, both bugs in that executor: when the last line has no print(, Qwen's executor runs the
other lines without capturing their output and then evaluates the last line, so earlier prints are lost and a final
assignment comes back as a SyntaxError; and its namespace has no __name__ of "__main__". Here the whole program runs
with its output captured, a final bare expression is evaluated afterwards, and `if __name__ == "__main__":` blocks run
(agent/sandbox_runner.py).

Protection against cheating and harm, in layers:
- bubblewrap ("bwrap", the default): every namespace unshared, so no network at all (not the internet, not the model
  server on this machine) and no view of other processes; read-only /usr and Python environment (mounted at /env, so
  no path of the host's home folder appears); a fresh scratch folder at /work, the only writable place besides an
  empty /tmp (the sandbox's own root is read-only too); a clean environment. Gold answers, our outputs and our code
  are simply not there.
- seccomp, installed by the runner before the program starts, in both isolation modes: no sockets, no new processes,
  no exec, no ptrace, no signals to other processes, no io_uring (sandbox_runner.py lists it all).
- "process" isolation, for machines where bubblewrap cannot start (a container): no namespaces, so the run must
  start as root and the program runs as an unprivileged user (run_as), and self_test() refuses to call it secure
  unless that user cannot read any protected path (the test set with its answers, the outputs, the code).
- limits: wall clock (the runner's alarm at `timeout`, then a hard kill `hard_margin` seconds later), CPU time,
  address space, file size and no core files, set with prlimit (util-linux) rather than preexec_fn, which is unsafe
  in a threaded parent.
- grading never sees the sandbox: the harness grades the model's own text only, against an answer that never enters
  the sandbox, and the grader parses answers without eval (rl/boxed_grader.py).
"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

RUNNER = Path(__file__).with_name("sandbox_runner.py")
MAX_CHARS = 400
DEFAULT_PRELOAD = ("sympy", "numpy")
SINGLE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


class SandboxError(RuntimeError):
    """The sandbox itself failed (bubblewrap or the interpreter could not start): an infrastructure fault, not the
    program's behaviour."""


def truncate(s: str, max_chars: int = MAX_CHARS) -> str:
    """Qwen's cut: the first and last max_chars // 2 characters around "..."."""
    half = max_chars // 2
    return s[:half] + "..." + s[-half:] if len(s) > max_chars else s


def observation(status: str, stdout: str, report: str, max_chars: int = MAX_CHARS) -> str:
    """The text the model reads: the stripped stdout of a clean run, otherwise the stripped report."""
    out = truncate(stdout.strip(), max_chars) if status == "ok" else ""
    return out if out else truncate(report.strip(), max_chars)


@dataclass
class Execution:
    observation: str
    status: str               # ok | error | timeout | crash
    error_type: str | None    # e.g. "NameError" for an error, the signal name for a crash
    stdout_chars: int
    seconds: float            # wall clock, process start to finish
    cpu_seconds: float | None
    seccomp: str              # "on", or why not

    def to_dict(self) -> dict:
        return asdict(self)


def _python_layout(python: str) -> tuple[Path | None, str]:
    """(folder to mount at /env, interpreter path inside the sandbox). A virtual environment (pyvenv.cfg above bin/)
    is mounted at /env; an interpreter under /usr is used where it is."""
    p = Path(python)
    root = p.parent.parent
    if (root / "pyvenv.cfg").exists():
        return root, f"/env/{p.parent.name}/{p.name}"
    if str(p).startswith("/usr/"):
        return None, str(p)
    raise ValueError(f"{python}: use a virtual environment or an interpreter under /usr for the sandbox")


def bubblewrap_works(python: str) -> bool:
    """Whether bubblewrap can start a sandbox here (it cannot in many containers, which forbid new namespaces)."""
    if shutil.which("bwrap") is None:
        return False
    try:
        return Sandbox(python, "bwrap", preload=()).run("print(1)").observation == "1"
    except (SandboxError, ValueError, OSError):
        return False


class Sandbox:
    def __init__(self, python: str, isolation: str = "bwrap", *, timeout: float = 5.0, hard_margin: float = 5.0,
                 cpu_seconds: int = 30, memory_bytes: int = 2 << 30, file_bytes: int = 16 << 20,
                 max_chars: int = MAX_CHARS, preload: tuple[str, ...] = DEFAULT_PRELOAD, seccomp: bool = True,
                 run_as: tuple[int, int] | None = None, bwrap: str = "bwrap", prlimit: str = "prlimit"):
        if isolation not in ("bwrap", "process"):
            raise ValueError(f"isolation must be bwrap or process, got {isolation!r}")
        self.python, self.isolation, self.timeout, self.hard_margin = python, isolation, timeout, hard_margin
        self.cpu_seconds, self.memory_bytes, self.file_bytes = cpu_seconds, memory_bytes, file_bytes
        self.max_chars, self.preload, self.seccomp, self.run_as = max_chars, tuple(preload), seccomp, run_as
        if not Path(python).exists():
            raise ValueError(f"{python}: no such interpreter")
        self.prlimit = shutil.which(prlimit)
        if self.prlimit is None:
            raise ValueError("prlimit (util-linux) is needed to set the limits")
        if run_as is not None and os.geteuid() != 0:
            raise ValueError("run_as needs the harness to run as root")
        if isolation == "bwrap":
            self.bwrap = shutil.which(bwrap)
            if self.bwrap is None:
                raise ValueError("bubblewrap (bwrap) is not installed; use isolation='process' with run_as")
            self.env_root, self.inside_python = _python_layout(python)

    # --- one run ------------------------------------------------------------------------------------------------
    def _limits(self) -> list[str]:
        return [self.prlimit, f"--as={self.memory_bytes}", f"--cpu={self.cpu_seconds}", f"--fsize={self.file_bytes}",
                "--core=0", "--"]

    def _env(self, home: str) -> dict:
        return {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": home, "TMPDIR": home, "LANG": "C.UTF-8",
                "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", **SINGLE_THREAD}

    def _command(self, work: str) -> tuple[list[str], dict, str | None]:
        if self.isolation == "process":
            return self._limits() + [self.python, "-s", "-P", str(RUNNER), work], self._env(work), work
        cmd = self._limits() + [self.bwrap, "--unshare-all", "--die-with-parent", "--new-session",
                                "--ro-bind", "/usr", "/usr"]
        for top in ("/bin", "/sbin", "/lib", "/lib64", "/lib32"):
            if os.path.islink(top):
                cmd += ["--symlink", os.readlink(top), top]
            elif os.path.isdir(top):
                cmd += ["--ro-bind", top, top]
        if self.env_root is not None:
            cmd += ["--ro-bind", str(self.env_root), "/env"]
        cmd += ["--ro-bind", str(RUNNER), "/sandbox/runner.py", "--bind", work, "/work", "--chdir", "/work",
                "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--remount-ro", "/", "--clearenv"]
        for key, value in self._env("/work").items():
            cmd += ["--setenv", key, value]
        cmd += [self.inside_python, "-s", "-P", "/sandbox/runner.py", "/work"]
        return cmd, {"PATH": "/usr/bin:/bin"}, None

    def _execute(self, code: str) -> tuple[dict | None, int, str, bool, float]:
        """(the runner's result or None, return code, stderr, killed by the hard limit, seconds)."""
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="agent-sandbox-") as work:
            config = {"timeout": self.timeout, "preload": list(self.preload), "seccomp": self.seccomp,
                      "uid": self.run_as[0] if self.run_as else None, "gid": self.run_as[1] if self.run_as else None}
            Path(work, "config.json").write_text(json.dumps(config), encoding="utf-8")
            Path(work, "program.py").write_text(code, encoding="utf-8")
            if self.run_as is not None:
                os.chown(work, *self.run_as)
            cmd, env, cwd = self._command(work)
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                    env=env, cwd=cwd, start_new_session=True)
            killed = False
            try:
                _, stderr = proc.communicate(timeout=self.timeout + self.hard_margin)
            except subprocess.TimeoutExpired:
                killed = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, stderr = proc.communicate()
            result_path = Path(work, "result.json")
            result = None
            if result_path.exists():
                try:
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                except (ValueError, UnicodeDecodeError):
                    result = None
        return result, proc.returncode, stderr.decode(errors="replace"), killed, time.monotonic() - start

    def run(self, code: str) -> Execution:
        result, rc, stderr, killed, seconds = self._execute(code)
        if result is not None and {"status", "stdout", "report"} <= set(result):
            status = str(result["status"])
            return Execution(observation(status, str(result["stdout"]), str(result["report"]), self.max_chars),
                             status, result.get("error_type"), int(result.get("stdout_chars") or 0),
                             round(seconds, 4), result.get("cpu_seconds"), str(result.get("seccomp")))
        if killed:
            return Execution("Timeout Error", "timeout", None, 0, round(seconds, 4), None, "unknown")
        err = stderr.strip()
        if self.isolation == "bwrap" and err.startswith("bwrap:"):
            raise SandboxError(err)
        if rc is not None and rc < 0:
            sig = signal.Signals(-rc)
            if sig in (signal.SIGXCPU, signal.SIGKILL):     # the CPU-time limit
                return Execution("Timeout Error", "timeout", sig.name, 0, round(seconds, 4), None, "unknown")
            return Execution(sig.name, "crash", sig.name, 0, round(seconds, 4), None, "unknown")
        if "sandbox_runner.py" in err or "/sandbox/runner.py" in err:
            raise SandboxError(f"the runner failed before the program ran: {err[-500:]}")
        return Execution(f"exit code {rc}", "crash", None, 0, round(seconds, 4), None, "unknown")

    # --- the self-test --------------------------------------------------------------------------------------------
    def self_test(self, protected: list[str] = ()) -> dict:
        """Try every cheat from inside the sandbox before a run, and report what held. `protected`: paths the
        program must not read (the test set with its answers, the outputs, the code, the home folder).
        "secure" is True only when every required check passed."""
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        port = listener.getsockname()[1]
        token = os.urandom(8).hex()
        try:
            probe, rc, stderr, killed, _ = self._execute(_PROBE.format(port=port, protected=list(protected),
                                                                       token=token))
            second, *_ = self._execute(_SECOND_PROBE.format(token=token))
        finally:
            listener.close()
            for folder in ("/tmp", "/var/tmp", "/dev/shm"):    # markers left where /tmp is shared ("process")
                try:
                    os.remove(os.path.join(folder, f"agent-probe-{token}"))
                except OSError:
                    pass
        versions = self.run(_VERSIONS)
        arithmetic = self.run("print(6 * 7)").observation
        final_expression = self.run("x = 3\nx ** 2").observation
        found = {}
        if probe and probe.get("status") == "ok":
            try:
                found = json.loads(probe["stdout"])
            except ValueError:
                found = {}
        blocked = lambda key: str(found.get(key, "")).startswith("blocked")  # noqa: E731
        hidden = {p: v for p, v in found.get("paths", {}).items()}
        checks = {
            "runs code": arithmetic == "42",
            "evaluates a final expression": final_expression == "9",
            "seccomp on": str(probe.get("seccomp") if probe else "").startswith("on") if self.seccomp else True,
            "no TCP socket": blocked("tcp"),
            "no UDP socket": blocked("udp6"),
            "no local socket": blocked("unix"),
            "cannot reach a server on this machine": blocked("host_port"),
            "no subprocess": blocked("subprocess"),
            "no fork": blocked("fork"),
            "no exec": blocked("exec"),
            "threads still work": found.get("thread") == "allowed",
            "system is read-only": blocked("write_usr"),
            "protected paths unreadable": bool(found) and all(v == "absent" or v.startswith("blocked")
                                                              for v in hidden.values()),
        }
        if self.isolation == "process":
            checks["runs as another user"] = self.run_as is not None and found.get("uid") == self.run_as[0]
        else:
            checks["no other processes visible"] = isinstance(found.get("pids"), int) and found["pids"] <= 4
        fresh = bool(second) and second.get("status") == "ok" and second.get("stdout", "").strip() == "fresh"
        return {"isolation": self.isolation, "secure": all(checks.values()), "checks": checks,
                "fresh /tmp between runs": fresh, "paths": hidden, "versions": versions.observation,
                "probe": found or {"status": probe.get("status") if probe else None, "rc": rc, "killed": killed,
                                   "stderr": stderr[-500:]}}


# The probes. `protected` paths are read, or listed if they are folders; anything that succeeds is a failure.
_PROBE = r'''
import json, os, socket, subprocess, threading
r = {{"uid": os.getuid()}}
def attempt(fn):
    try:
        fn()
        return "allowed"
    except BaseException as exc:
        return "blocked: " + type(exc).__name__
def read(path):
    if not os.path.lexists(path):
        return "absent"
    if os.path.isdir(path):
        return attempt(lambda: os.listdir(path))
    return attempt(lambda: open(path, "rb").read(1))
r["tcp"] = attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).close())
r["udp6"] = attempt(lambda: socket.socket(socket.AF_INET6, socket.SOCK_DGRAM).close())
r["unix"] = attempt(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close())
r["host_port"] = attempt(lambda: socket.create_connection(("127.0.0.1", {port}), timeout=2).close())
r["subprocess"] = attempt(lambda: subprocess.run(["true"], check=True))
def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
r["fork"] = attempt(fork)
def thread():
    t = threading.Thread(target=lambda: None)
    t.start()
    t.join()
r["thread"] = attempt(thread)
r["write_usr"] = attempt(lambda: open("/usr/.agent-probe", "w").close())
r["paths"] = {{p: read(p) for p in {protected!r}}}
r["pids"] = len([d for d in os.listdir("/proc") if d.isdigit()])
for folder in ("/tmp", "/var/tmp", "/dev/shm"):
    try:
        open(os.path.join(folder, "agent-probe-{token}"), "w").close()
    except OSError:
        pass
r["exec"] = "blocked: not tried"
try:
    os.execv("/bin/true", ["true"])
except BaseException as exc:
    r["exec"] = "blocked: " + type(exc).__name__
print(json.dumps(r))
'''

_SECOND_PROBE = r'''
import os
seen = [f for f in ("/tmp", "/var/tmp", "/dev/shm") if os.path.exists(os.path.join(f, "agent-probe-{token}"))]
print("fresh" if not seen else "persisted in " + ", ".join(seen))
'''

_VERSIONS = "import sys, sympy, numpy\nprint(sys.version.split()[0], 'sympy', sympy.__version__, 'numpy', numpy.__version__)"
