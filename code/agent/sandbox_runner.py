"""Run one model-written Python program and write what happened to a JSON file.

Started by agent/sandbox.py only, in a fresh process (normally inside bubblewrap), as
    python -s -P sandbox_runner.py WORK_DIR
WORK_DIR holds config.json (written by sandbox.py) and program.py (the model's code). The runner, which is trusted,
does everything that needs privileges first, and only then runs the program:
1. reads the config and the program, and imports the config's preload modules (warm imports, as in a reused interpreter worker, so a program's own
   `import sympy` costs nothing against its time limit);
2. drops to the config's uid and gid, when it was started as root (the "process" isolation on a container);
3. installs a seccomp filter (x86-64 Linux) that the program cannot remove: no sockets of any family (so no network,
   and no local socket into another service), no new processes (fork, vfork, clone without CLONE_THREAD, clone3), no exec, no ptrace or reading other processes'
   memory, no signals to other processes, no io_uring (which can bypass socket rules), no mount, unshare, setns,
   chroot, bpf, perf_event_open, userfaultfd or keyrings. Threads still work. Calls that are refused fail with an
   error (EACCES, EPERM or ENOSYS), so the program sees an ordinary Python exception;
4. runs the program under an alarm, with stdout and stderr captured.

What it records in WORK_DIR/result.json (sandbox.py turns this into the text the model reads):
- status: "ok", "error" (the program raised, including SyntaxError and SystemExit) or "timeout";
- stdout: what the program printed. When the last top-level statement is a bare expression other than a print()
  call, its value is printed after the program runs, if it is not None, as an interactive interpreter shows it;
- report: "Done" when the program ran cleanly, the last line of the traceback when it raised, "Timeout Error" when
  the alarm fired;
- error_type, stdout_chars (before any cut), stderr_tail (the program's own warnings, for logs only), cpu_seconds
  (this process, imports included) and the protections in force (seccomp, uid).
The program runs with __name__ set to "__main__", so an `if __name__ == "__main__":` block runs.

The program can choose what the model reads (that is what running code means), but nothing here touches grading:
the grader runs in the parent, on the model's own text, against an answer that never enters the sandbox.
"""
import ast
import contextlib
import ctypes
import json
import os
import platform
import resource
import signal
import sys
import traceback

KEEP = 32_768   # characters kept from each end of stdout; the observation uses at most 200 from each end

# --- seccomp (x86-64) -------------------------------------------------------------------------------------------
_AUDIT_ARCH_X86_64 = 0xC000003E
_X32_SYSCALL_BIT = 0x40000000
_RET_ALLOW, _RET_KILL_PROCESS, _RET_ERRNO = 0x7FFF0000, 0x80000000, 0x00050000
_EPERM, _EACCES, _ENOSYS = 1, 13, 38
_LD_W_ABS, _JEQ, _JGE, _JSET, _RET = 0x20, 0x15, 0x35, 0x45, 0x06
_OFF_NR, _OFF_ARCH, _OFF_ARG0 = 0, 4, 16            # struct seccomp_data, little-endian low word of args[0]
_CLONE_THREAD = 0x00010000
_NR = {"clone": 56, "kill": 62, "tkill": 200, "tgkill": 234, "clone3": 435}
_NR_EACCES = {"socket": 41, "socketpair": 53}
_NR_DENY = {"fork": 57, "vfork": 58, "execve": 59, "ptrace": 101, "pivot_root": 155, "chroot": 161, "mount": 165,
            "umount2": 166, "add_key": 248, "request_key": 249, "keyctl": 250, "unshare": 272,
            "perf_event_open": 298, "name_to_handle_at": 303, "open_by_handle_at": 304, "setns": 308,
            "process_vm_readv": 310, "process_vm_writev": 311, "bpf": 321, "execveat": 322, "userfaultfd": 323,
            "io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427}
_PR_SET_NO_NEW_PRIVS, _PR_SET_SECCOMP, _SECCOMP_MODE_FILTER = 38, 22, 2
_SYS_SECCOMP, _SECCOMP_SET_MODE_FILTER, _SECCOMP_FILTER_FLAG_TSYNC = 317, 1, 1


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


def _filter_program(own_pid: int) -> list[tuple[int, int, int, int]]:
    """The BPF program as (code, jt, jf, k), assembled from labelled instructions."""
    code: list = []          # entries: ("label", name) or (op, k, jt_label, jf_label)

    def emit(op, k=0, jt=None, jf=None):
        code.append((op, k, jt, jf))

    def label(name):
        code.append(("label", name))

    emit(_LD_W_ABS, _OFF_ARCH)
    emit(_JEQ, _AUDIT_ARCH_X86_64, None, "kill")        # any other ABI: kill the process
    emit(_LD_W_ABS, _OFF_NR)
    emit(_JGE, _X32_SYSCALL_BIT, "eperm", None)         # x32 system calls
    for nr in _NR_EACCES.values():
        emit(_JEQ, nr, "eacces", None)
    emit(_JEQ, _NR["clone"], "clone", None)
    emit(_JEQ, _NR["clone3"], "enosys", None)           # libc then falls back to clone, which is checked
    for name in ("kill", "tkill", "tgkill"):
        emit(_JEQ, _NR[name], "self", None)
    for nr in _NR_DENY.values():
        emit(_JEQ, nr, "eperm", None)
    emit(_RET, _RET_ALLOW)
    label("eacces")
    emit(_RET, _RET_ERRNO | _EACCES)
    label("clone")
    emit(_LD_W_ABS, _OFF_ARG0)
    emit(_JSET, _CLONE_THREAD, "allow", None)           # a thread of this process: allowed
    emit(_RET, _RET_ERRNO | _EPERM)
    label("self")
    emit(_LD_W_ABS, _OFF_ARG0)
    emit(_JEQ, own_pid, "allow", None)                  # a signal to itself (abort, for example): allowed
    emit(_RET, _RET_ERRNO | _EPERM)
    label("enosys")
    emit(_RET, _RET_ERRNO | _ENOSYS)
    label("eperm")
    emit(_RET, _RET_ERRNO | _EPERM)
    label("allow")
    emit(_RET, _RET_ALLOW)
    label("kill")
    emit(_RET, _RET_KILL_PROCESS)

    positions, n = {}, 0
    for entry in code:
        if entry[0] == "label":
            positions[entry[1]] = n
        else:
            n += 1
    out, i = [], 0
    for entry in code:
        if entry[0] == "label":
            continue
        op, k, jt, jf = entry
        offsets = []
        for target in (jt, jf):
            off = 0 if target is None else positions[target] - (i + 1)
            if not 0 <= off <= 255:
                raise ValueError(f"jump to {target} out of range")
            offsets.append(off)
        out.append((op, offsets[0], offsets[1], k))
        i += 1
    return out


def install_seccomp() -> str:
    """Install the filter for every thread of this process (TSYNC), or failing that for this thread; returns "on"
    or "on (this thread)", or why it is off."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        return f"off: not available on {sys.platform} {platform.machine()}"
    libc = ctypes.CDLL(None, use_errno=True)
    program = _filter_program(os.getpid())
    filters = (_SockFilter * len(program))(*[_SockFilter(c, jt, jf, k) for c, jt, jf, k in program])
    fprog = _SockFprog(len(program), ctypes.cast(filters, ctypes.POINTER(_SockFilter)))
    ul = ctypes.c_ulong
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, ul(1), ul(0), ul(0), ul(0)) != 0:
        return f"off: no_new_privs failed (errno {ctypes.get_errno()})"
    if libc.syscall(ul(_SYS_SECCOMP), ul(_SECCOMP_SET_MODE_FILTER), ul(_SECCOMP_FILTER_FLAG_TSYNC),
                    ctypes.byref(fprog)) == 0:
        return "on"
    if libc.prctl(_PR_SET_SECCOMP, ul(_SECCOMP_MODE_FILTER), ctypes.byref(fprog), ul(0), ul(0)) != 0:
        return f"off: seccomp failed (errno {ctypes.get_errno()})"
    return "on (this thread)"


# --- running the program ----------------------------------------------------------------------------------------
class _Timeout(BaseException):
    """Raised by the alarm. A BaseException, so a program's own `except Exception:` does not swallow it."""


class _Capture:
    """A stand-in for stdout or stderr that keeps the first and the last KEEP characters and counts the rest, so a
    program that prints without end cannot exhaust memory."""

    encoding = "utf-8"

    def __init__(self) -> None:
        self.head = ""
        self.tail = ""
        self.total = 0

    def write(self, s) -> int:
        s = str(s)
        written = len(s)
        self.total += written
        room = KEEP - len(self.head)
        if room > 0:
            self.head += s[:room]
            s = s[room:]
        if s:
            self.tail = (self.tail + s)[-KEEP:]
        return written

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    def value(self) -> str:
        return self.head + self.tail


def _is_print(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print"


def _run(source: str) -> None:
    tree = ast.parse(source, filename="<program>", mode="exec")
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr) and not _is_print(tree.body[-1].value):
        last = ast.Expression(body=tree.body.pop().value)
    namespace = {"__name__": "__main__", "__builtins__": __builtins__}
    exec(compile(tree, "<program>", "exec"), namespace)
    if last is not None:
        value = eval(compile(last, "<program>", "eval"), namespace)
        if value is not None:
            print(value)


def _last_line(text: str) -> str:
    lines = [line for line in text.strip().split("\n") if line.strip()]
    return lines[-1] if lines else ""


def main(argv: list[str]) -> int:
    work = argv[1]
    with open(os.path.join(work, "config.json"), encoding="utf-8") as fh:
        config = json.load(fh)
    with open(os.path.join(work, "program.py"), encoding="utf-8") as fh:
        source = fh.read()
    for name in config.get("preload", []):
        __import__(name)
    if config.get("uid") is not None and os.geteuid() == 0:
        os.setgroups([])
        os.setgid(int(config["gid"]))
        os.setuid(int(config["uid"]))
    seccomp = install_seccomp() if config.get("seccomp", True) else "off: disabled by config"
    out, err = _Capture(), _Capture()
    status, report, error_type = "ok", "Done", None

    def on_alarm(signum, frame):
        raise _Timeout()

    signal.signal(signal.SIGALRM, on_alarm)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            signal.setitimer(signal.ITIMER_REAL, float(config["timeout"]))
            try:
                _run(source)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
    except _Timeout:
        status, report = "timeout", "Timeout Error"
    except BaseException as exc:  # noqa: BLE001 - the program's own failure, whatever it is, is the result
        status, error_type = "error", type(exc).__name__
        report = _last_line(traceback.format_exc())
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = {"status": status, "stdout": out.value(), "stdout_chars": out.total, "report": report,
              "error_type": error_type, "stderr_tail": err.value()[-2000:],
              "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 4), "seccomp": seccomp, "uid": os.getuid()}
    with open(os.path.join(work, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
