"""Run one command with its output copied to a log, and stop it if every log goes quiet (RUNBOOK section 1, `run`).

Why: a crashed RL run can keep its process alive. Megatron's dynamic engine starts its inference coordinator as a
non-daemon process (megatron/core/inference/engines/dynamic_engine.py L1255-1287, no daemon=True), so after an
unhandled error Python's exit waits for a child that was never told to stop. On the 1 x H100 rehearsal (2026-11-26)
r_bi_2 crashed at 04:47 and then held 25.9 GB of the GPU at 0% use for 24 minutes, until it was killed by hand. With 8
GPUs, torchrun stops the others once one rank exits with an error, but a crash on rank 0 alone waits for the
collective timeout, and a hang elsewhere would not end at all.

The rule: the command is stopped when, for --stall-min minutes, neither its own output nor any *.log file directly
in --watch (the runs directory) has changed. The second part keeps runs that write to their own logs alive: e.g.
eval_budget.py sends eval.sh's output to <runs>/<name>_subset.log. Stopping means SIGTERM to the command and all its
descendants (torchrun's workers may be in their own session, so the process tree is followed, not the process
group), then SIGKILL to any left after --grace-s. The exit code is then 124 (as timeout(1) uses); otherwise it is
the command's own.

Usage: python -I stall_guard.py --log RUN_DIR.log [--watch /workspace/runs] [--stall-min 15] -- COMMAND [ARGS ...]
"""

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

STALL_EXIT = 124


def descendants(pid: int) -> list[int]:
    """Every process below pid, from /proc (Linux), nearest first."""
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:  # the process ended while we looked
            continue
        ppid = int(stat[stat.rindex(")") + 2:].split()[1])  # the name in parentheses may contain spaces
        children.setdefault(ppid, []).append(int(entry.name))
    out, queue = [], [pid]
    while queue:
        for child in children.get(queue.pop(0), []):
            out.append(child)
            queue.append(child)
    return out


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie still answers kill(0); it holds no memory, so it counts as gone
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat[stat.rindex(")") + 2] != "Z"  # the state follows the name, which may itself contain ")"
    except (OSError, IndexError, ValueError):
        return False


def stop_tree(proc: subprocess.Popen, grace_s: float) -> None:
    pids = [proc.pid] + descendants(proc.pid)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and any(alive(p) for p in pids):
        proc.poll()  # reap the command itself
        time.sleep(0.2)
    for pid in pids + descendants(proc.pid):
        if alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def newest_log_change(watch: Path | None) -> float:
    if watch is None or not watch.is_dir():
        return 0.0
    newest = 0.0
    for path in watch.glob("*.log"):
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            pass
    return newest


def run(command: list[str], log: Path, watch: Path | None, stall_s: float, poll_s: float, grace_s: float,
        out=None) -> int:
    out = out or sys.stdout
    last_output = [time.time()]
    with open(log, "w", encoding="utf-8", errors="replace") as log_file:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace", bufsize=1)

        def copy():
            for line in proc.stdout:
                last_output[0] = time.time()
                log_file.write(line)
                log_file.flush()
                out.write(line)
                out.flush()

        reader = threading.Thread(target=copy, daemon=True)
        reader.start()
        code = None
        while code is None:
            try:
                code = proc.wait(timeout=poll_s)  # returns as soon as the command ends
            except subprocess.TimeoutExpired:
                quiet = time.time() - max(last_output[0], newest_log_change(watch))
                if quiet > stall_s:
                    note = (f"stall_guard: no output and no *.log change for {quiet / 60:.1f} min "
                            f"(limit {stall_s / 60:.1f}); stopping pid {proc.pid} and its descendants\n")
                    log_file.write(note)
                    log_file.flush()
                    out.write(note)
                    out.flush()
                    stop_tree(proc, grace_s)
                    proc.wait()
                    code = STALL_EXIT
        reader.join(timeout=5)  # the rest of the output; a descendant that outlives the command may hold the pipe
        if not reader.is_alive():
            proc.stdout.close()
        return code


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        print("usage: stall_guard.py --log FILE [--watch DIR] [--stall-min M] -- COMMAND [ARGS ...]", file=sys.stderr)
        return 2
    split = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--watch", type=Path, default=None, help="a directory whose *.log files also count as output")
    ap.add_argument("--stall-min", type=float, default=float(os.environ.get("STALL_MIN", 15)))
    ap.add_argument("--poll-s", type=float, default=30.0)
    ap.add_argument("--grace-s", type=float, default=60.0)
    args = ap.parse_args(argv[:split])
    command = argv[split + 1:]
    if not command:
        print("stall_guard.py: no command after --", file=sys.stderr)
        return 2
    return run(command, args.log, args.watch, args.stall_min * 60, args.poll_s, args.grace_s)


if __name__ == "__main__":
    sys.exit(main())
