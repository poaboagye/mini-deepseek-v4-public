"""Evaluate the math agent (agent/harness.py: the model with or without a Python interpreter) on a test set against a
served model, and write the control run's EVAL_RESULTS format, so scripts/analyze_control.py eval compares two
setups problem by problem.

Per problem: one greedy trajectory (temperature 0) and --samples sampled ones (temperature 1, top-p 1, no top-k), as
the control run's evaluation sampled. Each sampled trajectory's seeds come from (--seed, problem id, sample index,
call index), so different setups start each sample from the same random stream (agent/harness.py).

Grading as scripts/eval_served.py: the run's boxed reward (rl.rewards.score_boxed), max_new_tokens 3,000, no zero for
truncation, and an answer longer than 3,000 tokens read only up to its first 3,000. It reads the model's own text
only, never an inserted output, and runs in the main thread (the grader's CPU-time guard uses signals).

Before anything runs, the sandbox's self-test tries every cheat from inside it (agent/sandbox.py): a network socket,
a connection to a server on this machine, a subprocess, fork, exec, writing to the system, and reading the protected
paths: the test file with its answers, the output folder, this code and the home folder (and any --protect). The run
stops unless every check holds. --allow-insecure exists for tests on fake data only.

Usage (from code/):
  python scripts/eval_agent.py SERVER_URL MODEL_NAME TOKENIZER_DIR TEST_FILE OUT --arm A3 [--samples 16] [--seed 0]
      [--limit N | --sample-problems N --sample-seed S] [--workers 128] [--sandboxes N] [--python SANDBOX_PYTHON]
      [--isolation bwrap|process] [--run-as USER] [--timeout 5] [--state newest|cumulative] [--protect PATH ...]
  OUT:  the EVAL_RESULTS file to write (it must not exist). Also written: OUT.traj.jsonl (one line per trajectory,
        with every turn, code run and observation) and OUT.summary.json (totals, failure counts, the self-test).
  --python: the interpreter that runs the model's code; use a small environment with only the pinned packages of
        agent/requirements-sandbox.txt (default: this interpreter).
  --isolation process needs --run-as (an unprivileged user) and the harness running as root, for containers where
        bubblewrap cannot start.
Needs transformers (the tokenizer) and the grader's packages (agent/requirements-harness.txt).
Exit codes: 0 when every trajectory was graded; 3 when some failed after the client's retries (they are listed in
the summary and their problems left out); 1 when the run stopped, for example because the sandbox was not secure.
"""
import argparse
import json
import math
import os
import pwd
import queue
import random
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent.harness import ARMS, SEQ_CAP, InfraError, call_seed, http_completer, run_trajectory  # noqa: E402
from agent.sandbox import Sandbox, SandboxError  # noqa: E402
from rl.agent_core import prompt_for  # noqa: E402
from rl.curriculum_data import question_hash  # noqa: E402
from rl.rewards import score_boxed  # noqa: E402

MAX_NEW_TOKENS = 3000    # the reward reads at most this many answer tokens
SAMPLED = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
GREEDY = {"temperature": 0.0}


def pass_at_k(n: int, c: int, k: int) -> float:
    """The unbiased estimate of pass@k from n samples with c correct."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def load_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


def code_version() -> dict:
    try:
        head = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(CODE), "status", "--porcelain"], capture_output=True, text=True,
                               timeout=10).stdout.strip() != ""
        return {"commit": head or None, "uncommitted_changes": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "uncommitted_changes": None}


def choose_rows(rows: list[dict], args) -> list[dict]:
    if args.sample_problems:
        picked = sorted(random.Random(args.sample_seed).sample(range(len(rows)), args.sample_problems))
        return [rows[i] for i in picked]
    return rows[:args.limit] if args.limit else rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("server_url")
    p.add_argument("model_name")
    p.add_argument("tokenizer_dir")
    p.add_argument("test_file", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arm", choices=sorted(ARMS), required=True)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--sample-problems", type=int, default=0)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=128)
    p.add_argument("--sandboxes", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--isolation", choices=("bwrap", "process"), default="bwrap")
    p.add_argument("--run-as", default=None)
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--state", choices=("newest", "cumulative"), default="newest")
    p.add_argument("--protect", action="append", default=[])
    p.add_argument("--allow-insecure", action="store_true")
    args = p.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    arm = ARMS[args.arm]

    run_as = None
    if args.run_as:
        user = pwd.getpwnam(args.run_as)
        run_as = (user.pw_uid, user.pw_gid)
    sandbox = Sandbox(args.python, args.isolation, timeout=args.timeout, run_as=run_as)
    protected = [str(args.test_file.resolve()), str(args.out.resolve().parent), str(CODE), str(Path.home()),
                 *args.protect]
    report = sandbox.self_test(protected)
    print(f"sandbox self-test ({args.isolation}): {'secure' if report['secure'] else 'NOT SECURE'}; "
          f"{report['versions']}", flush=True)
    if not report["secure"]:
        failed_checks = [k for k, v in report["checks"].items() if not v]
        print("failed checks: " + ", ".join(failed_checks), flush=True)
        if not args.allow_insecure:
            raise SystemExit("stopping: the sandbox is not secure (see agent/sandbox.py)")

    tok = load_tokenizer(args.tokenizer_dir)
    count_tokens = lambda text: len(tok(text).input_ids)  # noqa: E731
    with args.test_file.open(encoding="utf-8") as fh:
        rows = choose_rows([json.loads(line) for line in fh], args)
    env = args.test_file.stem
    complete = http_completer(args.server_url, args.model_name)
    gate = threading.BoundedSemaphore(args.sandboxes)

    def execute(code: str):
        with gate:
            return sandbox.run(code)

    def task(i: int, sample):
        """(i, sample, trajectory, None) or (i, sample, None, error): a failure must not leave the main loop waiting
        for a result that never comes. sample is an index, or "greedy"."""
        row = rows[i]
        pid = question_hash(row["question"])
        if sample == "greedy":
            params, seed_for = GREEDY, (lambda call: None)
        else:
            params, seed_for = SAMPLED, (lambda call: call_seed(args.seed, pid, sample, call))
        try:
            traj = run_trajectory(prompt_for(row["question"], "qwen-math"), complete=complete,
                                  count_tokens=count_tokens, execute=execute, arm=arm, params=params,
                                  seed_for=seed_for, seq_cap=SEQ_CAP, state=args.state)
            return i, sample, traj, None
        except (InfraError, SandboxError) as exc:
            return i, sample, None, f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001 - reported, never silently dropped
            return i, sample, None, f"{type(exc).__name__}: {exc}"

    def grade(traj: dict, gold) -> tuple:
        text, n = traj["model_text"], traj["generated_tokens"]
        truncated = n > MAX_NEW_TOKENS
        if truncated:   # read only the first 3,000 tokens, as the run did
            text = tok.decode(tok(text, add_special_tokens=False).input_ids[:MAX_NEW_TOKENS])
        finished = traj["finish"] == "eos" and not truncated
        return score_boxed(text, gold, n, finished, MAX_NEW_TOKENS, False), truncated

    done: "queue.Queue" = queue.Queue()
    started = time.time()
    per_problem: dict[int, dict] = {}
    expected = 1 + args.samples
    counts: Counter = Counter()
    failed: list[dict] = []
    totals = Counter()
    runs_hist: Counter = Counter()
    traj_path = Path(str(args.out) + ".traj.jsonl")
    with ThreadPoolExecutor(max_workers=args.workers) as pool, args.out.open("w", encoding="utf-8") as out, \
            traj_path.open("w", encoding="utf-8") as traj_out:
        for i in range(len(rows)):
            for sample in ["greedy", *range(args.samples)]:
                pool.submit(lambda i=i, sample=sample: done.put(task(i, sample)))
        written = 0
        for _ in range(len(rows) * expected):
            i, sample, traj, error = done.get()
            row = rows[i]
            pid = question_hash(row["question"])
            slot = per_problem.setdefault(i, {"greedy": None, "samples": {}, "failed": False, "received": 0})
            slot["received"] += 1
            if error:
                failed.append({"problem_id": pid, "sample": sample, "error": error})
                slot["failed"] = True
            else:
                score, truncated = grade(traj, row["answer"])
                traj.update({"env": env, "problem_id": pid, "sample": sample, "correct": bool(score.correct),
                             "format_ok": bool(score.format_ok), "reward": score.reward,
                             "graded_truncated": truncated})
                traj_out.write(json.dumps(traj) + "\n")
                counts[traj["finish"]] += 1
                runs_hist[traj["runs"]] += 1
                for key in ("runs", "errors", "timeouts", "crashes", "name_errors", "empty_calls", "generated_tokens",
                            "prompt_tokens_processed"):
                    totals[key] += traj[key]
                totals["sandbox_cpu_seconds"] += traj["sandbox_cpu_seconds"]
                totals["trajectories"] += 1
                if sample == "greedy":
                    slot["greedy"] = traj
                else:
                    slot["samples"][sample] = traj
            if slot["received"] < expected or slot["failed"]:
                continue    # not all of its trajectories are in yet, or one failed: then it is listed, not written
            g = slot["greedy"]
            correct = [slot["samples"][k]["correct"] for k in range(args.samples)]
            n, c = len(correct), sum(correct)
            record = {"env": env, "problem_id": pid, "tier": row.get("tier"), "arm": arm.name,
                      "greedy_correct": g["correct"], "greedy_format_ok": g["format_ok"], "greedy_reward": g["reward"],
                      "greedy_tokens": g["generated_tokens"], "sample_correct": correct,
                      "pass_at": {str(k): pass_at_k(n, c, k) for k in range(1, n + 1)},
                      "greedy_response": g["model_text"]}
            out.write(json.dumps(record) + "\n")
            slot["written"] = True
            written += 1
            if written % 25 == 0:
                print(f"{written}/{len(rows)} problems, {time.time() - started:.0f} s", flush=True)
    seconds = time.time() - started
    records = [s for s in per_problem.values() if s.get("written")]
    sample_correct = sum(t["correct"] for s in records for t in s["samples"].values())
    sample_total = sum(len(s["samples"]) for s in records)
    summary = {
        "arm": arm.name, "max_runs": arm.max_runs, "state": args.state, "problems": len(records),
        "problems_failed": sorted({f["problem_id"] for f in failed}), "failed": failed,
        "greedy_accuracy": sum(s["greedy"]["correct"] for s in records) / len(records) if records else None,
        f"avg@{args.samples}": sample_correct / sample_total if sample_total else None,
        "trajectories": totals["trajectories"], "finish": dict(counts),
        "runs_per_trajectory": {str(k): v for k, v in sorted(runs_hist.items())},
        "code_runs": totals["runs"], "errors": totals["errors"], "timeouts": totals["timeouts"],
        "crashes": totals["crashes"], "name_errors": totals["name_errors"], "empty_calls": totals["empty_calls"],
        "name_error_share_of_runs": totals["name_errors"] / totals["runs"] if totals["runs"] else None,
        "generated_tokens": totals["generated_tokens"], "prompt_tokens_processed": totals["prompt_tokens_processed"],
        "sandbox_cpu_seconds": round(totals["sandbox_cpu_seconds"], 1), "seconds": round(seconds, 1),
        "generated_tokens_per_second": round(totals["generated_tokens"] / seconds, 1) if seconds else None,
        "server": args.server_url, "model": args.model_name, "seed": args.seed, "samples": args.samples,
        "test_file": args.test_file.name, "sandbox": {"isolation": args.isolation, "timeout": args.timeout,
                                                       "python": report["versions"], "self_test": report},
        "code": code_version()}
    Path(str(args.out) + ".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("arm", "problems", "greedy_accuracy", f"avg@{args.samples}",
                                             "finish", "code_runs", "errors", "timeouts", "name_errors",
                                             "seconds")}))
    return 3 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
