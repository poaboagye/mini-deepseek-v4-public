"""How often were the outputs the model invented wrong? Part 05's mechanism measure (exploratory).

In the setup without an interpreter (A0) the model writes Python and then its own ```output block. This script runs
that Python for real, in the same sandbox and with the same state rule as the main run (agent/sandbox.py, and
agent/harness.py's cumulative rule: earlier blocks that ran cleanly first), and compares each invented output with
the real one:
- "agrees": the same text after collapsing whitespace, or the same sequence of numbers (relative tolerance 1e-6);
- "differs": the code ran and printed something else;
- "code fails": the real run raised or timed out, so the invented output describes a run that could not happen.
It then links each A0 sample to the A3 sample with the same problem and sample index (both setups start from the same
seed): when A0's invented output was wrong, how often was A0 right, and how often was A3 right? The same seed does not
make the texts equal, because GPU arithmetic depends on the batch, so the comparison is repeated on the samples where
both setups wrote the same text up to the first output block ("same start"). There A3 is the same answer, continued
with the real output in place of the invented one.

Usage (from code/): python scripts/analyze_part05_invented.py OUT_DIR --python SANDBOX_PYTHON [--json REPORT]
    [--workers 12] [--isolation bwrap]
"""
import argparse
import json
import re
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent.harness import STOP_CODE, cumulative_program  # noqa: E402
from agent.sandbox import Sandbox  # noqa: E402

PAIR = re.compile(r"```python\n(.*?)```[ \t]*\n?```output\n(.*?)```", re.S)
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def numbers(text: str) -> list[float]:
    return [float(x) for x in NUMBER.findall(text)]


def agree(invented: str, real: str) -> bool:
    a, b = " ".join(invented.split()), " ".join(real.split())
    if a == b:
        return True
    na, nb = numbers(a), numbers(b)
    return bool(na) and len(na) == len(nb) and all(abs(x - y) <= 1e-6 * max(1.0, abs(x), abs(y)) for x, y in zip(na, nb))


def same_start(a0: dict, a3: dict) -> bool:
    """Did A3's first call write exactly A0's text up to A0's first output block (or all of it, without one)?"""
    t0, first = a0["segments"][0]["text"], a3["segments"][0]
    if first.get("stop_reason") == STOP_CODE:
        return t0.startswith(first["text"]) and t0[len(first["text"]):].lstrip().startswith(STOP_CODE)
    return t0.rstrip() == first["text"].rstrip()


def runs_for(trajectory: dict, sandbox: Sandbox) -> list[dict]:
    history, out = [], []
    for code, invented in PAIR.findall(trajectory["model_text"] or ""):
        program = cumulative_program(history, code)
        result = sandbox.run(program)
        history.append((code, result.status))
        verdict = ("code fails" if result.status != "ok" else
                   "agrees" if agree(invented.strip(), result.observation) else "differs")
        out.append({"verdict": verdict, "status": result.status, "error_type": result.error_type})
    return out


def summarize(trajs: list[dict], linked: dict, sandbox: Sandbox, workers: int) -> dict:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda t: runs_for(t, sandbox), trajs))
    pairs = Counter(r["verdict"] for rs in results for r in rs)
    groups = {"no invented output": [], "all invented outputs agree": [], "an invented output is wrong": []}
    for t, rs in zip(trajs, results):
        if not rs:
            groups["no invented output"].append(t)
        elif all(r["verdict"] == "agrees" for r in rs):
            groups["all invented outputs agree"].append(t)
        else:
            groups["an invented output is wrong"].append(t)
    by_group = {}
    for name, ts in groups.items():
        a3 = [linked[(t["problem_id"], t["sample"])]["correct"] for t in ts if (t["problem_id"], t["sample"]) in linked]
        by_group[name] = {"trajectories": len(ts), "A0_right": statistics.fmean(t["correct"] for t in ts) if ts else None,
                          "A3_right_same_samples": statistics.fmean(a3) if a3 else None, "linked": len(a3)}
    same, n_linked = {}, 0
    for name, ts in groups.items():
        both = [(t, linked[(t["problem_id"], t["sample"])]) for t in ts if (t["problem_id"], t["sample"]) in linked]
        n_linked += len(both)
        kept = [(t, a) for t, a in both if same_start(t, a)]
        same[name] = {"trajectories": len(kept),
                      "A0_right": statistics.fmean(t["correct"] for t, _ in kept) if kept else None,
                      "A3_right": statistics.fmean(a["correct"] for _, a in kept) if kept else None}
    n_same = sum(g["trajectories"] for g in same.values())
    total = sum(pairs.values())
    return {"trajectories": len(trajs), "with_code": sum(bool(rs) for rs in results), "pairs": total,
            "verdicts": dict(pairs), "shares": {k: v / total for k, v in pairs.items()} if total else {},
            "failed_runs": dict(Counter(r["error_type"] or r["status"] for rs in results for r in rs
                                        if r["status"] != "ok").most_common(10)),
            "by_group": by_group,
            "same_start": {"linked": n_linked, "same": n_same, "share": n_same / n_linked if n_linked else None,
                           "by_group": same}}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dir", type=Path)
    p.add_argument("--python", required=True)
    p.add_argument("--isolation", choices=("bwrap", "process"), default="bwrap")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    sandbox = Sandbox(args.python, args.isolation)
    check = sandbox.self_test([str(args.out_dir.resolve()), str(CODE), str(Path.home())])
    if not check["secure"]:
        raise SystemExit("stopping: the sandbox is not secure: "
                         + ", ".join(k for k, v in check["checks"].items() if not v))
    report = {"exploratory": True, "sandbox": {"isolation": args.isolation, "versions": check["versions"]}}
    for env in ("math500", "codebait300"):
        load = lambda arm: [json.loads(line) for line in  # noqa: E731
                            (args.out_dir / f"{env}_{arm}.jsonl.traj.jsonl").open(encoding="utf-8")]
        a0, a3 = load("A0"), load("A3")
        linked = {(t["problem_id"], t["sample"]): t for t in a3}
        report[env] = summarize([t for t in a0 if t["sample"] != "greedy"], linked, sandbox, args.workers)
        print(f"{env}: {report[env]['pairs']} code blocks run", flush=True)
    text = json.dumps(report, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
