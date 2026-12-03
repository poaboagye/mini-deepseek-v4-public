"""Live monitoring of the run against the metrics reference ("Key Thresholds and Alerts", "Failure Modes and
Symptoms", "GPU-Level Metrics"; spec sections 7, 14 and 15).

One pass reads the latest outputs and prints one line per alarm, then a summary line. Run it in a loop for the whole
run (see the setup guide): `while sleep 120; do python -I code/scripts/run_monitor.py ...; done`.

Reads, all optional (a missing input is reported as "no data", never silently skipped):
  --runs DIR     the runs directory: each run's text log (RUN_DIR.log, the iteration and memory lines), and in its
                 RUN_DIR: step_stats.jsonl (GSPO's per-step summary), seq_stats/ (GSPO's per-answer statistics, read
                 with gspo_run_report.py), maxvio.jsonl (router_watch.py counts), eval_results.jsonl (evaluations)
  --gpu-csv FILE the nvidia-smi logger (RUNBOOK section 1)

Checks (the reference's threshold in brackets):
  every training run: loss spike (> 10x the median of the previous 50 logged losses; Megatron's own detector uses
    the first 100), NaN iterations (> 0), grad-norm spike (> 10x the running median), loss not decreasing (median of
    iterations 151-200 not below that of 1-50), peak allocated memory (> 70 GB: "leave headroom")
  MoE counts: MaxVio above 2 (pretraining's trigger for the activation dump), above 2x its first value in the stage
    (the reconciled rule for SFT and RL), and dead experts (an expert with 0 tokens in a pooled step)
  GSPO steps: reward std 0 (no signal), solve rate < 0.1 or > 0.8, mixed-group share < 30%, length collapse
    (median <= 2 tokens), length explosion (p99 at the 1,536-token stop for 5 steps running), reward hacking (over 10
    steps the mean reward rises while the solve rate falls)
  GSPO updates (gspo_run_report.py): 10-step mean KL > 0.1, clipping > 0.30 on mini-batches 2-4, first mini-batch's
    ratio not exactly 1, sampler-learner gap > 2x its level over the first 5 steps
  evaluations: greedy format compliance below 50% (the SFT -> RL gate), 80% (after SFT), 90% (during and after RL)
  GPUs: temperature > 83 C, uncorrected ECC errors > 0, power > 705 W (the 700 W cap plus the reading's 5 W)

Usage: python -I run_monitor.py --runs /workspace/runs --gpu-csv /workspace/gpu.csv [--json OUT] [--fail]
"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gspo_run_report  # noqa: E402

ITER = re.compile(r" iteration +(\d+)/ *\d+ \|(.*)")
FIELD = re.compile(r"([a-z][a-z /()]*?): +([-+0-9.eEnaif]+)")
MEMORY = re.compile(r"max allocated: ([0-9.]+)")
RL_CAP = 1536
FORMAT_LIMITS = (("gate", 0.5), ("after SFT", 0.8), ("during RL", 0.9))


def alarm(run: str, check: str, detail: str, severity: str = "ALERT") -> dict:
    return {"severity": severity, "run": run, "check": check, "detail": detail}


def parse_iterations(text: str) -> list[dict]:
    """The per-iteration log lines: iteration and every 'name: value' field (lm loss, grad norm, ...)."""
    rows = []
    for line in text.splitlines():
        m = ITER.search(line)
        if not m:
            continue
        row = {"iteration": int(m.group(1))}
        for name, value in FIELD.findall(m.group(2)):
            try:
                row[name.strip()] = float(value)
            except ValueError:
                pass
        rows.append(row)
    return rows


def training_checks(run: str, text: str) -> list[dict]:
    out = []
    rows = parse_iterations(text)
    losses = [(r["iteration"], r["lm loss"]) for r in rows if "lm loss" in r]
    for i, (it, loss) in enumerate(losses):
        if not math.isfinite(loss):
            out.append(alarm(run, "loss not finite", f"iteration {it}: {loss}"))
            continue
        prev = [x for _, x in losses[max(0, i - 50):i] if math.isfinite(x)]
        if len(prev) >= 10 and loss > 10 * statistics.median(prev) and statistics.median(prev) > 0:
            out.append(alarm(run, "loss spike > 10x", f"iteration {it}: {loss:.4g} vs median {statistics.median(prev):.4g}"))
    nan_its = max((r.get("number of nan iterations", 0) for r in rows), default=0)
    if nan_its > 0:
        out.append(alarm(run, "NaN iterations", f"{int(nan_its)} so far"))
    norms = [(r["iteration"], r["grad norm"]) for r in rows if "grad norm" in r]
    for i, (it, g) in enumerate(norms):
        prev = [x for _, x in norms[max(0, i - 50):i]]
        if len(prev) >= 10 and statistics.median(prev) > 0 and g > 10 * statistics.median(prev):
            out.append(alarm(run, "grad-norm spike > 10x", f"iteration {it}: {g:.4g} vs median {statistics.median(prev):.4g}"))
    by_it = dict(losses)
    early = [by_it[i] for i in range(1, 51) if i in by_it]
    later = [by_it[i] for i in range(151, 201) if i in by_it]
    if len(early) >= 25 and len(later) >= 25 and statistics.median(later) >= statistics.median(early):
        out.append(alarm(run, "loss not decreasing", f"median {statistics.median(early):.4g} (1-50) -> "
                                                     f"{statistics.median(later):.4g} (151-200)"))
    peaks = [float(x) / 1024 for x in MEMORY.findall(text)]
    if peaks and max(peaks) > 70:
        out.append(alarm(run, "peak allocated > 70 GB", f"{max(peaks):.1f} GB", "WARN"))
    return out


def maxvio_checks(run: str, rows: list[dict]) -> list[dict]:
    """MaxVio per layer and step from router_watch.py counts: the global batch's (pooled_captured_step, one row per
    layer and step, with --pool-ranks); without pooled rows (one GPU), each rank's own rows against that rank's
    first value. On the 8 x H100 pod the first version keyed the baseline by layer alone over the per-rank rows, so
    one rank's MaxVio was compared with another rank's first value ("0.527 vs 0.210" on a balanced run, 2026-11-26)."""
    out = []
    pooled = [r for r in rows if r.get("scope") == "pooled_captured_step"]
    steps = pooled or [r for r in rows if r.get("scope") == "rank_captured_step"]
    first: dict = {}
    for r in sorted(steps, key=lambda r: (r.get("step", 0), r.get("layer", 0), r.get("rank", 0))):
        key = (r.get("block"), r.get("layer"), None if pooled else r.get("rank"))
        v = r.get("maxvio")
        if v is None:
            continue
        first.setdefault(key, v)
        if v > 2:
            out.append(alarm(run, "MaxVio > 2", f"layer {r.get('layer')} step {r.get('step')}: {v:.3f}", "WARN"))
        if first[key] > 0 and v > 2 * first[key]:
            out.append(alarm(run, "MaxVio > 2x baseline", f"layer {r.get('layer')} step {r.get('step')}: {v:.3f} vs "
                                                          f"{first[key]:.3f} at the stage's first snapshot"))
        counts = r.get("counts")
        if counts and min(counts) == 0:
            out.append(alarm(run, "dead expert", f"layer {r.get('layer')} step {r.get('step')}: "
                                                 f"{sum(c == 0 for c in counts)} expert(s) with 0 tokens"))
    return out


def gspo_step_checks(run: str, steps: list[dict]) -> list[dict]:
    out = []
    for s in steps:
        tag = f"step {s.get('step')}"
        if s.get("reward_std") == 0:
            out.append(alarm(run, "reward std = 0", f"{tag}: no learning signal"))
        sr = s.get("solve_rate")
        if sr is not None and (sr < 0.1 or sr > 0.8):
            out.append(alarm(run, "solve rate outside 0.1-0.8", f"{tag}: {sr:.3f} (the curriculum should move)", "WARN"))
        mixed = s.get("mixed_group_share")
        if mixed is not None and mixed < 0.30:
            out.append(alarm(run, "mixed-group share < 30%", f"{tag}: {mixed:.3f}", "WARN"))
        if s.get("length_p50") is not None and s["length_p50"] <= 2:
            out.append(alarm(run, "length collapse", f"{tag}: median {s['length_p50']} tokens"))
    capped = [s for s in steps if (s.get("length_p99") or 0) >= RL_CAP - 64]
    if len(steps) >= 5 and all((s.get("length_p99") or 0) >= RL_CAP - 64 for s in steps[-5:]):
        out.append(alarm(run, "length explosion", f"p99 at the {RL_CAP}-token stop for the last 5 steps "
                                                  f"({len(capped)} steps in all)"))
    if len(steps) >= 10:
        last = steps[-10:]
        d_reward = (last[-1].get("reward_mean") or 0) - (last[0].get("reward_mean") or 0)
        d_solve = (last[-1].get("solve_rate") or 0) - (last[0].get("solve_rate") or 0)
        if d_reward > 0 and d_solve < 0:
            out.append(alarm(run, "reward hacking?", f"over 10 steps the mean reward rose {d_reward:+.3f} while the "
                                                     f"solve rate fell {d_solve:+.3f}", "WARN"))
    return out


def gspo_update_checks(run: str, rows: list[dict]) -> list[dict]:
    out = []
    records = gspo_run_report.report(rows)
    for r in records:
        for a in r["alarms"]:
            out.append(alarm(run, "GSPO update", f"step {r['step']}: {a}"))
    gaps = [r["gap_mean"] for r in records if r.get("gap_mean") is not None]
    if len(gaps) > 5:
        early = statistics.fmean(gaps[:5])
        if early > 0 and gaps[-1] > 2 * early:
            out.append(alarm(run, "mismatch drift", f"sampler-learner gap {gaps[-1]:.4f} > 2x its early level "
                                                    f"{early:.4f} (check kernels and precision)"))
    return out


def eval_checks(run: str, rows: list[dict]) -> list[dict]:
    out = []
    dev = [r for r in rows if r.get("env") == "curriculum" and r.get("greedy_format_ok") is not None]
    if not dev:
        return out
    share = sum(bool(r["greedy_format_ok"]) for r in dev) / len(dev)
    name = run.lower()
    limit = 0.9 if "gspo" in name else 0.8 if "sft" in name else None
    if share < 0.5:
        out.append(alarm(run, "format compliance < 50% (the SFT -> RL gate)", f"{share:.3f} over {len(dev)} answers"))
    elif limit is not None and share < limit:
        out.append(alarm(run, f"format compliance < {limit:.0%}", f"{share:.3f} over {len(dev)} answers", "WARN"))
    return out


def gpu_checks(path: Path) -> list[dict]:
    out = []
    with path.open(newline="") as f:
        reader = csv.reader(f, skipinitialspace=True)
        header = next(reader, None)
        if not header:
            return out
        cols = {name.split(" [")[0].strip(): i for i, name in enumerate(header)}
        worst: dict = {}
        for row in reader:
            if len(row) < len(header):
                continue
            gpu = row[cols.get("index", 1)].strip()

            def num(name):
                if name not in cols:
                    return None
                try:
                    return float(row[cols[name]].split()[0])
                except (ValueError, IndexError):
                    return None
            w = worst.setdefault(gpu, {"temp": 0.0, "power": 0.0, "ecc": 0.0})
            for key, name in (("temp", "temperature.gpu"), ("power", "power.draw"),
                              ("ecc", "ecc.errors.uncorrected.volatile.total")):
                v = num(name)
                if v is not None:
                    w[key] = max(w[key], v)
    for gpu, w in sorted(worst.items()):
        if w["temp"] > 83:
            out.append(alarm("gpu", "temperature > 83 C", f"GPU {gpu}: {w['temp']:.0f} C (throttling)"))
        if w["ecc"] > 0:
            out.append(alarm("gpu", "ECC errors > 0", f"GPU {gpu}: {w['ecc']:.0f} uncorrected (hardware fault)"))
        if w["power"] > 705:  # the 700 W cap plus nvidia-smi's +/- 5 W: a GPU at its cap reads ~701 W (rehearsal)
            out.append(alarm("gpu", "power > 705 W", f"GPU {gpu}: {w['power']:.0f} W", "WARN"))
    return out


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def monitor(runs: Path | None, gpu_csv: Path | None) -> tuple[list[dict], list[str]]:
    alarms, notes = [], []
    if runs is None or not runs.exists():
        notes.append("runs: no data")
    else:
        for log in sorted(runs.glob("*.log")):
            name = log.stem
            alarms += training_checks(name, log.read_text(encoding="utf-8", errors="replace"))
            run_dir = runs / name
            alarms += maxvio_checks(name, read_jsonl(run_dir / "maxvio.jsonl"))
            alarms += gspo_step_checks(name, read_jsonl(run_dir / "step_stats.jsonl"))
            seq = gspo_run_report.load_rows(run_dir) if (run_dir / "seq_stats").exists() else []
            if seq:
                alarms += gspo_update_checks(name, seq)
            alarms += eval_checks(name, read_jsonl(run_dir / "eval_results.jsonl"))
    if gpu_csv is None or not gpu_csv.exists():
        notes.append("gpu.csv: no data")
    else:
        alarms += gpu_checks(gpu_csv)
    return alarms, notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--gpu-csv", type=Path)
    ap.add_argument("--json", type=Path, help="write the alarms here too")
    ap.add_argument("--fail", action="store_true", help="exit 2 when there is an ALERT (WARN lines do not count)")
    args = ap.parse_args(argv)
    alarms, notes = monitor(args.runs, args.gpu_csv)
    for a in alarms:
        print(f"{a['severity']:5} {a['run']}: {a['check']}: {a['detail']}")
    for n in notes:
        print(f"NOTE  {n}")
    n_alert = sum(a["severity"] == "ALERT" for a in alarms)
    print(f"monitor: {n_alert} alerts, {len(alarms) - n_alert} warnings")
    if args.json:
        args.json.write_text(json.dumps({"alarms": alarms, "notes": notes}, indent=1), encoding="utf-8")
    return 2 if args.fail and n_alert else 0


if __name__ == "__main__":
    sys.exit(main())
