"""Rest of Day 1, step 1: the 198M MoE against the 64M dense model on the same pretraining and SFT slices, and
distillation into a small dense student in three arms with seed replicates.

Plan, definitions and predictions: lab notebook 2026-11-23 20:00 (agreed 20:04), as amended before the run after the
independent review of 2026-11-24 (seed replicates, cluster intervals, novel prompts, run checks).

Controls. Dense and MoE use the same slices, seed, micro-batching, accumulation and learning-rate schedule. The
distillation arms share the student's initialisation, data, order, schedule and steps for each seed; the teacher term
differs (alpha 0.5 with a teacher, 1.0 without; the no-teacher arm's cross-entropy weight is therefore 1.0 instead of
0.5, which AdamW's invariance to the loss scale makes minor). Held-out numbers come from scripts/eval_heldout.py. The
released teachers were trained by MiniMind on data that includes the held-out lines, so their cross-entropy is not a
held-out number, and the teacher arms see soft labels from teachers that saw those lines; the "novel" comparisons use
only conversations whose first prompt never opens a training conversation.

Every log and result must carry the run id of logs/moe_distill_run.json, or the analysis stops: it would mix runs.

Predictions (written before running):
  P1 MoE pretraining finishes with no nan or inf in its log, and its in-process reserved peak stays below 5,800 MiB.
  P2 The MoE's held-out pretraining cross-entropy is below the dense model's (descriptive when there is one run each).
  P3 The MoE's held-out SFT cross-entropy is below the dense model's (descriptive when there is one run each).
  P4 For each teacher, every student trained with it has lower held-out cross-entropy per token than every student
     trained without a teacher. With N seeds per arm, this ordering has probability 1/C(2N, N) if the teacher has no
     effect (N = 3: 1/20, a one-sided p of 0.05); with one seed it cannot support a claim.
     [Corrected 2026-11-24 after an external review; the prediction itself is unchanged: the arms share each seed's
     initialisation and data order, so the runs are paired and the chance under no effect is 1/2^N (N = 3: 1/8,
     one-sided), not 1/20. With 3 seeds the comparison is descriptive.]
  P5 The MoE-teacher students' mean held-out cross-entropy is below the dense-teacher students' (point estimate).
  P6 Saving a student in fp16 changes its held-out cross-entropy by less than 0.001 nats/token (first seed, each arm).
  P7 For every seed and each teacher, the teacher's KL to its own student is below its KL to the no-teacher student.

Usage (from MyModel/code):  python3 scripts/analyze_moe_distill.py
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

LOGS = Path(__file__).resolve().parents[2] / "logs"
MEMORY_MARGIN_MIB = 5800
TRAIN = re.compile(r"\((\d+)/(\d+)\), loss: (\S+?), logits_loss: (\S+?), aux_loss: (\S+?),")
DISTILL = re.compile(r"\((\d+)/(\d+)\), loss: (\S+?), ce: (\S+?), aux_loss: (\S+?), distill: (\S+?),")
WRAPPER_ID = re.compile(r"\[run_deterministic\] run_id=(\S*)")
PEAK = re.compile(r"\[run_deterministic\] peak_cuda_mib allocated=(\d+) reserved=(\d+)")


class MixedRuns(Exception):
    pass


def held(ok: bool) -> str:
    return "HELD" if ok else "DID NOT HOLD"


def log_rows(tag: str, pattern: re.Pattern, run_id: str) -> dict:
    """Parsed training log: rows of floats (nan and inf kept), finished, diverged, peak memory. Checks the run id."""
    path = LOGS / f"minimind_{tag}.log"
    if not path.exists():
        return {}
    text = path.read_text(errors="replace")
    ids = WRAPPER_ID.findall(text)
    if ids != [run_id]:
        raise MixedRuns(f"{path.name}: run id {ids} does not match {run_id}")
    rows = [tuple(float(x) for x in m) for m in pattern.findall(text)]
    peak = PEAK.search(text)
    return {"rows": rows, "finished": bool(rows) and rows[-1][0] == rows[-1][1],
            "diverged": any(not math.isfinite(v) for r in rows for v in r[2:]),
            "peak_reserved": int(peak.group(2)) if peak else None, "peak_allocated": int(peak.group(1)) if peak else None}


def gpu_minutes(tag: str) -> float | None:
    path = LOGS / f"minimind_{tag}_gpu.csv"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if len(rows) < 2:
        return None
    stamps = [datetime.strptime(r["timestamp"], "%Y/%m/%d %H:%M:%S.%f") for r in rows]
    return (stamps[-1] - stamps[0]).total_seconds() / 60


def result(name: str, run_id: str) -> dict:
    path = LOGS / f"{name}.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if data.get("provenance", {}).get("run_id") != run_id:
        raise MixedRuns(f"{path.name}: run id {data.get('provenance', {}).get('run_id')!r} does not match {run_id}")
    return data


def show(both: dict) -> str:
    c, s = both["cluster"], both["per_sequence"]
    return (f"{c['mean']:+.4f}  cluster 95% [{c['boot_lo']:+.4f}, {c['boot_hi']:+.4f}] ({c['clusters']} clusters), "
            f"per-sequence [{s['boot_lo']:+.4f}, {s['boot_hi']:+.4f}]")


def main() -> int:
    header = json.loads((LOGS / "moe_distill_run.json").read_text())
    run_id, seeds, pre_seeds = header["run_id"], header["distill_seeds"], header["pre_seeds"]
    print(f"Run {run_id}: commit {header['git_commit']}, {header['gpu']}, torch {header['torch']}; distillation seeds "
          f"{seeds}, pretraining/SFT seeds {pre_seeds}; pretraining {header['pretrain_micro_x_accum']}, "
          f"SFT {header['sft_micro_x_accum']} (micro-batch x accumulation, both models)")
    verdicts: dict[str, bool] = {}
    check = result("teacher_check", run_id)
    if check:
        m = check["models"]
        print(f"Teacher check (50 held-out conversations): MoE {m['teacher_moe']['ce_per_token']:.4f}, dense "
              f"{m['teacher_dense']['ce_per_token']:.4f} nats/token")

    print("\n1. Distillation: 512 x 8 dense student from scratch; arms x seeds")
    arms = ("moeT", "denseT", "noT")
    for s in seeds:
        for arm in arms:
            log = log_rows(f"distill_{arm}_s{s}", DISTILL, run_id)
            if log:
                last = log["rows"][-1]
                term = "weight 0, not used" if arm == "noT" else "in the loss"
                print(f"  {arm:<7} seed {s}: final training CE {last[3]:.4f}, distill term {last[5]:.4f} ({term}); "
                      f"finished {log['finished']}, diverged {log['diverged']}, peak reserved {log['peak_reserved']} MiB, "
                      f"{gpu_minutes(f'distill_{arm}_s{s}') or 0:.1f} min")
    dis = result("heldout_distill", run_id)
    if dis:
        print(f"  held-out: {dis['compared_sequences']} conversations compared ({dis['clusters']} clusters, "
              f"{dis['novel_sequences']} with a novel first prompt), {dis['sequences_truncated']} truncated at 340")
        ce = {name: r["ce_per_token"] for name, r in dis["models"].items()}
        for name in ("teacher_moe", "teacher_dense"):
            print(f"  {name:<22} {ce[name]:.4f} nats/token (not held-out for the teacher: see the caveat)")
        for arm in arms:
            values = [ce[f"student_{arm}_s{s}"] for s in seeds]
            print(f"  student {arm:<7} " + ", ".join(f"{v:.4f}" for v in values)
                  + f"  (mean {sum(values) / len(values):.4f})")
        for key, value in dis["kl"].items():
            print(f"  KL {key:<36} {value:.4f}")
        for label, table in (("all", dis["compare"]), ("novel", dis["compare_novel"])):
            for key, both in table.items():
                print(f"  [{label}] {key:<40} {show(both)}")
        n = len(seeds)
        # Arms share each seed's initialisation and data order, so the runs are paired by seed and only labels within a
        # seed are exchangeable under "no teacher effect": 2^n equally likely relabellings, and "all n pairs favour the
        # teacher" has chance 1/2^n (n = 3: 1/8 = 0.125), one-sided. The earlier 1/C(2n, n) (1/20) assumed all 2n runs
        # exchangeable, which pairing breaks (external review, corrected 2026-11-24). With n = 3 no ordering reaches 0.05,
        # so the comparison is descriptive.
        p_value = 1 / 2 ** n
        sep = {t: max(ce[f"student_{t}_s{s}"] for s in seeds) < min(ce[f"student_noT_s{s}"] for s in seeds)
               for t in ("moeT", "denseT")}
        for t, ok in sep.items():
            better = sum(ce[f"student_{t}_s{s}"] < ce[f"student_noT_s{s}"] for s in seeds)
            print(f"  separation, {t} students vs no-teacher students: {'complete' if ok else 'not complete'}; paired by "
                  f"seed, the {t} student is better in {better} of {n} seeds (chance of {n} of {n} with no effect: "
                  f"{p_value:.3f}, one-sided; descriptive)")
        verdicts["P4"] = all(sep.values()) and n >= 3
        mean = lambda arm: sum(ce[f"student_{arm}_s{s}"] for s in seeds) / n
        verdicts["P5"] = mean("moeT") < mean("denseT")
        first = seeds[0]
        verdicts["P6"] = all(abs(ce[f"student_{a}_s{first}_fp16"] - ce[f"student_{a}_s{first}"]) < 0.001 for a in arms)
        kl = dis["kl"]
        verdicts["P7"] = all(kl[f"teacher_{t} || student_{t}T_s{s}"] < kl[f"teacher_{t} || student_noT_s{s}"]
                             for t in ("moe", "dense") for s in seeds)

    single = len(pre_seeds) == 1
    for stage, label, pattern_name, key in (("pretrain", "2. Pretraining slice", "pretrain_det", "P2"),
                                            ("sft", "3. SFT slice", "sft_det", "P3")):
        print(f"\n{label}, dense vs MoE" + (" (one run each: descriptive, not a claim)" if single else ""))
        for s in pre_seeds:
            dense = log_rows(f"dense_{pattern_name}_s{s}", TRAIN, run_id)
            moe = log_rows(f"moe_{pattern_name}_s{s}", TRAIN, run_id)
            if dense and moe:
                by_fraction = {round(r[0] / r[1], 4): r for r in moe["rows"]}
                for r in dense["rows"]:
                    m = by_fraction.get(round(r[0] / r[1], 4))
                    if m and (round(r[0] / r[1] * 5) == r[0] / r[1] * 5 or r[0] == r[1]):
                        print(f"  seed {s}, {r[0] / r[1]:4.0%} of the slice: language-model loss dense {r[3]:.4f} | "
                              f"MoE {m[3]:.4f} (aux {m[4]:.4f})")
                for name, log in (("dense", dense), ("MoE", moe)):
                    print(f"  seed {s} {name}: finished {log['finished']}, diverged {log['diverged']}, peak reserved "
                          f"{log['peak_reserved']} MiB")
                if stage == "pretrain":
                    verdicts["P1"] = (moe["finished"] and not moe["diverged"] and moe["peak_reserved"] is not None
                                      and moe["peak_reserved"] < MEMORY_MARGIN_MIB)
            res = result(f"heldout_{pattern_name}_s{s}", run_id)
            if res:
                ce = {name: r["ce_per_token"] for name, r in res["models"].items()}
                print(f"  seed {s} held-out: dense {ce['dense']:.4f}, MoE {ce['moe']:.4f} nats/token; MoE - dense "
                      f"{show(res['compare']['moe - dense'])}")
                if res.get("compare_novel"):
                    print(f"  seed {s} held-out, novel first prompts: MoE - dense {show(res['compare_novel']['moe - dense'])}")
                verdicts[key] = ce["moe"] < ce["dense"]

    print("\nPredictions (written before running):")
    for key in ("P1", "P2", "P3", "P4", "P5", "P6", "P7"):
        note = " (descriptive)" if key in ("P2", "P3") and single else ""
        print(f"  {key}: " + (held(verdicts[key]) + note if key in verdicts else "not evaluated (missing results)"))
    return 0 if len(verdicts) == 7 else 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MixedRuns as err:
        print(f"STOP: {err}. The logs and results come from different runs; rerun or clear the stale files.")
        sys.exit(4)
