"""Report of Megatron runs against the metrics reference (pretraining/Metrics-and-Monitoring-Reference.md).

Reads, for each --run NAME=RUN_DIR (the runbook's /workspace/runs/<name>):
  RUN_DIR.log           Megatron's text log (the runbook's run() always tees it): every number TensorBoard does not
                        have, all of them when TensorBoard cannot be read, and the argument dump at its top
  RUN_DIR/run_meta.txt  common.sh's record: the command line (sequence length, batch, LR schedule, --save, profiled
                        steps), NPROC (the GPU count) and NCCL_P2P_DISABLE. Without it, the log's argument dump
  RUN_DIR/tb/           TensorBoard events, read with tensorboard's EventAccumulator when it is installed (on the
                        pod; the laptop venv has none, and then the log alone is used). Its full-precision values
                        win over the log's rounded ones; memory every iteration, max_attention_logit and moe/* are
                        only there
  RUN_DIR/maxvio.jsonl  router_watch.py counts (runbook B1-B5): MaxVio and dead experts
  --sizes               the iter_* directories under RUN_DIR/save, RUN_DIR/ckpt and the run's --save (apparent
                        size in GiB; the checkpoints exist only on the pod)
and --gpu-csv (the nvidia-smi logger of spec 1.7) and --nccl (nccl-tests' alltoall_perf output, repeatable).

The reference's rows it covers, by section (and spec 1.3, 1.5, 1.7, 7 and 12):
  Megatron flags: each flag set or not, and whether its output is there; the weights' norm (first, last) and the
    max attention logit (final, max).
  Training metrics: loss (final, best), validation loss and perplexity, gradient norm (median, max, spikes above 10x
    the median of the 50 values before), gradient zeros (max), LR (first, last, checked against the schedule the
    arguments define), tokens processed (consumed samples x sequence length, against the target).
  Throughput and efficiency: step time (median; the mean also counts the manual-GC steps), TFLOP/s per GPU (median)
    and tokens/s (cluster, per GPU) over the iterations left after the first --skip of each launch and the profiled
    ones; MFU two ways: Megatron's TFLOP/s / peak (its model FLOPs: 3 x forward, attention and logits included, no
    recompute) and 6 x P_active x tokens/s / (GPUs x peak) (spec 1.3: attention left out); MoE / dense ratios.
  GPU-level: per GPU utilization (mean, p5), temperature, power, memory used and ECC errors (max), over the file and
    over each run's iterations (the log's clock, the same container's as nvidia-smi's); Megatron's peak allocated
    and reserved memory (Megatron prints data-parallel rank 0 only), the latter as a share of the 80 GiB HBM.
  Memory model: Megatron's theoretical footprint beside the measured state and peak; checkpoint saves (count, the
    save-checkpoint timer's max across ranks, size).
  Balancing study: the arms' table (loss, TFLOP/s, step time, peak memory, MaxVio, dead experts), the load-balance
    gap (v4router vs forced_even), the overlap rule (kept only if faster and it fits: every iteration run and peak
    allocated < 70 GiB), dense vs MoE loss at the same iterations, and spec 7's pre-registered checks.
  SFT training metrics: gradient norm against the clip, the LR schedule, and tokens/s, step time and peak memory
    against pretraining.
  NVLink-off comparison: TFLOP/s, MFU and step time against v4router, the recorded NCCL_P2P_DISABLE, and
    nccl-tests' busbw with P2P on and off.
  Pre-training infrastructure checks: NCCL busbw by size and #wrong = 0; the GPU count.
  Key thresholds and alerts: every alarm of the sections above, with GPU temperature > 83 C, ECC errors > 0,
    power > 700 W, MaxVio (> 2 in pretraining, > 2x the stage's first value in SFT and RL) and dead experts.
Not here: communication fraction, AllToAll and AllGather time (the profiler's); GPU health, disk and data
integrity (pod_setup_report.txt).

Prints the report as Markdown; --json OUT also writes everything as one JSON object (with each run's per-iteration
series, for plots). A missing input is reported as "not recorded", never skipped. Comparisons use the runs' names:
dense, forced_even, aux, v4router, nvlink_off, overlap, pretrain (the main run) and sft.

Usage: python -I run_report.py --run NAME=RUN_DIR [--run ...] [--gpu-csv gpu.csv] [--nccl FILE ...] [--sizes]
         [--skip 10] [--seq-length 4096] [--gpus 8] [--p-active 1.22e9] [--peak-tflops 989.4] [--json OUT]
"""

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PEAK_TFLOPS = 989.4            # H100 SXM dense BF16, per GPU (spec 1.3 writes 989.5)
P_ACTIVE = 1.22e9              # active parameters per token (spec 0)
SEQ_LENGTH, GPUS, SKIP = 4096, 8, 10   # the first two only when neither run_meta.txt nor the log records them
SPIKE_FACTOR, SPIKE_WINDOW, SPIKE_MIN = 10.0, 50, 5
TEMP_LIMIT_C, POWER_LIMIT_W = 83.0, 700.0
PEAK_ALLOCATED_GIB = 70.0      # reference, GPU-level: peak allocated < 70 GB (leave headroom)
HBM_GIB = 80.0                 # H100 SXM; the reference's HBM target is 70-90% of it
MAXVIO_ABS, MAXVIO_REL = 2.0, 2.0
ABORT_TOLERANCE = 0.2          # spec 7, check 2 after the balancing study
LR_TOLERANCE = 1e-3            # |logged - expected| / --lr; the log prints the LR to 7 digits
DENSE, MAIN, SFT = "dense", "pretrain", "sft"
ARMS = ("forced_even", "aux", "v4router", "nvlink_off", "overlap")
NOT_RECORDED = "not recorded"
TS_FORMAT = "%Y-%m-%d %H:%M:%S.%f"

NUM = re.compile(r"[-+]?(?:nan|inf|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", re.IGNORECASE)
TS = r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+"
ITER_RE = re.compile(rf"(?:\[(?P<ts>{TS})\] )?iteration\s+(?P<it>\d+)/\s*(?P<total>\d+) \|(?P<rest>.*)")
VALID_RE = re.compile(r"validation(?P<suffix>\S*) loss at iteration (?P<it>\d+)(?P<label>[^|]*)\|(?P<rest>.*)")
MEM_RE = re.compile(r"\[Rank (?P<rank>\d+)\] \((?P<label>[^)]*)\) memory \(MB\) \| allocated: (?P<a>[\d.]+) \| "
                    r"max allocated: (?P<ma>[\d.]+) \| reserved: (?P<r>[\d.]+) \| max reserved: (?P<mr>[\d.]+)")
THEORY_RE = re.compile(r"Theoretical memory footprints: weight and optimizer=(?P<wo>[\d.]+) MB, "
                       r"activation=(?P<act>[\d.]+) MB, total=(?P<tot>[\d.]+) MB")
PARAMS_RE = re.compile(r"^Total number of (?P<active>active )?parameters in billions: (?P<v>[\d.]+)")
SAVED_RE = re.compile(r"successfully saved checkpoint from iteration\s+(?P<it>\d+) to (?P<dir>\S+)")
LOADED_RE = re.compile(r"successfully loaded checkpoint from (?P<dir>\S+) .*at iteration (?P<it>\d+)")
TIMER_RE = re.compile(r"^\s*(?P<name>save-checkpoint|load-checkpoint) \.+: \(?(?P<a>[\d.]+)(?:, (?P<b>[\d.]+))?")
END_RE = re.compile(rf"\[(?P<what>exiting program[^\]]*|after training is done)\] datetime: (?P<ts>{TS})")
RERUN_RE = re.compile(r"Unexpected result .*\(message='(?P<msg>[^']*)'\)")
DUMP_RE = re.compile(r"^  (?P<name>\w+) \.+ (?P<value>.*)$")

# Canonical per-iteration series: the key in the log's iteration line, and the TensorBoard tag with its scale.
LOG_KEYS = {"loss": "lm loss", "grad_norm": "grad norm", "num_zeros": "num zeros", "params_norm": "params norm",
            "lr": "learning rate", "batch": "global batch size", "step_ms": "elapsed time per iteration (ms)",
            "tflops": "throughput per GPU (TFLOP/s/GPU)", "consumed": "consumed samples",
            "nan_iterations": "number of nan iterations", "skipped_iterations": "number of skipped iterations"}
TB_TAGS = {"loss": ("lm loss", 1.0), "grad_norm": ("grad-norm", 1.0), "num_zeros": ("num-zeros", 1.0),
           "params_norm": ("params-norm", 1.0), "lr": ("learning-rate", 1.0), "batch": ("batch-size", 1.0),
           "step_ms": ("iteration-time", 1000.0), "tflops": ("throughput", 1.0),
           "mem_max_allocated_mib": ("mem-max-allocated-bytes", 2.0 ** -20),
           "mem_reserved_mib": ("mem-reserved-bytes", 2.0 ** -20), "max_attention_logit": ("max_attention_logit", 1.0)}


def _tb_has(prefix: str):
    """A check that TensorBoard has a tag starting with prefix (None when TensorBoard was not read)."""
    return lambda facts: None if facts["tb_tags"] is None else any(t.startswith(prefix) for t in facts["tb_tags"])


# The reference's "Megatron Flags", with --log-timers-to-tensorboard and --log-memory-interval (common.sh, 2026-11-26:
# TFLOP/s in TensorBoard, peak reserved in the log) and --log-memory-to-tensorboard, and the output each leaves: a
# check on the run's facts, or None when only the flag itself can be checked.
FLAGS = (("--log-throughput", lambda facts: "tflops" in facts["log_series"]),
         ("--log-params-norm", lambda facts: "params_norm" in facts["log_series"]),
         ("--log-num-zeros-in-grad", lambda facts: "num_zeros" in facts["log_series"]),
         ("--moe-per-layer-logging", _tb_has("moe/")),
         ("--save-tokens-per-expert-interval", lambda facts: facts["counts_files"] > 0),
         ("--moe-router-topk-scaling-factor", None), ("--check-for-spiky-loss", None),
         ("--check-for-large-grads", None), ("--log-max-attention-logit", _tb_has("max_attention_logit")),
         ("--rerun-mode", None), ("--reset-attention-mask", None), ("--reset-position-ids", None),
         ("--tensorboard-dir", lambda facts: facts["tb_files"] > 0),
         ("--wandb-project", None), ("--wandb-exp-name", None), ("--wandb-save-dir", None),
         ("--profile", lambda facts: facts["profile_files"] > 0),
         ("--log-timers-to-tensorboard", _tb_has("throughput")),
         ("--log-memory-interval", lambda facts: facts["memory_after_2"]),
         ("--log-memory-to-tensorboard", _tb_has("mem-")))
MOE_FLAGS = {"--moe-per-layer-logging", "--save-tokens-per-expert-interval", "--moe-router-topk-scaling-factor"}


def number(text: str) -> float | None:
    """The first number in text (Megatron's nan and inf included), or None."""
    m = NUM.search(text)
    return float(m.group()) if m else None


def quantile(values, q: float) -> float | None:
    """The q-quantile of the finite values by linear interpolation (None for none)."""
    v = sorted(x for x in values if x is not None and math.isfinite(x))
    if not v:
        return None
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def fmean(values) -> float | None:
    v = [x for x in values if x is not None and math.isfinite(x)]
    return statistics.fmean(v) if v else None


def ratio(a, b) -> float | None:
    return a / b if a is not None and b else None


def dig(d, *path):
    """d[path[0]][path[1]]..., or None where a level is missing."""
    for key in path:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


# ---------------------------------------------------------------------------------------------- the arguments
def parse_meta(text: str) -> dict:
    """run_meta.txt (common.sh's record_run): its 'key: value' lines, the env line's variables and the arguments."""
    fields, args, in_args = {}, [], False
    for line in text.splitlines():
        if in_args and line.startswith("  "):
            args.append(line[2:])
            continue
        in_args = line.strip() == "args:"
        key, sep, value = line.partition(": ")
        if sep:
            fields[key.strip()] = value.strip()
    m = re.match(r"NCCL_P2P_DISABLE=(\S*) NPROC=(\S*) LAUNCH_PREFIX=(.*)$", fields.get("env", ""))
    env = {"NCCL_P2P_DISABLE": m.group(1), "NPROC": m.group(2), "LAUNCH_PREFIX": m.group(3).strip()} if m else {}
    return {"script": (fields.get("script") or "").split(" ")[0] or None, "entry": fields.get("entry"),
            "megatron_commit": fields.get("megatron_commit"), "started_utc": fields.get("started_utc"),
            "env": env, "args": args}


class RunArgs:
    """A run's arguments: the command line run_meta.txt records (argparse keeps a flag's last value) first, then the
    argument dump at the top of Megatron's log (every argument's effective value, defaults included)."""

    def __init__(self, cli: list[str] | None = None, dump: dict | None = None):
        self.cli, self.dump = cli, dump or {}

    @staticmethod
    def dest(flag: str) -> str:
        return flag.lstrip("-").replace("-", "_")

    def value(self, flag: str, default=None):
        value = None
        for i, a in enumerate(self.cli or []):
            if a == flag and i + 1 < len(self.cli) and not self.cli[i + 1].startswith("--"):
                value = self.cli[i + 1]
            elif a.startswith(flag + "="):
                value = a.split("=", 1)[1]
        if value is None and self.dump.get(self.dest(flag)) not in (None, "None"):
            value = self.dump[self.dest(flag)]
        return default if value is None else value

    def num(self, flag: str, default=None) -> float | None:
        try:
            return float(self.value(flag))
        except (TypeError, ValueError):
            return default

    def has(self, flag: str) -> bool:
        """Set on the command line (or, with no run_meta.txt, a value other than None or False in the dump)."""
        if self.cli is not None:
            return any(a == flag or a.startswith(flag + "=") for a in self.cli)
        return self.dump.get(self.dest(flag)) not in (None, "None", "False", "")


# ---------------------------------------------------------------------------------------------- the text log
def parse_iteration(m: re.Match) -> dict:
    """One iteration line: its 'key: value' fields, the first number of each (consumed samples: 16/ 634880 -> 16)."""
    rec = {"iteration": int(m["it"]), "train_iters": int(m["total"]), "ts": m["ts"]}
    for segment in m["rest"].split("|"):
        key, sep, value = segment.partition(":")
        if sep:
            rec[key.strip()] = number(value)
    return rec


def parse_log(text: str) -> dict:
    """Everything this report reads from Megatron's text log."""
    out = {"args": {}, "iters": [], "valid": [], "memory": [], "theoretical": None, "params_b": None,
           "active_params_b": None, "saves": [], "loads": [], "end": None, "rerun": Counter(),
           "tracebacks": 0, "tracebacks_after_end": 0}
    in_dump = False
    for line in text.splitlines():
        if "---- arguments ----" in line or "---- end of arguments ----" in line:
            in_dump = "end of" not in line
        elif in_dump:
            if m := DUMP_RE.match(line):
                out["args"][m["name"]] = m["value"].strip()
        elif m := ITER_RE.search(line):
            out["iters"].append(parse_iteration(m))
        elif m := VALID_RE.search(line):
            if "test set" in m["label"]:
                continue
            losses = {}
            for segment in m["rest"].split("|"):
                key, sep, value = segment.partition(":")
                if sep and key.strip().endswith(" value"):
                    losses[key.strip()[:-len(" value")]] = number(value)
            out["valid"].append({"iteration": int(m["it"]), "loss": losses.get("lm loss"), "set": m["suffix"] or None,
                                 "end_of_training": "validation set" in m["label"], "source": "log"})
        elif m := MEM_RE.search(line):
            after = re.fullmatch(r"after (\d+) iterations", m["label"])
            out["memory"].append({"label": m["label"], "iteration": int(after.group(1)) if after else None,
                                  "allocated": float(m["a"]), "max_allocated": float(m["ma"]),
                                  "reserved": float(m["r"]), "max_reserved": float(m["mr"])})
        elif m := THEORY_RE.search(line):
            out["theoretical"] = {"weight_and_optimizer_mib": float(m["wo"]), "activation_mib": float(m["act"]),
                                  "total_mib": float(m["tot"])}
        elif m := PARAMS_RE.search(line):
            out["active_params_b" if m["active"] else "params_b"] = float(m["v"])
        elif m := SAVED_RE.search(line):
            out["saves"].append({"iteration": int(m["it"]), "dir": m["dir"], "time_ms": None})
        elif m := LOADED_RE.search(line):
            out["loads"].append({"iteration": int(m["it"]), "dir": m["dir"], "time_ms": None})
        elif m := TIMER_RE.match(line):
            # The timer follows its save or load message; a load timer with no message loaded nothing.
            records = out["saves"] if m["name"] == "save-checkpoint" else out["loads"]
            if records and records[-1]["time_ms"] is None:
                records[-1]["time_ms"] = float(m["b"] or m["a"])  # the max across ranks
            elif m["name"] == "save-checkpoint":
                records.append({"iteration": None, "dir": None, "time_ms": float(m["b"] or m["a"])})
        elif m := END_RE.search(line):
            out["end"] = m["what"]
        elif m := RERUN_RE.search(line):
            out["rerun"][m["msg"]] += 1
        elif line.startswith("Traceback (most recent call last)"):
            out["tracebacks_after_end" if out["end"] else "tracebacks"] += 1
    return out


# ---------------------------------------------------------------------------------------------- TensorBoard
def load_tb(tb_dir: Path) -> tuple[dict | None, str]:
    """Every scalar series in tb_dir as {tag: {step: value}}, and how it went ('read', or why not)."""
    if not tb_dir.is_dir() or not any(tb_dir.glob("events.out.tfevents.*")):
        return None, "no event files"
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        return None, "tensorboard is not installed, the log is used"
    try:
        acc = event_accumulator.EventAccumulator(str(tb_dir), size_guidance={event_accumulator.SCALARS: 0})
        acc.Reload()
        tags = acc.Tags().get(event_accumulator.SCALARS, [])
        return {tag: {e.step: e.value for e in acc.Scalars(tag)} for tag in tags}, "read"
    except Exception as exc:  # a damaged event file must not stop the report: the log is still there
        return None, f"unreadable ({type(exc).__name__}: {exc}), the log is used"


def merge_series(iters: list[dict], tb: dict | None) -> tuple[dict, dict]:
    """Per-iteration series {name: {iteration: value}}: the log's values, overwritten by TensorBoard's where it has
    one (full float32 precision; the log rounds), and each name's source."""
    series, sources = {}, {}
    for name in sorted(set(LOG_KEYS) | set(TB_TAGS)):
        values, src = {}, []
        if name in LOG_KEYS:
            values = {r["iteration"]: r[LOG_KEYS[name]] for r in iters if r.get(LOG_KEYS[name]) is not None}
            src += ["log"] if values else []
        if tb and name in TB_TAGS and TB_TAGS[name][0] in tb:
            tag, scale = TB_TAGS[name]
            values.update({int(step): v * scale for step, v in tb[tag].items()})
            src.append("tb")
        if values:
            series[name] = dict(sorted(values.items()))
            sources[name] = "+".join(src)
    return series, sources


def merge_validation(log_valid: list[dict], tb: dict | None) -> list[dict]:
    """The log's validation losses, plus TensorBoard's at iterations the log lacks (a log overwritten by a resume),
    each with its perplexity exp(loss)."""
    out = list(log_valid)
    seen = {v["iteration"] for v in log_valid}
    for step, value in sorted(((tb or {}).get("lm loss validation") or {}).items()):
        if step not in seen:
            out.append({"iteration": int(step), "loss": value, "set": None, "end_of_training": False, "source": "tb"})
    for v in out:
        v["ppl"] = math.exp(min(v["loss"], 700.0)) if v["loss"] is not None and math.isfinite(v["loss"]) else None
    return sorted(out, key=lambda v: (v["iteration"], v["end_of_training"]))


# ---------------------------------------------------------------------------------------------- metrics of one run
def spikes(values: dict, factor=SPIKE_FACTOR, window=SPIKE_WINDOW, min_prior=SPIKE_MIN) -> list[int]:
    """Iterations whose value is above factor x the median of the (up to) window values before it."""
    items = sorted(values.items())
    out = []
    for k, (it, v) in enumerate(items):
        prior = [x for _, x in items[max(0, k - window):k] if math.isfinite(x)]
        if len(prior) >= min_prior and math.isfinite(v) and v > factor * statistics.median(prior):
            out.append(it)
    return out


def expected_lr(args: RunArgs, consumed: float) -> float | None:
    """The learning rate Megatron's scheduler gives after `consumed` samples, from the run's arguments
    (megatron/core/optimizer_param_scheduler.py get_lr; training.py get_optimizer_param_scheduler)."""
    lr, gbs = args.num("--lr"), args.num("--global-batch-size")
    if lr is None:
        return None
    min_lr, init = args.num("--min-lr", 0.0), args.num("--lr-warmup-init", 0.0)
    style = args.value("--lr-decay-style", "linear")
    wsd_style = args.value("--lr-wsd-decay-style", "exponential")
    fraction = args.num("--lr-warmup-fraction")
    if args.num("--train-iters") and gbs:
        decay = (args.num("--lr-decay-iters") or args.num("--train-iters")) * gbs
        wsd = args.num("--lr-wsd-decay-iters")
        wsd = wsd * gbs if wsd is not None else None
        warmup = fraction * decay if fraction is not None else args.num("--lr-warmup-iters", 0.0) * gbs
    elif args.num("--train-samples"):
        decay = args.num("--lr-decay-samples") or args.num("--train-samples")
        wsd = args.num("--lr-wsd-decay-samples")
        warmup = fraction * decay if fraction is not None else args.num("--lr-warmup-samples", 0.0)
    else:
        return None
    if warmup > 0 and consumed <= warmup:
        return init + (lr - init) * consumed / warmup
    if style == "constant":
        return lr
    if consumed > decay:
        return min_lr
    if style == "inverse-square-root":
        return max(min_lr, lr * max(warmup, 1) ** 0.5 / max(consumed, 1) ** 0.5)
    progress = (consumed - warmup) / (decay - warmup)
    if style == "linear":
        coeff = 1.0 - progress
    elif style == "cosine":
        coeff = 0.5 * (math.cos(math.pi * progress) + 1.0)
    elif style == "WSD" and wsd:
        r = max(0.0, (consumed - (decay - wsd)) / wsd)
        anneal = {"linear": 1.0 - r, "cosine": 0.5 * (math.cos(math.pi * r) + 1.0), "exponential": 2.0 * 0.5 ** r - 1.0,
                  "minus_sqrt": 1.0 - math.sqrt(r)}
        if wsd_style not in anneal:
            return None
        coeff = 1.0 if r == 0 else anneal[wsd_style]
    else:
        return None
    return min_lr + coeff * (lr - min_lr)


def lr_check(args: RunArgs, lr: dict, consumed: dict) -> dict:
    """The logged LR against expected_lr at every iteration with both, as max |logged - expected| / --lr."""
    peak = args.num("--lr")
    pairs = [(it, v, expected_lr(args, consumed[it])) for it, v in lr.items() if it in consumed]
    pairs = [(it, v, e) for it, v, e in pairs if e is not None]
    if not pairs or not peak:
        return {"checked": 0, "max_rel_error": None, "worst": None}
    worst = max(pairs, key=lambda p: abs(p[1] - p[2]))
    return {"checked": len(pairs), "max_rel_error": abs(worst[1] - worst[2]) / peak,
            "worst": {"iteration": worst[0], "logged": worst[1], "expected": worst[2]}}


def profiled_iterations(args: RunArgs) -> set[int]:
    """The logged iterations the profiler slows: --profile-step-start to --profile-step-end + 1 (the PyTorch profiler
    writes its trace in the step after its last; training.py L4965-5050). Megatron's defaults are 10 and 12."""
    if not args.has("--profile"):
        return set()
    start = int(args.num("--profile-step-start", 10))
    return set(range(start, int(args.num("--profile-step-end", 12)) + 2))


def throughput_window(iterations, skip: int, starts, excluded) -> list[int]:
    """The iterations the throughput statistics use: not among the first `skip` of a launch (starts: each launch's
    first iteration) and not excluded (the profiled ones)."""
    return [it for it in sorted(iterations) if it not in excluded and not any(s <= it < s + skip for s in starts)]


def throughput(series: dict, window: list[int], gpus: int, seq_length: int, p_active: float, peak: float) -> dict:
    """Median step time and TFLOP/s over the window, tokens/s from the median step time, and the two MFUs."""
    pick = lambda name: [series.get(name, {}).get(i) for i in window]  # noqa: E731
    step_ms, tflops, batch = quantile(pick("step_ms"), 0.5), quantile(pick("tflops"), 0.5), quantile(pick("batch"), 0.5)
    tokens = batch * seq_length / (step_ms / 1000.0) if batch and step_ms else None
    return {"gpus": gpus, "seq_length": seq_length, "global_batch": batch, "p_active": p_active, "peak_tflops": peak,
            "step_ms_median": step_ms, "step_ms_mean": fmean(pick("step_ms")), "tflops_median": tflops,
            "tokens_per_s": tokens, "tokens_per_s_per_gpu": ratio(tokens, gpus),
            "mfu_megatron": ratio(tflops, peak),
            "mfu_6p": 6.0 * p_active * tokens / (gpus * peak * 1e12) if tokens and gpus else None}


def memory(parsed: dict, series: dict) -> dict:
    """Peak allocated (the log's memory lines and TensorBoard's every-iteration peak), peak reserved (the log only:
    TensorBoard has the current value), the persistent state (allocated after the last reported iteration: weights,
    gradients and optimizer state), and Megatron's theoretical estimate."""
    lines = parsed["memory"]
    log_alloc = max((m["max_allocated"] for m in lines), default=None)
    tb_alloc = max(series.get("mem_max_allocated_mib", {}).values(), default=None)
    after = [m for m in lines if m["iteration"] is not None]
    return {"peak_allocated_mib": max([x for x in (log_alloc, tb_alloc) if x is not None], default=None),
            "peak_allocated_source": "+".join(s for s, x in (("log", log_alloc), ("tb", tb_alloc)) if x is not None),
            "peak_reserved_mib": max((m["max_reserved"] for m in lines), default=None),
            "tb_reserved_max_mib": max(series.get("mem_reserved_mib", {}).values(), default=None),
            "state_mib": after[-1]["allocated"] if after else None,
            "state_after_iteration": after[-1]["iteration"] if after else None,
            "theoretical": parsed["theoretical"], "params_b": parsed["params_b"],
            "active_params_b": parsed["active_params_b"], "memory_lines": len(lines)}


def dir_bytes(path: Path) -> int:
    """Apparent size of the files under path (symbolic links not followed)."""
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def checkpoint_dirs(run_dir: Path, args: RunArgs) -> list[Path]:
    """RUN_DIR/save (the study arms), RUN_DIR/ckpt (CKPT's default) and the run's --save: those that exist."""
    out, seen = [], set()
    for d in [run_dir / "save", run_dir / "ckpt"] + ([Path(args.value("--save"))] if args.value("--save") else []):
        if d.is_dir() and d.resolve() not in seen:
            seen.add(d.resolve())
            out.append(d)
    return out


def checkpoint_sizes(dirs: list[Path]) -> list[dict]:
    return [{"path": str(p), "gib": dir_bytes(p) / 2 ** 30} for d in dirs for p in sorted(d.glob("iter_*"))
            if p.is_dir()]


def layer_name(row: dict) -> str:
    block, mtp = row.get("block", "decoder"), row.get("mtp_idx")
    return str(row.get("layer")) if block == "decoder" and mtp is None else f"{block}{mtp or ''}:{row.get('layer')}"


def maxvio_summary(rows: list[dict], stage: str) -> dict:
    """MaxVio per layer at each counts snapshot, from router_watch.py counts rows: the pooled rows (every expert of
    a layer) when present, else each rank's own (on one GPU these hold every expert too); final and max, the dead
    experts (0 tokens), and spec 15's rule: > 2 at the last snapshot in pretraining, > 2x the layer's first value
    in SFT and RL."""
    scope = next((s for s in ("pooled_captured_step", "rank_captured_step") if any(r.get("scope") == s for r in rows)),
                 None)
    if scope is None:
        return {"scope": None, "note": "no pooled_captured_step or rank_captured_step rows", "alarms": []}
    selected = [r for r in rows if r.get("scope") == scope and r.get("maxvio") is not None]
    per_rank = scope == "rank_captured_step" and len({r.get("rank") for r in selected}) > 1
    by_step = defaultdict(dict)
    for r in selected:
        key = f"{layer_name(r)}/rank{r.get('rank')}" if per_rank else layer_name(r)
        by_step[r["step"]][key] = (r["maxvio"], r.get("counts") or [])
    steps = sorted(by_step)
    first, last = by_step[steps[0]], by_step[steps[-1]]
    peak = max(((v, step, k) for step in steps for k, (v, _) in by_step[step].items()), key=lambda t: t[0])
    dead = [{"step": step, "layer": k, "dead": sum(c == 0 for c in counts)}
            for step in steps for k, (_, counts) in by_step[step].items()]
    out = {"scope": scope, "per_rank_local": per_rank, "steps": steps, "final": max(v for v, _ in last.values()),
           "final_step": steps[-1], "final_by_layer": {k: v for k, (v, _) in sorted(last.items())},
           "max": peak[0], "max_step": peak[1], "max_layer": peak[2],
           "dead_final": sum(d["dead"] for d in dead if d["step"] == steps[-1]),
           "dead_any": [d for d in dead if d["dead"]], "baseline": {k: v for k, (v, _) in sorted(first.items())}}
    if stage == "pretrain":
        out["rule"] = f"> {MAXVIO_ABS:g} at the last snapshot (pretraining)"
        out["alarms"] = [f"MaxVio {v:.3f} > {MAXVIO_ABS:g} on layer {k} at step {steps[-1]}"
                         for k, (v, _) in sorted(last.items()) if v > MAXVIO_ABS]
    else:
        out["rule"] = f"> {MAXVIO_REL:g}x the layer's value at the first snapshot ({stage})"
        out["alarms"] = [f"MaxVio {v:.3f} > {MAXVIO_REL:g}x its first value {first[k][0]:.3f} on layer {k} at step {s}"
                         for s in steps[1:] for k, (v, _) in sorted(by_step[s].items())
                         if k in first and first[k][0] and v > MAXVIO_REL * first[k][0]]
    if out["dead_any"]:
        d = out["dead_any"][0]
        out["alarms"].append(f"dead experts (0 tokens) in {len(out['dead_any'])} layer snapshot(s), first at step "
                             f"{d['step']} on layer {d['layer']}: {d['dead']} expert(s)")
    return out


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return [r for r in rows if isinstance(r, dict)]


def stage_of(name: str, meta: dict | None, args: RunArgs) -> str:
    """rl (train_rl.py, --perform-rl-step, or named gspo*/cal_*), sft (sft*.sh or named sft*) or pretrain."""
    if ((meta or {}).get("entry") or "").endswith("train_rl.py") or args.has("--perform-rl-step") \
            or name.startswith(("gspo", "cal_")):
        return "rl"
    return "sft" if ((meta or {}).get("script") or "").startswith("sft") or name.startswith(SFT) else "pretrain"


def run_flags(args: RunArgs, facts: dict, is_moe: bool) -> dict:
    """The reference's flags: set or not, and for each set one whether its output was found."""
    out = {"seen": [], "not_seen": [], "not_checked": [], "set": [], "not_set": [], "not_applicable": [],
           "source": "run_meta.txt" if args.cli is not None else "the log's argument dump" if args.dump else None}
    if out["source"] is None:
        return out
    for flag, check in FLAGS:
        if flag in MOE_FLAGS and not is_moe:
            out["not_applicable"].append(flag)
        elif not args.has(flag):
            out["not_set"].append(flag)
        elif check is None:
            out["set"].append(flag)
        else:
            seen = check(facts)
            out["not_checked" if seen is None else "seen" if seen else "not_seen"].append(flag)
    return out


def summarize_run(name: str, run_dir: Path, opts) -> dict:
    """Every per-run metric of the report (opts: skip, seq_length, gpus, p_active, peak_tflops, sizes)."""
    run_dir = Path(run_dir)
    log_path = run_dir.parent / (run_dir.name + ".log")
    meta_path, maxvio_path, tb_dir = run_dir / "run_meta.txt", run_dir / "maxvio.jsonl", run_dir / "tb"
    meta = parse_meta(meta_path.read_text(encoding="utf-8", errors="replace")) if meta_path.is_file() else None
    parsed = parse_log(log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else "")
    args = RunArgs(meta["args"] if meta else None, parsed["args"])
    tb, tb_note = load_tb(tb_dir)
    series, sources = merge_series(parsed["iters"], tb)
    stage = stage_of(name, meta, args)
    is_moe = args.value("--num-experts") is not None or any("load_balancing_loss" in k for r in parsed["iters"]
                                                            for k in r)
    tb_files = len(list(tb_dir.glob("events.out.tfevents.*"))) if tb_dir.is_dir() else 0
    missing = [what for what, ok in (("run directory", run_dir.is_dir()), ("log", log_path.is_file()),
                                     ("run_meta.txt", meta is not None), ("TensorBoard events", tb_files > 0),
                                     ("maxvio.jsonl", maxvio_path.is_file() or not is_moe)) if not ok]
    loss, gn = series.get("loss", {}), series.get("grad_norm", {})
    its = sorted(loss)  # Megatron prints no loss for a NaN iteration: the iteration count comes from every series
    all_its = sorted({r["iteration"] for r in parsed["iters"]}.union(*(s.keys() for s in series.values())))
    nproc = (meta or {}).get("env", {}).get("NPROC") or ""
    world = parsed["args"].get("world_size", "")
    gpus, gpus_source = ((int(nproc), "run_meta.txt NPROC") if nproc.isdigit() else
                         (int(world), "the log's world_size") if world.isdigit() else (opts.gpus, "--gpus"))
    seq = int(args.num("--seq-length", opts.seq_length))
    step_its = sorted(series.get("step_ms", {}))
    starts = sorted(set(step_its[:1] + [s["iteration"] + 1 for s in parsed["loads"] if s["iteration"]]))
    excluded = profiled_iterations(args)
    window = throughput_window(step_its, opts.skip, starts, excluded)
    consumed = series.get("consumed", {})
    last_consumed = consumed[max(consumed)] if consumed else None
    gbs = args.num("--global-batch-size")
    target = args.num("--train-samples") or ((args.num("--train-iters") or 0) * (gbs or 0)) or None
    clip = args.num("--clip-grad", 1.0)
    nonfinite = sorted({it for s in (loss, gn) for it, v in s.items() if not math.isfinite(v)})
    zeros, lr, pn = series.get("num_zeros", {}), series.get("lr", {}), series.get("params_norm", {})
    gn_finite = {it: v for it, v in gn.items() if math.isfinite(v)}
    logit = {it: v for it, v in series.get("max_attention_logit", {}).items() if math.isfinite(v)}
    counts_dirs = [run_dir / "tokens_per_expert", run_dir / "save" / "tokens_per_expert"] + (
        [Path(args.value("--save")) / "tokens_per_expert"] if args.value("--save") else [])
    facts = {"log_series": {n for n in LOG_KEYS if any(r.get(LOG_KEYS[n]) is not None for r in parsed["iters"])},
             "tb_tags": set(tb) if tb is not None else None, "tb_files": tb_files,
             "counts_files": sum(len(list(d.glob("rank*.jsonl"))) for d in counts_dirs if d.is_dir()),
             "profile_files": len(list(run_dir.glob("torch_profile/*"))) + len(list(run_dir.glob("*.nsys-rep"))),
             "memory_after_2": any((m["iteration"] or 0) > 2 for m in parsed["memory"])}
    ckpt_dirs = checkpoint_dirs(run_dir, args) if opts.sizes else []
    out = {
        "name": name, "run_dir": str(run_dir), "log": str(log_path), "missing": missing, "tb": tb_note,
        "stage": stage, "moe": is_moe, "sources": sources,
        "meta": None if meta is None else {k: meta[k] for k in ("script", "entry", "megatron_commit", "started_utc",
                                                                  "env")},
        "iterations": {"first": all_its[0] if all_its else None, "last": all_its[-1] if all_its else None,
                       "count": len(all_its), "with_loss": len(its),
                       "planned": parsed["iters"][-1]["train_iters"] if parsed["iters"] else None,
                       "end": parsed["end"]},
        "loss": {"first": loss[its[0]] if its else None, "final": loss[its[-1]] if its else None,
                 "best": min((loss[i] for i in its if math.isfinite(loss[i])), default=None),
                 "best_iteration": min((i for i in its if math.isfinite(loss[i])), key=loss.get, default=None),
                 "mean_last_10": fmean(loss[i] for i in its[-10:]),
                 "nan_iterations": int(sum(series.get("nan_iterations", {}).values())),
                 "nonfinite_iterations": nonfinite,
                 "skipped_iterations": int(sum(series.get("skipped_iterations", {}).values()))},
        "validation": merge_validation(parsed["valid"], tb),
        "grad_norm": {"median": quantile(gn.values(), 0.5), "max": max(gn_finite.values(), default=None),
                      "max_iteration": max(gn_finite, key=gn_finite.get, default=None), "spikes": spikes(gn),
                      "clip": clip, "above_clip": sum(v > clip for v in gn.values())},
        "num_zeros": {"max": max(zeros.values(), default=None), "max_iteration": max(zeros, key=zeros.get,
                                                                                      default=None)},
        "params_norm": {"first": next(iter(pn.values()), None), "last": next(reversed(pn.values()), None)},
        "max_attention_logit": {"final": next(reversed(logit.values()), None),
                                "max": max(logit.values(), default=None),
                                "max_iteration": max(logit, key=logit.get, default=None)},
        "lr": {"first": next(iter(lr.items()), None), "last": next(reversed(lr.items()), None),
               "max": max(lr.values(), default=None), "style": args.value("--lr-decay-style"),
               "check": lr_check(args, lr, consumed)},
        "tokens": {"consumed_samples": last_consumed, "seq_length": seq,
                   "tokens": last_consumed * seq if last_consumed is not None else None,
                   "target_tokens": target * seq if target else None,
                   "percent": ratio(last_consumed * 100.0, target) if last_consumed is not None else None},
        "window": {"skip": opts.skip, "launch_starts": starts, "excluded": sorted(excluded & set(step_its)),
                   "first": window[0] if window else None, "last": window[-1] if window else None,
                   "count": len(window)},
        "throughput": throughput(series, window, gpus, seq, opts.p_active, opts.peak_tflops),
        "gpus_source": gpus_source,
        "memory": memory(parsed, series),
        "checkpoints": {"saves": parsed["saves"], "loads": parsed["loads"],
                        "sizes": checkpoint_sizes(ckpt_dirs) if opts.sizes else None,
                        "searched": [str(d) for d in ckpt_dirs] if opts.sizes else None},
        "maxvio": maxvio_summary(read_jsonl(maxvio_path), stage) if maxvio_path.is_file() else None,
        "rerun_checks": dict(parsed["rerun"]), "tracebacks": parsed["tracebacks"],
        "tracebacks_after_end": parsed["tracebacks_after_end"],
        "flags": run_flags(args, facts, is_moe),
        "time_span": [parsed["iters"][0]["ts"], parsed["iters"][-1]["ts"]] if parsed["iters"] and
        parsed["iters"][0]["ts"] else None,
        "curves": series,
    }
    out["alarms"] = run_alarms(out)
    return out


def run_alarms(r: dict) -> list[str]:
    """The reference's key thresholds that one run's own numbers can trip."""
    a = []
    if r["loss"]["nan_iterations"] or r["loss"]["nonfinite_iterations"]:
        a.append(f"NaN/Inf: {r['loss']['nan_iterations']} nan iterations logged; non-finite loss or grad norm at "
                 f"iterations {r['loss']['nonfinite_iterations'][:5]}")
    if r["loss"]["skipped_iterations"]:
        a.append(f"{r['loss']['skipped_iterations']} skipped iterations")
    if r["grad_norm"]["spikes"]:
        a.append(f"gradient-norm spikes > {SPIKE_FACTOR:g}x the median of the {SPIKE_WINDOW} before, at iterations "
                 f"{r['grad_norm']['spikes'][:10]} (kernel mismatch in RL, or a hardware fault)")
    for msg, n in r["rerun_checks"].items():
        a.append(f"Megatron's result check fired {n}x: {msg}")
    if r["tracebacks"]:
        a.append(f"{r['tracebacks']} Python traceback(s) in the log before its end line"
                 + ("" if r["iterations"]["end"] else " (and no end line: the run stopped early or is running)"))
    check = r["lr"]["check"]
    if check["checked"] and check["max_rel_error"] > LR_TOLERANCE:
        w = check["worst"]
        a.append(f"LR off the {r['lr']['style']} schedule of the arguments: {w['logged']:.4e} logged, "
                 f"{w['expected']:.4e} expected at iteration {w['iteration']}")
    peak = r["memory"]["peak_allocated_mib"]
    if peak is not None and peak / 1024 > PEAK_ALLOCATED_GIB:
        a.append(f"peak allocated {peak / 1024:.1f} GiB > {PEAK_ALLOCATED_GIB:g} GiB (leave headroom)")
    a += (r["maxvio"] or {}).get("alarms", [])
    return [f"{r['name']}: {x}" for x in a]


# ---------------------------------------------------------------------------------------------- GPU logger, NCCL
GPU_COLUMNS = {"index": "index", "utilization.gpu": "util", "temperature.gpu": "temp", "power.draw": "power",
               "memory.used": "mem_mib", "clocks.current.sm": "sm_mhz", "clocks.sm": "sm_mhz",
               "ecc.errors.uncorrected.volatile.total": "ecc"}


def gpu_value(text: str) -> float | None:
    """'118.70 W' -> 118.7, '0 %' -> 0.0; '[N/A]', '[Not Supported]' -> None."""
    m = re.match(r"\s*([-+]?\d+(?:\.\d*)?)", text)
    return float(m.group(1)) if m else None


def parse_gpu_csv(text: str) -> list[dict]:
    """nvidia-smi --query-gpu ... --format=csv rows, by the header's column names (units dropped); lines that are
    not rows (a repeated header, a message) are skipped."""
    rows, cols = [], None
    for rec in csv.reader(text.splitlines(), skipinitialspace=True):
        if not rec:
            continue
        if rec[0].strip() == "timestamp":
            cols = [GPU_COLUMNS.get(c.split(" [")[0].strip()) for c in rec]
            continue
        if cols is None or len(rec) != len(cols):
            continue
        try:
            row = {"ts": datetime.strptime(rec[0].strip(), "%Y/%m/%d %H:%M:%S.%f")}
        except ValueError:
            continue
        row.update({c: gpu_value(v) for c, v in zip(cols, rec) if c})
        rows.append(row)
    return rows


def gpu_stats(rows: list[dict]) -> dict:
    col = lambda c: [r[c] for r in rows if r.get(c) is not None]  # noqa: E731
    return {"samples": len(rows), "util_mean": fmean(col("util")), "util_p5": quantile(col("util"), 0.05),
            "temp_max": max(col("temp"), default=None), "power_max": max(col("power"), default=None),
            "mem_max_gib": max(col("mem_mib")) / 1024 if col("mem_mib") else None,
            "ecc_max": max(col("ecc"), default=None)}


def gpu_report(rows: list[dict], windows: dict) -> dict:
    """Per GPU over the whole file, all GPUs over each run's iterations, and the reference's alarms."""
    by_gpu = defaultdict(list)
    for r in rows:
        by_gpu[int(r["index"]) if r.get("index") is not None else -1].append(r)
    per_gpu = {g: gpu_stats(rs) for g, rs in sorted(by_gpu.items())}
    per_run = {name: gpu_stats([r for r in rows if start <= r["ts"] <= end]) for name, (start, end) in windows.items()}
    alarms = []
    for g, s in per_gpu.items():
        if s["temp_max"] is not None and s["temp_max"] > TEMP_LIMIT_C:
            alarms.append(f"GPU {g}: temperature {s['temp_max']:g} C > {TEMP_LIMIT_C:g} C (thermal throttling)")
        if s["ecc_max"] is not None and s["ecc_max"] > 0:
            alarms.append(f"GPU {g}: {s['ecc_max']:g} uncorrected ECC errors > 0 (hardware fault: investigate)")
        if s["power_max"] is not None and s["power_max"] > POWER_LIMIT_W:
            alarms.append(f"GPU {g}: power {s['power_max']:g} W > {POWER_LIMIT_W:g} W (H100 TDP)")
    return {"gpus": sorted(by_gpu), "samples": len(rows), "per_gpu": per_gpu, "per_run": per_run,
            "first": rows[0]["ts"] if rows else None, "last": rows[-1]["ts"] if rows else None, "alarms": alarms}


def parse_nccl(text: str) -> dict:
    """An nccl-tests table (alltoall_perf): busbw and #wrong by message size, out-of-place then in-place, found by
    the header's column names; the max busbw, the 'Avg bus bandwidth' line, and the alarm on #wrong > 0."""
    header, rows, avg, oob = None, [], None, None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            tokens = s.lstrip("#").split()
            if "size" in tokens and "busbw" in tokens:
                header = tokens
            if m := re.match(r"#\s*Avg bus bandwidth\s*:\s*(\S+)", s):
                avg = number(m.group(1))
            if m := re.match(r"#\s*Out of bounds values\s*:\s*(\d+)", s):
                oob = int(m.group(1))
            continue
        tokens = s.split()
        if not header or len(tokens) != len(header) or not tokens[0].isdigit():
            continue
        cols = lambda name: [i for i, t in enumerate(header) if t == name]  # noqa: E731
        rows.append({"size": int(tokens[header.index("size")]),
                     "busbw": [number(tokens[i]) for i in cols("busbw")],
                     "wrong": [int(tokens[i]) if tokens[i].isdigit() else None
                               for i in cols("#wrong") or cols("error")]})
    busbw = [(b, r["size"]) for r in rows for b in r["busbw"] if b is not None]
    wrong_total = sum(w for r in rows for w in r["wrong"] if w)
    alarms = [f"#wrong = {wrong_total} > 0"] if wrong_total else []
    if oob:
        alarms.append(f"out of bounds values: {oob}")
    if header is None:
        alarms.append("no nccl-tests table found")
    best = max(busbw, default=(None, None))
    return {"rows": rows, "max_busbw": best[0], "max_busbw_size": best[1], "avg_busbw": avg, "wrong_total": wrong_total,
            "checked": any(w is not None for r in rows for w in r["wrong"]), "alarms": alarms}


# ---------------------------------------------------------------------------------------------- comparisons
def loss_mean(r: dict, lo: int, hi: int) -> float | None:
    """Mean training loss over iterations lo..hi."""
    return fmean(v for it, v in r["curves"].get("loss", {}).items() if lo <= it <= hi)


def tp(runs: dict, name: str, key: str):
    return dig(runs.get(name), "throughput", key)


def compare(runs: dict, nccl: dict) -> dict:
    """The reference's comparisons between the runs named dense, forced_even, aux, v4router, nvlink_off, overlap,
    pretrain and sft."""
    out = {}
    if DENSE in runs:
        out["throughput_vs_dense"] = {
            n: {"tflops_ratio": ratio(tp(runs, n, "tflops_median"), tp(runs, DENSE, "tflops_median")),
                "tokens_per_s_ratio": ratio(tp(runs, n, "tokens_per_s"), tp(runs, DENSE, "tokens_per_s")),
                "step_ms_ratio": ratio(tp(runs, n, "step_ms_median"), tp(runs, DENSE, "step_ms_median"))}
            for n in ARMS + (MAIN,) if n in runs}
        dense_loss, out["dense_vs_moe_loss"] = runs[DENSE]["curves"].get("loss", {}), {}
        for n in ARMS + (MAIN,):
            moe_loss = dig(runs.get(n), "curves", "loss") or {}
            common = sorted(set(dense_loss) & set(moe_loss))
            if common:
                marks = [it for it in common if it % 10 == 0] + ([common[-1]] if common[-1] % 10 else [])
                tail = common[-10:]
                out["dense_vs_moe_loss"][n] = {
                    "at": [{"iteration": it, "dense": dense_loss[it], "moe": moe_loss[it],
                            "moe_minus_dense": moe_loss[it] - dense_loss[it]} for it in marks],
                    "mean_last_10_common": {"iterations": [tail[0], tail[-1]],
                                            "dense": fmean(dense_loss[i] for i in tail),
                                            "moe": fmean(moe_loss[i] for i in tail)}}
    if "v4router" in runs and "forced_even" in runs:
        r = ratio(tp(runs, "v4router", "tflops_median"), tp(runs, "forced_even", "tflops_median"))
        out["load_balance_gap"] = {
            "tflops_ratio": r, "gap_percent": (1 - r) * 100 if r is not None else None,
            "tokens_per_s_ratio": ratio(tp(runs, "v4router", "tokens_per_s"), tp(runs, "forced_even", "tokens_per_s")),
            "step_ms_ratio": ratio(tp(runs, "v4router", "step_ms_median"), tp(runs, "forced_even", "step_ms_median"))}
    if "v4router" in runs and "nvlink_off" in runs:
        r = ratio(tp(runs, "nvlink_off", "tflops_median"), tp(runs, "v4router", "tflops_median"))
        s = ratio(tp(runs, "nvlink_off", "step_ms_median"), tp(runs, "v4router", "step_ms_median"))
        best = lambda off: max((v["max_busbw"] for k, v in nccl.items()  # noqa: E731
                                if ("p2p_off" in Path(k).name) == off and v["max_busbw"] is not None), default=None)
        out["nvlink_off"] = {
            "tflops": [tp(runs, "v4router", "tflops_median"), tp(runs, "nvlink_off", "tflops_median")],
            "step_ms": [tp(runs, "v4router", "step_ms_median"), tp(runs, "nvlink_off", "step_ms_median")],
            "tflops_drop_percent": (1 - r) * 100 if r is not None else None,
            "step_time_increase_percent": (s - 1) * 100 if s is not None else None,
            "mfu_megatron": [tp(runs, "v4router", "mfu_megatron"), tp(runs, "nvlink_off", "mfu_megatron")],
            "mfu_6p": [tp(runs, "v4router", "mfu_6p"), tp(runs, "nvlink_off", "mfu_6p")],
            "iterations": [runs["v4router"]["iterations"]["last"], runs["nvlink_off"]["iterations"]["last"]],
            "end": runs["nvlink_off"]["iterations"]["end"],
            "nccl_p2p_disable_recorded": dig(runs["nvlink_off"], "meta", "env", "NCCL_P2P_DISABLE"),
            "nccl_max_busbw": [best(False), best(True)]}
    if "v4router" in runs and "overlap" in runs:
        v, o = runs["v4router"], runs["overlap"]
        t_v4, t_overlap = tp(runs, "v4router", "tflops_median"), tp(runs, "overlap", "tflops_median")
        faster = None if t_v4 is None or t_overlap is None else t_overlap > t_v4
        peak = o["memory"]["peak_allocated_mib"]
        completed = (o["iterations"]["last"] or 0) >= (v["iterations"]["last"] or 1)  # an OOM stops it early
        fits = False if not completed else None if peak is None else peak / 1024 < PEAK_ALLOCATED_GIB
        keep = False if False in (faster, fits) else True if faster and fits else None
        out["overlap"] = {"tflops": [t_v4, t_overlap],
                          "step_ms": [tp(runs, "v4router", "step_ms_median"), tp(runs, "overlap", "step_ms_median")],
                          "peak_allocated_mib": [v["memory"]["peak_allocated_mib"], peak],
                          "peak_reserved_mib": [v["memory"]["peak_reserved_mib"], o["memory"]["peak_reserved_mib"]],
                          "faster": faster, "completed": completed, "fits": fits, "keep": keep}
    out["balancing_table"] = []
    for n in (DENSE,) + ARMS:
        if n in runs:
            r, mv = runs[n], runs[n]["maxvio"] or {}
            out["balancing_table"].append({
                "run": n, "iterations": r["iterations"]["last"], "final_loss": r["loss"]["final"],
                "mean_loss_last_10": r["loss"]["mean_last_10"], "tflops": tp(runs, n, "tflops_median"),
                "step_ms": tp(runs, n, "step_ms_median"), "tokens_per_s": tp(runs, n, "tokens_per_s"),
                "mfu_megatron": tp(runs, n, "mfu_megatron"), "peak_allocated_mib": r["memory"]["peak_allocated_mib"],
                "maxvio_final": mv.get("final"), "maxvio_max": mv.get("max"), "dead_final": mv.get("dead_final"),
                "moe": r["moe"]})
    if SFT in runs and MAIN in runs:
        out["sft_vs_pretrain"] = {
            "tokens_per_s_ratio": ratio(tp(runs, SFT, "tokens_per_s"), tp(runs, MAIN, "tokens_per_s")),
            "step_ms_ratio": ratio(tp(runs, SFT, "step_ms_median"), tp(runs, MAIN, "step_ms_median")),
            "peak_allocated_mib": [runs[n]["memory"]["peak_allocated_mib"] for n in (SFT, MAIN)]}
    out["abort_checks"] = abort_checks(runs)
    return out


def abort_checks(runs: dict) -> dict:
    """Spec 7's pre-registered checks that these numbers decide: after the balancing study, and after pretraining."""
    out = {}
    v4 = runs.get("v4router")
    if v4:
        mv, loss = v4["maxvio"], v4["curves"].get("loss", {})
        its = sorted(loss)
        falling = fmean(loss[i] for i in its[-10:]) < fmean(loss[i] for i in its[:10]) if len(its) >= 20 else None
        finite = bool(its) and not v4["loss"]["nan_iterations"] and not v4["loss"]["nonfinite_iterations"]
        dead, final = (mv or {}).get("dead_final"), (mv or {}).get("final")
        out["v4_healthy"] = {"finite": finite, "falling": falling, "dead_final": dead, "maxvio_final": final,
                             "pass": None if falling is None or dead is None or final is None else
                             finite and falling and dead == 0 and final <= MAXVIO_ABS}
        if "aux" in runs:
            a, b = loss_mean(v4, 31, 40), loss_mean(runs["aux"], 31, 40)
            diff = a - b if a is not None and b is not None else None
            out["v4_vs_aux_loss_31_40"] = {"v4router": a, "aux": b, "difference": diff, "tolerance": ABORT_TOLERANCE,
                                           "pass": None if diff is None else diff <= ABORT_TOLERANCE}
    main = runs.get(MAIN)
    if main:
        valid = [v for v in main["validation"] if v["loss"] is not None and not v["end_of_training"]]
        last = valid[-1] if valid else None
        earlier = next((v for v in reversed(valid) if last and v["iteration"] <= last["iteration"] - 500), None)
        its = sorted(main["curves"].get("loss", {}))
        now = loss_mean(main, its[-1] - 49, its[-1]) if its else None
        before = loss_mean(main, its[-1] - 549, its[-1] - 500) if its and its[-1] - 549 >= its[0] else None
        out["pretrain_falling"] = {
            "validation": [earlier and earlier["loss"], last and last["loss"]],
            "validation_iterations": [earlier and earlier["iteration"], last and last["iteration"]],
            "train_mean_50": [before, now],
            "pass": None if earlier is None or before is None or now is None else
            earlier["loss"] > last["loss"] and before > now}
        out["pretrain_no_nan_or_spike"] = {
            "nan_iterations": main["loss"]["nan_iterations"], "rerun_checks": main["rerun_checks"],
            "pass": not (main["loss"]["nan_iterations"] or main["loss"]["nonfinite_iterations"]
                         or main["rerun_checks"])}
        end = main["iterations"]["end"]
        out["pretrain_time_cap"] = {"end": end, "safety_net": None if end is None else "minutes" in end,
                                    "iteration": main["iterations"]["last"], "lr": main["lr"]["last"]}
    return out


# ---------------------------------------------------------------------------------------------- Markdown
def f(x, spec: str = ".4g") -> str:
    """x formatted with spec, or 'not recorded'."""
    if x is None:
        return NOT_RECORDED
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, float)):
        return format(x, spec) if math.isfinite(x) else str(x)
    return str(x)


def pct(x) -> str:
    return NOT_RECORDED if x is None else f"{100.0 * x:.1f}%"


def gib(mib) -> str:
    return f(None if mib is None else mib / 1024, ".2f")


def verdict(ok) -> str:
    return NOT_RECORDED if ok is None else "PASS" if ok else "FAIL"


def table(headers: list[str], rows: list[list]) -> list[str]:
    return (["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
            + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""])


def size_label(n: int | None) -> str:
    if n is None:
        return NOT_RECORDED
    for unit, scale in (("G", 2 ** 30), ("M", 2 ** 20), ("K", 2 ** 10)):
        if n >= scale and n % scale == 0:
            return f"{n // scale}{unit}"
    return str(n)


def saves_text(records: list[dict]) -> str:
    """'it 40 in 2.4 s; ...', identical loads (RL loads the same checkpoint several times) counted once each."""
    counts = Counter((r["iteration"], r["dir"]) for r in records)
    first = {}
    for r in records:
        first.setdefault((r["iteration"], r["dir"]), r)
    return "; ".join(f"it {f(it)}" + (f" ({n}x)" if n > 1 else "") + " in "
                     + f(None if first[(it, d)]["time_ms"] is None else first[(it, d)]["time_ms"] / 1000, ".1f") + " s"
                     for (it, d), n in counts.items())


def render_inputs(rep: dict) -> list[str]:
    runs, o = rep["runs"], rep["options"]
    out = ["# Run report", "",
           "Runs: " + ", ".join(f"{n} ({r['stage']}{', MoE' if r['moe'] else ''})" for n, r in runs.items()) + ". "
           f"Throughput window: all iterations but the first {o['skip']} of each launch and the profiled ones. "
           f"Peak {o['peak_tflops']:g} TFLOP/s per GPU; P_active {o['p_active']:.4g}.", ""]
    for n, r in runs.items():
        notes = [f"{m}: {NOT_RECORDED}" for m in r["missing"]]
        if r["tb"] not in ("read", "no event files"):
            notes.append(f"TensorBoard: {r['tb']}")
        out.append(f"- {n} ({r['run_dir']}): " + ("; ".join(notes) or "every input found") + ".")
    inputs = rep["inputs"]
    if not inputs["gpu_csv"]:
        missing = f" {inputs['gpu_csv_missing']}" if inputs["gpu_csv_missing"] else ""
        out.append(f"- nvidia-smi CSV (--gpu-csv{missing}): {NOT_RECORDED}.")
    for p in inputs["nccl_missing"]:
        out.append(f"- nccl-tests output {p}: no such file, {NOT_RECORDED}.")
    if not inputs["nccl"] and not inputs["nccl_missing"]:
        out.append(f"- nccl-tests output (--nccl): {NOT_RECORDED}.")
    out += ["", "## Megatron Flags", ""]
    for n, r in runs.items():
        fl = r["flags"]
        if fl["source"] is None:
            out.append(f"- {n}: {NOT_RECORDED} (no run_meta.txt and no argument dump in the log).")
            continue
        parts = (("output seen", fl["seen"]), ("OUTPUT NOT SEEN", fl["not_seen"]),
                 ("output not checked (TensorBoard not read)", fl["not_checked"]), ("set", fl["set"]),
                 ("NOT SET", fl["not_set"]), ("not applicable (dense)", fl["not_applicable"]))
        out.append(f"- {n} (from {fl['source']}): " + "; ".join(f"{label}: {' '.join(v)}" for label, v in parts if v)
                   + ".")
    return out + [""]


def render_training(rep: dict) -> list[str]:
    rows = []
    for n, r in rep["runs"].items():
        v = r["validation"][-1] if r["validation"] else None
        lr, chk, t = r["lr"], r["lr"]["check"], r["tokens"]
        rows.append([n, f"{f(r['iterations']['first'])}-{f(r['iterations']['last'])}", f(r["loss"]["final"], ".4f"),
                     f"{f(r['loss']['best'], '.4f')} (it {f(r['loss']['best_iteration'])})",
                     f"{f(v['loss'], '.4f')} / {f(v['ppl'], '.4g')} (it {v['iteration']})" if v else NOT_RECORDED,
                     f"{f(r['grad_norm']['median'], '.3f')} / {f(r['grad_norm']['max'], '.3f')}",
                     f(len(r["grad_norm"]["spikes"])), f(r["num_zeros"]["max"], ".0f"),
                     f"{f(lr['first'] and lr['first'][1], '.3e')} -> {f(lr['last'] and lr['last'][1], '.3e')}",
                     NOT_RECORDED if not chk["checked"] else
                     f"{lr['style']}: {'matches' if chk['max_rel_error'] <= LR_TOLERANCE else 'OFF'} "
                     f"({chk['checked']} its, max error {chk['max_rel_error']:.1e} x lr)",
                     f(t["tokens"], ".4g") + (f" ({t['percent']:.2f}% of {t['target_tokens']:.4g})"
                                              if t["percent"] is not None else " (target not recorded)")])
    out = ["## Training Metrics", ""]
    out += table(["run", "iterations", "final loss", "best loss", "validation loss / PPL", "grad norm median / max",
                  f"grad spikes >{SPIKE_FACTOR:g}x", "num zeros max", "LR first -> last", "LR schedule",
                  "tokens (of target)"], rows)
    for n, r in rep["runs"].items():
        if len(r["validation"]) > 1:
            out.append(f"- {n} validation: " + "; ".join(
                f"it {v['iteration']}{' (end)' if v['end_of_training'] else ''} {f(v['loss'], '.4f')} "
                f"(PPL {f(v['ppl'], '.4g')})" for v in r["validation"]) + ".")
    for n, r in rep["runs"].items():
        p, a = r["params_norm"], r["max_attention_logit"]
        out.append(f"- {n}: params norm {f(p['first'], '.3f')} -> {f(p['last'], '.3f')}; max attention logit "
                   + (f"final {a['final']:.3f}, max {a['max']:.3f} at it {a['max_iteration']}" if a["max"] is not None
                      else f"{NOT_RECORDED} (TensorBoard only)") + ".")
    return out + [""]


def render_throughput(rep: dict) -> list[str]:
    runs, o, cmp_ = rep["runs"], rep["options"], rep["comparisons"]
    rows = []
    for n, r in runs.items():
        t, w = r["throughput"], r["window"]
        profiled = f"; profiled {w['excluded'][0]}-{w['excluded'][-1]} out" if w["excluded"] else ""
        span = (f"{w['first']}-{w['last']} ({w['count']} its{profiled})" if w["count"] else
                f"none ({r['iterations']['count']} iterations)")
        rows.append([n, f"{t['gpus']} ({r['gpus_source']})", span,
                     f"{f(t['step_ms_median'], '.1f')} ({f(t['step_ms_mean'], '.1f')})", f(t["tflops_median"], ".1f"),
                     f(t["tokens_per_s"], ".4g"), f(t["tokens_per_s_per_gpu"], ".4g"), pct(t["mfu_megatron"]),
                     pct(t["mfu_6p"])])
    out = ["## Throughput and Efficiency Metrics", ""]
    out += table(["run", "GPUs", "window", "step ms median (mean)", "TFLOP/s/GPU median", "tokens/s cluster",
                  "tokens/s/GPU", "MFU Megatron", "MFU 6*P_active"], rows)
    for n, r in runs.items():
        active = r["memory"]["active_params_b"]
        if active is not None and abs(active * 1e9 - o["p_active"]) > 0.1 * o["p_active"]:
            out.append(f"- {n}: Megatron counts {active:g}B active parameters, not --p-active {o['p_active']:.4g}; "
                       "the 6*P_active MFU uses --p-active.")
    if cmp_.get("throughput_vs_dense"):
        out += ["", "Throughput ratio, MoE / dense (the MoE overhead cost):", ""]
        out += table(["run", "TFLOP/s ratio", "tokens/s ratio", "step time ratio"],
                     [[n, f(v["tflops_ratio"], ".3f"), f(v["tokens_per_s_ratio"], ".3f"), f(v["step_ms_ratio"], ".3f")]
                      for n, v in cmp_["throughput_vs_dense"].items()])
    out.append("MFU Megatron = its TFLOP/s / peak (model FLOPs: 3 x forward, attention and logits included, no "
               "recompute); MFU 6*P_active = 6 x P_active x tokens/s / (GPUs x peak), spec 1.3, attention left out. "
               f"Communication fraction, AllToAll and AllGather time: {NOT_RECORDED} here (the profiler's).")
    return out + [""]


def render_gpu(rep: dict) -> list[str]:
    out, g = ["## GPU-Level Metrics", ""], rep["gpu"]
    if g:
        out += [f"{g['samples']} samples from {g['first']} to {g['last']}, GPUs {g['gpus']}. Targets: utilization "
                f">90% (meaningless alone), temperature <{TEMP_LIMIT_C:g} C, power <{POWER_LIMIT_W:g} W, ECC 0.", ""]
        heads = ["samples", "util % mean", "util % p5", "temp C max", "power W max", "memory used GiB max", "ECC max"]
        row = lambda k, s: [k, s["samples"], f(s["util_mean"], ".1f"), f(s["util_p5"], ".1f"),  # noqa: E731
                            f(s["temp_max"], ".0f"), f(s["power_max"], ".1f"), f(s["mem_max_gib"], ".2f"),
                            f(s["ecc_max"], ".0f")]
        out += table(["GPU"] + heads, [row(k, s) for k, s in g["per_gpu"].items()])
        if g["per_run"]:
            out += ["Over each run's iterations (all GPUs):", ""]
            out += table(["run"] + heads, [row(k, s) for k, s in g["per_run"].items()])
    else:
        out += [f"nvidia-smi log (--gpu-csv): {NOT_RECORDED}.", ""]
    rows = [[n, f"{gib(m['peak_allocated_mib'])} ({m['peak_allocated_source'] or '-'})", gib(m["peak_reserved_mib"]),
             pct(None if m["peak_reserved_mib"] is None else m["peak_reserved_mib"] / 1024 / HBM_GIB),
             gib(m["tb_reserved_max_mib"]),
             f(None if m["peak_allocated_mib"] is None else m["peak_allocated_mib"] / 1024 < PEAK_ALLOCATED_GIB)]
            for n, m in ((n, r["memory"]) for n, r in rep["runs"].items())]
    return out + table(["run", "peak allocated GiB (source)", "peak reserved GiB (log)",
                        f"HBM used: peak reserved / {HBM_GIB:g} GiB (target 70-90%)", "TensorBoard reserved max GiB",
                        f"peak allocated < {PEAK_ALLOCATED_GIB:g} GiB"], rows)


def render_memory(rep: dict) -> list[str]:
    rows = []
    for n, r in rep["runs"].items():
        m, th = r["memory"], r["memory"]["theoretical"] or {}
        rows.append([n, gib(th.get("weight_and_optimizer_mib")), gib(th.get("activation_mib")),
                     gib(th.get("total_mib")), f"{gib(m['state_mib'])} (after it {f(m['state_after_iteration'])})",
                     gib(m["peak_allocated_mib"]),
                     f(ratio(m["peak_allocated_mib"], th.get("total_mib")), ".2f"),
                     f"{f(m['params_b'])} / {f(m['active_params_b'])}"])
    out = ["## Memory Model", ""]
    out += table(["run", "theory weights + optimizer GiB", "theory activation GiB", "theory total GiB",
                  "measured state GiB", "measured peak allocated GiB", "peak / theory", "params B total / active"],
                 rows)
    out += ["Reference estimates for the full MoE at EP=8: model state ~18 GB/GPU; checkpoint ~110 GB with the "
            "optimizer state.", "", "### Checkpoints", ""]
    for n, r in rep["runs"].items():
        c = r["checkpoints"]
        line = f"- {n}: saves {len(c['saves'])}" + (f" ({saves_text(c['saves'])})" if c["saves"] else "")
        line += f"; loaded {saves_text(c['loads'])}" if c["loads"] else ""
        if c["sizes"] is not None:
            where = ", ".join(c["searched"]) or "save/, ckpt/ or --save (none here)"
            line += "; sizes: " + ("; ".join(f"{Path(s['path']).name} {s['gib']:.2f} GiB" for s in c["sizes"])
                                   or f"no iter_* directories under {where}")
        out.append(line + ".")
    return out + [""]


def render_balancing(rep: dict) -> list[str]:
    runs, cmp_ = rep["runs"], rep["comparisons"]
    out = ["## Balancing Study Metrics", ""]
    moe = lambda b, x: x if b["moe"] else "n/a"  # noqa: E731
    if cmp_["balancing_table"]:
        out += table(["run", "iterations", "final loss", "mean loss last 10", "TFLOP/s/GPU", "step ms", "tokens/s",
                      "MFU Megatron", "peak allocated GiB", "MaxVio final", "MaxVio max", "dead experts (final)"],
                     [[b["run"], f(b["iterations"]), f(b["final_loss"], ".4f"), f(b["mean_loss_last_10"], ".4f"),
                       f(b["tflops"], ".1f"), f(b["step_ms"], ".1f"), f(b["tokens_per_s"], ".4g"),
                       pct(b["mfu_megatron"]), gib(b["peak_allocated_mib"]), moe(b, f(b["maxvio_final"], ".3f")),
                       moe(b, f(b["maxvio_max"], ".3f")), moe(b, f(b["dead_final"]))] for b in cmp_["balancing_table"]])
    else:
        out += [f"No run named {', '.join((DENSE,) + ARMS)}: {NOT_RECORDED}.", ""]
    for n, r in runs.items():
        mv = r["maxvio"]
        if mv and mv.get("scope"):
            local = ", per rank: local experts only" if mv["per_rank_local"] else ""
            layers = ", ".join(f"layer {k} {v:.3f}" for k, v in mv["final_by_layer"].items())
            out.append(f"- {n} MaxVio ({mv['scope']}{local}, steps {mv['steps'][0]}-{mv['steps'][-1]}): final "
                       f"{mv['final']:.3f} at step {mv['final_step']} ({layers}); max {mv['max']:.3f} at step "
                       f"{mv['max_step']}, layer {mv['max_layer']}; alarm rule {mv['rule']}.")
        elif r["moe"]:
            why = mv["note"] if mv else "no maxvio.jsonl in the run directory"
            out.append(f"- {n} MaxVio: {NOT_RECORDED} ({why}).")
    lb, ov = cmp_.get("load_balance_gap"), cmp_.get("overlap")
    out.append("- Load-balance gap, v4router vs the forced_even ceiling: " + (
        f"TFLOP/s ratio {f(lb['tflops_ratio'], '.3f')} (gap {f(lb['gap_percent'], '.1f')}%), tokens/s ratio "
        f"{f(lb['tokens_per_s_ratio'], '.3f')}, step time ratio {f(lb['step_ms_ratio'], '.3f')}." if lb else
        f"{NOT_RECORDED} (needs runs named v4router and forced_even)."))
    out.append("- Overlap test vs v4router (keep the overlap flags only if faster and it fits): " + (
        f"TFLOP/s {f(ov['tflops'][0], '.1f')} -> {f(ov['tflops'][1], '.1f')}, step {f(ov['step_ms'][0], '.1f')} -> "
        f"{f(ov['step_ms'][1], '.1f')} ms, peak allocated {gib(ov['peak_allocated_mib'][0])} -> "
        f"{gib(ov['peak_allocated_mib'][1])} GiB (reserved {gib(ov['peak_reserved_mib'][0])} -> "
        f"{gib(ov['peak_reserved_mib'][1])}); faster: {f(ov['faster'])}; fits: {f(ov['fits'])} (every iteration run: "
        f"{f(ov['completed'])}; peak allocated < {PEAK_ALLOCATED_GIB:g} GiB): "
        + {True: "KEEP the overlap flags.", False: "DROP the overlap flags."}.get(ov["keep"], f"{NOT_RECORDED}.")
        if ov else
        f"{NOT_RECORDED} (needs runs named v4router and overlap)."))
    for n, d in (cmp_.get("dense_vs_moe_loss") or {}).items():
        m10 = d["mean_last_10_common"]
        out.append(f"- Loss, dense vs {n}, at the same iterations: " + ", ".join(
            f"it {a['iteration']} {a['dense']:.4f} vs {a['moe']:.4f}" for a in d["at"])
            + f"; mean over iterations {m10['iterations'][0]}-{m10['iterations'][1]}: {f(m10['dense'], '.4f')} vs "
              f"{f(m10['moe'], '.4f')}.")
    return out + [""]


def render_sft(rep: dict) -> list[str]:
    out = ["## Stage 2: SFT - Training Metrics", ""]
    r = rep["runs"].get(SFT)
    if r is None:
        return out + [f"No run named {SFT}: {NOT_RECORDED}.", ""]
    gn, lr, sp = r["grad_norm"], r["lr"], rep["comparisons"].get("sft_vs_pretrain") or {}
    peaks = sp.get("peak_allocated_mib") or [None, None]
    return out + [
        f"- Loss {f(r['loss']['first'], '.4f')} -> {f(r['loss']['final'], '.4f')} over iterations "
        f"{f(r['iterations']['first'])}-{f(r['iterations']['last'])} (should drop quickly in the first epoch).",
        f"- Gradient norm median {f(gn['median'], '.3f')}, max {f(gn['max'], '.3f')}; {gn['above_clip']} of "
        f"{r['iterations']['count']} iterations above the clip {f(gn['clip'], 'g')} (should be < 1.0).",
        f"- LR, {f(lr['style'])}: {f(lr['first'] and lr['first'][1], '.3e')} -> "
        f"{f(lr['last'] and lr['last'][1], '.3e')}; against the arguments' schedule at {lr['check']['checked']} "
        "iterations, max error "
        f"{f(lr['check']['max_rel_error'], '.1e')} x lr.",
        f"- Against the pretraining run: tokens/s ratio {f(sp.get('tokens_per_s_ratio'), '.3f')}, step time ratio "
        f"{f(sp.get('step_ms_ratio'), '.3f')} (should be similar), peak allocated {gib(peaks[0])} vs {gib(peaks[1])} "
        "GiB (should be lower: a smaller batch).", ""]


def render_nvlink(rep: dict) -> list[str]:
    out, nv = ["## NVLink-Off Comparison", ""], rep["comparisons"].get("nvlink_off")
    if not nv:
        return out + [f"{NOT_RECORDED} (needs runs named v4router and nvlink_off).", ""]
    out += table(["metric", "v4router (NVLink)", "nvlink_off (NCCL_P2P_DISABLE=1)", "change"],
                 [["TFLOP/s per GPU", f(nv["tflops"][0], ".1f"), f(nv["tflops"][1], ".1f"),
                   f"-{f(nv['tflops_drop_percent'], '.1f')}%"],
                  ["MFU Megatron", pct(nv["mfu_megatron"][0]), pct(nv["mfu_megatron"][1]), ""],
                  ["MFU 6*P_active", pct(nv["mfu_6p"][0]), pct(nv["mfu_6p"][1]), ""],
                  ["step time ms (median)", f(nv["step_ms"][0], ".1f"), f(nv["step_ms"][1], ".1f"),
                   f"+{f(nv['step_time_increase_percent'], '.1f')}%"],
                  ["last iteration", f(nv["iterations"][0]), f(nv["iterations"][1]), f(nv["end"])],
                  ["nccl-tests max busbw GB/s", f(nv["nccl_max_busbw"][0], ".1f"), f(nv["nccl_max_busbw"][1], ".1f"),
                   ""]])
    p2p = nv["nccl_p2p_disable_recorded"]
    out.append((f"nvlink_off's run_meta.txt records NCCL_P2P_DISABLE={p2p!r}" if p2p is not None else
                f"nvlink_off's NCCL_P2P_DISABLE: {NOT_RECORDED} (no run_meta.txt)")
               + f". AllToAll time and the communication fraction: {NOT_RECORDED} here (the profiler's).")
    return out + [""]


def render_infra(rep: dict) -> list[str]:
    out = ["## Pre-Training Infrastructure Checks", ""]
    for path, n in rep["nccl"].items():
        out += [f"NCCL all-to-all, {Path(path).name}: max busbw {f(n['max_busbw'], '.2f')} GB/s at "
                f"{size_label(n['max_busbw_size'])}; avg busbw {f(n['avg_busbw'], '.2f')}; #wrong {n['wrong_total']}"
                f"{'' if n['checked'] else ' (not checked: run with -c 1)'}: "
                f"{'; '.join(n['alarms']) if n['alarms'] else 'pass'}.", ""]
        if n["rows"]:
            out += table(["size", "busbw out-of-place GB/s", "busbw in-place GB/s", "#wrong"],
                         [[size_label(r["size"]), f(r["busbw"][0] if r["busbw"] else None, ".2f"),
                           f(r["busbw"][1] if len(r["busbw"]) > 1 else None, ".2f"),
                           " / ".join("N/A" if w is None else str(w) for w in r["wrong"]) or NOT_RECORDED]
                          for r in n["rows"]])
    if not rep["nccl"]:
        out += [f"NCCL all-to-all bandwidth (--nccl): {NOT_RECORDED}.", ""]
    infra = rep["infra"]
    out += [f"- GPU count: {f(infra['gpu_csv_count'])} in the nvidia-smi log; run_meta.txt NPROC: "
            + (", ".join(f"{k} {v}" for k, v in infra["nproc"].items()) or NOT_RECORDED)
            + f"; expected {infra['expected']}.",
            f"- GPU health (dcgmi), disk space, data integrity: {NOT_RECORDED} here (pod_setup_report.txt).", ""]
    return out


def render_abort(rep: dict) -> list[str]:
    out, ab = ["## Saturday Abort Criteria (spec section 7)", ""], rep["comparisons"]["abort_checks"]
    if "v4_healthy" in ab:
        h = ab["v4_healthy"]
        out.append(f"- After the balancing study, check 1, the V4 arm is healthy: finite {f(h['finite'])}, falling "
                   f"{f(h['falling'])}, dead experts {f(h['dead_final'])}, MaxVio final {f(h['maxvio_final'], '.3f')} "
                   f"(at most {MAXVIO_ABS:g}): {verdict(h['pass'])}.")
    if "v4_vs_aux_loss_31_40" in ab:
        c = ab["v4_vs_aux_loss_31_40"]
        out.append(f"- Check 2, mean loss over iterations 31-40, V4 - aux at most {ABORT_TOLERANCE:g}: "
                   f"{f(c['v4router'], '.4f')} - {f(c['aux'], '.4f')} = {f(c['difference'], '.4f')}: "
                   f"{verdict(c['pass'])}.")
    if "pretrain_falling" in ab:
        c, d, e = ab["pretrain_falling"], ab["pretrain_no_nan_or_spike"], ab["pretrain_time_cap"]
        at = lambda k: (f"{c['validation'][k]:.4f} (it {c['validation_iterations'][k]})"  # noqa: E731
                        if c["validation"][k] is not None else NOT_RECORDED)
        out += [f"- After pretraining, check 1, the last validation loss below the one 500 iterations before: {at(0)}"
                f" -> {at(1)}; and the 50-iteration mean training loss, 500 iterations apart: "
                f"{f(c['train_mean_50'][0], '.4f')} -> {f(c['train_mean_50'][1], '.4f')}: {verdict(c['pass'])}.",
                f"- Check 2, no NaN and no loss spike that did not recover: {d['nan_iterations']} nan iterations; "
                f"Megatron's result checks {d['rerun_checks'] or 'never fired'}: {verdict(d['pass'])}"
                + (" (read the log there: did the loss recover?)" if d["rerun_checks"] else "") + ".",
                f"- Check 3: the log ends with '{f(e['end'])}'"
                + (" (the safety net: record the step and the LR)" if e["safety_net"] else "")
                + f"; last iteration {f(e['iteration'])}, LR {f(e['lr'] and e['lr'][1], '.3e')}."]
    if not ab:
        out.append(f"{NOT_RECORDED} (needs runs named v4router, aux or pretrain).")
    return out + [""]


def render(rep: dict) -> str:
    out = (render_inputs(rep) + render_training(rep) + render_throughput(rep) + render_gpu(rep) + render_memory(rep)
           + render_balancing(rep) + render_sft(rep) + render_nvlink(rep) + render_infra(rep) + render_abort(rep))
    out += ["## Key Thresholds and Alerts", ""] + ([f"- {a}" for a in rep["alarms"]] or ["- none"])
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------- main
def clean(x):
    """x as JSON: non-finite floats become None, sets sorted lists, paths and datetimes strings."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, set):
        return [clean(v) for v in sorted(x)]
    if isinstance(x, (Path, datetime)):
        return str(x)
    return x


def build_report(runs_spec: list[tuple[str, Path]], opts, gpu_csv: Path | None = None, nccl_files=()) -> dict:
    """Every run's summary, the GPU and NCCL inputs, the comparisons and the alarms, as one dict."""
    runs = {name: summarize_run(name, path, opts) for name, path in runs_spec}
    nccl = {str(p): parse_nccl(p.read_text(encoding="utf-8", errors="replace")) for p in nccl_files if p.is_file()}
    gpu, gpu_note = None, None
    if gpu_csv is not None:
        rows = parse_gpu_csv(gpu_csv.read_text(encoding="utf-8", errors="replace")) if gpu_csv.is_file() else []
        windows = {n: tuple(datetime.strptime(t, TS_FORMAT) for t in r["time_span"])
                   for n, r in runs.items() if r["time_span"]}
        gpu = gpu_report(rows, windows) if rows else None
        gpu_note = None if rows else f"{gpu_csv}: {'no nvidia-smi rows' if gpu_csv.is_file() else 'no such file'}"
    comparisons = compare(runs, nccl)
    nproc = {n: dig(r, "meta", "env", "NPROC") for n, r in runs.items() if dig(r, "meta", "env", "NPROC")}
    alarms = [a for r in runs.values() for a in r["alarms"]] + (gpu["alarms"] if gpu else [])
    alarms += [f"NCCL {Path(p).name}: {a}" for p, n in nccl.items() for a in n["alarms"]]
    if gpu and len(gpu["gpus"]) != opts.gpus:
        alarms.append(f"infrastructure: the nvidia-smi log shows {len(gpu['gpus'])} GPUs, expected {opts.gpus}")
    p2p = dig(comparisons, "nvlink_off", "nccl_p2p_disable_recorded")
    if p2p is not None and p2p != "1":
        alarms.append(f"nvlink_off: run_meta.txt records NCCL_P2P_DISABLE={p2p!r}, not '1': P2P was not off")
    for check, c in comparisons["abort_checks"].items():
        if c.get("pass") is False:
            alarms.append(f"spec 7 abort check failed: {check}")
    names = ("skip", "seq_length", "gpus", "p_active", "peak_tflops", "sizes")
    return {"options": {k: getattr(opts, k) for k in names},
            "inputs": {"runs": {n: str(p) for n, p in runs_spec},
                       "gpu_csv": str(gpu_csv) if gpu else None,
                       "gpu_csv_missing": gpu_note,
                       "nccl": [str(p) for p in nccl_files if p.is_file()],
                       "nccl_missing": [str(p) for p in nccl_files if not p.is_file()]},
            "runs": runs, "gpu": gpu, "nccl": nccl, "comparisons": comparisons,
            "infra": {"gpu_csv_count": len(gpu["gpus"]) if gpu else None, "nproc": nproc, "expected": opts.gpus},
            "alarms": alarms}


def run_spec(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"--run takes NAME=RUN_DIR, not {text!r}")
    return name, Path(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=run_spec, action="append", required=True, metavar="NAME=RUN_DIR",
                    help="a run directory; its log is RUN_DIR.log (repeatable)")
    ap.add_argument("--gpu-csv", type=Path, help="the nvidia-smi logger's CSV (/workspace/gpu.csv)")
    ap.add_argument("--nccl", type=Path, action="append", default=[], help="nccl-tests output (repeatable)")
    ap.add_argument("--sizes", action="store_true", help="measure each iter_* checkpoint directory")
    ap.add_argument("--skip", type=int, default=SKIP, help="iterations left out at the start of each launch")
    ap.add_argument("--seq-length", type=int, default=SEQ_LENGTH, help="when neither run_meta.txt nor the log has it")
    ap.add_argument("--gpus", type=int, default=GPUS, help="the GPU count when neither run_meta.txt nor the log has it;"
                    " also the expected count")
    ap.add_argument("--p-active", type=float, default=P_ACTIVE, help="active parameters per token (6*P MFU)")
    ap.add_argument("--peak-tflops", type=float, default=PEAK_TFLOPS, help="dense BF16 peak per GPU")
    ap.add_argument("--json", type=Path, help="also write the whole report here, as one JSON object")
    args = ap.parse_args(argv)
    names = [n for n, _ in args.run]
    if len(set(names)) != len(names):
        ap.error(f"run names must be unique: {names}")
    report = build_report(args.run, args, args.gpu_csv, args.nccl)
    sys.stdout.write(render(report))
    if args.json:
        args.json.write_text(json.dumps(clean(report), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
