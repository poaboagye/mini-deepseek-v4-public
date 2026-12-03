"""Kernel-time report of profiled Megatron steps, from a PyTorch Profiler trace or an Nsight Systems kernel summary.

Covers these rows of the metrics reference: "Throughput and Efficiency Metrics" (communication fraction, AllToAll time
per MoE layer, AllGather overlap), "Profiling: What to Capture from Profiler" (total step time, NCCL collective time,
GEMM time, memory-bound ops, idle gaps), and "NVLink-Off Comparison" (AllToAll time, communication fraction, step
time).

Inputs
  - A PyTorch Profiler chrome trace. Megatron's --profile --use-pytorch-profiler --profile-step-start S
    --profile-step-end E --profile-ranks 0 records E - S steps and exports them once, to
    RUN_DIR/torch_profile/rank-0.json.gz (training.py, trace_handler). Each step is a ProfilerStep#N range on the
    CPU. Megatron calls prof.step() at the top of each loop pass and the schedule is wait S-1, warmup 1, active
    E - S, so ProfilerStep#N is the pass logged as iteration N (of a run started at 0) and N runs from S to E - 1.
    (An nsys capture with the same S and E covers iterations S+1 to E.) Given a directory, the script looks for the
    trace in it.
  - An Nsight Systems kernel summary: the CSV that
        nsys stats --report cuda_gpu_kern_sum --format csv --output DIR/nsys DIR/nsys.nsys-rep
    writes as DIR/nsys_cuda_gpu_kern_sum.csv ("<basename>_<report>.<format>"). Recent nsys names the columns
    "Time (%)", "Total Time (ns)", "Instances", "Avg (ns)", "Med (ns)", "Min (ns)", "Max (ns)", "StdDev (ns)",
    "Name" (--timeunit changes the unit). The older gpukernsum report has "Time(%)", "Average", "Minimum",
    "Maximum". Both are read. Given the .nsys-rep, the script reads that CSV next to it, or prints the command and
    exits with 2.

Per profiled step (the whole trace if it has no ProfilerStep ranges), from the GPU timeline of one device (the one
with the most GPU time, or --device):
  - step time: the ProfilerStep range, the training loop's wall time;
  - kernel time by category (KERNEL_CATEGORIES below): NCCL by collective, GEMM, attention, the memory-bound kinds,
    the optimizer, DMA copies, and other;
  - communication fraction: time with any NCCL kernel running / step time ("<10% on NVLink", "30-60%" with
    NVLink off). It is split into EXPOSED (no compute kernel runs on any stream) and OVERLAPPED, per collective
    too ("AllGather ... should overlap with compute"). Per collective, op and process group: bytes and bandwidth;
  - idle gaps: time with no kernel, memcpy or memset on any stream, by size, the largest with their neighbours;
  - AllToAll per MoE layer per direction (below);
  - GEMM share ("should DOMINATE step time") and memory-bound share ("if dominant -> torch.compile").
Over all profiled steps it also lists the top kernels by total time. The summary is the median over the steps, so
one slow step (e.g. an iteration with Megatron's manual GC or memory log) does not move it.
An nsys kernel summary has no timeline. It gives the categories and the top kernels as shares of the summed kernel
time; it has no exposed/overlapped split and no idle gaps.
--compare NAME=TRACE (repeatable) prints the runs side by side (v4router, forced_even, nvlink_off, ...): step time,
communication fraction, AllToAll time, GEMM share.

How the timeline numbers are computed (intervals clipped to the step, on one device)
  busy = union of all GPU activity             idle = step - busy; its pieces are the gaps
  comm = union of communication kernels        compute = union of all other kernels (not memcpy/memset)
  exposed = comm - compute                     overlapped = comm & compute     (comm = exposed + overlapped)
  - "% of step" is a union over the step time, so kernels that run at the same time on several streams count once.
    The "ms" columns are sums of kernel durations, as nsys and HTA report them. A kernel that crosses a step
    boundary is split there.
  - A kernel is communication when Kineto tied it to a record_param_comms op, or when its name matches COMM_KERNEL.
    Kineto marks the tie with a "Collective name" argument, or the kernel carries that op's External id. The tie
    also catches NCCL's single-rank kernels, whose names lack "nccl".
  - The collective comes from "Collective name", else from the kernel name. NCCL runs all_to_all_single with split
    sizes (all_to_allv, Megatron's dispatcher) as grouped send/recv. So a kernel name alone says SendRecv.
    --sendrecv-as AllToAll (the default) counts those as AllToAll, which holds without pipeline parallelism (our
    runs).
  - An NCCL kernel's duration includes the wait for the slowest peer, so load imbalance shows up as communication.

AllToAll per MoE layer per direction
  - Megatron's alltoall dispatcher (megatron/core/transformer/moe/token_dispatcher.py at d6316eb45) makes 3 AllToAll
    calls per MoE layer per forward pass: tokens and probs on dispatch (L708, L721), and tokens on combine (L867).
  - The backward pass makes the 3 reverse calls. Full recompute (our runs; --no-full-recompute for the overlap arm)
    runs the forward again, so there are 3 passes.
  - The estimate covers one direction (dispatch or combine; the small probs call is folded into dispatch), one
    layer, one micro-batch and one pass:
        AllToAll time per step / (moe_layers x micro_batches x passes x 2)
    This is the reference's "~2-3 ms per layer per direction per micro-batch". The kernel count is checked against
    moe_layers x micro_batches x passes x 3.

Existing tools that compute the same (cross-checks; none is a dependency here)
  - Holistic Trace Analysis (facebookresearch/HolisticTraceAnalysis), TraceAnalysis(trace_dir=RUN_DIR/torch_profile):
    - get_gpu_kernel_breakdown: COMM/COMP/MEM kernels (names starting "nccl"; Memcpy/Memset; the rest);
    - get_temporal_breakdown: idle/compute/non-compute time, bounded by the first and last kernel, not ProfilerStep;
    - get_comm_comp_overlap: computation while communicating / communication, which is overlapped / comm here;
    - get_idle_time_breakdown: host wait, kernel wait, other.
  - PyTorch's prof.key_averages() tables and torch.profiler._utils.BasicEvaluation (idle time from the kernel queue)
    need the live profiler object. Megatron's trace_handler does not keep it. ui.perfetto.dev opens the trace.
  - Nsight Systems: `nsys stats --report cuda_gpu_kern_sum` is the kernel table. The recipes
    `nsys recipe gpu_gaps --input X.nsys-rep` (GPU idle longer than a threshold) and
    `nsys recipe nccl_gpu_overlap_trace --input X.nsys-rep` (NCCL/compute overlap) give the timeline numbers.

Usage:
  python -I profile_report.py RUN_DIR [--json OUT] [--moe-layers 16] [--micro-batches 8] [--no-full-recompute]
  python -I profile_report.py RUN_DIR/nsys.nsys-rep [--steps 2] [--gpus 1]
  python -I profile_report.py --compare forced_even=RUNS/forced_even --compare nvlink_off=RUNS/nvlink_off \
         --compare v4=RUNS/pretrain      (the V4 arm takes the nsys capture; the main run has V4's timeline)
"""

import argparse
import bisect
import csv
import functools
import gzip
import json
import re
import shlex
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

# A kernel is communication if Kineto tied it to a record_param_comms op, or if its name matches this. NCCL
# (ncclDevKernel_*, ncclKernel_*, NCCL's single-rank oneRankReduce) and DeepEP / HybridEP's dispatch and combine.
COMM_KERNEL = re.compile(r"nccl|onerankreduce|deep_ep|hybrid_ep")

# The collective of a communication kernel. It is matched on PyTorch's "Collective name" (all_to_allv,
# _allgather_base, allgather_into_tensor_coalesced, reduce_scatter_tensor_coalesced, allreduce, send, recv, ...), or
# without one on the kernel name (ncclDevKernel_AllGather_RING_LL, ncclKernel_ReduceScatter_...,
# ncclDevKernel_SendRecv). The first match wins. Anything else (Broadcast, Reduce, barrier, single-rank kernels) is
# "other".
COLLECTIVES = [(name, re.compile(rx)) for name, rx in (
    ("AllToAll", r"alltoall|all_to_all|deep_ep|hybrid_ep"),
    ("AllGather", r"allgather|all_gather"),
    ("ReduceScatter", r"reducescatter|reduce_scatter"),
    ("AllReduce", r"allreduce|all_reduce"),
    ("SendRecv", r"sendrecv|send|recv"),
)]

# Compute kernels: (category, regex on the lower-cased kernel name), and the first match wins. The part before ":"
# is the group: gemm, attention, memory (memory-bound) or optimizer.
# The order matters:
#   - the optimizer comes before the norms (multi_tensor_l2norm);
#   - attention comes before GEMM (FlashAttention-3 and fmha kernels are CUTLASS kernels);
#   - named norms and activations come before torch.compile's generic Triton kernels;
#   - the Triton kernels come before the indexing words their names carry.
# The top-kernel table shows each kernel's category. When a kernel lands in "other", add a row or a word here.
#
#   category                  examples
#   optimizer                 multi_tensor_apply (TE/Apex Adam, the L2 norm for clipping, scaling), *adam*
#   attention                 cuDNN sdpa (cudnn_generated_*_sdpa_*_flash_*, compute_dot_do_o, convert_dq),
#                             flash_fwd/flash_bwd, FlashAttnFwdSm90, fmha_cutlass*, *attention*, *attn*
#   gemm                      nvjet_* (cuBLAS 12.8+), sm90_xmma_gemm_*, ampere_*gemm*, cutlass*, cublas*, gemv,
#                             splitKreduce, grouped GEMM, DeepGEMM, triton_tem_* (torch.compile's matmul templates)
#   memory:norm               rmsnorm/layernorm (TE normalization::*, apex cuApply*), rsqrt (a compiled RMSNorm)
#   memory:activation         swiglu, silu, gelu, swish, geglu, relu, sigmoid (eager or compiled)
#   memory:triton_fused       triton_poi_/red_/per_/for_/spl_: torch.compile's other fused kernels (for example
#                             Megatron's fused cross-entropy over the vocabulary)
#   memory:permute_sort_topk  MoE routing: permute/unpermute, row_id_map, sort (radix, bitonic), topk,
#                             gather/scatter/index, histogram, bincount, cumsum/scan; also the embedding's lookup
#                             and backward (compute_grad_weight, krn_partial_segment_offset, ...)
#   memory:copy_cast          copies and dtype casts (direct_copy, bfloat16_copy, CatArrayBatchedCopy), transpose
#   memory:elementwise        elementwise/vectorized/unrolled kernels, reduce_kernel, fill, softmax, cross_entropy,
#                             rope, dropout
#   memcpy                    gpu_memcpy / gpu_memset events (the DMA engines, not kernels)
#   other                     anything else
KERNEL_CATEGORIES = [(category, re.compile(rx)) for category, rx in (
    ("optimizer", r"multi_tensor|adam"),
    ("attention", r"flash|fmha|sdpa|attention|attn|dot_do_o|convert_dq|masked_softmax"),
    ("gemm", r"gemm|nvjet|cutlass|xmma|cublas|gemv|splitkreduce|triton_tem_"),
    ("memory:norm", r"rms_?norm|layer_?norm|normalization|rsqrt|cuapply|gammabeta"),
    ("memory:activation", r"swiglu|silu|gelu|swish|geglu|reglu|relu|sigmoid"),
    ("memory:triton_fused", r"^triton_(poi|red|per|for|spl)_"),
    ("memory:permute_sort_topk", r"permut|row_id_map|sort|topk|top_k|gather|scatter|index|embedding|grad_weight|"
                                 r"partial_segment|partials_per_segment|histogram|bincount|cumsum|scan"),
    ("memory:copy_cast", r"copy|cast_|_cast|transpose"),
    ("memory:elementwise", r"element|reduce|vectorized|unrolled|functor|fill|softmax|cross_?entropy|"
                           r"rope|rotary|dropout"),
)]
GROUPS = ("comm", "gemm", "attention", "memory", "optimizer", "memcpy", "other")

# Chrome-trace categories of GPU activity (Kineto's names, and older PyTorch's capitalised ones).
GPU_EVENT_KINDS = {"kernel": "kernel", "gpu_memcpy": "memcpy", "gpu_memset": "memset",
                   "memcpy": "memcpy", "memset": "memset"}
DTYPE_BYTES = {"double": 8, "float64": 8, "long": 8, "int64": 8, "float": 4, "float32": 4, "int": 4, "int32": 4,
               "bfloat16": 2, "half": 2, "float16": 2, "short": 2, "char": 1, "byte": 1, "bool": 1,
               "float8_e4m3fn": 1, "float8_e5m2": 1}
A2A_CALLS_PER_LAYER_PASS = 3  # tokens + probs on dispatch, tokens on combine (token_dispatcher.py L708, L721, L867)
GAP_BUCKETS_US = ((0.0, 10.0, "<10 us"), (10.0, 100.0, "10-100 us"), (100.0, 1000.0, "0.1-1 ms"),
                  (1000.0, float("inf"), ">=1 ms"))
STEP_NAME = re.compile(r"^ProfilerStep#\d+$")
EPS = 1e-6  # microseconds


@dataclass(frozen=True)
class Assumptions:
    """What the AllToAll estimate assumes about the run; the defaults are our 8 x H100 runs."""
    moe_layers: int = 16
    micro_batches: int = 8  # per step and rank: global batch / (micro batch x data-parallel size) = 512 / (8 x 8)
    full_recompute: bool = True  # the forward runs twice: 3 passes per micro-batch, else 2
    sendrecv_as: str = "AllToAll"

    @property
    def passes(self) -> int:
        return 3 if self.full_recompute else 2


@dataclass(slots=True)
class Activity:
    """One GPU activity (kernel, memcpy or memset); times in microseconds. op/pg/nbytes: communication only."""
    start: float
    end: float
    name: str
    category: str
    op: str | None = None  # PyTorch's collective name, e.g. all_to_allv
    pg: str | None = None  # the process group's description, e.g. EXPERT_MODEL_PARALLEL_GROUP
    nbytes: float | None = None  # the larger of the input and output message


class NeedNsysStats(Exception):
    """A .nsys-rep without its kernel-summary CSV: the message is the nsys command that writes it."""


# ---- classification ----

def group_of(category: str) -> str:
    return category.partition(":")[0]


def collective_of(text: str) -> str:
    """AllToAll, AllGather, ReduceScatter, AllReduce, SendRecv or other, from a collective or kernel name."""
    low = text.lower()
    return next((name for name, rx in COLLECTIVES if rx.search(low)), "other")


@functools.lru_cache(maxsize=None)
def classify(name: str, kind: str = "kernel", op: str | None = None, sendrecv_as: str = "AllToAll") -> str:
    """The category of a GPU activity. kind: kernel, memcpy or memset. op: PyTorch's "Collective name", if any."""
    if op is not None:
        return "comm:" + collective_of(op)
    low = name.lower()
    if COMM_KERNEL.search(low):
        collective = collective_of(low)
        return "comm:" + (sendrecv_as if collective == "SendRecv" else collective)
    if kind != "kernel":
        return "memcpy"
    return next((category for category, rx in KERNEL_CATEGORIES if rx.search(low)), "other")


# ---- interval arithmetic: lists of (start, end), merged = sorted and disjoint ----

def merge(intervals) -> list[tuple[float, float]]:
    """The union of intervals, as sorted disjoint intervals (empty ones dropped)."""
    out: list[list[float]] = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def length(merged) -> float:
    return sum(e - s for s, e in merged)


def intersect(a, b) -> list[tuple[float, float]]:
    """a & b, for merged a and b."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def subtract(a, b) -> list[tuple[float, float]]:
    """a - b, for merged a and b."""
    out, j = [], 0
    for s, e in a:
        while j < len(b) and b[j][1] <= s:
            j += 1
        cur, k = s, j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                out.append((cur, b[k][0]))
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            out.append((cur, e))
    return out


def gaps(merged, lo: float, hi: float) -> list[tuple[float, float]]:
    """The pieces of [lo, hi] that merged does not cover."""
    return subtract([(lo, hi)], merged)


# ---- reading a PyTorch Profiler trace ----

def load_trace(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def comm_meta(args: dict) -> tuple[str, str | None, float | None]:
    """(collective name, process group, message bytes) from record_param_comms arguments."""
    elem = DTYPE_BYTES.get(str(args.get("dtype", "")).lower())
    nelems = max(_number(args.get("In msg nelems")), _number(args.get("Out msg nelems")))
    pg = args.get("Process Group Description") or args.get("Process Group Name")
    return str(args["Collective name"]), (str(pg) if pg else None), (nelems * elem if elem and nelems else None)


def trace_activities(trace: dict, sendrecv_as: str = "AllToAll") -> dict:
    """The GPU activities of a chrome trace, by device, sorted by start."""
    events = trace.get("traceEvents", [])
    comm_ops = {}  # External id -> arguments of the record_param_comms CPU op
    for e in events:
        args = e.get("args") or {}
        if e.get("name") == "record_param_comms" and "Collective name" in args and "External id" in args:
            comm_ops[args["External id"]] = args
    names: dict[str, str] = {}
    by_device: dict = defaultdict(list)
    for e in events:
        kind = GPU_EVENT_KINDS.get(str(e.get("cat", "")).lower())
        if kind is None or e.get("ph") != "X":
            continue
        args = e.get("args") or {}
        meta = args if "Collective name" in args else comm_ops.get(args.get("External id"))
        op, pg, nbytes = comm_meta(meta) if meta else (None, None, None)
        name = names.setdefault(e["name"], e["name"])  # one string per distinct name
        start = float(e["ts"])
        by_device[args.get("device", e.get("pid"))].append(Activity(
            start, start + float(e.get("dur", 0.0)), name, classify(name, kind, op, sendrecv_as), op, pg, nbytes))
    for acts in by_device.values():
        acts.sort(key=lambda a: a.start)
    return dict(by_device)


def profiler_steps(trace: dict) -> list[tuple[str, float, float]]:
    """(name, start, end) of each ProfilerStep#N range on the CPU, in time order (their GPU copies are skipped)."""
    steps = {}
    for e in trace.get("traceEvents", []):
        if (e.get("ph") == "X" and str(e.get("cat", "")).lower() != "gpu_user_annotation"
                and STEP_NAME.match(str(e.get("name", "")))):
            start = float(e["ts"])
            steps.setdefault(e["name"], (e["name"], start, start + float(e.get("dur", 0.0))))
    return sorted(steps.values(), key=lambda s: s[1])


class Timeline:
    """The activities of one device, with the activity just before and just after a time."""

    def __init__(self, acts: list[Activity]):
        self.acts = sorted(acts, key=lambda a: a.start)
        self.starts = [a.start for a in self.acts]
        self.by_end = sorted(self.acts, key=lambda a: a.end)
        self.ends = [a.end for a in self.by_end]

    def before(self, t: float) -> Activity | None:
        i = bisect.bisect_right(self.ends, t + EPS)
        return self.by_end[i - 1] if i else None

    def after(self, t: float) -> Activity | None:
        i = bisect.bisect_left(self.starts, t - EPS)
        return self.acts[i] if i < len(self.acts) else None


def window(acts: list[Activity], lo: float, hi: float) -> list[tuple[float, float, Activity]]:
    """The activities that start in [lo, hi) or run into it, clipped to it."""
    return [(max(a.start, lo), min(a.end, hi), a) for a in acts if lo <= a.start < hi or a.start < lo < a.end]


# ---- one step ----

def _stats(intervals: list, total_us: float, wall_us: float) -> dict:
    time = sum(e - s for s, e in intervals)
    busy = length(merge(intervals))
    return {"count": len(intervals), "time_ms": time / 1e3, "busy_ms": busy / 1e3,
            "pct_time": time / total_us if total_us else 0.0, "pct_step": busy / wall_us if wall_us else 0.0}


def _short(name: str | None, width: int = 70) -> str:
    """A kernel name without "void " and its parameter list, cut to width."""
    if name is None:
        return "-"
    s = name[5:] if name.startswith("void ") else name
    if s.endswith(")"):  # drop "(int, T2, ...)", not the "(Pinned -> Device)" of a memcpy
        depth = 0
        for i in range(len(s) - 1, -1, -1):
            depth += {")": 1, "(": -1}.get(s[i], 0)
            if depth == 0:
                s = s[:i] if i and s[i - 1] != " " else s
                break
    return s if len(s) <= width else s[:width - 3] + "..."


def alltoall_estimate(collectives: dict, cfg: Assumptions) -> dict:
    """AllToAll per step, and per MoE layer per direction (see the module docstring)."""
    a2a = collectives.get("AllToAll", {})
    n, t = a2a.get("count", 0), a2a.get("time_ms", 0.0)
    slots = cfg.moe_layers * cfg.micro_batches * cfg.passes * 2
    return {"kernels": n, "time_ms": t, "exposed_ms": a2a.get("exposed_ms"),
            "expected_kernels": cfg.moe_layers * cfg.micro_batches * cfg.passes * A2A_CALLS_PER_LAYER_PASS,
            "calls_per_layer_per_micro_batch": n / (cfg.moe_layers * cfg.micro_batches),
            "ms_per_layer_per_direction": t / (2 * cfg.moe_layers) if n else None,
            "ms_per_op": t / slots if n else None,
            "mean_kernel_ms": t / n if n else None}


def step_report(win: list[tuple[float, float, Activity]], lo: float, hi: float, cfg: Assumptions,
                timeline: Timeline | None = None, n_gaps: int = 5) -> dict:
    """The metrics of one step [lo, hi) from its clipped activities (see the module docstring)."""
    wall = hi - lo
    total = sum(e - s for s, e, _ in win)
    by_cat: dict[str, list] = defaultdict(list)
    for s, e, a in win:
        by_cat[a.category].append((s, e))
    by_group: dict[str, list] = defaultdict(list)
    for category, iv in by_cat.items():
        by_group[group_of(category)] += iv
    categories = {c: _stats(iv, total, wall) for c, iv in sorted(by_cat.items())}
    groups = {g: _stats(by_group[g], total, wall) for g in GROUPS if g in by_group}

    busy = merge((s, e) for s, e, _ in win)
    comm = merge(by_group.get("comm", []))
    compute = merge(iv for g in GROUPS if g not in ("comm", "memcpy") for iv in by_group.get(g, []))
    exposed, overlapped = length(subtract(comm, compute)), length(intersect(comm, compute))
    collectives = {}
    for category, iv in sorted(by_cat.items()):
        if group_of(category) == "comm":
            m = merge(iv)
            collectives[category[5:]] = {
                "count": len(iv), "time_ms": sum(e - s for s, e in iv) / 1e3, "busy_ms": length(m) / 1e3,
                "exposed_ms": length(subtract(m, compute)) / 1e3, "overlapped_ms": length(intersect(m, compute)) / 1e3}
    ops: dict[tuple, list] = defaultdict(lambda: [0, 0.0, 0.0])
    for s, e, a in win:
        if group_of(a.category) == "comm":
            row = ops[(a.category[5:], a.op or "-", a.pg or "-")]
            row[0] += 1
            row[1] += e - s
            row[2] += a.nbytes or 0.0
    comm_ops = [{"collective": c, "op": op, "group": pg, "count": n, "time_ms": t / 1e3,
                 "mbytes": b / 1e6 if b else None, "algbw_gbps": b / t / 1e3 if b and t else None}
                for (c, op, pg), (n, t, b) in sorted(ops.items(), key=lambda kv: -kv[1][1])]

    idle = gaps(busy, lo, hi)
    buckets = [{"range": label, "count": sum(1 for s, e in idle if a <= e - s < b),
                "ms": sum(e - s for s, e in idle if a <= e - s < b) / 1e3} for a, b, label in GAP_BUCKETS_US]
    largest = []
    for s, e in sorted(idle, key=lambda g: g[0] - g[1])[:n_gaps]:
        before, after = (timeline.before(s), timeline.after(e)) if timeline else (None, None)
        largest.append({"at_ms": (s - lo) / 1e3, "ms": (e - s) / 1e3,
                        "before": before.name if before else None, "after": after.name if after else None})

    share = lambda g: groups[g]["pct_step"] if g in groups else 0.0  # noqa: E731
    pct_time = lambda g: groups[g]["pct_time"] if g in groups else 0.0  # noqa: E731
    return {
        "wall_ms": wall / 1e3, "busy_ms": length(busy) / 1e3, "idle_ms": length(idle) / 1e3,
        "idle_fraction": length(idle) / wall if wall else 0.0,
        "comm_time_ms": groups.get("comm", {}).get("time_ms", 0.0), "comm_busy_ms": length(comm) / 1e3,
        "comm_fraction": length(comm) / wall if wall else 0.0,
        "exposed_comm_ms": exposed / 1e3, "exposed_comm_fraction": exposed / wall if wall else 0.0,
        "overlapped_comm_ms": overlapped / 1e3, "comm_overlap_share": overlapped / length(comm) if comm else None,
        "gemm_share": share("gemm"), "memory_share": share("memory"), "attention_share": share("attention"),
        "optimizer_share": share("optimizer"),
        "comm_pct_time": pct_time("comm"), "gemm_pct_time": pct_time("gemm"), "memory_pct_time": pct_time("memory"),
        "largest_group": max(groups, key=lambda g: groups[g]["busy_ms"]) if groups else None,
        "groups": groups, "categories": categories, "collectives": collectives, "comm_ops": comm_ops,
        "alltoall": alltoall_estimate(collectives, cfg),
        "gaps": {"count": len(idle), "buckets": buckets, "largest": largest},
    }


# ---- over the steps ----

SUMMARY_KEYS = ("wall_ms", "idle_fraction", "comm_fraction", "exposed_comm_fraction", "comm_overlap_share",
                "gemm_share", "memory_share", "attention_share", "optimizer_share",
                "comm_pct_time", "gemm_pct_time", "memory_pct_time")


def _median(values) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def summarize(steps: list[dict]) -> dict:
    """The median of each step metric over the steps."""
    out = {k: _median(s[k] for s in steps) for k in SUMMARY_KEYS}
    for k in ("time_ms", "exposed_ms", "kernels", "ms_per_op", "ms_per_layer_per_direction"):
        out[f"alltoall_{k}"] = _median(s["alltoall"][k] for s in steps)
    out["allgather_ms"] = _median(s["collectives"].get("AllGather", {}).get("time_ms", 0.0) for s in steps)
    out["allgather_exposed_ms"] = _median(s["collectives"].get("AllGather", {}).get("exposed_ms", 0.0) for s in steps)
    out["group_shares"] = {g: _median(s["groups"].get(g, {}).get("pct_step", 0.0) for s in steps)
                           for g in GROUPS if any(g in s["groups"] for s in steps)}
    return out


def combine(steps: list[dict]) -> dict:
    """Categories, groups, collectives and comm ops summed over the steps; shares over the summed step time."""
    wall = sum(s["wall_ms"] for s in steps)
    total = sum(v["time_ms"] for s in steps for v in s["categories"].values())

    def add(key: str) -> dict:
        acc: dict = {}
        for s in steps:
            for name, v in s[key].items():
                row = acc.setdefault(name, defaultdict(float))
                for field, x in v.items():
                    if isinstance(x, (int, float)) and not field.startswith("pct_"):
                        row[field] += x
        for row in acc.values():
            if "busy_ms" in row and key != "collectives":
                row["pct_step"] = row["busy_ms"] / wall if wall else 0.0
                row["pct_time"] = row["time_ms"] / total if total else 0.0
        return {k: dict(v) for k, v in acc.items()}

    ops: dict = {}
    for s in steps:
        for r in s["comm_ops"]:
            row = ops.setdefault((r["collective"], r["op"], r["group"]), {"count": 0, "time_ms": 0.0, "mbytes": 0.0})
            row["count"] += r["count"]
            row["time_ms"] += r["time_ms"]
            row["mbytes"] += r["mbytes"] or 0.0
    comm_ops = [{"collective": c, "op": op, "group": pg, **v,
                 "algbw_gbps": v["mbytes"] / v["time_ms"] if v["mbytes"] and v["time_ms"] else None}
                for (c, op, pg), v in sorted(ops.items(), key=lambda kv: -kv[1]["time_ms"])]
    return {"steps": len(steps), "wall_ms": wall, "groups": add("groups"), "categories": add("categories"),
            "collectives": add("collectives"), "comm_ops": comm_ops}


def top_kernels(rows, n: int) -> list[dict]:
    """The n kernels with the most total time, from (name, category, count, time_us) rows."""
    agg: dict[str, list] = {}
    for name, category, count, time in rows:
        r = agg.setdefault(name, [category, 0, 0.0])
        r[1] += count
        r[2] += time
    total = sum(r[2] for r in agg.values())
    best = sorted(agg.items(), key=lambda kv: -kv[1][2])[:n]
    return [{"name": name, "category": c, "count": k, "time_ms": t / 1e3, "mean_us": t / k if k else None,
             "pct_time": t / total if total else 0.0} for name, (c, k, t) in best]


def notes_for(steps: list[dict], summary: dict, cfg: Assumptions, world_size=None) -> list[str]:
    """Plain-words observations against the reference's targets."""
    notes = []
    median = summary["wall_ms"]
    for s in steps:
        if median and s["wall_ms"] > 1.25 * median:
            notes.append(f"{s['step']} took {s['wall_ms']:.1f} ms, {s['wall_ms'] / median:.2f}x the median step: "
                         "check what else ran at that iteration (manual GC, memory log, evaluation, checkpoint); "
                         "the summary is the median")
    if world_size == 1:
        notes.append("world size 1: no inter-GPU communication in this trace (NCCL ran single-rank kernels only)")
    elif summary["comm_fraction"] is not None:
        comm = summary["comm_fraction"]
        notes.append(f"communication {100 * comm:.1f}% of the step: {'within' if comm < 0.10 else 'above'} the <10% "
                     "NVLink target (NVLink off: 30-60% expected)")
    shares = summary["group_shares"]
    if shares:
        largest = max(shares, key=lambda g: shares[g])
        if largest != "gemm":
            tail = "; memory-bound ops dominate -> torch.compile" if largest == "memory" else ""
            notes.append(f"GEMM does not dominate: the largest kernel group is {largest} ({100 * shares[largest]:.1f}% "
                         f"of the median step, GEMM {100 * shares.get('gemm', 0.0):.1f}%){tail}")
    a2a = [s["alltoall"]["kernels"] for s in steps]
    expected = steps[0]["alltoall"]["expected_kernels"] if steps else 0
    if any(a2a) and any(k != expected for k in a2a):
        notes.append(f"AllToAll kernels per step {a2a} differ from the expected {expected} ({cfg.moe_layers} layers x "
                     f"{cfg.micro_batches} micro-batches x {cfg.passes} passes x {A2A_CALLS_PER_LAYER_PASS} calls): "
                     "check --moe-layers, --micro-batches and --full-recompute")
    return notes


def analyze_trace(trace: dict, cfg: Assumptions, top: int = 20, n_gaps: int = 5, device=None) -> dict:
    """The report of a PyTorch Profiler trace: per step, the median summary, all-step tables and top kernels."""
    by_device = trace_activities(trace, cfg.sendrecv_as)
    if not by_device:
        raise ValueError("no GPU kernels in the trace")
    if device is None:
        device = max(by_device, key=lambda d: sum(a.end - a.start for a in by_device[d]))
    elif device not in by_device:
        raise ValueError(f"no GPU activity on device {device} (devices: {sorted(map(str, by_device))})")
    acts = by_device[device]
    timeline = Timeline(acts)
    steps = profiler_steps(trace) or [("whole trace", acts[0].start, max(a.end for a in acts))]
    records, kernel_rows = [], []
    for name, lo, hi in steps:
        win = window(acts, lo, hi)
        records.append({"step": name, "start_us": lo, **step_report(win, lo, hi, cfg, timeline, n_gaps)})
        kernel_rows += [(a.name, a.category, 1, e - s) for s, e, a in win]
    summary, all_steps = summarize(records), combine(records)
    dist = trace.get("distributedInfo") or {}
    props = next((p for p in trace.get("deviceProperties", []) if p.get("id") == device), {})
    return {"source": "pytorch_trace", "device": device, "device_name": props.get("name"),
            "rank": dist.get("rank"), "world_size": dist.get("world_size"), "nccl_version": dist.get("nccl_version"),
            "assumptions": {**asdict(cfg), "passes": cfg.passes}, "summary": summary, "all_steps": all_steps,
            "steps": records, "top_kernels": top_kernels(kernel_rows, top),
            "notes": notes_for(records, summary, cfg, dist.get("world_size"))}


# ---- reading an nsys cuda_gpu_kern_sum CSV ----

UNIT_TO_US = {"ns": 1e-3, "us": 1.0, "\u00b5s": 1.0, "\u03bcs": 1.0, "ms": 1e3, "s": 1e6}


def _unit_us(header: str) -> float:
    """Microseconds per unit of a column header such as "Total Time (ns)"; nanoseconds when there is no unit."""
    m = re.search(r"\(([^)]*)\)\s*$", header)
    return UNIT_TO_US.get(m.group(1).strip().lower(), 1e-3) if m else 1e-3


def read_kern_sum_csv(path: Path) -> list[dict]:
    """Rows (name, instances, total_us) of an nsys cuda_gpu_kern_sum (or older gpukernsum) CSV."""
    rows = list(csv.reader(path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff").splitlines()))
    for i, row in enumerate(rows):
        low = [c.strip().lower() for c in row]
        if "name" in low and any(c.startswith("total time") for c in low):
            header, body = [c.strip() for c in row], rows[i + 1:]
            break
    else:
        raise ValueError(f"{path}: no cuda_gpu_kern_sum header (columns 'Total Time (ns)' ... 'Name')")
    low = [c.lower() for c in header]
    j_name = low.index("name")
    j_total = next(j for j, c in enumerate(low) if c.startswith("total time"))
    j_count = next((j for j, c in enumerate(low) if c.split(" (")[0] in ("instances", "count", "calls", "num calls")),
                   None)
    unit = _unit_us(header[j_total])
    out = []
    for row in body:
        if len(row) <= max(j_name, j_total) or not row[j_name].strip():
            continue
        try:
            total = float(row[j_total].replace(",", "").strip()) * unit
            count = int(float(row[j_count].replace(",", "").strip())) if j_count is not None else 1
        except ValueError:
            continue
        out.append({"name": row[j_name].strip(), "instances": count, "total_us": total})
    return out


def analyze_kern_sum(rows: list[dict], cfg: Assumptions, top: int = 20, steps: int | None = None,
                     gpus: int = 1) -> dict:
    """The report of an nsys kernel summary: categories and top kernels as shares of the summed kernel time."""
    if not rows:
        raise ValueError("no kernels in the kernel summary")
    total = sum(r["total_us"] for r in rows)
    per = steps * gpus if steps else None

    def stats(items) -> dict:
        t = sum(r["total_us"] for r in items)
        return {"count": sum(r["instances"] for r in items), "time_ms": t / 1e3, "pct_time": t / total,
                "ms_per_step_per_gpu": t / 1e3 / per if per else None}

    by_cat: dict[str, list] = defaultdict(list)
    for r in rows:
        by_cat[classify(r["name"], "kernel", None, cfg.sendrecv_as)].append(r)
    categories = {c: stats(items) for c, items in sorted(by_cat.items())}
    groups = {g: stats([r for c, items in by_cat.items() if group_of(c) == g for r in items])
              for g in GROUPS if any(group_of(c) == g for c in by_cat)}
    collectives = {c[5:]: v for c, v in categories.items() if group_of(c) == "comm"}
    a2a = collectives.get("AllToAll", {})
    n = a2a.get("count", 0) / per if per else None
    t = a2a.get("ms_per_step_per_gpu")
    estimate = {"kernels": n, "time_ms": t, "capture_time_ms": a2a.get("time_ms", 0.0), "exposed_ms": None,
                "expected_kernels": cfg.moe_layers * cfg.micro_batches * cfg.passes * A2A_CALLS_PER_LAYER_PASS,
                "ms_per_op": t / (cfg.moe_layers * cfg.micro_batches * cfg.passes * 2) if t else None,
                "ms_per_layer_per_direction": t / (2 * cfg.moe_layers) if t else None}
    pct = lambda g: groups[g]["pct_time"] if g in groups else 0.0  # noqa: E731
    summary = {k: None for k in SUMMARY_KEYS}
    summary.update({"comm_pct_time": pct("comm"), "gemm_pct_time": pct("gemm"), "memory_pct_time": pct("memory"),
                    "alltoall_time_ms": t, "alltoall_kernels": n, "alltoall_ms_per_op": estimate["ms_per_op"],
                    "alltoall_ms_per_layer_per_direction": estimate["ms_per_layer_per_direction"],
                    "alltoall_exposed_ms": None, "allgather_exposed_ms": None, "group_shares": None,
                    "allgather_ms": collectives.get("AllGather", {}).get("ms_per_step_per_gpu")})
    notes = ["a kernel summary has no timeline: no exposed/overlapped communication and no idle gaps (use the "
             "PyTorch trace, or `nsys recipe nccl_gpu_overlap_trace` / `nsys recipe gpu_gaps` on the .nsys-rep)",
             "shares are of the summed kernel time, not of the step: kernels that overlap in time count twice"]
    if not per:
        notes.append("give --steps (and --gpus, if the capture holds several ranks) for times per step per GPU")
    return {"source": "nsys_cuda_gpu_kern_sum", "steps_in_capture": steps, "gpus": gpus,
            "assumptions": {**asdict(cfg), "passes": cfg.passes}, "kernel_time_ms": total / 1e3,
            "summary": summary, "groups": groups, "categories": categories, "collectives": collectives,
            "alltoall": estimate,
            "top_kernels": top_kernels([(r["name"], classify(r["name"], "kernel", None, cfg.sendrecv_as),
                                         r["instances"], r["total_us"]) for r in rows], top),
            "notes": notes}


# ---- inputs ----

def kern_sum_csv_for(rep: Path) -> Path:
    """Where nsys_stats_command(rep) writes the kernel summary."""
    return rep.with_name(rep.stem + "_cuda_gpu_kern_sum.csv")


def nsys_stats_command(rep: Path) -> str:
    prefix = rep.with_name(rep.stem)
    return (f"nsys stats --report cuda_gpu_kern_sum --format csv --output {shlex.quote(str(prefix))} "
            f"{shlex.quote(str(rep))}")


def resolve(path: Path) -> Path:
    """A run directory means Megatron's trace in it; a .nsys-rep means its kernel-summary CSV."""
    if path.is_dir():
        for candidate in (path / "torch_profile" / "rank-0.json.gz", path / "rank-0.json.gz"):
            if candidate.exists():
                return candidate
        raise ValueError(f"{path}: no torch_profile/rank-0.json.gz or rank-0.json.gz in it")
    if path.suffix in (".nsys-rep", ".qdrep"):
        csv_path = kern_sum_csv_for(path)
        if not csv_path.exists():
            raise NeedNsysStats(nsys_stats_command(path))
        return csv_path
    return path


def analyze(path: Path, cfg: Assumptions, top: int = 20, n_gaps: int = 5, device=None, steps=None,
            gpus: int = 1) -> dict:
    path = resolve(path)
    if path.suffix == ".csv":
        rep = analyze_kern_sum(read_kern_sum_csv(path), cfg, top, steps, gpus)
    else:
        rep = analyze_trace(load_trace(path), cfg, top, n_gaps, device)
    return {"input": path.name, **rep}


# ---- Markdown ----

def _pct(x) -> str:
    if x is None:
        return "-"
    v = 100 * x
    return f"{v:.2g}%" if 0 < v < 0.1 else f"{v:.1f}%"


def _ms(x) -> str:
    if x is None:
        return "-"
    return f"{x:.1f}" if abs(x) >= 100 else f"{x:.2f}" if abs(x) >= 1 else f"{x:.3f}"


def _table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return out + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def _category_rows(groups: dict, categories: dict, cells) -> list[list]:
    """Each group in bold, then its categories (a category that is its own group is not repeated)."""
    rows = []
    for g, v in sorted(groups.items(), key=lambda kv: -kv[1]["time_ms"]):
        rows.append([f"**{g}**"] + cells(v))
        rows += [[c] + cells(cv) for c, cv in sorted(categories.items(), key=lambda kv: -kv[1]["time_ms"])
                 if group_of(c) == g and c != g]
    return rows


def _top_table(kernels: list[dict]) -> list[str]:
    return _table(["#", "kernel", "category", "count", "total ms", "mean us", "% of kernel time"],
                  [[i + 1, f"`{_short(k['name'])}`", k["category"], k["count"], _ms(k["time_ms"]),
                    f"{k['mean_us']:.1f}" if k["mean_us"] is not None else "-", _pct(k["pct_time"])]
                   for i, k in enumerate(kernels)])


def render_trace(rep: dict) -> str:
    s, steps, all_ = rep["summary"], rep["steps"], rep["all_steps"]
    n, cfg = all_["steps"], rep["assumptions"]
    out = [f"# Profile report: {rep['input']}", "",
           f"PyTorch Profiler trace, device {rep['device']} ({rep.get('device_name') or 'unknown GPU'}), rank "
           f"{rep.get('rank')} of world size {rep.get('world_size')}, NCCL {rep.get('nccl_version')}. "
           f"{n} step(s): {steps[0]['step']} ... {steps[-1]['step']}. The summary is the median over the steps; "
           "the category tables are per-step averages.",
           f"AllToAll assumptions: {cfg['moe_layers']} MoE layers x {cfg['micro_batches']} micro-batches x "
           f"{cfg['passes']} passes ("
           + ("forward, recomputed forward, backward" if cfg["full_recompute"] else "forward, backward")
           + f") x 2 directions; SendRecv kernels without collective metadata count as {cfg['sendrecv_as']}.", "",
           "## Summary (median over steps)", ""]
    a2a = (f"{_ms(s['alltoall_time_ms'])} ms ({_ms(s['alltoall_exposed_ms'])} ms exposed), "
           f"{s['alltoall_kernels']:.0f} kernels" if s["alltoall_kernels"] else "no AllToAll kernels")
    ag = (f"{_ms(s['allgather_ms'])} ms ({_ms(s['allgather_exposed_ms'])} ms exposed)" if s["allgather_ms"]
          else "no AllGather kernels")
    out += _table(["metric", "value", "reference"], [
        ["total step time", f"{_ms(s['wall_ms'])} ms", "minimize"],
        ["communication (any NCCL kernel running)", f"{_pct(s['comm_fraction'])} of step",
         "<10% on NVLink; 30-60% NVLink-off"],
        ["- exposed (no compute kernel running)", f"{_pct(s['exposed_comm_fraction'])} of step",
         "idle gaps: comm not overlapping compute"],
        ["- overlapped with compute", f"{_pct(s['comm_overlap_share'])} of comm", "HTA get_comm_comp_overlap"],
        ["AllToAll per step", a2a, "compare vs forced-even"],
        ["AllToAll per layer per direction per micro-batch (one pass)", f"{_ms(s['alltoall_ms_per_op'])} ms",
         "~2-3 ms (NVLink estimate)"],
        ["AllGather per step", ag, "should overlap with compute"],
        ["GEMM", f"{_pct(s['gemm_share'])} of step", "should DOMINATE step time"],
        ["memory-bound ops", f"{_pct(s['memory_share'])} of step", "if dominant -> torch.compile"],
        ["attention", f"{_pct(s['attention_share'])} of step", ""],
        ["GPU idle (no kernel on any stream)", f"{_pct(s['idle_fraction'])} of step", "idle gaps (nsys row)"]])
    out += ["", "## Per step", ""]
    out += _table(["step", "wall ms", "busy %", "idle %", "comm %", "exposed %", "AllToAll ms", "AllGather ms",
                   "ReduceScatter ms", "GEMM %", "attention %", "memory %", "largest group"],
                  [[r["step"], _ms(r["wall_ms"]), _pct(r["busy_ms"] / r["wall_ms"] if r["wall_ms"] else None),
                    _pct(r["idle_fraction"]), _pct(r["comm_fraction"]), _pct(r["exposed_comm_fraction"]),
                    _ms(r["alltoall"]["time_ms"]), _ms(r["collectives"].get("AllGather", {}).get("time_ms", 0.0)),
                    _ms(r["collectives"].get("ReduceScatter", {}).get("time_ms", 0.0)), _pct(r["gemm_share"]),
                    _pct(r["attention_share"]), _pct(r["memory_share"]), r["largest_group"]] for r in steps])
    out += ["", "## Kernel time by category (per step)", ""]
    out += _table(["group / category", "kernels", "ms", "% of kernel time", "% of step (union)"],
                  _category_rows(all_["groups"], all_["categories"],
                                 lambda v: [f"{v['count'] / n:.0f}", _ms(v["time_ms"] / n), _pct(v["pct_time"]),
                                            _pct(v["pct_step"])]))
    out += ["", "## Communication by collective (per step)", ""]
    coll = all_["collectives"]
    if coll:
        out += _table(["collective", "kernels", "ms (sum)", "busy ms", "exposed ms", "overlapped %"],
                      [[c, f"{v['count'] / n:.0f}", _ms(v["time_ms"] / n), _ms(v["busy_ms"] / n),
                        _ms(v["exposed_ms"] / n), _pct(v["overlapped_ms"] / v["busy_ms"] if v["busy_ms"] else None)]
                       for c, v in sorted(coll.items(), key=lambda kv: -kv[1]["time_ms"])])
        if any(r["op"] != "-" for r in all_["comm_ops"]):
            out += ["", "By op and process group (bandwidth = bytes / kernel time, a lower bound: the kernel time "
                        "includes waiting for peers):", ""]
            out += _table(["collective", "op", "process group", "kernels", "ms", "MB", "GB/s"],
                          [[r["collective"], r["op"], r["group"], f"{r['count'] / n:.0f}", _ms(r["time_ms"] / n),
                            _ms(r["mbytes"] / n) if r["mbytes"] else "-", _ms(r["algbw_gbps"])]
                           for r in all_["comm_ops"]])
    else:
        out.append("No communication kernels.")
    expected = (f"{steps[0]['alltoall']['expected_kernels']} = {cfg['moe_layers']} layers x {cfg['micro_batches']} "
                f"micro-batches x {cfg['passes']} passes x {A2A_CALLS_PER_LAYER_PASS} calls")
    out += ["", "## AllToAll per MoE layer per direction", "",
            f"Median step: {_ms(s['alltoall_time_ms'])} ms in {s['alltoall_kernels']:.0f} kernels (expected "
            f"{expected}). Per layer per direction per step: {_ms(s['alltoall_ms_per_layer_per_direction'])} ms; per "
            f"layer, direction, micro-batch and pass: {_ms(s['alltoall_ms_per_op'])} ms (reference: ~2-3 ms on "
            "NVLink)." if s["alltoall_kernels"] else
            f"No AllToAll kernels in the profiled steps (an expert-parallel step would have {expected}).",
            "", "## Idle gaps (no GPU activity on any stream)", ""]
    out += _table(["gap size"] + [r["step"] for r in steps],
                  [[b[2]] + [f"{r['gaps']['buckets'][i]['count']} / {_ms(r['gaps']['buckets'][i]['ms'])} ms"
                             for r in steps] for i, b in enumerate(GAP_BUCKETS_US)])
    largest = [(r["step"], g) for r in steps for g in r["gaps"]["largest"]]
    if largest:
        out += ["", "The table above is count / ms per gap size. The largest gaps of each step (at: ms from the step "
                    "start):", ""]
        out += _table(["step", "at ms", "gap ms", "previous kernel", "next kernel"],
                      [[st, _ms(g["at_ms"]), _ms(g["ms"]), f"`{_short(g['before'], 50)}`",
                        f"`{_short(g['after'], 50)}`"] for st, g in largest])
    out += ["", f"## Top {len(rep['top_kernels'])} kernels (all {n} steps)", ""]
    out += _top_table(rep["top_kernels"])
    if rep["notes"]:
        out += ["", "## Notes", ""] + [f"- {x}" for x in rep["notes"]]
    return "\n".join(out) + "\n"


def render_kern_sum(rep: dict) -> str:
    s, cfg = rep["summary"], rep["assumptions"]
    a2a = (f"{_ms(s['alltoall_time_ms'])} ms per step per GPU" if rep["steps_in_capture"]
           else f"{_ms(rep['alltoall']['capture_time_ms'])} ms in the capture (--steps gives per step)")
    out = [f"# Profile report: {rep['input']}", "",
           f"Nsight Systems kernel summary (cuda_gpu_kern_sum): {_ms(rep['kernel_time_ms'])} ms of kernel time"
           + (f" over {rep['steps_in_capture']} step(s) x {rep['gpus']} GPU(s)." if rep["steps_in_capture"] else "."),
           "", "## Summary", ""]
    out += _table(["metric", "value", "reference"], [
        ["communication (NCCL kernel time)", f"{_pct(s['comm_pct_time'])} of kernel time", "<10% of step on NVLink"],
        ["AllToAll", a2a, "compare vs forced-even"],
        ["AllToAll per layer per direction per micro-batch (one pass)", f"{_ms(s['alltoall_ms_per_op'])} ms",
         f"~2-3 ms ({cfg['moe_layers']} layers x {cfg['micro_batches']} micro-batches x {cfg['passes']} passes)"],
        ["GEMM", f"{_pct(s['gemm_pct_time'])} of kernel time", "should DOMINATE"],
        ["memory-bound ops", f"{_pct(s['memory_pct_time'])} of kernel time", "if dominant -> torch.compile"]])
    out += ["", "## Kernel time by category", ""]
    out += _table(["group / category", "instances", "total ms", "ms per step per GPU", "% of kernel time"],
                  _category_rows(rep["groups"], rep["categories"],
                                 lambda v: [v["count"], _ms(v["time_ms"]), _ms(v["ms_per_step_per_gpu"]),
                                            _pct(v["pct_time"])]))
    out += ["", f"## Top {len(rep['top_kernels'])} kernels", ""]
    out += _top_table(rep["top_kernels"])
    out += ["", "## Notes", ""] + [f"- {x}" for x in rep["notes"]]
    return "\n".join(out) + "\n"


def render_compare(runs: list[tuple[str, dict]]) -> str:
    first = runs[0][1]["summary"]["wall_ms"]
    rows = []
    for name, rep in runs:
        s = rep["summary"]
        ratio = f"{s['wall_ms'] / first:.2f}x" if s["wall_ms"] and first else "-"
        rows.append([name, "trace" if rep["source"] == "pytorch_trace" else "nsys csv", _ms(s["wall_ms"]), ratio,
                     _pct(s["comm_fraction"]), _pct(s["exposed_comm_fraction"]), _ms(s["alltoall_time_ms"]),
                     _ms(s["alltoall_ms_per_op"]), _ms(s["allgather_ms"]), _pct(s["gemm_share"]),
                     _pct(s["memory_share"]), _pct(s["idle_fraction"]), _pct(s["comm_pct_time"]),
                     _pct(s["gemm_pct_time"])])
    out = ["# Profile comparison", "",
           "Medians over each run's profiled steps. A2A ms/op: one dispatch or combine of one layer and micro-batch "
           "in one pass (reference ~2-3 ms on NVLink). Kernel summaries (nsys csv) have no step time or timeline: "
           "only their kernel-time shares compare.", ""]
    out += _table(["run", "source", "step ms", "vs first", "comm % step", "exposed % step", "AllToAll ms/step",
                   "A2A ms/op", "AllGather ms/step", "GEMM % step", "memory % step", "idle % step",
                   "comm % kernel time", "GEMM % kernel time"], rows)
    return "\n".join(out) + "\n"


# ---- command line ----

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", nargs="?", type=Path,
                    help="a trace (.json or .json.gz), a RUN_DIR, an nsys cuda_gpu_kern_sum .csv, or a .nsys-rep")
    ap.add_argument("--compare", action="append", default=[], metavar="NAME=TRACE",
                    help="a run for the side-by-side table (repeatable); replaces INPUT")
    ap.add_argument("--json", type=Path, metavar="OUT", help="also write the full report as JSON here")
    ap.add_argument("--moe-layers", type=int, default=16, help="MoE layers in the model (ours: all 16 layers)")
    ap.add_argument("--micro-batches", type=int, default=8,
                    help="per step and rank: global batch / (micro batch x data-parallel size); ours 512 / (8 x 8)")
    ap.add_argument("--full-recompute", action=argparse.BooleanOptionalAction, default=True,
                    help="the forward is recomputed in the backward (3 AllToAll passes; 2 without)")
    ap.add_argument("--sendrecv-as", choices=("AllToAll", "SendRecv"), default="AllToAll",
                    help="an NCCL SendRecv kernel without collective metadata (no pipeline parallelism: AllToAll)")
    ap.add_argument("--top", type=int, default=20, help="kernels in the top-kernel table")
    ap.add_argument("--gaps", type=int, default=5, help="largest idle gaps to list per step")
    ap.add_argument("--device", type=int, help="the GPU to analyse (default: the one with the most GPU time)")
    ap.add_argument("--steps", type=int, help="kernel summary: training steps in the nsys capture (E - S)")
    ap.add_argument("--gpus", type=int, default=1, help="kernel summary: ranks whose kernels the capture holds")
    args = ap.parse_args(argv)
    if bool(args.input) == bool(args.compare):
        ap.error("give one INPUT, or --compare NAME=TRACE (repeatable)")
    cfg = Assumptions(args.moe_layers, args.micro_batches, args.full_recompute, args.sendrecv_as)
    opts = {"top": args.top, "n_gaps": args.gaps, "device": args.device, "steps": args.steps, "gpus": args.gpus}
    try:
        if args.compare:
            runs = []
            for item in args.compare:
                name, sep, path = item.partition("=")
                if not sep:
                    name, path = Path(item).stem, item
                runs.append((name, analyze(Path(path), cfg, **opts)))
            text, result = render_compare(runs), {"compare": [{"name": name, **rep} for name, rep in runs]}
        else:
            result = analyze(args.input, cfg, **opts)
            text = render_trace(result) if result["source"] == "pytorch_trace" else render_kern_sum(result)
    except NeedNsysStats as e:
        print(f"no kernel summary next to the .nsys-rep yet. Run (CUDA 13 toolkit's nsys):\n  {e}\n"
              "then run this script again on the .nsys-rep or on the CSV it writes.")
        return 2
    except (OSError, ValueError) as e:
        print(f"profile_report: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
