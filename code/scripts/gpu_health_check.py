"""GPU health check for the GPU machine, in place of `dcgmi diag -r 1 --fail-early` (metrics reference: "GPU-Level
Metrics", "Pre-Training Infrastructure Checks" row "GPU health", "Key Thresholds and Alerts"; spec section 12).

DCGM is not in the pod's image (nvcr.io/nvidia/pytorch:26.08-py3), so this script replaces `dcgmi diag -r 1` (DCGM's
quick level, its software deployment checks) with what nvidia-smi and PyTorch can see from inside a container, and
adds a short compute burn:
  1. Query. `nvidia-smi --query-gpu` per GPU: name, PCI bus id, serial, UUID, temperature, power and its limit, SM
     clock and its maximum, the active clock-event (throttle) reasons, memory, ECC mode and error counters, pages
     pending retirement, pending row remaps and row-remap failures, and two more of DCGM's level-1 checks: the
     driver's recovery action and the InfoROM checksum. "[N/A]" and "[Not Supported]" become None. NVLink:
     `nvidia-smi topo -m` (NV18 between every pair of an H100 SXM node) and `nvidia-smi nvlink -s` (18 links up per
     GPU). Xid errors: the kernel log (dmesg), else `nvidia-smi event-log`; a container may read neither, and the
     report then says "not readable".
  2. Burn. One worker process per GPU, which sees only that GPU (CUDA_VISIBLE_DEVICES=<UUID>), all at once (default:
     the node's power and cooling loaded as in training) or one at a time (--sequential): bf16 N x N matmuls
     (--size 8192) for --seconds (20), giving each GPU's TFLOP/s. The last product must be finite and equal to the
     first (same inputs, cold and hot GPU), and a fixed 1024 x 1024 matmul of CPU-made inputs must match its fp64 CPU
     reference. Meanwhile nvidia-smi samples temperature, power, SM clock and clock events every second; the full
     query runs again after the burn (ECC counters included).
  3. Report. JSON (--out) and a summary on stdout; the exit status is 1 if any check fails.

Checks (FAIL sets the exit status; WARN and SKIP are only reported):
  count        FAIL  nvidia-smi sees other than --expect (8) GPUs, before or after the burn
  name         FAIL  a GPU name without --name (H100)
  nvlink       FAIL  a GPU pair below NV18 in topo -m, or a GPU with fewer than 18 links up in nvlink -s (--nvlinks;
                     skipped with one GPU)
  ecc          FAIL  uncorrected ECC errors > 0, volatile or aggregate; ECC not Enabled with --require-ecc
               WARN  corrected errors > 0; ECC not Enabled (a host setting: errors then go uncounted)
  remap        FAIL  pages pending retirement, a row remap pending (needs a GPU reset), a row-remap failure
  recovery     FAIL  a recovery action other than None, or an InfoROM checksum that is not valid
  idle         WARN  over 1 GiB of GPU memory in use before the burn (another process)
  temperature  FAIL  above --max-temp (83 C) in any sample: before, during or after the burn
  power        FAIL  above --max-power (700 W, the H100 SXM's TDP) plus the reading's +/- 5 W, in any sample
  clocks       WARN  a thermal, hardware-slowdown or power-brake clock event during the burn (sw_power_cap is normal)
  burn         FAIL  a worker error or timeout; NaN/Inf; the last product off the first, or the check matmul off fp64,
                     by more than --tol (0.01 of the largest value); TFLOP/s more than --slow-pct (10) % below the
                     median, or below --min-tflops (off by default)
               WARN  the last product within --tol of the first but not bit-identical
  xid          WARN  Xid events on these GPUs in the log (which may predate this run)   SKIP  log not readable

Not covered (they need DCGM itself, or host access a container lacks): DCGM's other level-1 software checks (a
denylisted driver such as nouveau, persistence mode, CUDA debugging variables, memory health and SRAM thresholds,
Fabric Manager state: CUDA does not start without Fabric Manager on an NVSwitch node, so the burn fails instead);
level 2's PCIe bandwidth and GPU memory tests; level 3's memory-bandwidth, targeted-stress and targeted-power tests
and its 3-minute diagnostic (the burn is a 20-second bf16 cousin of it); level 4's memtest and pulse test; NVLink
error counters and bandwidth (nccl-tests' alltoall_perf measures the bandwidth, RUNBOOK).

Usage (on the pod, from the repository root/):
  python -I code/scripts/gpu_health_check.py --expect 8 --out /workspace/runs/gpu_health.json   # must exit 0
  python -I code/scripts/gpu_health_check.py --skip-burn      # the nvidia-smi checks only; torch is not imported
  python -I code/scripts/gpu_health_check.py --expect 1       # the 1-GPU rehearsal (NVLink skipped: no peers)
"""

import argparse
import csv
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# The fields asked for in the plan, in its order, then two more of DCGM's level-1 checks and the driver version.
FIELDS = ("index", "name", "pci.bus_id", "serial", "uuid", "temperature.gpu", "power.draw", "power.limit", "clocks.sm",
          "clocks.max.sm", "clocks_throttle_reasons.active", "memory.total", "memory.used", "ecc.mode.current",
          "ecc.errors.uncorrected.volatile.total", "ecc.errors.uncorrected.aggregate.total",
          "ecc.errors.corrected.volatile.total", "retired_pages.pending", "remapped_rows.pending",
          "remapped_rows.failure", "gpu_recovery_action", "inforom.checksum_validation", "driver_version")
SAMPLE_FIELDS = ("index", "temperature.gpu", "power.draw", "clocks.sm", "clocks_throttle_reasons.active")
# Driver R535 renamed clocks_throttle_reasons to clocks_event_reasons and kept the old name as an alias (580 has both).
NEW_NAME = {"clocks_throttle_reasons.active": "clocks_event_reasons.active"}
NUMBERS = {"index", "temperature.gpu", "power.draw", "power.limit", "clocks.sm", "clocks.max.sm", "memory.total",
           "memory.used", "ecc.errors.uncorrected.volatile.total", "ecc.errors.uncorrected.aggregate.total",
           "ecc.errors.corrected.volatile.total"}
FLAGS = {"retired_pages.pending", "remapped_rows.pending", "remapped_rows.failure"}
MASKS = {"clocks_throttle_reasons.active", "clocks_event_reasons.active"}
# The nvmlClocksEventReason* bits (NVML API reference). The four slowdowns are worth a warning; sw_power_cap is the
# power limit doing its job under a full matmul load.
CLOCK_EVENTS = {0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
                0x10: "sync_boost", 0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown",
                0x80: "hw_power_brake_slowdown", 0x100: "display_clock_setting"}
SLOWDOWNS = 0x8 | 0x20 | 0x40 | 0x80
POWER_READING_W = 5.0  # nvidia-smi's power.draw is accurate to +/- 5 W
CHECK_SIZE = 1024             # the fixed small matmul compared with fp64 on the CPU
WARMUP, BATCH = 5, 10         # burn matmuls before the clock starts, and between synchronisations
SAMPLE_PERIOD = 1.0           # seconds between nvidia-smi samples during the burn
BUSY_MIB = 1024               # memory in use before the burn above this: another process holds the GPU
H100_SXM_BF16_TFLOPS = 989.0  # the H100 SXM's dense BF16 peak, for scale in the summary
ANSI = re.compile(r"\x1b\[[0-9;]*m")  # topo -m underlines its header, even into a pipe
XID = re.compile(r"NVRM: Xid \((?:PCI:)?([0-9a-fA-F]+:[0-9a-fA-F]+:[0-9a-fA-F]+)[^)]*\): (\d+)")
GPU_LABEL = re.compile(r"GPU(\d+)")


def _run(cmd: list[str], timeout: float = 60.0) -> tuple[int, str, str]:
    """(exit status, stdout, stderr) of a command: 127 if it is not installed, 124 if it does not answer."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return 127, "", f"{cmd[0]}: command not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"{' '.join(cmd)}: no answer in {timeout:.0f} s"
    except OSError as e:
        return 126, "", f"{cmd[0]}: {e}"
    return p.returncode, p.stdout or "", p.stderr or ""


def _why(code: int, out: str, err: str) -> str:
    text = " ".join((err.strip() or out.strip()).split())
    return f"exit {code}" + (f": {text[:300]}" if text else "")


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def parse_value(field: str, raw: str):
    """One nvidia-smi CSV value: None for "[N/A]", "N/A", "[Not Supported]" or any other bracketed state; a number;
    True/False for the Yes/No flags; an int for the clock-event bitmask; else the string."""
    v = raw.strip()
    if not v or v.startswith("[") or v.upper() == "N/A":
        return None
    if field in MASKS:
        try:
            return int(v, 16)
        except ValueError:
            return None
    if field in FLAGS:
        return {"yes": True, "true": True, "1": True, "no": False, "false": False, "0": False}.get(v.lower())
    if field in NUMBERS:
        for kind in (int, float):
            try:
                return kind(v)
            except ValueError:
                pass
        return None
    return v


def parse_csv(text: str, fields: list[str] | tuple[str, ...]) -> tuple[list[dict], list[str]]:
    """`--format=csv,noheader,nounits` output -> (one dict per GPU: field -> value, plus "raw": field -> text as
    printed; the lines that do not fit the fields)."""
    rows, unparsed = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        cells = next(csv.reader([line], skipinitialspace=True))
        if len(cells) != len(fields):
            unparsed.append(line.strip())
            continue
        row = {f: parse_value(f, c) for f, c in zip(fields, cells)}
        if row.get("index") is None:
            unparsed.append(line.strip())
            continue
        row["raw"] = {f: c.strip() for f, c in zip(fields, cells)}
        rows.append(row)
    return rows, unparsed


def query_gpus(fields: tuple[str, ...] = FIELDS) -> dict:
    """nvidia-smi --query-gpu=<fields> -> {"rows": one dict per GPU, "error": None or why the query failed, "notes"}.
    A field this driver does not know is asked again under its new name, or left out (its value None), so a driver
    change cannot stop the check."""
    asked, notes = list(fields), []
    while True:
        code, out, err = _run(["nvidia-smi", f"--query-gpu={','.join(asked)}", "--format=csv,noheader,nounits"])
        unknown = re.search(r'Field "([^"]+)" is not a valid field to query', out + err)
        if code == 0 or not unknown or unknown[1] not in asked:
            break
        field, new = unknown[1], NEW_NAME.get(unknown[1])
        if new and new not in asked:
            asked[asked.index(field)] = new
            notes.append(f"{field}: unknown to this driver, asked as {new}")
        else:
            asked.remove(field)
            notes.append(f"{field}: unknown to this driver, left out")
    rows, unparsed = parse_csv(out, asked)
    old = {new: name for name, new in NEW_NAME.items()}
    for i, row in enumerate(rows):
        rows[i] = {old.get(k, k): v for k, v in row.items()}
        rows[i]["raw"] = {old.get(k, k): v for k, v in row["raw"].items()}
        for f in fields:
            rows[i].setdefault(f, None)
    error = None
    if code != 0:
        error = f"nvidia-smi --query-gpu failed ({_why(code, out, err)})"
    elif unparsed:
        error = "nvidia-smi --query-gpu printed lines that are not GPU rows: " + " | ".join(unparsed)[:500]
    return {"rows": rows, "error": error, "notes": notes}


def parse_topology(text: str) -> dict[int, dict[int, str]]:
    """The GPU-to-GPU cells of `nvidia-smi topo -m`: {i: {j: "X" | "NV18" | "SYS" | ...}}."""
    columns, matrix = None, {}
    for line in ANSI.sub("", text).splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0].startswith("Legend"):
            break
        if columns is None:
            header = line[:1].isspace() or (len(tokens) > 1 and re.fullmatch(r"GPU\d+|NIC\d+|CPU", tokens[1]))
            if GPU_LABEL.fullmatch(tokens[0]) and header:
                columns = []
                for t in tokens:
                    m = GPU_LABEL.fullmatch(t)
                    if not m:
                        break
                    columns.append(int(m[1]))
            continue
        m = GPU_LABEL.fullmatch(tokens[0])
        if m:
            matrix[int(m[1])] = dict(zip(columns, tokens[1:1 + len(columns)]))
    return matrix


def parse_nvlink_status(text: str) -> dict[int, dict]:
    """`nvidia-smi nvlink -s` -> {GPU index: {"links", "active", "sleep", "inactive" (link numbers), "speeds_gbs"}}.
    An active link shows its speed (26.562 GB/s on an H100); a link that is present but down shows Inactive (older
    drivers: <inactive>) or nothing, and one in a low-power state shows Sleep, counted here as up."""
    gpus, current = {}, None
    for line in text.splitlines():
        m = re.match(r"\s*GPU (\d+):", line)
        if m:
            current = gpus.setdefault(int(m[1]), {"links": 0, "active": 0, "sleep": 0, "inactive": [],
                                                  "speeds_gbs": []})
            continue
        m = re.match(r"\s*Link (\d+):\s*(.*)", line)
        if m is None or current is None:
            continue
        current["links"] += 1
        value = m[2].strip()
        speed = re.match(r"([\d.]+)\s*([GM])B/s", value)
        if speed:
            current["active"] += 1
            gbs = float(speed[1]) / (1000 if speed[2] == "M" else 1)
            if gbs not in current["speeds_gbs"]:
                current["speeds_gbs"].append(gbs)
        elif value.lower().startswith("sleep"):
            current["sleep"] += 1
        else:
            current["inactive"].append(int(m[1]))
    return gpus


def bus_key(bus_id: str) -> str | None:
    """"00000000:18:00.0" (nvidia-smi) and "0000:18:00" (the kernel log) -> "0000:18:00"; None if malformed."""
    try:
        domain, bus, device = bus_id.split(".")[0].split(":")[-3:]
        return f"{int(domain, 16):04x}:{int(bus, 16):02x}:{int(device, 16):02x}"
    except ValueError:
        return None


def parse_xids(text: str, bus_to_gpu: dict[str, int]) -> list[dict]:
    """The `NVRM: Xid (PCI:0000:18:00): 79, ...` lines of a kernel log, each with the GPU it names (None: not ours)."""
    events = []
    for line in text.splitlines():
        m = XID.search(line)
        if m:
            key = bus_key(m[1])
            events.append({"xid": int(m[2]), "pci": key, "gpu": bus_to_gpu.get(key), "line": line.strip()[:300]})
    return events


def read_topology() -> dict:
    code, out, err = _run(["nvidia-smi", "topo", "-m"])
    if code != 0:
        return {"error": f"nvidia-smi topo -m: {_why(code, out, err)}"}
    return {"matrix": parse_topology(out), "raw": ANSI.sub("", out)}


def read_nvlink() -> dict:
    code, out, err = _run(["nvidia-smi", "nvlink", "-s"])
    if code != 0:
        return {"error": f"nvidia-smi nvlink -s: {_why(code, out, err)}"}
    return {"gpus": parse_nvlink_status(out), "raw": out}


def read_xids(gpus: list[dict]) -> dict:
    """Xid errors from the kernel log (dmesg), else from `nvidia-smi event-log` (newer drivers; its format is not
    documented, so only its lines naming an Xid are kept). A container usually lacks the privileges either needs
    (CAP_SYSLOG, CAP_SYS_ADMIN): the result is then {"readable": False} with each source's reason."""
    bus_to_gpu = {bus_key(g.get("pci.bus_id") or ""): g["index"] for g in gpus}
    bus_to_gpu.pop(None, None)
    tried = {}
    code, out, err = _run(["dmesg"])
    if code == 0 and out.strip():
        return {"readable": True, "source": "dmesg", "events": parse_xids(out, bus_to_gpu), "tried": tried}
    tried["dmesg"] = _why(code, out, err) if code else "no output"
    code, out, err = _run(["nvidia-smi", "event-log"])
    if code == 0:
        events = []
        for line in out.splitlines():
            if "xid" not in line.lower():
                continue
            found = parse_xids(line, bus_to_gpu)
            if found:
                events += found
            else:
                n = re.search(r"xid\W{0,3}(\d+)", line, re.IGNORECASE)
                events.append({"xid": int(n[1]) if n else None, "pci": None, "gpu": None, "line": line.strip()[:300]})
        return {"readable": True, "source": "nvidia-smi event-log", "events": events, "tried": tried}
    tried["nvidia-smi event-log"] = _why(code, out, err)
    return {"readable": False, "events": [], "tried": tried}


def burn(seconds: float, size: int, device: str = "cuda") -> dict:
    """The compute burn on one device (a worker runs it on the one GPU it sees): bf16 size x size matmuls for
    `seconds`, the rate in TFLOP/s, whether the last product is finite and equal to the first, and a fixed small
    matmul of CPU-made inputs against its fp64 CPU reference. torch is imported here, so --skip-burn and the tests
    never need it."""
    import torch

    dev = torch.device(device)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    gen = torch.Generator(device=dev).manual_seed(0)
    a = torch.randn(size, size, generator=gen, device=dev, dtype=torch.bfloat16)
    b = torch.randn(size, size, generator=gen, device=dev, dtype=torch.bfloat16)
    first = a @ b  # the product on a cold GPU; cuBLAS also picks its kernel here
    c = torch.empty_like(first)
    for _ in range(WARMUP):
        torch.matmul(a, b, out=c)
    sync()
    iterations, start, t0 = 0, time.time(), time.perf_counter()
    while True:
        for _ in range(BATCH):
            torch.matmul(a, b, out=c)
        sync()
        iterations += BATCH
        elapsed = time.perf_counter() - t0
        if elapsed >= seconds:
            break
    end = time.time()
    finite = bool(torch.isfinite(first).all()) and bool(torch.isfinite(c).all())
    # cuBLAS repeats a product bit for bit on one stream, so the hot GPU's last product must equal the first.
    drift = ((c.float() - first.float()).abs().max() / first.float().abs().max()).item()
    identical = bool(torch.equal(c, first))
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(CHECK_SIZE, CHECK_SIZE, generator=g).to(torch.bfloat16)
    y = torch.randn(CHECK_SIZE, CHECK_SIZE, generator=g).to(torch.bfloat16)
    reference = x.double() @ y.double()
    got = (x.to(dev) @ y.to(dev)).double().cpu()  # bf16 output rounding alone is ~2e-3 of the largest value
    check_error = ((got - reference).abs().max() / reference.abs().max()).item()
    return {"device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev), "torch": torch.__version__,
            "cuda": torch.version.cuda, "size": size, "iterations": iterations, "elapsed_s": elapsed,
            "tflops": 2 * size ** 3 * iterations / elapsed / 1e12, "finite": finite, "identical": identical,
            "drift": drift, "check_error": check_error, "t_start": start, "t_end": end}


def parse_worker_output(text: str) -> dict | None:
    """A worker's result: the last line of its stdout that is a JSON object."""
    for line in reversed(text.strip().splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _worker(args: argparse.Namespace) -> int:
    try:
        result = burn(args.seconds, args.size)
    except Exception as e:  # noqa: BLE001 - any failure is this GPU's result
        first_line = (str(e).strip().splitlines() or [""])[0]  # CUDA appends lines of generic advice
        result = {"error": f"{type(e).__name__}: {first_line}"[:300]}
    print(json.dumps(result), flush=True)
    return 0


def _start_worker(gpu: dict, cmd: list[str]):
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu.get("uuid") or str(gpu["index"]))
    # Files, not pipes: a worker can never block on a full pipe while another one is being waited for.
    out, err = tempfile.TemporaryFile("w+"), tempfile.TemporaryFile("w+")
    return subprocess.Popen(cmd, env=env, stdout=out, stderr=err), out, err


def _finish_worker(proc, out, err, deadline: float) -> dict:
    try:
        proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        out.seek(0)
        result = parse_worker_output(out.read()) or {"error": f"the worker exited {proc.returncode} with no result"}
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        result = {"error": "no result in time: the worker was killed (a hung GPU?)"}
    err.seek(0)
    tail = err.read().strip().splitlines()[-5:]
    out.close()
    err.close()
    if "error" in result and tail:
        result["stderr"] = tail
    return result


def burn_all(gpus: list[dict], args: argparse.Namespace) -> tuple[dict[int, dict], list[dict]]:
    """The burn on every GPU in its own worker process, all at once or one after another (--sequential), while a
    thread samples nvidia-smi every SAMPLE_PERIOD seconds. Returns ({GPU index: the worker's result, or {"error"}},
    the samples); times are in seconds from the start of the burn."""
    limit = args.timeout or args.seconds + 120
    cmd = [sys.executable, *(["-I"] if sys.flags.isolated else []), str(Path(__file__).resolve()), "--worker",
           "--seconds", str(args.seconds), "--size", str(args.size)]
    t0, samples, stop = time.time(), [], threading.Event()

    def sample():
        while not stop.wait(SAMPLE_PERIOD):
            q = query_gpus(SAMPLE_FIELDS)
            if q["rows"]:
                gpus_now = {r["index"]: {f: r[f] for f in SAMPLE_FIELDS[1:]} for r in q["rows"]}
                samples.append({"t": time.time() - t0, "gpus": gpus_now})
            else:
                samples.append({"t": time.time() - t0, "error": q["error"]})

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    results = {}
    try:
        for group in [[g] for g in gpus] if args.sequential else [gpus]:
            started = [(g, *_start_worker(g, cmd)) for g in group]
            deadline = time.monotonic() + limit
            for g, proc, out, err in started:
                results[g["index"]] = _finish_worker(proc, out, err, deadline)
    finally:
        stop.set()
        sampler.join()
    for r in results.values():
        for key in ("t_start", "t_end"):
            if _num(r.get(key)):
                r[key] -= t0
    return results, samples


def event_names(mask: int | None) -> list[str]:
    return [name for bit, name in CLOCK_EVENTS.items() if mask and mask & bit]


def _values(rows: list[dict], key: str) -> list[float]:
    return [r[key] for r in rows if _num(r.get(key))]


def telemetry(report: dict) -> dict[int, dict]:
    """Per GPU: temperature (C), power (W) and SM clock (MHz) before the burn, during it (peaks, the median SM clock
    and every clock event seen) and after it, and the peaks over every sample, which the checks use."""
    burn_ = report.get("burn") or {}
    results, samples = burn_.get("results", {}), burn_.get("samples", [])
    after = {g["index"]: g for g in report.get("gpus_after") or []}
    keys = ("temperature.gpu", "power.draw", "clocks.sm")
    out = {}
    for g in report["gpus_before"]:
        i, r = g["index"], results.get(g["index"], {})
        seen = [(s["t"], s["gpus"][i]) for s in samples if i in s.get("gpus", {})]
        lo, hi = r.get("t_start"), r.get("t_end")
        during = [v for t, v in seen if _num(lo) and _num(hi) and lo <= t <= hi] or [v for _, v in seen]
        events = 0
        for v in during:
            events |= v.get("clocks_throttle_reasons.active") or 0
        a = after.get(i)
        every = [g, *(v for _, v in seen), *([a] if a else [])]
        temps, powers = _values(during, "temperature.gpu"), _values(during, "power.draw")
        clocks = _values(during, "clocks.sm")
        out[i] = {
            "before": {k: g.get(k) for k in keys},
            "during": {"samples": len(during), "temperature_peak": max(temps, default=None),
                       "power_peak": max(powers, default=None),
                       "sm_clock_median": statistics.median(clocks) if clocks else None,
                       "clock_events": events, "clock_event_names": event_names(events)},
            "after": {k: a.get(k) for k in keys} if a else None,
            "temperature_peak": max(_values(every, "temperature.gpu"), default=None),
            "power_peak": max(_values(every, "power.draw"), default=None),
        }
    return out


def _nv(cell: str | None) -> int:
    m = re.fullmatch(r"NV(\d+)", cell or "")
    return int(m[1]) if m else 0


def judge(report: dict, args: argparse.Namespace) -> list[dict]:
    """Every check of the report: one PASS (or SKIP) line, or its FAIL and WARN lines. A FAIL sets the exit status."""
    checks = []

    def add(name: str, problems: list[tuple[str, str]], ok: str, skip: str | None = None):
        if skip:
            checks.append({"check": name, "status": "SKIP", "detail": skip})
        elif problems:
            checks.extend({"check": name, "status": s, "detail": d} for s, d in problems)
        else:
            checks.append({"check": name, "status": "PASS", "detail": ok})

    before, after, burned = report["gpus_before"], report.get("gpus_after"), report.get("burn") is not None
    gpus = after if burned and after else before  # the latest state: the burn may have raised a counter
    tele = report.get("telemetry") or telemetry(report)
    none = None if gpus else "no GPU to check"

    p = [("FAIL", f"{when} the burn: {e}" if when == "after" else e)
         for when, e in report.get("query_errors", {}).items() if e]
    if len(before) != args.expect:
        p.append(("FAIL", f"nvidia-smi sees {_n(len(before), 'GPU')}, expected {args.expect}"))
    if burned and after is not None and len(after) != len(before):
        p.append(("FAIL", f"after the burn nvidia-smi sees {_n(len(after), 'GPU')}, before it {len(before)}"))
    add("count", p, f"{_n(len(before), 'GPU')} (expected {args.expect})")

    p = [("FAIL", f"GPU {g['index']}: {g['raw'].get('name')!r} is not an {args.name}")
         for g in gpus if args.name not in (g.get("name") or "")]
    add("name", p, f"{len(gpus)} x {', '.join(sorted({g['name'] for g in gpus if g.get('name')}))}", none)

    ids = [g["index"] for g in gpus]
    if none or len(gpus) < 2 or args.nvlinks <= 0:
        add("nvlink", [], "", none or ("--nvlinks 0" if args.nvlinks <= 0 else "one GPU: no NVLink peers"))
    else:
        p, topo, nvl = [], report.get("topology") or {}, report.get("nvlink") or {}
        pairs = [(i, j) for x, i in enumerate(ids) for j in ids[x + 1:]]
        low_nv, ups, speeds = 0, [], set()
        if "matrix" in topo:
            m = topo["matrix"]
            cells = {(i, j): (m.get(i, {}).get(j), m.get(j, {}).get(i)) for i, j in pairs}
            bad = [f"GPU{i}-GPU{j} {c[0]}" for (i, j), c in cells.items() if min(map(_nv, c)) < args.nvlinks]
            if bad:
                p.append(("FAIL", f"topo -m: {len(bad)} of {len(pairs)} GPU pairs below NV{args.nvlinks}: "
                                  + ", ".join(bad[:6]) + (" ..." if len(bad) > 6 else "")))
            low_nv = min(min(map(_nv, c)) for c in cells.values())
        else:
            p.append(("WARN", f"topo -m not readable: {topo.get('error')}"))
        if "gpus" in nvl:
            for i in ids:
                s = nvl["gpus"].get(i) or {"links": 0, "active": 0, "sleep": 0, "inactive": [], "speeds_gbs": []}
                ups.append(s["active"] + s["sleep"])
                speeds.update(s["speeds_gbs"])
                if ups[-1] < args.nvlinks:
                    p.append(("FAIL", f"nvlink -s: GPU {i} has {ups[-1]} of {s['links']} links up, needs "
                                      f"{args.nvlinks}" + (f" (down: links {s['inactive']})" if s["inactive"] else "")))
        else:
            p.append(("WARN", f"nvlink -s not readable: {nvl.get('error')}"))
        if "matrix" not in topo and "gpus" not in nvl:
            p.append(("FAIL", "NVLink state not readable (neither topo -m nor nvlink -s)"))
        ok = ""
        if not p:
            ok = (f"topo -m: NV{low_nv} or more on all {len(pairs)} pairs; nvlink -s: {min(ups)} or more links up per "
                  f"GPU ({', '.join(f'{s:g}' for s in sorted(speeds))} GB/s)")
        add("nvlink", p, ok)

    p = []
    for g in gpus:
        i = g["index"]
        if g.get("ecc.mode.current") != "Enabled":
            # A host setting a container cannot change (the rehearsal's H100 had it Disabled, 2026-11-26), so it
            # warns unless --require-ecc: memory errors then go uncounted, which the write-up must say.
            p.append(("FAIL" if args.require_ecc else "WARN",
                      f"GPU {i}: ECC mode {g['raw'].get('ecc.mode.current', 'not reported')}: uncorrected errors are "
                      "not counted (a host setting)"))
            continue
        for field, span in (("ecc.errors.uncorrected.volatile.total", "since the driver loaded"),
                            ("ecc.errors.uncorrected.aggregate.total", "in the GPU's lifetime")):
            v = g.get(field)
            if v is None:
                p.append(("WARN", f"GPU {i}: {field} not reported ({g['raw'].get(field, 'unknown to the driver')})"))
            elif v > 0:
                p.append(("FAIL", f"GPU {i}: {v} uncorrected ECC errors {span} ({field})"))
        if g.get("ecc.errors.corrected.volatile.total"):
            p.append(("WARN", f"GPU {i}: {g['ecc.errors.corrected.volatile.total']} corrected ECC errors since the "
                              "driver loaded"))
    add("ecc", p, "ECC on; no uncorrected errors (volatile, aggregate) and no corrected errors on any GPU", none)

    p = []
    for g in gpus:
        i = g["index"]
        if g.get("retired_pages.pending"):
            p.append(("FAIL", f"GPU {i}: memory pages are pending retirement (until the next reboot they can still "
                              "be allocated)"))
        if g.get("remapped_rows.pending"):
            p.append(("FAIL", f"GPU {i}: a row remap is pending (it takes effect only after a GPU reset)"))
        if g.get("remapped_rows.failure"):
            p.append(("FAIL", f"GPU {i}: a row remapping has failed on this GPU in its lifetime"))
        if g.get("remapped_rows.pending") is None or g.get("remapped_rows.failure") is None:
            p.append(("WARN", f"GPU {i}: row-remap state not reported ({g['raw'].get('remapped_rows.pending')}, "
                              f"{g['raw'].get('remapped_rows.failure')})"))
    add("remap", p, "no pages pending retirement, no row remap pending, no row-remap failure", none)

    reported = [g for g in gpus if g.get("gpu_recovery_action") is not None
                or g.get("inforom.checksum_validation") is not None]
    p = []
    for g in reported:
        action, inforom = g.get("gpu_recovery_action"), g.get("inforom.checksum_validation")
        if action is not None and action.lower() != "none":
            p.append(("FAIL", f"GPU {g['index']}: the driver asks for recovery action {action!r}"))
        if inforom is not None and inforom.lower() != "valid":
            p.append(("FAIL", f"GPU {g['index']}: InfoROM checksum {inforom!r}"))
    add("recovery", p, "no recovery action pending; InfoROM checksums valid",
        none or (None if reported else "not reported by this driver"))

    busy = [g for g in before if _num(g.get("memory.used")) and g["memory.used"] > BUSY_MIB]
    add("idle", [("WARN", f"GPU {g['index']}: {g['memory.used']:g} MiB in use before the burn (another process?)")
                 for g in busy], f"each GPU's memory in use before the burn <= {BUSY_MIB} MiB", none)

    # Power: a GPU at its 700 W cap reads a few watts either side (the rehearsal's H100: 701.27 W under the burn, with
    # sw_power_cap active), and nvidia-smi's power.draw is accurate to +/- 5 W, so the limit allows the reading's error.
    for name, key, limit, slack, unit in (("temperature", "temperature_peak", args.max_temp, 0.0, "C"),
                                          ("power", "power_peak", args.max_power, POWER_READING_W, "W")):
        p, peaks = [], []
        for g in gpus:
            peak = tele.get(g["index"], {}).get(key)
            if peak is None:
                p.append(("WARN", f"GPU {g['index']}: {name} not reported"))
                continue
            peaks.append(peak)
            if peak > limit + slack:
                p.append(("FAIL", f"GPU {g['index']}: {peak:g} {unit} > {limit:g} {unit}"
                                  + (f" + {slack:g} {unit} (the reading's accuracy)" if slack else "")))
        add(name, p, f"peak {max(peaks, default=0):g} {unit} (limit {limit:g} {unit}, "
                     f"{'before, during and after the burn' if burned else 'no burn'})", none)

    if none or not burned:
        add("clocks", [], "", none or "no burn (--skip-burn)")
    else:
        p, capped = [], []
        for g in gpus:
            events = tele.get(g["index"], {}).get("during", {}).get("clock_events") or 0
            if events & SLOWDOWNS:
                p.append(("WARN", f"GPU {g['index']}: {', '.join(event_names(events & SLOWDOWNS))} during the burn"))
            if events & 0x4:
                capped.append(g["index"])
        add("clocks", p, "no thermal, hardware or power-brake slowdown during the burn"
            + (f"; sw_power_cap (at its power limit) on GPU {', '.join(map(str, capped))}" if capped else ""))

    if none or not burned:
        add("burn", [], "", none or "no burn (--skip-burn)")
    else:
        results = report["burn"]["results"]
        rates = {i: r["tflops"] for i, r in results.items() if _num(r.get("tflops"))}
        median = statistics.median(rates.values()) if rates else None
        p = []
        for g in report["gpus_before"]:
            i = g["index"]
            r = results.get(i) or {"error": "no result"}
            if "error" in r:
                p.append(("FAIL", f"GPU {i}: the burn failed: {r['error']}"))
                continue
            drift, check_error = r.get("drift"), r.get("check_error")
            if not r.get("finite"):
                p.append(("FAIL", f"GPU {i}: NaN or Inf in the burn's product"))
            elif not (_num(drift) and drift <= args.tol):
                p.append(("FAIL", f"GPU {i}: the last product is {_fmt(drift, '.1e')} off the first (same inputs; "
                                  f"limit {args.tol:g})"))
            elif not r.get("identical"):
                p.append(("WARN", f"GPU {i}: the last product is within {args.tol:g} of the first but not "
                                  f"bit-identical ({drift:.1e})"))
            if not (_num(check_error) and check_error <= args.tol):
                p.append(("FAIL", f"GPU {i}: the {CHECK_SIZE} x {CHECK_SIZE} matmul is {_fmt(check_error, '.1e')} "
                                  f"off its fp64 reference (limit {args.tol:g})"))
            rate = rates.get(i)
            if rate is None:
                p.append(("FAIL", f"GPU {i}: no TFLOP/s measured"))
                continue
            if rate < median * (1 - args.slow_pct / 100):
                p.append(("FAIL", f"GPU {i}: {rate:.1f} TFLOP/s, {100 * (median - rate) / median:.1f}% below the "
                                  f"median {median:.1f} (limit {args.slow_pct:g}%)"))
            if rate < args.min_tflops:
                p.append(("FAIL", f"GPU {i}: {rate:.1f} TFLOP/s < --min-tflops {args.min_tflops:g}"))
        ok = ""
        if rates:
            slowest = min(rates, key=rates.get)
            ok = (f"median {median:.1f} TFLOP/s; slowest GPU {slowest} "
                  f"{100 * (rates[slowest] - median) / median:+.1f}% (limit -{args.slow_pct:g}%); products finite "
                  f"and repeatable; check matmul within {args.tol:g} of fp64")
        add("burn", p, ok)

    xid = report.get("xid") or {}
    if not xid.get("readable"):
        add("xid", [], "", "not readable: " + "; ".join(f"{k}: {v}" for k, v in xid.get("tried", {}).items()))
    else:
        ours = [e for e in xid["events"] if e["gpu"] is not None or e["pci"] is None]
        others = len(xid["events"]) - len(ours)
        p = [("WARN", f"GPU {e['gpu'] if e['gpu'] is not None else '?'}: Xid {e['xid']} in {xid['source']} (the "
                      f"log may predate this run; see NVIDIA's Xid catalog): {e['line'][:160]}") for e in ours[:10]]
        if len(ours) > 10:
            p.append(("WARN", f"... and {len(ours) - 10} more Xid events (see the JSON report)"))
        add("xid", p, f"no Xid on these GPUs in {xid['source']}" + (f" ({others} on other GPUs)" if others else ""))
    return checks


def _fmt(x, spec: str) -> str:
    return format(x, spec) if _num(x) else "-"


def summary(report: dict) -> str:
    """The human summary: one row per GPU, then every check, then the verdict."""
    gpus, tele, burn_ = report["gpus_before"], report["telemetry"], report.get("burn")
    results = burn_["results"] if burn_ else {}
    rates = [r["tflops"] for r in results.values() if _num(r.get("tflops"))]
    median = statistics.median(rates) if rates else None
    drivers = ", ".join(sorted({g["driver_version"] for g in gpus if g.get("driver_version")})) or "?"
    how = (f"burn: {burn_['seconds']:g} s of bf16 {burn_['size']} x {burn_['size']} matmuls, {burn_['mode']}"
           if burn_ else "no burn")
    lines = [f"GPU health check {report['time']}: {_n(len(gpus), 'GPU')}, driver {drivers}; {how}",
             f"{'GPU':>3}  {'name':<22}  {'temp C':>11}  {'power W':>9}  {'SM MHz':>14}  {'TFLOP/s':>7}  "
             f"{'vs med':>7}  {'NVLink':>6}",
             f"{'':>3}  {'':<22}  {'bef/pk/aft':>11}  {'pk/limit':>9}  {'bef/load/max':>14}  {'':>7}  {'':>7}  "
             f"{'up':>6}"]
    links = (report.get("nvlink") or {}).get("gpus", {})
    for g in gpus:
        i = g["index"]
        t = tele.get(i, {})
        d, a = t.get("during", {}), t.get("after") or {}
        rate = (results.get(i) or {}).get("tflops")
        temp = "/".join(_fmt(x, ".0f") for x in (g.get("temperature.gpu"), d.get("temperature_peak"),
                                                 a.get("temperature.gpu")))
        power = f"{_fmt(d.get('power_peak'), '.0f')}/{_fmt(g.get('power.limit'), '.0f')}"
        sm = "/".join(_fmt(x, ".0f") for x in (g.get("clocks.sm"), d.get("sm_clock_median"), g.get("clocks.max.sm")))
        vs = f"{100 * (rate - median) / median:+.1f}%" if _num(rate) and median else "-"
        nv = f"{links[i]['active'] + links[i]['sleep']}/{links[i]['links']}" if i in links else "-"
        lines.append(f"{i:>3}  {(g.get('name') or '?')[:22]:<22}  {temp:>11}  {power:>9}  {sm:>14}  "
                     f"{_fmt(rate, '.1f'):>7}  {vs:>7}  {nv:>6}")
    if median and all("H100" in (g.get("name") or "") for g in gpus):
        lines.append(f"median {median:.1f} TFLOP/s = {100 * median / H100_SXM_BF16_TFLOPS:.0f}% of the H100 SXM's "
                     f"dense BF16 peak ({H100_SXM_BF16_TFLOPS:g})")
    lines.append("checks:")
    lines += [f"  {c['status']:<4}  {c['check']:<11}  {c['detail']}" for c in report["checks"]]
    n = {s: sum(c["status"] == s for c in report["checks"]) for s in ("FAIL", "WARN", "SKIP")}
    lines.append(f"verdict: {report['verdict']} ({n['FAIL']} failed, {_n(n['WARN'], 'warning')}, {n['SKIP']} skipped)")
    return "\n".join(lines)


def _json_safe(x):
    """NaN and Inf become null, so the report is strict JSON."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split(" (metrics")[0])
    ap.add_argument("--expect", type=int, default=8, help="the number of GPUs the pod must have (default 8)")
    ap.add_argument("--name", default="H100", help="text every GPU's name must contain (default H100)")
    ap.add_argument("--nvlinks", type=int, default=18,
                    help="NVLinks needed between each GPU pair and up on each GPU (default 18, an H100 SXM's; 0 skips)")
    ap.add_argument("--seconds", type=float, default=20.0, help="the burn's length on each GPU (default 20)")
    ap.add_argument("--size", type=int, default=8192, help="the burn's matrix size N, for N x N bf16 (default 8192)")
    ap.add_argument("--sequential", action="store_true", help="burn one GPU at a time (default: all at once)")
    ap.add_argument("--skip-burn", action="store_true", help="the nvidia-smi checks only (torch is not imported)")
    ap.add_argument("--slow-pct", type=float, default=10.0,
                    help="a GPU more than this %% below the median TFLOP/s fails (default 10)")
    ap.add_argument("--min-tflops", type=float, default=0.0, help="a GPU below this TFLOP/s fails (default 0: off)")
    ap.add_argument("--tol", type=float, default=1e-2,
                    help="largest error, relative to the largest value, of the check matmul against fp64 and of the "
                         "last burn product against the first (default 0.01)")
    ap.add_argument("--max-temp", type=float, default=83.0, help="temperature limit in C (default 83)")
    ap.add_argument("--max-power", type=float, default=700.0,
                    help="power limit in W (default 700; a reading up to 5 W above it passes, the reading's accuracy)")
    ap.add_argument("--require-ecc", action="store_true",
                    help="fail, not warn, on a GPU whose ECC mode is not Enabled")
    ap.add_argument("--timeout", type=float, default=0.0,
                    help="seconds a burn worker may run in all before it is killed (default: --seconds + 120)")
    ap.add_argument("--out", type=Path, default=Path("gpu_health.json"),
                    help="the JSON report (default gpu_health.json)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.worker:
        return _worker(args)
    q = query_gpus()
    report = {"time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "stands_in_for": "dcgmi diag -r 1 --fail-early",
              "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "worker"},
              "query_errors": {"before": q["error"]}, "query_notes": q["notes"], "gpus_before": q["rows"],
              "topology": read_topology(), "nvlink": read_nvlink(), "xid": read_xids(q["rows"]), "burn": None,
              "gpus_after": None}
    if not args.skip_burn and q["rows"]:
        mode = "one GPU at a time" if args.sequential else "all GPUs at once"
        print(f"burning {len(q['rows'])} GPUs, {mode}, {args.seconds:g} s each ...", flush=True)
        results, samples = burn_all(q["rows"], args)
        report["burn"] = {"mode": mode, "seconds": args.seconds, "size": args.size, "results": results,
                          "samples": samples}
        q = query_gpus()
        report["gpus_after"], report["query_errors"]["after"] = q["rows"], q["error"]
        report["query_notes"] += [f"after the burn: {n}" for n in q["notes"]]
    report["telemetry"] = telemetry(report)
    report["checks"] = judge(report, args)
    report["verdict"] = "FAIL" if any(c["status"] == "FAIL" for c in report["checks"]) else "PASS"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_json_safe(report), indent=1) + "\n", encoding="utf-8")
    print(summary(report))
    print(f"wrote {args.out}")
    return 1 if report["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
