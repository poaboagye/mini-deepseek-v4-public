"""Unit tests for scripts/run_report.py (metrics reference, Stage 1 and the NVLink-off and infrastructure sections;
spec sections 1.3, 1.5, 1.7, 7 and 12). The fixtures are synthetic, in the formats of Megatron d6316eb45's log
(training.py training_log, evaluate_and_print_results; common_utils.py report_memory), of nvidia-smi's CSV and of
nccl-tests' table.

Run:  ../.venv/bin/python -m unittest tests.test_run_report -v
"""
import contextlib
import io
import json
import math
import sys
import tempfile
import types
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import run_report as rr  # noqa: E402

LR, WARMUP = 5e-4, 2000
WSD_ARGS = ["--seq-length", "4096", "--global-batch-size", "16", "--train-samples", "634880", "--lr", "5e-4",
            "--min-lr", "0", "--lr-warmup-samples", "2000", "--lr-decay-samples", "634880", "--lr-decay-style", "WSD",
            "--lr-wsd-decay-style", "linear", "--lr-wsd-decay-samples", "126976", "--clip-grad", "1",
            "--log-throughput", "--log-num-zeros-in-grad", "--log-params-norm", "--tensorboard-dir", "x/tb"]
MOE_ARGS = ["--num-experts", "64", "--moe-router-topk", "8", "--save-tokens-per-expert-interval", "10"]


def ts(second: float) -> str:
    return (datetime(2026, 11, 26, 2, 0, 0) + timedelta(seconds=second)).strftime("%Y-%m-%d %H:%M:%S.%f")


def iteration_line(it, *, gbs=16, step_ms=500.0, tflops=50.0, lr=None, loss=10.0, grad=1.0, zeros=0.0, moe=False,
                   nan=0, total=39680, train_samples=634880):
    consumed = it * gbs
    lr = LR * min(1.0, consumed / WARMUP) if lr is None else lr
    line = (f" [{ts(it)}] iteration {it:8d}/{total:8d} | consumed samples: {consumed:12d}/{train_samples:12d} "
            f"({consumed / train_samples * 100:.2f}%) | elapsed time per iteration (ms): {step_ms:.1f} | "
            f"throughput per GPU (TFLOP/s/GPU): {tflops:.1f} | learning rate: {lr:.6E} | global batch size: {gbs:5d} |")
    if loss is not None:
        line += f" lm loss: {loss:.6E} |"
    if moe:
        line += " load_balancing_loss: 0.000000E+00 | seq_load_balancing_loss: 1.000000E+00 |"
    return line + (f" loss scale: 1.0 | grad norm: {grad:.3f} | num zeros: {zeros} | params norm: 177.000 |"
                   f" number of skipped iterations:   0 | number of nan iterations: {nan:3d} |")


def memory_line(label, allocated=1500.0, max_allocated=6000.0, reserved=6100.0, max_reserved=7000.0):
    return (f"[Rank 0] ({label}) memory (MB) | allocated: {allocated:.2f} | max allocated: {max_allocated:.2f} | "
            f"reserved: {reserved:.2f} | max reserved: {max_reserved:.2f}")


def validation_line(it, loss, end=False):
    return (f" validation loss at iteration {it}{' on validation set' if end else ''} | lm loss value: {loss:.6E} | "
            f"lm loss PPL: {math.exp(loss):.6E} | ")


def run_meta(args, nproc=1, p2p="", script="moe_v4router.sh"):
    return (f"run: x\nstarted_utc: 2026-11-26T02:00:00Z\nscript: {script} sha256 00\ncommon.sh sha256: 00\n"
            "megatron_commit: d6316eb45bf1bfbb6f1f848c0b56e55166564d80\n"
            f"env: NCCL_P2P_DISABLE={p2p} NPROC={nproc} LAUNCH_PREFIX=\n"
            "entry: /workspace/Megatron-LM/pretrain_gpt.py\nargs:\n" + "".join(f"  {a}\n" for a in args))


def maxvio_row(step, layer, counts, scope="pooled_captured_step", rank=None):
    mean = sum(counts) / len(counts)
    row = {"block": "decoder", "mtp_idx": None, "layer": layer, "step": step, "source": "counts", "scope": scope,
           "counts": counts, "maxvio": (max(counts) - mean) / mean}
    row.update({"rank": rank} if rank is not None else {"ranks": [0, 1]})
    return row


def opts(**kw):
    base = dict(skip=10, seq_length=4096, gpus=8, p_active=1.22e9, peak_tflops=989.4, sizes=False)
    return SimpleNamespace(**{**base, **kw})


class FakeAccumulator:
    """tensorboard's EventAccumulator, as far as run_report uses it."""
    scalars: dict = {}
    calls: list = []

    def __init__(self, path, size_guidance=None):
        FakeAccumulator.calls.append((path, size_guidance))

    def Reload(self):  # noqa: N802 (tensorboard's name)
        return self

    def Tags(self):  # noqa: N802
        return {"scalars": list(self.scalars), "tensors": []}

    def Scalars(self, tag):  # noqa: N802
        return [SimpleNamespace(wall_time=0.0, step=s, value=v) for s, v in self.scalars[tag].items()]


def fake_tensorboard() -> dict:
    names = ["tensorboard", "tensorboard.backend", "tensorboard.backend.event_processing",
             "tensorboard.backend.event_processing.event_accumulator"]
    mods = {n: types.ModuleType(n) for n in names}
    mods[names[3]].EventAccumulator, mods[names[3]].SCALARS = FakeAccumulator, "scalars"
    mods[names[2]].event_accumulator = mods[names[3]]
    return mods


class TestArgumentsAndLog(unittest.TestCase):
    def test_run_meta_and_args(self):
        meta = rr.parse_meta(run_meta(["--seq-length", "4096", "--expert-model-parallel-size", "8", "--bf16",
                                       "--expert-model-parallel-size", "1", "--rl-default-top-k", "-1"], nproc=8,
                                      p2p="1").replace("LAUNCH_PREFIX=", "LAUNCH_PREFIX=nsys profile -o x"))
        self.assertEqual(meta["env"], {"NCCL_P2P_DISABLE": "1", "NPROC": "8", "LAUNCH_PREFIX": "nsys profile -o x"})
        self.assertEqual(meta["script"], "moe_v4router.sh")
        args = rr.RunArgs(meta["args"], {"lr_decay_style": "WSD", "save": "None", "profile": "False"})
        self.assertEqual(args.value("--expert-model-parallel-size"), "1")  # argparse keeps the last value
        self.assertEqual(args.num("--rl-default-top-k"), -1.0)
        self.assertEqual(args.value("--lr-decay-style"), "WSD")  # not on the command line: the log's dump
        self.assertIsNone(args.value("--save"))
        self.assertTrue(args.has("--bf16"))
        self.assertFalse(args.has("--lr-decay-style"))  # with run_meta.txt, "set" means on the command line
        dump_only = rr.RunArgs(None, {"profile": "True", "log_memory_interval": "None",
                                      "check_for_spiky_loss": "False"})
        self.assertTrue(dump_only.has("--profile"))
        self.assertFalse(dump_only.has("--log-memory-interval") or dump_only.has("--check-for-spiky-loss"))

    def test_log_lines(self):
        text = "\n".join([
            "------------------------ arguments ------------------------",
            "  seq_length ...................................... 4096",
            "  world_size ...................................... 8",
            "-------------------- end of arguments ---------------------",
            iteration_line(1, step_ms=4705.1, moe=True),
            "Total number of parameters in billions: 6.86",
            "Total number of active parameters in billions: 1.22",
            "Theoretical memory footprints: weight and optimizer=18000.50 MB, activation=9000.25 MB, total=27000.75 MB",
            memory_line("after 1 iterations"),
            iteration_line(2, grad=float("nan"), nan=1, loss=None),
            "-" * 40, validation_line(2, 6.5), "-" * 40,
            " validation loss at iteration 2 on test set | lm loss value: 9.000000E+00 | ",
            memory_line("before save_checkpoint for iteration 2", max_reserved=8000.0),
            "[2026-11-26 02:37:37.547779] saving checkpoint at iteration       2 to /w/save in torch_dist format",
            "  [2026-11-26 02:37:38.615842] successfully saved checkpoint from iteration       2 to /w/save "
            "[ t 1/1, gtp_remat 1/1, p 1/1 ]",
            "INFO:megatron.core.timers:(min, max) time across ranks (ms):",
            "    save-checkpoint ................................: (2427.65, 2500.00)",
            "    load-checkpoint ................................: (2.21, 2.21)",  # nothing was loaded
            "WARNING:megatron.core.rerun_state_machine:Rank 0, node n, device 0, iteration 3: Unexpected result "
            "tensor(99.) (message='Spiky loss')",
            "Traceback (most recent call last):",
            validation_line(2, 6.4, end=True),
            "[exiting program at iteration 2] datetime: 2026-11-26 02:37:39.979434 ",
            "Traceback (most recent call last):",
        ])
        p = rr.parse_log(text)
        self.assertEqual(p["args"], {"seq_length": "4096", "world_size": "8"})
        self.assertEqual([r["iteration"] for r in p["iters"]], [1, 2])
        first = p["iters"][0]
        self.assertEqual((first["consumed samples"], first["elapsed time per iteration (ms)"]), (16.0, 4705.1))
        self.assertEqual(first["seq_load_balancing_loss"], 1.0)
        self.assertTrue(math.isnan(p["iters"][1]["grad norm"]))
        self.assertNotIn("lm loss", p["iters"][1])  # Megatron prints no loss when it is NaN
        self.assertEqual([(v["iteration"], v["loss"], v["end_of_training"]) for v in p["valid"]],
                         [(2, 6.5, False), (2, 6.4, True)])  # the test-set line is not a validation loss
        self.assertEqual([(m["iteration"], m["max_reserved"]) for m in p["memory"]], [(1, 7000.0), (None, 8000.0)])
        self.assertEqual(p["theoretical"]["total_mib"], 27000.75)
        self.assertEqual((p["params_b"], p["active_params_b"]), (6.86, 1.22))
        self.assertEqual(p["saves"], [{"iteration": 2, "dir": "/w/save", "time_ms": 2500.0}])  # the max across ranks
        self.assertEqual(p["loads"], [])
        self.assertEqual(p["rerun"], {"Spiky loss": 1})
        self.assertEqual((p["tracebacks"], p["tracebacks_after_end"]), (1, 1))
        self.assertEqual(p["end"], "exiting program at iteration 2")

    def test_rl_iteration_fields(self):
        line = iteration_line(1).replace(" | loss scale", " | rl/kl_term: 3.957360E-04 | loss scale") + \
            " toks/s: 7721 | toks/s/gpu: 7721 | avg_seq_len: 1536 |"
        rec = rr.parse_log(line)["iters"][0]
        self.assertEqual((rec["rl/kl_term"], rec["toks/s"], rec["avg_seq_len"]), (3.95736e-4, 7721.0, 1536.0))


class TestRunMetrics(unittest.TestCase):
    def test_expected_lr_follows_megatrons_schedules(self):
        wsd = rr.RunArgs(WSD_ARGS)
        self.assertAlmostEqual(rr.expected_lr(wsd, 16), 4e-6)  # warmup: 5e-4 x 16 / 2000
        self.assertAlmostEqual(rr.expected_lr(wsd, 300000), 5e-4)  # the stable phase
        self.assertAlmostEqual(rr.expected_lr(wsd, 634880 - 126976 / 2), 2.5e-4)  # halfway through the linear decay
        self.assertEqual(rr.expected_lr(wsd, 700000), 0.0)
        cosine = rr.RunArgs(["--lr", "1e-5", "--min-lr", "1e-6", "--lr-warmup-samples", "320", "--train-samples",
                             "6720", "--lr-decay-style", "cosine"])
        self.assertAlmostEqual(rr.expected_lr(cosine, 320 + (6720 - 320) / 2), 5.5e-6)
        constant = rr.RunArgs(["--lr", "1e-7", "--lr-warmup-samples", "80", "--train-samples", "512000",
                               "--lr-decay-style", "constant"])
        self.assertAlmostEqual(rr.expected_lr(constant, 16), 2e-8)
        self.assertAlmostEqual(rr.expected_lr(constant, 160), 1e-7)
        iters = rr.RunArgs(["--lr", "1e-3", "--train-iters", "100", "--global-batch-size", "8", "--lr-warmup-iters",
                            "10"])  # the default decay style is linear, over train-iters x batch samples
        self.assertAlmostEqual(rr.expected_lr(iters, 40), 5e-4)  # half of the 80 warmup samples
        self.assertAlmostEqual(rr.expected_lr(iters, 80 + (800 - 80) / 4), 7.5e-4)
        self.assertIsNone(rr.expected_lr(rr.RunArgs([]), 16))

    def test_lr_check(self):
        args = rr.RunArgs(WSD_ARGS)
        good = rr.lr_check(args, {1: 4e-6, 2: 8e-6}, {1: 16, 2: 32})
        self.assertEqual(good["checked"], 2)
        self.assertLess(good["max_rel_error"], 1e-12)
        bad = rr.lr_check(args, {1: 4e-6, 2: 1e-5}, {1: 16, 2: 32})
        self.assertEqual(bad["worst"]["iteration"], 2)
        self.assertAlmostEqual(bad["max_rel_error"], 2e-6 / 5e-4)

    def test_grad_norm_spikes(self):
        values = {i: 1.0 for i in range(1, 30)} | {30: 10.5, 31: 9.0, 3: 50.0}
        self.assertEqual(rr.spikes(values), [30])  # iteration 3 has only 2 values before it

    def test_window_skips_each_launch_start_and_the_profiled_steps(self):
        args = rr.RunArgs(["--profile", "--profile-step-start", "36", "--profile-step-end", "38"])
        self.assertEqual(rr.profiled_iterations(args), {36, 37, 38, 39})
        self.assertEqual(rr.profiled_iterations(rr.RunArgs(["--bf16"])), set())
        window = rr.throughput_window(range(1, 41), 10, [1], rr.profiled_iterations(args))
        self.assertEqual(window, list(range(11, 36)) + [40])
        resumed = rr.throughput_window(range(41, 81), 10, [41], set())  # a launch resumed at iteration 41
        self.assertEqual(resumed[0], 51)

    def test_throughput_and_both_mfus(self):
        series = {"step_ms": {1: 9000.0, 2: 1000.0, 3: 1000.0, 4: 1500.0},
                  "tflops": {1: 5.0, 2: 150.0, 3: 160.0, 4: 100.0}, "batch": {i: 512.0 for i in range(1, 5)}}
        t = rr.throughput(series, [2, 3, 4], 8, 4096, 1.22e9, 989.4)
        self.assertEqual((t["step_ms_median"], t["tflops_median"]), (1000.0, 150.0))
        self.assertAlmostEqual(t["step_ms_mean"], 3500.0 / 3)
        self.assertAlmostEqual(t["tokens_per_s"], 512 * 4096)
        self.assertAlmostEqual(t["tokens_per_s_per_gpu"], 512 * 4096 / 8)
        self.assertAlmostEqual(t["mfu_megatron"], 150.0 / 989.4)
        self.assertAlmostEqual(t["mfu_6p"], 6 * 1.22e9 * 512 * 4096 / (8 * 989.4e12))

    def test_merge_prefers_tensorboard_and_converts_units(self):
        iters = [{"iteration": 1, "grad norm": 1.234, "elapsed time per iteration (ms)": 4700.0},
                 {"iteration": 2, "grad norm": 1.111, "elapsed time per iteration (ms)": 510.0}]
        tb = {"grad-norm": {2: 1.11123}, "iteration-time": {2: 0.5}, "mem-max-allocated-bytes": {1: 6 * 2 ** 30},
              "lm loss validation": {100: 7.0}}
        series, sources = rr.merge_series(iters, tb)
        self.assertEqual(series["grad_norm"], {1: 1.234, 2: 1.11123})
        self.assertEqual(series["step_ms"], {1: 4700.0, 2: 500.0})  # TensorBoard has no first iteration
        self.assertEqual(series["mem_max_allocated_mib"], {1: 6144.0})
        self.assertEqual((sources["grad_norm"], sources["mem_max_allocated_mib"]), ("log+tb", "tb"))
        valid = rr.merge_validation([{"iteration": 50, "loss": 7.5, "set": None, "end_of_training": False,
                                      "source": "log"}], tb)
        self.assertEqual([(v["iteration"], v["source"]) for v in valid], [(50, "log"), (100, "tb")])
        self.assertAlmostEqual(valid[1]["ppl"], math.exp(7.0))

    def test_load_tb_with_and_without_tensorboard(self):
        with tempfile.TemporaryDirectory() as d:
            tb_dir = Path(d) / "tb"
            self.assertEqual(rr.load_tb(tb_dir), (None, "no event files"))
            tb_dir.mkdir()
            (tb_dir / "events.out.tfevents.1795659507.host.1.0").write_bytes(b"")
            FakeAccumulator.scalars = {"lm loss": {1: 11.8, 2: 11.7}, "throughput": {2: 49.5}}
            FakeAccumulator.calls = []
            with mock.patch.dict(sys.modules, fake_tensorboard()):
                series, note = rr.load_tb(tb_dir)
            self.assertEqual(note, "read")
            self.assertEqual(series, {"lm loss": {1: 11.8, 2: 11.7}, "throughput": {2: 49.5}})
            self.assertEqual(FakeAccumulator.calls, [(str(tb_dir), {"scalars": 0})])  # 0: keep every event
            with mock.patch.dict(sys.modules, {"tensorboard": None}):
                series, note = rr.load_tb(tb_dir)
            self.assertIsNone(series)
            self.assertIn("not installed", note)

    def test_maxvio_rules(self):
        rows = [maxvio_row(10, 0, [10, 10, 10, 10], scope="rank_captured_step", rank=0),
                maxvio_row(10, 0, [10, 10, 10, 10]), maxvio_row(10, 1, [12, 8, 10, 10]),
                maxvio_row(40, 0, [33, 3, 2, 2]), maxvio_row(40, 1, [20, 0, 10, 10])]
        s = rr.maxvio_summary(rows, "pretrain")
        self.assertEqual(s["scope"], "pooled_captured_step")  # pooled over ranks wins over each rank's own
        self.assertAlmostEqual(s["final"], 33 / 10 - 1)
        at_two = rr.maxvio_summary([maxvio_row(40, 0, [30, 4, 3, 3])], "pretrain")
        self.assertEqual(at_two["alarms"], [])  # MaxVio 2 is not above 2
        self.assertEqual((s["max_step"], s["max_layer"], s["dead_final"]), (40, "0", 1))
        self.assertEqual(len(s["alarms"]), 2)  # layer 0 above 2, and the dead expert of layer 1
        rl = rr.maxvio_summary(rows[1:], "rl")  # first values 0 and 0.2: layer 1 at 1.0 > 2 x 0.2
        self.assertTrue(any("layer 1 at step 40" in a for a in rl["alarms"]))
        two_ranks = rr.maxvio_summary([maxvio_row(10, 0, [5, 5], "rank_captured_step", 0),
                                       maxvio_row(10, 0, [9, 1], "rank_captured_step", 1)], "pretrain")
        self.assertTrue(two_ranks["per_rank_local"])
        self.assertEqual(two_ranks["max_layer"], "0/rank1")

    def test_memory_peaks_and_state(self):
        parsed = rr.parse_log("\n".join([memory_line("after 1 iterations", 1500, 6000, 6100, 7000),
                                         memory_line("after 2 iterations", 1600, 6500, 7000, 7100)]))
        m = rr.memory(parsed, {"mem_max_allocated_mib": {3: 6600.0}, "mem_reserved_mib": {3: 7050.0}})
        self.assertEqual((m["peak_allocated_mib"], m["peak_allocated_source"]), (6600.0, "log+tb"))
        self.assertEqual((m["peak_reserved_mib"], m["tb_reserved_max_mib"]), (7100.0, 7050.0))
        self.assertEqual((m["state_mib"], m["state_after_iteration"]), (1600.0, 2))


class TestGpuAndNccl(unittest.TestCase):
    CSV = "\n".join([
        "timestamp, index, utilization.gpu [%], temperature.gpu, power.draw [W], memory.used [MiB], "
        "clocks.current.sm [MHz], ecc.errors.uncorrected.volatile.total",
        "2026/11/26 02:00:05.000, 0, 100 %, 60, 650.50 W, 70000 MiB, 1980 MHz, [N/A]",
        "2026/11/26 02:00:05.000, 1, 90 %, 85, 710.00 W, 71000 MiB, 1980 MHz, 1",
        "timestamp, index, utilization.gpu [%], temperature.gpu, power.draw [W], memory.used [MiB], "
        "clocks.current.sm [MHz], ecc.errors.uncorrected.volatile.total",
        "Failed to initialize NVML: Unknown Error",
        "2026/11/26 02:10:00.000, 0, 0 %, 40, 70.00 W, 0 MiB, 345 MHz, 0",
        "2026/11/26 02:10:00.000, 1, 0 %, 41, 71.00 W, 0 MiB, 345 MHz, 1"])

    def test_gpu_csv_stats_windows_and_alarms(self):
        rows = rr.parse_gpu_csv(self.CSV)
        self.assertEqual(len(rows), 4)
        self.assertIsNone(rows[0]["ecc"])
        start, end = datetime(2026, 11, 26, 2, 0, 0), datetime(2026, 11, 26, 2, 1, 0)
        g = rr.gpu_report(rows, {"v4router": (start, end)})
        self.assertEqual(g["gpus"], [0, 1])
        self.assertEqual(g["per_gpu"][0]["util_mean"], 50.0)
        self.assertAlmostEqual(g["per_gpu"][0]["util_p5"], 5.0)
        self.assertAlmostEqual(g["per_gpu"][1]["mem_max_gib"], 71000 / 1024)
        self.assertEqual(g["per_run"]["v4router"]["samples"], 2)  # the training window only: no idle samples
        self.assertEqual(g["per_run"]["v4router"]["util_mean"], 95.0)
        self.assertEqual(len(g["alarms"]), 3)  # GPU 1: temperature, ECC, power; GPU 0 is within all three
        self.assertTrue(all(a.startswith("GPU 1") for a in g["alarms"]))

    NCCL = "\n".join([
        "# nThread 1 nGpus 8 minBytes 8388608 maxBytes 8589934592 step: 4(factor) warmup iters: 5 iters: 20",
        "#",
        "#                                                              out-of-place                       in-place",
        "#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw "
        "#wrong",
        "#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)",
        "     8388608        262144     float    none      -1    123.4   67.98   59.48      0    120.1   69.85   61.12"
        "    N/A",
        "  8589934592     268435456     float    none      -1  24000.1  357.91  313.17      2  24100.0  356.43  311.88"
        "      0",
        "# Out of bounds values : 0 OK",
        "# Avg bus bandwidth    : 186.413 ",
        "#"])

    def test_nccl_table(self):
        n = rr.parse_nccl(self.NCCL)
        self.assertEqual([r["size"] for r in n["rows"]], [8388608, 8589934592])
        self.assertEqual(n["rows"][0]["busbw"], [59.48, 61.12])
        self.assertEqual(n["rows"][0]["wrong"], [0, None])
        self.assertEqual((n["max_busbw"], n["max_busbw_size"], n["avg_busbw"]), (313.17, 8589934592, 186.413))
        self.assertEqual(n["wrong_total"], 2)
        self.assertEqual(n["alarms"], ["#wrong = 2 > 0"])
        self.assertEqual(rr.parse_nccl("no table here")["alarms"], ["no nccl-tests table found"])


class TestReport(unittest.TestCase):
    """Whole runs on disk, through main()."""

    def write_run(self, root: Path, name: str, *, n=40, step_ms=500.0, tflops=50.0, loss=lambda it: 11.0 - 0.05 * it,
                  moe=True, p2p="", gc_every=0, end=None, extra=(), maxvio=None, nproc=8):
        run_dir = root / name
        run_dir.mkdir()
        (run_dir / "run_meta.txt").write_text(run_meta(WSD_ARGS + (MOE_ARGS if moe else []), nproc=nproc, p2p=p2p))
        lines = [iteration_line(it, step_ms=step_ms + (500.0 if gc_every and it % gc_every == 0 else 0.0),
                                tflops=tflops, loss=loss(it), moe=moe) for it in range(1, n + 1)]
        lines += list(extra) + [end or f"[exiting program at iteration {n}] datetime: {ts(n + 1)} "]
        (root / f"{name}.log").write_text("\n".join(lines) + "\n")
        if maxvio is not None:
            (run_dir / "maxvio.jsonl").write_text("".join(json.dumps(r) + "\n" for r in maxvio))
        return run_dir

    def test_study_comparisons_and_alarms(self):
        healthy = [maxvio_row(s, layer, [10, 11, 9, 10]) for s in (10, 40) for layer in (0, 1)]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            runs = {
                "dense": self.write_run(root, "dense", step_ms=500, tflops=60, moe=False, extra=[
                    validation_line(20, 10.2), validation_line(40, 9.1, end=True),
                    "Theoretical memory footprints: weight and optimizer=1000.00 MB, activation=1000.00 MB, "
                    "total=2000.00 MB", memory_line("after 2 iterations", 1500, 3000, 3100, 3200)]),
                "forced_even": self.write_run(root, "forced_even", step_ms=400, tflops=50, maxvio=healthy),
                "aux": self.write_run(root, "aux", step_ms=450, tflops=45, loss=lambda it: 11.1 - 0.05 * it,
                                      maxvio=healthy),
                "v4router": self.write_run(root, "v4router", step_ms=440, tflops=46, gc_every=5, maxvio=healthy,
                                           loss=lambda it: 11.05 - 0.05 * it, extra=[
                                               "  [2026-11-26 02:00:42.000000] successfully saved checkpoint from "
                                               "iteration      40 to /w/save [ t 1/1, gtp_remat 1/1, p 1/1 ]",
                                               "    save-checkpoint ....................: (2427.65, 2500.00)"]),
                "nvlink_off": self.write_run(root, "nvlink_off", n=30, step_ms=880, tflops=23, p2p="1", maxvio=healthy,
                                             end=f"[exiting program after 10.0 minutes] datetime: {ts(31)} "),
                "overlap": self.write_run(root, "overlap", step_ms=400, tflops=50, maxvio=healthy, extra=[
                    memory_line("after 40 iterations", 20000, 60000, 62000, 65000)]),
            }
            save = runs["v4router"] / "save" / "iter_0000040"
            save.mkdir(parents=True)
            (save / "weights.distcp").write_bytes(b"\0" * 3 * 2 ** 20)
            (root / "gpu.csv").write_text(TestGpuAndNccl.CSV)
            (root / "nccl_alltoall.txt").write_text(TestGpuAndNccl.NCCL.replace("      2  24100.0", "      0  24100.0"))
            (root / "nccl_alltoall_p2p_off.txt").write_text(TestGpuAndNccl.NCCL.replace("313.17", "40.00").replace(
                "311.88", "39.00").replace("      2  24100.0", "      0  24100.0"))
            argv = [a for n, p in runs.items() for a in ("--run", f"{n}={p}")] + [
                "--gpu-csv", str(root / "gpu.csv"), "--nccl", str(root / "nccl_alltoall.txt"),
                "--nccl", str(root / "nccl_alltoall_p2p_off.txt"), "--sizes", "--json", str(root / "report.json")]
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(rr.main(argv), 0)
            md, rep = out.getvalue(), json.loads((root / "report.json").read_text())

        for heading in ("Megatron Flags", "Training Metrics", "Throughput and Efficiency Metrics", "GPU-Level Metrics",
                        "Memory Model", "Balancing Study Metrics", "Stage 2: SFT - Training Metrics",
                        "NVLink-Off Comparison", "Pre-Training Infrastructure Checks", "Key Thresholds and Alerts"):
            self.assertIn(f"## {heading}", md)
        v4 = rep["runs"]["v4router"]
        self.assertEqual((v4["window"]["first"], v4["window"]["count"]), (11, 30))
        self.assertEqual(v4["throughput"]["step_ms_median"], 440.0)  # the manual-GC steps move the mean only
        self.assertAlmostEqual(v4["throughput"]["step_ms_mean"], 440.0 + 500.0 / 5)
        self.assertEqual((v4["throughput"]["gpus"], v4["gpus_source"]), (8, "run_meta.txt NPROC"))
        self.assertEqual(v4["lr"]["check"]["checked"], 40)
        self.assertLess(v4["lr"]["check"]["max_rel_error"], rr.LR_TOLERANCE)
        self.assertEqual(v4["tokens"]["tokens"], 40 * 16 * 4096)
        self.assertEqual(v4["checkpoints"]["saves"][0]["time_ms"], 2500.0)
        self.assertEqual([(Path(s["path"]).name, s["gib"]) for s in v4["checkpoints"]["sizes"]],
                         [("iter_0000040", 3 / 1024)])
        self.assertIn("--save-tokens-per-expert-interval", v4["flags"]["not_seen"])  # no counts files were written
        self.assertIn("--log-throughput", v4["flags"]["seen"])
        dense = rep["runs"]["dense"]
        self.assertEqual([v["iteration"] for v in dense["validation"]], [20, 40])
        self.assertEqual(dense["memory"]["theoretical"]["total_mib"], 2000.0)
        self.assertIn("--save-tokens-per-expert-interval", dense["flags"]["not_applicable"])

        c = rep["comparisons"]
        self.assertAlmostEqual(c["throughput_vs_dense"]["v4router"]["tflops_ratio"], 46 / 60)
        self.assertAlmostEqual(c["throughput_vs_dense"]["v4router"]["tokens_per_s_ratio"], 500 / 440)
        self.assertAlmostEqual(c["load_balance_gap"]["gap_percent"], (1 - 46 / 50) * 100)
        nv = c["nvlink_off"]
        self.assertAlmostEqual(nv["tflops_drop_percent"], 50.0)
        self.assertAlmostEqual(nv["step_time_increase_percent"], 100.0)
        self.assertEqual((nv["iterations"], nv["nccl_p2p_disable_recorded"]), ([40, 30], "1"))
        self.assertIn("minutes", nv["end"])
        self.assertEqual(nv["nccl_max_busbw"], [313.17, 61.12])
        self.assertEqual((c["overlap"]["faster"], c["overlap"]["fits"], c["overlap"]["keep"]), (True, True, True))
        self.assertIn("KEEP the overlap flags", md)
        dvm = c["dense_vs_moe_loss"]["v4router"]
        self.assertEqual([a["iteration"] for a in dvm["at"]], [10, 20, 30, 40])
        self.assertAlmostEqual(dvm["at"][-1]["moe_minus_dense"], 0.05)
        self.assertEqual([b["run"] for b in c["balancing_table"]],
                         ["dense", "forced_even", "aux", "v4router", "nvlink_off", "overlap"])
        ab = c["abort_checks"]
        self.assertTrue(ab["v4_healthy"]["pass"])
        self.assertAlmostEqual(ab["v4_vs_aux_loss_31_40"]["difference"], -0.05)
        self.assertTrue(ab["v4_vs_aux_loss_31_40"]["pass"])

        g = rep["gpu"]
        self.assertEqual(g["per_run"]["dense"]["samples"], 2)  # the 02:10 idle samples fall outside every run
        alarms = "\n".join(rep["alarms"])
        self.assertIn("GPU 1: temperature 85 C", alarms)
        self.assertIn("GPU 1: 1 uncorrected ECC errors", alarms)
        self.assertIn("GPU 1: power 710 W", alarms)
        self.assertIn("infrastructure: the nvidia-smi log shows 2 GPUs, expected 8", alarms)
        self.assertNotIn("abort check failed", alarms)

    def test_overlap_that_does_not_fit_is_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            runs = {"v4router": self.write_run(root, "v4router", tflops=46),
                    "overlap": self.write_run(root, "overlap", tflops=50, extra=[
                        memory_line("after 40 iterations", 20000, 75000, 76000, 79000)])}
            rep = rr.build_report(list(runs.items()), opts())
        self.assertEqual((rep["comparisons"]["overlap"]["faster"], rep["comparisons"]["overlap"]["fits"]),
                         (True, False))
        self.assertFalse(rep["comparisons"]["overlap"]["keep"])
        self.assertTrue(any("peak allocated 73.2 GiB > 70 GiB" in a for a in rep["alarms"]))
        with tempfile.TemporaryDirectory() as d:  # no memory line: the verdict waits for one
            root = Path(d)
            runs = {"v4router": self.write_run(root, "v4router", tflops=46),
                    "overlap": self.write_run(root, "overlap", tflops=50)}
            ov = rr.build_report(list(runs.items()), opts())["comparisons"]["overlap"]
        self.assertEqual((ov["faster"], ov["fits"], ov["keep"]), (True, None, None))
        with tempfile.TemporaryDirectory() as d:  # stopped early (an OOM): it does not fit
            root = Path(d)
            runs = {"v4router": self.write_run(root, "v4router", tflops=46),
                    "overlap": self.write_run(root, "overlap", n=3, tflops=50,
                                              end="Traceback (most recent call last):")}
            ov = rr.build_report(list(runs.items()), opts())["comparisons"]["overlap"]
        self.assertEqual((ov["completed"], ov["fits"], ov["keep"]), (False, False, False))

    def test_main_run_checks_and_sft(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            extra = [validation_line(it, 8.0 - it / 1000) for it in (100, 600, 1100)]
            runs = {"pretrain": self.write_run(root, "pretrain", n=1200, loss=lambda it: 9.0 - it / 1000, extra=extra),
                    "sft": self.write_run(root, "sft", n=20, step_ms=1000, loss=lambda it: 2.0 - it / 100, moe=True)}
            rep = rr.build_report(list(runs.items()), opts())
            md = rr.render(rep)
        ab = rep["comparisons"]["abort_checks"]
        self.assertEqual(ab["pretrain_falling"]["validation_iterations"], [600, 1100])
        self.assertTrue(ab["pretrain_falling"]["pass"])
        self.assertTrue(ab["pretrain_no_nan_or_spike"]["pass"])
        self.assertFalse(ab["pretrain_time_cap"]["safety_net"])
        self.assertEqual(rep["runs"]["sft"]["stage"], "sft")
        self.assertAlmostEqual(rep["comparisons"]["sft_vs_pretrain"]["step_ms_ratio"], 2.0)
        self.assertIn("of 20 iterations above the clip 1", md)

    def test_tensorboard_values_flow_into_the_run_summary(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = self.write_run(Path(d), "v4router", n=20, step_ms=500.0, tflops=50.0)
            (run_dir / "tb").mkdir()
            (run_dir / "tb" / "events.out.tfevents.1795660583.host.1.0").write_bytes(b"")
            FakeAccumulator.scalars = {"throughput": {i: 52.25 for i in range(1, 21)},
                                       "iteration-time": {i: 0.4 for i in range(2, 21)},
                                       "mem-max-allocated-bytes": {20: 12 * 2 ** 30},
                                       "max_attention_logit": {1: 5.0, 7: 9.5, 20: 6.5},
                                       "moe/seq_load_balancing_loss_layer_0": {1: 1.0}}
            with mock.patch.dict(sys.modules, fake_tensorboard()):
                r = rr.summarize_run("v4router", run_dir, opts())
        self.assertEqual(r["tb"], "read")
        self.assertEqual((r["throughput"]["tflops_median"], r["throughput"]["step_ms_median"]), (52.25, 400.0))
        self.assertEqual((r["memory"]["peak_allocated_mib"], r["memory"]["peak_allocated_source"]), (12288.0, "tb"))
        self.assertEqual(r["max_attention_logit"], {"final": 6.5, "max": 9.5, "max_iteration": 7})
        self.assertIn("--log-throughput", r["flags"]["seen"])
        self.assertEqual(r["sources"]["tflops"], "log+tb")

    def test_nan_iterations_are_counted_and_an_empty_gpu_log_is_not_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "dense").mkdir()
            (root / "dense.log").write_text("\n".join(iteration_line(i, loss=None, grad=float("nan"), nan=1)
                                                      for i in range(1, 13)))
            (root / "gpu.csv").write_text("")
            rep = rr.build_report([("dense", root / "dense")], opts(), root / "gpu.csv")
        r = rep["runs"]["dense"]
        self.assertEqual((r["iterations"]["count"], r["iterations"]["with_loss"]), (12, 0))
        self.assertEqual(r["loss"]["nan_iterations"], 12)
        self.assertTrue(any("NaN/Inf" in a for a in rep["alarms"]))
        self.assertIsNone(rep["gpu"])
        self.assertIn("no nvidia-smi rows", rep["inputs"]["gpu_csv_missing"])
        self.assertFalse(any("GPUs, expected" in a for a in rep["alarms"]))

    def test_missing_inputs_are_reported_not_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(rr.main(["--run", f"dense={d}/nothing", "--gpu-csv", f"{d}/no.csv",
                                          "--nccl", f"{d}/no.txt"]), 0)
            md = out.getvalue()
        for text in ("run directory: not recorded", "log: not recorded", "run_meta.txt: not recorded",
                     "no.csv: no such file): not recorded", "no.txt: no such file, not recorded",
                     "| dense | not recorded-not recorded | not recorded |"):
            self.assertIn(text, md)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            rr.main(["--run", "no-equals-sign"])


if __name__ == "__main__":
    unittest.main()
