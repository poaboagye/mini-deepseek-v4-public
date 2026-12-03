"""Unit tests for scripts/run_monitor.py (metrics reference: "Key Thresholds and Alerts", "Failure Modes").

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import run_monitor as mon  # noqa: E402


def log_line(it, loss, grad=1.0, nan=0):
    return (f" [2026-11-26 02:19:37] iteration {it:8d}/   39680 | consumed samples: {it * 16:8d}/ 634880 (0.1%) | "
            f"elapsed time per iteration (ms): 592.5 | learning rate: 2.000000E-04 | global batch size:    16 | "
            f"lm loss: {loss:.6E} | loss scale: 1.0 | grad norm: {grad:.3f} | num zeros: 0.0 | "
            f"number of skipped iterations:   0 | number of nan iterations: {nan:3d} |")


def checks(alarms):
    return [a["check"] for a in alarms]


class TestTraining(unittest.TestCase):
    def test_quiet_run_has_no_alarm(self):
        text = "\n".join(log_line(i, 10.0 - i * 0.01) for i in range(1, 201))
        self.assertEqual(mon.training_checks("r", text), [])

    def test_loss_and_grad_spikes_and_nan(self):
        lines = [log_line(i, 5.0, 1.0) for i in range(1, 30)] + [log_line(30, 60.0, 12.0, nan=1)]
        found = checks(mon.training_checks("r", "\n".join(lines)))
        self.assertIn("loss spike > 10x", found)
        self.assertIn("grad-norm spike > 10x", found)
        self.assertIn("NaN iterations", found)

    def test_flat_loss_and_memory(self):
        text = "\n".join(log_line(i, 5.0) for i in range(1, 201))
        text += "\n[Rank 0] (after 1 iterations) memory (MB) | allocated: 1.0 | max allocated: 75000.0 | reserved: 2.0"
        found = checks(mon.training_checks("r", text))
        self.assertIn("loss not decreasing", found)
        self.assertIn("peak allocated > 70 GB", found)


class TestMoeAndRl(unittest.TestCase):
    def test_maxvio_rules_and_dead_experts(self):
        rows = [{"scope": "rank_captured_step", "block": "decoder", "layer": 1, "step": 10, "maxvio": 0.5,
                 "counts": [5, 5, 5, 5]},
                {"scope": "rank_captured_step", "block": "decoder", "layer": 1, "step": 20, "maxvio": 2.5,
                 "counts": [0, 9, 6, 5]}]
        found = checks(mon.maxvio_checks("r", rows))
        self.assertEqual(sorted(found), ["MaxVio > 2", "MaxVio > 2x baseline", "dead expert"])

    def test_ranks_are_not_compared_with_each_other(self):
        # The 8 x H100 pod's B2 (2026-11-26): per-rank rows differ (0.21 on one rank, 0.53 on another) while the
        # global batch's (pooled) MaxVio falls; the first version compared ranks with each other and alarmed.
        def row(scope, step, v, rank=None):
            r = {"scope": scope, "block": "decoder", "layer": 1, "step": step, "maxvio": v, "counts": [5, 5, 5, 5]}
            return r if rank is None else {**r, "rank": rank}
        rows = [row("rank_captured_step", 100, 0.21, 0), row("rank_captured_step", 100, 0.53, 3),
                row("rank_captured_step", 200, 0.40, 0), row("rank_captured_step", 200, 0.45, 3),
                row("pooled_captured_step", 100, 0.74), row("pooled_captured_step", 200, 0.44)]
        self.assertEqual(checks(mon.maxvio_checks("r", rows)), [])
        rows.append(row("pooled_captured_step", 300, 1.6))  # the global batch doubles its first value: alarm
        self.assertEqual(checks(mon.maxvio_checks("r", rows)), ["MaxVio > 2x baseline"])

    def test_one_gpu_uses_each_ranks_own_baseline(self):
        rows = [{"scope": "rank_captured_step", "block": "decoder", "layer": 1, "step": s, "rank": rk, "maxvio": v}
                for s, rk, v in ((100, 0, 0.2), (100, 1, 0.6), (200, 0, 0.3), (200, 1, 0.7))]
        self.assertEqual(checks(mon.maxvio_checks("r", rows)), [])  # rank 1's 0.7 is not compared with rank 0's 0.2

    def test_gspo_step_rules(self):
        steps = [{"step": i, "reward_std": 0.3, "solve_rate": 0.4, "mixed_group_share": 0.5, "length_p50": 100,
                  "length_p99": 400, "reward_mean": 0.1 * i} for i in range(1, 11)]
        steps[-1].update(solve_rate=0.05, reward_std=0.0, mixed_group_share=0.1, length_p50=1)
        found = checks(mon.gspo_step_checks("r", steps))
        for c in ("reward std = 0", "solve rate outside 0.1-0.8", "mixed-group share < 30%", "length collapse",
                  "reward hacking?"):
            self.assertIn(c, found)
        long = [{"step": i, "length_p99": 1530} for i in range(5)]
        self.assertIn("length explosion", checks(mon.gspo_step_checks("r", long)))

    def test_eval_format_thresholds(self):
        rows = [{"env": "curriculum", "greedy_format_ok": ok} for ok in [True] * 7 + [False] * 3]
        self.assertEqual(checks(mon.eval_checks("eval_sft", rows)), ["format compliance < 80%"])
        self.assertEqual(checks(mon.eval_checks("eval_gspo", rows)), ["format compliance < 90%"])
        low = [{"env": "curriculum", "greedy_format_ok": False}] * 6 + [{"env": "curriculum", "greedy_format_ok": True}] * 4
        self.assertIn("format compliance < 50% (the SFT -> RL gate)", checks(mon.eval_checks("eval_sft", low)))

    def test_gpu_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "gpu.csv"
            p.write_text("timestamp, index, utilization.gpu [%], temperature.gpu, power.draw [W], memory.used [MiB], "
                         "clocks.current.sm [MHz], ecc.errors.uncorrected.volatile.total\n"
                         "2026/11/26 03:36:34.209, 0, 95 %, 85, 710.00 W, 70000 MiB, 1980 MHz, 1\n"
                         "2026/11/26 03:36:34.209, 1, 95 %, 60, 500.00 W, 70000 MiB, 1980 MHz, [N/A]\n")
            found = checks(mon.gpu_checks(p))
        self.assertEqual(sorted(found), ["ECC errors > 0", "power > 705 W", "temperature > 83 C"])

    def test_monitor_over_a_runs_dir(self):
        with tempfile.TemporaryDirectory() as d:
            runs = Path(d)
            (runs / "pretrain.log").write_text("\n".join(log_line(i, 9.0 - i * 0.01) for i in range(1, 60)))
            (runs / "gspo").mkdir()
            (runs / "gspo.log").write_text("")
            (runs / "gspo" / "step_stats.jsonl").write_text(json.dumps({"step": 1, "reward_std": 0.0}) + "\n")
            (runs / "gspo" / "seq_stats").mkdir()
            (runs / "gspo" / "seq_stats" / "rank0.jsonl").write_text(
                "".join(json.dumps({"iteration": i, "kl": 0.0, "log_ratio": 0.0, "clipped": False, "tokens": 5,
                                    "advantage": 0.0}) + "\n" for i in range(4)))
            alarms, notes = mon.monitor(runs, None)
            self.assertEqual(checks(alarms), ["reward std = 0"])
            self.assertEqual(notes, ["gpu.csv: no data"])
            self.assertEqual(mon.main(["--runs", str(runs), "--fail"]), 2)


if __name__ == "__main__":
    unittest.main()
