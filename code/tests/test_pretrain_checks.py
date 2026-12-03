"""scripts/pretrain_checks.py: spec section 7's checks after pretraining, on synthetic Megatron logs.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import pretrain_checks as pc  # noqa: E402


def log(losses, steps, vals, exited=True, nan=0):
    lines = [f" [2026-11-26 18:00:00.000000] iteration {i:8d}/{steps:8d} | consumed samples: {i * 512} | "
             f"lm loss: {loss:.6E} | loss scale: 1.0 | grad norm: 0.300 | number of skipped iterations:   0 | "
             f"number of nan iterations: {nan:3d} |" for i, loss in enumerate(losses, start=1)]
    lines += [f" validation loss at iteration {i} | lm loss value: {v:.6E} | lm loss PPL: 1.0E+01 | "
              for i, v in vals.items()]
    if exited:
        lines.append(f"[exiting program at iteration {len(losses)}] datetime: 2026-11-26 21:30:00")
    return "\n".join(lines) + "\n"


class TestPretrainChecks(unittest.TestCase):
    def run_checks(self, text, steps):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pretrain.log"
            p.write_text(text, encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                rc = pc.main(["pretrain_checks.py", str(p), str(steps)])
        return rc, out.getvalue()

    def test_a_healthy_run_passes(self):
        losses = [8.0 - 4.0 * i / 1240 for i in range(1240)]
        vals = {i: 8.0 - 4.0 * i / 1240 + 0.05 for i in range(100, 1241, 100)}
        rc, out = self.run_checks(log(losses, 1240, vals), 1240)
        self.assertEqual(rc, 0, out)
        self.assertIn("ALL PASS", out)

    def test_an_unrecovered_spike_fails_check_2(self):
        losses = [5.0] * 600 + [9.0] * 640  # jumps at step 601 and stays up
        vals = {i: 5.0 for i in range(100, 1241, 100)}
        rc, out = self.run_checks(log(losses, 1240, vals), 1240)
        self.assertEqual(rc, 1)
        self.assertIn("CHECK 2 FAIL", out)

    def test_a_short_run_is_reported_in_check_3(self):
        losses = [8.0 - 4.0 * i / 1240 for i in range(900)]
        vals = {i: 8.0 - 4.0 * i / 1240 for i in range(100, 901, 100)}
        rc, out = self.run_checks(log(losses, 1240, vals, exited=False), 1240)
        self.assertIn("SAFETY NET or early stop", out)
        self.assertNotIn("ALL PASS", out)


if __name__ == "__main__":
    unittest.main()
