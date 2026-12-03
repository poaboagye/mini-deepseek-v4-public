"""Tests for scripts/compare_checkpoints.py: it must report identical weights as identical and catch a one-value change.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location(
    "compare_checkpoints", Path(__file__).resolve().parents[1] / "scripts" / "compare_checkpoints.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def state(seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"w": torch.randn(4, 4, generator=g), "b": torch.randn(4, generator=g)}


class TestCompareCheckpoints(unittest.TestCase):
    def test_identical(self):
        r = C.compare(state(), state())
        self.assertEqual(r["differing"], 0)

    def test_one_value_one_ulp_apart_is_caught(self):
        a, b = state(), state()
        b["w"][2, 3] = torch.nextafter(b["w"][2, 3], torch.tensor(float("inf")))
        r = C.compare(a, b)
        self.assertEqual(r["differing"], 1)
        self.assertEqual(r["first"], "w")
        self.assertGreater(r["max_abs_diff"], 0)

    def test_key_mismatch(self):
        b = state(); b["extra"] = torch.zeros(1)
        self.assertFalse(C.compare(state(), b)["same_keys"])

    def test_resume_checkpoint_format_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            pa, pb, pc = (str(Path(tmp) / n) for n in ("a.pth", "b.pth", "c.pth"))
            torch.save({"model": state(), "optimizer": {}}, pa)
            torch.save(state(), pb)
            torch.save({"model": state(1)}, pc)
            self.assertEqual(C.main([pa, pb]), 0)
            self.assertEqual(C.main([pa, pc]), 1)

    def test_signed_zero_and_nan_bits(self):
        a, b = state(), state()
        a["w"][0, 0], b["w"][0, 0] = 0.0, -0.0
        self.assertEqual(C.compare(a, b)["differing"], 1)
        a, b = state(), state()
        a["w"][0, 0] = b["w"][0, 0] = float("nan")
        self.assertEqual(C.compare(a, b)["differing"], 0)

    def test_missing_file_and_shape_mismatch_are_errors_not_differences(self):
        with tempfile.TemporaryDirectory() as tmp:
            pa, pb = str(Path(tmp) / "a.pth"), str(Path(tmp) / "b.pth")
            torch.save(state(), pa)
            self.assertEqual(C.main([pa, str(Path(tmp) / "missing.pth")]), 3)
            b = state(); b["w"] = torch.zeros(2, 2)
            torch.save(b, pb)
            self.assertEqual(C.main([pa, pb]), 3)


if __name__ == "__main__":
    unittest.main()
