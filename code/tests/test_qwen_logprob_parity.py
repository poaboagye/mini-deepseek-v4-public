"""Unit tests for scripts/qwen_logprob_parity.py's alignment and comparison (the model side needs a GPU and runs on
the pod, RUNBOOK part C, C7).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import qwen_logprob_parity as qlp  # noqa: E402

EOS = 151643


class TestAlign(unittest.TestCase):
    def test_same_length_or_one_more_for_the_end_token(self):
        self.assertEqual(qlp.align([5, 6, 7], [-0.1, -0.2, -0.3], EOS), [5, 6, 7])
        self.assertEqual(qlp.align([5, 6], [-0.1, -0.2, -0.3], EOS), [5, 6, EOS])  # the end token is not in the text
        self.assertIsNone(qlp.align([5], [-0.1, -0.2, -0.3], EOS))
        self.assertIsNone(qlp.align([5, 6, 7, 8], [-0.1, -0.2], EOS))


class TestCompare(unittest.TestCase):
    def test_bf16_sized_differences_pass(self):
        megatron = [[-0.10, -2.00, -0.50, -1.20] * 50]
        hugging_face = [[x + 0.02 for x in megatron[0]]]
        report = qlp.compare(list(zip(megatron, hugging_face)))
        self.assertEqual(report["verdict"], "PASS")
        self.assertAlmostEqual(report["mean_abs_diff"], 0.02, places=6)
        self.assertEqual(report["share_over_0.5"], 0.0)
        self.assertGreater(report["pearson"], 0.999)

    def test_a_wrong_mapping_fails(self):
        megatron = [[-0.1, -0.2, -0.3, -0.4] * 50]
        hugging_face = [[-3.0, -6.5, -1.0, -9.0] * 50]  # whole nats apart
        self.assertEqual(qlp.compare(list(zip(megatron, hugging_face)))["verdict"], "FAIL")

    def test_a_few_outliers_are_tolerated_but_not_many(self):
        base = [-0.1] * 1000
        few = [x + (3.0 if i < 5 else 0.0) for i, x in enumerate(base)]  # 0.5% of tokens over 0.5
        many = [x + (3.0 if i < 50 else 0.0) for i, x in enumerate(base)]  # 5%
        self.assertEqual(qlp.compare([(base, few)])["verdict"], "PASS")
        self.assertEqual(qlp.compare([(base, many)])["verdict"], "FAIL")

    def test_nothing_to_compare_fails(self):
        self.assertEqual(qlp.compare([])["verdict"], "FAIL")


if __name__ == "__main__":
    unittest.main()
