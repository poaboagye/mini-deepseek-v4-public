"""Unit tests for scripts/make_serving_prompts.py and scripts/serving_report.py (spec section 3.14).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import make_serving_prompts as prompts  # noqa: E402
import serving_report as report  # noqa: E402
from rl.curriculum_data import question_hash  # noqa: E402


class TestServingExtras(unittest.TestCase):
    LOG = ("  max_requests:            512\n  block_size_tokens:       256\n  max_kv_blocks_per_req:   1\n"
           "  KV cache:\n    block_size_bytes:      2.62e+05 bytes\n    usable_blocks:         81919 (20 GB)\n")

    def test_kv_summary(self):
        kv = report.kv_summary(self.LOG)
        self.assertAlmostEqual(kv["kv_bytes_per_token"], 262000 / 256)  # the log rounds 262,144 to 2.62e+05
        self.assertEqual(kv["batch_capacity_kv"], 81919)
        self.assertEqual(kv["batch_capacity"], 512)  # bounded by max_requests

    def test_gpus_from_run_meta(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "serve"
            run.mkdir()
            (run / "run_meta.txt").write_text("env: NCCL_P2P_DISABLE= NPROC=8 LAUNCH_PREFIX=\n")
            self.assertEqual(report.gpus_of(run), 8)
            self.assertIsNone(report.gpus_of(Path(d)))


class TestServingPrompts(unittest.TestCase):
    QUESTIONS = ["What is 2 + 3?", "A farmer has 7 cows.", "Tom has 4 apples.", "Sum 1 to 10."]

    def lines(self):
        return [json.dumps({"question": q, "answer": "x"}) for q in self.QUESTIONS] + [""]

    def test_hash_order_and_the_rl_prompt_format(self):
        out = prompts.serving_prompts(self.lines(), 3)
        expected = sorted(self.QUESTIONS, key=question_hash)[:3]
        self.assertEqual(out, [{"text": q + "\n"} for q in expected])

    def test_refuses_more_prompts_than_questions(self):
        with self.assertRaises(ValueError):
            prompts.serving_prompts(self.lines(), 5)


class TestServingReport(unittest.TestCase):
    @staticmethod
    def request(ttft, latency, n_tokens):
        return {"input_prompt": "q\n", "generated_tokens": list(range(n_tokens)), "ttft": ttft, "latency": latency}

    def test_tpot_is_decode_time_per_token_after_the_first(self):
        results = {"0": self.request(0.05, 0.05 + 255 * 0.02, 256), "1": self.request(0.07, 0.07 + 255 * 0.04, 256),
                   "throughput": [900.0, 1000.0], "mem-max-allocated-bytes": 1, "lifetime_prefill_token_count": 9}
        s = report.summarise(results)
        self.assertEqual(s["requests"], 2)
        self.assertEqual((s["tokens_min"], s["tokens_max"]), (256, 256))
        self.assertAlmostEqual(s["ttft_ms"]["mean"], 60.0)
        self.assertAlmostEqual(s["tpot_ms"]["mean"], 30.0)
        self.assertAlmostEqual(s["tpot_ms"]["p50"], 30.0)
        self.assertAlmostEqual(s["tpot_ms"]["max"], 40.0)
        self.assertEqual(s["throughput_tok_s"], 1000.0)  # the last pass: the first is the warm-up

    def test_requests_without_latency_have_no_tpot(self):
        s = report.summarise({"0": self.request(0.05, None, 16)})
        self.assertIsNone(s["tpot_ms"])
        self.assertEqual(s["tpot_requests"], 0)
        self.assertAlmostEqual(s["ttft_ms"]["p90"], 50.0)

    def test_percentile_interpolates(self):
        self.assertAlmostEqual(report.percentile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
        self.assertAlmostEqual(report.percentile([1.0, 2.0, 3.0, 4.0], 0.9), 3.7)
        self.assertEqual(report.percentile([5.0], 0.9), 5.0)

    def test_a_file_without_requests_is_refused(self):
        with self.assertRaises(ValueError):
            report.summarise({"throughput": [1.0]})


if __name__ == "__main__":
    unittest.main()
