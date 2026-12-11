"""Unit tests for demo/serving_metrics.py: the nearest-rank percentile, the parsing of vLLM's Prometheus metrics and
the per-level engine view. No GPU or server is needed.

Run from code/:  python -m unittest tests.test_serving_metrics
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "demo")]

import serving_metrics as sm  # noqa: E402

METRICS = b"""# HELP vllm:num_preemptions_total Cumulative number of preemptions.
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{engine="0",model_name="m"} 2.0
vllm:num_preemptions_total{engine="1",model_name="m"} 1.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="m"} 7.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="m"} 1.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="0.1",model_name="m"} 3.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="+Inf",model_name="m"} 8.0
vllm:time_to_first_token_seconds_count{engine="0",model_name="m"} 8.0
vllm:time_to_first_token_seconds_sum{engine="0",model_name="m"} 1.6
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.25
python_gc_objects_collected_total{generation="0"} 100.0
"""


class Percentile(unittest.TestCase):
    def test_nearest_rank(self):
        values = [5, 1, 4, 2, 3]
        self.assertEqual(sm.percentile(values, 0), 1)
        self.assertEqual(sm.percentile(values, 50), 3)
        self.assertEqual(sm.percentile(values, 95), 5)
        self.assertEqual(sm.percentile(values, 100), 5)

    def test_p95_of_twenty_is_the_nineteenth_value(self):
        self.assertEqual(sm.percentile(list(range(1, 21)), 95), 19)

    def test_empty_list_gives_none(self):
        self.assertIsNone(sm.percentile([], 50))


class Scrape(unittest.TestCase):
    def setUp(self):
        response = mock.Mock()
        response.read.return_value = METRICS
        patcher = mock.patch("urllib.request.urlopen", return_value=response)
        self.urlopen = patcher.start()
        self.addCleanup(patcher.stop)

    def test_label_sets_are_summed(self):
        self.assertEqual(sm.scrape("http://vllm")["vllm:num_preemptions_total"], 3.0)

    def test_finish_reasons_and_buckets_stay_separate(self):
        m = sm.scrape("http://vllm")
        self.assertEqual(m["vllm:request_success_total[stop]"], 7.0)
        self.assertEqual(m["vllm:request_success_total[length]"], 1.0)
        self.assertEqual(m["vllm:time_to_first_token_seconds_bucket[le=0.1]"], 3.0)
        self.assertEqual(m["vllm:time_to_first_token_seconds_bucket[le=+Inf]"], 8.0)

    def test_gauges_counts_and_sums_are_read_and_other_metrics_ignored(self):
        m = sm.scrape("http://vllm")
        self.assertEqual(m["vllm:kv_cache_usage_perc"], 0.25)
        self.assertEqual(m["vllm:time_to_first_token_seconds_count"], 8.0)
        self.assertEqual(m["vllm:time_to_first_token_seconds_sum"], 1.6)
        self.assertFalse(any(k.startswith("python_") for k in m))
        self.assertEqual(self.urlopen.call_args.args[0], "http://vllm/metrics")


class EngineView(unittest.TestCase):
    def test_differences_over_one_level(self):
        before = {"vllm:num_preemptions_total": 1.0,
                  "vllm:request_success_total[stop]": 5.0, "vllm:request_success_total[abort]": 2.0,
                  "vllm:time_to_first_token_seconds_count": 4.0, "vllm:time_to_first_token_seconds_sum": 0.4,
                  "vllm:generation_tokens_total": 1000.0}
        after = {"vllm:num_preemptions_total": 1.0,
                 "vllm:request_success_total[stop]": 9.0, "vllm:request_success_total[abort]": 2.0,
                 "vllm:request_success_total[length]": 1.0,
                 "vllm:time_to_first_token_seconds_count": 9.0, "vllm:time_to_first_token_seconds_sum": 1.4,
                 "vllm:generation_tokens_total": 3000.0}
        view = sm.engine_view(before, after)
        self.assertEqual(view["preemptions"], 0)
        self.assertEqual(view["finished"], {"length": 1, "stop": 4})   # reasons with no change are left out
        self.assertEqual(view["mean_ttft_s"], 0.2)                     # (1.4 - 0.4) s over (9 - 4) requests
        self.assertIsNone(view["mean_queue_s"])                        # no requests in that histogram
        self.assertEqual(view["generation_tokens"], 2000)


if __name__ == "__main__":
    unittest.main()
