"""Unit tests for the daily usage totals of demo/serve.py (Usage and usage_report): only the public page counts, each
person counts once a day, a new day starts afresh with a new key, the file holds totals and never an address, and the
totals survive a restart. No model, vLLM or web framework is needed.

Run from code/:  python -m unittest tests.test_demo_usage
"""
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "demo")]

import serve  # noqa: E402

PAGE = "https://poaboagye.github.io"
NOON = time.mktime((2026, 12, 11, 12, 0, 0, 0, 0, -1))   # local noon, far from a day boundary
DAY = 86_400


def request(origin=None):
    return types.SimpleNamespace(headers={} if origin is None else {"origin": origin})


class UsageTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "state" / "usage.json"
        self.now = NOON
        self.usage = serve.Usage(self.path, [PAGE], clock=lambda: self.now)

    def day(self, offset=0):
        return time.strftime("%Y-%m-%d", time.localtime(NOON + offset * DAY))

    def totals(self):
        return json.loads(self.path.read_text())

    def test_only_the_public_page_counts(self):
        self.assertTrue(self.usage.counts(request(PAGE)))
        self.assertFalse(self.usage.counts(request()))                         # tests, load runs, curl
        self.assertFalse(self.usage.counts(request("http://127.0.0.1:8188")))  # this server's own page
        self.assertFalse(serve.Usage(self.path, [], clock=lambda: self.now).counts(request(PAGE)))

    def test_each_person_counts_once_a_day(self):
        for _ in range(3):   # the page checks /api/health every 30 s while it is open
            self.usage.once_today("203.0.113.5", "visitors")
        self.usage.once_today("203.0.113.6", "visitors")
        self.usage.once_today("203.0.113.5", "askers")
        row = self.totals()[self.day()]
        self.assertEqual((row["visitors"], row["askers"]), (2, 1))

    def test_a_new_day_starts_afresh_with_a_new_key(self):
        self.usage.once_today("203.0.113.5", "visitors")
        key = self.usage.key
        self.now += DAY
        self.usage.once_today("203.0.113.5", "visitors")
        self.assertNotEqual(self.usage.key, key)
        totals = self.totals()
        self.assertEqual((totals[self.day()]["visitors"], totals[self.day(1)]["visitors"]), (1, 1))

    def test_outcomes_add_up(self):
        self.usage.add("questions", "answered")
        self.usage.add("questions", "turned_away")
        self.usage.add("questions")   # a visitor who left before the answer finished
        row = self.totals()[self.day()]
        self.assertEqual((row["questions"], row["answered"], row["turned_away"], row["loop_stopped"]), (3, 1, 1, 0))

    def test_the_file_holds_totals_and_never_an_address(self):
        self.usage.once_today("203.0.113.5", "visitors")
        self.usage.once_today("203.0.113.5", "askers")
        self.usage.add("questions", "answered")
        text = self.path.read_text()
        self.assertNotIn("203.0.113", text)
        totals = json.loads(text)
        self.assertEqual(set(totals), {self.day()})
        self.assertEqual(set(totals[self.day()]), set(serve.Usage.FIELDS))
        self.assertTrue(all(isinstance(v, int) for v in totals[self.day()].values()))

    def test_totals_survive_a_restart(self):
        self.usage.add("questions", "answered")
        restarted = serve.Usage(self.path, [PAGE], clock=lambda: self.now)
        restarted.add("questions", "answered")
        self.assertEqual(self.totals()[self.day()]["answered"], 2)

    def test_report_has_one_row_per_day(self):
        self.usage.add("questions", "answered")
        self.now += DAY
        self.usage.once_today("203.0.113.5", "visitors")
        lines = serve.usage_report(self.path).splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].split()[:3] == ["day", "visitors", "askers"])
        self.assertTrue(lines[1].startswith(self.day()) and lines[2].startswith(self.day(1)))


if __name__ == "__main__":
    unittest.main()
