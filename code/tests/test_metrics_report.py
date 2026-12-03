"""scripts/metrics_report.py against the real metrics reference: every row of the reference has a producer.

A row added to the reference, or renamed in it, shows up as NO PRODUCER until it is mapped. The rehearsal's
stale-line fix renamed "Sync time" to "Engine suspend" and left it unmapped, and no test caught it (2026-11-26).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import metrics_report as mr  # noqa: E402


class TestCoverage(unittest.TestCase):
    def test_every_reference_row_has_a_producer(self):
        if not Path(mr.REFERENCE).exists():
            self.skipTest("needs the metrics reference document, which is not in the public repo")
        rows = mr.reference_rows(mr.REFERENCE)
        self.assertGreater(len(rows), 200)  # the parser still finds the reference's tables
        orphans = [(section, name) for section, name in rows if mr.classify(section, name)[0] == "NO PRODUCER"]
        self.assertEqual(orphans, [])

    def test_a_renamed_row_is_caught(self):
        self.assertEqual(mr.classify("Stage 3: GSPO (RL on the Arithmetic Curriculum) / Every-Step Metrics",
                                     "A row nobody mapped")[0], "NO PRODUCER")


if __name__ == "__main__":
    unittest.main()
