"""Unit tests for scripts/prepare_control_data.py (the control run's data, ported from PocketRL's paper_data.py).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import prepare_control_data as pcd  # noqa: E402
from rl.agent_core import load_tier  # noqa: E402

TINY_TESTS = (("math500", "MATH-500", 2), ("olympiadbench", "OlympiadBench", 1))


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestPrepareControlData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "sources"
        self.out = Path(self.tmp.name) / "control"
        train = [
            {"problem": "Keep: level 3.", "answer": "1", "level": "Level 3", "unique_id": "test/algebra/1.json"},
            {"problem": "Keep: level 5.", "answer": "\\frac{1}{2}", "level": "Level 5", "unique_id": "train/x/2.json"},
            {"problem": "Drop: level 2.", "answer": "2", "level": "Level 2", "unique_id": "train/x/3.json"},
            {"problem": "Drop: held out.", "answer": "3", "level": "Level 4", "unique_id": "test/geometry/99.json"},
            {"problem": "Same as MATH-500.", "answer": "4", "level": "Level 4", "unique_id": "train/x/5.json"},
        ]
        _write(self.root / "math_train.json", train)
        _write(self.root / "math_holdout_ids.json", ["99"])
        _write(self.root / "panels" / "math500.json",
               [{"problem": "Same as MATH-500.", "answer": "4"}, {"problem": "Other.", "answer": "5"}])
        # Thinker-style rows: the prompt as a chat list, the answer under final_answer (a list here).
        _write(self.root / "panels" / "olympiadbench.json",
               [{"prompt": [{"value": "Olympiad problem."}], "final_answer": ["7", "8"]}])

    def tearDown(self):
        self.tmp.cleanup()

    def test_filter_and_format(self):
        manifest = pcd.prepare(self.root, self.out, train_count=2, test_sets=TINY_TESTS)
        train = load_tier(self.out / "medium.jsonl")
        self.assertEqual([it.question for it in train], ["Keep: level 3.", "Keep: level 5."])
        self.assertEqual(train[1].answer, "\\frac{1}{2}")  # verbatim
        self.assertTrue(all(it.tier == "medium" and it.numeric is False for it in train))
        olympiad = load_tier(self.out / "olympiadbench.jsonl")
        self.assertEqual((olympiad[0].question, olympiad[0].answer), ("Olympiad problem.", ["7", "8"]))
        self.assertEqual(olympiad[0].source, "OlympiadBench")
        self.assertEqual(manifest["counts"], {"medium.jsonl": 2, "math500.jsonl": 2, "olympiadbench.jsonl": 1})
        self.assertEqual(manifest["list_answers"], {"olympiadbench.jsonl": 1})
        self.assertEqual(json.loads((self.out / "manifest.json").read_text())["pocketrl_commit"], pcd.POCKETRL_COMMIT)

    def test_wrong_training_count_is_refused(self):
        with self.assertRaisesRegex(ValueError, "expected 8,552 training problems"):
            pcd.prepare(self.root, self.out, test_sets=TINY_TESTS)
        self.assertFalse(self.out.exists())  # nothing written

    def test_wrong_test_size_is_refused(self):
        with self.assertRaisesRegex(ValueError, "MATH-500 needs 3 rows"):
            pcd.prepare(self.root, self.out, train_count=2, test_sets=(("math500", "MATH-500", 3),))

    def test_existing_output_is_refused(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            pcd.prepare(self.root, self.out, train_count=2, test_sets=TINY_TESTS)

    def test_digest_check(self):
        sources = {"math_train.json": ("unused-url", pcd.sha256((self.root / "math_train.json").read_bytes()))}
        pcd.check_sources(self.root, sources)
        with self.assertRaisesRegex(ValueError, "differs from the pinned"):
            pcd.check_sources(self.root, {"math_train.json": ("unused-url", "0" * 64)})
        with self.assertRaises(FileNotFoundError):
            pcd.check_sources(self.root, {"absent.json": ("unused-url", "0" * 64)})

    def test_pinned_sources_match_pocketrl(self):
        """The seven data sources are PocketRL's own (paper_data.py at the pinned commit), plus its held-out ids."""
        self.assertEqual(len(pcd.SOURCES), 8)
        for name, (url, digest) in pcd.SOURCES.items():
            self.assertTrue(url.startswith("https://raw.githubusercontent.com/"), name)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertIn(pcd.POCKETRL_COMMIT, pcd.SOURCES["math_holdout_ids.json"][0])
        self.assertEqual([size for _, _, size in pcd.TEST_SETS], [500, 30, 30, 40, 272, 675])


if __name__ == "__main__":
    unittest.main()
