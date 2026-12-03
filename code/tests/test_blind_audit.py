"""Tests for scripts/blind_audit.py and rl.stats.wilson_interval (no GPU, system python3 is enough).

Run:  python3 -m unittest discover -s tests -v
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

import blind_audit as B  # noqa: E402
from rl.stats import wilson_interval  # noqa: E402


class TestWilson(unittest.TestCase):
    def test_published_values(self):
        lo, hi = wilson_interval(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775, places=4)
        lo, hi = wilson_interval(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=4)
        self.assertAlmostEqual(hi, 0.7634, places=4)
        self.assertEqual(wilson_interval(10, 10)[1], 1.0)

    def test_rejects_bad_counts(self):
        for k, n in ((1, 0), (-1, 5), (6, 5)):
            with self.assertRaises(ValueError):
                wilson_interval(k, n)


def fake_answers(step: int, classes: list[str]) -> tuple[list[dict], list[str]]:
    answers = [{"problem": i, "sample": 0, "question": f"What is {i} + 1?", "gold": str(i + 1),
                "response": f"{i} + 1 = {i + 1}", "correct": c == "correct"} for i, c in enumerate(classes)]
    return answers, classes


class TestDrawSample(unittest.TestCase):
    def setUp(self):
        a0, c0 = fake_answers(0, ["correct"] * 3 + ["wrong number"] * 20)
        a3, c3 = fake_answers(300, ["correct"] * 12 + ["wrong number"] * 20)
        self.answers, self.classes = {0: a0, 300: a3}, {0: c0, 300: c3}
        self.strata = {(0, "correct"): None, (0, "wrong number"): 4, (300, "correct"): 5, (300, "wrong number"): 4}

    def test_sizes_blinding_and_determinism(self):
        items, key, sizes = B.draw_sample(self.answers, self.classes, self.strata, seed=0)
        self.assertEqual(len(items), 3 + 4 + 5 + 4)
        self.assertEqual(sizes, {"0|correct": 3, "0|wrong number": 20, "300|correct": 12, "300|wrong number": 20})
        for it in items:   # the labeller sees no checkpoint, class or grader verdict
            self.assertEqual(set(it), {"id", "question", "gold", "response"})
        self.assertEqual([it["id"] for it in items], list(range(1, len(items) + 1)))
        self.assertEqual([k["id"] for k in key], [it["id"] for it in items])
        counts = {}
        for k in key:
            counts[(k["step"], k["class"])] = counts.get((k["step"], k["class"]), 0) + 1
        self.assertEqual(counts, {(0, "correct"): 3, (0, "wrong number"): 4, (300, "correct"): 5,
                                  (300, "wrong number"): 4})
        again = B.draw_sample(self.answers, self.classes, self.strata, seed=0)
        self.assertEqual((items, key), again[:2])
        self.assertNotEqual(key, B.draw_sample(self.answers, self.classes, self.strata, seed=1)[1])


class TestSummarise(unittest.TestCase):
    def test_hand_computed_weights(self):
        key = [{"id": 1, "step": 0, "class": "correct"}, {"id": 2, "step": 0, "class": "correct"},
               {"id": 3, "step": 0, "class": "wrong number"}, {"id": 4, "step": 0, "class": "wrong number"}]
        labels = {1: {"final": "right", "working": "valid"}, 2: {"final": "right", "working": "invalid"},
                  3: {"final": "wrong", "working": "valid"}, 4: {"final": "unclear", "working": "none"}}
        result = B.summarise(key, labels, {"0|correct": 10, "0|wrong number": 90}, resamples=200)
        c = result["per_stratum"]["0|correct"]
        self.assertEqual((c["right"]["count"], c["sound"]["count"], c["working_invalid"]["count"]), (2, 1, 1))
        self.assertAlmostEqual(result["population"]["0|right"]["estimate"], (10 * 1.0 + 90 * 0.0) / 100)
        self.assertAlmostEqual(result["population"]["0|sound"]["estimate"], (10 * 0.5 + 90 * 0.0) / 100)
        lo, hi = result["population"]["0|sound"]["boot_lo"], result["population"]["0|sound"]["boot_hi"]
        self.assertTrue(0.0 <= lo <= 0.05 <= hi <= 0.1)


class TestLabelAndScore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_root, B.ROOT = B.ROOT, self.root
        d = B.audit_dir("t")
        d.mkdir(parents=True)
        items = [{"id": i, "question": f"What is {i} + 1?", "gold": str(i + 1), "response": f"{i + 1}"} for i in (1, 2, 3)]
        key = [{"id": i, "step": 0 if i < 3 else 300, "class": "correct", "grader_correct": True, "problem": i,
                "sample": 0} for i in (1, 2, 3)]
        (d / "sample.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
        (d / "key.jsonl").write_text("".join(json.dumps(r) + "\n" for r in key))
        (d / "design.json").write_text(json.dumps({"class_sizes": {"0|correct": 2, "300|correct": 1}}))
        self.dir = d
        git = lambda *a: subprocess.run(["git", "-C", str(self.root), "-c", "user.email=t@t", "-c", "user.name=t", *a],
                                        check=True, capture_output=True)
        git("init", "-q")
        git("add", ".")
        git("commit", "-qm", "sample")
        self.git = git

    def tearDown(self):
        B.ROOT = self.old_root
        self.tmp.cleanup()

    def run_label(self, inputs: list[str]) -> list[str]:
        feed, shown = iter(inputs), []
        B.cmd_label("t", read=lambda _prompt: next(feed), show=shown.append)
        return shown

    def test_label_resumes_and_score_refuses_until_committed(self):
        shown = self.run_label(["r", "v", "", "x", "w", "i", "slip", "q"])   # 'x' is rejected and asked again
        self.assertTrue(all("grader" not in s and "step" not in s for s in shown))
        labels = B.read_jsonl(self.dir / "labels.jsonl")
        self.assertEqual([(l["id"], l["final"], l["working"], l["note"]) for l in labels],
                         [(1, "right", "valid", ""), (2, "wrong", "invalid", "slip")])
        self.assertEqual(B.cmd_score("t"), 1)                       # item 3 not labelled
        self.run_label(["r", "n", ""])                              # the next session labels only item 3
        self.assertEqual([l["id"] for l in B.read_jsonl(self.dir / "labels.jsonl")], [1, 2, 3])
        self.assertEqual(B.cmd_score("t"), 1)                       # labels not committed yet
        self.git("add", ".")
        self.git("commit", "-qm", "labels")
        self.assertEqual(B.cmd_score("t"), 0)
        score = json.loads((self.dir / "score.json").read_text())
        self.assertEqual(score["per_stratum"]["0|correct"]["right"]["count"], 1)
        self.assertEqual(score["per_stratum"]["300|correct"]["sound"]["count"], 1)   # right, no working shown

    def test_sample_refuses_to_overwrite(self):
        self.assertEqual(B.cmd_sample("t"), 1)


if __name__ == "__main__":
    unittest.main()
