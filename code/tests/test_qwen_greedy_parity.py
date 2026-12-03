"""Unit tests for scripts/qwen_greedy_parity.py's comparison and selection (the model side needs a GPU and is run on
the pod, RUNBOOK part C).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import qwen_greedy_parity as qgp  # noqa: E402
from rl.curriculum_data import question_hash  # noqa: E402


class TestCompare(unittest.TestCase):
    def test_normalize_drops_special_tokens_and_spacing(self):
        self.assertEqual(qgp.normalize("To  solve\n this,<|im_end|>\n<|endoftext|>"), "To solve this,")
        self.assertEqual(qgp.normalize(None), "")

    def test_common_prefix(self):
        self.assertEqual(qgp.common_prefix("abcdef", "abcxyz"), 3)
        self.assertEqual(qgp.common_prefix("", "abc"), 0)

    def test_agreement_needs_the_opening_or_the_whole_shorter_answer(self):
        megatron = {"a": "x" * 300, "b": "short answer", "c": "y" * 50 + "z" * 250}
        hugging_face = {"a": "x" * 250 + "w", "b": "short answer<|endoftext|>", "c": "y" * 50 + "w" * 250}
        report = qgp.compare(megatron, hugging_face, chars=200)
        agree = {r["problem_id"]: r["agree"] for r in report["rows"]}
        self.assertEqual(agree, {"a": True, "b": True, "c": False})
        self.assertAlmostEqual(report["share"], 2 / 3)

    def test_selection_follows_the_agents_hash_order(self):
        questions = [f"Problem {i}?" for i in range(6)]
        control = [{"question": q, "answer": "1"} for q in questions]
        results = [{"env": "math500", "problem_id": question_hash(q), "greedy_response": f"answer to {q}"}
                   for q in questions[:4]]
        results.append({"env": "aime24", "problem_id": question_hash(questions[5]), "greedy_response": "other set"})
        picked = qgp.select(control, results, "math500", n=3)
        expected = sorted(questions[:4], key=question_hash)[:3]
        self.assertEqual([q for _, q, _ in picked], expected)
        self.assertEqual(picked[0][2], f"answer to {expected[0]}")


if __name__ == "__main__":
    unittest.main()
