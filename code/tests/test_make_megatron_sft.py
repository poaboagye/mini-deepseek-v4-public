"""Unit tests for scripts/make_megatron_sft.py (no tokenizer needed).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_megatron_sft as m  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MEGATRON = Path(os.environ.get("MEGATRON_PATH", REPO / "code" / "third_party" / "Megatron-LM"))


class TestPack(unittest.TestCase):
    def test_every_index_once_and_within_the_limit(self):
        lengths = [300, 200, 3000, 900, 100, 4096, 50]
        packs = m.pack(lengths, limit=4096)
        self.assertEqual(sorted(i for p in packs for i in p), list(range(len(lengths))))
        self.assertTrue(all(sum(lengths[i] for i in p) <= 4096 for p in packs))

    def test_greedy_order_is_kept(self):
        self.assertEqual(m.pack([2000, 2000, 2000], limit=4096), [[0, 1], [2]])

    def test_an_example_longer_than_a_line_is_refused(self):
        with self.assertRaises(ValueError):
            m.pack([10, 5000], limit=4096)


class TestConversation(unittest.TestCase):
    def test_template_turns(self):
        conv = m.conversation({"question": "What is 2 + 3?", "response": "<think>\n2 + 3 = 5\n</think>\n<answer>5</answer>"})
        self.assertEqual([t["role"] for t in conv], ["system", "user", "assistant"])
        self.assertEqual(conv[0]["content"], "")  # the split marker for Megatron's packing, rendered as nothing
        self.assertEqual(conv[1]["content"], "What is 2 + 3?\n")
        self.assertTrue(conv[2]["content"].endswith("</answer><|end_of_text|>"))

    @unittest.skipUnless((MEGATRON / "megatron/core/tokenizers/text/libraries/sft_tokenizer.py").exists(),
                         "Megatron checkout not found")
    def test_template_is_megatrons_identity_template(self):
        source = (MEGATRON / "megatron/core/tokenizers/text/libraries/sft_tokenizer.py").read_text(encoding="utf-8")
        self.assertIn(f'identity_template = """{m.IDENTITY_TEMPLATE}"""', source)


if __name__ == "__main__":
    unittest.main()
