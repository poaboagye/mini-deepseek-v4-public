"""Unit tests for scripts/make_qwen_tokenizer.py (the control run's tokenizer: Qwen's, with a pad distinct from EOS).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import make_qwen_tokenizer as mqt  # noqa: E402

REAL = CODE.parent / "data" / "qwen" / "hf_tokenizer"  # the pinned revision's files, if downloaded (RUNBOOK part C)

CONFIG = {"eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>", "added_tokens_decoder": {
    "151643": {"content": "<|endoftext|>", "special": True},
    "151644": {"content": "<|im_start|>", "special": True},
    "151654": {"content": "<|vision_pad|>", "special": True},
    "151657": {"content": "<tool_call>", "special": False}}}


class TestWithPad(unittest.TestCase):
    def test_pad_set_and_nothing_else_changed(self):
        out = mqt.with_pad(CONFIG, "<|vision_pad|>")
        self.assertEqual(out["pad_token"], "<|vision_pad|>")
        self.assertEqual({k: v for k, v in out.items() if k != "pad_token"},
                         {k: v for k, v in CONFIG.items() if k != "pad_token"})
        self.assertEqual(CONFIG["pad_token"], "<|endoftext|>")  # the input is not modified

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "differ from the end-of-text"):
            mqt.with_pad(CONFIG, "<|endoftext|>")
        with self.assertRaisesRegex(ValueError, "not one of the tokenizer's special tokens"):
            mqt.with_pad(CONFIG, "<tool_call>")  # an added token, but not a special one
        with self.assertRaisesRegex(ValueError, "not one of"):
            mqt.with_pad(CONFIG, "<pad>")


class TestMake(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src, self.out = Path(self.tmp.name) / "src", Path(self.tmp.name) / "out"
        self.src.mkdir()
        for name in ("tokenizer.json", "vocab.json", "merges.txt", "config.json", "generation_config.json"):
            (self.src / name).write_text(f"{name} contents", encoding="utf-8")
        (self.src / "tokenizer_config.json").write_text(json.dumps(CONFIG), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_copy_with_the_record(self):
        record = mqt.make(self.src, self.out)
        self.assertEqual(json.loads((self.out / "tokenizer_config.json").read_text())["pad_token"], "<|vision_pad|>")
        self.assertEqual((self.out / "vocab.json").read_text(), "vocab.json contents")
        self.assertEqual((record["pad_before"], record["pad_after"], record["pad_id"]),
                         ("<|endoftext|>", "<|vision_pad|>", 151654))
        self.assertEqual(record["sha256_source"]["vocab.json"], record["sha256_out"]["vocab.json"])
        self.assertNotEqual(record["sha256_source"]["tokenizer_config.json"],
                            record["sha256_out"]["tokenizer_config.json"])
        self.assertTrue((self.out / "pad_change.json").is_file())

    def test_generation_config_is_never_copied(self):
        """Megatron's chat endpoint reads its do_sample false as greedy decoding (the control pod, 2026-12-01)."""
        record = mqt.make(self.src, self.out)
        self.assertFalse((self.out / "generation_config.json").exists())
        self.assertNotIn("generation_config.json", record["sha256_out"])
        self.assertTrue((self.out / "config.json").is_file())

    def test_missing_file_and_existing_output_are_refused(self):
        (self.src / "merges.txt").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "merges.txt"):
            mqt.make(self.src, self.out)
        (self.src / "merges.txt").write_text("m", encoding="utf-8")
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            mqt.make(self.src, self.out)


@unittest.skipUnless((REAL / "tokenizer.json").is_file(), "the pinned Qwen tokenizer files are not downloaded")
class TestRealTokenizer(unittest.TestCase):
    def test_qwen_copy_loads_with_a_distinct_pad_and_the_same_ids(self):
        from transformers import AutoTokenizer
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tok"
            mqt.make(REAL, out)
            result = mqt.check(out)
            self.assertEqual((result["pad_token_id"], result["eos_token_id"], result["im_start_id"]),
                             (151654, 151643, 151644))
            text = "<|im_start|>user\nWhat is $\\frac{1}{2}+1$?<|im_end|>\n<|im_start|>assistant\n"
            original = AutoTokenizer.from_pretrained(str(REAL))
            self.assertEqual(AutoTokenizer.from_pretrained(str(out))(text).input_ids, original(text).input_ids)


if __name__ == "__main__":
    unittest.main()
