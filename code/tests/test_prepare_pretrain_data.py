"""Tests for scripts/prepare_pretrain_data.py: PII masking, decontamination, the split, and an end-to-end run on a tiny
synthetic dataset whose output is read back with Megatron's own IndexedDataset reader.

Needs pyarrow, tokenizers, torch and the Megatron-LM clone in code/third_party (no GPU).
Run from MyModel/code:  python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
# Imported by name from scripts/: the spawned worker processes re-import the module, so it must be importable.
sys.path.insert(0, str(CODE / "scripts"))

import prepare_pretrain_data as prep  # noqa: E402

HAVE_MEGATRON = (prep.MEGATRON / "megatron" / "core" / "datasets" / "indexed_dataset.py").exists()
QUESTION = "Allan brought two balloons and Jake brought four balloons to the park today with his sister Mary"


class TestPieces(unittest.TestCase):
    def test_mask_pii(self):
        text, n_email, n_ip = prep.mask_pii("Write to jane.doe+x@mail.example.org or ping 192.168.1.20 now.")
        self.assertEqual(text, "Write to email@example.com or ping 0.0.0.0 now.")
        self.assertEqual((n_email, n_ip), (1, 1))
        self.assertEqual(prep.mask_pii("Version 3.14 costs $5.")[1:], (0, 0))

    def test_contamination_needs_ten_consecutive_words(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "gsm8k_test.jsonl").write_text(json.dumps({"question": QUESTION}) + "\n")
            grams = prep.heldout_ngrams(Path(tmp))
        starts = {g[0] for g in grams}
        ten = " ".join(QUESTION.split()[:10])
        nine = " ".join(QUESTION.split()[:9])
        self.assertIsNotNone(prep.contaminated(f"Intro. {ten.upper()}! More text.", grams, starts))
        self.assertIsNone(prep.contaminated(f"Intro. {nine} and something else entirely here.", grams, starts))

    def test_split_is_deterministic_and_about_one_percent(self):
        ids = [f"<urn:uuid:{i:08d}>" for i in range(20000)]
        first = [prep.is_validation(i) for i in ids]
        self.assertEqual(first, [prep.is_validation(i) for i in ids])
        self.assertTrue(0.007 < sum(first) / len(ids) < 0.013, sum(first) / len(ids))


@unittest.skipUnless(HAVE_MEGATRON, "Megatron-LM clone not present in code/third_party")
class TestEndToEnd(unittest.TestCase):
    def _make_inputs(self, tmp: Path):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from tokenizers import Tokenizer, models, pre_tokenizers

        docs = []
        for i in range(300):
            text = f"document {i} says the cat sat on the mat number {i % 7}"
            if i % 50 == 3:
                text += " contact me at someone@example.net"
            if i % 60 == 5:
                text += " " + QUESTION  # contaminated: shares 10+ consecutive words with a held-out question
            docs.append({"id": f"<urn:uuid:{i:06d}>", "text": text})
        (tmp / "in").mkdir()
        pq.write_table(pa.Table.from_pylist(docs), tmp / "in" / "000_00000.parquet", row_group_size=20)

        (tmp / "heldout").mkdir()
        (tmp / "heldout" / "gsm8k_test.jsonl").write_text(json.dumps({"question": QUESTION}) + "\n")

        vocab = {"[UNK]": 0, prep.EOS_TEXT: 1}
        for d in docs:
            for w in d["text"].split():
                vocab.setdefault(w, len(vocab))
        vocab.setdefault("email@example.com", len(vocab))
        tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok.save(str(tmp / "tokenizer.json"))
        return docs, tok

    def test_output_matches_expected_tokens_and_counts(self):
        sys.path.insert(0, str(prep.MEGATRON))
        from megatron.core.datasets.indexed_dataset import IndexedDataset

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            docs, tok = self._make_inputs(tmp)
            manifest = prep.prepare(tmp / "in", tmp / "tokenizer.json", tmp / "heldout", tmp / "out",
                                    max_train_tokens=10**12, workers=2, log=lambda msg: None)
            eos = tok.token_to_id(prep.EOS_TEXT)
            expected = {"train": [], "valid": []}
            dropped = emails = 0
            for d in docs:
                text, n_email, _ = prep.mask_pii(d["text"])
                emails += n_email
                if QUESTION in d["text"]:
                    dropped += 1
                    continue
                split = "valid" if prep.is_validation(d["id"]) else "train"
                expected[split].append(tok.encode(text, add_special_tokens=False).ids + [eos])
            totals = manifest["totals"]
            self.assertEqual(totals["docs"], len(docs))
            self.assertEqual(totals["dropped"], dropped)
            self.assertEqual(totals["emails"], emails)
            for split in ("train", "valid"):
                ds = IndexedDataset(str(tmp / "out" / f"fineweb_edu_llama32_{split}_text_document"))
                got = [ds[i].tolist() for i in range(len(ds))]
                self.assertEqual(got, expected[split], split)
                self.assertEqual(totals[f"{split}_tokens"], sum(len(x) for x in expected[split]))

    def test_stops_at_the_token_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._make_inputs(tmp)
            manifest = prep.prepare(tmp / "in", tmp / "tokenizer.json", tmp / "heldout", tmp / "out",
                                    max_train_tokens=500, workers=2, log=lambda msg: None)
            totals = manifest["totals"]
            self.assertGreaterEqual(totals["train_tokens"], 500)
            self.assertLess(totals["row_groups"], 15)  # 300 documents in row groups of 20


if __name__ == "__main__":
    unittest.main()
