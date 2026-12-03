"""Unit tests for scripts/eval_heldout.py (needs PyTorch; CPU only).

Run:  CUDA_VISIBLE_DEVICES="" ../.venv/bin/python -m unittest discover -s tests -v
"""
import importlib.util
import math
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_heldout.py"


def load_script():
    spec = importlib.util.spec_from_file_location("eval_heldout", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestEvalHeldout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_script()

    def test_parse_model(self):
        spec = self.m.parse_model("teacher=768x8moe:out/full_sft_768_moe.pth")
        self.assertEqual((spec["hidden"], spec["layers"], spec["moe"], spec["resume"]), (768, 8, True, False))
        spec = self.m.parse_model("s=512x8:resume:checkpoints/distill_512_resume.pth")
        self.assertEqual((spec["hidden"], spec["moe"], spec["resume"], spec["path"]),
                         (512, False, True, "checkpoints/distill_512_resume.pth"))

    def test_token_ce_scores_only_labelled_next_tokens(self):
        logits = torch.zeros(1, 3, 4)
        logits[0, 0, 2] = math.log(3.0)                      # p(token 2 | position 0) = 3/6 = 0.5
        labels = torch.tensor([[-100, 2, -100]])              # position 0 predicts label at 1; position 1 is masked
        ce, mask = self.m.token_ce(logits, labels)
        self.assertEqual(mask.tolist(), [[True, False]])
        self.assertAlmostEqual(float(ce[0, 0]), -math.log(0.5), places=6)
        self.assertEqual(float(ce[0, 1]), 0.0)

    def test_token_kl(self):
        torch.manual_seed(0)
        a = torch.randn(2, 5, 7)
        mask = torch.ones(2, 4, dtype=torch.bool)
        self.assertLess(float(self.m.token_kl(a, a, mask).abs().max()), 1e-6)   # KL(p || p) = 0
        t = torch.log(torch.tensor([0.5, 0.5])).expand(1, 2, 2)
        s = torch.log(torch.tensor([0.9, 0.1])).expand(1, 2, 2)
        expected = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
        self.assertAlmostEqual(float(self.m.token_kl(t, s, torch.ones(1, 1, dtype=torch.bool))[0, 0]), expected,
                               places=5)
        self.assertEqual(float(self.m.token_kl(t, s, torch.zeros(1, 1, dtype=torch.bool))[0, 0]), 0.0)

    def test_token_kl_temperature_is_minimind_scale(self):
        if not (Path(__file__).resolve().parents[1] / "third_party/minimind/trainer/train_distillation.py").exists():
            self.skipTest("needs the MiniMind clone in code/third_party, which is not in the public repo")
        # By hand at T = 2: teacher logits log[0.5, 0.5] / 2 stay uniform; student log[0.9, 0.1] / 2 gives
        # probabilities proportional to [3, 1] (sqrt 0.9 : sqrt 0.1), i.e. [0.75, 0.25]. KL x T^2 = 4 * that KL.
        t = torch.log(torch.tensor([0.5, 0.5])).expand(1, 2, 2)
        s = torch.log(torch.tensor([0.9, 0.1])).expand(1, 2, 2)
        one = torch.ones(1, 1, dtype=torch.bool)
        expected = 4 * (0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25))
        self.assertAlmostEqual(float(self.m.token_kl(t, s, one, 2.0)[0, 0]), expected, places=5)
        # Default is unchanged (T = 1), and agrees with MiniMind's distillation_loss on random logits at T = 1.5.
        torch.manual_seed(1)
        a, b = torch.randn(2, 6, 11) * 3, torch.randn(2, 6, 11) * 3
        mask = torch.ones(2, 5, dtype=torch.bool)
        self.assertEqual(float(self.m.token_kl(a, b, mask).sum()), float(self.m.token_kl(a, b, mask, 1.0).sum()))
        src = (Path(__file__).resolve().parents[1] / "third_party/minimind/trainer/train_distillation.py").read_text()
        ns = {"torch": torch, "F": torch.nn.functional}
        exec(src[src.index("def distillation_loss"):src.index("def train_epoch")], ns)
        theirs = float(ns["distillation_loss"](b[:, :-1].reshape(-1, 11), a[:, :-1].reshape(-1, 11), temperature=1.5))
        ours = float(self.m.token_kl(a, b, mask, 1.5).sum() / mask.sum())
        self.assertAlmostEqual(ours, theirs, places=5)

    def test_fixed_form_sft_is_repeatable_and_labels_assistant_tokens(self):
        if not (self.m.MINIMIND / "model").exists():
            self.skipTest("needs the MiniMind clone in code/third_party, which is not in the public repo")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(self.m.MINIMIND / "model"))
        path = str(self.m.MINIMIND / "dataset" / "slices" / "sft_20k.jsonl")
        a = self.m.FixedFormSFT(path, tok, max_length=128)
        b = self.m.FixedFormSFT(path, tok, max_length=128)
        for i in range(5):
            xa, ya = a[i]
            xb, yb = b[i]
            self.assertTrue(torch.equal(xa, xb) and torch.equal(ya, yb))
            self.assertGreater(int((ya != -100).sum()), 0)                       # some assistant tokens scored
            self.assertTrue(torch.equal(ya[ya != -100], xa[ya != -100]))          # labels are the input tokens
            self.assertNotIn("<think>\n\n</think>", tok.decode(xa))               # empty think tags dropped


if __name__ == "__main__":
    unittest.main()
