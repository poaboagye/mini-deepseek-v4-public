"""Tests for scripts/memory_probe.py (item 13; lab notebook 2026-11-24, "Plan: item 13").

- The synthetic mini-batch must have the trainer's layout:
  - groups of answers on one prompt;
  - every answer at full length, with no end or padding token inside it;
  - the log-prob positions the trainer uses.
- The probe must run end to end on the CPU with a tiny random model:
  - its phases written in the planned order;
  - the row width and the checkpointed forwards counted correctly.
- An out-of-memory error, from PyTorch or in the driver's wording, must be recorded and end the update sizes, with the
  rollout after the updates still run.
- Any other error must end the probe with status 1, with the phases so far saved.
- A rollout that stops short of the cap must be repeated with the next seed.
Needs PyTorch, transformers and the MiniMind clone (and data/curriculum, from scripts/build_curriculum.py).
Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
MINIMIND = CODE / "third_party" / "minimind"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
sys.path.insert(0, str(MINIMIND))

import torch  # noqa: E402

import memory_probe  # noqa: E402
from memory_probe import synthetic_minibatch  # noqa: E402

REAL_UPDATE = memory_probe.update     # the probe's own update, before any test replaces it

HAVE_INPUTS = (MINIMIND / "model").exists() and (CODE.parent / "data" / "curriculum" / "warmup.jsonl").exists()
TINY = ["--device", "cpu", "--from_weight", "none", "--hidden_size", "64", "--num_hidden_layers", "2",
        "--prompts", "2", "--generations", "2", "--gen_len", "6", "--rows", "4,2"]


class SyntheticMinibatch(unittest.TestCase):
    def setUp(self):
        self.prompts = torch.tensor([[0, 0, 11, 12, 13], [21, 22, 23, 24, 25]])   # left-padded, pad id 0
        self.pmask = (self.prompts != 0).long()

    def test_layout(self):
        outputs, full_mask, logp_pos, mask, adv = synthetic_minibatch(self.prompts, self.pmask, rows=5,
                                                                      generations=2, gen_len=7, vocab=50,
                                                                      special=[0, 1, 2], seed=3)
        self.assertEqual(tuple(outputs.shape), (5, 12))
        # groups of 2 answers per prompt, cycling: prompts 0, 0, 1, 1, 0
        self.assertTrue(torch.equal(outputs[:, :5], self.prompts[torch.tensor([0, 0, 1, 1, 0])]))
        answers = outputs[:, 5:]
        self.assertFalse(bool(torch.isin(answers, torch.tensor([0, 1, 2])).any()))
        self.assertTrue(bool((answers < 50).all()))
        self.assertTrue(torch.equal(full_mask[:, 5:], torch.ones(5, 7, dtype=full_mask.dtype)))
        self.assertTrue(torch.equal(full_mask[:, :5], self.pmask[torch.tensor([0, 0, 1, 1, 0])]))
        self.assertTrue(torch.equal(logp_pos[0], torch.arange(4, 11)))   # position t-1 predicts token t
        self.assertTrue(torch.equal(mask, torch.ones(5, 7)))
        self.assertEqual(adv.tolist(), [1.0, -1.0, 1.0, -1.0, 1.0])

    def test_deterministic_and_seeded(self):
        a = synthetic_minibatch(self.prompts, self.pmask, 4, 2, 6, 50, [0, 1, 2], seed=1)[0]
        b = synthetic_minibatch(self.prompts, self.pmask, 4, 2, 6, 50, [0, 1, 2], seed=1)[0]
        c = synthetic_minibatch(self.prompts, self.pmask, 4, 2, 6, 50, [0, 1, 2], seed=2)[0]
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))


def prompt_width(n: int, seed: int) -> int:
    """The probe's padded prompt width, computed here independently: its questions, MiniMind's chat template."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MINIMIND / "model"))
    texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                     open_thinking=False) for q in memory_probe.questions(n, seed)]
    return max(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)


@unittest.skipUnless(HAVE_INPUTS, "needs the MiniMind clone and data/curriculum")
class EndToEndOnCpu(unittest.TestCase):
    def run_probe(self, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "probe.json"
            cmd = [sys.executable, str(CODE / "scripts" / "memory_probe.py"), *TINY, "--use_moe", "1", *flags,
                   "--out", str(out)]
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            return json.loads(out.read_text())

    def test_tiny_moe_with_every_saving(self):
        result = self.run_probe("--free_grads", "--grad_checkpoint")
        self.assertEqual([p["phase"] for p in result["phases"]],
                         ["warmup_update_2", "warmup_rollout", "rollout", "update_2", "update_4",
                          "rollout_after_updates"])
        self.assertFalse(any(p["oom"] for p in result["phases"]))
        self.assertEqual(result["checkpointed_blocks"], 2)
        self.assertIs(result["model_training"], False)
        self.assertIs(result["capture_experts"], True)
        self.assertEqual(result["prompt_tokens"], prompt_width(2, 0))
        updates = [p for p in result["phases"] if p.get("rows")]
        self.assertTrue(all(p["tokens_per_row"] == result["prompt_tokens"] + 6 for p in updates))
        self.assertTrue(all(p["checkpointed_forwards"] == 2 for p in updates))       # 2 blocks, one forward each
        rollout = next(p for p in result["phases"] if p["phase"] == "rollout")
        self.assertEqual(rollout["checkpointed_forwards"], 0)                        # no graph in generation
        self.assertEqual(rollout["value"]["answers"], 4)
        self.assertIs(rollout["value"]["expert_ids"], True)       # the MoE's expert choices were captured

    def test_without_checkpointing(self):
        result = self.run_probe()
        self.assertEqual(result["checkpointed_blocks"], 0)
        self.assertTrue(all(p["checkpointed_forwards"] == 0 for p in result["phases"]))


@unittest.skipUnless(HAVE_INPUTS, "needs the MiniMind clone and data/curriculum")
class FailuresInProcess(unittest.TestCase):
    """The probe's main() in this process, with one function replaced to fail where a test wants it to."""

    def probe(self, update=None, generate=None, rows="4,2"):
        """Run the probe in this process with `update` or `generate` replaced; every replacement ends with the run."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "probe.json"
            argv = [*TINY[:-1], rows, "--use_moe", "0", "--deterministic", "off", "--out", str(out)]
            with mock.patch.object(memory_probe, "update", update or REAL_UPDATE), \
                 mock.patch.object(memory_probe, "generate", generate or memory_probe.generate):
                status = memory_probe.main(argv)
            return status, json.loads(out.read_text())

    @staticmethod
    def failing_update(error):
        def update(model, ref, optimizer, data, args, ctx):
            if data[0].size(0) == 4:
                REAL_UPDATE(model, ref, optimizer, data, args, ctx)   # leave gradients behind, as a failed backward would
                raise error
            return REAL_UPDATE(model, ref, optimizer, data, args, ctx)
        return update

    def test_out_of_memory_ends_the_sizes(self):
        for error in (torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"),
                      RuntimeError("CUDA error: out of memory"), RuntimeError("CUBLAS_STATUS_ALLOC_FAILED when calling")):
            status, result = self.probe(update=self.failing_update(error), rows="2,4,6")
            self.assertEqual(status, 0, error)
            names = [p["phase"] for p in result["phases"]]
            self.assertEqual(names[-3:], ["update_2", "update_4", "rollout_after_updates"], error)   # no update_6
            self.assertTrue(result["phases"][-2]["oom"], error)
            self.assertEqual(result["phases"][-2]["error"].split(":")[0], type(error).__name__, error)
            self.assertFalse(result.get("failed", False))

    def test_other_errors_stop_the_probe(self):
        status, result = self.probe(update=self.failing_update(ValueError("a bug")))
        self.assertEqual(status, 1)
        self.assertTrue(result["failed"])
        last = result["phases"][-1]
        self.assertEqual(last["phase"], "update_4")
        self.assertFalse(last["oom"])
        self.assertIn("ValueError: a bug", last["error"])
        self.assertIn("update_2", [p["phase"] for p in result["phases"]])   # what ran before was saved

    def test_short_rollout_is_repeated(self):
        calls = []

        def fake_generate(model, tokenizer, ids, mask, g, max_new, sampling, **kw):
            calls.append(max_new)
            n = ids.size(0) * g
            length = max_new if len(calls) != 2 else max_new - 1         # the measured rollout's first try is short
            sampled = torch.zeros(n, max_new, dtype=torch.bool)
            sampled[:, :length] = True
            return SimpleNamespace(sampled=sampled)
        status, result = self.probe(generate=fake_generate)
        self.assertEqual(status, 0)
        rollout = next(p for p in result["phases"] if p["phase"] == "rollout")
        self.assertEqual(rollout["value"]["attempts"], 2)
        self.assertTrue(rollout["value"]["reached_cap"])
        self.assertEqual(calls[:3], [2, 6, 6])                           # warm-up, then two tries at full length


if __name__ == "__main__":
    unittest.main()
