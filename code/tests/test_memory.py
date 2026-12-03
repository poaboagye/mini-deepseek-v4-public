"""Tests for rl/memory.py, gradient checkpointing without editing MiniMind (item 13; lab notebook 2026-11-24).

The claim is that checkpointing leaves the maths unchanged. With and without it, the same batch must give the same
loss, the same gradients and the same updated weights, bit for bit. This must hold for the dense model and the MoE,
on padded batches (MiniMind's manual attention path, as in RL) and unpadded ones (the fused path). Forwards without
gradients (rollouts, scoring, evaluation) must not change at all.
Tiny random MiniMind models on the CPU, with MiniMind's tokenizer. Needs PyTorch, transformers and the MiniMind clone.
Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import copy
import sys
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
MINIMIND = CODE / "third_party" / "minimind"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(MINIMIND))

import torch  # noqa: E402

import rl.memory as memory  # noqa: E402
from rl.gspo import gspo_loss  # noqa: E402
from rl.minimind_gspo import token_logps  # noqa: E402
from rl.rollout import ON_POLICY, generate  # noqa: E402

try:
    from transformers import AutoTokenizer
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    TOKENIZER = AutoTokenizer.from_pretrained(str(MINIMIND / "model"))
except (ImportError, OSError):  # pragma: no cover
    TOKENIZER = None

PADDED = ["What is 12 + 7?", "What is 5 times 6 minus 3?"]      # different lengths: left padding
UNPADDED = ["What is 12 + 7?", "What is 12 + 7?"]               # same length: no padding, fused attention


def tiny_model(seed=0, use_moe=False, k=1):
    torch.manual_seed(seed)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, use_moe=use_moe, num_experts=4, num_experts_per_tok=k)
    return MiniMindForCausalLM(cfg).eval()


def batch(prompts, g=2, gen=6, seed=1):
    """A training mini-batch shaped like the trainer's: prompts repeated g times, then gen answer tokens each."""
    texts = [TOKENIZER.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True, open_thinking=False) for p in prompts]
    enc = TOKENIZER(texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False,
                    return_token_type_ids=False)
    prompt = enc["input_ids"].repeat_interleave(g, 0)
    pmask = enc["attention_mask"].repeat_interleave(g, 0)
    gen_ids = torch.randint(10, 6000, (prompt.size(0), gen), generator=torch.Generator().manual_seed(seed))
    outputs = torch.cat([prompt, gen_ids], 1)
    full_mask = torch.cat([pmask, torch.ones_like(gen_ids)], 1)
    logp_pos = (prompt.size(1) - 1 + torch.arange(gen)).unsqueeze(0).expand(prompt.size(0), -1)
    mask = torch.ones(prompt.size(0), gen)
    adv = torch.tensor([1.0, -1.0] * (prompt.size(0) // 2))
    return outputs, full_mask, logp_pos, mask, adv


def train_once(model, ref, data, steps=2):
    """The trainer's update on one mini-batch, `steps` times: old and reference log-probs without gradients, then the
    training forward, GSPO loss, backward, clip and AdamW step. Returns (losses, gradients after the last backward)."""
    outputs, full_mask, logp_pos, mask, adv = data
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses, grads = [], {}
    for _ in range(steps):
        with torch.no_grad():
            old = token_logps(model, outputs, full_mask, logp_pos)
            ref_lp = token_logps(ref, outputs, full_mask, logp_pos)
        new = token_logps(model, outputs, full_mask, logp_pos)
        loss, _ = gspo_loss(new, old, adv, mask, eps_low=3e-4, eps_high=4e-4, ref_logp=ref_lp, beta=0.01)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads = {n: (None if p.grad is None else p.grad.clone()) for n, p in model.named_parameters()}
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.detach().clone())
    return losses, grads


@unittest.skipIf(TOKENIZER is None, "needs transformers and the MiniMind clone")
class CheckpointingKeepsTheMaths(unittest.TestCase):
    def compare(self, use_moe, prompts, k=1):
        base = tiny_model(use_moe=use_moe, k=k)
        plain, wrapped, ref = base, copy.deepcopy(base), copy.deepcopy(base).requires_grad_(False)
        self.assertEqual(memory.enable_block_checkpointing(wrapped), 2)
        data = batch(prompts)
        with mock.patch("rl.memory.checkpoint", wraps=memory.checkpoint) as spy:
            losses_w, grads_w = train_once(wrapped, ref, data)
        self.assertGreater(spy.call_count, 0, "checkpointing was not used in the training forward")
        losses_p, grads_p = train_once(plain, ref, data)
        for a, b in zip(losses_p, losses_w):
            self.assertTrue(torch.equal(a, b), f"loss differs: {a} vs {b}")
        self.assertEqual(grads_p.keys(), grads_w.keys())
        for name in grads_p:
            gp, gw = grads_p[name], grads_w[name]
            self.assertEqual(gp is None, gw is None, name)
            if gp is not None:
                self.assertTrue(torch.equal(gp, gw), f"gradient of {name} differs")
        for (n, p), (_, w) in zip(plain.named_parameters(), wrapped.named_parameters()):
            self.assertTrue(torch.equal(p, w), f"weight {n} differs after the updates")
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grads_p.values()), "no gradient at all")

    def test_dense_padded(self):          # manual attention path, as in every RL mini-batch with padding
        self.compare(False, PADDED)

    def test_dense_unpadded(self):        # fused attention path
        self.compare(False, UNPADDED)

    def test_moe_top1_padded(self):       # MiniMind's default MoE: 4 experts, top-1, straight-through weight
        self.compare(True, PADDED, k=1)

    def test_moe_top2_unpadded(self):
        self.compare(True, UNPADDED, k=2)


@unittest.skipIf(TOKENIZER is None, "needs transformers and the MiniMind clone")
class ForwardsWithoutGradients(unittest.TestCase):
    def test_no_grad_forward_identical_and_not_checkpointed(self):
        plain = tiny_model(use_moe=True)
        wrapped = copy.deepcopy(plain)
        memory.enable_block_checkpointing(wrapped)
        outputs, full_mask, _, _, _ = batch(PADDED)
        with torch.no_grad(), mock.patch("rl.memory.checkpoint") as spy:
            a = plain(outputs, attention_mask=full_mask).logits
            b = wrapped(outputs, attention_mask=full_mask).logits
        spy.assert_not_called()
        self.assertTrue(torch.equal(a, b))

    def test_generation_identical(self):
        plain = tiny_model(use_moe=True)
        wrapped = copy.deepcopy(plain)
        memory.enable_block_checkpointing(wrapped)
        enc = TOKENIZER([TOKENIZER.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                       add_generation_prompt=True, open_thinking=False)
                         for p in PADDED], return_tensors="pt", padding=True, padding_side="left",
                        add_special_tokens=False, return_token_type_ids=False)
        runs = []
        for model in (plain, wrapped):
            torch.manual_seed(7)
            ro = generate(model, TOKENIZER, enc["input_ids"], enc["attention_mask"], 3, 8, ON_POLICY,
                          capture_experts=True)
            runs.append((ro.output_ids, ro.logq, ro.expert_ids, torch.get_rng_state()))
        for x, y in zip(*runs):
            self.assertTrue(torch.equal(x, y))


@unittest.skipIf(TOKENIZER is None, "needs transformers and the MiniMind clone")
class Bookkeeping(unittest.TestCase):
    def test_state_dict_unchanged(self):
        plain = tiny_model()
        wrapped = copy.deepcopy(plain)
        memory.enable_block_checkpointing(wrapped)
        a, b = plain.state_dict(), wrapped.state_dict()
        self.assertEqual(list(a), list(b))
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_enabling_twice_wraps_once(self):
        model = tiny_model()
        memory.enable_block_checkpointing(model)
        memory.enable_block_checkpointing(model)
        outputs, full_mask, _, _, _ = batch(PADDED)
        with mock.patch("rl.memory.checkpoint", wraps=memory.checkpoint) as spy:
            model(outputs, attention_mask=full_mask).logits.sum().backward()
        self.assertEqual(spy.call_count, 2)  # one per block, not two

    def test_random_state_unchanged(self):
        """The recomputation must not draw random numbers: the rollouts after an update depend on the random state."""
        states = []
        for checkpointed in (False, True):
            model = tiny_model()
            if checkpointed:
                memory.enable_block_checkpointing(model)
            outputs, full_mask, _, _, _ = batch(PADDED)
            torch.manual_seed(3)
            model(outputs, attention_mask=full_mask).logits.sum().backward()
            states.append(torch.get_rng_state())
        self.assertTrue(torch.equal(*states))

    def test_rejects_other_models(self):
        with self.assertRaises(ValueError):
            memory.enable_block_checkpointing(torch.nn.Linear(2, 2))


@unittest.skipIf(TOKENIZER is None, "needs transformers and the MiniMind clone")
class CopiesAndCounts(unittest.TestCase):
    def test_deep_copy_computes_with_its_own_weights(self):
        """The review of item 13 found that a copy made after enabling computed with the original's weights."""
        model = tiny_model(use_moe=True)
        memory.enable_block_checkpointing(model)
        clone = copy.deepcopy(model)
        reference = copy.deepcopy(tiny_model(use_moe=True))   # same weights, never checkpointed
        with torch.no_grad():
            for p in list(clone.parameters()) + list(reference.parameters()):
                p.mul_(0.5)
        outputs, full_mask, _, _, _ = batch(PADDED)
        out_clone = clone(outputs, attention_mask=full_mask).logits       # gradients on: the checkpointed path
        out_ref = reference(outputs, attention_mask=full_mask).logits
        self.assertTrue(torch.equal(out_clone, out_ref))
        self.assertFalse(torch.equal(out_clone, model(outputs, attention_mask=full_mask).logits))
        out_clone.sum().backward()
        self.assertTrue(any(p.grad is not None for p in clone.parameters()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(memory.checkpointed_blocks(clone), 2)

    def test_counts(self):
        model = tiny_model()
        self.assertEqual(memory.checkpointed_blocks(model), 0)
        self.assertEqual(memory.checkpoint_calls(model), 0)
        self.assertEqual(memory.enable_block_checkpointing(model), 2)
        outputs, full_mask, _, _, _ = batch(PADDED)
        with torch.no_grad():
            model(outputs, attention_mask=full_mask)
        self.assertEqual(memory.checkpoint_calls(model), 0)          # no graph, no checkpoint
        model(outputs, attention_mask=full_mask).logits.sum().backward()
        self.assertEqual(memory.checkpoint_calls(model), 2)          # one per block; the recompute is not counted
        model(outputs, attention_mask=full_mask).logits.sum().backward()
        self.assertEqual(memory.checkpoint_calls(model), 4)


if __name__ == "__main__":
    unittest.main()
