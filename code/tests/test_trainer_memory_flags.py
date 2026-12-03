"""The trainer's memory options keep the maths (item 13; lab notebook 2026-11-24): a short CPU run of
rl/minimind_gspo.py with MiniMind's 64M SFT weights, without and with --free_grads and --grad_checkpoint. Checks:
- every training value is identical;
- the run with checkpointing logs 8 checkpointed forwards per update;
- the header records the options and the allocator setting;
- at least one update happened (otherwise the check would be empty).
The independent review of item 13 found that no test ran the trainer with these options: a checkpointing wired to
the wrong model, or gradients dropped before the optimizer step, passed every test.
Needs PyTorch, transformers, the MiniMind clone with its 64M weights, and data/curriculum. About a minute on the CPU.
Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
MINIMIND = CODE / "third_party" / "minimind"
sys.path.insert(0, str(CODE / "scripts"))

import analyze_item13 as a13  # noqa: E402

WEIGHTS = MINIMIND / "out" / "full_sft_768.pth"
DATA = ROOT / "data" / "curriculum" / "warmup.jsonl"
ARGS = ["--from_weight", "full_sft", "--steps", "8", "--batch_size", "8", "--num_generations", "4",
        "--max_gen_len", "24", "--lr_warmup_updates", "5", "--start_tier", "warmup", "--engine", "ours",
        "--temperature", "1", "--top_k", "0", "--top_p", "1", "--deterministic", "on", "--learning_rate", "1e-6",
        "--seed", "0"]
ALLOC = "expandable_segments:True"


@unittest.skipUnless(WEIGHTS.exists() and DATA.exists(), "needs MiniMind's 64M weights and data/curriculum")
class TrainerMemoryFlags(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = {}
        for name, flags, alloc in (("off", [], None), ("on", ["--free_grads", "--grad_checkpoint"], ALLOC)):
            tag = f"unittest_memory_flags_{name}_{os.getpid()}"
            env = {k: v for k, v in os.environ.items() if k not in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")}
            env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", **({"PYTORCH_CUDA_ALLOC_CONF": alloc} if alloc else {}))
            path = ROOT / "logs" / f"minimind_gspo_{tag}.jsonl"
            try:
                done = subprocess.run([sys.executable, "-u", str(CODE / "rl" / "minimind_gspo.py"), *ARGS, *flags,
                                       "--tag", tag], capture_output=True, text=True, timeout=1200, env=env)
                if done.returncode != 0:
                    raise AssertionError(f"trainer failed ({name}): {done.stderr[-2000:]}")
                cls.logs[name] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            finally:
                path.unlink(missing_ok=True)

    def test_identical_training(self):
        off, on = self.logs["off"], self.logs["on"]
        steps = a13.steps_of(off)
        self.assertEqual(len(steps), 8)
        self.assertGreater(sum(r["updates"] for r in steps), 0,
                           "no group had a learning signal, so this run cannot check the update path")
        k_off, k_on = a13.keyed(off), a13.keyed(on)
        result = a13.agree(k_off, k_on, sorted(set(k_off) | set(k_on)))
        self.assertTrue(result["pass"], result)

    def test_checkpointing_ran_and_is_recorded(self):
        off, on = self.logs["off"], self.logs["on"]
        self.assertTrue(a13.checkpointing_ran(on))
        self.assertTrue(all("checkpointed_forwards" not in r for r in a13.steps_of(off)))
        self.assertEqual(on[0].get("checkpointed_blocks"), 8)
        self.assertNotIn("checkpointed_blocks", off[0])
        self.assertTrue(a13.savings_header(on[0], True, True, ALLOC))
        self.assertTrue(a13.savings_header(off[0], False, False, None))
        self.assertIn("memory.py", on[0]["code_sha256"])


if __name__ == "__main__":
    unittest.main()
