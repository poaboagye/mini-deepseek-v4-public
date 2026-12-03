"""Tests for scripts/run_deterministic.py, run as a subprocess on a stand-in for MiniMind's trainer package (CPU only).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

WRAPPER = Path(__file__).resolve().parents[1] / "scripts" / "run_deterministic.py"

TRAINER_UTILS = """
def setup_seed(seed):
    print("setup_seed", seed, flush=True)
"""
# Imports the way MiniMind's trainers do: path to the package root, then "from trainer.trainer_utils import".
SCRIPT = """
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from trainer.trainer_utils import setup_seed
setup_seed(42)
setup_seed(42 + 1)
print("argv", sys.argv[1:], flush=True)
"""


class TestRunDeterministic(unittest.TestCase):
    def run_wrapper(self, *wrapper_args):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "trainer"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("")
            (pkg / "trainer_utils.py").write_text(textwrap.dedent(TRAINER_UTILS))
            (pkg / "fake_train.py").write_text(textwrap.dedent(SCRIPT))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", RUN_ID="run-123")
            out = subprocess.run([sys.executable, str(WRAPPER), *wrapper_args, "fake_train.py", "--epochs", "1"],
                                 cwd=pkg, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(out.returncode, 0, out.stderr)
            return out.stdout

    def test_no_offset_leaves_seeds_unchanged_and_passes_arguments(self):
        out = self.run_wrapper()
        self.assertIn("setup_seed 42", out)
        self.assertIn("setup_seed 43", out)
        self.assertIn("argv ['--epochs', '1']", out)
        self.assertIn("deterministic_algorithms=True", out)
        self.assertIn("run_id=run-123", out)
        self.assertIn("seed_offset=0", out)

    def test_offset_shifts_every_seed(self):
        out = self.run_wrapper("--seed_offset", "5")
        self.assertIn("setup_seed 47", out)
        self.assertIn("setup_seed 48", out)
        self.assertNotIn("setup_seed 42", out)
        self.assertIn("seed_offset=5", out)


if __name__ == "__main__":
    unittest.main()
