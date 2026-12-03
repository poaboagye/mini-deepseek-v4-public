"""Unit tests for scripts/run_diff.py (no PyTorch needed)."""
import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_diff.py"
spec = importlib.util.spec_from_file_location("run_diff", SCRIPT)
run_diff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_diff)


def make_header(**changes):
    h = {"run_header": True, "tag": "a", "started": "t0", "git_commit": "abc", "git_dirty": False, "torch": "2.11",
         "args": {"tag": "a", "seed": 1, "eval_every": 50, "deterministic": "on"},
         "code_sha256": {"minimind_gspo.py": "111", "gspo.py": "222"}}
    for key, value in changes.items():
        if key.startswith("args."):
            h["args"][key[5:]] = value
        elif key.startswith("code."):
            h["code_sha256"][key[5:]] = value
        else:
            h[key] = value
    return h


class TestRunDiff(unittest.TestCase):
    def test_identical_runs_except_tag_and_start_time(self):
        a = make_header()
        b = make_header(tag="b", started="t1", **{"args.tag": "b"})
        self.assertEqual(run_diff.header_diff(a, b), {})

    def test_lists_every_differing_setting(self):
        # The 2026-11-23 mistake: two runs differing in BOTH evaluation (training pool) and deterministic mode.
        a = make_header()
        b = make_header(**{"args.eval_every": 0, "args.deterministic": "off", "code.gspo.py": "333", "git_commit": "def"})
        diff = run_diff.header_diff(a, b)
        self.assertEqual(diff["args.eval_every"], (50, 0))
        self.assertEqual(diff["args.deterministic"], ("on", "off"))
        self.assertEqual(diff["code_sha256.gspo.py"], ("222", "333"))
        self.assertEqual(diff["git_commit"], ("abc", "def"))
        self.assertEqual(len(diff), 4)

    def test_a_setting_present_in_only_one_run_counts_as_different(self):
        a = make_header()
        b = make_header(**{"args.save_eval_answers": True})
        self.assertEqual(run_diff.header_diff(a, b), {"args.save_eval_answers": (None, True)})


if __name__ == "__main__":
    unittest.main()
