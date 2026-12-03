"""Tests for scripts/run_guard.sh in a throwaway git repository (no GPU, no sleep lock).

Each rule is shown to refuse when it should (a check that cannot fail proves nothing; notebook audit 2026-11-24).
Run:  python3 -m unittest discover -s tests -v
"""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

GUARD = Path(__file__).resolve().parents[1] / "scripts" / "run_guard.sh"
SCRIPT = f'#!/usr/bin/env bash\nset -euo pipefail\nsource "{GUARD}" "$@"\necho "work ran with RUN_ID=$RUN_ID"\n'


class TestRunGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "code").mkdir()
        (self.root / "code" / "x.py").write_text("x = 1\n")
        (self.root / "lab-notebook.md").write_text("# notebook\n")
        self.script = self.root / "code" / "demo_run.sh"
        self.script.write_text(SCRIPT)
        git = lambda *a: subprocess.run(["git", "-C", str(self.root), *a], check=True, capture_output=True)
        git("init", "-q")
        git("-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
        git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init")

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self, **env):
        e = dict(os.environ, GUARD_ROOT=str(self.root), GUARD_SKIP_GPU="1", GUARD_SKIP_INHIBIT="1", **env)
        return subprocess.run(["bash", str(self.script), "--flag"], env=e, capture_output=True, text=True, timeout=60)

    def records(self):
        return [json.loads(p.read_text()) for p in (self.root / "logs").glob("run_guard_*.json")]

    def test_clean_tree_runs_and_records_times(self):
        out = self.run_script()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("work ran with RUN_ID=demo_run_", out.stdout)
        (rec,) = self.records()
        self.assertEqual(rec["args"], ["--flag"])
        self.assertEqual(rec["exit_status"], 0)
        self.assertLess(rec["suspended_seconds"], 1)
        self.assertTrue(rec["started"] and rec["ended"] and rec["git_commit"] and rec["notebook_commit"])
        self.assertNotIn("WARNING", out.stdout)

    def test_uncommitted_notebook_refuses(self):
        (self.root / "lab-notebook.md").write_text("# notebook\npredictions not committed\n")
        out = self.run_script()
        self.assertEqual(out.returncode, 1)
        self.assertIn("uncommitted", out.stdout)
        self.assertNotIn("work ran", out.stdout)

    def test_uncommitted_code_refuses(self):
        (self.root / "code" / "new.py").write_text("y = 2\n")
        out = self.run_script()
        self.assertEqual(out.returncode, 1)
        self.assertNotIn("work ran", out.stdout)

    def test_a_suspend_is_reported(self):
        out = self.run_script(GUARD_FAKE_SUSPEND_S="1380")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("WARNING: the machine was suspended for 1380", out.stdout)
        self.assertGreater(self.records()[0]["suspended_seconds"], 1000)

    def test_failure_status_is_recorded(self):
        self.script.write_text(f'#!/usr/bin/env bash\nset -euo pipefail\nsource "{GUARD}"\nexit 3\n')
        subprocess.run(["git", "-C", str(self.root), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "x"],
                       check=True)
        out = self.run_script()
        self.assertEqual(out.returncode, 3)
        self.assertEqual(self.records()[0]["exit_status"], 3)

    def test_a_killed_run_is_not_recorded_as_success(self):
        import signal, time
        self.script.write_text(f'#!/usr/bin/env bash\nset -euo pipefail\nsource "{GUARD}"\nsleep 30\n')
        subprocess.run(["git", "-C", str(self.root), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "x"],
                       check=True)
        e = dict(os.environ, GUARD_ROOT=str(self.root), GUARD_SKIP_GPU="1", GUARD_SKIP_INHIBIT="1")
        # A closed terminal or Ctrl-C signals the whole process group, the trainer included.
        proc = subprocess.Popen(["bash", str(self.script)], env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True)
        for _ in range(50):
            if list((self.root / "logs").glob("run_guard_*.json")):
                break
            time.sleep(0.1)
        time.sleep(0.3)
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
        self.assertEqual(self.records()[0]["exit_status"], 143)

    def test_changes_during_the_run_and_test_hooks_are_recorded(self):
        self.script.write_text(f'#!/usr/bin/env bash\nset -euo pipefail\nsource "{GUARD}"\necho edit >> "$GUARD_ROOT/code/x.py"\n')
        subprocess.run(["git", "-C", str(self.root), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "x"],
                       check=True)
        out = self.run_script()
        rec = self.records()[0]
        self.assertEqual(rec["files_changed_during_run"], 1)
        self.assertIn("changed during the run", out.stdout)
        self.assertIn("GUARD_SKIP_GPU=1", rec["test_hooks"])

    def test_modified_minimind_refuses(self):
        mm = self.root / "code" / "third_party" / "minimind"
        mm.mkdir(parents=True)
        (mm / "train.py").write_text("a = 1\n")
        g = lambda *a: subprocess.run(["git", "-C", str(mm), "-c", "user.email=t@t", "-c", "user.name=t", *a],
                                      check=True, capture_output=True)
        g("init", "-q"); g("add", "."); g("commit", "-qm", "mm")
        (self.root / ".gitignore").write_text("code/third_party/\n")
        subprocess.run(["git", "-C", str(self.root), "-c", "user.email=t@t", "-c", "user.name=t", "add", ".gitignore"], check=True)
        subprocess.run(["git", "-C", str(self.root), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "ig"], check=True)
        self.assertEqual(self.run_script().returncode, 0)
        self.assertNotEqual(self.records()[-1]["minimind_commit"], "none")
        (mm / "train.py").write_text("a = 2\n")
        out = self.run_script()
        self.assertEqual(out.returncode, 1)
        self.assertIn("MiniMind", out.stdout)


if __name__ == "__main__":
    unittest.main()
